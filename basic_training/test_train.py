"""用小张量检查单步训练的正确性，在支持 BF16 的 GPU 上额外验证混合精度。"""

import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from .model import Transformer
from .train import train_step


class TrainStepTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        self.model = Transformer(
            vocab_size=8, max_seq_len=3, layers=1, width=16, heads=2, hidden=32
        )

    def test_shift_mean_gradient_and_single_update(self):
        # 用查表模型独立计算六个预测位置的交叉熵和一次 SGD 更新。
        table = nn.Embedding(5, 5)
        optimizer = torch.optim.SGD(table.parameters(), lr=0.1)
        before = table.weight.detach().clone().requires_grad_()
        inputs = [1, 2, 3, 4, 3, 2]
        targets = [2, 3, 4, 3, 2, 1]
        expected = -before.log_softmax(dim=-1)[inputs, targets].mean()
        expected_grad = torch.autograd.grad(expected, before)[0]

        # 模拟上一步留下的梯度，检查 train_step 是否清零。
        table.weight.grad = torch.ones_like(table.weight)
        loss, count = train_step(table, optimizer, self.tokens)

        self.assertEqual(count, 6)
        self.assertFalse(loss.requires_grad)
        torch.testing.assert_close(loss, expected.detach())
        torch.testing.assert_close(table.weight.grad, expected_grad)
        torch.testing.assert_close(table.weight, before - 0.1 * expected_grad)

    @torch.no_grad()
    def test_future_token_cannot_change_prefix(self):
        inputs = torch.tensor([[1, 2, 3], [1, 2, 4]])
        logits = self.model(inputs)
        self.assertEqual(logits.shape, (2, 3, 8))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])

    def test_adamw_learns_fixed_batch(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        before = self.model.lm_head.weight.detach().clone()
        losses = []
        for _ in range(10):
            loss, count = train_step(self.model, optimizer, self.tokens)
            self.assertEqual(count, 6)
            self.assertTrue(torch.isfinite(loss))
            for parameter in self.model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            losses.append(loss.item())

        self.assertFalse(torch.equal(before, self.model.lm_head.weight))
        self.assertLess(losses[-1], losses[0])

    def test_accumulation_matches_full_batch(self):
        tokens = torch.randint(0, 8, (8, 4))
        # 较大的 eps 可减少 AdamW 对接近零的梯度舍入误差的放大。
        settings = {"lr": 3e-4, "eps": 1e-6}
        initial = deepcopy(self.model)
        optimizer = torch.optim.AdamW(self.model.parameters(), **settings)
        expected_loss, expected_count = train_step(self.model, optimizer, tokens)
        tolerance = {"rtol": 1e-4, "atol": 1e-5}

        for size, batches in [(2, [2, 2, 2, 2]), (3, [3, 3, 2]), (9, [8])]:
            with self.subTest(micro_batch_size=size):
                model = deepcopy(initial)
                optimizer = torch.optim.AdamW(model.parameters(), **settings)
                seen = []
                model.register_forward_pre_hook(
                    lambda module, inputs, seen=seen: seen.append(inputs[0].size(0))
                )
                loss, count = train_step(
                    model, optimizer, tokens, micro_batch_size=size
                )

                self.assertEqual(seen, batches)
                self.assertEqual(count, expected_count)
                self.assertFalse(loss.requires_grad)
                torch.testing.assert_close(loss, expected_loss, **tolerance)
                for param, ref in zip(model.parameters(), self.model.parameters()):
                    self.assertEqual(optimizer.state[param]["step"].item(), 1)
                    torch.testing.assert_close(param.grad, ref.grad, **tolerance)
                    torch.testing.assert_close(param, ref, **tolerance)

    def test_bf16_on_cpu(self):
        self._check_bf16("cpu")

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "需要支持 BF16 的 CUDA 设备",
    )
    def test_bf16_on_cuda(self):
        self._check_bf16("cuda")

    def _check_bf16(self, device):
        # 同一初始模型、同一批输入，每组都分四次前向，只改变计算精度。
        tokens = torch.randint(0, 8, (8, 4)).to(device)
        reference = self.model.to(device)
        mixed = deepcopy(reference)
        fp_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
        bf_optimizer = torch.optim.AdamW(mixed.parameters(), lr=0.01)
        dtypes = []
        hook = mixed.lm_head.register_forward_hook(
            lambda module, inputs, output: dtypes.append(output.dtype)
        )
        fp_loss, fp_count = train_step(
            reference, fp_optimizer, tokens, micro_batch_size=2
        )
        bf_loss, bf_count = train_step(
            mixed, bf_optimizer, tokens, micro_batch_size=2, precision="bf16"
        )
        hook.remove()
        self.assertEqual(dtypes, [torch.bfloat16] * 4)
        self.assertEqual(fp_count, bf_count)
        self.assertEqual(bf_loss.dtype, torch.float32)
        self.assertFalse(bf_loss.requires_grad)
        torch.testing.assert_close(bf_loss, fp_loss, rtol=0.01, atol=0)

        for param in mixed.parameters():
            self.assertEqual(param.dtype, torch.float32)
            self.assertEqual(param.grad.dtype, torch.float32)
            state = bf_optimizer.state[param]
            self.assertEqual(state["step"].item(), 1)
            self.assertEqual(state["exp_avg"].dtype, torch.float32)
            self.assertEqual(state["exp_avg_sq"].dtype, torch.float32)

        def gradients(model):
            return torch.cat([p.grad.flatten() for p in model.parameters()])

        similarity = torch.cosine_similarity(
            gradients(reference), gradients(mixed), dim=0
        )
        self.assertGreaterEqual(similarity.item(), 0.99)

        for _ in range(4):
            fp_next, _ = train_step(reference, fp_optimizer, tokens, micro_batch_size=2)
            bf_next, _ = train_step(
                mixed, bf_optimizer, tokens, micro_batch_size=2, precision="bf16"
            )
        self.assertLess(fp_next.item(), fp_loss.item())
        self.assertLess(bf_next.item(), bf_loss.item())

    def test_recomputation(self):
        for mode in ("full", "selective"):
            for precision in ("fp32", "bf16"):
                with self.subTest(mode=mode, precision=precision):
                    self._check_recomputation(mode, precision)

    def _check_recomputation(self, mode, precision):
        config = {
            "vocab_size": 8,
            "max_seq_len": 3,
            "layers": 2,
            "width": 16,
            "heads": 2,
            "hidden": 32,
        }
        reference = Transformer(**config)
        model = Transformer(**config, recompute=mode)
        model.load_state_dict(reference.state_dict())

        # 反向重算可能提前结束，用前置钩子记录每个块开始执行的次数。
        calls = Counter()

        def record_call(block, inputs):
            calls[block] += 1

        for block in model.blocks:
            block.register_forward_pre_hook(record_call)
            block.qkv.register_forward_pre_hook(record_call)
            block.proj.register_forward_pre_hook(record_call)
            block.ffn.register_forward_pre_hook(record_call)

        def update(net):
            optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
            return train_step(
                net, optimizer, self.tokens, micro_batch_size=1, precision=precision
            )

        expected_loss, expected_count = update(reference)
        with patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as attention:
            loss, count = update(model)
        # 两种模式都需要在每层、每个小批次各执行一次注意力前向和重算。
        micro_batches = self.tokens.size(0)
        self.assertEqual(attention.call_count, 2 * micro_batches * len(model.blocks))
        self.assertEqual(count, expected_count)
        torch.testing.assert_close(loss, expected_loss)
        for block in model.blocks:
            if mode == "full":
                self.assertEqual(calls[block], 2 * micro_batches)
            else:
                for module in (block, block.qkv, block.proj, block.ffn):
                    self.assertEqual(calls[module], micro_batches)
        for param, ref in zip(model.parameters(), reference.parameters()):
            self.assertIsNotNone(param.grad)
            torch.testing.assert_close(param.grad, ref.grad)
            torch.testing.assert_close(param, ref)

    def test_recomputation_skipped_without_training_gradients(self):
        for mode in ("full", "selective"):
            self.model.recompute = mode
            with patch("basic_training.model.checkpoint") as checkpoint:
                self.model.eval()
                self.model(self.tokens[:, :-1])
                self.model.train()
                with torch.no_grad():
                    self.model(self.tokens[:, :-1])
                checkpoint.assert_not_called()

    def test_invalid_recompute(self):
        with self.assertRaisesRegex(ValueError, "recompute"):
            Transformer(recompute="invalid")

    def test_invalid_precision(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        with self.assertRaisesRegex(ValueError, "precision"):
            train_step(self.model, optimizer, self.tokens, precision="fp16")

    def test_invalid_micro_batch_size(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        for size in (0, -1):
            with self.assertRaises(ValueError):
                train_step(self.model, optimizer, self.tokens, micro_batch_size=size)
        for size in (True, 1.5):
            with self.assertRaises(TypeError):
                train_step(self.model, optimizer, self.tokens, micro_batch_size=size)

    def test_invalid_batch(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        for tokens in (self.tokens[0], self.tokens[:0], self.tokens[:, :1]):
            with self.assertRaises(ValueError):
                train_step(self.model, optimizer, tokens)
        with self.assertRaises(TypeError):
            train_step(self.model, optimizer, self.tokens.float())
        with self.assertRaises(ValueError):
            train_step(self.model, optimizer, torch.ones(1, 5, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
