"""用 CPU 上的小张量检查单步训练的正确性。"""

import unittest

import torch
from torch import nn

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
