"""TinyMegatron 的数据并行训练。"""

from .ddp import TinyDDP

__all__ = ["TinyDDP"]
