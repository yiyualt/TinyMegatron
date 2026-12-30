"""张量并行与序列并行。"""

from .layers import ColumnParallelLinear, RowParallelLinear
from .model import TensorParallelTransformer

__all__ = ["ColumnParallelLinear", "RowParallelLinear", "TensorParallelTransformer"]
