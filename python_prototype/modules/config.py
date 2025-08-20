"""
transformer 的配置模块
主要是从json文件中读取数据，方便后续的配置
"""

import json
import os
from typing import Dict, Any
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    # 模型架构配置
    d_model: int = field(default=512)
    n_heads: int = field(default=8)
    n_layers: int = field(default=6)
    d_ff: int = field(default=2048)
    vocab_size: int = field(default=30000)
    max_seq_len: int = field(default=512)

    def __post_init__(self):
        "参数验证"
        if self.d_model <= 0:
            raise ValueError("d_model 必须大于 0")
        if self.n_heads <= 0:
            raise ValueError("n_heads 必须大于 0")
        if self.n_layers <= 0:
            raise ValueError("n_layers 必须大于 0")
        if self.d_ff <= 0:
            raise ValueError("d_ff 必须大于 0")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size 必须大于 0")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len 必须大于 0")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model 必须是 n_heads 的整数倍")


@dataclass
class ComputeConfig:
    dtype: str = field(default="float32")
    n_threads: int = field(default=4)
    use_gpu: bool = field(default=False)
    device: str = field(default="cpu")

    def __post_init__(self):
        "参数验证"
        valid_dtypes = ["float32", "float16", "bfloat16"]
        if self.dtype not in valid_dtypes:
            raise ValueError(f"dtype 必须是 {valid_dtypes} 中的一种")
        if self.n_threads <= 0:
            raise ValueError("n_threads 必须大于 0")

        if self.use_gpu:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                print("未找到合适的 GPU，使用 CPU")
                self.device = "cpu"
                self.use_gpu = False


@dataclass
class TrainingConfig:
    dropout_rate: float = field(default=0.1)
    layer_norm_eps: float = field(default=1e-5)
    learning_rate: float = field(default=1e-5)
    batch_size: int = field(default=32)
    max_epochs: int = field(default=10)
    warmup_steps: int = field(default=4000)

    def __post_init__(self):
        "参数验证"
        if not 0 <= self.dropout_rate < 1:
            raise ValueError("dropout 必须在 0 和 1 之间")
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps 必须大于 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate 必须大于 0")
        if self.max_epochs <= 0:
            raise ValueError("max_epochs 必须大于 0")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps 必须大于等于 0")


@dataclass
class QuantizationConfig:
    weight_type: str = field(default="float32")
    quantize_kv_cache: bool = False
    quantization_bits: int = 8

    def __post_init__(self):
        weight_types = ["float32", "float16", "bfloat16"]
        if self.weight_type not in weight_types:
            raise ValueError(f"weight_type 必须是 {weight_types} 中的一种")
        if self.quantization_bits not in [4, 8, 16]:
            raise ValueError("quantization_bits 必须是 4, 8 或 16")


@dataclass
class PathConfig:
    model_dir: str = "./models"
    data_dir: str = "./data"
    checkpoints_dir: str = "./checkpoints"

    def __post_init__(self):
        for path in [self.model_dir, self.data_dir, self.checkpoints_dir]:
            os.makedirs(path, exist_ok=True)
