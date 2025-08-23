"""
Transformer配置管理模块

该模块提供了Transformer模型的配置管理功能，支持从JSON文件加载配置，
参数验证和默认值设置。
"""

import json
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """模型架构配置"""
    d_model: int = 512          # 隐藏层维度
    n_heads: int = 8            # 注意力头数
    n_layers: int = 6           # 编码器层数
    d_ff: int = 2048           # 前馈网络隐藏层维度
    vocab_size: int = 30000     # 词表大小
    max_seq_len: int = 512      # 最大序列长度

    def __post_init__(self):
        """参数验证"""
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.vocab_size <= 0:
            raise ValueError(
                f"vocab_size must be positive, got {self.vocab_size}")
        if self.max_seq_len <= 0:
            raise ValueError(
                f"max_seq_len must be positive, got {self.max_seq_len}")


@dataclass
class ComputeConfig:
    """计算配置"""
    dtype: str = "float32"      # 数据类型
    n_threads: int = 4          # 线程数
    use_gpu: bool = False       # 是否使用GPU
    device: str = "cpu"         # 设备类型

    def __post_init__(self):
        """参数验证"""
        valid_dtypes = ["float32", "float16", "bfloat16"]
        if self.dtype not in valid_dtypes:
            raise ValueError(
                f"dtype must be one of {valid_dtypes}, got {self.dtype}")
        if self.n_threads <= 0:
            raise ValueError(
                f"n_threads must be positive, got {self.n_threads}")

        # 自动设置设备
        if self.use_gpu:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                print("Warning: GPU requested but not available, using CPU")
                self.device = "cpu"
                self.use_gpu = False


@dataclass
class TrainingConfig:
    """训练配置"""
    dropout_rate: float = 0.1           # Dropout率
    layer_norm_eps: float = 1e-5        # 层归一化epsilon
    learning_rate: float = 1e-4         # 学习率
    batch_size: int = 32                # 批次大小
    max_epochs: int = 100               # 最大训练轮数
    warmup_steps: int = 4000            # 预热步数

    def __post_init__(self):
        """参数验证"""
        if not 0 <= self.dropout_rate <= 1:
            raise ValueError(
                f"dropout_rate must be in [0, 1], got {self.dropout_rate}")
        if self.layer_norm_eps <= 0:
            raise ValueError(
                f"layer_norm_eps must be positive, got {self.layer_norm_eps}")
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}")
        if self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be positive, got {self.batch_size}")
        if self.max_epochs <= 0:
            raise ValueError(
                f"max_epochs must be positive, got {self.max_epochs}")
        if self.warmup_steps < 0:
            raise ValueError(
                f"warmup_steps must be non-negative, got {self.warmup_steps}")


@dataclass
class QuantizationConfig:
    """量化配置"""
    weight_type: str = "float32"        # 权重数据类型
    quantize_kv_cache: bool = False     # 是否量化KV缓存
    quantization_bits: int = 8          # 量化位数

    def __post_init__(self):
        """参数验证"""
        valid_weight_types = ["float32", "float16", "int8", "int4"]
        if self.weight_type not in valid_weight_types:
            raise ValueError(
                f"weight_type must be one of {valid_weight_types}, got {self.weight_type}")
        if self.quantization_bits not in [4, 8, 16]:
            raise ValueError(
                f"quantization_bits must be 4, 8, or 16, got {self.quantization_bits}")


@dataclass
class PathConfig:
    """路径配置"""
    model_dir: str = "./models"         # 模型目录
    data_dir: str = "./data"           # 数据目录
    checkpoint_dir: str = "./checkpoints"  # 检查点目录

    def __post_init__(self):
        """创建必要的目录"""
        for path in [self.model_dir, self.data_dir, self.checkpoint_dir]:
            os.makedirs(path, exist_ok=True)


@dataclass
class TransformerConfig:
    """完整的Transformer配置类"""
    model: ModelConfig = field(default_factory=ModelConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    quantization: QuantizationConfig = field(
        default_factory=QuantizationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    @classmethod
    def from_json(cls, json_path: str) -> 'TransformerConfig':
        """从JSON文件加载配置

        Args:
            json_path: JSON配置文件路径

        Returns:
            TransformerConfig实例

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置格式错误
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Config file not found: {json_path}")

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {json_path}: {e}")

        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TransformerConfig':
        """从字典创建配置

        Args:
            config_dict: 配置字典

        Returns:
            TransformerConfig实例
        """
        # 创建各个子配置
        model_config = ModelConfig(**config_dict.get('model', {}))
        compute_config = ComputeConfig(**config_dict.get('compute', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        quantization_config = QuantizationConfig(
            **config_dict.get('quantization', {}))
        paths_config = PathConfig(**config_dict.get('paths', {}))

        return cls(
            model=model_config,
            compute=compute_config,
            training=training_config,
            quantization=quantization_config,
            paths=paths_config
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式

        Returns:
            配置字典
        """
        return {
            'model': {
                'd_model': self.model.d_model,
                'n_heads': self.model.n_heads,
                'n_layers': self.model.n_layers,
                'd_ff': self.model.d_ff,
                'vocab_size': self.model.vocab_size,
                'max_seq_len': self.model.max_seq_len
            },
            'compute': {
                'dtype': self.compute.dtype,
                'n_threads': self.compute.n_threads,
                'use_gpu': self.compute.use_gpu,
                'device': self.compute.device
            },
            'training': {
                'dropout_rate': self.training.dropout_rate,
                'layer_norm_eps': self.training.layer_norm_eps,
                'learning_rate': self.training.learning_rate,
                'batch_size': self.training.batch_size,
                'max_epochs': self.training.max_epochs,
                'warmup_steps': self.training.warmup_steps
            },
            'quantization': {
                'weight_type': self.quantization.weight_type,
                'quantize_kv_cache': self.quantization.quantize_kv_cache,
                'quantization_bits': self.quantization.quantization_bits
            },
            'paths': {
                'model_dir': self.paths.model_dir,
                'data_dir': self.paths.data_dir,
                'checkpoint_dir': self.paths.checkpoint_dir
            }
        }

    def save_json(self, json_path: str) -> None:
        """保存配置到JSON文件

        Args:
            json_path: 保存路径
        """
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)

    def get_d_k(self) -> int:
        """获取每个注意力头的维度

        Returns:
            d_k = d_model // n_heads
        """
        return self.model.d_model // self.model.n_heads

    def get_model_size_mb(self) -> float:
        """估算模型大小（MB）

        Returns:
            模型大小（MB）
        """
        # 嵌入层参数
        embedding_params = self.model.vocab_size * self.model.d_model

        # 位置编码参数（通常不需要存储，但这里估算）
        pos_encoding_params = self.model.max_seq_len * self.model.d_model

        # 编码器层参数
        per_layer_params = (
            # 多头注意力：Q, K, V, O权重矩阵
            4 * self.model.d_model * self.model.d_model +
            # 前馈网络：两个线性层
            self.model.d_model * self.model.d_ff + self.model.d_ff * self.model.d_model +
            # 层归一化：两个层归一化层，每个有scale和bias
            4 * self.model.d_model
        )

        total_params = embedding_params + pos_encoding_params + \
            self.model.n_layers * per_layer_params

        # 假设使用float32，每个参数4字节
        bytes_per_param = 4 if self.compute.dtype == "float32" else 2
        total_bytes = total_params * bytes_per_param

        return total_bytes / (1024 * 1024)  # 转换为MB

    def __str__(self) -> str:
        """字符串表示"""
        return (
            f"TransformerConfig(\n"
            f"  Model: d_model={self.model.d_model}, n_heads={self.model.n_heads}, "
            f"n_layers={self.model.n_layers}, vocab_size={self.model.vocab_size}\n"
            f"  Compute: dtype={self.compute.dtype}, device={self.compute.device}\n"
            f"  Est. Model Size: {self.get_model_size_mb():.2f}MB\n"
            f")"
        )


def create_small_config() -> TransformerConfig:
    """创建小型模型配置，用于测试

    Returns:
        小型TransformerConfig实例
    """
    return TransformerConfig(
        model=ModelConfig(
            d_model=128,
            n_heads=4,
            n_layers=2,
            d_ff=512,
            vocab_size=1000,
            max_seq_len=128
        ),
        training=TrainingConfig(
            batch_size=8,
            max_epochs=10
        )
    )


def create_base_config() -> TransformerConfig:
    """创建基础模型配置

    Returns:
        基础TransformerConfig实例
    """
    return TransformerConfig()

# if __name__ == "__main__":
#     # 测试配置功能
#     print("Testing TransformerConfig...")

#     # 测试默认配置
#     config = create_base_config()
#     print("Base config:")
#     print(config)

#     # 测试小型配置
#     small_config = create_small_config()
#     print("\nSmall config:")
#     print(small_config)

#     # 测试JSON保存和加载
#     test_path = "/tmp/test_config.json"
#     config.save_json(test_path)
#     loaded_config = TransformerConfig.from_json(test_path)
#     print(f"\nJSON save/load test: {'PASSED' if config.to_dict() == loaded_config.to_dict() else 'FAILED'}")

#     print("TransformerConfig test completed!")
