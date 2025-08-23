"""
Transformer模型

完整的实现transformer模型
包括嵌入层，编码器和解码器

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Callable
import numpy as np

from .config import TrainingConfig
from .embedding import TransformerEmbedding
from .attention import MultiHeadAttention, create_padding_mask, create_causal_mask
from .feedforward import TransformerFNN, ResidualConnection


class TransformerEncoderLayer(nn.Module):
    """
    单个编码层
    包含多头注意力和前馈网络，每一层都有残差连接和层归一化
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,

        activation: str = "relu",
        norm_type: str = 'layer_norm',
        norm_position: str = "post",
        eps: float = 1e-5,
        use_glu: bool = False
    ):
        """
        初始化编码层

        Args:
            d_model: 模型维度
            n_heads: 头数
            d_ff: 前馈网络维度
            dropout: dropout比例
            activation: 激活函数
            norm_type: 归一化类型
            norm_position: 归一化位置
            eps: 归一化小常数
            use_glu: 是否使用GLU
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff

        # 多头自注意力
        self.self_atten = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        # 注意力层和残差连接
        self.atten_residual = ResidualConnection(
            d_model=d_model,
            dropout=dropout,
            norm_type=norm_type,
            norm_position=norm_position,
            eps=eps
        )

        # 前馈网络
        self.feed_forward = TransformerFNN(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            norm_type=norm_type,
            norm_position=norm_position,
            use_glu=use_glu,
            eps=eps
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_atten: bool = False
    ):
        """
        前向传播
        输入张量 x [batch_size,seq_len,d_model]
        mask:注意力掩码
        """

        # 1.多头自注意力+残差连接
        def atten_sublayer(x_input):
            return self.self_atten(x_input, mask=mask, return_atten=return_atten)

        atten_output = self.atten_residual(x, atten_sublayer)

        # 2.前馈网络+残差
        ffn_output = self.feed_forward(atten_output)

        return ffn_output


class TransformerEncoder(nn.Module):
    """完整的编码层
    多个编码器堆叠而成，包含嵌入层和位置编码
    """

    def __init__(self, config: TrainingConfig):
        """初始化
        config:配置文件导入
        """
        super().__init__()

        self.config = config
        self.d_model = config.model.d_model
