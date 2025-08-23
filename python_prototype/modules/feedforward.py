"""
前馈网络和残差连接模块

实现标准的线性变换，各种激活函数，残差连接和层归一化
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Callable
import numpy as np


class FeedForwardNetWork(nn.Module):
    """
    前馈网络
    标准的两层前馈网络
    FFN(x) = activation(xW1 + b1)W2 + b2
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
        bias: bool = True,
        use_glu: bool = False
    ):
        """
        initialization
        d_model: 输入维度
        d_ff: 隐藏层维度
        dropout: dropout比例
        activation: 激活函数
        bias: 是否使用偏置
        use_glu: 是否使用GLU
        """

        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = dropout
        self.activation_name = activation
        self.bias = bias
        self.use_glu = use_glu

        if use_glu:
            self.w1 = nn.Linear(d_model, d_ff*2, bias=bias)
        else:
            self.w1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        self.activation = self._get_activation(activation)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w2.weight)
        if self.bias:
            nn.init.zeros_(self.w1.bias)
            nn.init.zeros_(self.w2.bias)

    def _get_activation(self, activation: str):

        activation_map = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "swish": nn.SiLU(),  # silu = Swish
            "tanh": nn.Tanh(),
            "leaky_relu": lambda x: F.leaky_relu(x, 0.01)
        }

        if activation in activation_map:
            return activation_map[activation]
        else:
            raise ValueError(f"Activation function {activation} not supported")

    def forward(self, x: torch.Tensor):
        """
        前向传播
        x: 输入张量，形状为 (batch_size, seq_len, d_model)
        """

        # 第一层线性变换
        hidden = self.w1(x)

        if self.use_glu:
            # GLU 激活
            hidden = hidden.chunk(2, dim=-1)
            hidden = hidden[0] * self.activation(hidden[1])
        else:
            # 普通激活
            hidden = self.activation(hidden)

        hidden = self.dropout(hidden)

        # 第二层线性变换
        output = self.w2(hidden)

        return output


class LayerNorm(nn.Module):
    """
    层归一化
    标准的层归一化
    layer_norm = (x - mean) / sqrt(var + epsilon) * gamma + beta
    其中，mean和var是在最后一个维度上计算的，gamma和beta是可学习的参数
    """

    def __init__(self, d_model: int, eps: float = 1e-5, bias: bool = True):
        """
        d_model :特征维度
        eps:数值稳定参数
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # 可学习参数
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None

    def forward(self, x: torch.Tensor):
        """
        输入张量 x = [batch_size,seq_len,d_model]

        """

        # 计算均值和方差
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)

        # 归一化
        normalized = (x-mean) / torch.sqrt(std + self.eps)

        # 加上可学习参数
        output = self.weight * normalized
        if self.bias is not None:
            output = output + self.bias

        return output


class RMSNorm(nn.Module):
    """
    标准的RMS归一化
    rms_norm = x * gamma /rms(x)
    rms(x) = sqrt(mean(x^2) + eps)
    其中，rms是在最后一个维度上计算的，gamma是可学习的参数,
    这个是没有bias的，这也是现在比较常用的原因，没有加法运算
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        """
        d_model :特征维度
        eps:数值稳定参数
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # 可学习参数
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor):
        """
        输入张量 x = [batch_size,seq_len,d_model]

        """
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True)+self.eps)

        normalized = x/rms

        output = self.weight * normalized

        return output


class ResidualConnection(nn.Module):
    """
    残差连接
    实现残差连接和归一化层的结合
    ResidualConnection(x,subLayer) = LayerNorm(x+sublayer(x))
    实现 Pre_LN和Post_LN 两种方式
    现在常用的是
    原因是:
    """

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        norm_type: str = "layer_norm",
        norm_position: str = "post",  # "pre" or "post"
        eps: float = 1e-5
    ):
        """
        d_model: 输入维度
        dropout: dropout比例
        norm_type: 归一化类型
        norm_position: 归一化位置
        eps: 数值稳定参数
        """
        super().__init__()

        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        self.norm_type = norm_type
        self.norm_position = norm_position

        if norm_type == "layer_norm":
            self.norm = LayerNorm(d_model, eps)
        elif norm_type == "rms_norm":
            self.norm = RMSNorm(d_model, eps)
        else:
            raise ValueError(f"Normalization type {norm_type} not supported")

    def forward(
        self,
        x: torch.Tensor,
        sublayer
    ):
        """
        x 输入张量
        sublayer :子层函数
        """

        if self.norm_position == "pre":
            # Pre-LN: LayerNorm(x) -> sublayer -> dropout -> residual
            normed_x = self.norm(x)
            sublayer_out = sublayer(normed_x)
            sublayer_out = self.dropout(sublayer_out)
            output = x + sublayer_out
        else:
            # Post-LN: sublayer -> dropout -> residual ->LayerNorm
            sublayer_out = sublayer(x)
            sublayer_out = self.dropout(sublayer_out)
            residual_out = x + sublayer_out
            output = self.norm(residual_out)

        return output


class TransformerFNN(nn.Module):
    """
    前馈神经网络
    结合前馈网络和残差连接，提供完整的FFN实现
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
        norm_type: str = "layer_norm",
        norm_position: str = "post",  # "pre" or "post"
        use_glu: bool = False,
        eps: float = 1e-5
    ):
        """
        d_model: 输入维度
        d_ff: 前馈网络维度
        dropout: dropout比例
        activation: 激活函数
        norm_type: 归一化类型
        norm_position: 归一化位置
        use_glu: 是否使用GLU
        eps: 数值稳定参数
        """
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        # 前馈网络
        self.ffn = FeedForwardNetWork(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            use_glu=use_glu
        )

        # 残差连接
        self.residual = ResidualConnection(
            d_model=d_model,
            dropout=dropout,
            norm_type=norm_type,
            norm_position=norm_position,
            eps=eps
        )

    def forward(self, x: torch.Tensor):
        """
        前向传播
        x [batch_size,seq_len,d_model]
        """
        output = self.residual(x, self.ffn)

        return output
