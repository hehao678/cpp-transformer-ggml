"""
输入层与位置编码
该模块主要实现输入层与位置编码的功能
位置编码:正余弦位置编码
"""


import math
from turtle import forward
import torch
import torch.nn as nn
from typing import Optional, Tuple
import numpy as np


class TokenEmbedding(nn.Module):
    """
    词嵌入层
    将输入的token id转换成对应的词向量

    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: Optional[int] = None
    ):
        """
        初始化
        vocab_size: 词汇表大小
        d_model: 词嵌入维度
        padding_idx: 填充索引
        """

        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx

        # 词嵌入层
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx
        )

        self._init_weights()

    def _init_weights(self):
        """
        初始化权重
        """
        # 使用正态分布初始化，标准差是1/sqrt(d_model)
        nn.init.xavier_uniform_(self.embedding.weight,
                                mean=0.0, std=1.0/math.sqrt(self.d_model))

        if self.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.padding_idx].fill_(0.0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        input_ids: 输入的token id 形状 [batch_size,seq_len]
        """

        embeddings = self.embedding(input_ids)
        # transformer论文中嵌入向量组要乘以sqrt(d_model)
        embeddings = embeddings * math.sqrt(self.d_model)
        return embeddings


class SinusoidalPositionalEncoding(nn.Module):
    """
    正弦位置编码(正弦位置编码)
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) 偶数行
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model)) 奇数行
    """

    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        """
        初始化
        d_model: 词嵌入维度
        max_seq_len: 位置编码的最大长度
        dropout: dropout概率
        """

        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.dropout = nn.Dropout(dropout)

        # 计算位置编码
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arrange(
            0, max_seq_len, dtype=torch.float).unsqueeze(1)

        # 计算div_term= 1/(10000^(2i/d_model))

        div_term = torch.exp(
            torch.arrange(0, d_model, 2)*(-math.log(10000.0)/d_model)
        )

        # 应用到正余弦函数上
        pe[0, ::2] = torch.sin(position*div_term)
        pe[0, 1::2] = torch.cos(position*div_term)

        # 添加batch维度并注册为buffer,(buffer是不参与训练但是会随着模型移动)
        pe = pe.unsqueeze(1).transpose(0, 1)  # [max_seq_len,1,d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        x: 输入的token embedding 形状 [batch_size, seq_len, d_model]

        return: 位置编码后的输入 形状 [batch_size, seq_len, d_model]
        """

        seq_len = x.size(1)

        # 确保序列长度不超过最大长度
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"输入序列长度{seq_len}超过最大长度{self.max_seq_len}")

        # 添加位置编码
        # [batch_size,seq_len,d_model]
        x = x + self.pe[:seq_len, :].transpose(0, 1)
        return self.dropout(x)

    def get_pe_matrix(self, seq_len: int) -> torch.Tensor:
        """
        获取位置编码矩阵
        seq_len: 序列长度
        return: 位置编码矩阵 形状 [seq_len, d_model]
        """
        return self.pe[:seq_len, 0, :]


class TransformerEmbedding(nn.Module):
    """
    Transformer输入层
    包含词嵌入层和位置编码层
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 5000,
        padding_idx: Optional[int] = None,
        dropout: float = 0.1,
    ):
        """
        初始化
        vocab_size: 词汇表大小
        d_model: 词嵌入维度
        max_seq_len: 位置编码的最大长度
        padding_idx: 填充索引
        dropout: dropout概率
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # 词嵌入层
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size, d_model=d_model, padding_idx=padding_idx)
        # 位置编码层
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_seq_len=max_seq_len, dropout=dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播
        input_ids: 输入的token id 形状 [batch_size,seq_len]
        position_ids: 位置编码索引 形状 [batch_size,seq_len]
        """

        batch_size, seq_len = input_ids.shape

        # 验证输入
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        # token embedding
        token_embeddings = self.token_embedding(input_ids)

        # position embedding
        embeddings = self.positional_encoding(token_embeddings)

        # get middle res for test
        intermediate_res = {
            'token_embeddings': token_embeddings,
            'final_embeddings': embeddings,
            'input_shape': (batch_size, seq_len),
            'embedding_norm': torch.norm(embeddings, dim=-1).mean().item(),
            'pos_encoding_matrix': self.positional_encoding.get_pe_matrix(seq_len)
        }

        return embeddings, intermediate_res

    def get_positional_encoding(self, seq_len: int) -> torch.Tensor:
        """
        获取词嵌入位置编码
        """

        return self.positional_encoding.get_pe_matrix(seq_len)


def create_sin_pe_matrix(d_model: int = 512, max_seq_len: int = 100) -> np.ndarray:
    """
    创建正弦位置编码矩阵，numpy版本用于验证

    返回矩阵大小 [max_seq_len,d_model]
    """

    pe = np.zeros((max_seq_len, d_model))
    position = np.arange(0, max_seq_len, dtype=np.float32)[:, np.newaxis]

    div_term = np.exp(np.arange(0, d_model, 2)*(-math.log(10000.0)/d_model))

    pe[:, 0::2] = np.sin(position*div_term)
    pe[:, 1::2] = np.cos(position*div_term)

    return pe


def visualize_position_encoding(d_model: int = 512, max_seq_len: int = 100):
    """
    可视化编码测试
    """

    try:
        import matplotlib.pyplot as plt

        pe_matrix = create_sin_pe_matrix(max_seq_len, d_model)

        # hot map
        plt.figure(figsize=(12, 8))
        plt.imshow(pe_matrix.T, cmap='RdYlBu', aspect='auto')
        plt.colorbar()
        plt.xlabel('Position')
        plt.ylabel('Dimension')
        plt.title('Sin Position Encoding')
        plt.tight_layout()
        plt.savefig('../outputs/pos_encoding_hot_map.png')
        plt.show()

        # multi dimension curve
        plt.figure(figsize=(12, 6))

        for i in [0, 10, 30, 60, 90]:
            if i < d_model:
                plt.plot(pe_matrix[:, i], label=f'dim{i}')
        plt.xlabel('Position')
        plt.ylabel('Dimension')
        plt.title('Sin Position Encoding matrix for different dimensions')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('../outputs/diff_dimension.png')
        plt.show()

    except ImportError:
        print("matplotlib not avaliable")


visualize_position_encoding()
