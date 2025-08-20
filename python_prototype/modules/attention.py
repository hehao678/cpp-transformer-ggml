"""
多头注意力模块的实现
1.q,k,v的线性投影
2.多头拆分
3.注意力计算
4.多头合并
5.支持可选的padding(解码部分)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import numpy as np


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    实现标准的多头注意力,主要包括:
    1.q,k,v的线性投影
    2.多头的拆分和重塑
    3.缩放点积注意力计算
    4.多头合并和输出投影
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
        temperature: Optional[float] = None
    ):
        """
        d_model:模型维度
        n_heads:注意力头数
        dropout: dropout
        bias:是否使用偏置
        temperature:注意力温度参数, 如果是None则使用原始论文一样的1/sqrt(d_k)
        """
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须是 n_heads({n_heads})的整数倍")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.temperature = temperature if temperature is not None else 1.0 / \
            torch.sqrt(self.d_k)

        # q,k,v线性投影
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)

        # 输出投影层
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

        # dropout层
        self.dropout = nn.Dropout(dropout)

        # 初始化权重
        self.__init__weights()

    def __init__weights(self):
        for module in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播
        query:查询张量,形状[batch_size,seq_len,d_model]
        key:键张量,形状[batch_size,seq_len,d_model],如果为None就使用query
        value:值张量,形状[batch_size,seq_len,d_model],如果为None就使用query
        mask:可选的掩码张量,形状[batch_size,seq_len,seq_len]或者[seq_len,seq_len]
        return_attention:是否返回注意力权重

        """
        batch_size, seq_len, d_model = query.shape
        # 1. q,k,v的线性投影
        Q = self.w_q(query)
        K = self.w_k(key) if key is not None else Q
        V = self.w_v(value) if value is not None else Q

        # 2. 多头拆分
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(
            1, 2)  # [batch_size,n_heads,seq_len,d_k]
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(
            1, 2)  # [batch_size,n_heads,seq_len,d_k]
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(
            1, 2)  # [batch_size,n_heads,seq_len,d_k]

        # 3. 注意力计算
        attention_output, attention_weights = self._scaled_dot_product_attention(
            Q, K, V, mask)
        # 4. 多头合并
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model)  # [batch_size,n_heads,d_model]
        # 5. 输出投影
        output = self.w_o(attention_output)

        # 6.收集中间结果
        intermediate_results = {
            'Q': Q,
            'K': K,
            'V': V,
            'attention_output_before': attention_output,
            'output_norm': torch.norm(output, dim=-1).mean().item(),
            'attention_weights_mean': attention_weights.mean().item(),
            'attention_weights_std': attention_weights.std().item()
        }

        if return_attention:
            intermediate_results['attention_weights'] = attention_weights
        return output, intermediate_results

    def _scaled_dot_product_attention(
            self,
            Q: torch.Tensor,
            K: torch.Tensor,
            V: torch.Tensor,
            mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        缩放点积注意力计算
        Q:查询向量，形状 [batch_size, n_heads, seq_len, d_k]
        K:键向量，形状 [batch_size, n_heads, seq_len, d_k]
        V:值向量，形状 [batch_size, n_heads, seq_len, d_k]
        """

        # 计算注意力分数
        # [batch_size, n_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.temperature

        # 应用掩码
        if mask is not None:
            if mask.dim() == 2:  # [seq_len,seq_len]
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,seq_len,seq_len]
            elif mask.dim() == 3:  # [batch_size,seq_len,seq_len]
                mask = mask.unsqueeze(1)  # [batch_size,1,seq_len,seq_len]

            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 使用softmax
        # [batch_size, n_heads, seq_len, seq_len]
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # [batch_size, n_heads, seq_len, d_k]
        output = torch.matmul(attention_weights, V)

        return output, attention_weights

    def get_attention_weights(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,

    ) -> torch.Tensor:
        """
        获取注意力权重 用于注意力可视化
        query:查询张量,形状[batch_size,seq_len,d_model]
        key:键张量,形状[batch_size,seq_len,d_model]
        mask:可选的掩码张量,形状[batch_size,seq_len,seq_len]或者[seq_len,seq_len]

        返回值：注意力权重 形状[batch_size, n_heads, seq_len, seq_len]
        """
        batch_size, seq_len, d_model = query.shape
        if key is None:
            key = query
        Q = self.w_q(query).view(batch_size, seq_len,
                                 self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len,
                               self.n_heads, self.d_k).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.temperature
        # 应用掩码
        if mask is not None:
            if mask.dim() == 2:  # [seq_len,seq_len]
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,seq_len,seq_len]
            elif mask.dim() == 3:  # [batch_size,seq_len,seq_len]
                mask = mask.unsqueeze(1)  # [batch_size,1,seq_len,seq_len]

            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 应用softmax
        # [batch_size, n_heads, seq_len, seq_len]
        attention_weights = F.softmax(scores, dim=-1)

        return attention_weights


class MultiQueryAttention(nn.Module):
    """
    多查询注意力

    MQA使用单个键和值投影，但是使用多个查询投影，目的可以减少内存和计算量
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        """
        初始化
        d_model:模型维度
        n_heads:注意力头数
        dropout: dropout
        bias:是否使用偏置
        """
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须是 n_heads({n_heads})的整数倍")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = 1.0 / torch.sqrt(self.d_k)

        # 多个查询投影
        self.w_q = nn.Linear(d_model, d_model, bias=bias)

        # 单个键和值投影
        self.w_k = nn.Linear(d_model, self.d_k, bias=bias)
        self.w_v = nn.Linear(d_model, self.d_k, bias=bias)

        # 输出投影层
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

        # dropout层
        self.dropout = nn.Dropout(dropout)
        # 初始化权重
        self.__init__weights()

    def __init__weights(self):
        for module in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播
        query:查询张量,形状[batch_size,seq_len,d_model]
        key:键张量,形状[batch_size,seq_len,d_model],如果为None就使用query
        value:值张量,形状[batch_size,seq_len,d_model],如果为None就使用query
        mask:可选的掩码张量,形状[batch_size,seq_len,seq_len]或者[seq_len,seq_len]

        """
        batch_size, seq_len, d_model = query.shape
        # 1. q,k,v的线性投影
        Q = self.w_q(query)
        K = self.w_k(key) if key is not None else Q
        V = self.w_v(value) if value is not None else Q

        # 2. 多头拆分
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(
            1, 2)  # [batch_size,n_heads,seq_len,d_k]
        K = K.unsqueeze(1).expand(-1, self.n_heads, -1, -1)  # 广播
        V = V.unsqueeze(1).expand(-1, self.n_heads, -1, -1)  # 广播

        # 3. 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        # 应用掩码
        if mask is not None:
            if mask.dim() == 2:  # [seq_len,seq_len]
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,seq_len,seq_len]
            elif mask.dim() == 3:  # [batch_size,seq_len,seq_len]
                mask = mask.unsqueeze(1)  # [batch_size,1,seq_len,seq_len]

            scores = scores.masked_fill(mask == 0, float('-inf'))

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        output = torch.matmul(attention_weights, V)
        output = output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model)
        output = self.w_o(output)

        intermediate_results = {
            'Q': Q,
            'K': K,
            'V': V,
            'attention_weights': attention_weights,
            'output_norm': torch.norm(output, dim=-1).mean().item()
        }

        return output, intermediate_results


def create_causal_mask(seq_len: int, device: torch.device = None) -> torch.Tensor:
    """
    创建因果掩码(下三角掩码)
    seq_len:序列长度
    device:设备

    输出:掩码张量,形状[seq_len,seq_len]
    [[1., 0., 0., 0.],
     [1., 1., 0., 0.],
     [1., 1., 1., 0.],
     [1., 1., 1., 1.]]
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask


def create_padding_mask(input_ids: torch.Tensor, padding_idx: int = 0) -> torch.Tensor:
    """
    创建填充掩码
    input_ids : 输入张量,形状[batch_size,seq_len]
    padding_idx : 填充标记的索引,默认为0

    输出:掩码张量,形状[batch_size,seq_len,seq_len]
    """
    # 创建padding位置
    pad_mask = (input_ids != padding_idx).float()

    # 扩展为注意力掩码
    batch_size, seq_len = input_ids.shape
    attention_mask = pad_mask.unsqueeze(1).expand(batch_size, seq_len, seq_len)

    return attention_mask


def attention_visualization(
        attention_weights: torch.Tensor, input_ids: torch.Tensor) -> None:
    """
    可视化注意力权重
    attention_weights : 注意力权重张量,形状[batch_size,n_heads,seq_len,seq_len]
    input_ids : 输入张量,形状[batch_size,seq_len]
    """
    batch_size, n_heads, seq_len, _ = attention_weights.shape

    atten_np = attention_weights.detach().cpu().numpy()

    stats = {
        'mean_attention': np.mean(atten_np, axis=(0, 1)),
        'max_attention': np.max(atten_np, axis=(0, 1)),
        'attention_entropy': -np.sum(atten_np*np.log(atten_np+1e-8), axis=1),
        'head_diversity': np.std(atten_np, axis=1)
    }

    return {
        'attenton_weights': atten_np,
        'stats': stats,
        'input_tokens': input_ids,
        'shape_info': {
            'batch_size': batch_size,
            'n_heads': n_heads,
            'seq_len': seq_len
        }

    }


def test_attention_numerical_stability():
    """
    测试注意力的数值稳定性
    """
    print("测试注意力的数值稳定性.....")
    d_model = 512
    n_heads = 8
    seq_len = 100
    batch_size = 2

    # 创建注意力层
    attention = MultiHeadAttention(d_model, n_heads)

    # 正常输入测试
    normal_input = torch.randn(batch_size, seq_len, d_model)
    output1, _ = attention(normal_input)

    # 测试大数值输入
    large_input = torch.randn(batch_size, seq_len, d_model) * 1000
    output2, _ = attention(large_input)

    # 测试小数值
    small_input = torch.randn(batch_size, seq_len, d_model) * 0.001
    output3, _ = attention(small_input)

    def check_finite(tensor, name):
        if torch.isnan(tensor).any():
            print(f"Warning:{name} contains NaN values")
            return False
        if torch.isinf(tensor).any():
            print(f"Warning:{name} contains Inf values")
            return False
        return True
    res = []
    res.append(check_finite(output1, "normal output1"))
    res.append(check_finite(output2, "large output2"))
    res.append(check_finite(output3, "small output3"))

    print(f"注意力模块数据稳定性测试")
    for i, result in enumerate(res):
        status = "通过" if result else "未通过"
        print(f"测试用例 {i + 1}: {status}")

    return all(res)


if __name__ == "__main__":
    # 测试多头注意力模块
    print("测试多头注意力模块......")
    # 参数设置
    d_model = 128
    n_heads = 8
    seq_len = 20
    batch_size = 2

    # 创建测试数据
    torch.manual_seed(42)
    input_tensor = torch.randn(batch_size, seq_len, d_model)

    # 测试标准的多头注意力
    print("1.测试标准的多头注意力......")
    MHA = MultiHeadAttention(d_model, n_heads, dropout=0.1, bias=False)
    output, intermediate = MHA(input_tensor, return_intermediate=True)
    print(f"输出形状: {output.shape}")
    print(f"输出归一化:{intermediate['output_norm']:.4f}")
    print(f"注意力权重形状:{intermediate['attention_weights'].shape}")
    print(f"注意力均值:{intermediate['attention_weights'].mean():.4f}")

    # 测试注意力的对称性质(最后一个维度上求和为1)
    print("2.测试注意力的对称性质......")
    attention_weights = intermediate['attention_weights']
    print(f"注意力权重最后一个维度的和: {attention_weights.sum(dim=-1).mean():.4f}")

    # 测试掩码功能
    print("3.测试掩码功能......")
    causal_mask = create_causal_mask(seq_len, input_tensor.device)

    padding_mask = create_padding_mask(input_tensor)
    print(f"填充掩码形状: {padding_mask.shape}")
