import unittest
import torch
import numpy as np
from modules.feedforward import FeedForwardNetWork, LayerNorm, RMSNorm, ResidualConnection, TansformerFNN

class TestFeedForwardModule(unittest.TestCase):
    def setUp(self):
        # 设置测试参数
        self.batch_size = 2
        self.seq_len = 5
        self.d_model = 64
        self.d_ff = 256
        self.dropout = 0.1
        self.eps = 1e-5
        
        # 创建测试输入
        self.input_tensor = torch.randn(self.batch_size, self.seq_len, self.d_model)
        
    def test_feed_forward_network(self):
        """测试前馈网络的初始化和前向传播"""
        # 测试不同激活函数
        for activation in ["relu", "gelu", "swish", "tanh", "leaky_relu"]:
            # 测试普通模式
            ffn = FeedForwardNetWork(
                d_model=self.d_model,
                d_ff=self.d_ff,
                dropout=self.dropout,
                activation=activation,
                bias=True,
                use_glu=False
            )
            output = ffn(self.input_tensor)
            
            # 检查输出形状
            self.assertEqual(output.shape, self.input_tensor.shape, 
                            f"使用{activation}激活函数的FFN输出形状不正确")
            
            # 测试GLU模式
            ffn_glu = FeedForwardNetWork(
                d_model=self.d_model,
                d_ff=self.d_ff,
                dropout=self.dropout,
                activation=activation,
                bias=True,
                use_glu=True
            )
            output_glu = ffn_glu(self.input_tensor)
            
            # 检查GLU输出形状
            self.assertEqual(output_glu.shape, self.input_tensor.shape, 
                            f"使用{activation}激活函数和GLU的FFN输出形状不正确")
        
        # 测试无效的激活函数
        with self.assertRaises(ValueError):
            ffn = FeedForwardNetWork(
                d_model=self.d_model,
                d_ff=self.d_ff,
                activation="invalid_activation"
            )
    
    def test_layer_norm(self):
        """测试层归一化"""
        # 测试带偏置的层归一化
        ln = LayerNorm(d_model=self.d_model, eps=self.eps, bias=True)
        output = ln(self.input_tensor)
        
        # 检查输出形状
        self.assertEqual(output.shape, self.input_tensor.shape, "LayerNorm输出形状不正确")
        
        # 检查归一化效果（均值接近0，方差接近1）
        mean = output.mean(dim=-1)
        var = output.var(dim=-1, unbiased=False)
        
        # 由于有可学习参数，归一化后的均值和方差可能不严格等于0和1
        # 但应该在一个合理的范围内
        self.assertTrue(torch.allclose(mean, torch.zeros_like(mean), atol=1e-2), 
                       "LayerNorm归一化后的均值不接近0")
        
        # 测试无偏置的层归一化
        ln_no_bias = LayerNorm(d_model=self.d_model, eps=self.eps, bias=False)
        output_no_bias = ln_no_bias(self.input_tensor)
        
        # 检查输出形状
        self.assertEqual(output_no_bias.shape, self.input_tensor.shape, 
                        "无偏置的LayerNorm输出形状不正确")
    
    def test_rms_norm(self):
        """测试RMS归一化"""
        rms_norm = RMSNorm(d_model=self.d_model, eps=self.eps)
        output = rms_norm(self.input_tensor)
        
        # 检查输出形状
        self.assertEqual(output.shape, self.input_tensor.shape, "RMSNorm输出形状不正确")
        
        # 计算RMS值
        rms = torch.sqrt(torch.mean(output**2, dim=-1))
        
        # 由于有可学习参数，RMS值可能不严格等于1
        # 但应该在一个合理的范围内
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-1), 
                       "RMSNorm归一化后的RMS值不接近1")
    
    def test_residual_connection(self):
        """测试残差连接"""
        # 创建一个简单的子层函数
        def sublayer(x):
            return x * 0.5
        
        # 测试Post-LN模式
        residual_post = ResidualConnection(
            d_model=self.d_model,
            dropout=self.dropout,
            norm_type="layer_norm",
            norm_position="post",
            eps=self.eps
        )
        output_post = residual_post(self.input_tensor, sublayer)
        
        # 检查输出形状
        self.assertEqual(output_post.shape, self.input_tensor.shape, 
                        "Post-LN残差连接输出形状不正确")
        
        # 测试Pre-LN模式
        residual_pre = ResidualConnection(
            d_model=self.d_model,
            dropout=self.dropout,
            norm_type="layer_norm",
            norm_position="pre",
            eps=self.eps
        )
        output_pre = residual_pre(self.input_tensor, sublayer)
        
        # 检查输出形状
        self.assertEqual(output_pre.shape, self.input_tensor.shape, 
                        "Pre-LN残差连接输出形状不正确")
        
        # 测试RMS归一化
        residual_rms = ResidualConnection(
            d_model=self.d_model,
            dropout=self.dropout,
            norm_type="rms_norm",
            norm_position="post",
            eps=self.eps
        )
        output_rms = residual_rms(self.input_tensor, sublayer)
        
        # 检查输出形状
        self.assertEqual(output_rms.shape, self.input_tensor.shape, 
                        "使用RMSNorm的残差连接输出形状不正确")
        
        # 测试无效的归一化类型
        with self.assertRaises(ValueError):
            residual_invalid = ResidualConnection(
                d_model=self.d_model,
                norm_type="invalid_norm"
            )
    
    def test_transformer_ffn(self):
        """测试Transformer前馈网络"""
        # 测试不同配置
        for norm_type in ["layer_norm", "rms_norm"]:
            for norm_position in ["pre", "post"]:
                for use_glu in [True, False]:
                    ffn = TansformerFNN(
                        d_model=self.d_model,
                        d_ff=self.d_ff,
                        dropout=self.dropout,
                        activation="relu",
                        norm_type=norm_type,
                        norm_position=norm_position,
                        use_glu=use_glu,
                        eps=self.eps
                    )
                    output = ffn(self.input_tensor)
                    
                    # 检查输出形状
                    self.assertEqual(output.shape, self.input_tensor.shape, 
                                    f"使用{norm_type}, {norm_position}-LN, GLU={use_glu}的TansformerFNN输出形状不正确")

if __name__ == "__main__":
    unittest.main()