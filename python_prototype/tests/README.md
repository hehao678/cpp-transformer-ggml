# 测试说明

本目录包含了对项目各模块的单元测试。

## 测试文件

- `test_feedforward.py`: 测试前馈网络模块（FeedForwardNetWork、LayerNorm、RMSNorm、ResidualConnection、TansformerFNN）

## 运行测试

有两种方式运行测试：

### 1. 使用run_tests.py脚本（推荐）

在项目根目录（python_prototype）下运行：

```bash
python run_tests.py
```

这将运行所有测试并显示详细结果。

### 2. 直接运行单个测试文件

在项目根目录（python_prototype）下运行：

```bash
python -m tests.test_feedforward
```

## 测试内容

### test_feedforward.py

测试前馈网络模块中的各个类：

1. **FeedForwardNetWork类**
   - 测试不同激活函数（relu, gelu, swish, tanh, leaky_relu）
   - 测试普通模式和GLU模式
   - 测试无效激活函数的异常处理

2. **LayerNorm类**
   - 测试带偏置和无偏置的层归一化
   - 验证归一化效果

3. **RMSNorm类**
   - 验证RMS归一化效果

4. **ResidualConnection类**
   - 测试Pre-LN和Post-LN两种模式
   - 测试不同归一化类型
   - 测试无效归一化类型的异常处理

5. **TansformerFNN类**
   - 测试不同配置组合（归一化类型、归一化位置、是否使用GLU）