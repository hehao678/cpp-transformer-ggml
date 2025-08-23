import unittest
import sys
import os

# 添加当前目录到Python路径，确保可以导入modules包
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# 导入测试模块
from tests.test_feedforward import TestFeedForwardModule

if __name__ == "__main__":
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试用例
    test_suite.addTest(unittest.makeSuite(TestFeedForwardModule))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果摘要
    print("\n测试结果摘要:")
    print(f"运行测试数: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    # 如果有失败或错误，显示详细信息
    if result.failures:
        print("\n失败详情:")
        for failure in result.failures:
            print(f"\n{failure[0]}")
            print(f"{failure[1]}")
    
    if result.errors:
        print("\n错误详情:")
        for error in result.errors:
            print(f"\n{error[0]}")
            print(f"{error[1]}")
    
    # 设置退出码
    sys.exit(len(result.failures) + len(result.errors))