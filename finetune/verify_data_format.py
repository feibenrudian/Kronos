import pickle
import pandas as pd

def verify_data_format():
    """验证生成的数据格式是否正确"""
    
    # 加载生成的数据
    with open('./data/processed_datasets/train_data.pkl', 'rb') as f:
        train_data = pickle.load(f)
    
    with open('./data/processed_datasets/val_data.pkl', 'rb') as f:
        val_data = pickle.load(f)
    
    with open('./data/processed_datasets/test_data.pkl', 'rb') as f:
        test_data = pickle.load(f)
    
    print("=== 数据格式验证 ===")
    print(f"训练数据包含 {len(train_data)} 个股票")
    print(f"验证数据包含 {len(val_data)} 个股票")
    print(f"测试数据包含 {len(test_data)} 个股票")
    
    # 检查第一个股票的数据格式
    sample_symbol = list(train_data.keys())[0]
    sample_data = train_data[sample_symbol]
    
    print(f"\n样本股票: {sample_symbol}")
    print(f"数据形状: {sample_data.shape}")
    print(f"列名: {list(sample_data.columns)}")
    print(f"索引类型: {type(sample_data.index)}")
    print(f"数据类型:")
    print(sample_data.dtypes)
    
    print(f"\n前5行数据:")
    print(sample_data.head())
    
    print(f"\n数据统计:")
    print(sample_data.describe())
    
    # 检查是否有缺失值
    print(f"\n缺失值检查:")
    print(sample_data.isnull().sum())
    
    # 检查日期范围
    print(f"\n日期范围:")
    print(f"最早日期: {sample_data.index.min()}")
    print(f"最晚日期: {sample_data.index.max()}")
    
    # 验证特征列是否正确
    expected_features = ['open', 'high', 'low', 'close', 'vol', 'amt']
    actual_features = list(sample_data.columns)
    
    print(f"\n特征列验证:")
    print(f"期望特征: {expected_features}")
    print(f"实际特征: {actual_features}")
    print(f"特征匹配: {expected_features == actual_features}")
    
    return True

if __name__ == '__main__':
    verify_data_format()