import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from config_sqlite import Config


class QlibDatasetSQLite(Dataset):
    """
    A PyTorch Dataset for handling SQLite financial time series data.
    Modified version of QlibDataset to work with SQLite data.
    """

    def __init__(self, data_type: str = 'train'):
        self.config = Config()
        if data_type not in ['train', 'val', 'test']:
            raise ValueError("data_type must be 'train', 'val', or 'test'")
        self.data_type = data_type

        # 使用专用的随机数生成器
        self.py_rng = random.Random(self.config.seed)

        # 根据数据类型设置路径和样本数量
        if data_type == 'train':
            self.data_path = f"{self.config.dataset_path}/train_data.pkl"
            self.n_samples = self.config.n_train_iter
        elif data_type == 'val':
            self.data_path = f"{self.config.dataset_path}/val_data.pkl"
            self.n_samples = self.config.n_val_iter
        else:  # test
            self.data_path = f"{self.config.dataset_path}/test_data.pkl"
            self.n_samples = 100  # 测试数据集较小

        with open(self.data_path, 'rb') as f:
            self.data = pickle.load(f)

        self.window = self.config.lookback_window + self.config.predict_window + 1

        self.symbols = list(self.data.keys())
        self.feature_list = self.config.feature_list
        self.time_feature_list = self.config.time_feature_list

        # 预计算所有可能的(symbol, start_index)对
        self.indices = []
        print(f"[{data_type.upper()}] Pre-computing sample indices...")
        valid_symbols = 0
        
        for symbol in self.symbols:
            df = self.data[symbol].reset_index()
            series_len = len(df)
            num_samples = series_len - self.window + 1

            if num_samples > 0:
                # 生成时间特征 - 使用trade_date列
                df['minute'] = df['trade_date'].dt.minute
                df['hour'] = df['trade_date'].dt.hour
                df['weekday'] = df['trade_date'].dt.weekday
                df['day'] = df['trade_date'].dt.day
                df['month'] = df['trade_date'].dt.month
                
                # 只保留必要的列以节省内存
                self.data[symbol] = df[self.feature_list + self.time_feature_list]

                # 添加所有有效的起始索引
                for i in range(num_samples):
                    self.indices.append((symbol, i))
                
                valid_symbols += 1

        # 有效数据集大小是配置的迭代次数和可用样本总数的最小值
        self.n_samples = min(self.n_samples, len(self.indices))
        print(f"[{data_type.upper()}] Found {len(self.indices)} possible samples from {valid_symbols} valid symbols. Using {self.n_samples} per epoch.")

    def set_epoch_seed(self, epoch: int):
        """为每个epoch设置新的随机种子"""
        epoch_seed = self.config.seed + epoch
        self.py_rng.seed(epoch_seed)

    def __len__(self) -> int:
        """返回每个epoch的样本数量"""
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        从数据集中检索一个随机样本
        
        注意：idx参数被忽略。相反，使用self.py_rng从预计算的self.indices列表中
        随机抽取一个索引。这确保了每次调用都能在整个数据集上进行随机采样。
        """
        # 从整个索引池中选择一个随机样本
        random_idx = self.py_rng.randint(0, len(self.indices) - 1)
        symbol, start_idx = self.indices[random_idx]

        # 从dataframe中提取滑动窗口
        df = self.data[symbol]
        end_idx = start_idx + self.window
        win_df = df.iloc[start_idx:end_idx]

        # 分离主要特征和时间特征
        x = win_df[self.feature_list].values.astype(np.float32)
        x_stamp = win_df[self.time_feature_list].values.astype(np.float32)

        # 执行实例级标准化
        x_mean, x_std = np.mean(x, axis=0), np.std(x, axis=0)
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.config.clip, self.config.clip)

        # 转换为PyTorch张量
        x_tensor = torch.from_numpy(x)
        x_stamp_tensor = torch.from_numpy(x_stamp)

        return x_tensor, x_stamp_tensor


if __name__ == '__main__':
    # 测试数据集
    print("Testing SQLite dataset...")
    
    for data_type in ['train', 'val', 'test']:
        print(f"\n=== Testing {data_type} dataset ===")
        try:
            dataset = QlibDatasetSQLite(data_type=data_type)
            print(f"Dataset length: {len(dataset)}")
            
            if len(dataset) > 0:
                # 测试获取样本
                sample_x, sample_x_stamp = dataset[0]
                print(f"Sample feature shape: {sample_x.shape}")
                print(f"Sample time feature shape: {sample_x_stamp.shape}")
                print(f"Feature tensor stats: min={sample_x.min():.3f}, max={sample_x.max():.3f}, mean={sample_x.mean():.3f}")
            else:
                print("Dataset is empty.")
        except Exception as e:
            print(f"Error loading {data_type} dataset: {e}")
    
    print("\nDataset test completed!")