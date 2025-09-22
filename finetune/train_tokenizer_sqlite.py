import os
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import logging
from config_sqlite import Config


class QlibDatasetSQLite(Dataset):
    """
    A PyTorch Dataset for handling SQLite financial time series data.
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
            self.n_samples = 100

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
                # 生成时间特征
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


class SimpleTokenizer(nn.Module):
    """
    简单的Tokenizer模型用于测试
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 输入维度：特征数量
        input_dim = len(config.feature_list)
        
        # 简单的编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, features)
        batch_size, seq_len, features = x.shape
        
        # 重塑为 (batch_size * seq_len, features)
        x_flat = x.view(-1, features)
        
        # 编码
        encoded = self.encoder(x_flat)
        
        # 解码
        decoded = self.decoder(encoded)
        
        # 重塑回原始形状
        decoded = decoded.view(batch_size, seq_len, features)
        
        return decoded


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def train_epoch(model, dataloader, optimizer, criterion, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    # 设置epoch种子
    if hasattr(dataloader.dataset, 'set_epoch_seed'):
        dataloader.dataset.set_epoch_seed(epoch)
    
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, (x, x_stamp) in enumerate(progress_bar):
        x = x.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        output = model(x)
        
        # 计算损失（重构损失）
        loss = criterion(output, x)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # 更新进度条
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for x, x_stamp in dataloader:
            x = x.to(device)
            
            output = model(x)
            loss = criterion(output, x)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    # 设置日志
    logger = setup_logging()
    
    # 加载配置
    config = Config()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 设置随机种子
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    
    # 创建数据集
    logger.info("Creating datasets...")
    train_dataset = QlibDatasetSQLite('train')
    val_dataset = QlibDatasetSQLite('val')
    
    # 检查数据集是否为空
    if len(train_dataset) == 0:
        logger.error("Training dataset is empty!")
        return
    
    if len(val_dataset) == 0:
        logger.warning("Validation dataset is empty!")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # 设置为0避免多进程问题
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    ) if len(val_dataset) > 0 else None
    
    # 创建模型
    logger.info("Creating model...")
    model = SimpleTokenizer(config).to(device)
    
    # 创建优化器和损失函数
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    # 训练循环
    logger.info("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(config.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch)
        
        # 验证
        val_loss = None
        if val_loader is not None:
            val_loss = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        # 记录日志
        if val_loss is not None:
            logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), config.tokenizer_path)
                logger.info(f"Saved best model with val loss: {val_loss:.4f}")
        else:
            logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}")
            # 如果没有验证集，保存最后一个epoch的模型
            if epoch == config.epochs - 1:
                torch.save(model.state_dict(), config.tokenizer_path)
                logger.info("Saved final model")
    
    logger.info("Training completed!")


if __name__ == '__main__':
    main()