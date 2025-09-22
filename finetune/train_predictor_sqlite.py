import os
import sys
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging

# 添加项目根目录到路径
sys.path.append('../')

from config_sqlite import Config
from test_sqlite_dataset import QlibDatasetSQLite


class SimplePredictor(nn.Module):
    """
    简化的预测器模型，用于测试SQLite数据
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 输入维度：特征数量
        input_dim = len(config.feature_list)
        time_dim = len(config.time_feature_list)
        
        # 特征编码器
        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64)
        )
        
        # 时间特征编码器
        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # LSTM层用于序列建模
        self.lstm = nn.LSTM(
            input_size=64 + 16,  # feature_dim + time_dim
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 预测头
        self.predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)  # 预测下一期收益
        )
        
    def forward(self, x, x_stamp):
        """
        前向传播
        Args:
            x: (batch_size, seq_len, feature_dim)
            x_stamp: (batch_size, seq_len, time_feature_dim)
        Returns:
            predictions: (batch_size, 1)
        """
        batch_size, seq_len, _ = x.shape
        
        # 编码特征
        x_encoded = self.feature_encoder(x)  # (batch_size, seq_len, 64)
        x_stamp_encoded = self.time_encoder(x_stamp)  # (batch_size, seq_len, 16)
        
        # 拼接特征
        combined = torch.cat([x_encoded, x_stamp_encoded], dim=-1)  # (batch_size, seq_len, 80)
        
        # LSTM处理序列
        lstm_out, _ = self.lstm(combined)  # (batch_size, seq_len, 128)
        
        # 使用最后一个时间步的输出进行预测
        last_output = lstm_out[:, -1, :]  # (batch_size, 128)
        
        # 预测
        prediction = self.predictor(last_output)  # (batch_size, 1)
        
        return prediction


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('predictor_training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def create_target(x):
    """
    创建预测目标：下一期的收益率
    Args:
        x: (batch_size, seq_len, feature_dim) - 特征数据
    Returns:
        target: (batch_size, 1) - 下一期收益率
    """
    # 假设close价格在第4列（索引3）
    close_prices = x[:, :, 3]  # (batch_size, seq_len)
    
    # 计算收益率：(price_t - price_t-1) / price_t-1
    # 使用最后两个时间步计算收益率
    if close_prices.shape[1] >= 2:
        current_price = close_prices[:, -1]  # 最后一个价格
        prev_price = close_prices[:, -2]    # 倒数第二个价格
        returns = (current_price - prev_price) / (prev_price + 1e-8)
        return returns.unsqueeze(1)  # (batch_size, 1)
    else:
        # 如果序列长度不足，返回零
        return torch.zeros(close_prices.shape[0], 1, device=close_prices.device)


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, logger):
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
        x_stamp = x_stamp.to(device)
        
        # 创建目标
        target = create_target(x)
        
        optimizer.zero_grad()
        
        # 前向传播
        prediction = model(x, x_stamp)
        
        # 计算损失
        loss = criterion(prediction, target)
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # 更新进度条
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 记录详细日志
        if batch_idx % 50 == 0:
            logger.info(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, dataloader, criterion, device, logger):
    """验证模型"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for x, x_stamp in dataloader:
            x = x.to(device)
            x_stamp = x_stamp.to(device)
            
            # 创建目标
            target = create_target(x)
            
            # 前向传播
            prediction = model(x, x_stamp)
            
            # 计算损失
            loss = criterion(prediction, target)
            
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
    
    # 创建数据集
    logger.info("Creating datasets...")
    try:
        train_dataset = QlibDatasetSQLite('train')
        val_dataset = QlibDatasetSQLite('val')
        
        logger.info(f"Train dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")
        
        # 检查数据集是否为空
        if len(train_dataset) == 0:
            logger.error("Training dataset is empty!")
            return
        
        if len(val_dataset) == 0:
            logger.warning("Validation dataset is empty!")
            val_dataset = None
    
    except Exception as e:
        logger.error(f"Error creating datasets: {e}")
        return
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # 设置为0避免多进程问题
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )
    
    # 创建模型
    logger.info("Creating model...")
    model = SimplePredictor(config).to(device)
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # 创建优化器和损失函数
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.learning_rate, 
        weight_decay=config.weight_decay
    )
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    # 创建保存目录
    save_dir = os.path.join(config.save_path, 'predictor_sqlite')
    os.makedirs(save_dir, exist_ok=True)
    
    # 训练循环
    logger.info("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(config.epochs):
        epoch_start_time = time.time()
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, logger)
        
        # 验证
        val_loss = None
        if val_loader is not None:
            val_loss = validate(model, val_loader, criterion, device, logger)
        
        # 更新学习率
        scheduler.step()
        
        # 记录日志
        epoch_time = time.time() - epoch_start_time
        if val_loss is not None:
            logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Time: {epoch_time:.2f}s")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = os.path.join(save_dir, 'best_model.pth')
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss,
                    'config': config.__dict__
                }, model_path)
                logger.info(f"Saved best model with val loss: {val_loss:.4f}")
        else:
            logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Time: {epoch_time:.2f}s")
            # 如果没有验证集，保存最后一个epoch的模型
            if epoch == config.epochs - 1:
                model_path = os.path.join(save_dir, 'final_model.pth')
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'config': config.__dict__
                }, model_path)
                logger.info("Saved final model")
    
    logger.info("Training completed!")
    
    # 保存训练总结
    summary = {
        'total_epochs': config.epochs,
        'final_train_loss': train_loss,
        'best_val_loss': best_val_loss if val_loss is not None else None,
        'model_parameters': total_params,
        'device': str(device),
        'config': config.__dict__
    }
    
    summary_path = os.path.join(save_dir, 'training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    
    logger.info(f"Training summary saved to {summary_path}")


if __name__ == '__main__':
    main()