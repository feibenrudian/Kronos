import os

class Config:
    """
    Configuration class for SQLite data training.
    Adjusted for the actual data range in the SQLite database.
    """

    def __init__(self):
        # =================================================================
        # Data & Feature Parameters
        # =================================================================
        # SQLite数据库路径
        self.sqlite_data_path = "/Users/dengmingfei/AI/Kronos/data/sqlite/stock_2023.db"
        self.instrument = 'custom_sqlite'

        # 根据实际数据调整时间范围 (2022-11-01 到 2023-12-29)
        self.dataset_begin_time = "2022-11-01"
        self.dataset_end_time = '2023-12-29'

        # 调整滑动窗口参数以适应较短的数据
        self.lookback_window = 20  # 减少到20天
        self.predict_window = 5   # 减少到5天
        self.max_context = 512    # 最大上下文长度

        # 特征列表
        self.feature_list = ['open', 'high', 'low', 'close', 'vol', 'amt']
        # 时间特征
        self.time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']

        # =================================================================
        # Dataset Splitting & Paths
        # =================================================================
        # 根据实际数据范围调整时间分割
        self.train_time_range = ["2022-11-01", "2023-06-30"]
        self.val_time_range = ["2023-07-01", "2023-10-31"]
        self.test_time_range = ["2023-11-01", "2023-12-29"]
        self.backtest_time_range = ["2023-11-01", "2023-12-29"]

        # 数据集保存路径
        self.dataset_path = "./data/processed_datasets"

        # =================================================================
        # Training Hyperparameters
        # =================================================================
        self.clip = 5.0  # 标准化数据的裁剪值

        self.epochs = 5  # 减少epoch数量用于测试
        self.log_interval = 10  # 每N个batch记录一次
        self.batch_size = 8  # 减少batch size

        # 减少每个epoch的样本数量
        self.n_train_iter = 100 * self.batch_size
        self.n_val_iter = 50 * self.batch_size

        # 学习率
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        self.tokenizer_learning_rate = 2e-4
        self.predictor_learning_rate = 4e-5

        # 梯度累积
        self.accumulation_steps = 1

        # AdamW优化器参数
        self.adam_beta1 = 0.9
        self.adam_beta2 = 0.95
        self.adam_weight_decay = 0.1

        # 随机种子
        self.seed = 42

        # =================================================================
        # Experiment Logging & Saving
        # =================================================================
        self.use_comet = False  # 关闭Comet ML用于测试
        self.comet_config = {
            "api_key": "YOUR_COMET_API_KEY",
            "project_name": "Kronos-SQLite-Test",
            "workspace": "your_comet_workspace"
        }
        self.comet_tag = 'sqlite_test'
        self.comet_name = 'sqlite_test'

        # 模型保存路径
        self.save_path = "./outputs/models"
        self.tokenizer_path = f"{self.save_path}/tokenizer.pth"
        self.tokenizer_save_folder_name = 'sqlite_tokenizer_test'
        self.predictor_save_folder_name = 'sqlite_predictor_test'
        self.backtest_save_folder_name = 'sqlite_backtest_test'

        # 回测结果路径
        self.backtest_result_path = "./outputs/backtest_results"

        # =================================================================
        # Model & Checkpoint Paths
        # =================================================================
        # 使用Hugging Face Hub上的预训练模型（如果可用）
        # 或者设置为本地路径
        self.pretrained_tokenizer_path = "microsoft/DialoGPT-medium"  # 临时使用一个可用的模型进行测试
        self.pretrained_predictor_path = "microsoft/DialoGPT-medium"  # 临时使用一个可用的模型进行测试

        # 微调后的模型路径
        self.finetuned_tokenizer_path = f"{self.save_path}/{self.tokenizer_save_folder_name}/checkpoints/best_model"
        self.finetuned_predictor_path = f"{self.save_path}/{self.predictor_save_folder_name}/checkpoints/best_model"

        # =================================================================
        # Backtesting Parameters
        # =================================================================
        self.backtest_n_symbol_hold = 20  # 减少持有股票数量
        self.backtest_n_symbol_drop = 2
        self.backtest_hold_thresh = 3
        self.inference_T = 0.6
        self.inference_top_p = 0.9
        self.inference_top_k = 0
        self.inference_sample_count = 5
        self.backtest_batch_size = 100  # 减少batch size
        self.backtest_benchmark = "SH000300"  # 使用沪深300作为基准

    def _set_benchmark(self, instrument):
        dt_benchmark = {
            'csi800': "SH000906",
            'csi1000': "SH000852",
            'csi300': "SH000300",
            'custom_sqlite': "SH000300",
        }
        if instrument in dt_benchmark:
            return dt_benchmark[instrument]
        else:
            return "SH000300"  # 默认使用沪深300