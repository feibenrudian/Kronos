import os
import pickle
import sqlite3
import numpy as np
import pandas as pd
from tqdm import trange

from config import Config


class QlibDataPreprocessorFromSQLite:
    """
    A class to handle the loading, processing, and splitting of financial data from SQLite database.
    """

    def __init__(self, sqlite_db_path=None):
        """Initializes the preprocessor with configuration and data fields."""
        self.config = Config()
        self.data_fields = ['open', 'close', 'high', 'low', 'volume', 'vwap']
        self.data = {}  # A dictionary to store processed data for each symbol.
        self.sqlite_db_path = sqlite_db_path or "/Users/dengmingfei/AI/Kronos/data/sqlite/stock_2023.db"

    def load_sqlite_data(self):
        """
        Loads raw data from SQLite database, processes it symbol by symbol, and stores
        it in the `self.data` attribute.
        """
        print("Loading and processing data from SQLite database...")
        
        # Connect to SQLite database
        conn = sqlite3.connect(self.sqlite_db_path)
        
        # Query to get all data from stock table
        query = """
        SELECT ts_code, trade_date, open, high, low, close, vol, amount
        FROM stock
        ORDER BY ts_code, trade_date
        """
        
        # Load data into DataFrame
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        # Convert trade_date to datetime
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        
        # Get unique symbols
        symbol_list = df['ts_code'].unique().tolist()
        
        print(f"Found {len(symbol_list)} symbols in the database")
        
        for i in trange(len(symbol_list), desc="Processing Symbols"):
            symbol = symbol_list[i]
            symbol_df = df[df['ts_code'] == symbol].copy()
            
            # Set datetime as index
            symbol_df = symbol_df.set_index('trade_date')
            symbol_df = symbol_df.drop('ts_code', axis=1)
            
            # Rename columns to match expected format
            symbol_df = symbol_df.rename(columns={
                'vol': 'volume',
                'amount': 'amt'
            })
            
            # Calculate vwap (Volume Weighted Average Price)
            # Using simple average of OHLC as approximation since we don't have tick data
            symbol_df['vwap'] = (symbol_df['open'] + symbol_df['high'] + 
                                symbol_df['low'] + symbol_df['close']) / 4
            
            # Rename volume back to vol for consistency with original code
            symbol_df['vol'] = symbol_df['volume']
            
            # Select final features in the order expected by the model
            symbol_df = symbol_df[self.config.feature_list]
            
            # Filter out symbols with insufficient data
            symbol_df = symbol_df.dropna()
            if len(symbol_df) < self.config.lookback_window + self.config.predict_window + 1:
                continue
            
            # Sort by date to ensure chronological order
            symbol_df = symbol_df.sort_index()
            
            self.data[symbol] = symbol_df

        print(f"Successfully processed {len(self.data)} symbols with sufficient data")

    def prepare_dataset(self):
        """
        Splits the loaded data into train, validation, and test sets and saves them to disk.
        """
        print("Splitting data into train, validation, and test sets...")
        train_data, val_data, test_data = {}, {}, {}

        symbol_list = list(self.data.keys())
        for i in trange(len(symbol_list), desc="Preparing Datasets"):
            symbol = symbol_list[i]
            symbol_df = self.data[symbol]

            # Define time ranges from config
            train_start, train_end = self.config.train_time_range
            val_start, val_end = self.config.val_time_range
            test_start, test_end = self.config.test_time_range

            # Convert to pandas Timestamp for comparison
            train_start = pd.Timestamp(train_start)
            train_end = pd.Timestamp(train_end)
            val_start = pd.Timestamp(val_start)
            val_end = pd.Timestamp(val_end)
            test_start = pd.Timestamp(test_start)
            test_end = pd.Timestamp(test_end)

            # Create boolean masks for each dataset split
            train_mask = (symbol_df.index >= train_start) & (symbol_df.index <= train_end)
            val_mask = (symbol_df.index >= val_start) & (symbol_df.index <= val_end)
            test_mask = (symbol_df.index >= test_start) & (symbol_df.index <= test_end)

            # Apply masks to create the final datasets
            train_data[symbol] = symbol_df[train_mask]
            val_data[symbol] = symbol_df[val_mask]
            test_data[symbol] = symbol_df[test_mask]

        # Save the datasets using pickle
        os.makedirs(self.config.dataset_path, exist_ok=True)
        with open(f"{self.config.dataset_path}/train_data.pkl", 'wb') as f:
            pickle.dump(train_data, f)
        with open(f"{self.config.dataset_path}/val_data.pkl", 'wb') as f:
            pickle.dump(val_data, f)
        with open(f"{self.config.dataset_path}/test_data.pkl", 'wb') as f:
            pickle.dump(test_data, f)

        print("Datasets prepared and saved successfully.")
        print(f"Train data: {len(train_data)} symbols")
        print(f"Validation data: {len(val_data)} symbols")
        print(f"Test data: {len(test_data)} symbols")

    def print_data_summary(self):
        """Print a summary of the loaded data."""
        if not self.data:
            print("No data loaded yet. Please run load_sqlite_data() first.")
            return
        
        print("\n=== Data Summary ===")
        print(f"Total symbols: {len(self.data)}")
        
        # Get date range
        all_dates = []
        for symbol_df in self.data.values():
            all_dates.extend(symbol_df.index.tolist())
        
        if all_dates:
            min_date = min(all_dates)
            max_date = max(all_dates)
            print(f"Date range: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
        
        # Show sample data
        sample_symbol = list(self.data.keys())[0]
        print(f"\nSample data for {sample_symbol}:")
        print(self.data[sample_symbol].head())
        print(f"\nData shape for {sample_symbol}: {self.data[sample_symbol].shape}")
        print(f"Features: {list(self.data[sample_symbol].columns)}")


if __name__ == '__main__':
    # This block allows the script to be run directly to perform data preprocessing.
    preprocessor = QlibDataPreprocessorFromSQLite()
    preprocessor.load_sqlite_data()
    preprocessor.print_data_summary()
    preprocessor.prepare_dataset()