import os
import yaml
import numpy as np
import pickle
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class TelemetryDataset(Dataset):
    def __init__(self, data, window_size):
        """
        data: shape (N, seq_len, 1)
        """
        self.data = torch.FloatTensor(data)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]

def create_sliding_windows(data, window_size, stride):
    """
    data: shape (N, 1)
    returns: shape (num_windows, window_size, 1)
    """
    windows = []
    for i in range(0, len(data) - window_size + 1, stride):
        windows.append(data[i : i + window_size])
    return np.array(windows)

def load_and_preprocess_data(channel, config_path="configs/config.yaml", is_train=True):
    """
    Loads raw data, fits/applies scaler, creates sliding windows.
    """
    config = load_config(config_path)
    window_size = config['data']['window_size']
    stride = config['data']['stride_train'] if is_train else config['data']['stride_test']
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    split = "train" if is_train else "test"
    data_path = os.path.join(base_dir, "data", split, f"{channel}.npy")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}. Please run download_data.py first.")
        
    # Data is usually shape (N, num_features). We only take the first feature (the actual telemetry).
    # Some channels might have commands encoded as additional features, but telemanom typically 
    # uses just the first column for the signal if univariate. We'll use just the first column.
    raw_data = np.load(data_path)[:, 0].reshape(-1, 1)
    
    scaler_dir = os.path.join(base_dir, "artifacts", "scalers")
    os.makedirs(scaler_dir, exist_ok=True)
    scaler_path = os.path.join(scaler_dir, f"{channel}_scaler.pkl")
    
    scaler = StandardScaler()
    
    if is_train:
        normalized_data = scaler.fit_transform(raw_data)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    else:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found for {channel}. Must train first.")
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        normalized_data = scaler.transform(raw_data)
        
    windows = create_sliding_windows(normalized_data, window_size, stride)
    return windows

def get_dataloader(channel, config_path="configs/config.yaml", is_train=True):
    config = load_config(config_path)
    batch_size = config['model']['batch_size']
    
    windows = load_and_preprocess_data(channel, config_path, is_train)
    dataset = TelemetryDataset(windows, config['data']['window_size'])
    
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=is_train
    )
    return dataloader
