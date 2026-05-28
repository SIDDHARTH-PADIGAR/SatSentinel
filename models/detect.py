import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader

from models.autoencoder import LSTMAutoencoder
from data.dataset import TelemetryDataset, load_and_preprocess_data

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def compute_reconstruction_errors(model, dataloader, device):
    model.eval()
    errors = []
    criterion = torch.nn.MSELoss(reduction='none')
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            reconstruction = model(batch)
            # Compute MSE per window
            # batch shape: (batch_size, window_size, 1)
            loss = criterion(reconstruction, batch)
            # Average over seq_len and features to get 1 error per window
            window_errors = loss.mean(dim=(1, 2)).cpu().numpy()
            errors.extend(window_errors)
            
    return np.array(errors)

def get_train_threshold(model, channel, config, device):
    """Computes mean + 3*std of reconstruction errors on the TRAINING set."""
    windows = load_and_preprocess_data(channel, is_train=True)
    dataset = TelemetryDataset(windows, config['data']['window_size'])
    dataloader = DataLoader(dataset, batch_size=config['model']['batch_size'], shuffle=False)
    
    errors = compute_reconstruction_errors(model, dataloader, device)
    
    mean = np.mean(errors)
    std = np.std(errors)
    threshold = mean + config['model']['threshold_multiplier'] * std
    return threshold, errors

def smooth_errors(errors, span=10):
    """Exponentially weighted moving average."""
    return pd.Series(errors).ewm(span=span).mean().values

def detect_anomalies(channel, model=None, return_all=False):
    """
    Runs detection for a single channel on the TEST set.
    Returns window-level anomalies, errors, and threshold.
    """
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model is None:
        model = LSTMAutoencoder(
            input_size=1,
            hidden_size=config['model']['hidden_size'],
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout'],
            window_size=config['data']['window_size']
        ).to(device)
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "artifacts", "checkpoints", "best_model.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Please train first.")
        model.load_state_dict(torch.load(model_path, map_location=device))
        
    # 1. Get threshold from training set
    threshold, _ = get_train_threshold(model, channel, config, device)
    
    # 2. Get errors on test set
    test_windows = load_and_preprocess_data(channel, is_train=False)
    test_dataset = TelemetryDataset(test_windows, config['data']['window_size'])
    test_dataloader = DataLoader(test_dataset, batch_size=config['model']['batch_size'], shuffle=False)
    
    raw_errors = compute_reconstruction_errors(model, test_dataloader, device)
    
    # 3. Smooth errors
    smoothed_errors = smooth_errors(raw_errors, span=config['model']['ema_span'])
    
    # 4. Thresholding
    is_anomaly = smoothed_errors > threshold
    
    if return_all:
        return is_anomaly, smoothed_errors, threshold, test_windows
    return is_anomaly

def convert_windows_to_points(window_anomalies, total_points, window_size, stride):
    """
    Converts window-level flags back to point-level flags by majority vote.
    """
    point_votes = np.zeros(total_points)
    point_counts = np.zeros(total_points)
    
    for i, is_anom in enumerate(window_anomalies):
        start = i * stride
        end = start + window_size
        point_votes[start:end] += int(is_anom)
        point_counts[start:end] += 1
        
    # Majority vote: if > 50% of windows containing this point say it's an anomaly
    # Avoid division by zero
    point_counts[point_counts == 0] = 1
    point_probs = point_votes / point_counts
    point_anomalies = point_probs > 0.5
    return point_anomalies
