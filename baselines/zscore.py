import numpy as np
import pandas as pd
import os

def detect_zscore(channel_data, threshold=3, window_size=100):
    """
    Flag points where |z-score| > 3 using a rolling window.
    channel_data: shape (N, 1) or (N,) array of raw telemetry values.
    Returns: point-level boolean anomaly flags.
    """
    series = pd.Series(channel_data.flatten())
    
    # Rolling mean and std
    rolling_mean = series.rolling(window=window_size, min_periods=1).mean()
    rolling_std = series.rolling(window=window_size, min_periods=1).std()
    
    # Avoid division by zero
    rolling_std = rolling_std.replace(0, 1e-6)
    
    z_scores = np.abs((series - rolling_mean) / rolling_std)
    
    anomalies = z_scores > threshold
    return anomalies.values
