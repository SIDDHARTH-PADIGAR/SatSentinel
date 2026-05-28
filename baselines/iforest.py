import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import IsolationForest
from data.dataset import load_and_preprocess_data

def detect_iforest(channel, config):
    """
    Runs IsolationForest on raw windows for a channel.
    Returns: window-level boolean anomaly flags.
    """
    # 1. Train IForest on training data
    train_windows = load_and_preprocess_data(channel, is_train=True)
    # IForest expects 2D data: (n_samples, n_features)
    # We flatten the (window_size, 1) to just (window_size)
    X_train = train_windows.reshape(train_windows.shape[0], -1)
    
    clf = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    clf.fit(X_train)
    
    # 2. Predict on test data
    test_windows = load_and_preprocess_data(channel, is_train=False)
    X_test = test_windows.reshape(test_windows.shape[0], -1)
    
    # Predict returns 1 for inliers, -1 for outliers
    preds = clf.predict(X_test)
    
    # Convert to boolean flags: True if anomaly (-1)
    is_anomaly = preds == -1
    return is_anomaly
