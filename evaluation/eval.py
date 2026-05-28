import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from baselines.zscore import detect_zscore
from baselines.iforest import detect_iforest
from models.detect import detect_anomalies, convert_windows_to_points
import yaml
import time
from agent.graph import run_triage_agent

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_ground_truth(channel, total_len):
    """
    Returns boolean array of ground truth anomalies for a channel.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    labels_file = os.path.join(base_dir, "data", "labeled_anomalies.csv")
    
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"{labels_file} not found.")
        
    df = pd.read_csv(labels_file)
    row = df[df['chan_id'] == channel]
    
    gt = np.zeros(total_len, dtype=bool)
    if not row.empty:
        anomalies = eval(row.iloc[0]['anomaly_sequences'])
        for start, end in anomalies:
            # Clip end to total_len just in case
            end = min(end, total_len)
            gt[start:end] = True
            
    return gt

def apply_point_adjust(gt, pred):
    """
    Point-adjust evaluation: if any point in a labeled anomaly window is detected, 
    the entire window counts as detected.
    """
    adjusted_pred = np.copy(pred)
    
    # Find connected components in gt (true anomaly windows)
    # This is a simple way to find contiguous blocks of True
    in_anomaly = False
    start_idx = 0
    for i in range(len(gt)):
        if gt[i] and not in_anomaly:
            in_anomaly = True
            start_idx = i
        elif not gt[i] and in_anomaly:
            in_anomaly = False
            end_idx = i
            
            # If there's any True in pred within [start_idx, end_idx], mark all as True
            if np.any(pred[start_idx:end_idx]):
                adjusted_pred[start_idx:end_idx] = True
                
    # Handle case where anomaly goes to the end of the array
    if in_anomaly:
        if np.any(pred[start_idx:]):
            adjusted_pred[start_idx:] = True
            
    return adjusted_pred

def compute_metrics(gt, pred):
    adj_pred = apply_point_adjust(gt, pred)
    
    precision = precision_score(gt, adj_pred, zero_division=0)
    recall = recall_score(gt, adj_pred, zero_division=0)
    f1 = f1_score(gt, adj_pred, zero_division=0)
    
    fp = np.sum(adj_pred & ~gt)
    tn = np.sum(~adj_pred & ~gt)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # True positives (how many true windows were caught)
    # We can just count the number of anomalies caught by looking at the adjusted predictions
    
    return precision, recall, f1, far

def evaluate_all():
    config = load_config()
    channels = config['data']['channels']
    window_size = config['data']['window_size']
    stride = config['data']['stride_test']
    
    results = []
    
    for channel in channels:
        print(f"Evaluating channel {channel}...")
        
        # We need the length of the test data
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        test_data_path = os.path.join(base_dir, "data", "test", f"{channel}.npy")
        if not os.path.exists(test_data_path):
            print(f"Test data for {channel} not found, skipping.")
            continue
            
        test_data = np.load(test_data_path)[:, 0]
        total_len = len(test_data)
        
        gt = get_ground_truth(channel, total_len)
        
        # 1. Evaluate LSTM-AE
        try:
            window_anomalies, _, _, _ = detect_anomalies(channel, return_all=True)
            lstm_preds = convert_windows_to_points(window_anomalies, total_len, window_size, stride)
            p_lstm, r_lstm, f1_lstm, far_lstm = compute_metrics(gt, lstm_preds)
        except Exception as e:
            print(f"LSTM evaluation failed for {channel}: {e}")
            p_lstm = r_lstm = f1_lstm = far_lstm = 0.0
            
        # 2. Evaluate Z-score
        z_preds = detect_zscore(test_data)
        _, _, f1_z, _ = compute_metrics(gt, z_preds)
        
        # 3. Evaluate IForest
        try:
            iforest_windows = detect_iforest(channel, config)
            iforest_preds = convert_windows_to_points(iforest_windows, total_len, window_size, stride)
            _, _, f1_if, _ = compute_metrics(gt, iforest_preds)
        except Exception as e:
            print(f"IForest evaluation failed for {channel}: {e}")
            f1_if = 0.0
            
        results.append({
            "channel": channel,
            "precision_lstm": p_lstm,
            "recall_lstm": r_lstm,
            "f1_lstm": f1_lstm,
            "far_lstm": far_lstm,
            "f1_zscore": f1_z,
            "f1_iforest": f1_if,
            "n_anomalies_true": int(np.sum(gt)) # Roughly points
        })
        
    df = pd.DataFrame(results)
    
    results_dir = os.path.join(base_dir, "artifacts", "results")
    os.makedirs(results_dir, exist_ok=True)
    df.to_csv(os.path.join(results_dir, "evaluation_report.csv"), index=False)
    
    print("\n=== EVALUATION RESULTS ===")
    print(df[['channel', 'f1_lstm', 'f1_zscore', 'f1_iforest']].to_string(index=False))
    print(f"\nAverage LSTM F1: {df['f1_lstm'].mean():.4f}")
    
    return df

def test_triage_latency_and_consistency():
    """
    Test triage quality metrics: classification consistency and latency.
    Runs 5 identical inputs to check severity variance and measures time.
    """
    print("\nTesting triage agent latency and consistency...")
    # Dummy data
    channel = "P-1"
    window = [0.0]*100 + [5.0]*10 + [0.0]*100 # Artificial spike
    reconstruction_error = 2.5
    error_threshold = 1.0
    
    latencies = []
    severities = []
    
    for i in range(5):
        start_time = time.time()
        result = run_triage_agent(channel, window, reconstruction_error, error_threshold)
        latencies.append(time.time() - start_time)
        severities.append(result.get("severity", "UNKNOWN"))
        
    avg_latency = np.mean(latencies)
    severity_variance = len(set(severities)) # Number of unique severities returned
    
    metrics = {
        "avg_latency_seconds": avg_latency,
        "severities_returned": severities,
        "unique_severities_count": severity_variance
    }
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "artifacts", "results")
    os.makedirs(results_dir, exist_ok=True)
    
    with open(os.path.join(results_dir, "triage_eval.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Average latency: {avg_latency:.2f}s")
    print(f"Severities returned: {severities}")
    
if __name__ == "__main__":
    evaluate_all()
    test_triage_latency_and_consistency()
