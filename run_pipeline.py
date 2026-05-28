import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yaml
import warnings
from models.detect import detect_anomalies
from agent.graph import run_triage_agent

warnings.filterwarnings("ignore")

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_pipeline():
    config = load_config()
    channels = config['data']['channels']
    
    print("=== SATSENTINEL PIPELINE ===")
    print("Starting anomaly detection on test data...\n")
    
    all_anomalies = []
    
    for channel in channels:
        print(f"[{channel}] Running LSTM-AE inference...")
        try:
            is_anomaly, errors, threshold, test_windows = detect_anomalies(channel, return_all=True)
            
            # Find contiguous blocks of anomalies in the windows
            in_anomaly = False
            start_idx = 0
            
            for i, anom in enumerate(is_anomaly):
                if anom and not in_anomaly:
                    in_anomaly = True
                    start_idx = i
                elif not anom and in_anomaly:
                    in_anomaly = False
                    end_idx = i
                    
                    # Extract raw telemetry window (we use the first window in the sequence)
                    # For simplicity in this demo, just take the raw values from the start window
                    window_values = test_windows[start_idx].flatten().tolist()
                    peak_error = float(max(errors[start_idx:end_idx]))
                    
                    all_anomalies.append({
                        "channel": channel,
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "duration": end_idx - start_idx,
                        "window_values": window_values,
                        "peak_error": peak_error,
                        "threshold": float(threshold)
                    })
                    
            if in_anomaly:
                end_idx = len(is_anomaly)
                window_values = test_windows[start_idx].flatten().tolist()
                peak_error = float(max(errors[start_idx:end_idx]))
                all_anomalies.append({
                    "channel": channel,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "duration": end_idx - start_idx,
                    "window_values": window_values,
                    "peak_error": peak_error,
                    "threshold": float(threshold)
                })
                
        except Exception as e:
            print(f"Failed to process {channel}: {e}")

    print(f"\nTotal anomaly windows detected across all channels: {len(all_anomalies)}")
    
    if not all_anomalies:
        print("No anomalies detected. Exiting.")
        return
        
    print("\nStarting Agentic Triage Layer...")
    
    triage_results = []
    
    for i, anom in enumerate(all_anomalies):
        print(f"Triaging anomaly {i+1}/{len(all_anomalies)} on {anom['channel']} (Peak Error: {anom['peak_error']:.2f})")
        
        result = run_triage_agent(
            channel=anom['channel'],
            window=anom['window_values'],
            reconstruction_error=anom['peak_error'],
            error_threshold=anom['threshold']
        )
        
        triage_results.append({
            "channel": anom['channel'],
            "severity": result.get("severity", "UNKNOWN"),
            "classification": result.get("anomaly_classification", "UNKNOWN")
        })
        
    print("\n=== PIPELINE SUMMARY ===")
    print(f"Total Anomalies Triaged: {len(triage_results)}")
    
    severities = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNKNOWN": 0}
    for r in triage_results:
        s = r["severity"]
        if s in severities:
            severities[s] += 1
        else:
            severities["UNKNOWN"] += 1
            
    print("\nSeverity Breakdown:")
    for k, v in severities.items():
        if v > 0:
            print(f"  {k}: {v}")
            
    print("\nReports saved to artifacts/reports/")

if __name__ == "__main__":
    run_pipeline()
