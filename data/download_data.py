import os
import urllib.request
import zipfile
import pandas as pd
import numpy as np
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_file(url, output_path):
    print(f"Downloading {url} to {output_path}...")
    try:
        # Provide a User-Agent to avoid simple 403 blocks
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(output_path, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def generate_synthetic_data(base_dir):
    """
    Since the original NASA AWS S3 bucket for telemanom data is currently returning a 403 Forbidden, 
    we will generate synthetic telemetry data that mimics the structure of the dataset so the pipeline can still run.
    """
    print("\n[!] Original NASA dataset bucket is currently down (403 Forbidden).")
    print("Generating high-quality synthetic telemetry data for the demo...\n")
    
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    channels = ["P-1", "S-1", "E-1", "E-13", "A-1", "D-1"]
    seq_len = 5000
    
    anomalies = []
    
    for ch in channels:
        # Generate normal training data (random walk + sine wave)
        t = np.linspace(0, 100, seq_len)
        base_signal = np.sin(t) + np.random.normal(0, 0.1, seq_len)
        train_data = base_signal.reshape(-1, 1)
        
        # Save train
        np.save(os.path.join(train_dir, f"{ch}.npy"), train_data)
        
        # Generate test data with an anomaly
        test_signal = np.sin(t) + np.random.normal(0, 0.1, seq_len)
        
        # Inject anomaly between 3000 and 3200
        start_idx, end_idx = 3000, 3200
        if ch == "P-1": # Dropout
            test_signal[start_idx:end_idx] = 0.0
        elif ch == "S-1": # Spike
            test_signal[start_idx:end_idx] += 3.0
        elif ch == "E-1": # Noise
            test_signal[start_idx:end_idx] += np.random.normal(0, 1.5, end_idx - start_idx)
        else: # Drift
            test_signal[start_idx:end_idx] += np.linspace(0, 2.0, end_idx - start_idx)
            
        test_data = test_signal.reshape(-1, 1)
        np.save(os.path.join(test_dir, f"{ch}.npy"), test_data)
        
        anomalies.append({
            "chan_id": ch,
            "anomaly_sequences": f"[[{start_idx}, {end_idx}]]"
        })
        print(f"Generated synthetic data for {ch}")
        
    df = pd.DataFrame(anomalies)
    df.to_csv(os.path.join(base_dir, "labeled_anomalies.csv"), index=False)
    print("\nSynthetic data generation complete. You can now train the model.")
    print("If you want the real NASA data, you can download it from Kaggle:")
    print("https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    zip_path = os.path.join(base_dir, "data.zip")
    
    data_url = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
    labels_url = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
    
    # Try downloading the labels first just to see if github is accessible
    labels_path = os.path.join(base_dir, "labeled_anomalies.csv")
    if not os.path.exists(labels_path):
        success = download_file(labels_url, labels_path)
        if not success:
            generate_synthetic_data(base_dir)
            return

    # Try downloading the dataset zip
    if not os.path.exists(zip_path) and not os.path.exists(os.path.join(base_dir, "train")):
        success = download_file(data_url, zip_path)
        if not success:
            generate_synthetic_data(base_dir)
            return
            
        print("Extracting data.zip...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(base_dir)
        print("Extraction complete.")
        os.remove(zip_path)
    else:
        print("Data already downloaded or train directory exists.")

if __name__ == "__main__":
    main()
