import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
import yaml
from tqdm import tqdm

from models.autoencoder import LSTMAutoencoder
from data.dataset import TelemetryDataset, load_and_preprocess_data

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_model():
    config = load_config()
    channels = config['data']['channels']
    window_size = config['data']['window_size']
    epochs = config['model']['epochs']
    batch_size = config['model']['batch_size']
    lr = config['model']['lr']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoints_dir = os.path.join(base_dir, "artifacts", "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    writer = SummaryWriter(log_dir=os.path.join(base_dir, "runs", "lstm_autoencoder"))
    
    # We will train one unified model across all specified channels
    # Or train one model per channel? 
    # Prompt says: "Use ALL channels for training the autoencoder, evaluate per-channel."
    # So we combine the sliding windows from all channels into one massive training set.
    
    all_train_windows = []
    print("Loading data across all channels...")
    for ch in channels:
        try:
            windows = load_and_preprocess_data(ch, is_train=True)
            all_train_windows.append(windows)
        except Exception as e:
            print(f"Skipping channel {ch}: {e}")
            
    if not all_train_windows:
        print("No training data found. Please run download_data.py first.")
        return
        
    import numpy as np
    all_train_windows = np.concatenate(all_train_windows, axis=0)
    dataset = TelemetryDataset(all_train_windows, window_size)
    
    # Validation split (10%)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = LSTMAutoencoder(
        input_size=1,
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout'],
        window_size=window_size
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_val_loss = float('inf')
    best_model_path = os.path.join(checkpoints_dir, "best_model.pt")
    
    print(f"Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            batch = batch.to(device)
            optimizer.zero_grad()
            
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                batch = batch.to(device)
                reconstruction = model(batch)
                loss = criterion(reconstruction, batch)
                val_loss += loss.item() * batch.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        scheduler.step(val_loss)
        
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"-> Saved new best model (val_loss: {val_loss:.6f})")
            
    writer.close()
    print("Training complete!")

if __name__ == "__main__":
    train_model()
