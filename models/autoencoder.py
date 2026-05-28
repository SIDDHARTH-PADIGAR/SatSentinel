import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2, window_size=250):
        super(LSTMAutoencoder, self).__init__()
        self.window_size = window_size
        self.hidden_size = hidden_size
        
        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout
        )
        
        # Decoder
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout
        )
        
        # Output layer (TimeDistributed equivalent)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        
        # ENCODER
        # We only care about the final hidden state to encode the sequence
        # h_n shape: (num_layers, batch_size, hidden_size)
        _, (h_n, _) = self.encoder_lstm(x)
        
        # Get the hidden state from the last layer of the LSTM
        last_hidden = h_n[-1] # shape: (batch_size, hidden_size)
        
        # DECODER
        # Repeat the hidden vector window_size times
        # Shape becomes: (batch_size, seq_len, hidden_size)
        repeated_hidden = last_hidden.unsqueeze(1).repeat(1, self.window_size, 1)
        
        # Pass through decoder LSTM
        decoder_out, _ = self.decoder_lstm(repeated_hidden)
        
        # Pass through linear layer
        # Output shape: (batch_size, seq_len, input_size)
        reconstruction = self.output_layer(decoder_out)
        
        return reconstruction
