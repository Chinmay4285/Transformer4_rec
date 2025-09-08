#!/usr/bin/env python3
"""
Simple training script for Transformer4Rec demo.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm

class SimpleRecommendationDataset(Dataset):
    """Simple dataset for demo training."""
    
    def __init__(self, csv_path, max_seq_len=20):
        self.data = pd.read_csv(csv_path)
        self.max_seq_len = max_seq_len
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Parse input sequence
        input_ids = eval(row['input_ids'])  # Convert string back to list
        target = row['target']
        
        # Convert to tensors
        input_tensor = torch.tensor(input_ids, dtype=torch.long)
        target_tensor = torch.tensor(target, dtype=torch.long)
        
        return input_tensor, target_tensor

class SimpleTransformerModel(nn.Module):
    """Simple transformer model for demo."""
    
    def __init__(self, vocab_size, embed_dim=64, num_heads=4, num_layers=2, max_seq_len=20):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.item_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim, vocab_size)
        
        print(f"Model created with {sum(p.numel() for p in self.parameters()):,} parameters")
    
    def forward(self, x):
        batch_size, seq_len = x.shape
        
        # Create position indices
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # Embeddings
        item_emb = self.item_embedding(x)
        pos_emb = self.pos_embedding(positions)
        embeddings = item_emb + pos_emb
        
        # Create causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        causal_mask = causal_mask.to(x.device)
        
        # Transformer
        output = self.transformer(embeddings, mask=causal_mask)
        
        # Get last position for next-item prediction
        logits = self.output_proj(output[:, -1, :])  # [batch_size, vocab_size]
        
        return logits

def train_model():
    """Train the simple model."""
    print("Starting training...")
    
    # Load metadata
    with open("data/splits/preprocessing_metadata.pkl", 'rb') as f:
        metadata = pickle.load(f)
    
    vocab_size = metadata['vocab_sizes']['item_id']
    print(f"Vocabulary size: {vocab_size}")
    
    # Create datasets
    train_dataset = SimpleRecommendationDataset("data/splits/train.csv")
    val_dataset = SimpleRecommendationDataset("data/splits/val.csv")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SimpleTransformerModel(vocab_size=vocab_size)
    model.to(device)
    
    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Training loop
    num_epochs = 3
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Training
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (inputs, targets) in enumerate(train_pbar):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc="Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print(f"Val Accuracy: {accuracy:.2f}%")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'vocab_size': vocab_size
            }, "models/simple_model.pt")
            print("Model saved!")
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")

def main():
    """Main function."""
    os.makedirs("models", exist_ok=True)
    train_model()

if __name__ == "__main__":
    main()