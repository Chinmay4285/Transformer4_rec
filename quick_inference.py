#!/usr/bin/env python3
"""
Quick inference script to demonstrate model predictions.
"""

import torch
import pickle
import pandas as pd
from simple_training import SimpleTransformerModel

def load_model_and_metadata():
    """Load trained model and metadata."""
    # Load model checkpoint
    checkpoint = torch.load("models/simple_model.pt", map_location='cpu')
    
    # Load metadata
    with open("data/splits/preprocessing_metadata.pkl", 'rb') as f:
        metadata = pickle.load(f)
    
    # Create and load model
    vocab_size = metadata['vocab_sizes']['item_id']
    model = SimpleTransformerModel(vocab_size=vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, metadata, checkpoint

def generate_recommendations(model, input_sequence, metadata, top_k=5):
    """Generate top-k recommendations for a given input sequence."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Prepare input
    input_tensor = torch.tensor([input_sequence], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=-1)
        top_items = torch.topk(probabilities, top_k, dim=-1)
    
    return top_items.indices[0].cpu().tolist(), top_items.values[0].cpu().tolist()

def main():
    """Demo inference."""
    print("Loading model and generating recommendations...")
    
    # Load model
    model, metadata, checkpoint = load_model_and_metadata()
    print(f"Model loaded from epoch {checkpoint['epoch']} with val loss {checkpoint['val_loss']:.4f}")
    
    # Load some test data for demo
    test_df = pd.read_csv("data/splits/test.csv")
    
    # Take first few examples
    for i in range(3):
        row = test_df.iloc[i]
        input_seq = eval(row['input_ids'])  # Convert string back to list
        actual_target = row['target']
        
        print(f"\nExample {i+1}:")
        print(f"Input sequence: {input_seq}")
        print(f"Actual next item: {actual_target}")
        
        # Generate recommendations
        rec_items, rec_probs = generate_recommendations(model, input_seq, metadata, top_k=5)
        
        print("Top 5 recommendations:")
        for j, (item, prob) in enumerate(zip(rec_items, rec_probs)):
            marker = " <- CORRECT!" if item == actual_target else ""
            print(f"  {j+1}. Item {item} (prob: {prob:.4f}){marker}")

if __name__ == "__main__":
    main()