#!/usr/bin/env python3
"""
Simple preprocessing script for demo dataset.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
from sklearn.preprocessing import LabelEncoder

def load_data():
    """Load the demo data."""
    print("Loading demo dataset...")
    
    ratings_df = pd.read_csv("data/processed/amazon_electronics_ratings.csv")
    metadata_df = pd.read_csv("data/processed/amazon_electronics_metadata.csv")
    
    # Convert datetime
    ratings_df['datetime'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
    
    print(f"Loaded {len(ratings_df):,} interactions and {len(metadata_df):,} items")
    return ratings_df, metadata_df

def filter_data(ratings_df, min_interactions=5):
    """Filter users and items with too few interactions."""
    print("Filtering data...")
    
    initial_users = ratings_df['user_id'].nunique()
    initial_items = ratings_df['item_id'].nunique()
    
    # Filter users with enough interactions
    user_counts = ratings_df.groupby('user_id').size()
    valid_users = user_counts[user_counts >= min_interactions].index
    ratings_df = ratings_df[ratings_df['user_id'].isin(valid_users)]
    
    # Filter items with enough interactions  
    item_counts = ratings_df.groupby('item_id').size()
    valid_items = item_counts[item_counts >= 3].index
    ratings_df = ratings_df[ratings_df['item_id'].isin(valid_items)]
    
    final_users = ratings_df['user_id'].nunique()
    final_items = ratings_df['item_id'].nunique()
    
    print(f"Users: {initial_users} -> {final_users}")
    print(f"Items: {initial_items} -> {final_items}")
    print(f"Interactions: {len(ratings_df):,}")
    
    return ratings_df.reset_index(drop=True)

def create_sequences(ratings_df):
    """Create user sequences for training."""
    print("Creating user sequences...")
    
    # Sort by user and timestamp
    ratings_df = ratings_df.sort_values(['user_id', 'timestamp'])
    
    sequences = []
    for user_id, user_data in ratings_df.groupby('user_id'):
        items = user_data['item_id'].tolist()
        ratings = user_data['rating'].tolist()
        timestamps = user_data['timestamp'].tolist()
        
        # Create training examples: predict next item
        for i in range(len(items) - 1):
            input_seq = items[:i+1]
            target = items[i+1]
            
            if len(input_seq) >= 2:  # Minimum sequence length
                sequences.append({
                    'user_id': user_id,
                    'input_sequence': input_seq,
                    'target_item': target,
                    'sequence_length': len(input_seq)
                })
    
    print(f"Created {len(sequences):,} training sequences")
    return sequences

def encode_features(sequences, ratings_df):
    """Encode categorical features."""
    print("Encoding features...")
    
    # Create encoders
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    
    # Fit encoders
    all_users = ratings_df['user_id'].unique()
    all_items = ratings_df['item_id'].unique()
    
    user_encoder.fit(all_users)
    item_encoder.fit(all_items)
    
    # Encode sequences
    encoded_data = []
    for seq in sequences:
        user_encoded = user_encoder.transform([seq['user_id']])[0]
        items_encoded = item_encoder.transform(seq['input_sequence']).tolist()
        target_encoded = item_encoder.transform([seq['target_item']])[0]
        
        encoded_data.append({
            'user_id': user_encoded,
            'input_sequence': items_encoded,
            'target_item': target_encoded,
            'sequence_length': seq['sequence_length']
        })
    
    print(f"Vocabulary sizes:")
    print(f"  Users: {len(user_encoder.classes_)}")
    print(f"  Items: {len(item_encoder.classes_)}")
    
    return encoded_data, user_encoder, item_encoder

def create_simple_training_data(encoded_data, max_seq_len=20):
    """Create simple training data format."""
    print("Creating training data...")
    
    training_data = []
    
    for item in encoded_data:
        input_seq = item['input_sequence']
        target = item['target_item']
        
        # Pad or truncate sequence
        if len(input_seq) > max_seq_len:
            input_seq = input_seq[-max_seq_len:]
        else:
            # Pad with zeros
            input_seq = [0] * (max_seq_len - len(input_seq)) + input_seq
        
        training_data.append({
            'input_ids': input_seq,
            'target': target,
            'user_id': item['user_id']
        })
    
    return pd.DataFrame(training_data)

def split_data(df, train_size=0.8, val_size=0.1):
    """Split data into train/val/test."""
    print("Splitting data...")
    
    n = len(df)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))
    
    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)
    
    print(f"Train: {len(train_df):,}")
    print(f"Validation: {len(val_df):,}")
    print(f"Test: {len(test_df):,}")
    
    return train_df, val_df, test_df

def main():
    """Main preprocessing function."""
    # Create output directory
    os.makedirs("data/splits", exist_ok=True)
    
    # Load and process data
    ratings_df, metadata_df = load_data()
    ratings_df = filter_data(ratings_df)
    sequences = create_sequences(ratings_df)
    encoded_data, user_encoder, item_encoder = encode_features(sequences, ratings_df)
    
    # Create training data
    training_df = create_simple_training_data(encoded_data)
    
    # Split data
    train_df, val_df, test_df = split_data(training_df)
    
    # Save data
    print("Saving processed data...")
    train_df.to_csv("data/splits/train.csv", index=False)
    val_df.to_csv("data/splits/val.csv", index=False)
    test_df.to_csv("data/splits/test.csv", index=False)
    
    # Save metadata
    metadata = {
        'user_encoder': user_encoder,
        'item_encoder': item_encoder,
        'vocab_sizes': {
            'user_id': len(user_encoder.classes_),
            'item_id': len(item_encoder.classes_)
        },
        'max_sequence_length': 20,
        'num_sequences': len(encoded_data)
    }
    
    with open("data/splits/preprocessing_metadata.pkl", 'wb') as f:
        pickle.dump(metadata, f)
    
    print("Preprocessing complete!")
    print("Files saved in data/splits/")
    print(f"Ready for training with {len(item_encoder.classes_)} items and {len(user_encoder.classes_)} users")

if __name__ == "__main__":
    main()