#!/usr/bin/env python3
"""
Fast preprocessing script for large datasets.
"""

import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

def load_data():
    """Load the dataset efficiently."""
    print("Loading dataset...")
    
    try:
        ratings_df = pd.read_parquet("data/processed/amazon_electronics_ratings.parquet")
        metadata_df = pd.read_parquet("data/processed/amazon_electronics_metadata.parquet")
    except:
        ratings_df = pd.read_csv("data/processed/amazon_electronics_ratings.csv")
        metadata_df = pd.read_csv("data/processed/amazon_electronics_metadata.csv")
        ratings_df['datetime'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
    
    print(f"Loaded {len(ratings_df):,} interactions and {len(metadata_df):,} items")
    return ratings_df, metadata_df

def filter_data(ratings_df, min_user_interactions=5, min_item_interactions=5, sample_fraction=0.3):
    """Filter data and optionally sample for faster processing."""
    print("Filtering and sampling data...")
    
    initial_interactions = len(ratings_df)
    initial_users = ratings_df['user_id'].nunique()
    initial_items = ratings_df['item_id'].nunique()
    
    # Sample data for manageable processing
    if sample_fraction < 1.0:
        print(f"Sampling {sample_fraction*100:.0f}% of data for faster processing...")
        ratings_df = ratings_df.sample(frac=sample_fraction, random_state=42).reset_index(drop=True)
    
    # Filter users with enough interactions
    user_counts = ratings_df.groupby('user_id').size()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    ratings_df = ratings_df[ratings_df['user_id'].isin(valid_users)]
    
    # Filter items with enough interactions
    item_counts = ratings_df.groupby('item_id').size()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    ratings_df = ratings_df[ratings_df['item_id'].isin(valid_items)]
    
    final_users = ratings_df['user_id'].nunique()
    final_items = ratings_df['item_id'].nunique()
    
    print(f"After filtering and sampling:")
    print(f"  Interactions: {initial_interactions:,} -> {len(ratings_df):,}")
    print(f"  Users: {initial_users:,} -> {final_users:,}")
    print(f"  Items: {initial_items:,} -> {final_items:,}")
    
    return ratings_df.reset_index(drop=True)

def create_sequences_efficient(ratings_df, max_seq_len=20):
    """Efficiently create user sequences."""
    print("Creating user sequences...")
    
    # Sort by user and timestamp
    ratings_df = ratings_df.sort_values(['user_id', 'timestamp'])
    
    sequences = []
    user_groups = ratings_df.groupby('user_id')['item_id'].apply(list)
    
    print(f"Processing {len(user_groups)} users...")
    for user_id, items in tqdm(user_groups.items(), desc="Creating sequences"):
        # Create sliding window sequences
        for i in range(1, len(items)):
            if i >= 2:  # Minimum sequence length
                # Use last max_seq_len items as input
                start_idx = max(0, i - max_seq_len)
                input_seq = items[start_idx:i]
                target = items[i]
                
                sequences.append({
                    'user_id': user_id,
                    'input_sequence': input_seq,
                    'target_item': target,
                    'sequence_length': len(input_seq)
                })
    
    print(f"Created {len(sequences):,} training sequences")
    return sequences

def encode_features_efficient(sequences, ratings_df):
    """Efficiently encode features."""
    print("Encoding features...")
    
    # Create encoders
    item_encoder = LabelEncoder()
    user_encoder = LabelEncoder()
    
    # Fit encoders on unique values
    all_users = ratings_df['user_id'].unique()
    all_items = ratings_df['item_id'].unique()
    
    user_encoder.fit(all_users)
    item_encoder.fit(all_items)
    
    print(f"Vocabulary sizes:")
    print(f"  Users: {len(user_encoder.classes_):,}")
    print(f"  Items: {len(item_encoder.classes_):,}")
    
    # Encode sequences efficiently
    print("Encoding sequences...")
    encoded_data = []
    
    for seq in tqdm(sequences, desc="Encoding"):
        try:
            user_encoded = user_encoder.transform([seq['user_id']])[0]
            items_encoded = item_encoder.transform(seq['input_sequence']).tolist()
            target_encoded = item_encoder.transform([seq['target_item']])[0]
            
            encoded_data.append({
                'user_id': user_encoded,
                'input_sequence': items_encoded,
                'target_item': target_encoded,
                'sequence_length': seq['sequence_length']
            })
        except ValueError:
            # Skip sequences with items not in encoder (edge case)
            continue
    
    return encoded_data, user_encoder, item_encoder

def create_training_data(encoded_data, max_seq_len=20):
    """Create padded training data."""
    print("Creating final training data...")
    
    training_data = []
    
    for item in tqdm(encoded_data, desc="Padding sequences"):
        input_seq = item['input_sequence']
        target = item['target_item']
        
        # Pad or truncate sequence
        if len(input_seq) > max_seq_len:
            input_seq = input_seq[-max_seq_len:]
        else:
            # Pad with zeros (padding token)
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
    
    # Shuffle before splitting
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)
    
    print(f"Split sizes:")
    print(f"  Train: {len(train_df):,}")
    print(f"  Validation: {len(val_df):,}")
    print(f"  Test: {len(test_df):,}")
    
    return train_df, val_df, test_df

def main():
    """Main preprocessing function."""
    os.makedirs("data/splits", exist_ok=True)
    
    # Load and process data
    ratings_df, metadata_df = load_data()
    
    # Filter and sample for manageable size (30% of data)
    ratings_df = filter_data(ratings_df, sample_fraction=0.3)
    
    # Create sequences
    sequences = create_sequences_efficient(ratings_df)
    
    # Encode features
    encoded_data, user_encoder, item_encoder = encode_features_efficient(sequences, ratings_df)
    
    # Create training data
    training_df = create_training_data(encoded_data)
    
    # Split data
    train_df, val_df, test_df = split_data(training_df)
    
    # Save splits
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
    print(f"Ready for training with {len(item_encoder.classes_):,} items and {len(user_encoder.classes_):,} users")

if __name__ == "__main__":
    main()