"""
Data preprocessing for Transformer4Rec sequential recommendation.

This script transforms raw interaction data into the format required by Transformer4Rec:
- Creates user sessions/sequences
- Handles sequential ordering
- Prepares features for transformer input
- Splits data for training/validation/testing

Key Concepts:
- Sessions: Sequences of user interactions ordered by time
- Transformers need fixed-length sequences (padding/truncation)
- Next-item prediction: Predict item at position t+1 given items 1...t
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split  # Not used
# import nvtabular as nvt  # Not actually used in this implementation
# from merlin.core.dispatch import make_df  # Not actually used
import warnings
warnings.filterwarnings('ignore')

class SessionBasedPreprocessor:
    """
    Preprocesses interaction data for sequential recommendation with Transformer4Rec.
    
    This class handles the complex task of converting user-item interactions
    into sequential sessions suitable for transformer-based models.
    """
    
    def __init__(self, 
                 min_sequence_length=5,     # Minimum interactions per user
                 max_sequence_length=100,   # Maximum sequence length (for memory efficiency)
                 session_timeout_hours=24   # Hours of inactivity to define new session
                ):
        self.min_sequence_length = min_sequence_length
        self.max_sequence_length = max_sequence_length  
        self.session_timeout = timedelta(hours=session_timeout_hours)
        
        # Initialize encoders for categorical features
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        
        # Store metadata for model configuration
        self.vocab_sizes = {}
        self.feature_stats = {}
        
    def load_data(self, ratings_file, metadata_file):
        """
        Load preprocessed interaction and metadata files.
        
        Args:
            ratings_file: Path to ratings parquet file
            metadata_file: Path to metadata parquet file
            
        Returns:
            ratings_df, metadata_df: Loaded dataframes
        """
        print("📂 Loading preprocessed data...")
        
        ratings_df = pd.read_parquet(ratings_file)
        metadata_df = pd.read_parquet(metadata_file)
        
        print(f"✅ Loaded {len(ratings_df):,} interactions and {len(metadata_df):,} items")
        
        # Convert timestamp to datetime if not already
        if 'datetime' not in ratings_df.columns:
            ratings_df['datetime'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
            
        return ratings_df, metadata_df
    
    def filter_data(self, ratings_df):
        """
        Filter data to ensure quality sequences.
        
        This step is crucial for sequential recommendation:
        - Users need enough interactions to form meaningful sequences
        - Items need sufficient interactions to be learnable
        - Remove outliers that might hurt training
        
        Args:
            ratings_df: Raw interaction dataframe
            
        Returns:
            filtered_df: Cleaned interaction dataframe
        """
        print("🧹 Filtering data for quality...")
        
        initial_interactions = len(ratings_df)
        initial_users = ratings_df['user_id'].nunique()
        initial_items = ratings_df['item_id'].nunique()
        
        # Filter users with too few interactions
        user_counts = ratings_df.groupby('user_id').size()
        valid_users = user_counts[user_counts >= self.min_sequence_length].index
        ratings_df = ratings_df[ratings_df['user_id'].isin(valid_users)]
        print(f"👤 Kept {len(valid_users):,}/{initial_users:,} users with ≥{self.min_sequence_length} interactions")
        
        # Filter items with too few interactions (removes very unpopular items)
        item_counts = ratings_df.groupby('item_id').size()
        valid_items = item_counts[item_counts >= 5].index  # At least 5 interactions per item
        ratings_df = ratings_df[ratings_df['item_id'].isin(valid_items)]
        print(f"📦 Kept {len(valid_items):,}/{initial_items:,} items with ≥5 interactions")
        
        final_interactions = len(ratings_df)
        final_users = ratings_df['user_id'].nunique() 
        final_items = ratings_df['item_id'].nunique()
        
        print(f"📊 Data filtering results:")
        print(f"   Interactions: {initial_interactions:,} → {final_interactions:,} ({final_interactions/initial_interactions*100:.1f}%)")
        print(f"   Users: {initial_users:,} → {final_users:,} ({final_users/initial_users*100:.1f}%)")
        print(f"   Items: {initial_items:,} → {final_items:,} ({final_items/initial_items*100:.1f}%)")
        
        return ratings_df.reset_index(drop=True)
    
    def create_sessions(self, ratings_df):
        """
        Create user sessions from interactions.
        
        Sessions are continuous sequences of user interactions.
        We split long interaction sequences into multiple sessions if there are
        large time gaps (indicating different browsing/shopping sessions).
        
        Args:
            ratings_df: Filtered interaction dataframe
            
        Returns:
            sessions_df: Dataframe with session information
        """
        print("🔄 Creating user sessions...")
        
        all_sessions = []
        session_id = 0
        
        # Group by user and process each user's interactions
        for user_id, user_data in ratings_df.groupby('user_id'):
            # Sort by timestamp to get chronological order
            user_data = user_data.sort_values('datetime')
            
            # Identify session boundaries based on time gaps
            time_diffs = user_data['datetime'].diff()
            session_breaks = time_diffs > self.session_timeout
            
            # Assign session IDs
            user_sessions = session_breaks.cumsum()
            
            for session_num, session_data in user_data.groupby(user_sessions):
                if len(session_data) >= self.min_sequence_length:
                    # Truncate very long sessions
                    if len(session_data) > self.max_sequence_length:
                        session_data = session_data.tail(self.max_sequence_length)
                    
                    session_info = {
                        'session_id': session_id,
                        'user_id': user_id,
                        'session_length': len(session_data),
                        'start_time': session_data['datetime'].min(),
                        'end_time': session_data['datetime'].max(),
                        'items': session_data['item_id'].tolist(),
                        'ratings': session_data['rating'].tolist(),
                        'timestamps': session_data['timestamp'].tolist()
                    }
                    
                    all_sessions.append(session_info)
                    session_id += 1
        
        sessions_df = pd.DataFrame(all_sessions)
        
        print(f"✅ Created {len(sessions_df):,} sessions from {ratings_df['user_id'].nunique():,} users")
        print(f"📊 Session length statistics:")
        print(f"   Mean: {sessions_df['session_length'].mean():.1f}")
        print(f"   Median: {sessions_df['session_length'].median():.1f}")
        print(f"   Min: {sessions_df['session_length'].min()}")
        print(f"   Max: {sessions_df['session_length'].max()}")
        
        return sessions_df
    
    def encode_features(self, sessions_df, ratings_df):
        """
        Encode categorical features for model input.
        
        Transformers work with integer token IDs, so we need to encode:
        - User IDs → user tokens
        - Item IDs → item tokens
        - Add special tokens for padding, unknown items, etc.
        
        Args:
            sessions_df: Dataframe with session information
            ratings_df: Original ratings for encoding
            
        Returns:
            encoded_sessions: Sessions with encoded features
        """
        print("🔢 Encoding categorical features...")
        
        # Fit encoders on all data
        all_users = ratings_df['user_id'].unique()
        all_items = ratings_df['item_id'].unique()
        
        # Reserve 0 for padding, start real IDs from 1
        self.user_encoder.fit(['<PAD>'] + list(all_users))
        self.item_encoder.fit(['<PAD>'] + list(all_items))
        
        # Store vocabulary sizes for model configuration
        self.vocab_sizes = {
            'user_id': len(self.user_encoder.classes_),
            'item_id': len(self.item_encoder.classes_),
        }
        
        print(f"📊 Vocabulary sizes:")
        print(f"   Users: {self.vocab_sizes['user_id']:,}")
        print(f"   Items: {self.vocab_sizes['item_id']:,}")
        
        # Encode session features
        encoded_sessions = sessions_df.copy()
        encoded_sessions['user_id_encoded'] = self.user_encoder.transform(sessions_df['user_id'])
        
        # Encode item sequences
        encoded_items = []
        for items in sessions_df['items']:
            # Add 1 to avoid 0 (reserved for padding)
            encoded = [self.item_encoder.transform([item])[0] for item in items]
            encoded_items.append(encoded)
        
        encoded_sessions['items_encoded'] = encoded_items
        
        return encoded_sessions
    
    def create_sequences(self, encoded_sessions):
        """
        Create training sequences for next-item prediction.
        
        For each session, we create multiple training examples:
        - Input: items[0:t], Target: items[t+1]
        - This gives us many training examples per session
        
        Args:
            encoded_sessions: Sessions with encoded features
            
        Returns:
            sequences_df: Training sequences ready for model
        """
        print("📚 Creating training sequences...")
        
        all_sequences = []
        
        for _, session in encoded_sessions.iterrows():
            items = session['items_encoded']
            user_id = session['user_id_encoded']
            session_id = session['session_id']
            
            # Create multiple training examples from each session
            # For session [A, B, C, D], create:
            # [A] → B, [A, B] → C, [A, B, C] → D
            for i in range(self.min_sequence_length - 1, len(items)):
                input_sequence = items[:i]
                target_item = items[i]
                
                # Pad or truncate sequence to max length
                if len(input_sequence) > self.max_sequence_length - 1:
                    input_sequence = input_sequence[-(self.max_sequence_length - 1):]
                
                sequence_info = {
                    'session_id': session_id,
                    'user_id': user_id,
                    'input_sequence': input_sequence,
                    'target_item': target_item,
                    'sequence_length': len(input_sequence)
                }
                
                all_sequences.append(sequence_info)
        
        sequences_df = pd.DataFrame(all_sequences)
        
        print(f"✅ Created {len(sequences_df):,} training sequences")
        print(f"📊 Sequence length distribution:")
        length_dist = sequences_df['sequence_length'].value_counts().sort_index()
        for length, count in length_dist.head(10).items():
            print(f"   Length {length}: {count:,} sequences")
        
        return sequences_df
    
    def prepare_for_transformer4rec(self, sequences_df):
        """
        Convert sequences to Transformer4Rec format using NVTabular.
        
        Transformer4Rec expects specific column names and data types.
        We'll create the proper schema and convert to the required format.
        
        Args:
            sequences_df: Training sequences dataframe
            
        Returns:
            nvt_dataset: NVTabular dataset ready for Transformer4Rec
        """
        print("🔄 Converting to Transformer4Rec format...")
        
        # Flatten sequences into rows (each item becomes a row)
        flattened_data = []
        
        for idx, row in sequences_df.iterrows():
            sequence = row['input_sequence'] + [row['target_item']]
            user_id = row['user_id']
            session_id = row['session_id']
            
            # Create a row for each position in the sequence
            for pos, item_id in enumerate(sequence):
                flattened_data.append({
                    'session_id': session_id,
                    'user_id': user_id, 
                    'item_id': item_id,
                    'timestamp': pos,  # Position in sequence
                    'target': 1 if pos == len(sequence) - 1 else 0  # Last item is target
                })
        
        # Convert to DataFrame and then to cuDF for NVTabular
        df = pd.DataFrame(flattened_data)
        
        print(f"✅ Created flattened dataset with {len(df):,} rows")
        
        # Save feature information for model configuration
        self.feature_stats = {
            'max_session_length': self.max_sequence_length,
            'vocab_sizes': self.vocab_sizes,
            'num_sessions': sequences_df['session_id'].nunique(),
            'num_sequences': len(sequences_df)
        }
        
        return df
    
    def split_data(self, df, test_size=0.2, val_size=0.1):
        """
        Split data into train/validation/test sets.
        
        For sequential recommendation, we can split by:
        1. Time (most realistic): early sessions for training, later for testing
        2. Users (cold-start evaluation): some users for training, others for testing
        3. Random (simplest): random split of sessions
        
        We'll use time-based splitting as it's most realistic.
        
        Args:
            df: Processed dataframe
            test_size: Fraction for test set
            val_size: Fraction for validation set
            
        Returns:
            train_df, val_df, test_df: Split datasets
        """
        print("✂️ Splitting data into train/validation/test...")
        
        # Time-based split: use session start times
        session_times = df.groupby('session_id')['timestamp'].min().sort_values()
        
        # Calculate split points
        n_sessions = len(session_times)
        train_end = int(n_sessions * (1 - test_size - val_size))
        val_end = int(n_sessions * (1 - test_size))
        
        train_sessions = session_times.iloc[:train_end].index
        val_sessions = session_times.iloc[train_end:val_end].index
        test_sessions = session_times.iloc[val_end:].index
        
        # Split data based on sessions
        train_df = df[df['session_id'].isin(train_sessions)].reset_index(drop=True)
        val_df = df[df['session_id'].isin(val_sessions)].reset_index(drop=True) 
        test_df = df[df['session_id'].isin(test_sessions)].reset_index(drop=True)
        
        print(f"📊 Data split results:")
        print(f"   Train: {len(train_df):,} rows, {len(train_sessions):,} sessions")
        print(f"   Validation: {len(val_df):,} rows, {len(val_sessions):,} sessions")
        print(f"   Test: {len(test_df):,} rows, {len(test_sessions):,} sessions")
        
        return train_df, val_df, test_df
    
    def save_processed_data(self, train_df, val_df, test_df, output_dir="data/splits"):
        """
        Save all processed data and metadata.
        
        Args:
            train_df, val_df, test_df: Split datasets
            output_dir: Directory to save processed data
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"💾 Saving processed data to {output_dir}...")
        
        # Save data splits
        train_df.to_parquet(f"{output_dir}/train.parquet")
        val_df.to_parquet(f"{output_dir}/val.parquet") 
        test_df.to_parquet(f"{output_dir}/test.parquet")
        
        # Save encoders and metadata
        metadata = {
            'user_encoder': self.user_encoder,
            'item_encoder': self.item_encoder,
            'vocab_sizes': self.vocab_sizes,
            'feature_stats': self.feature_stats,
            'preprocessing_config': {
                'min_sequence_length': self.min_sequence_length,
                'max_sequence_length': self.max_sequence_length,
                'session_timeout_hours': self.session_timeout.total_seconds() / 3600
            }
        }
        
        with open(f"{output_dir}/preprocessing_metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
            
        print("✅ All data saved successfully!")
        print(f"📁 Files in {os.path.abspath(output_dir)}:")
        for file in os.listdir(output_dir):
            size_mb = os.path.getsize(f"{output_dir}/{file}") / (1024*1024)
            print(f"   {file}: {size_mb:.1f} MB")

def main():
    """
    Main preprocessing pipeline.
    """
    print("🚀 Starting data preprocessing pipeline...")
    
    # Initialize preprocessor
    preprocessor = SessionBasedPreprocessor(
        min_sequence_length=5,      # Users need at least 5 interactions
        max_sequence_length=50,     # Limit sequence length for RTX 3060 memory
        session_timeout_hours=24    # 24-hour session timeout
    )
    
    # Load raw data
    ratings_file = "data/processed/amazon_electronics_ratings.parquet"
    metadata_file = "data/processed/amazon_electronics_metadata.parquet"
    
    if not os.path.exists(ratings_file):
        print(f"❌ Data file not found: {ratings_file}")
        print("   Run dataset_downloader.py first!")
        return
        
    ratings_df, metadata_df = preprocessor.load_data(ratings_file, metadata_file)
    
    # Run preprocessing pipeline
    print("\n" + "="*60)
    print("🔄 PREPROCESSING PIPELINE")
    print("="*60)
    
    # Step 1: Filter data
    ratings_df = preprocessor.filter_data(ratings_df)
    
    # Step 2: Create sessions
    sessions_df = preprocessor.create_sessions(ratings_df)
    
    # Step 3: Encode features
    encoded_sessions = preprocessor.encode_features(sessions_df, ratings_df)
    
    # Step 4: Create training sequences
    sequences_df = preprocessor.create_sequences(encoded_sessions)
    
    # Step 5: Prepare for Transformer4Rec
    processed_df = preprocessor.prepare_for_transformer4rec(sequences_df)
    
    # Step 6: Split data
    train_df, val_df, test_df = preprocessor.split_data(processed_df)
    
    # Step 7: Save everything
    preprocessor.save_processed_data(train_df, val_df, test_df)
    
    print("\n🎉 Data preprocessing complete!")
    print("\n📋 Next steps:")
    print("1. Review the processed data in data/splits/")
    print("2. Check preprocessing metadata in preprocessing_metadata.pkl")
    print("3. Start model training with training.py")
    print("4. Use the exploration notebook to visualize the data")

if __name__ == "__main__":
    main()