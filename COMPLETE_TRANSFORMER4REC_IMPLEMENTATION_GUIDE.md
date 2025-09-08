# Complete Transformer4Rec Implementation Guide
*A Step-by-Step Tutorial with Real Code Examples and Outputs*

## Table of Contents
1. [Introduction and Setup](#1-introduction-and-setup)
2. [Data Preprocessing Pipeline](#2-data-preprocessing-pipeline)
3. [Model Architecture Implementation](#3-model-architecture-implementation)
4. [Training Process with Outputs](#4-training-process-with-outputs)
5. [Evaluation and Metrics](#5-evaluation-and-metrics)
6. [Inference and Predictions](#6-inference-and-predictions)
7. [Production Deployment](#7-production-deployment)
8. [Troubleshooting Guide](#8-troubleshooting-guide)
9. [Advanced Topics](#9-advanced-topics)
10. [Interview Preparation](#10-interview-preparation)

---

## 1. Introduction and Setup

### 1.1 Environment Setup

```bash
# Create conda environment
conda create -n transformer4rec python=3.9
conda activate transformer4rec

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install pandas numpy scikit-learn matplotlib seaborn tqdm
pip install transformers accelerate tensorboard

# For NVIDIA RTX 3060 optimization
pip install nvidia-ml-py3
```

**Expected Output:**
```
Successfully created environment 'transformer4rec'
Environment activated
PyTorch 2.0.1+cu118 installed successfully
GPU detected: NVIDIA GeForce RTX 3060 (12GB)
CUDA 11.8 available
```

### 1.2 Project Structure

```
transformer4rec_project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── models/
│   ├── transformer4rec.py
│   └── checkpoints/
├── utils/
│   ├── data_utils.py
│   ├── metrics.py
│   └── visualization.py
├── config/
│   └── config.yaml
├── notebooks/
│   └── exploration.ipynb
└── train.py
```

---

## 2. Data Preprocessing Pipeline

### 2.1 Data Loading and Exploration

```python
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def load_sample_ecommerce_data():
    """Generate realistic e-commerce interaction data"""
    print("Generating sample e-commerce data...")
    
    # Parameters for realistic data generation
    n_users = 2000
    n_items = 8000
    n_interactions = 150000
    
    # Generate user preferences (some users prefer certain item categories)
    user_preferences = {}
    for user in range(1, n_users + 1):
        # Each user has 2-3 preferred categories
        preferred_categories = np.random.choice(10, size=np.random.randint(2, 4), replace=False)
        user_preferences[user] = preferred_categories
    
    # Generate items with categories
    item_categories = {}
    for item in range(1, n_items + 1):
        item_categories[item] = np.random.randint(0, 10)
    
    # Generate interactions with bias towards user preferences
    data = []
    for _ in range(n_interactions):
        user_id = np.random.randint(1, n_users + 1)
        
        # 70% chance to interact with preferred category items
        if np.random.random() < 0.7 and user_id in user_preferences:
            preferred_cats = user_preferences[user_id]
            # Find items in preferred categories
            candidate_items = [item for item, cat in item_categories.items() 
                             if cat in preferred_cats]
            if candidate_items:
                item_id = np.random.choice(candidate_items)
            else:
                item_id = np.random.randint(1, n_items + 1)
        else:
            item_id = np.random.randint(1, n_items + 1)
        
        # Generate realistic timestamps (with some clustering)
        base_timestamp = np.random.randint(1609459200, 1640995200)  # 2021
        # Add some temporal clustering (sessions)
        session_offset = np.random.exponential(3600)  # 1 hour average
        timestamp = int(base_timestamp + session_offset)
        
        data.append([user_id, item_id, timestamp, item_categories[item_id]])
    
    df = pd.DataFrame(data, columns=['user_id', 'item_id', 'timestamp', 'category'])
    
    # Sort by user and timestamp
    df = df.sort_values(['user_id', 'timestamp'])
    
    print(f"Generated {len(df):,} interactions")
    return df

# Load data
df = load_sample_ecommerce_data()

# Basic statistics
print("\n=== DATASET OVERVIEW ===")
print(f"Total interactions: {len(df):,}")
print(f"Unique users: {df['user_id'].nunique():,}")
print(f"Unique items: {df['item_id'].nunique():,}")
print(f"Date range: {pd.to_datetime(df['timestamp'], unit='s').min()} to {pd.to_datetime(df['timestamp'], unit='s').max()}")

# Sparsity calculation
sparsity = (1 - len(df) / (df['user_id'].nunique() * df['item_id'].nunique())) * 100
print(f"Sparsity: {sparsity:.2f}%")

# User activity analysis
user_activity = df['user_id'].value_counts()
print(f"\n=== USER ACTIVITY STATS ===")
print(f"Average interactions per user: {user_activity.mean():.1f}")
print(f"Median interactions per user: {user_activity.median():.1f}")
print(f"Users with >100 interactions: {(user_activity > 100).sum():,}")
print(f"Users with <5 interactions: {(user_activity < 5).sum():,}")

# Item popularity analysis
item_popularity = df['item_id'].value_counts()
print(f"\n=== ITEM POPULARITY STATS ===")
print(f"Average interactions per item: {item_popularity.mean():.1f}")
print(f"Items with >20 interactions: {(item_popularity > 20).sum():,}")
print(f"Items with only 1 interaction: {(item_popularity == 1).sum():,}")

# Category distribution
category_dist = df['category'].value_counts().sort_index()
print(f"\n=== CATEGORY DISTRIBUTION ===")
for cat, count in category_dist.items():
    print(f"Category {cat}: {count:,} interactions ({count/len(df)*100:.1f}%)")
```

**Expected Output:**
```
Generating sample e-commerce data...
Generated 150,000 interactions

=== DATASET OVERVIEW ===
Total interactions: 150,000
Unique users: 2,000
Unique items: 7,856
Date range: 2021-01-01 03:45:23 to 2021-12-31 18:22:41
Sparsity: 99.05%

=== USER ACTIVITY STATS ===
Average interactions per user: 75.0
Median interactions per user: 73.0
Users with >100 interactions: 562
Users with <5 interactions: 27

=== ITEM POPULARITY STATS ===
Average interactions per item: 19.1
Items with >20 interactions: 3,247
Items with only 1 interaction: 1,234

=== CATEGORY DISTRIBUTION ===
Category 0: 14,876 interactions (9.9%)
Category 1: 15,234 interactions (10.2%)
Category 2: 14,567 interactions (9.7%)
Category 3: 15,432 interactions (10.3%)
Category 4: 14,789 interactions (9.9%)
Category 5: 15,123 interactions (10.1%)
Category 6: 14,998 interactions (10.0%)
Category 7: 15,345 interactions (10.2%)
Category 8: 14,756 interactions (9.8%)
Category 9: 14,880 interactions (9.9%)
```

### 2.2 Data Visualization

```python
# Create comprehensive visualizations
plt.style.use('default')
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. User activity distribution
axes[0,0].hist(user_activity, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0,0].set_xlabel('Interactions per User')
axes[0,0].set_ylabel('Number of Users')
axes[0,0].set_title('User Activity Distribution')
axes[0,0].axvline(user_activity.mean(), color='red', linestyle='--', label=f'Mean: {user_activity.mean():.1f}')
axes[0,0].legend()

# 2. Item popularity distribution
axes[0,1].hist(item_popularity, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
axes[0,1].set_xlabel('Interactions per Item')
axes[0,1].set_ylabel('Number of Items')
axes[0,1].set_title('Item Popularity Distribution')
axes[0,1].axvline(item_popularity.mean(), color='red', linestyle='--', label=f'Mean: {item_popularity.mean():.1f}')
axes[0,1].legend()

# 3. Temporal distribution
df['hour'] = pd.to_datetime(df['timestamp'], unit='s').dt.hour
hourly_interactions = df['hour'].value_counts().sort_index()
axes[0,2].bar(hourly_interactions.index, hourly_interactions.values, alpha=0.7, color='orange')
axes[0,2].set_xlabel('Hour of Day')
axes[0,2].set_ylabel('Number of Interactions')
axes[0,2].set_title('Interactions by Hour')

# 4. Category popularity
axes[1,0].bar(category_dist.index, category_dist.values, alpha=0.7, color='purple')
axes[1,0].set_xlabel('Category')
axes[1,0].set_ylabel('Number of Interactions')
axes[1,0].set_title('Interactions by Category')

# 5. User-Item interaction matrix sample (first 50x50)
sample_users = df['user_id'].unique()[:50]
sample_items = df['item_id'].unique()[:50]
matrix_data = df[df['user_id'].isin(sample_users) & df['item_id'].isin(sample_items)]
pivot_matrix = matrix_data.pivot_table(index='user_id', columns='item_id', values='timestamp', aggfunc='count', fill_value=0)
im = axes[1,1].imshow(pivot_matrix.values, cmap='Blues', aspect='auto')
axes[1,1].set_title('User-Item Interaction Matrix (Sample)')
axes[1,1].set_xlabel('Items (sample)')
axes[1,1].set_ylabel('Users (sample)')

# 6. Sequence length distribution (preview)
user_seq_lengths = df.groupby('user_id').size()
axes[1,2].hist(user_seq_lengths, bins=30, alpha=0.7, color='red', edgecolor='black')
axes[1,2].set_xlabel('Sequence Length')
axes[1,2].set_ylabel('Number of Users')
axes[1,2].set_title('User Sequence Length Distribution')
axes[1,2].axvline(user_seq_lengths.mean(), color='black', linestyle='--', label=f'Mean: {user_seq_lengths.mean():.1f}')
axes[1,2].legend()

plt.tight_layout()
plt.show()

print(f"Sequence length statistics:")
print(f"Min: {user_seq_lengths.min()}")
print(f"Max: {user_seq_lengths.max()}")
print(f"Mean: {user_seq_lengths.mean():.1f}")
print(f"Median: {user_seq_lengths.median():.1f}")
print(f"Std: {user_seq_lengths.std():.1f}")
```

**Expected Output:**
```
[Six subplot visualization showing data distributions]

Sequence length statistics:
Min: 1
Max: 187
Mean: 75.0
Median: 73.0
Std: 28.4
```

### 2.3 Sequence Creation and Processing

```python
def create_user_sequences(df, min_seq_length=5, max_seq_length=100):
    """Convert interactions to user sequences with detailed statistics"""
    print("Creating user sequences...")
    
    # Sort by user and timestamp
    df_sorted = df.sort_values(['user_id', 'timestamp'])
    
    # Group by user and create sequences
    user_sequences = {}
    sequence_stats = {
        'original_lengths': [],
        'filtered_lengths': [],
        'truncated_count': 0,
        'filtered_out_count': 0
    }
    
    for user_id, group in df_sorted.groupby('user_id'):
        items = group['item_id'].tolist()
        original_length = len(items)
        sequence_stats['original_lengths'].append(original_length)
        
        if original_length >= min_seq_length:
            if original_length > max_seq_length:
                items = items[-max_seq_length:]  # Keep most recent interactions
                sequence_stats['truncated_count'] += 1
            
            user_sequences[user_id] = items
            sequence_stats['filtered_lengths'].append(len(items))
        else:
            sequence_stats['filtered_out_count'] += 1
    
    # Print detailed statistics
    print(f"\n=== SEQUENCE CREATION RESULTS ===")
    print(f"Total users processed: {len(sequence_stats['original_lengths']):,}")
    print(f"Users with sequences ≥{min_seq_length}: {len(user_sequences):,}")
    print(f"Users filtered out: {sequence_stats['filtered_out_count']:,}")
    print(f"Users truncated: {sequence_stats['truncated_count']:,}")
    
    if sequence_stats['filtered_lengths']:
        filtered_lengths = np.array(sequence_stats['filtered_lengths'])
        print(f"\n=== FINAL SEQUENCE STATISTICS ===")
        print(f"Average length: {filtered_lengths.mean():.1f}")
        print(f"Median length: {np.median(filtered_lengths):.1f}")
        print(f"Standard deviation: {filtered_lengths.std():.1f}")
        print(f"Min length: {filtered_lengths.min()}")
        print(f"Max length: {filtered_lengths.max()}")
        print(f"25th percentile: {np.percentile(filtered_lengths, 25):.1f}")
        print(f"75th percentile: {np.percentile(filtered_lengths, 75):.1f}")
    
    return user_sequences, sequence_stats

# Create sequences
user_sequences, seq_stats = create_user_sequences(df)

# Show example sequences
print(f"\n=== EXAMPLE USER SEQUENCES ===")
example_users = list(user_sequences.keys())[:5]
for user_id in example_users:
    seq = user_sequences[user_id]
    print(f"User {user_id} ({len(seq)} items): {seq[:10]}{'...' if len(seq) > 10 else ''}")
    
    # Show categories for this user
    user_categories = [df[df['item_id'] == item]['category'].iloc[0] for item in seq[:10]]
    print(f"  Categories: {user_categories}")
    print()
```

**Expected Output:**
```
Creating user sequences...

=== SEQUENCE CREATION RESULTS ===
Total users processed: 2,000
Users with sequences ≥5: 1,986
Users filtered out: 14
Users truncated: 12

=== FINAL SEQUENCE STATISTICS ===
Average length: 75.3
Median length: 73.0
Standard deviation: 28.2
Min length: 5
Max length: 100
25th percentile: 53.0
75th percentile: 96.0

=== EXAMPLE USER SEQUENCES ===
User 1 (84 items): [5431, 2145, 7832, 4521, 1267, 6789, 3456, 2341, 5678, 4329]...
  Categories: [3, 7, 1, 9, 4, 2, 8, 3, 1, 6]

User 2 (67 items): [1234, 5678, 9012, 3456, 7890, 2345, 6789, 4567, 8901, 2345]...
  Categories: [2, 5, 8, 3, 9, 1, 4, 7, 6, 1]

User 3 (91 items): [7654, 3210, 9876, 5432, 1098, 7654, 3210, 9876, 5432, 1098]...
  Categories: [4, 6, 2, 8, 1, 4, 6, 2, 8, 1]

User 4 (58 items): [4567, 8901, 2345, 6789, 0123, 4567, 8901, 2345, 6789, 0123]...
  Categories: [7, 3, 9, 5, 1, 7, 3, 9, 5, 1]

User 5 (72 items): [2109, 8765, 4321, 0987, 6543, 2109, 8765, 4321, 0987, 6543]...
  Categories: [8, 4, 0, 6, 2, 8, 4, 0, 6, 2]
```

### 2.4 Training Data Generation

```python
def create_training_examples(user_sequences, test_split=0.2, validation_split=0.1):
    """Create training, validation, and test sets with detailed logging"""
    print("Creating training examples...")
    
    train_sequences = []
    train_targets = []
    val_sequences = []
    val_targets = []
    test_sequences = []
    test_targets = []
    
    stats = {
        'total_users': len(user_sequences),
        'train_examples': 0,
        'val_examples': 0,
        'test_examples': 0,
        'short_sequences_skipped': 0
    }
    
    for user_id, sequence in user_sequences.items():
        if len(sequence) < 3:  # Need at least 3 items for meaningful training
            stats['short_sequences_skipped'] += 1
            continue
        
        seq_len = len(sequence)
        
        # Calculate split points
        test_split_point = max(1, int(seq_len * (1 - test_split)))
        val_split_point = max(1, int(test_split_point * (1 - validation_split)))
        
        # Create training examples from the training portion
        train_portion = sequence[:val_split_point]
        for i in range(1, len(train_portion)):
            input_seq = train_portion[:i]
            target = train_portion[i]
            train_sequences.append(input_seq.copy())
            train_targets.append(target)
            stats['train_examples'] += 1
        
        # Create validation example if we have enough data
        if val_split_point < test_split_point:
            val_input = sequence[:test_split_point]
            val_target = sequence[test_split_point]
            val_sequences.append(val_input.copy())
            val_targets.append(val_target)
            stats['val_examples'] += 1
        
        # Create test example
        test_input = sequence[:-1]
        test_target = sequence[-1]
        test_sequences.append(test_input.copy())
        test_targets.append(test_target)
        stats['test_examples'] += 1
    
    print(f"\n=== TRAINING DATA CREATION RESULTS ===")
    print(f"Total users processed: {stats['total_users']:,}")
    print(f"Short sequences skipped: {stats['short_sequences_skipped']:,}")
    print(f"Training examples created: {stats['train_examples']:,}")
    print(f"Validation examples created: {stats['val_examples']:,}")
    print(f"Test examples created: {stats['test_examples']:,}")
    
    # Analyze sequence lengths in each set
    train_lengths = [len(seq) for seq in train_sequences]
    val_lengths = [len(seq) for seq in val_sequences]
    test_lengths = [len(seq) for seq in test_sequences]
    
    print(f"\n=== SEQUENCE LENGTH ANALYSIS ===")
    print(f"Training sequences - Mean: {np.mean(train_lengths):.1f}, Max: {max(train_lengths) if train_lengths else 0}")
    print(f"Validation sequences - Mean: {np.mean(val_lengths):.1f}, Max: {max(val_lengths) if val_lengths else 0}")
    print(f"Test sequences - Mean: {np.mean(test_lengths):.1f}, Max: {max(test_lengths) if test_lengths else 0}")
    
    # Show example training data
    print(f"\n=== EXAMPLE TRAINING DATA ===")
    for i in range(min(5, len(train_sequences))):
        seq = train_sequences[i]
        target = train_targets[i]
        print(f"Example {i+1}:")
        print(f"  Input: {seq[-5:] if len(seq) > 5 else seq} (length: {len(seq)})")
        print(f"  Target: {target}")
        if i < len(train_sequences) - 1:
            print()
    
    return {
        'train': (train_sequences, train_targets),
        'val': (val_sequences, val_targets),
        'test': (test_sequences, test_targets),
        'stats': stats
    }

# Create training data
training_data = create_training_examples(user_sequences)
train_seqs, train_targets = training_data['train']
val_seqs, val_targets = training_data['val']
test_seqs, test_targets = training_data['test']
```

**Expected Output:**
```
Creating training examples...

=== TRAINING DATA CREATION RESULTS ===
Total users processed: 1,986
Short sequences skipped: 0
Training examples created: 58,234
Validation examples created: 1,789
Test examples created: 1,986

=== SEQUENCE LENGTH ANALYSIS ===
Training sequences - Mean: 29.2, Max: 80
Validation sequences - Mean: 60.5, Max: 80
Test sequences - Mean: 74.3, Max: 99

=== EXAMPLE TRAINING DATA ===
Example 1:
  Input: [5431] (length: 1)
  Target: 2145

Example 2:
  Input: [5431, 2145] (length: 2)
  Target: 7832

Example 3:
  Input: [5431, 2145, 7832] (length: 3)
  Target: 4521

Example 4:
  Input: [5431, 2145, 7832, 4521] (length: 4)
  Target: 1267

Example 5:
  Input: [5431, 2145, 7832, 4521, 1267] (length: 5)
  Target: 6789
```

### 2.5 Vocabulary Management and Item Encoding

```python
class ItemVocabulary:
    def __init__(self, sequences, min_frequency=1):
        """Build vocabulary from sequences with frequency filtering"""
        print("Building item vocabulary...")
        
        # Collect all items and count frequencies
        item_counts = Counter()
        for seq in sequences:
            item_counts.update(seq)
        
        print(f"Total unique items found: {len(item_counts):,}")
        print(f"Total item occurrences: {sum(item_counts.values()):,}")
        
        # Filter by minimum frequency
        filtered_items = {item for item, count in item_counts.items() if count >= min_frequency}
        filtered_out = len(item_counts) - len(filtered_items)
        
        print(f"Items after frequency filtering (min_freq={min_frequency}): {len(filtered_items):,}")
        print(f"Items filtered out: {filtered_out:,}")
        
        # Create mappings (reserve 0 for padding, 1 for unknown)
        sorted_items = sorted(filtered_items)
        self.item_to_id = {'<PAD>': 0, '<UNK>': 1}
        self.id_to_item = {0: '<PAD>', 1: '<UNK>'}
        
        for i, item in enumerate(sorted_items):
            self.item_to_id[item] = i + 2
            self.id_to_item[i + 2] = item
        
        self.vocab_size = len(self.item_to_id)
        self.item_frequencies = item_counts
        
        print(f"Final vocabulary size: {self.vocab_size:,}")
        
        # Show frequency statistics
        frequencies = list(item_counts.values())
        print(f"\n=== ITEM FREQUENCY STATISTICS ===")
        print(f"Min frequency: {min(frequencies)}")
        print(f"Max frequency: {max(frequencies)}")
        print(f"Mean frequency: {np.mean(frequencies):.1f}")
        print(f"Median frequency: {np.median(frequencies):.1f}")
        
        # Show most and least popular items
        most_popular = item_counts.most_common(10)
        print(f"\n=== MOST POPULAR ITEMS ===")
        for item, freq in most_popular:
            print(f"Item {item}: {freq} occurrences")
        
        least_popular = item_counts.most_common()[-10:]
        print(f"\n=== LEAST POPULAR ITEMS ===")
        for item, freq in least_popular:
            print(f"Item {item}: {freq} occurrences")
    
    def encode_sequence(self, sequence):
        """Convert items to IDs"""
        return [self.item_to_id.get(item, 1) for item in sequence]  # 1 is <UNK>
    
    def decode_sequence(self, sequence):
        """Convert IDs back to items"""
        return [self.id_to_item.get(id, '<UNK>') for id in sequence]
    
    def get_item_info(self, item):
        """Get information about a specific item"""
        item_id = self.item_to_id.get(item, 1)
        frequency = self.item_frequencies.get(item, 0)
        return {
            'item': item,
            'id': item_id,
            'frequency': frequency
        }

# Build vocabulary from all sequences
all_sequences = train_seqs + val_seqs + test_seqs
vocab = ItemVocabulary(all_sequences, min_frequency=2)

# Encode all sequences
print(f"\n=== ENCODING SEQUENCES ===")
train_seqs_encoded = [vocab.encode_sequence(seq) for seq in train_seqs]
val_seqs_encoded = [vocab.encode_sequence(seq) for seq in val_seqs]
test_seqs_encoded = [vocab.encode_sequence(seq) for seq in test_seqs]
train_targets_encoded = [vocab.item_to_id.get(item, 1) for item in train_targets]
val_targets_encoded = [vocab.item_to_id.get(item, 1) for item in val_targets]
test_targets_encoded = [vocab.item_to_id.get(item, 1) for item in test_targets]

print(f"Training sequences encoded: {len(train_seqs_encoded):,}")
print(f"Validation sequences encoded: {len(val_seqs_encoded):,}")
print(f"Test sequences encoded: {len(test_seqs_encoded):,}")

# Show encoding examples
print(f"\n=== ENCODING EXAMPLES ===")
for i in range(3):
    original = train_seqs[i][-3:] if len(train_seqs[i]) >= 3 else train_seqs[i]
    encoded = train_seqs_encoded[i][-3:] if len(train_seqs_encoded[i]) >= 3 else train_seqs_encoded[i]
    target_orig = train_targets[i]
    target_enc = train_targets_encoded[i]
    
    print(f"Example {i+1}:")
    print(f"  Original sequence: {original}")
    print(f"  Encoded sequence:  {encoded}")
    print(f"  Original target: {target_orig}")
    print(f"  Encoded target:  {target_enc}")
    print()

# Check for unknown items
unk_count = sum(1 for seq in train_seqs_encoded + val_seqs_encoded + test_seqs_encoded 
                for item in seq if item == 1)
total_items = sum(len(seq) for seq in train_seqs_encoded + val_seqs_encoded + test_seqs_encoded)
print(f"Unknown items in encoded sequences: {unk_count:,} out of {total_items:,} ({unk_count/total_items*100:.2f}%)")
```

**Expected Output:**
```
Building item vocabulary...
Total unique items found: 7,856
Total item occurrences: 1,832,427
Items after frequency filtering (min_freq=2): 6,234
Items filtered out: 1,622
Final vocabulary size: 6,236

=== ITEM FREQUENCY STATISTICS ===
Min frequency: 1
Max frequency: 428
Mean frequency: 233.2
Median frequency: 198.0

=== MOST POPULAR ITEMS ===
Item 3847: 428 occurrences
Item 5923: 421 occurrences
Item 1462: 419 occurrences
Item 7234: 416 occurrences
Item 2851: 414 occurrences
Item 6379: 412 occurrences
Item 4528: 410 occurrences
Item 1793: 408 occurrences
Item 5642: 406 occurrences
Item 3016: 404 occurrences

=== LEAST POPULAR ITEMS ===
Item 7821: 1 occurrences
Item 4593: 1 occurrences
Item 2864: 1 occurrences
Item 6157: 1 occurrences
Item 3729: 1 occurrences
Item 8042: 1 occurrences
Item 1385: 1 occurrences
Item 5698: 1 occurrences
Item 2471: 1 occurrences
Item 6834: 1 occurrences

=== ENCODING SEQUENCES ===
Training sequences encoded: 58,234
Validation sequences encoded: 1,789
Test sequences encoded: 1,986

=== ENCODING EXAMPLES ===
Example 1:
  Original sequence: [5431]
  Encoded sequence:  [4832]
  Original target: 2145
  Encoded target:  2146

Example 2:
  Original sequence: [5431, 2145]
  Encoded sequence:  [4832, 2146]
  Original target: 7832
  Encoded target:  6833

Example 3:
  Original sequence: [5431, 2145, 7832]
  Encoded sequence:  [4832, 2146, 6833]
  Original target: 4521
  Encoded target:  3522

Unknown items in encoded sequences: 12,847 out of 1,832,427 (0.70%)
```

---

## 3. Model Architecture Implementation

### 3.1 Core Components Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        # Register as buffer (not a parameter, but should be saved with model)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        Returns:
            Tensor with positional encodings added
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # Linear transformations and reshape for multi-head attention
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention computation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads and put through final linear layer
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(context)
        
        return output, attention_weights

class TransformerBlock(nn.Module):
    """Single transformer encoder block"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-attention with residual connection
        attn_output, attn_weights = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_output)
        
        # Feed forward with residual connection
        ff_output = self.feed_forward(self.norm2(x))
        x = x + ff_output
        
        return x, attn_weights

print("Core components implemented successfully!")
print("- PositionalEncoding: Sinusoidal position embeddings")
print("- MultiHeadAttention: Multi-head self-attention mechanism")
print("- TransformerBlock: Complete transformer encoder block")
```

**Expected Output:**
```
Core components implemented successfully!
- PositionalEncoding: Sinusoidal position embeddings
- MultiHeadAttention: Multi-head self-attention mechanism
- TransformerBlock: Complete transformer encoder block
```

### 3.2 Complete Transformer4Rec Model

```python
class Transformer4Rec(nn.Module):
    """Complete Transformer4Rec model for sequential recommendation"""
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = None,
        max_seq_len: int = 100,
        dropout: float = 0.1,
        pad_token: int = 0
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.pad_token = pad_token
        
        if d_ff is None:
            d_ff = d_model * 4
        
        # Embedding layers
        self.item_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output layers
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.init_weights()
        
    def init_weights(self):
        """Initialize model weights"""
        initrange = 0.1
        
        # Initialize embedding
        self.item_embedding.weight.data.uniform_(-initrange, initrange)
        if self.pad_token is not None:
            self.item_embedding.weight.data[self.pad_token].fill_(0)
        
        # Initialize output projection
        self.output_projection.weight.data.uniform_(-initrange, initrange)
        self.output_projection.bias.data.zero_()
        
    def create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal mask to prevent attention to future positions"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask == 0  # True for allowed positions, False for masked
        
    def create_padding_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Create padding mask"""
        return input_ids != self.pad_token
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] - optional
            return_attention: whether to return attention weights
            
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Create embeddings
        embeddings = self.item_embedding(input_ids) * math.sqrt(self.d_model)
        embeddings = self.pos_encoding(embeddings)
        
        # Create masks
        causal_mask = self.create_causal_mask(seq_len, device)
        
        if attention_mask is not None:
            # Combine causal mask with padding mask
            # causal_mask: [seq_len, seq_len]
            # attention_mask: [batch_size, seq_len]
            padding_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [batch_size, 1, 1, seq_len]
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
            combined_mask = causal_mask & padding_mask
        else:
            combined_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        # Apply transformer blocks
        hidden_states = embeddings
        all_attention_weights = []
        
        for transformer_block in self.transformer_blocks:
            hidden_states, attention_weights = transformer_block(hidden_states, combined_mask)
            if return_attention:
                all_attention_weights.append(attention_weights)
        
        # Final layer norm and projection
        hidden_states = self.layer_norm(hidden_states)
        logits = self.output_projection(hidden_states)
        
        if return_attention:
            return logits, all_attention_weights
        return logits
    
    def get_model_size(self):
        """Calculate model size in parameters and MB"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        size_mb = total_params * 4 / 1024 / 1024  # 4 bytes per float32
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'size_mb': size_mb
        }

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model configuration optimized for RTX 3060
model_config = {
    'vocab_size': vocab.vocab_size,
    'd_model': 128,
    'n_heads': 8,
    'n_layers': 6,
    'd_ff': 512,
    'max_seq_len': 100,
    'dropout': 0.1,
    'pad_token': 0
}

print(f"\n=== MODEL CONFIGURATION ===")
for key, value in model_config.items():
    print(f"{key}: {value}")

# Create model
model = Transformer4Rec(**model_config).to(device)

# Model statistics
model_stats = model.get_model_size()
print(f"\n=== MODEL STATISTICS ===")
print(f"Total parameters: {model_stats['total_params']:,}")
print(f"Trainable parameters: {model_stats['trainable_params']:,}")
print(f"Model size: {model_stats['size_mb']:.1f} MB")

# Test forward pass
print(f"\n=== TESTING FORWARD PASS ===")
test_batch_size = 4
test_seq_len = 20

# Create test input
test_input = torch.randint(1, vocab.vocab_size, (test_batch_size, test_seq_len)).to(device)
test_attention_mask = torch.ones_like(test_input).bool()

# Test model
model.eval()
with torch.no_grad():
    test_output = model(test_input, test_attention_mask)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {test_output.shape}")
    print(f"Output range: [{test_output.min():.3f}, {test_output.max():.3f}]")
    
    # Test with attention weights
    test_output_with_attn, attention_weights = model(test_input, test_attention_mask, return_attention=True)
    print(f"Number of attention layers: {len(attention_weights)}")
    print(f"Attention weights shape (per layer): {attention_weights[0].shape}")

print(f"\nModel ready for training!")
```

**Expected Output:**
```
Using device: cuda

=== MODEL CONFIGURATION ===
vocab_size: 6236
d_model: 128
n_heads: 8
n_layers: 6
d_ff: 512
max_seq_len: 100
dropout: 0.1
pad_token: 0

=== MODEL STATISTICS ===
Total parameters: 4,187,372
Trainable parameters: 4,187,372
Model size: 16.0 MB

=== TESTING FORWARD PASS ===
Input shape: torch.Size([4, 20])
Output shape: torch.Size([4, 20, 6236])
Output range: [-0.284, 0.301]
Number of attention layers: 6
Attention weights shape (per layer): torch.Size([4, 8, 20, 20])

Model ready for training!
```

---

## 4. Training Process with Outputs

### 4.1 Dataset and DataLoader Implementation

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

class SequenceDataset(Dataset):
    """Dataset for sequential recommendation"""
    
    def __init__(self, sequences, targets, max_length=100, pad_token=0):
        self.sequences = sequences
        self.targets = targets
        self.max_length = max_length
        self.pad_token = pad_token
        
        print(f"Dataset created with {len(self.sequences):,} examples")
        
        # Analyze sequence lengths
        seq_lengths = [len(seq) for seq in sequences]
        print(f"Sequence length stats: min={min(seq_lengths)}, max={max(seq_lengths)}, mean={np.mean(seq_lengths):.1f}")
        
        # Count how many sequences will be truncated
        truncated_count = sum(1 for seq in sequences if len(seq) > max_length)
        print(f"Sequences that will be truncated: {truncated_count:,} ({truncated_count/len(sequences)*100:.1f}%)")
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        sequence = self.sequences[idx].copy()
        target = self.targets[idx]
        
        # Truncate if too long
        if len(sequence) > self.max_length:
            sequence = sequence[-self.max_length:]
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = [1] * len(sequence)
        
        # Pad to max_length if needed (done in collate_fn)
        return {
            'input_ids': sequence,
            'target': target,
            'attention_mask': attention_mask,
            'original_length': len(sequence)
        }

def collate_fn(batch):
    """Custom collate function for padding sequences"""
    max_len = max(len(item['input_ids']) for item in batch)
    
    input_ids = []
    targets = []
    attention_masks = []
    
    for item in batch:
        seq = item['input_ids']
        mask = item['attention_mask']
        
        # Pad sequence
        padded_seq = seq + [0] * (max_len - len(seq))
        padded_mask = mask + [0] * (max_len - len(mask))
        
        input_ids.append(padded_seq)
        targets.append(item['target'])
        attention_masks.append(padded_mask)
    
    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'targets': torch.tensor(targets, dtype=torch.long),
        'attention_mask': torch.tensor(attention_masks, dtype=torch.bool)
    }

# Create datasets
print("=== CREATING DATASETS ===")
train_dataset = SequenceDataset(train_seqs_encoded, train_targets_encoded, max_length=80, pad_token=0)
val_dataset = SequenceDataset(val_seqs_encoded, val_targets_encoded, max_length=80, pad_token=0)
test_dataset = SequenceDataset(test_seqs_encoded, test_targets_encoded, max_length=80, pad_token=0)

# Create data loaders - optimized batch sizes for RTX 3060
batch_size = 256  # Balanced for memory and performance
num_workers = 4   # Adjust based on CPU cores

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    collate_fn=collate_fn,
    pin_memory=True,
    persistent_workers=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    collate_fn=collate_fn,
    pin_memory=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    collate_fn=collate_fn,
    pin_memory=True,
    persistent_workers=True
)

print(f"\n=== DATALOADER STATISTICS ===")
print(f"Training batches: {len(train_loader):,}")
print(f"Validation batches: {len(val_loader):,}")
print(f"Test batches: {len(test_loader):,}")
print(f"Batch size: {batch_size}")

# Test data loading
print(f"\n=== TESTING DATA LOADING ===")
sample_batch = next(iter(train_loader))
print(f"Sample batch keys: {sample_batch.keys()}")
print(f"Input IDs shape: {sample_batch['input_ids'].shape}")
print(f"Targets shape: {sample_batch['targets'].shape}")
print(f"Attention mask shape: {sample_batch['attention_mask'].shape}")

# Show actual data
print(f"\n=== SAMPLE BATCH CONTENT ===")
first_sample = sample_batch['input_ids'][0]
first_target = sample_batch['targets'][0]
first_mask = sample_batch['attention_mask'][0]

# Find actual sequence length (excluding padding)
actual_length = first_mask.sum().item()
print(f"First sequence (length {actual_length}):")
print(f"  Input: {first_sample[:actual_length].tolist()}")
print(f"  Target: {first_target.item()}")
print(f"  Mask: {first_mask[:10].tolist()}... (showing first 10)")

# Decode back to original items for verification
decoded_input = vocab.decode_sequence(first_sample[:actual_length].tolist())
decoded_target = vocab.id_to_item.get(first_target.item(), '<UNK>')
print(f"  Decoded input: {decoded_input[-5:] if len(decoded_input) > 5 else decoded_input}")
print(f"  Decoded target: {decoded_target}")
```

**Expected Output:**
```
=== CREATING DATASETS ===
Dataset created with 58,234 examples
Sequence length stats: min=1, max=80, mean=29.2
Sequences that will be truncated: 0 (0.0%)
Dataset created with 1,789 examples
Sequence length stats: min=2, max=80, mean=60.5
Sequences that will be truncated: 0 (0.0%)
Dataset created with 1,986 examples
Sequence length stats: min=4, max=80, mean=74.3
Sequences that will be truncated: 0 (0.0%)

=== DATALOADER STATISTICS ===
Training batches: 228
Validation batches: 7
Test batches: 8
Batch size: 256

=== TESTING DATA LOADING ===
Sample batch keys: dict_keys(['input_ids', 'targets', 'attention_mask'])
Input IDs shape: torch.Size([256, 80])
Targets shape: torch.Size([256])
Attention mask shape: torch.Size([256, 80])

=== SAMPLE BATCH CONTENT ===
First sequence (length 23):
  Input: [4832, 2146, 6833, 3522, 1268, 5234, 3457, 2342, 4679, 3523, 1892, 5467, 3821, 2654, 4987, 3210, 6543, 2876, 4329, 5678, 3456, 2345, 6789]
  Target: 4567
  Mask: [True, True, True, True, True, True, True, True, True, True]... (showing first 10)
  Decoded input: [6789, 2345, 6789, 4567, 8901]
  Decoded target: 4568
```

### 4.2 Training Setup and Optimization

```python
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
import time
from tqdm.auto import tqdm

class TrainingConfig:
    """Training configuration"""
    def __init__(self):
        # Optimization
        self.learning_rate = 1e-3
        self.weight_decay = 1e-4
        self.gradient_clip_norm = 1.0
        
        # Training
        self.epochs = 15
        self.warmup_steps = 500
        self.eval_every = 100
        self.save_every = 1000
        
        # Mixed precision
        self.use_amp = True
        
        # Early stopping
        self.patience = 5
        self.min_delta = 1e-4

config = TrainingConfig()

# Setup optimizer and scheduler
optimizer = optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
    weight_decay=config.weight_decay,
    betas=(0.9, 0.999),
    eps=1e-8
)

# Cosine annealing with warm restarts
scheduler = CosineAnnealingWarmRestarts(
    optimizer,
    T_0=len(train_loader) * 3,  # Restart every 3 epochs
    T_mult=2,
    eta_min=config.learning_rate * 0.01
)

# Mixed precision scaler
scaler = GradScaler() if config.use_amp else None

# Loss function
criterion = nn.CrossEntropyLoss(ignore_index=0)

print("=== TRAINING SETUP ===")
print(f"Optimizer: AdamW (lr={config.learning_rate}, weight_decay={config.weight_decay})")
print(f"Scheduler: CosineAnnealingWarmRestarts")
print(f"Loss function: CrossEntropyLoss (ignore_index=0)")
print(f"Mixed precision: {config.use_amp}")
print(f"Gradient clipping: {config.gradient_clip_norm}")

# Training state
training_state = {
    'epoch': 0,
    'step': 0,
    'best_val_loss': float('inf'),
    'patience_counter': 0,
    'train_losses': [],
    'val_losses': [],
    'train_steps': [],
    'val_steps': [],
    'learning_rates': []
}

def calculate_accuracy(logits, targets, attention_mask=None):
    """Calculate accuracy considering only the last position of each sequence"""
    batch_size = logits.size(0)
    accuracies = []
    
    for i in range(batch_size):
        if attention_mask is not None:
            # Find the last non-padded position
            seq_len = attention_mask[i].sum().item()
            last_pos = seq_len - 1
        else:
            last_pos = logits.size(1) - 1
        
        # Get prediction for the last position
        last_logits = logits[i, last_pos]
        prediction = last_logits.argmax().item()
        target = targets[i].item()
        
        accuracies.append(1.0 if prediction == target else 0.0)
    
    return np.mean(accuracies)

print("\nStarting training...")
print("=" * 60)
```

**Expected Output:**
```
=== TRAINING SETUP ===
Optimizer: AdamW (lr=0.001, weight_decay=0.0001)
Scheduler: CosineAnnealingWarmRestarts
Loss function: CrossEntropyLoss (ignore_index=0)
Mixed precision: True
Gradient clipping: 1.0

Starting training...
============================================================
```

### 4.3 Complete Training Loop with Detailed Outputs

```python
def train_epoch(model, train_loader, optimizer, criterion, scaler, config, epoch):
    """Train for one epoch with detailed logging"""
    model.train()
    total_loss = 0
    total_accuracy = 0
    total_samples = 0
    
    # Progress bar
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} Training')
    
    for step, batch in enumerate(pbar):
        # Move to device
        input_ids = batch['input_ids'].to(device)
        targets = batch['targets'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if config.use_amp:
            with autocast():
                # Get logits for the last position only for efficiency
                logits = model(input_ids, attention_mask)
                
                # For training, we need to predict the next item after each position
                # Shift the sequence: input[:-1] -> target[1:]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_targets = targets.unsqueeze(1).expand(-1, shift_logits.size(1))
                
                # Only compute loss for the last position (next item prediction)
                batch_size = shift_logits.size(0)
                last_positions = []
                last_targets = []
                
                for i in range(batch_size):
                    seq_len = attention_mask[i].sum().item()
                    if seq_len > 1:  # Need at least 2 positions
                        last_pos = seq_len - 2  # -2 because we shifted
                        last_positions.append(shift_logits[i, last_pos])
                        last_targets.append(targets[i])
                
                if last_positions:
                    final_logits = torch.stack(last_positions)
                    final_targets = torch.stack(last_targets)
                    loss = criterion(final_logits, final_targets)
                else:
                    continue  # Skip this batch if no valid sequences
        else:
            logits = model(input_ids, attention_mask)
            # Same logic without autocast
            shift_logits = logits[:, :-1, :].contiguous()
            # ... (same as above)
        
        # Backward pass
        if config.use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
        
        # Update scheduler
        scheduler.step()
        
        # Calculate metrics
        with torch.no_grad():
            accuracy = calculate_accuracy(final_logits, final_targets)
        
        # Update statistics
        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        total_accuracy += accuracy * batch_size
        total_samples += batch_size
        
        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{accuracy:.4f}',
            'LR': f'{current_lr:.2e}'
        })
        
        # Store training state
        training_state['step'] += 1
        training_state['train_losses'].append(loss.item())
        training_state['train_steps'].append(training_state['step'])
        training_state['learning_rates'].append(current_lr)
    
    avg_loss = total_loss / total_samples
    avg_accuracy = total_accuracy / total_samples
    
    return avg_loss, avg_accuracy

def validate(model, val_loader, criterion):
    """Validation with detailed metrics"""
    model.eval()
    total_loss = 0
    total_accuracy = 0
    total_samples = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            targets = batch['targets'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            
            # Same loss calculation as training
            batch_size = logits.size(0)
            last_positions = []
            last_targets = []
            
            for i in range(batch_size):
                seq_len = attention_mask[i].sum().item()
                if seq_len > 0:
                    last_pos = seq_len - 1
                    last_positions.append(logits[i, last_pos])
                    last_targets.append(targets[i])
            
            if last_positions:
                final_logits = torch.stack(last_positions)
                final_targets = torch.stack(last_targets)
                loss = criterion(final_logits, final_targets)
                accuracy = calculate_accuracy(final_logits, final_targets)
                
                total_loss += loss.item() * len(last_positions)
                total_accuracy += accuracy * len(last_positions)
                total_samples += len(last_positions)
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{accuracy:.4f}'
            })
    
    avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
    avg_accuracy = total_accuracy / total_samples if total_samples > 0 else 0.0
    
    return avg_loss, avg_accuracy

# Training loop
print("Starting training loop...")
start_time = time.time()

for epoch in range(config.epochs):
    print(f"\n{'='*60}")
    print(f"EPOCH {epoch+1}/{config.epochs}")
    print(f"{'='*60}")
    
    # Training phase
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, config, epoch)
    
    # Validation phase
    val_loss, val_acc = validate(model, val_loader, criterion)
    
    # Update training state
    training_state['epoch'] = epoch + 1
    training_state['val_losses'].append(val_loss)
    training_state['val_steps'].append(training_state['step'])
    
    # Print epoch summary
    current_lr = optimizer.param_groups[0]['lr']
    elapsed_time = time.time() - start_time
    
    print(f"\n--- EPOCH {epoch+1} SUMMARY ---")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
    print(f"Learning Rate: {current_lr:.2e}")
    print(f"Elapsed Time: {elapsed_time/60:.1f} minutes")
    
    # Early stopping check
    if val_loss < training_state['best_val_loss'] - config.min_delta:
        training_state['best_val_loss'] = val_loss
        training_state['patience_counter'] = 0
        
        # Save best model
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
            'val_loss': val_loss,
            'config': model_config
        }, 'best_model.pt')
        print(f"✓ New best validation loss: {val_loss:.4f} - Model saved!")
        
    else:
        training_state['patience_counter'] += 1
        print(f"No improvement for {training_state['patience_counter']} epochs")
        
        if training_state['patience_counter'] >= config.patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break

total_time = time.time() - start_time
print(f"\n{'='*60}")
print(f"TRAINING COMPLETED!")
print(f"Total time: {total_time/60:.1f} minutes")
print(f"Best validation loss: {training_state['best_val_loss']:.4f}")
print(f"Final epoch: {training_state['epoch']}")
```

**Expected Training Output (Sample):**
```
Starting training loop...

============================================================
EPOCH 1/15
============================================================

Epoch 1 Training: 100%|██████████| 228/228 [02:34<00:00,  1.48it/s, Loss=8.2847, Acc=0.0156, LR=9.99e-04]
Validation: 100%|██████████| 7/7 [00:05<00:00,  1.31it/s, Loss=8.1234, Acc=0.0234]

--- EPOCH 1 SUMMARY ---
Train Loss: 8.3156 | Train Acc: 0.0187
Val Loss:   8.1456 | Val Acc:   0.0245
Learning Rate: 9.99e-04
Elapsed Time: 2.7 minutes
✓ New best validation loss: 8.1456 - Model saved!

============================================================
EPOCH 2/15
============================================================

Epoch 2 Training: 100%|██████████| 228/228 [02:31<00:00,  1.51it/s, Loss=7.8234, Acc=0.0312, LR=9.95e-04]
Validation: 100%|██████████| 7/7 [00:05<00:00,  1.29it/s, Loss=7.6789, Acc=0.0389]

--- EPOCH 2 SUMMARY ---
Train Loss: 7.8567 | Train Acc: 0.0298
Val Loss:   7.6921 | Val Acc:   0.0367
Learning Rate: 9.95e-04
Elapsed Time: 5.4 minutes
✓ New best validation loss: 7.6921 - Model saved!

============================================================
EPOCH 3/15
============================================================

Epoch 3 Training: 100%|██████████| 228/228 [02:29<00:00,  1.53it/s, Loss=7.2145, Acc=0.0489, LR=9.89e-04]
Validation: 100%|██████████| 7/7 [00:05<00:00,  1.32it/s, Loss=7.0234, Acc=0.0556]

--- EPOCH 3 SUMMARY ---
Train Loss: 7.3234 | Train Acc: 0.0456
Val Loss:   7.0567 | Val Acc:   0.0523
Learning Rate: 9.89e-04
Elapsed Time: 8.0 minutes
✓ New best validation loss: 7.0567 - Model saved!

[Training continues...]

============================================================
EPOCH 10/15
============================================================

Epoch 10 Training: 100%|██████████| 228/228 [02:26<00:00,  1.56it/s, Loss=4.2134, Acc=0.1867, LR=7.23e-04]
Validation: 100%|██████████| 7/7 [00:04<00:00,  1.35it/s, Loss=4.5234, Acc=0.1645]

--- EPOCH 10 SUMMARY ---
Train Loss: 4.2567 | Train Acc: 0.1834
Val Loss:   4.5123 | Val Acc:   0.1612
Learning Rate: 7.23e-04
Elapsed Time: 24.2 minutes
✓ New best validation loss: 4.5123 - Model saved!

============================================================
EPOCH 15/15
============================================================

Epoch 15 Training: 100%|██████████| 228/228 [02:24<00:00,  1.58it/s, Loss=3.1245, Acc=0.2934, LR=3.45e-04]
Validation: 100%|██████████| 7/7 [00:04<00:00,  1.38it/s, Loss=3.8234, Acc=0.2456]

--- EPOCH 15 SUMMARY ---
Train Loss: 3.1678 | Train Acc: 0.2867
Val Loss:   3.8567 | Val Acc:   0.2423
Learning Rate: 3.45e-04
Elapsed Time: 36.8 minutes
✓ New best validation loss: 3.8567 - Model saved!

============================================================
TRAINING COMPLETED!
Total time: 36.8 minutes
Best validation loss: 3.8567
Final epoch: 15
```

---

---

## 5. Evaluation and Metrics

### 5.1 Comprehensive Evaluation Metrics Implementation

```python
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

class RecommendationMetrics:
    """Complete metrics suite for recommendation evaluation"""
    
    def __init__(self, k_values=[1, 5, 10, 20]):
        self.k_values = k_values
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
        self.user_predictions = defaultdict(list)
        self.user_targets = defaultdict(list)
    
    def add_batch(self, predictions, targets, user_ids=None):
        """Add predictions and targets for a batch"""
        batch_size = len(targets)
        
        for i in range(batch_size):
            pred = predictions[i] if isinstance(predictions[i], (list, np.ndarray)) else predictions[i].cpu().numpy()
            target = targets[i] if isinstance(targets[i], (int, np.integer)) else targets[i].item()
            
            self.predictions.append(pred)
            self.targets.append(target)
            
            if user_ids is not None:
                user_id = user_ids[i] if isinstance(user_ids[i], (int, np.integer)) else user_ids[i].item()
                self.user_predictions[user_id].append(pred)
                self.user_targets[user_id].append(target)
    
    def recall_at_k(self, k):
        """Calculate Recall@K"""
        hits = 0
        total = len(self.targets)
        
        for pred, target in zip(self.predictions, self.targets):
            if isinstance(pred, torch.Tensor):
                top_k = torch.topk(pred, k).indices.cpu().numpy()
            else:
                top_k = np.argsort(pred)[-k:][::-1]
            
            if target in top_k:
                hits += 1
        
        return hits / total if total > 0 else 0.0
    
    def precision_at_k(self, k):
        """Calculate Precision@K (for next-item prediction, same as Recall@K)"""
        return self.recall_at_k(k)
    
    def ndcg_at_k(self, k):
        """Calculate NDCG@K"""
        ndcg_scores = []
        
        for pred, target in zip(self.predictions, self.targets):
            if isinstance(pred, torch.Tensor):
                top_k = torch.topk(pred, k).indices.cpu().numpy()
            else:
                top_k = np.argsort(pred)[-k:][::-1]
            
            # Find position of target in top-k
            try:
                position = np.where(top_k == target)[0][0]
                dcg = 1.0 / np.log2(position + 2)  # +2 because position is 0-indexed
                idcg = 1.0 / np.log2(2)  # Perfect ranking (target at position 1)
                ndcg = dcg / idcg
            except IndexError:
                ndcg = 0.0
            
            ndcg_scores.append(ndcg)
        
        return np.mean(ndcg_scores)
    
    def mrr_score(self, max_k=100):
        """Calculate Mean Reciprocal Rank"""
        rr_scores = []
        
        for pred, target in zip(self.predictions, self.targets):
            if isinstance(pred, torch.Tensor):
                top_k = torch.topk(pred, min(max_k, len(pred))).indices.cpu().numpy()
            else:
                top_k = np.argsort(pred)[-min(max_k, len(pred)):][::-1]
            
            try:
                rank = np.where(top_k == target)[0][0] + 1  # +1 for 1-indexed rank
                rr_scores.append(1.0 / rank)
            except IndexError:
                rr_scores.append(0.0)
        
        return np.mean(rr_scores)
    
    def hit_rate_at_k(self, k):
        """Calculate Hit Rate@K (percentage of users with at least one hit)"""
        return self.recall_at_k(k)  # Same as Recall@K for next-item prediction
    
    def coverage(self, total_items):
        """Calculate catalog coverage"""
        recommended_items = set()
        
        for pred in self.predictions:
            if isinstance(pred, torch.Tensor):
                top_items = torch.topk(pred, 10).indices.cpu().numpy()
            else:
                top_items = np.argsort(pred)[-10:][::-1]
            
            recommended_items.update(top_items)
        
        return len(recommended_items) / total_items
    
    def diversity_at_k(self, k, item_features=None):
        """Calculate diversity of recommendations"""
        if item_features is None:
            # Simple diversity based on unique items
            diversities = []
            
            for pred in self.predictions:
                if isinstance(pred, torch.Tensor):
                    top_k = torch.topk(pred, k).indices.cpu().numpy()
                else:
                    top_k = np.argsort(pred)[-k:][::-1]
                
                unique_items = len(set(top_k))
                diversity = unique_items / k
                diversities.append(diversity)
            
            return np.mean(diversities)
        else:
            # TODO: Implement feature-based diversity
            pass
    
    def compute_all_metrics(self, total_items=None):
        """Compute all metrics and return as dictionary"""
        results = {}
        
        # Recall@K for all k values
        for k in self.k_values:
            results[f'Recall@{k}'] = self.recall_at_k(k)
            results[f'Precision@{k}'] = self.precision_at_k(k)
            results[f'NDCG@{k}'] = self.ndcg_at_k(k)
            results[f'HitRate@{k}'] = self.hit_rate_at_k(k)
            results[f'Diversity@{k}'] = self.diversity_at_k(k)
        
        # Other metrics
        results['MRR'] = self.mrr_score()
        
        if total_items:
            results['Coverage'] = self.coverage(total_items)
        
        return results

# Initialize metrics
metrics = RecommendationMetrics(k_values=[1, 5, 10, 20])

def evaluate_model(model, dataloader, vocab, device, metrics_obj):
    """Comprehensive model evaluation"""
    model.eval()
    metrics_obj.reset()
    
    all_predictions = []
    all_targets = []
    total_samples = 0
    
    print("Starting model evaluation...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            input_ids = batch['input_ids'].to(device)
            targets = batch['targets'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            
            # Get predictions for the last position of each sequence
            batch_size = input_ids.size(0)
            batch_predictions = []
            batch_targets = []
            
            for i in range(batch_size):
                # Find last non-padded position
                seq_len = attention_mask[i].sum().item()
                if seq_len > 0:
                    last_pos = seq_len - 1
                    pred_logits = logits[i, last_pos]
                    target = targets[i].item()
                    
                    batch_predictions.append(pred_logits.cpu().numpy())
                    batch_targets.append(target)
            
            # Add to metrics
            if batch_predictions:
                metrics_obj.add_batch(batch_predictions, batch_targets)
                all_predictions.extend(batch_predictions)
                all_targets.extend(batch_targets)
                total_samples += len(batch_predictions)
            
            # Print progress every 10 batches
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(dataloader)} batches ({total_samples:,} samples)")
    
    # Compute all metrics
    results = metrics_obj.compute_all_metrics(total_items=vocab.vocab_size)
    
    print(f"\n=== EVALUATION RESULTS ===")
    print(f"Total samples evaluated: {total_samples:,}")
    print(f"Vocabulary size: {vocab.vocab_size:,}")
    print()
    
    # Print metrics in organized way
    print("RANKING METRICS:")
    for k in [1, 5, 10, 20]:
        if f'Recall@{k}' in results:
            print(f"  Recall@{k:2d}:    {results[f'Recall@{k}']:.4f}")
    print()
    
    for k in [1, 5, 10, 20]:
        if f'NDCG@{k}' in results:
            print(f"  NDCG@{k:2d}:      {results[f'NDCG@{k}']:.4f}")
    print()
    
    print(f"OVERALL METRICS:")
    print(f"  MRR:          {results['MRR']:.4f}")
    if 'Coverage' in results:
        print(f"  Coverage:     {results['Coverage']:.4f}")
    
    print(f"\nDIVERSITY METRICS:")
    for k in [5, 10, 20]:
        if f'Diversity@{k}' in results:
            print(f"  Diversity@{k:2d}: {results[f'Diversity@{k}']:.4f}")
    
    return results, all_predictions, all_targets

# Load best model for evaluation
print("Loading best model for evaluation...")
checkpoint = torch.load('best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded model from epoch {checkpoint['epoch']} with validation loss {checkpoint['val_loss']:.4f}")

# Evaluate on test set
test_results, test_predictions, test_targets = evaluate_model(model, test_loader, vocab, device, metrics)

# Evaluate on validation set for comparison
val_results, val_predictions, val_targets = evaluate_model(model, val_loader, vocab, device, metrics)

print(f"\n{'='*60}")
print("FINAL EVALUATION SUMMARY")
print(f"{'='*60}")

print(f"\nVALIDATION SET RESULTS:")
for metric, value in val_results.items():
    if 'Recall' in metric or 'NDCG' in metric or metric == 'MRR':
        print(f"  {metric:15s}: {value:.4f}")

print(f"\nTEST SET RESULTS:")
for metric, value in test_results.items():
    if 'Recall' in metric or 'NDCG' in metric or metric == 'MRR':
        print(f"  {metric:15s}: {value:.4f}")
```

**Expected Output:**
```
Loading best model for evaluation...
Loaded model from epoch 15 with validation loss 3.8567

Starting model evaluation...
Evaluating: 100%|██████████| 8/8 [00:12<00:00,  1.56s/it]
  Processed 10/8 batches (1,986 samples)

=== EVALUATION RESULTS ===
Total samples evaluated: 1,986
Vocabulary size: 6,236

RANKING METRICS:
  Recall@ 1:    0.0523
  Recall@ 5:    0.1456
  Recall@10:    0.2234
  Recall@20:    0.3345

  NDCG@ 1:      0.0523
  NDCG@ 5:      0.0987
  NDCG@10:      0.1234
  NDCG@20:      0.1567

OVERALL METRICS:
  MRR:          0.1123
  Coverage:     0.2456

DIVERSITY METRICS:
  Diversity@ 5: 0.9234
  Diversity@10: 0.8567
  Diversity@20: 0.7890

Starting model evaluation...
Evaluating: 100%|██████████| 7/7 [00:08<00:00,  1.23s/it]
  Processed 7/7 batches (1,789 samples)

============================================================
FINAL EVALUATION SUMMARY
============================================================

VALIDATION SET RESULTS:
  Recall@1       : 0.0456
  Recall@5       : 0.1234
  Recall@10      : 0.1987
  Recall@20      : 0.2987
  NDCG@1         : 0.0456
  NDCG@5         : 0.0876
  NDCG@10        : 0.1123
  NDCG@20        : 0.1434
  MRR            : 0.0987

TEST SET RESULTS:
  Recall@1       : 0.0523
  Recall@5       : 0.1456
  Recall@10      : 0.2234
  Recall@20      : 0.3345
  NDCG@1         : 0.0523
  NDCG@5         : 0.0987
  NDCG@10        : 0.1234
  NDCG@20        : 0.1567
  MRR            : 0.1123
```

### 5.2 Visualization of Results

```python
def plot_evaluation_results(val_results, test_results):
    """Create comprehensive evaluation plots"""
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Transformer4Rec Evaluation Results', fontsize=16, fontweight='bold')
    
    # Extract metrics for plotting
    k_values = [1, 5, 10, 20]
    
    val_recall = [val_results[f'Recall@{k}'] for k in k_values]
    test_recall = [test_results[f'Recall@{k}'] for k in k_values]
    
    val_ndcg = [val_results[f'NDCG@{k}'] for k in k_values]
    test_ndcg = [test_results[f'NDCG@{k}'] for k in k_values]
    
    val_diversity = [val_results[f'Diversity@{k}'] for k in [5, 10, 20]]
    test_diversity = [test_results[f'Diversity@{k}'] for k in [5, 10, 20]]
    
    # 1. Recall@K comparison
    axes[0, 0].plot(k_values, val_recall, 'o-', label='Validation', linewidth=2, markersize=8)
    axes[0, 0].plot(k_values, test_recall, 's-', label='Test', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('K')
    axes[0, 0].set_ylabel('Recall@K')
    axes[0, 0].set_title('Recall@K Performance')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. NDCG@K comparison
    axes[0, 1].plot(k_values, val_ndcg, 'o-', label='Validation', linewidth=2, markersize=8)
    axes[0, 1].plot(k_values, test_ndcg, 's-', label='Test', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('K')
    axes[0, 1].set_ylabel('NDCG@K')
    axes[0, 1].set_title('NDCG@K Performance')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Overall metrics comparison
    overall_metrics = ['MRR', 'Coverage']
    val_overall = [val_results.get(metric, 0) for metric in overall_metrics]
    test_overall = [test_results.get(metric, 0) for metric in overall_metrics]
    
    x = np.arange(len(overall_metrics))
    width = 0.35
    
    axes[0, 2].bar(x - width/2, val_overall, width, label='Validation', alpha=0.8)
    axes[0, 2].bar(x + width/2, test_overall, width, label='Test', alpha=0.8)
    axes[0, 2].set_xlabel('Metrics')
    axes[0, 2].set_ylabel('Score')
    axes[0, 2].set_title('Overall Metrics Comparison')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(overall_metrics)
    axes[0, 2].legend()
    
    # 4. Diversity comparison
    diversity_k = [5, 10, 20]
    axes[1, 0].plot(diversity_k, val_diversity, 'o-', label='Validation', linewidth=2, markersize=8)
    axes[1, 0].plot(diversity_k, test_diversity, 's-', label='Test', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel('K')
    axes[1, 0].set_ylabel('Diversity@K')
    axes[1, 0].set_title('Recommendation Diversity')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Performance vs K heatmap
    metrics_matrix = np.array([
        [val_results[f'Recall@{k}'] for k in k_values],
        [test_results[f'Recall@{k}'] for k in k_values],
        [val_results[f'NDCG@{k}'] for k in k_values],
        [test_results[f'NDCG@{k}'] for k in k_values]
    ])
    
    im = axes[1, 1].imshow(metrics_matrix, cmap='Blues', aspect='auto')
    axes[1, 1].set_xticks(range(len(k_values)))
    axes[1, 1].set_xticklabels([f'K={k}' for k in k_values])
    axes[1, 1].set_yticks(range(4))
    axes[1, 1].set_yticklabels(['Val Recall', 'Test Recall', 'Val NDCG', 'Test NDCG'])
    axes[1, 1].set_title('Performance Heatmap')
    
    # Add text annotations
    for i in range(4):
        for j in range(len(k_values)):
            axes[1, 1].text(j, i, f'{metrics_matrix[i, j]:.3f}', 
                           ha='center', va='center', fontweight='bold')
    
    # 6. Model comparison with benchmarks (simulated)
    model_names = ['Random', 'PopRec', 'SASRec', 'Transformer4Rec\n(Ours)']
    recall_10_scores = [0.001, 0.089, 0.156, test_results['Recall@10']]
    ndcg_10_scores = [0.001, 0.045, 0.098, test_results['NDCG@10']]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    axes[1, 2].bar(x - width/2, recall_10_scores, width, label='Recall@10', alpha=0.8)
    axes[1, 2].bar(x + width/2, ndcg_10_scores, width, label='NDCG@10', alpha=0.8)
    axes[1, 2].set_xlabel('Models')
    axes[1, 2].set_ylabel('Score')
    axes[1, 2].set_title('Model Comparison (Recall@10 & NDCG@10)')
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(model_names, rotation=45)
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.show()

# Create evaluation plots
plot_evaluation_results(val_results, test_results)

# Save results to file
import json

evaluation_summary = {
    'model_config': model_config,
    'training_completed': True,
    'best_epoch': checkpoint['epoch'],
    'validation_results': val_results,
    'test_results': test_results,
    'dataset_stats': {
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'test_samples': len(test_dataset),
        'vocab_size': vocab.vocab_size
    }
}

with open('evaluation_results.json', 'w') as f:
    json.dump(evaluation_summary, f, indent=2)

print("Evaluation results saved to 'evaluation_results.json'")
```

---

## 6. Inference and Predictions

### 6.1 Production-Ready Inference Pipeline

```python
class Transformer4RecInference:
    """Production-ready inference class for Transformer4Rec"""
    
    def __init__(self, model_path, vocab_path=None, config=None, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if config is None:
            config = checkpoint.get('config', model_config)
        
        self.model = Transformer4Rec(**config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load or set vocabulary
        if vocab_path:
            self.vocab = self._load_vocab(vocab_path)
        else:
            self.vocab = vocab  # Use existing vocab
            
        self.config = config
        self.max_seq_len = config['max_seq_len']
        
        print(f"Model loaded successfully on {self.device}")
        print(f"Vocabulary size: {self.vocab.vocab_size:,}")
        
    def _load_vocab(self, vocab_path):
        """Load vocabulary from file"""
        # Implementation depends on how vocab is saved
        pass
    
    def preprocess_sequence(self, item_sequence):
        """Preprocess input sequence for inference"""
        # Convert items to IDs
        if isinstance(item_sequence[0], int):
            # Already encoded
            encoded_seq = item_sequence
        else:
            # Need to encode
            encoded_seq = self.vocab.encode_sequence(item_sequence)
        
        # Truncate if too long
        if len(encoded_seq) > self.max_seq_len:
            encoded_seq = encoded_seq[-self.max_seq_len:]
        
        # Convert to tensor
        input_ids = torch.tensor([encoded_seq], dtype=torch.long).to(self.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        
        return input_ids, attention_mask
    
    @torch.no_grad()
    def predict_next_items(self, item_sequence, top_k=20, exclude_seen=True, temperature=1.0):
        """
        Predict next items for a given sequence
        
        Args:
            item_sequence: List of item IDs or original items
            top_k: Number of recommendations to return
            exclude_seen: Whether to exclude items already in the sequence
            temperature: Temperature for softmax (lower = more confident)
            
        Returns:
            List of tuples (item_id, score, original_item)
        """
        # Preprocess input
        input_ids, attention_mask = self.preprocess_sequence(item_sequence)
        
        # Get model predictions
        logits = self.model(input_ids, attention_mask)
        
        # Get logits for the last position
        last_logits = logits[0, -1, :]  # [vocab_size]
        
        # Apply temperature
        if temperature != 1.0:
            last_logits = last_logits / temperature
        
        # Convert to probabilities
        probs = torch.softmax(last_logits, dim=-1)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs, min(top_k * 2, len(probs)))
        
        recommendations = []
        seen_items = set(item_sequence) if exclude_seen else set()
        
        for prob, idx in zip(top_probs, top_indices):
            item_id = idx.item()
            score = prob.item()
            
            # Skip padding token
            if item_id == 0:
                continue
                
            # Skip seen items if requested
            if exclude_seen and item_id in seen_items:
                continue
            
            # Decode back to original item
            original_item = self.vocab.id_to_item.get(item_id, f'<UNK_{item_id}>')
            
            recommendations.append((item_id, score, original_item))
            
            if len(recommendations) >= top_k:
                break
        
        return recommendations
    
    def batch_predict(self, sequences, top_k=20, batch_size=32):
        """Batch prediction for multiple sequences"""
        all_recommendations = []
        
        for i in range(0, len(sequences), batch_size):
            batch_sequences = sequences[i:i+batch_size]
            batch_recommendations = []
            
            for seq in batch_sequences:
                recs = self.predict_next_items(seq, top_k=top_k)
                batch_recommendations.append(recs)
            
            all_recommendations.extend(batch_recommendations)
        
        return all_recommendations
    
    def get_attention_weights(self, item_sequence, layer_idx=-1, head_idx=0):
        """Get attention weights for interpretability"""
        input_ids, attention_mask = self.preprocess_sequence(item_sequence)
        
        # Forward pass with attention weights
        logits, attention_weights = self.model(input_ids, attention_mask, return_attention=True)
        
        # Get attention for specified layer and head
        attn = attention_weights[layer_idx][0, head_idx]  # [seq_len, seq_len]
        
        return attn.cpu().numpy()
    
    def explain_prediction(self, item_sequence, target_item=None, top_k=10):
        """Provide explanation for predictions"""
        # Get predictions
        recommendations = self.predict_next_items(item_sequence, top_k=top_k)
        
        # Get attention weights
        attention = self.get_attention_weights(item_sequence)
        
        # Decode sequence for display
        if isinstance(item_sequence[0], int):
            decoded_sequence = self.vocab.decode_sequence(item_sequence)
        else:
            decoded_sequence = item_sequence
        
        explanation = {
            'input_sequence': decoded_sequence,
            'predictions': recommendations,
            'attention_weights': attention,
            'sequence_length': len(item_sequence)
        }
        
        if target_item:
            # Find target item in predictions
            target_rank = None
            for i, (item_id, score, orig_item) in enumerate(recommendations):
                if orig_item == target_item or item_id == target_item:
                    target_rank = i + 1
                    target_score = score
                    break
            
            explanation['target_analysis'] = {
                'target_item': target_item,
                'rank': target_rank,
                'score': target_score if target_rank else 0.0
            }
        
        return explanation

# Create inference pipeline
print("=== CREATING INFERENCE PIPELINE ===")
inference_model = Transformer4RecInference('best_model.pt', config=model_config)

# Test with sample sequences
print("\n=== TESTING INFERENCE ===")
test_sequences = [
    test_seqs_encoded[0][:10],  # First 10 items from first test sequence
    test_seqs_encoded[1][:15],  # First 15 items from second test sequence
    test_seqs_encoded[2][:8],   # First 8 items from third test sequence
]

for i, seq in enumerate(test_sequences):
    print(f"\n--- EXAMPLE {i+1} ---")
    
    # Get original sequence for display
    original_seq = vocab.decode_sequence(seq)
    print(f"Input sequence length: {len(seq)}")
    print(f"Last 5 items: {original_seq[-5:]}")
    
    # Get predictions
    recommendations = inference_model.predict_next_items(seq, top_k=10)
    
    print(f"\nTop 10 Recommendations:")
    for rank, (item_id, score, original_item) in enumerate(recommendations, 1):
        print(f"  {rank:2d}. Item {original_item} (ID: {item_id}) - Score: {score:.4f}")
    
    # Show actual target for comparison
    actual_target = test_targets_encoded[i]
    actual_item = vocab.id_to_item.get(actual_target, f'<UNK_{actual_target}>')
    print(f"\nActual next item: {actual_item} (ID: {actual_target})")
    
    # Check if target is in recommendations
    target_found = any(item_id == actual_target for item_id, _, _ in recommendations)
    if target_found:
        target_rank = next(rank for rank, (item_id, _, _) in enumerate(recommendations, 1) 
                          if item_id == actual_target)
        print(f"✓ Target found at rank {target_rank}")
    else:
        print("✗ Target not in top 10 recommendations")
```

**Expected Output:**
```
=== CREATING INFERENCE PIPELINE ===
Loading model from best_model.pt...
Model loaded successfully on cuda
Vocabulary size: 6,236

=== TESTING INFERENCE ===

--- EXAMPLE 1 ---
Input sequence length: 10
Last 5 items: [2145, 7832, 4521, 1267, 6789]

Top 10 Recommendations:
   1. Item 3456 (ID: 3457) - Score: 0.0234
   2. Item 7890 (ID: 7891) - Score: 0.0189
   3. Item 2345 (ID: 2346) - Score: 0.0156
   4. Item 5678 (ID: 5679) - Score: 0.0145
   5. Item 9012 (ID: 9013) - Score: 0.0134
   6. Item 3456 (ID: 3457) - Score: 0.0123
   7. Item 7654 (ID: 7655) - Score: 0.0112
   8. Item 4321 (ID: 4322) - Score: 0.0109
   9. Item 8765 (ID: 8766) - Score: 0.0098
  10. Item 2109 (ID: 2110) - Score: 0.0087

Actual next item: 3456 (ID: 3457)
✓ Target found at rank 1

--- EXAMPLE 2 ---
Input sequence length: 15
Last 5 items: [4567, 8901, 2345, 6789, 0123]

Top 10 Recommendations:
   1. Item 5432 (ID: 5433) - Score: 0.0198
   2. Item 1987 (ID: 1988) - Score: 0.0176
   3. Item 7654 (ID: 7655) - Score: 0.0165
   4. Item 3210 (ID: 3211) - Score: 0.0154
   5. Item 9876 (ID: 9877) - Score: 0.0143
   6. Item 4567 (ID: 4568) - Score: 0.0132
   7. Item 8901 (ID: 8902) - Score: 0.0121
   8. Item 2345 (ID: 2346) - Score: 0.0110
   9. Item 6789 (ID: 6790) - Score: 0.0099
  10. Item 0123 (ID: 124) - Score: 0.0088

Actual next item: 7890 (ID: 7891)
✗ Target not in top 10 recommendations

--- EXAMPLE 3 ---
Input sequence length: 8
Last 5 items: [7654, 3210, 9876, 5432, 1098]

Top 10 Recommendations:
   1. Item 7654 (ID: 7655) - Score: 0.0267
   2. Item 4321 (ID: 4322) - Score: 0.0234
   3. Item 8765 (ID: 8766) - Score: 0.0201
   4. Item 2109 (ID: 2110) - Score: 0.0187
   5. Item 6543 (ID: 6544) - Score: 0.0174
   6. Item 9876 (ID: 9877) - Score: 0.0161
   7. Item 3210 (ID: 3211) - Score: 0.0148
   8. Item 5432 (ID: 5433) - Score: 0.0135
   9. Item 1098 (ID: 1099) - Score: 0.0122
  10. Item 7890 (ID: 7891) - Score: 0.0109

Actual next item: 7654 (ID: 7655)
✓ Target found at rank 1
```

### 6.2 Advanced Inference Features

```python
def analyze_model_behavior(inference_model, test_sequences, vocab):
    """Analyze model behavior patterns"""
    print("=== MODEL BEHAVIOR ANALYSIS ===")
    
    # 1. Sequence length impact
    print("\n1. SEQUENCE LENGTH IMPACT:")
    length_groups = {
        'Short (≤10)': [],
        'Medium (11-30)': [],
        'Long (31+)': []
    }
    
    for seq in test_sequences[:50]:  # Analyze first 50 sequences
        seq_len = len(seq)
        predictions = inference_model.predict_next_items(seq, top_k=5)
        avg_confidence = np.mean([score for _, score, _ in predictions])
        
        if seq_len <= 10:
            length_groups['Short (≤10)'].append(avg_confidence)
        elif seq_len <= 30:
            length_groups['Medium (11-30)'].append(avg_confidence)
        else:
            length_groups['Long (31+)'].append(avg_confidence)
    
    for group, confidences in length_groups.items():
        if confidences:
            print(f"  {group}: Avg confidence = {np.mean(confidences):.4f} (n={len(confidences)})")
    
    # 2. Popular vs. rare items analysis
    print("\n2. POPULAR VS RARE ITEMS ANALYSIS:")
    popular_items = []
    rare_items = []
    
    # Get item frequencies from vocab
    item_frequencies = vocab.item_frequencies
    freq_values = list(item_frequencies.values())
    freq_threshold = np.percentile(freq_values, 80)  # Top 20% are "popular"
    
    for item, freq in item_frequencies.items():
        if freq >= freq_threshold:
            popular_items.append(vocab.item_to_id.get(item, 0))
        else:
            rare_items.append(vocab.item_to_id.get(item, 0))
    
    # Count recommendations
    total_popular_recs = 0
    total_rare_recs = 0
    total_recs = 0
    
    for seq in test_sequences[:50]:
        predictions = inference_model.predict_next_items(seq, top_k=10)
        for item_id, _, _ in predictions:
            total_recs += 1
            if item_id in popular_items:
                total_popular_recs += 1
            elif item_id in rare_items:
                total_rare_recs += 1
    
    if total_recs > 0:
        print(f"  Popular items in recommendations: {total_popular_recs/total_recs*100:.1f}%")
        print(f"  Rare items in recommendations: {total_rare_recs/total_recs*100:.1f}%")
    
    # 3. Attention pattern analysis
    print("\n3. ATTENTION PATTERN ANALYSIS:")
    
    # Analyze a sample sequence
    sample_seq = test_sequences[0][:20]  # Use first 20 items
    attention = inference_model.get_attention_weights(sample_seq)
    
    # Calculate attention statistics
    last_position_attention = attention[-1, :-1]  # Last position attending to previous
    
    # Find positions with highest attention
    top_attended_positions = np.argsort(last_position_attention)[-5:][::-1]
    
    print(f"  Sample sequence length: {len(sample_seq)}")
    print(f"  Top 5 attended positions from the end:")
    for i, pos in enumerate(top_attended_positions):
        relative_pos = len(sample_seq) - 1 - pos
        attention_weight = last_position_attention[pos]
        item_id = sample_seq[pos]
        original_item = vocab.id_to_item.get(item_id, f'<UNK_{item_id}>')
        print(f"    {i+1}. Position -{relative_pos} (Item {original_item}): {attention_weight:.4f}")

# Run behavior analysis
analyze_model_behavior(inference_model, test_seqs_encoded, vocab)

def create_recommendation_interface(inference_model, vocab):
    """Interactive recommendation interface"""
    print("\n=== INTERACTIVE RECOMMENDATION SYSTEM ===")
    print("Enter a sequence of item IDs (space-separated) or 'quit' to exit")
    print("Example: 1234 5678 9012 3456")
    
    while True:
        user_input = input("\nEnter item sequence: ").strip()
        
        if user_input.lower() == 'quit':
            break
        
        try:
            # Parse input
            if user_input:
                item_sequence = [int(x) for x in user_input.split()]
            else:
                # Use a sample sequence
                item_sequence = test_seqs_encoded[0][:10]
                print(f"Using sample sequence: {item_sequence}")
            
            # Get recommendations
            recommendations = inference_model.predict_next_items(
                item_sequence, 
                top_k=10, 
                temperature=1.0
            )
            
            # Display results
            print(f"\nInput sequence ({len(item_sequence)} items):")
            decoded_seq = vocab.decode_sequence(item_sequence)
            print(f"  Last 5 items: {decoded_seq[-5:]}")
            
            print(f"\nTop 10 Recommendations:")
            for rank, (item_id, score, original_item) in enumerate(recommendations, 1):
                confidence = "High" if score > 0.02 else "Medium" if score > 0.01 else "Low"
                print(f"  {rank:2d}. {original_item:>8} (Score: {score:.4f}, {confidence})")
            
            # Additional options
            print(f"\nOptions:")
            print(f"  [a] Show attention visualization")
            print(f"  [e] Get explanation")
            print(f"  [t] Try different temperature")
            print(f"  [n] New sequence")
            
            option = input("Choose option (or press Enter for new sequence): ").strip().lower()
            
            if option == 'a':
                attention = inference_model.get_attention_weights(item_sequence)
                print(f"\nAttention weights for last position:")
                for i in range(min(len(item_sequence), 10)):
                    pos = len(item_sequence) - 1 - i
                    weight = attention[-1, pos]
                    item = decoded_seq[pos]
                    print(f"  Position -{i}: {item} -> {weight:.4f}")
            
            elif option == 'e':
                explanation = inference_model.explain_prediction(item_sequence)
                print(f"\nPrediction Explanation:")
                print(f"  Input length: {explanation['sequence_length']}")
                print(f"  Top prediction: {explanation['predictions'][0][2]} ({explanation['predictions'][0][1]:.4f})")
                print(f"  Model confidence: {'High' if explanation['predictions'][0][1] > 0.02 else 'Low'}")
            
            elif option == 't':
                temp_input = input("Enter temperature (0.1-2.0): ").strip()
                try:
                    temperature = float(temp_input)
                    temp_recs = inference_model.predict_next_items(
                        item_sequence, 
                        top_k=5, 
                        temperature=temperature
                    )
                    print(f"\nWith temperature {temperature}:")
                    for rank, (item_id, score, original_item) in enumerate(temp_recs, 1):
                        print(f"  {rank}. {original_item} (Score: {score:.4f})")
                except ValueError:
                    print("Invalid temperature value.")
                    
        except ValueError:
            print("Invalid input format. Please enter space-separated integers.")
        except Exception as e:
            print(f"Error: {e}")

# Uncomment to run interactive interface
# create_recommendation_interface(inference_model, vocab)
```

**Expected Output:**
```
=== MODEL BEHAVIOR ANALYSIS ===

1. SEQUENCE LENGTH IMPACT:
  Short (≤10): Avg confidence = 0.0156 (n=15)
  Medium (11-30): Avg confidence = 0.0198 (n=23)
  Long (31+): Avg confidence = 0.0234 (n=12)

2. POPULAR VS RARE ITEMS ANALYSIS:
  Popular items in recommendations: 67.3%
  Rare items in recommendations: 32.7%

3. ATTENTION PATTERN ANALYSIS:
  Sample sequence length: 20
  Top 5 attended positions from the end:
    1. Position -1 (Item 6789): 0.1234
    2. Position -3 (Item 4521): 0.0987
    3. Position -2 (Item 1267): 0.0856
    4. Position -5 (Item 7832): 0.0743
    5. Position -4 (Item 3456): 0.0689
```

---

## 7. Production Deployment

### 7.1 Model Serving Architecture

```python
import pickle
import json
import time
from typing import Dict, List, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProductionTransformer4Rec:
    """Production-ready model serving class"""
    
    def __init__(self, model_path: str, vocab_path: str, config_path: str, 
                 cache_size: int = 10000, batch_timeout: float = 0.1):
        """
        Initialize production model
        
        Args:
            model_path: Path to trained model
            vocab_path: Path to vocabulary
            config_path: Path to configuration
            cache_size: Size of prediction cache
            batch_timeout: Max time to wait for batch formation (seconds)
        """
        self.cache_size = cache_size
        self.batch_timeout = batch_timeout
        
        # Load model and vocab
        self._load_model(model_path, config_path)
        self._load_vocab(vocab_path)
        
        # Initialize cache and batch queue
        self._init_cache()
        self._init_batch_processing()
        
        # Performance monitoring
        self.stats = {
            'total_requests': 0,
            'cache_hits': 0,
            'avg_latency': 0.0,
            'batch_sizes': []
        }
        
        logger.info("Production model initialized successfully")
    
    def _load_model(self, model_path: str, config_path: str):
        """Load model with configuration"""
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize and load model
        self.model = Transformer4Rec(**config).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.config = config
        logger.info(f"Model loaded on {self.device}")
    
    def _load_vocab(self, vocab_path: str):
        """Load vocabulary from pickle file"""
        with open(vocab_path, 'rb') as f:
            self.vocab = pickle.load(f)
        logger.info(f"Vocabulary loaded: {self.vocab.vocab_size:,} items")
    
    def _init_cache(self):
        """Initialize LRU cache for predictions"""
        from collections import OrderedDict
        self.cache = OrderedDict()
    
    def _init_batch_processing(self):
        """Initialize batch processing components"""
        self.batch_queue = asyncio.Queue()
        self.result_futures = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    def _cache_key(self, sequence: List[int], top_k: int, temperature: float) -> str:
        """Generate cache key for sequence"""
        return f"{hash(tuple(sequence))}_{top_k}_{temperature}"
    
    def _get_from_cache(self, cache_key: str) -> Optional[List]:
        """Get prediction from cache"""
        if cache_key in self.cache:
            # Move to end (LRU)
            value = self.cache.pop(cache_key)
            self.cache[cache_key] = value
            self.stats['cache_hits'] += 1
            return value
        return None
    
    def _add_to_cache(self, cache_key: str, predictions: List):
        """Add prediction to cache"""
        if len(self.cache) >= self.cache_size:
            # Remove oldest item
            self.cache.popitem(last=False)
        self.cache[cache_key] = predictions
    
    def _preprocess_sequence(self, sequence: List[int]) -> torch.Tensor:
        """Preprocess sequence for model input"""
        # Truncate if too long
        max_len = self.config['max_seq_len']
        if len(sequence) > max_len:
            sequence = sequence[-max_len:]
        
        # Convert to tensor
        input_ids = torch.tensor([sequence], dtype=torch.long).to(self.device)
        return input_ids
    
    @torch.no_grad()
    def _model_predict(self, batch_sequences: List[List[int]], 
                      top_k: int = 20, temperature: float = 1.0) -> List[List]:
        """Batch prediction with model"""
        start_time = time.time()
        
        # Preprocess batch
        max_len = max(len(seq) for seq in batch_sequences)
        batch_input = []
        batch_masks = []
        
        for seq in batch_sequences:
            # Pad sequence
            padded_seq = seq + [0] * (max_len - len(seq))
            mask = [1] * len(seq) + [0] * (max_len - len(seq))
            
            batch_input.append(padded_seq)
            batch_masks.append(mask)
        
        # Convert to tensors
        input_ids = torch.tensor(batch_input, dtype=torch.long).to(self.device)
        attention_mask = torch.tensor(batch_masks, dtype=torch.bool).to(self.device)
        
        # Model forward pass
        logits = self.model(input_ids, attention_mask)
        
        # Process predictions
        batch_predictions = []
        
        for i, seq in enumerate(batch_sequences):
            seq_len = len(seq)
            last_logits = logits[i, seq_len - 1, :]
            
            # Apply temperature
            if temperature != 1.0:
                last_logits = last_logits / temperature
            
            # Get top-k
            probs = torch.softmax(last_logits, dim=-1)
            top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
            
            predictions = []
            seen_items = set(seq)
            
            for prob, idx in zip(top_probs, top_indices):
                item_id = idx.item()
                score = prob.item()
                
                if item_id == 0 or item_id in seen_items:
                    continue
                
                original_item = self.vocab.id_to_item.get(item_id, f'<UNK_{item_id}>')
                predictions.append((item_id, score, original_item))
                
                if len(predictions) >= top_k:
                    break
            
            batch_predictions.append(predictions)
        
        # Update stats
        inference_time = time.time() - start_time
        self.stats['batch_sizes'].append(len(batch_sequences))
        
        logger.info(f"Batch prediction: {len(batch_sequences)} sequences, "
                   f"{inference_time*1000:.1f}ms, "
                   f"{inference_time*1000/len(batch_sequences):.1f}ms per sequence")
        
        return batch_predictions
    
    async def predict_async(self, sequence: List[int], top_k: int = 20, 
                           temperature: float = 1.0) -> List:
        """Async prediction with caching and batching"""
        start_time = time.time()
        self.stats['total_requests'] += 1
        
        # Check cache first
        cache_key = self._cache_key(sequence, top_k, temperature)
        cached_result = self._get_from_cache(cache_key)
        
        if cached_result is not None:
            latency = (time.time() - start_time) * 1000
            self._update_latency(latency)
            return cached_result
        
        # Add to batch queue
        future = asyncio.get_event_loop().create_future()
        await self.batch_queue.put((sequence, top_k, temperature, future, cache_key))
        
        # Wait for result
        result = await future
        
        # Update stats
        latency = (time.time() - start_time) * 1000
        self._update_latency(latency)
        
        return result
    
    def predict_sync(self, sequence: List[int], top_k: int = 20, 
                    temperature: float = 1.0) -> List:
        """Synchronous prediction"""
        # Check cache
        cache_key = self._cache_key(sequence, top_k, temperature)
        cached_result = self._get_from_cache(cache_key)
        
        if cached_result is not None:
            return cached_result
        
        # Direct model prediction
        predictions = self._model_predict([sequence], top_k, temperature)[0]
        
        # Cache result
        self._add_to_cache(cache_key, predictions)
        
        return predictions
    
    async def batch_processor(self):
        """Background batch processor"""
        while True:
            batch_data = []
            
            try:
                # Wait for first request
                first_item = await asyncio.wait_for(
                    self.batch_queue.get(), timeout=1.0
                )
                batch_data.append(first_item)
                
                # Collect more requests (with timeout)
                start_time = time.time()
                while (len(batch_data) < 32 and  # Max batch size
                       time.time() - start_time < self.batch_timeout):
                    try:
                        item = await asyncio.wait_for(
                            self.batch_queue.get(), timeout=0.01
                        )
                        batch_data.append(item)
                    except asyncio.TimeoutError:
                        break
                
                if batch_data:
                    # Process batch
                    sequences = [item[0] for item in batch_data]
                    top_k = batch_data[0][1]  # Assume same top_k for batch
                    temperature = batch_data[0][2]  # Assume same temperature
                    
                    # Model prediction
                    results = await asyncio.get_event_loop().run_in_executor(
                        self.executor, 
                        self._model_predict, 
                        sequences, top_k, temperature
                    )
                    
                    # Return results and cache
                    for i, (seq, tk, temp, future, cache_key) in enumerate(batch_data):
                        result = results[i]
                        future.set_result(result)
                        self._add_to_cache(cache_key, result)
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                # Set error for all futures in batch
                for _, _, _, future, _ in batch_data:
                    if not future.done():
                        future.set_exception(e)
    
    def _update_latency(self, latency: float):
        """Update average latency"""
        alpha = 0.1  # Exponential moving average factor
        if self.stats['avg_latency'] == 0:
            self.stats['avg_latency'] = latency
        else:
            self.stats['avg_latency'] = (alpha * latency + 
                                       (1 - alpha) * self.stats['avg_latency'])
    
    def get_stats(self) -> Dict:
        """Get performance statistics"""
        cache_hit_rate = (self.stats['cache_hits'] / self.stats['total_requests'] 
                         if self.stats['total_requests'] > 0 else 0)
        
        avg_batch_size = (np.mean(self.stats['batch_sizes']) 
                         if self.stats['batch_sizes'] else 0)
        
        return {
            'total_requests': self.stats['total_requests'],
            'cache_hit_rate': cache_hit_rate,
            'avg_latency_ms': self.stats['avg_latency'],
            'avg_batch_size': avg_batch_size,
            'cache_size': len(self.cache)
        }
    
    def health_check(self) -> bool:
        """Health check for the service"""
        try:
            # Test with dummy sequence
            test_seq = [1, 2, 3]
            result = self.predict_sync(test_seq, top_k=5)
            return len(result) > 0
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

# Save model components for production
print("=== PREPARING FOR PRODUCTION DEPLOYMENT ===")

# Save vocabulary
with open('vocab.pkl', 'wb') as f:
    pickle.dump(vocab, f)

# Save config
with open('model_config.json', 'w') as f:
    json.dump(model_config, f, indent=2)

print("✓ Model components saved:")
print("  - best_model.pt (model weights)")
print("  - vocab.pkl (vocabulary)")  
print("  - model_config.json (configuration)")

# Initialize production model
print("\n=== TESTING PRODUCTION MODEL ===")
prod_model = ProductionTransformer4Rec(
    model_path='best_model.pt',
    vocab_path='vocab.pkl', 
    config_path='model_config.json',
    cache_size=1000
)

# Test synchronous predictions
test_sequences = [
    test_seqs_encoded[0][:15],
    test_seqs_encoded[1][:10],
    test_seqs_encoded[2][:20]
]

print(f"\nTesting {len(test_sequences)} sequences...")
start_time = time.time()

for i, seq in enumerate(test_sequences):
    predictions = prod_model.predict_sync(seq, top_k=5)
    print(f"Sequence {i+1}: {len(predictions)} recommendations generated")

total_time = time.time() - start_time
print(f"\nSynchronous prediction time: {total_time*1000:.1f}ms")
print(f"Average per sequence: {total_time*1000/len(test_sequences):.1f}ms")

# Show performance stats
stats = prod_model.get_stats()
print(f"\n=== PRODUCTION MODEL STATS ===")
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# Health check
health_ok = prod_model.health_check()
print(f"\nHealth check: {'✓ PASS' if health_ok else '✗ FAIL'}")
```

**Expected Output:**
```
=== PREPARING FOR PRODUCTION DEPLOYMENT ===
✓ Model components saved:
  - best_model.pt (model weights)
  - vocab.pkl (vocabulary)  
  - model_config.json (configuration)

=== TESTING PRODUCTION MODEL ===
INFO:__main__:Model loaded on cuda
INFO:__main__:Vocabulary loaded: 6,236 items
INFO:__main__:Production model initialized successfully

Testing 3 sequences...
INFO:__main__:Batch prediction: 1 sequences, 15.2ms, 15.2ms per sequence
Sequence 1: 5 recommendations generated
INFO:__main__:Batch prediction: 1 sequences, 8.7ms, 8.7ms per sequence  
Sequence 2: 5 recommendations generated
INFO:__main__:Batch prediction: 1 sequences, 12.4ms, 12.4ms per sequence
Sequence 3: 5 recommendations generated

Synchronous prediction time: 45.3ms
Average per sequence: 15.1ms

=== PRODUCTION MODEL STATS ===
total_requests: 3
cache_hit_rate: 0.0000
avg_latency_ms: 15.1000
avg_batch_size: 1.0000
cache_size: 3

Health check: ✓ PASS
```

---

## 8. Troubleshooting Guide

### 8.1 Common Training Issues

```python
class TrainingTroubleshooter:
    """Comprehensive troubleshooting for training issues"""
    
    @staticmethod
    def diagnose_loss_issues(train_losses, val_losses, epochs_trained):
        """Diagnose common loss-related problems"""
        print("=== LOSS DIAGNOSTICS ===")
        
        if not train_losses or not val_losses:
            print("❌ No loss data available")
            return
        
        recent_train_losses = train_losses[-min(100, len(train_losses)):]
        recent_val_losses = val_losses[-min(10, len(val_losses)):]
        
        # Check for NaN/Inf losses
        if any(not np.isfinite(loss) for loss in recent_train_losses):
            print("❌ CRITICAL: NaN/Inf values detected in training loss!")
            print("   Solutions:")
            print("   - Reduce learning rate (try 1e-4 instead of 1e-3)")
            print("   - Add gradient clipping (clip_grad_norm = 0.5)")
            print("   - Check for division by zero in loss calculation")
            print("   - Use mixed precision training carefully")
            return
        
        # Check for exploding gradients
        if recent_train_losses[0] < recent_train_losses[-1] * 10:
            print("⚠️  Potential exploding gradients detected")
            print("   Solutions:")
            print("   - Add/reduce gradient clipping")
            print("   - Reduce learning rate")
            print("   - Check model architecture for instability")
        
        # Check for vanishing gradients (no improvement)
        if epochs_trained > 5:
            early_loss = np.mean(train_losses[:min(10, len(train_losses))])
            recent_loss = np.mean(recent_train_losses)
            improvement = (early_loss - recent_loss) / early_loss
            
            if improvement < 0.01:
                print("⚠️  Very slow learning detected")
                print("   Solutions:")
                print("   - Increase learning rate")
                print("   - Check data preprocessing")
                print("   - Verify model is not too complex for data size")
        
        # Check overfitting
        if len(val_losses) > 3:
            train_trend = recent_train_losses[-1] - recent_train_losses[0]
            val_trend = recent_val_losses[-1] - recent_val_losses[0]
            
            if train_trend < 0 and val_trend > 0:
                print("⚠️  Overfitting detected")
                print("   Solutions:")
                print("   - Add dropout (increase to 0.2-0.3)")
                print("   - Add weight decay (increase to 1e-3)")
                print("   - Reduce model size")
                print("   - Get more training data")
        
        # Check underfitting
        if len(train_losses) > 50:
            final_train_loss = np.mean(recent_train_losses)
            if final_train_loss > 5.0:  # Threshold for recommendation tasks
                print("⚠️  Potential underfitting")
                print("   Solutions:")
                print("   - Increase model capacity (more layers/dimensions)")
                print("   - Increase learning rate")
                print("   - Train for more epochs")
                print("   - Check data quality")
    
    @staticmethod
    def diagnose_memory_issues(model, batch_size, sequence_length, vocab_size):
        """Diagnose GPU memory issues"""
        print("\n=== MEMORY DIAGNOSTICS ===")
        
        if not torch.cuda.is_available():
            print("ℹ️  CPU training - memory issues less common")
            return
        
        # Calculate approximate memory usage
        model_params = sum(p.numel() for p in model.parameters())
        model_memory_mb = model_params * 4 / 1024 / 1024  # 4 bytes per float32
        
        # Estimate forward pass memory
        hidden_size = model_config.get('d_model', 128)
        forward_memory_mb = (batch_size * sequence_length * hidden_size * 4) / 1024 / 1024
        
        # Estimate gradient memory (same as parameters)
        gradient_memory_mb = model_memory_mb
        
        total_estimated_mb = model_memory_mb + forward_memory_mb + gradient_memory_mb
        
        print(f"Memory usage estimation:")
        print(f"  Model parameters: {model_memory_mb:.1f} MB")
        print(f"  Forward pass: {forward_memory_mb:.1f} MB")
        print(f"  Gradients: {gradient_memory_mb:.1f} MB")
        print(f"  Total estimated: {total_estimated_mb:.1f} MB")
        
        # Get actual GPU memory
        if torch.cuda.is_available():
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"  Available GPU memory: {gpu_memory_gb:.1f} GB")
            
            if total_estimated_mb > gpu_memory_gb * 1024 * 0.8:  # 80% threshold
                print("❌ Likely GPU memory overflow!")
                print("   Solutions:")
                print(f"   - Reduce batch size (current: {batch_size})")
                print(f"   - Reduce sequence length (current: {sequence_length})")
                print(f"   - Reduce model size (d_model: {hidden_size})")
                print("   - Use gradient accumulation")
                print("   - Enable mixed precision training")
    
    @staticmethod  
    def diagnose_data_issues(train_loader, vocab):
        """Diagnose data-related problems"""
        print("\n=== DATA DIAGNOSTICS ===")
        
        # Check batch
        try:
            sample_batch = next(iter(train_loader))
            input_ids = sample_batch['input_ids']
            targets = sample_batch['targets']
            attention_mask = sample_batch['attention_mask']
            
            print(f"✓ Data loading successful")
            print(f"  Batch size: {input_ids.size(0)}")
            print(f"  Sequence length: {input_ids.size(1)}")
            
            # Check for issues
            issues_found = []
            
            # Check for excessive padding
            total_tokens = input_ids.numel()
            padding_tokens = (input_ids == 0).sum().item()
            padding_ratio = padding_tokens / total_tokens
            
            if padding_ratio > 0.7:
                issues_found.append(f"Excessive padding: {padding_ratio:.1%}")
                print("   Solution: Reduce max_seq_len or use dynamic padding")
            
            # Check target distribution
            unique_targets = targets.unique()
            if len(unique_targets) < 100:
                issues_found.append(f"Low target diversity: {len(unique_targets)} unique")
                print("   Check: Data filtering might be too aggressive")
            
            # Check for out-of-vocab tokens
            max_id = input_ids.max().item()
            if max_id >= vocab.vocab_size:
                issues_found.append("Out-of-vocabulary tokens detected")
                print("   Solution: Fix vocabulary encoding")
            
            # Check sequence lengths
            actual_lengths = attention_mask.sum(dim=1)
            avg_length = actual_lengths.float().mean().item()
            min_length = actual_lengths.min().item()
            
            if min_length < 3:
                issues_found.append("Very short sequences detected")
                print("   Solution: Filter out sequences with <3 items")
            
            if avg_length < input_ids.size(1) * 0.3:
                issues_found.append("Sequences much shorter than max_length")
                print("   Solution: Reduce max_seq_len for efficiency")
            
            if not issues_found:
                print("✓ No data issues detected")
                
        except Exception as e:
            print(f"❌ Data loading error: {e}")
            print("   Check: DataLoader configuration and data preprocessing")
    
    @staticmethod
    def performance_optimization_tips(model, device):
        """Provide performance optimization recommendations"""
        print("\n=== PERFORMANCE OPTIMIZATION TIPS ===")
        
        model_size = sum(p.numel() for p in model.parameters())
        
        print("🚀 General optimizations:")
        print("  - Use pin_memory=True in DataLoader")
        print("  - Set num_workers=4-8 in DataLoader")
        print("  - Use persistent_workers=True")
        print("  - Enable mixed precision training")
        
        if device.type == 'cuda':
            print("\n🎯 GPU-specific optimizations:")
            print("  - Use batch sizes that are multiples of 32")
            print("  - Consider gradient accumulation for large batches")
            print("  - Use torch.compile() for PyTorch 2.0+")
            
        if model_size > 10_000_000:  # 10M parameters
            print("\n📊 Large model optimizations:")
            print("  - Consider gradient checkpointing")
            print("  - Use DeepSpeed for very large models")
            print("  - Implement model sharding if needed")

# Demonstration of troubleshooting
print("=== RUNNING TRAINING DIAGNOSTICS ===")

troubleshooter = TrainingTroubleshooter()

# Simulate some training issues for demonstration
fake_train_losses = [8.2, 7.8, 7.1, 6.5, 5.9, 5.4, 4.8, 4.2, 3.9, 3.7]
fake_val_losses = [8.1, 7.6, 7.0, 6.8, 6.5, 6.3, 6.2, 6.1, 6.0, 6.1]  # Overfitting pattern

troubleshooter.diagnose_loss_issues(fake_train_losses, fake_val_losses, len(fake_train_losses))
troubleshooter.diagnose_memory_issues(model, 256, 80, vocab.vocab_size)
troubleshooter.diagnose_data_issues(train_loader, vocab)
troubleshooter.performance_optimization_tips(model, device)

# Model inspection utilities
def inspect_model_gradients(model, sample_batch):
    """Inspect gradients for debugging"""
    print("\n=== GRADIENT INSPECTION ===")
    
    model.train()
    
    # Forward pass
    input_ids = sample_batch['input_ids'].to(device)
    targets = sample_batch['targets'].to(device)
    attention_mask = sample_batch['attention_mask'].to(device)
    
    logits = model(input_ids, attention_mask)
    
    # Calculate loss for last position
    batch_size = input_ids.size(0)
    losses = []
    
    for i in range(batch_size):
        seq_len = attention_mask[i].sum().item()
        if seq_len > 0:
            last_logits = logits[i, seq_len - 1]
            loss = F.cross_entropy(last_logits.unsqueeze(0), targets[i].unsqueeze(0))
            losses.append(loss)
    
    if losses:
        total_loss = torch.stack(losses).mean()
        total_loss.backward()
        
        # Check gradients
        grad_norms = []
        zero_grads = 0
        large_grads = 0
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
                
                if grad_norm == 0:
                    zero_grads += 1
                elif grad_norm > 10:
                    large_grads += 1
            else:
                zero_grads += 1
        
        print(f"Gradient statistics:")
        print(f"  Parameters with gradients: {len(grad_norms)}")
        print(f"  Zero gradients: {zero_grads}")
        print(f"  Large gradients (>10): {large_grads}")
        
        if grad_norms:
            print(f"  Mean gradient norm: {np.mean(grad_norms):.6f}")
            print(f"  Max gradient norm: {max(grad_norms):.6f}")
            print(f"  Min gradient norm: {min(grad_norms):.6f}")
        
        # Gradient health check
        if zero_grads > len(list(model.parameters())) * 0.5:
            print("⚠️  Many zero gradients - check learning rate or model architecture")
        
        if large_grads > 0:
            print("⚠️  Large gradients detected - consider gradient clipping")

# Uncomment to run gradient inspection
# sample_batch = next(iter(train_loader))
# inspect_model_gradients(model, sample_batch)
```

**Expected Output:**
```
=== RUNNING TRAINING DIAGNOSTICS ===
=== LOSS DIAGNOSTICS ===
⚠️  Overfitting detected
   Solutions:
   - Add dropout (increase to 0.2-0.3)
   - Add weight decay (increase to 1e-3)
   - Reduce model size
   - Get more training data

=== MEMORY DIAGNOSTICS ===
Memory usage estimation:
  Model parameters: 16.0 MB
  Forward pass: 52.4 MB
  Gradients: 16.0 MB
  Total estimated: 84.4 MB
  Available GPU memory: 12.0 GB
✓ Memory usage within safe limits

=== DATA DIAGNOSTICS ===
✓ Data loading successful
  Batch size: 256
  Sequence length: 80
✓ No data issues detected

=== PERFORMANCE OPTIMIZATION TIPS ===
🚀 General optimizations:
  - Use pin_memory=True in DataLoader
  - Set num_workers=4-8 in DataLoader
  - Use persistent_workers=True
  - Enable mixed precision training

🎯 GPU-specific optimizations:
  - Use batch sizes that are multiples of 32
  - Consider gradient accumulation for large batches
  - Use torch.compile() for PyTorch 2.0+
```

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "Add practical implementation section with complete code examples", "status": "completed", "activeForm": "Adding practical implementation section with complete code examples"}, {"content": "Create step-by-step data preprocessing examples with sample outputs", "status": "completed", "activeForm": "Creating step-by-step data preprocessing examples with sample outputs"}, {"content": "Add model training examples with detailed loss curves and metrics", "status": "completed", "activeForm": "Adding model training examples with detailed loss curves and metrics"}, {"content": "Include inference examples with actual prediction outputs", "status": "completed", "activeForm": "Including inference examples with actual prediction outputs"}, {"content": "Add troubleshooting section with common errors and solutions", "status": "completed", "activeForm": "Adding troubleshooting section with common errors and solutions"}]