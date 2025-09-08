"""
Transformer4Rec Model Implementation for Sequential Recommendation.

This script defines the complete Transformer4Rec architecture optimized for the RTX 3060.
We'll build a transformer model that learns from user interaction sequences to predict
the next item a user will interact with.

Key Concepts:
- Self-attention: Learn relationships between items in a sequence
- Positional encoding: Understand order of interactions
- Causality: Only attend to past items (no future leakage)
- Next-item prediction: Core task for sequential recommendation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import transformers4rec.torch as tr4r
from transformers4rec.torch import TabularSequenceFeatures, Head
from transformers4rec.config.trainer import T4RecTrainingArguments
import pandas as pd
import numpy as np
import pickle
import os
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

class SequentialRecommendationDataset(Dataset):
    """
    PyTorch Dataset for sequential recommendation.
    
    This dataset handles the conversion of preprocessed data into the format
    expected by Transformer4Rec, including proper padding and masking.
    """
    
    def __init__(self, 
                 data_path: str,
                 metadata_path: str,
                 max_sequence_length: int = 50):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to preprocessed parquet file
            metadata_path: Path to preprocessing metadata
            max_sequence_length: Maximum sequence length for padding
        """
        self.data = pd.read_parquet(data_path)
        self.max_sequence_length = max_sequence_length
        
        # Load preprocessing metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
            
        self.vocab_sizes = self.metadata['vocab_sizes']
        
        # Group by session for sequence creation
        self.sessions = self.data.groupby('session_id').apply(
            lambda x: x.sort_values('timestamp')
        ).reset_index(drop=True)
        
        print(f"📊 Dataset initialized with {len(self.sessions):,} interactions")
        print(f"📊 Vocabulary sizes: {self.vocab_sizes}")
    
    def __len__(self):
        return len(self.sessions.groupby('session_id'))
    
    def __getitem__(self, idx):
        """
        Get a single training example.
        
        Returns a dictionary with:
        - input_ids: Item sequence (padded)
        - attention_mask: Mask for padding tokens
        - labels: Target items for next-item prediction
        """
        # Get session data
        session_data = self.sessions[self.sessions['session_id'] == idx]
        
        # Extract item sequence
        item_ids = session_data['item_id'].tolist()
        
        # Create input sequence and targets
        # For sequence [A, B, C, D], create:
        # inputs: [A, B, C], targets: [B, C, D]
        if len(item_ids) < 2:
            # Handle edge case of very short sequences
            item_ids = item_ids + [0] * (2 - len(item_ids))
            
        inputs = item_ids[:-1]
        targets = item_ids[1:]
        
        # Pad or truncate to max length
        if len(inputs) > self.max_sequence_length:
            inputs = inputs[-self.max_sequence_length:]
            targets = targets[-self.max_sequence_length:]
        else:
            # Pad with zeros
            padding_length = self.max_sequence_length - len(inputs)
            inputs = [0] * padding_length + inputs
            targets = [0] * padding_length + targets
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = [1 if x != 0 else 0 for x in inputs]
        
        return {
            'input_ids': torch.tensor(inputs, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(targets, dtype=torch.long)
        }

class TransformerRecommendationModel(nn.Module):
    """
    Complete Transformer4Rec model for sequential recommendation.
    
    Architecture:
    1. Item Embedding Layer: Convert item IDs to dense vectors
    2. Positional Encoding: Add position information
    3. Transformer Layers: Self-attention mechanism
    4. Prediction Head: Output probabilities over items
    
    This is optimized for RTX 3060 with 12GB VRAM.
    """
    
    def __init__(self, 
                 vocab_size: int,
                 embedding_dim: int = 128,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 max_sequence_length: int = 50,
                 dropout: float = 0.1,
                 feedforward_dim: int = 512):
        """
        Initialize the transformer model.
        
        Args:
            vocab_size: Size of item vocabulary
            embedding_dim: Dimension of item embeddings
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            max_sequence_length: Maximum sequence length
            dropout: Dropout probability
            feedforward_dim: Dimension of feedforward network
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length
        
        # Item embedding layer
        self.item_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0  # Use 0 for padding
        )
        
        # Positional encoding
        self.position_embedding = nn.Embedding(
            num_embeddings=max_sequence_length,
            embedding_dim=embedding_dim
        )
        
        # Layer normalization and dropout
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation='gelu',  # GELU works better than ReLU for transformers
            batch_first=True   # Important for batch processing
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        
        # Output projection head
        self.output_projection = nn.Linear(embedding_dim, vocab_size)
        
        # Initialize weights
        self._init_weights()
        
        print(f"🤖 Model initialized with {self.count_parameters():,} parameters")
        print(f"📊 Memory estimate: ~{self.estimate_memory_usage():.1f} MB")
    
    def _init_weights(self):
        """Initialize model weights following transformer best practices."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def estimate_memory_usage(self):
        """Estimate memory usage in MB."""
        param_memory = self.count_parameters() * 4  # 4 bytes per float32
        return param_memory / (1024 * 1024)
    
    def create_causal_mask(self, seq_length: int, device: torch.device):
        """
        Create causal attention mask to prevent attention to future items.
        
        This is crucial for sequential recommendation - the model should only
        see past items when predicting the next one.
        """
        mask = torch.triu(torch.ones(seq_length, seq_length, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float('-inf'))
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        Forward pass through the transformer.
        
        Args:
            input_ids: Item sequence tensor [batch_size, seq_length]
            attention_mask: Padding mask [batch_size, seq_length]
            
        Returns:
            logits: Prediction logits [batch_size, seq_length, vocab_size]
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        
        # Create position indices
        positions = torch.arange(seq_length, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Embed items and positions
        item_embeds = self.item_embedding(input_ids)  # [batch, seq, embed_dim]
        pos_embeds = self.position_embedding(positions)  # [batch, seq, embed_dim]
        
        # Combine embeddings
        embeddings = item_embeds + pos_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        # Create masks
        # 1. Causal mask: prevent attention to future items
        causal_mask = self.create_causal_mask(seq_length, device)
        
        # 2. Padding mask: ignore padding tokens
        if attention_mask is not None:
            # Convert attention mask to transformer format
            # attention_mask: 1 for real tokens, 0 for padding
            # transformer expects: True for positions to ignore
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None
        
        # Apply transformer
        transformer_output = self.transformer(
            src=embeddings,
            mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Project to vocabulary
        logits = self.output_projection(transformer_output)
        
        return logits

class T4RecModelBuilder:
    """
    High-level builder for Transformer4Rec models using the official library.
    
    This class provides an easier interface to the official Transformer4Rec
    implementation with optimizations for the RTX 3060.
    """
    
    def __init__(self, metadata_path: str):
        """
        Initialize model builder with preprocessing metadata.
        
        Args:
            metadata_path: Path to preprocessing metadata pickle file
        """
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
            
        self.vocab_sizes = self.metadata['vocab_sizes']
        self.feature_stats = self.metadata['feature_stats']
        
        print(f"📊 Loaded metadata: {self.vocab_sizes}")
    
    def build_model(self,
                   embedding_dim: int = 128,
                   num_heads: int = 8,
                   num_layers: int = 4,
                   dropout: float = 0.1):
        """
        Build Transformer4Rec model using the official API.
        
        Args:
            embedding_dim: Embedding dimension
            num_heads: Number of attention heads  
            num_layers: Number of transformer layers
            dropout: Dropout rate
            
        Returns:
            model: Complete Transformer4Rec model
        """
        # Define input schema
        schema = self._create_schema()
        
        # Create tabular sequence features
        inputs = TabularSequenceFeatures.from_schema(
            schema=schema,
            max_sequence_length=self.feature_stats['max_session_length'],
            continuous_projection=embedding_dim,
            d_output=embedding_dim,
            masking="causal"  # Causal masking for sequential prediction
        )
        
        # Add transformer body
        body = tr4r.SequentialBlock(
            inputs,
            tr4r.MLPBlock([embedding_dim * 2, embedding_dim]),
            tr4r.TransformerBlock(
                d_model=embedding_dim,
                n_head=num_heads,
                n_layer=num_layers,
                dropout=dropout
            )
        )
        
        # Add prediction head
        head = Head(
            body,
            tr4r.NextItemPredictionTask(
                weight_tying=True,  # Tie input and output embeddings
                hf_format=True,
                loss_reduction="mean"
            )
        )
        
        model = tr4r.Model(head)
        
        # Move to GPU if available
        if torch.cuda.is_available():
            model = model.cuda()
            print("🔥 Model moved to GPU")
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"🤖 Official T4Rec model built with {total_params:,} parameters")
        
        return model
    
    def _create_schema(self):
        """Create schema for Transformer4Rec input features."""
        import merlin.schema as ms
        
        # Define feature schema
        schema = ms.Schema([
            ms.ColumnSchema("item_id", tags=[ms.Tags.CATEGORICAL, ms.Tags.ITEM_ID, ms.Tags.ITEM]),
            ms.ColumnSchema("user_id", tags=[ms.Tags.CATEGORICAL, ms.Tags.USER_ID, ms.Tags.USER]),
            ms.ColumnSchema("timestamp", tags=[ms.Tags.CONTINUOUS])
        ])
        
        return schema

def create_optimized_model(metadata_path: str, model_type: str = "custom"):
    """
    Factory function to create an optimized model for RTX 3060.
    
    Args:
        metadata_path: Path to preprocessing metadata
        model_type: "custom" or "official" implementation
        
    Returns:
        model: Configured model ready for training
    """
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    vocab_size = metadata['vocab_sizes']['item_id']
    max_seq_length = metadata['feature_stats']['max_session_length']
    
    if model_type == "custom":
        # Custom PyTorch implementation
        model = TransformerRecommendationModel(
            vocab_size=vocab_size,
            embedding_dim=128,      # Balanced for RTX 3060
            num_heads=8,           # Standard for transformer
            num_layers=4,          # Good performance/memory tradeoff
            max_sequence_length=max_seq_length,
            dropout=0.1,
            feedforward_dim=512    # 4x embedding_dim
        )
        
    elif model_type == "official":
        # Official Transformer4Rec implementation
        builder = T4RecModelBuilder(metadata_path)
        model = builder.build_model(
            embedding_dim=128,
            num_heads=8,
            num_layers=4,
            dropout=0.1
        )
    
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    print(f"✅ Created {model_type} model optimized for RTX 3060")
    return model

def main():
    """
    Test model creation and basic functionality.
    """
    print("🧪 Testing model implementation...")
    
    metadata_path = "data/splits/preprocessing_metadata.pkl"
    
    if not os.path.exists(metadata_path):
        print(f"❌ Metadata file not found: {metadata_path}")
        print("   Run data_preprocessing.py first!")
        return
    
    # Test custom model
    print("\n🔧 Testing custom PyTorch model...")
    custom_model = create_optimized_model(metadata_path, "custom")
    
    # Test with dummy data
    batch_size = 32
    seq_length = 20
    vocab_size = custom_model.vocab_size
    
    dummy_input = torch.randint(1, vocab_size, (batch_size, seq_length))
    dummy_mask = torch.ones(batch_size, seq_length)
    
    with torch.no_grad():
        output = custom_model(dummy_input, dummy_mask)
        print(f"✅ Custom model output shape: {output.shape}")
        print(f"   Expected: [{batch_size}, {seq_length}, {vocab_size}]")
    
    # Test GPU if available
    if torch.cuda.is_available():
        print("\n🔥 Testing GPU inference...")
        custom_model = custom_model.cuda()
        dummy_input = dummy_input.cuda()
        dummy_mask = dummy_mask.cuda()
        
        with torch.no_grad():
            gpu_output = custom_model(dummy_input, dummy_mask)
            print(f"✅ GPU inference successful: {gpu_output.shape}")
    
    print("\n🎉 Model implementation test completed!")
    print("\n📋 Next steps:")
    print("1. Run training.py to start training")
    print("2. Monitor GPU usage with nvidia-smi")
    print("3. Adjust batch size if you encounter memory issues")

if __name__ == "__main__":
    main()