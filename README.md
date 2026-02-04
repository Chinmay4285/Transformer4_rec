# Transformer4Rec: Sequential Recommendation System

Production-grade implementation of transformer-based sequential recommendation using NVIDIA's Transformer4Rec framework. Demonstrates session-based recommendation with GPU-accelerated training and evaluation on e-commerce datasets.

## Overview

This project implements a complete sequential recommendation pipeline using transformer architectures to capture temporal user behavior patterns. Built on Transformer4Rec (Merlin framework), it shows how attention mechanisms can model complex item-to-item relationships in user sessions for next-item prediction.

**Core capabilities:**
- Session-based sequential modeling with multi-head self-attention
- GPU-accelerated training pipeline (NVIDIA Merlin stack)
- Real-world e-commerce dataset processing
- Industry-standard evaluation metrics (HR@K, NDCG@K, MRR)
- Inference pipeline for production recommendations

## Architecture

```
User Session: [item₁, item₂, ..., itemₜ₋₁] → Predict: itemₜ

┌─────────────────────────────────────────┐
│   Transformer4Rec Architecture          │
├─────────────────────────────────────────┤
│  Input: Session Sequence                │
│     ↓                                   │
│  Item Embeddings (128-d)                │
│     ↓                                   │
│  Positional Encoding                    │
│     ↓                                   │
│  Multi-Head Self-Attention (4 heads)    │
│     ↓                                   │
│  Feed-Forward Network                   │
│     ↓                                   │
│  Next-Item Prediction Head              │
└─────────────────────────────────────────┘
```

**Key Components:**
- **Session encoder**: Transformer layers process variable-length sequences
- **Attention mechanism**: Captures item co-occurrence and sequential patterns
- **Next-item prediction**: Classification over item catalog with top-K retrieval

## Quick Start

```bash
# Clone and setup environment
git clone https://github.com/Chinmay4285/Transformer4_rec.git
cd Transformer4_rec

# Install dependencies (requires CUDA-enabled GPU)
conda env create -f environment.yml
conda activate transformer4rec

# Alternative: pip install
pip install -r requirements.txt

# Verify GPU availability
python check_status.py

# Fast preprocessing (optimized for RTX 3060)
python fast_preprocessing.py

# Train model
python simple_training.py

# Generate recommendations
python quick_inference.py
```

**Training time**: ~20-30 minutes on RTX 3060 for standard e-commerce dataset

## Repository Structure

```
Transformer4_rec/
├── src/                          # Core implementation
│   ├── data_preprocessing.py     # Session extraction and feature engineering
│   ├── model.py                  # Transformer4Rec model definition
│   ├── training.py               # Training loop with GPU optimization
│   ├── evaluation.py             # Metrics computation (HR, NDCG, MRR)
│   └── inference.py              # Recommendation generation
├── configs/
│   └── model_config.yaml         # Hyperparameters and architecture settings
├── notebooks/
│   ├── 01_data_exploration.ipynb # EDA and dataset statistics
│   ├── 02_model_training.ipynb   # Interactive training
│   └── 03_evaluation.ipynb       # Results analysis
├── data/
│   ├── raw/                      # Original datasets
│   ├── processed/                # Preprocessed sessions
│   └── splits/                   # Train/validation/test sets
├── models/                       # Saved model checkpoints
├── results/                      # Training logs and metrics
├── fast_preprocessing.py         # Optimized preprocessing script
├── simple_training.py            # Standalone training script
├── quick_inference.py            # Inference demo
└── check_status.py               # Environment verification
```

## Technical Stack

- **Framework**: Transformer4Rec (NVIDIA Merlin)
- **Deep Learning**: PyTorch with CUDA 11.8+
- **Data Processing**: cuDF, pandas, numpy
- **Hardware**: NVIDIA RTX 3060 (6GB VRAM) or better
- **Environment**: Python 3.9+, conda recommended

## Datasets

**Primary**: E-commerce user session data (clickstream)
- Session length: 2-50 items
- Catalog size: 10K-100K items
- Temporal split: Chronological train/val/test

**Data schema:**
```
session_id | user_id | item_id | timestamp | category | price
```

## Model Configuration

Key hyperparameters (see `configs/model_config.yaml`):

```yaml
model:
  d_model: 128                # Embedding dimension
  n_heads: 4                  # Multi-head attention heads
  n_layers: 2                 # Transformer blocks
  dropout: 0.1
  max_sequence_length: 20     # Max items per session
  
training:
  batch_size: 512             # Optimized for 6GB VRAM
  learning_rate: 0.001
  epochs: 20
  optimizer: AdamW
  scheduler: CosineAnnealing
```

## Evaluation Metrics

**Ranking metrics** (top-K recommendations):
- **Hit Rate @ K**: Fraction of test items in top-K predictions
- **NDCG @ K**: Normalized Discounted Cumulative Gain (position-aware)
- **MRR**: Mean Reciprocal Rank of first relevant item
- **Coverage**: Percentage of catalog recommended

**Typical results** (e-commerce session data):
```
HR@10: 0.65-0.75
NDCG@10: 0.45-0.55
MRR: 0.35-0.45
Coverage: 40-60%
```

## Usage Examples

```python
# Load trained model
from src.model import Transformer4RecModel
from src.inference import generate_recommendations

model = Transformer4RecModel.load_checkpoint('models/best_model.pth')

# Generate recommendations for session
session = [item_123, item_456, item_789]
recommendations = generate_recommendations(
    model, 
    session, 
    top_k=10,
    diversity_weight=0.2
)

print(recommendations)
# [(item_991, score=0.87), (item_234, score=0.76), ...]
```

## Key Learnings & Implementation Notes

1. **Session preprocessing**: Filtering short sessions (<2 items) and handling long-tail items improves convergence
2. **Attention patterns**: Model learns "also viewed/bought" patterns and temporal ordering
3. **GPU optimization**: Batch padding and mixed-precision training essential for 6GB VRAM
4. **Cold-start handling**: Item embeddings initialized with content features (category, price)
5. **Evaluation**: Temporal splits prevent data leakage; next-item prediction mimics production

## Limitations & Future Work

- **Scalability**: Current implementation handles catalogs up to ~100K items; larger catalogs need hierarchical softmax or negative sampling
- **Context features**: Add time-of-day, device, location for context-aware recommendations
- **Multi-objective**: Incorporate diversity, novelty, and business objectives beyond relevance
- **Real-time inference**: Add caching and approximate nearest neighbor search for sub-ms latency
- **A/B testing framework**: Production deployment requires experimentation infrastructure

## References

- Transformer4Rec: [NVIDIA Merlin Documentation](https://nvidia-merlin.github.io/Transformers4Rec/)
- Paper: "Transformers4Rec: Bridging the Gap between NLP and Sequential/Session-Based Recommendation"
- Dataset: E-commerce session logs (anonymized)