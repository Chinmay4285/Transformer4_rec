# Transformer4Rec Sequential Recommendation System

A comprehensive learning project for understanding and implementing sequential recommendation systems using Transformer4Rec library.

## Project Overview

This project demonstrates how to:
- Set up Transformer4Rec with GPU support (RTX 3060)
- Process real-world e-commerce datasets for sequential recommendations
- Build and train transformer-based recommendation models
- Evaluate model performance using industry-standard metrics
- Generate recommendations for new user sessions

## Hardware Requirements

- NVIDIA RTX 3060 (12GB VRAM)
- 16GB+ RAM recommended
- Windows 11 with CUDA support

## Project Structure

```
Transformer4_rec/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── environment.yml          # Conda environment specification
├── data/                    # Dataset storage
│   ├── raw/                 # Original downloaded data
│   ├── processed/           # Cleaned and preprocessed data
│   └── splits/              # Train/validation/test splits
├── src/                     # Source code
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── training.py
│   ├── evaluation.py
│   └── inference.py
├── configs/                 # Model and training configurations
│   └── model_config.yaml
├── notebooks/               # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation.ipynb
├── models/                  # Saved model checkpoints
└── results/                 # Training logs and evaluation results
```

## Quick Start

1. **Environment Setup**: Follow instructions in `environment.yml`
2. **Data Preparation**: Run `src/data_preprocessing.py`
3. **Model Training**: Execute `src/training.py`
4. **Evaluation**: Use `src/evaluation.py`
5. **Generate Recommendations**: Run `src/inference.py`

## Learning Objectives

- Understand transformer architecture for recommendation systems
- Learn session-based sequential recommendation techniques
- Master GPU optimization for deep learning training
- Practice with real-world recommendation system evaluation metrics