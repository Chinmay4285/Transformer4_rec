"""
Training script for Transformer4Rec sequential recommendation model.

This script handles the complete training pipeline with optimizations for RTX 3060:
- Mixed precision training for faster training and memory efficiency
- Gradient accumulation for effective larger batch sizes
- Learning rate scheduling and early stopping
- Comprehensive logging and checkpointing
- Memory management for 12GB VRAM

Key Training Concepts:
- Next-item prediction: Predict the next item in a sequence
- Causal language modeling: Use past items to predict future items
- Sequential learning: Learn temporal patterns in user behavior
"""

import os
import sys
import yaml
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import pandas as pd
import numpy as np
from tqdm import tqdm
import wandb
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from model import TransformerRecommendationModel, SequentialRecommendationDataset, create_optimized_model

class T4RecTrainer:
    """
    Complete training pipeline for Transformer4Rec models.
    
    This trainer handles:
    - Data loading with optimal batch sizes for RTX 3060
    - Mixed precision training for memory efficiency
    - Learning rate scheduling and optimization
    - Model checkpointing and early stopping
    - Comprehensive metrics tracking
    """
    
    def __init__(self, config_path: str):
        """
        Initialize trainer with configuration.
        
        Args:
            config_path: Path to model configuration YAML file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set device
        self.device = self._setup_device()
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler() if self.config['training']['precision'] == 16 else None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('-inf')
        self.training_history = []
        
        # Create output directories
        self.setup_directories()
        
        print(f"🚀 Trainer initialized for device: {self.device}")
    
    def _setup_device(self):
        """Setup and validate GPU device."""
        if self.config['hardware']['device'] == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = self.config['hardware']['device']
        
        if device == 'cuda':
            gpu_id = self.config['hardware']['gpu_id']
            if torch.cuda.device_count() > gpu_id:
                device = f'cuda:{gpu_id}'
                print(f"🔥 Using GPU: {torch.cuda.get_device_name(gpu_id)}")
                print(f"📊 GPU Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1e9:.1f} GB")
            else:
                print(f"⚠️ GPU {gpu_id} not available, falling back to CPU")
                device = 'cpu'
        
        return torch.device(device)
    
    def setup_directories(self):
        """Create necessary directories for outputs."""
        self.output_dir = f"models/{self.config['logging']['experiment_name']}"
        self.log_dir = self.config['logging']['logging_dir']
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs("results", exist_ok=True)
        
        print(f"📁 Output directory: {self.output_dir}")
        print(f"📁 Log directory: {self.log_dir}")
    
    def load_data(self):
        """
        Load and create data loaders for training and validation.
        
        Returns:
            train_loader, val_loader: PyTorch data loaders
        """
        print("📂 Loading training data...")
        
        # Load datasets
        train_dataset = SequentialRecommendationDataset(
            data_path=self.config['data']['train_path'],
            metadata_path=self.config['data']['metadata_path'],
            max_sequence_length=self.config['model']['max_sequence_length']
        )
        
        val_dataset = SequentialRecommendationDataset(
            data_path=self.config['data']['val_path'],
            metadata_path=self.config['data']['metadata_path'],
            max_sequence_length=self.config['model']['max_sequence_length']
        )
        
        # Create data loaders with RTX 3060 optimizations
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=self.config['data']['shuffle_train'],
            num_workers=self.config['training']['dataloader_num_workers'],
            pin_memory=self.config['training']['pin_memory'],
            persistent_workers=True,  # Keep workers alive between epochs
            prefetch_factor=2         # Prefetch batches for efficiency
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['eval_batch_size'],
            shuffle=self.config['data']['shuffle_eval'],
            num_workers=self.config['training']['dataloader_num_workers'],
            pin_memory=self.config['training']['pin_memory'],
            persistent_workers=True
        )
        
        print(f"✅ Data loaded:")
        print(f"   Training batches: {len(train_loader):,}")
        print(f"   Validation batches: {len(val_loader):,}")
        print(f"   Batch size: {self.config['training']['batch_size']}")
        
        return train_loader, val_loader
    
    def create_model(self):
        """Create and initialize the model."""
        print("🤖 Creating model...")
        
        self.model = create_optimized_model(
            metadata_path=self.config['data']['metadata_path'],
            model_type="custom"
        )
        
        # Move to device
        self.model.to(self.device)
        
        # Compile model if requested (PyTorch 2.0 feature)
        if self.config['hardware'].get('compile_model', False):
            print("⚡ Compiling model with PyTorch 2.0...")
            self.model = torch.compile(self.model)
        
        return self.model
    
    def create_optimizer(self):
        """Create optimizer and learning rate scheduler."""
        print("⚙️ Setting up optimizer...")
        
        # Create optimizer
        optimizer_name = self.config['training']['optimizer'].lower()
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']
        
        if optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        elif optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Create learning rate scheduler
        scheduler_name = self.config['training']['scheduler'].lower()
        warmup_steps = self.config['training']['warmup_steps']
        
        if scheduler_name == 'cosine':
            from torch.optim.lr_scheduler import CosineAnnealingLR
            total_steps = self.config['training']['num_epochs'] * 1000  # Approximate
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)
        elif scheduler_name == 'linear':
            from torch.optim.lr_scheduler import LinearLR
            self.scheduler = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_steps)
        else:
            self.scheduler = None
        
        print(f"✅ Created {optimizer_name} optimizer with {scheduler_name} scheduler")
        
        return self.optimizer, self.scheduler
    
    def train_epoch(self, train_loader, epoch):
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            avg_loss: Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        # Progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.config['training']['num_epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass with automatic mixed precision
            if self.scaler is not None:
                with autocast():
                    logits = self.model(input_ids, attention_mask)
                    loss = self._compute_loss(logits, labels, attention_mask)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config['training']['gradient_clip_norm'] > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config['training']['gradient_clip_norm']
                    )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard precision training
                logits = self.model(input_ids, attention_mask)
                loss = self._compute_loss(logits, labels, attention_mask)
                
                loss.backward()
                
                if self.config['training']['gradient_clip_norm'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['gradient_clip_norm']
                    )
                
                self.optimizer.step()
            
            self.optimizer.zero_grad()
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Memory management for RTX 3060
            if batch_idx % self.config['hardware'].get('empty_cache_steps', 100) == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def _compute_loss(self, logits, labels, attention_mask):
        """
        Compute loss for next-item prediction.
        
        Args:
            logits: Model predictions [batch, seq, vocab]
            labels: Target item IDs [batch, seq]
            attention_mask: Mask for padding tokens [batch, seq]
            
        Returns:
            loss: Computed cross-entropy loss
        """
        # Flatten for loss computation
        logits = logits.view(-1, logits.size(-1))  # [batch*seq, vocab]
        labels = labels.view(-1)  # [batch*seq]
        attention_mask = attention_mask.view(-1)  # [batch*seq]
        
        # Compute cross-entropy loss
        loss = nn.functional.cross_entropy(
            logits, 
            labels, 
            ignore_index=0,  # Ignore padding tokens
            reduction='none'
        )
        
        # Apply attention mask to ignore padding positions
        loss = loss * attention_mask.float()
        
        # Return mean loss over non-padding positions
        return loss.sum() / attention_mask.sum()
    
    def validate(self, val_loader):
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            avg_loss: Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device) 
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                if self.scaler is not None:
                    with autocast():
                        logits = self.model(input_ids, attention_mask)
                        loss = self._compute_loss(logits, labels, attention_mask)
                else:
                    logits = self.model(input_ids, attention_mask)
                    loss = self._compute_loss(logits, labels, attention_mask)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def save_checkpoint(self, epoch, metrics, is_best=False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            metrics: Training metrics
            is_best: Whether this is the best checkpoint so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'metrics': metrics,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = f"{self.output_dir}/checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = f"{self.output_dir}/best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"💾 Best model saved: {best_path}")
        
        # Clean up old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only the most recent checkpoints to save disk space."""
        save_limit = self.config['training']['save_total_limit']
        
        # Get all checkpoint files
        checkpoint_files = []
        for f in os.listdir(self.output_dir):
            if f.startswith('checkpoint_epoch_') and f.endswith('.pt'):
                epoch_num = int(f.split('_')[-1].split('.')[0])
                checkpoint_files.append((epoch_num, f))
        
        # Sort by epoch and remove old ones
        checkpoint_files.sort(reverse=True)
        for epoch_num, filename in checkpoint_files[save_limit:]:
            os.remove(f"{self.output_dir}/{filename}")
    
    def setup_logging(self):
        """Setup experiment tracking with Weights & Biases."""
        if self.config['logging']['use_wandb']:
            wandb.init(
                project=self.config['logging']['project_name'],
                name=self.config['logging']['experiment_name'],
                config=self.config,
                dir=self.log_dir
            )
            print("📊 Weights & Biases logging initialized")
    
    def train(self):
        """
        Main training loop.
        """
        print("🚀 Starting training...")
        
        # Setup
        train_loader, val_loader = self.load_data()
        self.create_model()
        self.create_optimizer()
        self.setup_logging()
        
        # Training loop
        for epoch in range(1, self.config['training']['num_epochs'] + 1):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch}/{self.config['training']['num_epochs']}")
            print('='*60)
            
            # Train for one epoch
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss = self.validate(val_loader)
            
            # Update metrics
            metrics = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'gpu_memory': torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            }
            
            self.training_history.append(metrics)
            
            # Print results
            print(f"\n📊 Epoch {epoch} Results:")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss: {val_loss:.4f}")
            print(f"   Learning Rate: {metrics['learning_rate']:.2e}")
            if torch.cuda.is_available():
                print(f"   GPU Memory: {metrics['gpu_memory']:.1f} GB")
            
            # Log to wandb
            if self.config['logging']['use_wandb']:
                wandb.log(metrics)
            
            # Save checkpoint
            is_best = val_loss < self.best_metric
            if is_best:
                self.best_metric = val_loss
                
            self.save_checkpoint(epoch, metrics, is_best)
            
            # Early stopping check could be added here
            
        print("\n🎉 Training completed!")
        
        # Save final results
        self._save_training_results()
    
    def _save_training_results(self):
        """Save training history and final results."""
        results = {
            'training_history': self.training_history,
            'best_metric': self.best_metric,
            'config': self.config,
            'final_epoch': self.current_epoch
        }
        
        results_path = f"{self.output_dir}/training_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📊 Training results saved: {results_path}")

def main():
    """
    Main training function.
    """
    # Check if preprocessing is complete
    config_path = "configs/model_config.yaml"
    
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    # Check if data is preprocessed
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    metadata_path = config['data']['metadata_path']
    if not os.path.exists(metadata_path):
        print(f"❌ Preprocessed data not found: {metadata_path}")
        print("   Run data_preprocessing.py first!")
        return
    
    print("🔄 Initializing training...")
    
    # Create trainer
    trainer = T4RecTrainer(config_path)
    
    # Start training
    try:
        trainer.train()
        
        print("\n✅ Training completed successfully!")
        print(f"📁 Model saved in: {trainer.output_dir}")
        print("\n📋 Next steps:")
        print("1. Run evaluation.py to evaluate the trained model")
        print("2. Use inference.py to generate recommendations")
        print("3. Explore results in the output directory")
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n❌ GPU Out of Memory Error!")
            print("\n💡 Try these solutions:")
            print("1. Reduce batch_size in configs/model_config.yaml (try 256 or 128)")
            print("2. Reduce max_sequence_length (try 30 or 20)")
            print("3. Reduce embedding_dim (try 64)")
            print("4. Enable gradient_checkpointing in config")
        else:
            raise e

if __name__ == "__main__":
    main()