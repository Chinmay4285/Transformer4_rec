"""
Comprehensive evaluation module for Transformer4Rec sequential recommendation models.

This script implements industry-standard evaluation metrics for recommender systems:
- Recall@K: Fraction of relevant items retrieved in top-K recommendations
- NDCG@K: Normalized Discounted Cumulative Gain (considers ranking quality)
- MRR: Mean Reciprocal Rank (position of first relevant item)
- Hit Rate: Binary success metric
- Coverage: How many unique items are recommended

Key Evaluation Concepts:
- Leave-one-out: Hide last item, predict it from previous items
- Top-K evaluation: Evaluate quality of top K recommendations
- Cold start: Performance on users/items with few interactions
- Temporal evaluation: Performance over time
"""

import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
import json
import yaml
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from model import create_optimized_model, SequentialRecommendationDataset

class RecommenderEvaluator:
    """
    Comprehensive evaluator for sequential recommendation models.
    
    Implements all standard recommendation metrics with efficient computation
    optimized for GPU evaluation on RTX 3060.
    """
    
    def __init__(self, model_path: str, config_path: str, metadata_path: str):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to model configuration
            metadata_path: Path to preprocessing metadata
        """
        # Load configuration and metadata
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Evaluation settings
        self.k_values = [5, 10, 20, 50]  # Top-K values to evaluate
        self.batch_size = self.config['training']['eval_batch_size']
        
        print(f"📊 Evaluator initialized on {self.device}")
        print(f"🎯 Will evaluate at K = {self.k_values}")
    
    def _load_model(self, model_path: str):
        """Load trained model from checkpoint."""
        print(f"📂 Loading model from {model_path}")
        
        # Create model architecture
        model = create_optimized_model(
            metadata_path=os.path.dirname(model_path) + "/preprocessing_metadata.pkl" 
            if os.path.exists(os.path.dirname(model_path) + "/preprocessing_metadata.pkl") 
            else "data/splits/preprocessing_metadata.pkl",
            model_type="custom"
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Move to device and set to evaluation mode
        model.to(self.device)
        model.eval()
        
        print(f"✅ Model loaded successfully")
        return model
    
    def compute_recall_at_k(self, predictions: torch.Tensor, targets: torch.Tensor, k: int) -> float:
        """
        Compute Recall@K metric.
        
        Recall@K = (# of relevant items in top-K) / (# of relevant items)
        
        Args:
            predictions: Model predictions [batch_size, vocab_size]
            targets: True target items [batch_size]
            k: Number of top items to consider
            
        Returns:
            recall_k: Recall@K score
        """
        # Get top-k predictions
        _, top_k_indices = torch.topk(predictions, k, dim=1)
        
        # Check if target is in top-k
        targets_expanded = targets.unsqueeze(1).expand_as(top_k_indices)
        hits = (top_k_indices == targets_expanded).any(dim=1)
        
        return hits.float().mean().item()
    
    def compute_ndcg_at_k(self, predictions: torch.Tensor, targets: torch.Tensor, k: int) -> float:
        """
        Compute Normalized Discounted Cumulative Gain at K.
        
        NDCG considers the position of relevant items - higher positions get more weight.
        NDCG@K = DCG@K / IDCG@K
        
        Args:
            predictions: Model predictions [batch_size, vocab_size]
            targets: True target items [batch_size]
            k: Number of top items to consider
            
        Returns:
            ndcg_k: NDCG@K score
        """
        # Get top-k predictions with scores
        top_k_scores, top_k_indices = torch.topk(predictions, k, dim=1)
        
        batch_size = predictions.size(0)
        ndcg_scores = []
        
        for i in range(batch_size):
            target_item = targets[i].item()
            top_k_items = top_k_indices[i].cpu().numpy()
            
            # Find position of target item in top-k (if present)
            try:
                position = np.where(top_k_items == target_item)[0][0]
                # DCG: relevance / log2(position + 2)
                # For binary relevance (0/1), relevance = 1 if item is relevant
                dcg = 1.0 / np.log2(position + 2)
                # IDCG: best possible DCG (target at position 0)
                idcg = 1.0 / np.log2(2)
                ndcg = dcg / idcg
            except IndexError:
                # Target not in top-k
                ndcg = 0.0
            
            ndcg_scores.append(ndcg)
        
        return np.mean(ndcg_scores)
    
    def compute_mrr(self, predictions: torch.Tensor, targets: torch.Tensor, k: int = 100) -> float:
        """
        Compute Mean Reciprocal Rank.
        
        MRR = 1/N * sum(1/rank_i) where rank_i is the rank of the first relevant item.
        
        Args:
            predictions: Model predictions [batch_size, vocab_size]
            targets: True target items [batch_size]
            k: Maximum rank to consider
            
        Returns:
            mrr: Mean Reciprocal Rank score
        """
        # Get top-k predictions
        _, top_k_indices = torch.topk(predictions, k, dim=1)
        
        batch_size = predictions.size(0)
        reciprocal_ranks = []
        
        for i in range(batch_size):
            target_item = targets[i].item()
            top_k_items = top_k_indices[i].cpu().numpy()
            
            # Find position of target item
            try:
                position = np.where(top_k_items == target_item)[0][0]
                rr = 1.0 / (position + 1)  # +1 because ranks start from 1
            except IndexError:
                rr = 0.0
            
            reciprocal_ranks.append(rr)
        
        return np.mean(reciprocal_ranks)
    
    def compute_hit_rate_at_k(self, predictions: torch.Tensor, targets: torch.Tensor, k: int) -> float:
        """
        Compute Hit Rate@K (same as Recall@K for binary relevance).
        
        Hit Rate@K = (# of users with at least one relevant item in top-K) / (# of users)
        """
        return self.compute_recall_at_k(predictions, targets, k)
    
    def compute_coverage(self, all_predictions: List[torch.Tensor], k: int = 10) -> float:
        """
        Compute catalog coverage - what fraction of items are recommended.
        
        Args:
            all_predictions: List of prediction tensors from all batches
            k: Top-K to consider
            
        Returns:
            coverage: Fraction of unique items recommended
        """
        recommended_items = set()
        total_items = self.metadata['vocab_sizes']['item_id']
        
        for predictions in all_predictions:
            _, top_k_indices = torch.topk(predictions, k, dim=1)
            recommended_items.update(top_k_indices.cpu().numpy().flatten())
        
        return len(recommended_items) / total_items
    
    def evaluate_dataset(self, data_path: str, split_name: str = "test") -> Dict[str, float]:
        """
        Evaluate model on a complete dataset.
        
        Args:
            data_path: Path to evaluation data
            split_name: Name of the split (for logging)
            
        Returns:
            metrics: Dictionary of computed metrics
        """
        print(f"📊 Evaluating on {split_name} set...")
        
        # Create dataset and dataloader
        dataset = SequentialRecommendationDataset(
            data_path=data_path,
            metadata_path=os.path.dirname(data_path) + "/preprocessing_metadata.pkl",
            max_sequence_length=self.config['model']['max_sequence_length']
        )
        
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        # Storage for metrics computation
        all_predictions = []
        all_targets = []
        all_raw_predictions = []  # For coverage computation
        
        # Evaluation loop
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating {split_name}"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Get model predictions
                logits = self.model(input_ids, attention_mask)
                
                # Use last position predictions (next-item prediction)
                last_position_logits = logits[:, -1, :]  # [batch_size, vocab_size]
                last_position_targets = labels[:, -1]    # [batch_size]
                
                # Apply softmax to get probabilities
                predictions = F.softmax(last_position_logits, dim=1)
                
                # Filter out padding tokens (target = 0)
                valid_mask = last_position_targets != 0
                if valid_mask.sum() > 0:
                    valid_predictions = predictions[valid_mask]
                    valid_targets = last_position_targets[valid_mask]
                    
                    all_predictions.append(valid_predictions)
                    all_targets.append(valid_targets)
                    all_raw_predictions.append(valid_predictions)
        
        # Combine all predictions and targets
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        print(f"📊 Evaluating {len(all_targets):,} predictions...")
        
        # Compute metrics
        metrics = {}
        
        # Recall@K and Hit Rate@K
        for k in self.k_values:
            recall_k = self.compute_recall_at_k(all_predictions, all_targets, k)
            metrics[f'recall@{k}'] = recall_k
            metrics[f'hit_rate@{k}'] = recall_k  # Same for binary relevance
        
        # NDCG@K
        for k in [5, 10, 20]:
            ndcg_k = self.compute_ndcg_at_k(all_predictions, all_targets, k)
            metrics[f'ndcg@{k}'] = ndcg_k
        
        # MRR
        mrr = self.compute_mrr(all_predictions, all_targets)
        metrics['mrr'] = mrr
        
        # Coverage
        coverage_10 = self.compute_coverage(all_raw_predictions, k=10)
        metrics['coverage@10'] = coverage_10
        
        # Print results
        print(f"\n📈 {split_name.upper()} EVALUATION RESULTS")
        print("=" * 50)
        
        for k in [5, 10, 20]:
            if f'recall@{k}' in metrics:
                print(f"📊 Recall@{k:2d}: {metrics[f'recall@{k}']:.4f}")
                
        for k in [5, 10, 20]:
            if f'ndcg@{k}' in metrics:
                print(f"📊 NDCG@{k:2d}:   {metrics[f'ndcg@{k}']:.4f}")
        
        print(f"📊 MRR:       {metrics['mrr']:.4f}")
        print(f"📊 Coverage@10: {metrics['coverage@10']:.4f}")
        
        return metrics
    
    def analyze_performance_by_sequence_length(self, data_path: str) -> Dict[int, Dict[str, float]]:
        """
        Analyze how performance varies with sequence length.
        
        Args:
            data_path: Path to evaluation data
            
        Returns:
            length_metrics: Metrics grouped by sequence length
        """
        print("🔍 Analyzing performance by sequence length...")
        
        # Load raw data to get sequence lengths
        data = pd.read_parquet(data_path)
        session_lengths = data.groupby('session_id').size().to_dict()
        
        # Create dataset
        dataset = SequentialRecommendationDataset(
            data_path=data_path,
            metadata_path=os.path.dirname(data_path) + "/preprocessing_metadata.pkl",
            max_sequence_length=self.config['model']['max_sequence_length']
        )
        
        # Group by sequence length bins
        length_bins = [5, 10, 20, 50, 100]
        length_groups = defaultdict(list)
        
        for idx in range(len(dataset)):
            session_id = data.iloc[idx]['session_id']
            if session_id in session_lengths:
                seq_len = session_lengths[session_id]
                
                # Find appropriate bin
                for bin_size in length_bins:
                    if seq_len <= bin_size:
                        length_groups[bin_size].append(idx)
                        break
                else:
                    length_groups['100+'].append(idx)
        
        # Evaluate each group
        length_metrics = {}
        
        for length_bin, indices in length_groups.items():
            if len(indices) < 10:  # Skip small groups
                continue
                
            print(f"📊 Evaluating sequences of length ≤ {length_bin}: {len(indices)} samples")
            
            # Create subset
            subset = torch.utils.data.Subset(dataset, indices)
            subset_loader = torch.utils.data.DataLoader(
                subset, batch_size=self.batch_size, shuffle=False
            )
            
            # Evaluate subset (simplified version)
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch in subset_loader:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    logits = self.model(input_ids, attention_mask)
                    last_logits = logits[:, -1, :]
                    last_targets = labels[:, -1]
                    
                    predictions = F.softmax(last_logits, dim=1)
                    valid_mask = last_targets != 0
                    
                    if valid_mask.sum() > 0:
                        all_predictions.append(predictions[valid_mask])
                        all_targets.append(last_targets[valid_mask])
            
            if all_predictions:
                all_predictions = torch.cat(all_predictions, dim=0)
                all_targets = torch.cat(all_targets, dim=0)
                
                # Compute key metrics
                metrics = {
                    'recall@10': self.compute_recall_at_k(all_predictions, all_targets, 10),
                    'ndcg@10': self.compute_ndcg_at_k(all_predictions, all_targets, 10),
                    'mrr': self.compute_mrr(all_predictions, all_targets),
                    'count': len(all_targets)
                }
                
                length_metrics[length_bin] = metrics
        
        return length_metrics
    
    def plot_metrics(self, metrics: Dict[str, float], save_path: str = None):
        """
        Create visualizations of evaluation metrics.
        
        Args:
            metrics: Dictionary of computed metrics
            save_path: Path to save the plot
        """
        # Prepare data for plotting
        recall_metrics = [(k, v) for k, v in metrics.items() if k.startswith('recall@')]
        ndcg_metrics = [(k, v) for k, v in metrics.items() if k.startswith('ndcg@')]
        
        # Create subplots
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot Recall@K
        if recall_metrics:
            k_values = [int(k.split('@')[1]) for k, _ in recall_metrics]
            recall_values = [v for _, v in recall_metrics]
            
            axes[0].plot(k_values, recall_values, 'bo-', linewidth=2, markersize=8)
            axes[0].set_xlabel('K (Top-K)')
            axes[0].set_ylabel('Recall@K')
            axes[0].set_title('Recall@K Performance')
            axes[0].grid(True, alpha=0.3)
            axes[0].set_ylim(0, max(recall_values) * 1.1)
        
        # Plot NDCG@K
        if ndcg_metrics:
            k_values = [int(k.split('@')[1]) for k, _ in ndcg_metrics]
            ndcg_values = [v for _, v in ndcg_metrics]
            
            axes[1].plot(k_values, ndcg_values, 'ro-', linewidth=2, markersize=8)
            axes[1].set_xlabel('K (Top-K)')
            axes[1].set_ylabel('NDCG@K')
            axes[1].set_title('NDCG@K Performance')
            axes[1].grid(True, alpha=0.3)
            axes[1].set_ylim(0, max(ndcg_values) * 1.1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Plot saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_evaluation_report(self, results: Dict[str, Dict[str, float]], output_dir: str):
        """
        Generate comprehensive evaluation report.
        
        Args:
            results: Evaluation results for different splits
            output_dir: Directory to save the report
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Create detailed report
        report = {
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'model_config': self.config,
            'evaluation_results': results,
            'summary': {}
        }
        
        # Add summary statistics
        if 'test' in results:
            test_metrics = results['test']
            report['summary'] = {
                'best_recall@10': test_metrics.get('recall@10', 0),
                'best_ndcg@10': test_metrics.get('ndcg@10', 0),
                'best_mrr': test_metrics.get('mrr', 0),
                'coverage@10': test_metrics.get('coverage@10', 0)
            }
        
        # Save report
        report_path = f"{output_dir}/evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📊 Evaluation report saved: {report_path}")
        
        # Create visualizations
        if 'test' in results:
            self.plot_metrics(results['test'], f"{output_dir}/metrics_plot.png")

def main():
    """
    Main evaluation function.
    """
    print("📊 Starting model evaluation...")
    
    # Configuration
    config_path = "configs/model_config.yaml"
    
    # Find the best model
    models_dir = "models"
    experiment_dirs = [d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))]
    
    if not experiment_dirs:
        print("❌ No trained models found in models/ directory")
        print("   Run training.py first!")
        return
    
    # Use the most recent experiment
    latest_experiment = sorted(experiment_dirs)[-1]
    model_dir = f"{models_dir}/{latest_experiment}"
    model_path = f"{model_dir}/best_model.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Best model not found: {model_path}")
        # Try checkpoint files
        checkpoint_files = [f for f in os.listdir(model_dir) if f.startswith('checkpoint_')]
        if checkpoint_files:
            latest_checkpoint = sorted(checkpoint_files)[-1]
            model_path = f"{model_dir}/{latest_checkpoint}"
            print(f"Using latest checkpoint: {model_path}")
        else:
            print("❌ No model checkpoints found!")
            return
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    metadata_path = config['data']['metadata_path']
    
    print(f"🔍 Evaluating model: {model_path}")
    
    # Create evaluator
    evaluator = RecommenderEvaluator(
        model_path=model_path,
        config_path=config_path,
        metadata_path=metadata_path
    )
    
    # Run evaluation
    results = {}
    
    # Evaluate on validation set
    if os.path.exists(config['data']['val_path']):
        print("\n📊 Evaluating on validation set...")
        val_metrics = evaluator.evaluate_dataset(config['data']['val_path'], "validation")
        results['validation'] = val_metrics
    
    # Evaluate on test set  
    if os.path.exists(config['data']['test_path']):
        print("\n📊 Evaluating on test set...")
        test_metrics = evaluator.evaluate_dataset(config['data']['test_path'], "test")
        results['test'] = test_metrics
        
        # Additional analysis
        print("\n🔍 Running additional analysis...")
        length_analysis = evaluator.analyze_performance_by_sequence_length(config['data']['test_path'])
        results['sequence_length_analysis'] = length_analysis
    
    # Generate report
    output_dir = f"results/{latest_experiment}_evaluation"
    evaluator.generate_evaluation_report(results, output_dir)
    
    print(f"\n🎉 Evaluation completed!")
    print(f"📁 Results saved in: {output_dir}")
    print("\n📋 Next steps:")
    print("1. Review the evaluation report")
    print("2. Run inference.py to generate sample recommendations")
    print("3. Compare with baseline models or literature results")

if __name__ == "__main__":
    main()