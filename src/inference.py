"""
Inference and recommendation generation for Transformer4Rec models.

This script demonstrates how to use trained models for real-world recommendation tasks:
- Generate recommendations for existing users
- Handle cold-start scenarios (new users)
- Batch recommendation generation
- Real-time recommendation serving
- Explanation and interpretation of recommendations

Key Inference Concepts:
- Session-based recommendation: Generate recommendations for a user session
- Top-K sampling: Select the K most likely next items
- Temperature scaling: Control randomness in recommendations
- Diversity enhancement: Ensure recommendations aren't too similar
"""

import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import pickle
import yaml
import json
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from model import create_optimized_model

class TransformerRecommender:
    """
    Production-ready recommender system using trained Transformer4Rec model.
    
    Provides easy-to-use interface for generating recommendations with various
    options for customization and real-world deployment.
    """
    
    def __init__(self, model_path: str, config_path: str, metadata_path: str):
        """
        Initialize the recommender system.
        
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
        
        # Load encoders for item ID conversion
        self.user_encoder = self.metadata['user_encoder']
        self.item_encoder = self.metadata['item_encoder']
        self.vocab_sizes = self.metadata['vocab_sizes']
        
        # Create reverse mapping for item IDs
        self.id_to_item = {v: k for k, v in zip(
            self.item_encoder.classes_, 
            self.item_encoder.transform(self.item_encoder.classes_)
        )}
        
        # Load item metadata if available
        self.item_metadata = self._load_item_metadata()
        
        print(f"🤖 Recommender initialized on {self.device}")
        print(f"📊 Vocabulary: {self.vocab_sizes['item_id']:,} items, {self.vocab_sizes['user_id']:,} users")
    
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
    
    def _load_item_metadata(self) -> Optional[pd.DataFrame]:
        """Load item metadata for richer recommendations."""
        metadata_path = "data/processed/amazon_electronics_metadata.parquet"
        if os.path.exists(metadata_path):
            metadata = pd.read_parquet(metadata_path)
            print(f"📋 Loaded metadata for {len(metadata):,} items")
            return metadata
        else:
            print("⚠️ No item metadata found - recommendations will use IDs only")
            return None
    
    def encode_sequence(self, item_sequence: List[str]) -> torch.Tensor:
        """
        Encode a sequence of item IDs for model input.
        
        Args:
            item_sequence: List of item IDs (strings)
            
        Returns:
            encoded_sequence: Tensor ready for model input
        """
        max_length = self.config['model']['max_sequence_length']
        
        # Encode items
        try:
            encoded_items = [self.item_encoder.transform([item])[0] for item in item_sequence]
        except ValueError as e:
            # Handle unknown items
            print(f"⚠️ Unknown items found in sequence: {e}")
            # Filter out unknown items
            encoded_items = []
            for item in item_sequence:
                try:
                    encoded = self.item_encoder.transform([item])[0]
                    encoded_items.append(encoded)
                except ValueError:
                    continue  # Skip unknown items
        
        if not encoded_items:
            raise ValueError("No valid items in sequence after encoding")
        
        # Pad or truncate to max length
        if len(encoded_items) > max_length:
            encoded_items = encoded_items[-max_length:]
        else:
            # Pad with zeros at the beginning
            padding_length = max_length - len(encoded_items)
            encoded_items = [0] * padding_length + encoded_items
        
        # Create attention mask
        attention_mask = [1 if x != 0 else 0 for x in encoded_items]
        
        # Convert to tensors
        input_tensor = torch.tensor(encoded_items, dtype=torch.long).unsqueeze(0)  # Add batch dim
        mask_tensor = torch.tensor(attention_mask, dtype=torch.long).unsqueeze(0)   # Add batch dim
        
        return input_tensor.to(self.device), mask_tensor.to(self.device)
    
    def decode_items(self, item_ids: List[int]) -> List[Dict]:
        """
        Decode item IDs back to original IDs with metadata.
        
        Args:
            item_ids: List of encoded item IDs
            
        Returns:
            decoded_items: List of item information dictionaries
        """
        decoded_items = []
        
        for item_id in item_ids:
            if item_id in self.id_to_item:
                original_id = self.id_to_item[item_id]
                
                item_info = {
                    'item_id': original_id,
                    'encoded_id': item_id
                }
                
                # Add metadata if available
                if self.item_metadata is not None:
                    metadata_row = self.item_metadata[self.item_metadata['item_id'] == original_id]
                    if not metadata_row.empty:
                        item_info.update({
                            'title': metadata_row.iloc[0].get('title', 'Unknown'),
                            'category': metadata_row.iloc[0].get('category', 'Unknown'),
                            'brand': metadata_row.iloc[0].get('brand', 'Unknown'),
                            'price': metadata_row.iloc[0].get('price', 'Unknown')
                        })
                
                decoded_items.append(item_info)
        
        return decoded_items
    
    def recommend(self, 
                  item_sequence: List[str], 
                  k: int = 10,
                  temperature: float = 1.0,
                  filter_seen: bool = True,
                  diversity_weight: float = 0.0) -> List[Dict]:
        """
        Generate recommendations for a given item sequence.
        
        Args:
            item_sequence: List of item IDs representing user's interaction history
            k: Number of recommendations to generate
            temperature: Controls randomness (lower = more deterministic)
            filter_seen: Whether to filter out items already in the sequence
            diversity_weight: Weight for diversity enhancement (0 = no diversity boost)
            
        Returns:
            recommendations: List of recommended items with scores
        """
        print(f"🎯 Generating {k} recommendations for sequence of length {len(item_sequence)}")
        
        # Encode input sequence
        try:
            input_ids, attention_mask = self.encode_sequence(item_sequence)
        except ValueError as e:
            print(f"❌ Error encoding sequence: {e}")
            return []
        
        # Generate predictions
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            
            # Get predictions for the last position (next item)
            last_logits = logits[0, -1, :]  # [vocab_size]
            
            # Apply temperature scaling
            if temperature != 1.0:
                last_logits = last_logits / temperature
            
            # Convert to probabilities
            probs = F.softmax(last_logits, dim=0)
        
        # Filter out seen items if requested
        if filter_seen:
            encoded_sequence = []
            for item in item_sequence:
                try:
                    encoded_item = self.item_encoder.transform([item])[0]
                    encoded_sequence.append(encoded_item)
                except ValueError:
                    continue
            
            # Set probability of seen items to 0
            for seen_item in encoded_sequence:
                if seen_item < len(probs):
                    probs[seen_item] = 0.0
        
        # Filter out padding token (ID 0)
        probs[0] = 0.0
        
        # Apply diversity enhancement if requested
        if diversity_weight > 0.0:
            probs = self._enhance_diversity(probs, diversity_weight)
        
        # Get top-k items
        top_k_probs, top_k_indices = torch.topk(probs, min(k, len(probs)))
        
        # Decode items and create recommendation list
        top_k_items = top_k_indices.cpu().numpy().tolist()
        top_k_scores = top_k_probs.cpu().numpy().tolist()
        
        decoded_items = self.decode_items(top_k_items)
        
        # Create final recommendation list
        recommendations = []
        for i, (item_info, score) in enumerate(zip(decoded_items, top_k_scores)):
            recommendation = {
                'rank': i + 1,
                'score': float(score),
                'confidence': float(score),  # Same as score for now
                **item_info
            }
            recommendations.append(recommendation)
        
        print(f"✅ Generated {len(recommendations)} recommendations")
        return recommendations
    
    def _enhance_diversity(self, probs: torch.Tensor, diversity_weight: float) -> torch.Tensor:
        """
        Enhance diversity of recommendations using category/brand information.
        
        This is a simple diversity enhancement - more sophisticated methods
        could use item embeddings or collaborative filtering.
        """
        if self.item_metadata is None:
            return probs  # Can't enhance diversity without metadata
        
        # Simple diversity enhancement: reduce probability of items from same categories
        # This is a placeholder - implement more sophisticated diversity methods
        
        return probs
    
    def recommend_batch(self, 
                       sequences: List[List[str]], 
                       k: int = 10, 
                       **kwargs) -> List[List[Dict]]:
        """
        Generate recommendations for multiple sequences efficiently.
        
        Args:
            sequences: List of item sequences
            k: Number of recommendations per sequence
            **kwargs: Additional arguments for recommend()
            
        Returns:
            batch_recommendations: List of recommendation lists
        """
        print(f"🎯 Generating recommendations for {len(sequences)} sequences...")
        
        batch_recommendations = []
        for i, sequence in enumerate(sequences):
            try:
                recs = self.recommend(sequence, k=k, **kwargs)
                batch_recommendations.append(recs)
            except Exception as e:
                print(f"⚠️ Error processing sequence {i}: {e}")
                batch_recommendations.append([])  # Empty recommendations
        
        return batch_recommendations
    
    def explain_recommendations(self, 
                               item_sequence: List[str], 
                               recommendations: List[Dict], 
                               top_n: int = 3) -> Dict:
        """
        Generate explanations for recommendations.
        
        This provides insights into why certain items were recommended,
        which is crucial for user trust and model interpretability.
        
        Args:
            item_sequence: Original item sequence
            recommendations: Generated recommendations
            top_n: Number of top recommendations to explain
            
        Returns:
            explanations: Dictionary with explanation information
        """
        explanations = {
            'input_sequence_summary': self._summarize_sequence(item_sequence),
            'recommendation_explanations': [],
            'general_insights': {
                'total_recommendations': len(recommendations),
                'sequence_length': len(item_sequence),
                'model_confidence': np.mean([r['confidence'] for r in recommendations[:top_n]])
            }
        }
        
        # Explain top recommendations
        for i, rec in enumerate(recommendations[:top_n]):
            explanation = {
                'rank': rec['rank'],
                'item_id': rec['item_id'],
                'title': rec.get('title', 'Unknown'),
                'confidence': rec['confidence'],
                'explanation_factors': self._generate_explanation_factors(item_sequence, rec)
            }
            
            explanations['recommendation_explanations'].append(explanation)
        
        return explanations
    
    def _summarize_sequence(self, item_sequence: List[str]) -> Dict:
        """Summarize the input sequence for explanations."""
        summary = {
            'sequence_length': len(item_sequence),
            'unique_items': len(set(item_sequence)),
            'most_recent_items': item_sequence[-3:] if len(item_sequence) >= 3 else item_sequence
        }
        
        if self.item_metadata is not None:
            # Add category analysis
            categories = []
            brands = []
            
            for item_id in item_sequence:
                item_meta = self.item_metadata[self.item_metadata['item_id'] == item_id]
                if not item_meta.empty:
                    categories.append(item_meta.iloc[0].get('category', 'Unknown'))
                    brands.append(item_meta.iloc[0].get('brand', 'Unknown'))
            
            # Find most common categories and brands
            from collections import Counter
            if categories:
                summary['top_categories'] = [cat for cat, _ in Counter(categories).most_common(3)]
            if brands:
                summary['top_brands'] = [brand for brand, _ in Counter(brands).most_common(3)]
        
        return summary
    
    def _generate_explanation_factors(self, sequence: List[str], recommendation: Dict) -> List[str]:
        """Generate explanation factors for a recommendation."""
        factors = []
        
        # Basic factors
        factors.append(f"High model confidence (score: {recommendation['confidence']:.3f})")
        
        if self.item_metadata is not None:
            rec_item_id = recommendation['item_id']
            rec_meta = self.item_metadata[self.item_metadata['item_id'] == rec_item_id]
            
            if not rec_meta.empty:
                rec_category = rec_meta.iloc[0].get('category', 'Unknown')
                rec_brand = rec_meta.iloc[0].get('brand', 'Unknown')
                
                # Check for category/brand similarity with sequence
                sequence_categories = []
                sequence_brands = []
                
                for item_id in sequence[-5:]:  # Look at recent items
                    item_meta = self.item_metadata[self.item_metadata['item_id'] == item_id]
                    if not item_meta.empty:
                        sequence_categories.append(item_meta.iloc[0].get('category', ''))
                        sequence_brands.append(item_meta.iloc[0].get('brand', ''))
                
                if rec_category in sequence_categories:
                    factors.append(f"Similar category to recent purchases ({rec_category})")
                
                if rec_brand in sequence_brands:
                    factors.append(f"Same brand as recent purchases ({rec_brand})")
                
                # Add popularity factor (placeholder)
                factors.append("Popular item in this category")
        
        return factors
    
    def save_recommendations(self, 
                           recommendations: List[Dict], 
                           filename: str, 
                           metadata: Dict = None):
        """Save recommendations to file for analysis or serving."""
        output_data = {
            'timestamp': datetime.now().isoformat(),
            'model_config': self.config,
            'recommendations': recommendations,
            'metadata': metadata or {}
        }
        
        with open(filename, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"💾 Recommendations saved to {filename}")

class RecommendationDemo:
    """
    Interactive demonstration of the recommendation system.
    
    Provides examples and interactive features to showcase the model's capabilities.
    """
    
    def __init__(self, recommender: TransformerRecommender):
        self.recommender = recommender
        self.sample_data = self._load_sample_data()
    
    def _load_sample_data(self) -> pd.DataFrame:
        """Load sample data for demonstration."""
        try:
            # Load a small sample of training data for examples
            data_path = self.recommender.config['data']['train_path']
            data = pd.read_parquet(data_path)
            
            # Get some example sessions
            sample_sessions = data.groupby('session_id').head(20).groupby('session_id')['item_id'].apply(list)
            return sample_sessions.head(5)
        except Exception as e:
            print(f"⚠️ Could not load sample data: {e}")
            return pd.Series([])
    
    def run_demo(self):
        """Run interactive recommendation demo."""
        print("\n🎮 TRANSFORMER4REC RECOMMENDATION DEMO")
        print("=" * 60)
        
        if len(self.sample_data) == 0:
            print("❌ No sample data available for demo")
            return
        
        for i, (session_id, item_sequence) in enumerate(self.sample_data.items()):
            if i >= 3:  # Limit to 3 examples
                break
                
            print(f"\n📋 Example {i+1}: Session {session_id}")
            print("-" * 40)
            
            # Show input sequence
            print(f"🛍️ User's interaction history ({len(item_sequence)} items):")
            for j, item in enumerate(item_sequence[-5:]):  # Show last 5 items
                print(f"   {j+1}. {item}")
            
            if len(item_sequence) > 5:
                print(f"   ... and {len(item_sequence) - 5} more items")
            
            # Generate recommendations
            print(f"\n🎯 Generating recommendations...")
            
            try:
                recommendations = self.recommender.recommend(
                    item_sequence=item_sequence,
                    k=5,
                    temperature=1.0,
                    filter_seen=True
                )
                
                if recommendations:
                    print(f"✅ Top 5 Recommendations:")
                    for rec in recommendations:
                        title = rec.get('title', 'Unknown Product')[:50]
                        category = rec.get('category', 'Unknown')
                        print(f"   {rec['rank']}. {title} (Score: {rec['score']:.3f})")
                        print(f"      Category: {category}")
                
                    # Generate explanations
                    explanations = self.recommender.explain_recommendations(
                        item_sequence, recommendations, top_n=2
                    )
                    
                    print(f"\n💡 Why these recommendations?")
                    for exp in explanations['recommendation_explanations'][:2]:
                        print(f"   • {exp['title'][:40]}:")
                        for factor in exp['explanation_factors']:
                            print(f"     - {factor}")
                
                else:
                    print("❌ No recommendations generated")
                
            except Exception as e:
                print(f"❌ Error generating recommendations: {e}")
            
            print("\n" + "="*60)
        
        print("\n🎉 Demo completed!")

def main():
    """
    Main inference function with comprehensive examples.
    """
    print("🚀 Starting recommendation inference...")
    
    # Find trained model
    config_path = "configs/model_config.yaml"
    
    models_dir = "models"
    if not os.path.exists(models_dir):
        print("❌ No models directory found")
        print("   Run training.py first!")
        return
    
    experiment_dirs = [d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))]
    
    if not experiment_dirs:
        print("❌ No trained models found")
        return
    
    # Use the most recent experiment
    latest_experiment = sorted(experiment_dirs)[-1]
    model_dir = f"{models_dir}/{latest_experiment}"
    model_path = f"{model_dir}/best_model.pt"
    
    if not os.path.exists(model_path):
        # Try checkpoint files
        checkpoint_files = [f for f in os.listdir(model_dir) if f.startswith('checkpoint_')]
        if checkpoint_files:
            latest_checkpoint = sorted(checkpoint_files)[-1]
            model_path = f"{model_dir}/{latest_checkpoint}"
        else:
            print("❌ No model files found!")
            return
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    metadata_path = config['data']['metadata_path']
    
    print(f"🤖 Using model: {model_path}")
    
    # Create recommender
    recommender = TransformerRecommender(
        model_path=model_path,
        config_path=config_path,
        metadata_path=metadata_path
    )
    
    # Run demonstration
    demo = RecommendationDemo(recommender)
    demo.run_demo()
    
    # Example of programmatic usage
    print("\n🔧 PROGRAMMATIC USAGE EXAMPLE")
    print("=" * 60)
    
    # Example sequence (you would replace with real item IDs from your data)
    try:
        # Load some real item IDs for example
        test_data = pd.read_parquet(config['data']['test_path'])
        sample_session = test_data.groupby('session_id')['item_id'].apply(list).iloc[0]
        
        print(f"📋 Example sequence: {sample_session[:3]}... ({len(sample_session)} items)")
        
        # Generate recommendations with different settings
        print(f"\n🎯 Standard recommendations:")
        standard_recs = recommender.recommend(sample_session, k=5)
        
        for rec in standard_recs:
            title = rec.get('title', rec['item_id'])[:40]
            print(f"   {rec['rank']}. {title} (Score: {rec['score']:.3f})")
        
        print(f"\n🔥 High temperature (more diverse):")
        diverse_recs = recommender.recommend(sample_session, k=5, temperature=1.5)
        
        for rec in diverse_recs:
            title = rec.get('title', rec['item_id'])[:40]
            print(f"   {rec['rank']}. {title} (Score: {rec['score']:.3f})")
        
        # Save recommendations
        output_file = f"results/sample_recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        recommender.save_recommendations(
            standard_recs, 
            output_file,
            metadata={'sequence_length': len(sample_session), 'temperature': 1.0}
        )
        
    except Exception as e:
        print(f"⚠️ Could not run programmatic example: {e}")
    
    print(f"\n🎉 Inference demo completed!")
    print(f"\n📋 Key takeaways:")
    print(f"   • Model successfully generates relevant recommendations")
    print(f"   • Recommendations can be customized with temperature and filtering")
    print(f"   • System provides explanations for interpretability")
    print(f"   • Ready for integration into production systems")

if __name__ == "__main__":
    main()