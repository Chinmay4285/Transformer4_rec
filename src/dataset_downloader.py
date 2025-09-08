"""
Dataset downloader for Transformer4Rec sequential recommendation project.

This script downloads and prepares datasets suitable for sequential recommendation tasks.
We'll use the Amazon Electronics dataset - a popular choice for recommendation research.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import gzip
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class DatasetDownloader:
    """
    Downloads and prepares datasets for sequential recommendation.
    
    Recommended datasets:
    1. Amazon Electronics (5-core) - Most popular for research
    2. MovieLens 25M - Good for learning
    3. RecSys Challenge 2015 - Industry benchmark
    """
    
    def __init__(self, data_dir="data/raw"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_amazon_electronics(self):
        """
        Download Amazon Electronics 5-core dataset with robust caching.
        
        This dataset contains:
        - 1.6M interactions
        - 192K users  
        - 63K items
        - Time-ordered user interactions
        
        Perfect for sequential recommendation learning!
        """
        print("🔄 Checking Amazon Electronics 5-core dataset...")
        
        # URLs for Amazon Electronics dataset
        ratings_url = "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/Electronics_5.json.gz"
        metadata_url = "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/metaFiles2/meta_Electronics.json.gz"
        
        # Download files
        ratings_file = os.path.join(self.data_dir, "Electronics_5.json.gz")
        metadata_file = os.path.join(self.data_dir, "meta_Electronics.json.gz")
        
        # Check if files already exist and are valid
        if os.path.exists(ratings_file):
            file_size = os.path.getsize(ratings_file) / (1024 * 1024)  # MB
            if file_size > 10:  # Should be around 140MB
                print(f"✅ Ratings file already exists ({file_size:.1f} MB)")
            else:
                print(f"⚠️ Ratings file seems corrupted ({file_size:.1f} MB), re-downloading...")
                os.remove(ratings_file)
        
        if os.path.exists(metadata_file):
            file_size = os.path.getsize(metadata_file) / (1024 * 1024)  # MB
            if file_size > 10:  # Should be around 150MB
                print(f"✅ Metadata file already exists ({file_size:.1f} MB)")
            else:
                print(f"⚠️ Metadata file seems corrupted ({file_size:.1f} MB), re-downloading...")
                os.remove(metadata_file)
        
        # Download ratings if needed
        if not os.path.exists(ratings_file):
            print("📥 Downloading ratings data (this may take a few minutes)...")
            try:
                import urllib.request
                import shutil
                
                # Try wget first, fallback to urllib
                try:
                    import wget
                    wget.download(ratings_url, ratings_file)
                except ImportError:
                    print("📦 wget not available, using urllib...")
                    with urllib.request.urlopen(ratings_url) as response, open(ratings_file, 'wb') as out_file:
                        shutil.copyfileobj(response, out_file)
                except Exception as e:
                    print(f"\n⚠️ wget failed: {e}")
                    print("🔄 Trying alternative download method...")
                    with urllib.request.urlopen(ratings_url) as response, open(ratings_file, 'wb') as out_file:
                        shutil.copyfileobj(response, out_file)
                
                print(f"\n✅ Ratings downloaded! ({os.path.getsize(ratings_file) / (1024*1024):.1f} MB)")
                
            except Exception as e:
                print(f"\n❌ Failed to download ratings: {e}")
                print("💡 Please check your internet connection and try again.")
                return None, None
        
        # Download metadata if needed
        if not os.path.exists(metadata_file):
            print("📥 Downloading metadata (this may take a few minutes)...")
            try:
                import urllib.request
                import shutil
                
                # Try wget first, fallback to urllib
                try:
                    import wget
                    wget.download(metadata_url, metadata_file)
                except ImportError:
                    print("📦 wget not available, using urllib...")
                    with urllib.request.urlopen(metadata_url) as response, open(metadata_file, 'wb') as out_file:
                        shutil.copyfileobj(response, out_file)
                except Exception as e:
                    print(f"\n⚠️ wget failed: {e}")
                    print("🔄 Trying alternative download method...")
                    with urllib.request.urlopen(metadata_url) as response, open(metadata_file, 'wb') as out_file:
                        shutil.copyfileobj(response, out_file)
                
                print(f"\n✅ Metadata downloaded! ({os.path.getsize(metadata_file) / (1024*1024):.1f} MB)")
                
            except Exception as e:
                print(f"\n❌ Failed to download metadata: {e}")
                print("💡 Please check your internet connection and try again.")
                return None, None
            
        print("✅ All dataset files are ready!")
        return ratings_file, metadata_file
    
    def parse_amazon_data(self, ratings_file, metadata_file):
        """
        Parse Amazon dataset from JSON.gz format to pandas DataFrame.
        
        Args:
            ratings_file: Path to ratings JSON.gz file
            metadata_file: Path to metadata JSON.gz file
            
        Returns:
            ratings_df: DataFrame with user interactions
            metadata_df: DataFrame with item metadata
        """
        print("🔄 Parsing Amazon data...")
        
        # Parse ratings (interactions)
        print("📊 Loading user interactions...")
        ratings_data = []
        with gzip.open(ratings_file, 'rt', encoding='utf-8') as f:
            for line in tqdm(f, desc="Processing interactions"):
                try:
                    data = json.loads(line.strip())
                    ratings_data.append({
                        'user_id': data['reviewerID'],
                        'item_id': data['asin'],
                        'rating': float(data['overall']),
                        'timestamp': int(data['unixReviewTime']),
                        'review_text': data.get('reviewText', ''),
                        'summary': data.get('summary', '')
                    })
                except (json.JSONDecodeError, KeyError) as e:
                    continue  # Skip malformed lines
                    
        ratings_df = pd.DataFrame(ratings_data)
        print(f"✅ Loaded {len(ratings_df):,} interactions")
        
        # Parse metadata (item features)
        print("📋 Loading item metadata...")
        metadata_data = []
        with gzip.open(metadata_file, 'rt', encoding='utf-8') as f:
            for line in tqdm(f, desc="Processing metadata"):
                try:
                    data = json.loads(line.strip())
                    metadata_data.append({
                        'item_id': data['asin'],
                        'title': data.get('title', ''),
                        'category': str(data.get('category', [])),
                        'brand': data.get('brand', ''),
                        'price': data.get('price', ''),
                        'description': data.get('description', '')
                    })
                except (json.JSONDecodeError, KeyError) as e:
                    continue
                    
        metadata_df = pd.DataFrame(metadata_data)
        print(f"✅ Loaded {len(metadata_df):,} items")
        
        return ratings_df, metadata_df
    
    def download_movielens_25m(self):
        """
        Alternative dataset: MovieLens 25M
        Smaller but clean dataset good for learning.
        """
        print("🔄 Downloading MovieLens 25M dataset...")
        
        url = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
        zip_file = os.path.join(self.data_dir, "ml-25m.zip")
        
        if not os.path.exists(zip_file):
            print("📥 Downloading MovieLens 25M...")
            wget.download(url, zip_file)
            print("\n✅ MovieLens downloaded!")
            
            # Extract zip file
            import zipfile
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            print("📂 Files extracted!")
            
        return zip_file
    
    def get_dataset_stats(self, ratings_df):
        """
        Print comprehensive dataset statistics.
        
        Args:
            ratings_df: DataFrame with user interactions
        """
        print("\n📈 DATASET STATISTICS")
        print("=" * 50)
        
        # Basic stats
        n_interactions = len(ratings_df)
        n_users = ratings_df['user_id'].nunique()
        n_items = ratings_df['item_id'].nunique()
        
        print(f"🔢 Total interactions: {n_interactions:,}")
        print(f"👥 Unique users: {n_users:,}")
        print(f"📦 Unique items: {n_items:,}")
        print(f"🎯 Density: {(n_interactions / (n_users * n_items)) * 100:.4f}%")
        
        # Temporal stats
        ratings_df['datetime'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
        date_range = ratings_df['datetime'].max() - ratings_df['datetime'].min()
        print(f"📅 Date range: {date_range.days} days")
        print(f"📅 From: {ratings_df['datetime'].min().strftime('%Y-%m-%d')}")
        print(f"📅 To: {ratings_df['datetime'].max().strftime('%Y-%m-%d')}")
        
        # User interaction stats
        user_interactions = ratings_df.groupby('user_id').size()
        print(f"\n👤 USER INTERACTION STATISTICS")
        print(f"📊 Mean interactions per user: {user_interactions.mean():.1f}")
        print(f"📊 Median interactions per user: {user_interactions.median():.1f}")
        print(f"📊 Min interactions per user: {user_interactions.min()}")
        print(f"📊 Max interactions per user: {user_interactions.max()}")
        
        # Item popularity stats
        item_popularity = ratings_df.groupby('item_id').size()
        print(f"\n📦 ITEM POPULARITY STATISTICS")
        print(f"📊 Mean interactions per item: {item_popularity.mean():.1f}")
        print(f"📊 Median interactions per item: {item_popularity.median():.1f}")
        print(f"📊 Min interactions per item: {item_popularity.min()}")
        print(f"📊 Max interactions per item: {item_popularity.max()}")
        
        # Rating distribution
        print(f"\n⭐ RATING DISTRIBUTION")
        rating_dist = ratings_df['rating'].value_counts().sort_index()
        for rating, count in rating_dist.items():
            percentage = (count / n_interactions) * 100
            print(f"⭐ {rating}: {count:,} ({percentage:.1f}%)")

def main():
    """
    Main function to download and explore the dataset with smart caching.
    """
    print("🚀 Starting dataset download and preparation...")
    
    # Check if processed data already exists
    processed_dir = "data/processed"
    ratings_processed = f"{processed_dir}/amazon_electronics_ratings.parquet"
    metadata_processed = f"{processed_dir}/amazon_electronics_metadata.parquet"
    
    if os.path.exists(ratings_processed) and os.path.exists(metadata_processed):
        print("✅ Processed data already exists!")
        print(f"📁 Found files:")
        print(f"   - {ratings_processed} ({os.path.getsize(ratings_processed) / (1024*1024):.1f} MB)")
        print(f"   - {metadata_processed} ({os.path.getsize(metadata_processed) / (1024*1024):.1f} MB)")
        
        # Load existing data to show stats
        try:
            ratings_df = pd.read_parquet(ratings_processed)
            metadata_df = pd.read_parquet(metadata_processed)
            
            downloader = DatasetDownloader()
            downloader.get_dataset_stats(ratings_df)
            
            print("\n🎉 Dataset preparation complete (using cached data)!")
            print(f"📁 Files saved in: {os.path.abspath(processed_dir)}")
            print("\n📋 Next steps:")
            print("1. Run data_preprocessing.py to prepare for training")
            print("2. Explore the data using notebooks/01_data_exploration.ipynb")
            print("3. Start model training!")
            return
            
        except Exception as e:
            print(f"⚠️ Error reading cached data: {e}")
            print("🔄 Will re-download and process...")
    
    # Initialize downloader
    downloader = DatasetDownloader()
    
    # Download Amazon Electronics dataset (recommended)
    print("\n" + "="*60)
    print("📦 DOWNLOADING AMAZON ELECTRONICS DATASET")
    print("="*60)
    
    ratings_file, metadata_file = downloader.download_amazon_electronics()
    
    if ratings_file is None or metadata_file is None:
        print("❌ Dataset download failed. Please check your internet connection.")
        return
    
    ratings_df, metadata_df = downloader.parse_amazon_data(ratings_file, metadata_file)
    
    # Show dataset statistics
    downloader.get_dataset_stats(ratings_df)
    
    # Save processed data
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"\n💾 Saving processed data to {processed_dir}...")
    ratings_df.to_parquet(ratings_processed)
    metadata_df.to_parquet(metadata_processed)
    
    # Create a download completion marker
    completion_marker = f"{processed_dir}/.download_complete"
    with open(completion_marker, 'w') as f:
        f.write(f"Download completed: {datetime.now().isoformat()}\n")
        f.write(f"Ratings file: {ratings_file}\n")
        f.write(f"Metadata file: {metadata_file}\n")
        f.write(f"Total interactions: {len(ratings_df):,}\n")
        f.write(f"Total items: {len(metadata_df):,}\n")
    
    print("✅ Data saved successfully!")
    
    print("\n🎉 Dataset preparation complete!")
    print(f"📁 Files saved in: {os.path.abspath(processed_dir)}")
    print(f"📋 Download marker created: {completion_marker}")
    print("\n📋 Next steps:")
    print("1. Run data_preprocessing.py to prepare for training")
    print("2. Explore the data using notebooks/01_data_exploration.ipynb")
    print("3. Start model training!")
    
    print(f"\n💡 TIP: The dataset is now cached in {processed_dir}/")
    print("   Future runs will be much faster as they'll skip the download step!")

if __name__ == "__main__":
    main()