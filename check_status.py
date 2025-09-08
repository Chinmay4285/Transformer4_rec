#!/usr/bin/env python3
"""
Simple dataset status checker without emojis for Windows compatibility.
"""

import os
import sys

def check_dataset_status():
    """Check current dataset status and files."""
    print("DATASET STATUS CHECK")
    print("=" * 50)
    
    # Check raw data
    raw_dir = "data/raw"
    raw_files = {
        "ratings": os.path.join(raw_dir, "Electronics_5.json.gz"),
        "metadata": os.path.join(raw_dir, "meta_Electronics.json.gz")
    }
    
    print("\nRaw Data Files:")
    for name, path in raw_files.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"   [OK] {name}: {path} ({size_mb:.1f} MB)")
        else:
            print(f"   [MISSING] {name}: {path}")
    
    # Check processed data
    processed_dir = "data/processed"
    processed_files = {
        "ratings": os.path.join(processed_dir, "amazon_electronics_ratings.parquet"),
        "metadata": os.path.join(processed_dir, "amazon_electronics_metadata.parquet")
    }
    
    print("\nProcessed Data Files:")
    for name, path in processed_files.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"   [OK] {name}: {path} ({size_mb:.1f} MB)")
        else:
            print(f"   [MISSING] {name}: {path}")
    
    # Check preprocessed data
    splits_dir = "data/splits"
    split_files = ["train.parquet", "val.parquet", "test.parquet", "preprocessing_metadata.pkl"]
    
    print("\nPreprocessed Training Data:")
    splits_exist = True
    for filename in split_files:
        path = os.path.join(splits_dir, filename)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"   [OK] {filename} ({size_mb:.1f} MB)")
        else:
            print(f"   [MISSING] {filename}")
            splits_exist = False
    
    # Summary and recommendations
    print("\nSUMMARY & RECOMMENDATIONS")
    print("=" * 50)
    
    raw_complete = all(os.path.exists(path) for path in raw_files.values())
    processed_complete = all(os.path.exists(path) for path in processed_files.values())
    
    if raw_complete and processed_complete and splits_exist:
        print("All data files are ready! You can start training.")
    elif raw_complete and processed_complete:
        print("Data downloaded but not preprocessed.")
        print("   -> Run: python src/data_preprocessing.py")
    elif raw_complete:
        print("Raw data exists but not processed.")
        print("   -> Run: python src/dataset_downloader.py")
    else:
        print("Raw data missing or incomplete.")
        print("   -> Run: python src/dataset_downloader.py")

if __name__ == "__main__":
    check_dataset_status()