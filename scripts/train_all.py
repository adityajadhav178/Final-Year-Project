"""Script to train all models (modality-specific and fusion)."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train all models")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--features_dir", type=str, required=True,
                       help="Directory containing feature files")
    parser.add_argument("--text_file", type=str, required=True,
                       help="Path to text responses CSV file")
    parser.add_argument("--model_dir", type=str, required=True,
                       help="Directory to save trained models")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Training Modality-Specific Models")
    print("=" * 60)
    
    # Train modality models
    cmd1 = [
        sys.executable, "-m", "src.training.train_modality_models",
        "--config", args.config,
        "--features_dir", args.features_dir,
        "--text_file", args.text_file,
        "--model_dir", args.model_dir
    ]
    
    result1 = subprocess.run(cmd1)
    if result1.returncode != 0:
        print("Error training modality models")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Training Fusion Model")
    print("=" * 60)
    
    # Train fusion model
    cmd2 = [
        sys.executable, "-m", "src.training.train_fusion",
        "--config", args.config,
        "--features_dir", args.features_dir,
        "--text_file", args.text_file,
        "--model_dir", args.model_dir
    ]
    
    result2 = subprocess.run(cmd2)
    if result2.returncode != 0:
        print("Error training fusion model")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Models saved to: {args.model_dir}")


if __name__ == "__main__":
    main()
