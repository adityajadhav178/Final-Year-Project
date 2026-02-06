"""Training script for modality-specific models."""

import argparse
import json
import yaml
from pathlib import Path
import pandas as pd
import numpy as np

from src.models.video_model import VideoModelTrainer
from src.models.audio_model import AudioModelTrainer
from src.models.text_model import TextModelTrainer


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_labels(text_file: Path) -> dict:
    """
    Load labels from text responses file.
    
    Returns:
        Dictionary mapping user_id to label
    """
    df = pd.read_csv(text_file)
    
    # Convert labels to numeric if needed
    if 'label' in df.columns:
        labels = {}
        for _, row in df.iterrows():
            user_id = str(row['user_id'])
            label = row['label']
            
            # Convert to numeric
            if isinstance(label, str):
                # Map string labels to numbers
                unique_labels = df['label'].unique()
                label_map = {lbl: idx for idx, lbl in enumerate(sorted(unique_labels))}
                label = label_map[label]
            
            labels[user_id] = int(label)
        
        return labels
    else:
        raise ValueError("'label' column not found in text file")


def train_video_model(config: dict, features_dir: Path, 
                     labels: dict, model_dir: Path):
    """Train video modality model."""
    print("\n=== Training Video Model ===")
    
    video_features_file = features_dir / "video_features.json"
    if not video_features_file.exists():
        print(f"Video features file not found: {video_features_file}")
        return None
    
    model_config = config['models']['video']
    trainer = VideoModelTrainer(**model_config)
    
    X, y = trainer.prepare_data(video_features_file, labels)
    print(f"Training on {len(X)} samples")
    
    metrics = trainer.train(X, y, cv_folds=config['training']['cv_folds'])
    print(f"CV Accuracy: {metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}")
    
    trainer.save(model_dir)
    print(f"Model saved to {model_dir}")
    
    return trainer, metrics


def train_audio_model(config: dict, features_dir: Path,
                     labels: dict, model_dir: Path):
    """Train audio modality model."""
    print("\n=== Training Audio Model ===")
    
    audio_features_file = features_dir / "audio_features.json"
    if not audio_features_file.exists():
        print(f"Audio features file not found: {audio_features_file}")
        return None
    
    model_config = config['models']['audio']
    trainer = AudioModelTrainer(
        calibrate=config['training']['calibration'],
        **model_config
    )
    
    X, y = trainer.prepare_data(audio_features_file, labels)
    print(f"Training on {len(X)} samples")
    
    metrics = trainer.train(X, y, cv_folds=config['training']['cv_folds'])
    print(f"CV Accuracy: {metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}")
    
    trainer.save(model_dir)
    print(f"Model saved to {model_dir}")
    
    return trainer, metrics


def train_text_model(config: dict, features_dir: Path,
                    labels: dict, model_dir: Path):
    """Train text modality model."""
    print("\n=== Training Text Model ===")
    
    text_features_file = features_dir / "text_features.json"
    if not text_features_file.exists():
        print(f"Text features file not found: {text_features_file}")
        return None
    
    model_config = config['models']['text']
    trainer = TextModelTrainer(**model_config)
    
    X, y = trainer.prepare_data(text_features_file, labels)
    print(f"Training on {len(X)} samples")
    
    metrics = trainer.train(X, y, cv_folds=config['training']['cv_folds'])
    print(f"CV Accuracy: {metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}")
    
    trainer.save(model_dir)
    print(f"Model saved to {model_dir}")
    
    return trainer, metrics


def main():
    parser = argparse.ArgumentParser(description="Train modality-specific models")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--features_dir", type=str, required=True,
                       help="Directory containing feature files")
    parser.add_argument("--text_file", type=str, required=True,
                       help="Path to text responses CSV file")
    parser.add_argument("--model_dir", type=str, required=True,
                       help="Directory to save trained models")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(Path(args.config))
    
    # Load labels
    labels = load_labels(Path(args.text_file))
    print(f"Loaded labels for {len(labels)} users")
    
    # Create model directory
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    features_dir = Path(args.features_dir)
    
    # Train all modality models
    results = {}
    
    video_trainer, video_metrics = train_video_model(
        config, features_dir, labels, model_dir
    )
    if video_trainer:
        results['video'] = video_metrics
    
    audio_trainer, audio_metrics = train_audio_model(
        config, features_dir, labels, model_dir
    )
    if audio_trainer:
        results['audio'] = audio_metrics
    
    text_trainer, text_metrics = train_text_model(
        config, features_dir, labels, model_dir
    )
    if text_trainer:
        results['text'] = text_metrics
    
    # Save training results
    results_file = model_dir / "training_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n=== Training Complete ===")
    print(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
