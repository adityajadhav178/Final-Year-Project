"""Training script for fusion model."""

import argparse
import json
import yaml
from pathlib import Path
import pandas as pd
import numpy as np

from src.models.video_model import VideoModelTrainer
from src.models.audio_model import AudioModelTrainer
from src.models.text_model import TextModelTrainer
from src.models.fusion_model import FusionModelTrainer


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_labels(text_file: Path) -> dict:
    """Load labels from text responses file."""
    df = pd.read_csv(text_file)
    
    labels = {}
    for _, row in df.iterrows():
        user_id = str(row['user_id'])
        label = row['label']
        
        if isinstance(label, str):
            unique_labels = df['label'].unique()
            label_map = {lbl: idx for idx, lbl in enumerate(sorted(unique_labels))}
            label = label_map[label]
        
        labels[user_id] = int(label)
    
    return labels


def get_modality_predictions(config: dict, features_dir: Path,
                            labels: dict, model_dir: Path):
    """
    Get predictions from all modality models.
    
    Returns:
        (video_probs, audio_probs, text_probs, y_true, user_ids)
    """
    # Load models
    video_trainer = VideoModelTrainer(**config['models']['video'])
    video_trainer.load(model_dir)
    
    audio_trainer = AudioModelTrainer(
        calibrate=config['training']['calibration'],
        **config['models']['audio']
    )
    audio_trainer.load(model_dir)
    
    text_trainer = TextModelTrainer(**config['models']['text'])
    text_trainer.load(model_dir)
    
    # Get predictions for all samples
    video_features_file = features_dir / "video_features.json"
    audio_features_file = features_dir / "audio_features.json"
    text_features_file = features_dir / "text_features.json"
    
    # Load features and get common user IDs
    with open(video_features_file, 'r') as f:
        video_data = json.load(f)
    with open(audio_features_file, 'r') as f:
        audio_data = json.load(f)
    with open(text_features_file, 'r') as f:
        text_data = json.load(f)
    
    # Find common user IDs
    common_ids = set(video_data.keys()) & set(audio_data.keys()) & set(text_data.keys())
    common_ids = sorted([uid for uid in common_ids if uid in labels])
    
    if len(common_ids) == 0:
        raise ValueError("No common user IDs found across all modalities")
    
    # Prepare data
    video_features = np.array([video_data[uid]['features'] for uid in common_ids])
    audio_features = np.array([audio_data[uid]['features'] for uid in common_ids])
    text_features = np.array([text_data[uid]['features'] for uid in common_ids])
    
    y_true = np.array([labels[uid] for uid in common_ids])
    
    # Get predictions
    video_probs = video_trainer.predict_proba(video_features)
    audio_probs = audio_trainer.predict_proba(audio_features)
    text_probs = text_trainer.predict_proba(text_features)
    
    return video_probs, audio_probs, text_probs, y_true, common_ids


def main():
    parser = argparse.ArgumentParser(description="Train fusion model")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--features_dir", type=str, required=True,
                       help="Directory containing feature files")
    parser.add_argument("--text_file", type=str, required=True,
                       help="Path to text responses CSV file")
    parser.add_argument("--model_dir", type=str, required=True,
                       help="Directory containing trained modality models")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(Path(args.config))
    
    # Load labels
    labels = load_labels(Path(args.text_file))
    
    features_dir = Path(args.features_dir)
    model_dir = Path(args.model_dir)
    
    print("\n=== Training Fusion Model ===")
    
    # Get modality predictions
    video_probs, audio_probs, text_probs, y_true, user_ids = get_modality_predictions(
        config, features_dir, labels, model_dir
    )
    
    print(f"Training on {len(user_ids)} samples")
    
    # Initialize fusion model
    fusion_config = config['models']['fusion']
    n_classes = len(config['classes'])
    
    fusion_trainer = FusionModelTrainer(
        n_classes=n_classes,
        **fusion_config
    )
    
    # Train fusion model
    metrics = fusion_trainer.train(
        video_probs, audio_probs, text_probs, y_true,
        cv_folds=config['training']['cv_folds']
    )
    
    print(f"Fusion Model Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Save fusion model
    fusion_trainer.save(model_dir)
    print(f"\nFusion model saved to {model_dir}")
    
    # Save fusion results
    results_file = model_dir / "fusion_results.json"
    with open(results_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
