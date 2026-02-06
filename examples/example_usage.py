"""
Example usage of the inference pipeline.

This script demonstrates how to use the system programmatically
without the API server.
"""

from pathlib import Path
import yaml
import json

from src.inference.pipeline import InferencePipeline


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Example usage of the inference pipeline."""
    
    # Load configuration
    config_path = Path("config/config.yaml")
    config = load_config(config_path)
    
    # Initialize pipeline
    model_dir = Path("models")  # Adjust path as needed
    pipeline = InferencePipeline(model_dir, config)
    
    print("Pipeline initialized successfully!")
    print(f"Model directory: {model_dir}")
    print(f"Classes: {config['classes']}")
    
    # Example 1: Predict from video only
    print("\n" + "="*60)
    print("Example 1: Video-only prediction")
    print("="*60)
    
    video_path = Path("data/videos/user_001.mp4")  # Adjust path as needed
    if video_path.exists():
        try:
            result = pipeline.predict(video_path=video_path)
            print("\nPrediction Results:")
            print(f"  Probabilities: {result['probabilities']}")
            print(f"  Risk Score: {result['risk_score']:.4f}")
            print(f"  Disclaimer: {result['disclaimer']}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Video file not found: {video_path}")
        print("(This is expected if you don't have test data)")
    
    # Example 2: Predict from text only
    print("\n" + "="*60)
    print("Example 2: Text-only prediction")
    print("="*60)
    
    text_responses = {
        "question_1": "I feel anxious sometimes",
        "question_2": "I have trouble sleeping",
        "question_3": "I enjoy some activities"
    }
    
    try:
        result = pipeline.predict(text_responses=text_responses)
        print("\nPrediction Results:")
        print(f"  Probabilities: {result['probabilities']}")
        print(f"  Risk Score: {result['risk_score']:.4f}")
        print(f"  Text Modality Predictions:")
        for class_name, prob in result['modality_predictions']['text'].items():
            print(f"    {class_name}: {prob:.4f}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Example 3: Multimodal prediction
    print("\n" + "="*60)
    print("Example 3: Multimodal prediction (video + text)")
    print("="*60)
    
    if video_path.exists():
        try:
            result = pipeline.predict(
                video_path=video_path,
                text_responses=text_responses
            )
            print("\nPrediction Results:")
            print(f"  Fused Probabilities: {result['probabilities']}")
            print(f"  Risk Score: {result['risk_score']:.4f}")
            print(f"\n  Modality-specific predictions:")
            print(f"    Video: {result['modality_predictions']['video']}")
            print(f"    Text: {result['modality_predictions']['text']}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Video file not found: {video_path}")
        print("(This is expected if you don't have test data)")
    
    print("\n" + "="*60)
    print("Example usage complete!")
    print("="*60)
    print("\nTo use the API server instead:")
    print("  python scripts/run_api.py --model_dir models/")
    print("\nThen make POST requests to http://localhost:8000/predict")


if __name__ == "__main__":
    main()
