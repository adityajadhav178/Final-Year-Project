"""Script to extract features from all modalities."""

import argparse
import yaml
from pathlib import Path
import cv2
import subprocess
import sys

from src.features.video_features import VideoFeatureExtractor
from src.features.audio_features import AudioFeatureExtractor
from src.features.text_features import TextFeatureExtractor


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def extract_audio_from_video(video_path: Path, output_path: Path):
    """Extract audio from video using ffmpeg."""
    try:
        subprocess.run([
            'ffmpeg', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
            '-y', str(output_path)
        ], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"Warning: ffmpeg not found. Using librosa fallback for {video_path}")
        import librosa
        import soundfile as sf
        y, sr = librosa.load(str(video_path), sr=16000)
        sf.write(str(output_path), y, sr)


def main():
    parser = argparse.ArgumentParser(description="Extract features from all modalities")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Directory containing raw data")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Directory to save extracted features")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(Path(args.config))
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract video features
    print("\n=== Extracting Video Features ===")
    video_dir = data_dir / "videos"
    if video_dir.exists():
        video_extractor = VideoFeatureExtractor(**config['features']['video'])
        video_features = video_extractor.extract_batch(
            video_dir,
            output_file=output_dir / "video_features.json"
        )
        print(f"Extracted features from {len(video_features)} videos")
    else:
        print(f"Video directory not found: {video_dir}")
    
    # Extract audio features
    print("\n=== Extracting Audio Features ===")
    audio_dir = data_dir / "audio"
    
    # If audio directory doesn't exist, extract from videos
    if not audio_dir.exists() and video_dir.exists():
        print("Audio directory not found. Extracting audio from videos...")
        audio_dir.mkdir(parents=True, exist_ok=True)
        
        video_files = list(video_dir.glob("*.mp4")) + \
                     list(video_dir.glob("*.avi")) + \
                     list(video_dir.glob("*.mov"))
        
        for video_path in video_files:
            audio_path = audio_dir / f"{video_path.stem}.wav"
            extract_audio_from_video(video_path, audio_path)
            print(f"Extracted audio: {audio_path.name}")
    
    if audio_dir.exists():
        audio_extractor = AudioFeatureExtractor(**config['features']['audio'])
        audio_features = audio_extractor.extract_batch(
            audio_dir,
            output_file=output_dir / "audio_features.json"
        )
        print(f"Extracted features from {len(audio_features)} audio files")
    else:
        print(f"Audio directory not found: {audio_dir}")
    
    # Extract text features
    print("\n=== Extracting Text Features ===")
    text_file = Path(config['data']['text_file'])
    if not text_file.is_absolute():
        text_file = data_dir.parent / text_file
    
    if text_file.exists():
        text_extractor = TextFeatureExtractor(**config['features']['text'])
        text_features = text_extractor.extract_batch(
            text_file,
            output_file=output_dir / "text_features.json"
        )
        print(f"Extracted features from {len(text_features)} text responses")
    else:
        print(f"Text file not found: {text_file}")
    
    print(f"\n=== Feature Extraction Complete ===")
    print(f"Features saved to: {output_dir}")


if __name__ == "__main__":
    main()
