"""Script to validate data before processing."""

import argparse
import yaml
from pathlib import Path
import json

from src.data.validation import DataValidator
from src.data.cleaning import DataCleaner


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Validate data integrity")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Directory containing raw data")
    parser.add_argument("--clean_text", action="store_true",
                       help="Clean text data and save cleaned version")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(Path(args.config))
    
    data_dir = Path(args.data_dir)
    
    # Initialize validator
    video_dir = data_dir / "videos"
    audio_dir = data_dir / "audio" if (data_dir / "audio").exists() else None
    text_file = Path(config['data']['text_file'])
    if not text_file.is_absolute():
        text_file = data_dir.parent / text_file
    
    validator = DataValidator(
        video_dir=str(video_dir) if video_dir.exists() else None,
        audio_dir=str(audio_dir) if audio_dir else None,
        text_file=str(text_file) if text_file.exists() else None
    )
    
    print("=" * 60)
    print("Validating Data")
    print("=" * 60)
    
    # Validate all data
    results = validator.validate_all()
    
    # Print results
    print(f"\nOverall Status: {'✓ VALID' if results['valid'] else '✗ INVALID'}")
    
    print("\nVideo Validation:")
    if results['videos']:
        valid_count = sum(1 for v in results['videos'].values() if v['valid'])
        total_count = len(results['videos'])
        print(f"  {valid_count}/{total_count} videos valid")
        for user_id, result in results['videos'].items():
            if not result['valid']:
                print(f"    ✗ {user_id}: {result['error']}")
    else:
        print("  No videos found")
    
    print("\nAudio Validation:")
    if results['audio']:
        valid_count = sum(1 for v in results['audio'].values() if v['valid'])
        total_count = len(results['audio'])
        print(f"  {valid_count}/{total_count} audio files valid")
        for user_id, result in results['audio'].items():
            if not result['valid']:
                print(f"    ✗ {user_id}: {result['error']}")
    else:
        print("  No audio files found (will be extracted from video)")
    
    print("\nText Validation:")
    if results['text']['valid']:
        print("  ✓ Text data is valid")
    else:
        print("  ✗ Text data has errors:")
        for error in results['text']['errors']:
            print(f"    - {error}")
    
    print("\nConsistency Check:")
    if results['consistency']['valid']:
        print("  ✓ All modalities have consistent user IDs")
    else:
        print("  ✗ Consistency issues found:")
        for error in results['consistency']['errors']:
            print(f"    - {error}")
    
    # Clean text data if requested
    if args.clean_text and text_file.exists():
        print("\n" + "=" * 60)
        print("Cleaning Text Data")
        print("=" * 60)
        
        cleaner = DataCleaner()
        cleaned_df = cleaner.prepare_dataset(text_file)
        
        output_file = text_file.parent / f"{text_file.stem}_cleaned.csv"
        cleaned_df.to_csv(output_file, index=False)
        print(f"Cleaned text data saved to: {output_file}")
    
    # Save validation results
    results_file = data_dir / "validation_results.json"
    # Convert Path objects to strings for JSON serialization
    json_results = json.loads(json.dumps(results, default=str))
    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nValidation results saved to: {results_file}")
    
    if not results['valid']:
        print("\n⚠️  Please fix validation errors before proceeding")
        exit(1)
    else:
        print("\n✓ Data validation passed!")


if __name__ == "__main__":
    main()
