# Quick Start Guide

## Prerequisites

- Python 3.8+
- ffmpeg (for audio extraction, optional but recommended)

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Complete Pipeline (5 Steps)

### Step 1: Prepare Data

Organize your data:
```
data/
├── videos/          # Video files (user_001.mp4, user_002.mp4, ...)
├── audio/           # Optional: pre-extracted audio
└── text/
    └── responses.csv  # CSV with user_id, questions, label
```

### Step 2: Validate Data

```bash
python scripts/validate_data.py --data_dir data/ --clean_text
```

### Step 3: Extract Features

```bash
python scripts/extract_features.py --data_dir data/ --output_dir features/
```

This creates:
- `features/video_features.json`
- `features/audio_features.json`
- `features/text_features.json`

### Step 4: Train Models

```bash
python scripts/train_all.py \
    --features_dir features/ \
    --text_file data/text/responses.csv \
    --model_dir models/
```

This creates trained models in `models/` directory.

### Step 5: Run Inference API

```bash
python scripts/run_api.py --model_dir models/
```

API available at: `http://localhost:8000`

## Testing the API

### Using curl:

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "video=@data/videos/user_001.mp4" \
  -F "text_responses={\"question_1\": \"I feel anxious\", \"question_2\": \"I sleep well\"}"
```

### Using Python:

```python
import requests

files = {'video': open('data/videos/user_001.mp4', 'rb')}
data = {'text_responses': '{"question_1": "I feel anxious"}'}

response = requests.post('http://localhost:8000/predict', files=files, data=data)
print(response.json())
```

## Programmatic Usage

See `examples/example_usage.py` for direct Python usage without API.

## Configuration

Edit `config/config.yaml` to customize:
- Model types (RandomForest, XGBoost, MLP, etc.)
- Feature extraction parameters
- Fusion weights
- Cross-validation settings

## Troubleshooting

1. **MediaPipe not detecting faces**: Check video quality, lighting
2. **Audio extraction fails**: Install ffmpeg or use librosa fallback
3. **Out of memory**: Reduce model complexity in config
4. **Poor performance**: Check data quality, adjust fusion weights

## Next Steps

- Review `README.md` for detailed documentation
- Check `PROJECT_STRUCTURE.md` for architecture overview
- Modify `config/config.yaml` for your specific needs
- Add your own data and train models
