# Multimodal Mental Health Risk Assessment System

A research-oriented, non-clinical system for assessing mental health risk using video, audio, and text modalities.

## ⚠️ Important Disclaimer

**This system is strictly experimental and research-oriented. It does NOT diagnose diseases or provide medical advice. All outputs are risk probabilities for research purposes only.**

## System Overview

The system processes three modalities:
1. **Video**: Facial landmarks, blink rate, head pose, expression intensity
2. **Audio**: MFCCs, pitch, energy, speech rate, pause statistics
3. **Text**: Questionnaire responses using sentence embeddings

Each modality is processed independently, and predictions are fused using late fusion.

## Project Structure

```
mental_health_assessment/
├── src/
│   ├── data/           # Data cleaning and validation
│   ├── features/       # Feature extraction for each modality
│   ├── models/         # Model definitions and training
│   ├── training/       # Training scripts
│   └── inference/      # Inference pipeline and API
├── config/             # Configuration files
├── scripts/            # Utility scripts
└── requirements.txt
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Complete Workflow

#### 1. Data Preparation

Place your data in the following structure:
```
data/
├── videos/
│   ├── user_001.mp4
│   ├── user_002.mp4
│   └── ...
├── audio/              # Optional: pre-extracted audio
│   ├── user_001.wav
│   └── ...
└── text/
    └── responses.csv   # CSV with columns: user_id, question_1, question_2, ..., label
```

**Text CSV Format:**
The `responses.csv` file should have:
- `user_id`: String identifier matching video/audio filenames (without extension)
- `label`: Integer or string label (0-3 for 4 classes, or class names)
- Additional columns for each question response

Example:
```csv
user_id,question_1,question_2,question_3,label
user_001,"I feel anxious sometimes","I sleep well","I enjoy activities",0
user_002,"I feel very anxious","I have trouble sleeping","I don't enjoy anything",2
```

#### 2. Validate Data

Validate data integrity before processing:
```bash
python scripts/validate_data.py --data_dir data/ --clean_text
```

This will:
- Check video file integrity
- Validate audio files (if provided)
- Validate text responses
- Check consistency across modalities
- Optionally clean text data

#### 3. Feature Extraction

Extract features from all modalities:
```bash
python scripts/extract_features.py --data_dir data/ --output_dir features/
```

This will:
- Extract facial features from videos using MediaPipe
- Extract audio features (MFCCs, pitch, energy, etc.)
- Generate text embeddings using sentence-transformers
- Save features to JSON files in `features/` directory

**Note:** If audio files are not provided, they will be automatically extracted from videos.

#### 4. Model Training

Train all models (modality-specific and fusion):
```bash
python scripts/train_all.py \
    --features_dir features/ \
    --text_file data/text/responses.csv \
    --model_dir models/
```

Or train separately:
```bash
# Train modality models
python -m src.training.train_modality_models \
    --features_dir features/ \
    --text_file data/text/responses.csv \
    --model_dir models/

# Train fusion model
python -m src.training.train_fusion \
    --features_dir features/ \
    --text_file data/text/responses.csv \
    --model_dir models/
```

Training will:
- Train video classifier (RandomForest/XGBoost/MLP)
- Train audio classifier (SVM/XGBoost/LightGBM)
- Train text classifier (LogisticRegression/MLP)
- Train fusion model (WeightedAverage/MLP)
- Perform cross-validation
- Save models and scalers

#### 5. Start Inference API

Start the API server:
```bash
python -m src.inference.api --model_dir models/
```

Or use the convenience script:
```bash
python scripts/run_api.py --model_dir models/ --port 8000
```

The API will be available at `http://localhost:8000`

**API Documentation:**
- Interactive docs: `http://localhost:8000/docs`
- OpenAPI schema: `http://localhost:8000/openapi.json`

## API Endpoints

### GET `/`

Root endpoint with API information.

### GET `/health`

Health check endpoint.

### POST `/predict`

Submit video, audio, and text for risk assessment.

**Request (multipart/form-data):**
- `video`: Video file (optional, .mp4, .avi, .mov)
- `audio`: Audio file (optional, .wav, .mp3)
- `text_responses`: JSON string with question responses (optional)

**Example using curl:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "video=@user_001.mp4" \
  -F "text_responses={\"question_1\": \"I feel anxious\", \"question_2\": \"I sleep well\"}"
```

**Example using Python:**
```python
import requests

files = {
    'video': open('user_001.mp4', 'rb')
}
data = {
    'text_responses': '{"question_1": "I feel anxious", "question_2": "I sleep well"}'
}

response = requests.post('http://localhost:8000/predict', files=files, data=data)
result = response.json()
print(result)
```

**Response:**
```json
{
  "probabilities": {
    "class_0": 0.15,
    "class_1": 0.25,
    "class_2": 0.35,
    "class_3": 0.25
  },
  "risk_score": 0.65,
  "modality_predictions": {
    "video": {"class_0": 0.2, "class_1": 0.3, "class_2": 0.3, "class_3": 0.2},
    "audio": {"class_0": 0.1, "class_1": 0.2, "class_2": 0.4, "class_3": 0.3},
    "text": {"class_0": 0.15, "class_1": 0.25, "class_2": 0.35, "class_3": 0.25}
  },
  "disclaimer": "This output is experimental and not a medical diagnosis. It is for research purposes only and should not be used for clinical decision-making."
}
```

**Note:** At least one modality (video, audio, or text) must be provided.

## Configuration

Edit `config/config.yaml` to adjust:
- Feature extraction parameters
- Model hyperparameters
- Fusion weights
- Cross-validation settings

## Architecture Details

### Feature Extraction

**Video Features (37 features):**
- Facial landmarks (468 points via MediaPipe)
- Eye aspect ratio (blink detection)
- Head pose (pitch, yaw, roll)
- Mouth opening ratio
- Facial symmetry
- Temporal aggregations (mean, std, min, max)

**Audio Features (~30 features):**
- MFCCs (13 coefficients × 2 statistics)
- Pitch statistics (mean, std, max, min, range)
- Energy statistics (mean, std, max, min)
- Speech rate (syllables per second)
- Pause statistics (count, duration, rate)
- Spectral features (centroid, rolloff, zero crossing rate)

**Text Features (384 dimensions):**
- Sentence embeddings from `all-MiniLM-L6-v2`
- Combined question responses into single embedding

### Model Architecture

- **Video Model**: RandomForest/XGBoost/MLP on aggregated temporal features
- **Audio Model**: SVM/XGBoost/LightGBM with probability calibration
- **Text Model**: LogisticRegression/MLP on sentence embeddings
- **Fusion**: Weighted averaging or MLP on concatenated probabilities

### Design Choices

1. **Feature-based approach**: Suitable for small datasets, avoids overfitting
2. **Late fusion**: Allows interpretability of individual modality contributions
3. **Lightweight models**: Fast inference, suitable for real-time applications
4. **Probability calibration**: Ensures well-calibrated probability estimates
5. **Modular design**: Easy to swap models or add new modalities

## Research Notes

- Uses transfer learning and feature-based approaches suitable for small datasets (~50 samples per class)
- Late fusion approach allows for interpretability
- All models are lightweight and explainable
- Designed for reproducibility and research defensibility
- No end-to-end deep learning to avoid overfitting on small datasets

## Troubleshooting

### MediaPipe not detecting faces
- Ensure good lighting and clear face visibility
- Check video quality and resolution
- Adjust `face_mesh_confidence` in config

### Audio extraction fails
- Install ffmpeg: `conda install ffmpeg` or download from https://ffmpeg.org
- Fallback uses librosa but may have quality issues

### Out of memory during training
- Reduce `n_estimators` or `max_depth` in config
- Use smaller batch sizes for feature extraction
- Process videos in smaller batches

### Model performance issues
- Check data quality and labels
- Adjust fusion weights in config
- Try different model types (RandomForest vs XGBoost)
- Increase cross-validation folds for better evaluation
