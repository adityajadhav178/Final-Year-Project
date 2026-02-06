# Project Structure

```
Final Year Project/
├── config/
│   └── config.yaml              # Main configuration file
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                    # Data processing modules
│   │   ├── __init__.py
│   │   ├── cleaning.py          # Text cleaning and normalization
│   │   └── validation.py        # Data validation utilities
│   │
│   ├── features/                # Feature extraction modules
│   │   ├── __init__.py
│   │   ├── video_features.py   # MediaPipe facial analysis
│   │   ├── audio_features.py    # MFCCs, pitch, energy, speech rate
│   │   └── text_features.py     # Sentence transformer embeddings
│   │
│   ├── models/                  # Model definitions and training
│   │   ├── __init__.py
│   │   ├── video_model.py       # Video classifier trainer
│   │   ├── audio_model.py       # Audio classifier trainer
│   │   ├── text_model.py        # Text classifier trainer
│   │   └── fusion_model.py      # Multimodal fusion trainer
│   │
│   ├── training/               # Training scripts
│   │   ├── __init__.py
│   │   ├── train_modality_models.py  # Train video/audio/text models
│   │   └── train_fusion.py      # Train fusion model
│   │
│   └── inference/              # Inference pipeline
│       ├── __init__.py
│       ├── pipeline.py          # Complete inference pipeline
│       └── api.py               # FastAPI backend
│
├── scripts/                     # Utility scripts
│   ├── validate_data.py         # Data validation script
│   ├── extract_features.py      # Feature extraction script
│   ├── train_all.py             # Train all models script
│   └── run_api.py               # API server script
│
├── requirements.txt             # Python dependencies
├── README.md                    # Main documentation
├── PROJECT_STRUCTURE.md         # This file
└── .gitignore                   # Git ignore rules
```

## Module Dependencies

```
inference/
  ├── pipeline.py
  │   ├── features/ (video, audio, text)
  │   └── models/ (video, audio, text, fusion)
  │
  └── api.py
      └── pipeline.py

training/
  ├── train_modality_models.py
  │   └── models/ (video, audio, text)
  │
  └── train_fusion.py
      └── models/ (all)

scripts/
  ├── validate_data.py
  │   └── data/ (validation, cleaning)
  │
  ├── extract_features.py
  │   └── features/ (all)
  │
  └── train_all.py
      └── training/ (all)
```

## Data Flow

1. **Raw Data** → `data/` (videos, audio, text CSV)
2. **Validation** → `scripts/validate_data.py`
3. **Feature Extraction** → `scripts/extract_features.py` → `features/` (JSON files)
4. **Model Training** → `scripts/train_all.py` → `models/` (joblib files)
5. **Inference** → `scripts/run_api.py` → FastAPI server → Predictions

## Key Files

- **config/config.yaml**: All hyperparameters and paths
- **src/inference/pipeline.py**: Main inference logic
- **src/inference/api.py**: REST API endpoint
- **scripts/train_all.py**: Complete training pipeline
- **scripts/extract_features.py**: Feature extraction pipeline
