"""Inference pipeline for multimodal predictions."""

import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
import tempfile
import cv2

from src.features.video_features import VideoFeatureExtractor
from src.features.audio_features import AudioFeatureExtractor
from src.features.text_features import TextFeatureExtractor
from src.models.video_model import VideoModelTrainer
from src.models.audio_model import AudioModelTrainer
from src.models.text_model import TextModelTrainer
from src.models.fusion_model import FusionModelTrainer


class InferencePipeline:
    """
    Complete inference pipeline for multimodal mental health risk assessment.
    
    Handles:
    - Feature extraction from raw inputs
    - Modality-specific predictions
    - Multimodal fusion
    - Risk score calculation
    """
    
    def __init__(self, model_dir: Path, config: Dict):
        """
        Initialize inference pipeline.
        
        Args:
            model_dir: Directory containing trained models
            config: Configuration dictionary
        """
        self.model_dir = Path(model_dir)
        self.config = config
        
        # Initialize feature extractors
        self.video_extractor = VideoFeatureExtractor(**config['features']['video'])
        self.audio_extractor = AudioFeatureExtractor(**config['features']['audio'])
        self.text_extractor = TextFeatureExtractor(**config['features']['text'])
        
        # Load models
        self.video_model = VideoModelTrainer(**config['models']['video'])
        self.video_model.load(self.model_dir)
        
        self.audio_model = AudioModelTrainer(
            calibrate=config['training']['calibration'],
            **config['models']['audio']
        )
        self.audio_model.load(self.model_dir)
        
        self.text_model = TextModelTrainer(**config['models']['text'])
        self.text_model.load(self.model_dir)
        
        # Load fusion model
        n_classes = len(config['classes'])
        self.fusion_model = FusionModelTrainer(
            n_classes=n_classes,
            **config['models']['fusion']
        )
        self.fusion_model.load(self.model_dir)
        
        self.class_names = config['classes']
    
    def extract_audio_from_video(self, video_path: Path, 
                                 output_path: Optional[Path] = None) -> Path:
        """
        Extract audio track from video file.
        
        Args:
            video_path: Path to video file
            output_path: Optional output path for audio
            
        Returns:
            Path to extracted audio file
        """
        if output_path is None:
            output_path = Path(tempfile.mktemp(suffix='.wav'))
        
        # Use cv2 to extract audio (requires ffmpeg)
        # Alternative: use moviepy or subprocess to call ffmpeg
        import subprocess
        
        try:
            subprocess.run([
                'ffmpeg', '-i', str(video_path),
                '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                str(output_path)
            ], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Fallback: try using librosa (may not preserve quality)
            import librosa
            y, sr = librosa.load(str(video_path), sr=16000)
            import soundfile as sf
            sf.write(str(output_path), y, sr)
        
        return output_path
    
    def predict_from_video(self, video_path: Path,
                          audio_path: Optional[Path] = None) -> Dict[str, np.ndarray]:
        """
        Extract features and predict from video (and optionally audio).
        
        Args:
            video_path: Path to video file
            audio_path: Optional path to audio file (extracted if not provided)
            
        Returns:
            Dictionary with video and audio predictions
        """
        # Extract video features
        video_features_dict = self.video_extractor.extract_features(video_path)
        video_features = np.array([video_features_dict['features']])
        
        # Predict video modality
        video_probs = self.video_model.predict_proba(video_features)[0]
        
        # Extract audio if not provided
        if audio_path is None:
            audio_path = self.extract_audio_from_video(video_path)
            temp_audio = True
        else:
            temp_audio = False
        
        try:
            # Extract audio features
            audio_features_dict = self.audio_extractor.extract_features(audio_path)
            audio_features = np.array([audio_features_dict['features']])
            
            # Predict audio modality
            audio_probs = self.audio_model.predict_proba(audio_features)[0]
        finally:
            # Clean up temporary audio file
            if temp_audio and audio_path.exists():
                audio_path.unlink()
        
        return {
            'video_probs': video_probs,
            'audio_probs': audio_probs
        }
    
    def predict_from_text(self, text_responses: Dict[str, str]) -> np.ndarray:
        """
        Extract features and predict from text responses.
        
        Args:
            text_responses: Dictionary mapping question names to responses
            
        Returns:
            Text modality probabilities
        """
        # Combine all responses
        combined_text = " ".join(str(response) for response in text_responses.values())
        
        # Extract embeddings
        embeddings = self.text_extractor.extract_embeddings([combined_text])
        
        # Predict text modality
        text_probs = self.text_model.predict_proba(embeddings)[0]
        
        return text_probs
    
    def predict(self, video_path: Optional[Path] = None,
               audio_path: Optional[Path] = None,
               text_responses: Optional[Dict[str, str]] = None) -> Dict[str, any]:
        """
        Complete multimodal prediction pipeline.
        
        Args:
            video_path: Optional path to video file
            audio_path: Optional path to audio file
            text_responses: Optional dictionary of text responses
            
        Returns:
            Dictionary with predictions and risk score
        """
        predictions = {}
        
        # Video and audio predictions
        if video_path:
            video_audio_preds = self.predict_from_video(video_path, audio_path)
            predictions['video_probs'] = video_audio_preds['video_probs']
            predictions['audio_probs'] = video_audio_preds['audio_probs']
        elif audio_path:
            audio_features_dict = self.audio_extractor.extract_features(audio_path)
            audio_features = np.array([audio_features_dict['features']])
            predictions['audio_probs'] = self.audio_model.predict_proba(audio_features)[0]
        
        # Text predictions
        if text_responses:
            predictions['text_probs'] = self.predict_from_text(text_responses)
        
        # Fuse predictions
        if len(predictions) == 0:
            raise ValueError("At least one modality must be provided")
        
        # Ensure all modalities are present (use uniform distribution for missing ones)
        n_classes = len(self.class_names)
        uniform_probs = np.ones(n_classes) / n_classes
        
        video_probs = predictions.get('video_probs', uniform_probs)
        audio_probs = predictions.get('audio_probs', uniform_probs)
        text_probs = predictions.get('text_probs', uniform_probs)
        
        # Fuse
        fused_probs = self.fusion_model.predict_proba(
            video_probs.reshape(1, -1),
            audio_probs.reshape(1, -1),
            text_probs.reshape(1, -1)
        )[0]
        
        # Calculate risk score
        risk_score = self.fusion_model.calculate_risk_score(fused_probs)
        
        # Format output
        result = {
            'probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(self.class_names, fused_probs)
            },
            'risk_score': risk_score,
            'modality_predictions': {
                'video': {name: float(p) for name, p in zip(self.class_names, video_probs)} if 'video_probs' in predictions else None,
                'audio': {name: float(p) for name, p in zip(self.class_names, audio_probs)} if 'audio_probs' in predictions else None,
                'text': {name: float(p) for name, p in zip(self.class_names, text_probs)} if 'text_probs' in predictions else None
            },
            'disclaimer': "This output is experimental and not a medical diagnosis. "
                         "It is for research purposes only and should not be used "
                         "for clinical decision-making."
        }
        
        return result
