"""Audio feature extraction for speech and prosody analysis."""

import librosa
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
import soundfile as sf


class AudioFeatureExtractor:
    """
    Extract audio features for speech and prosody analysis.
    
    Features extracted:
    - MFCCs (Mel-frequency cepstral coefficients)
    - Pitch (F0) statistics
    - Energy statistics
    - Speech rate (syllables per second)
    - Pause statistics
    - Spectral features
    """
    
    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 13,
                 hop_length: int = 512, n_fft: int = 2048,
                 fmin: float = 50, fmax: float = 8000):
        """
        Initialize audio feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio
            n_mfcc: Number of MFCC coefficients
            hop_length: Hop length for STFT
            n_fft: FFT window size
            fmin: Minimum frequency for pitch detection
            fmax: Maximum frequency for pitch detection
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.fmin = fmin
        self.fmax = fmax
    
    def extract_mfccs(self, y: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features.
        
        Args:
            y: Audio time series
            
        Returns:
            MFCC features (n_mfcc, time_frames)
        """
        mfccs = librosa.feature.mfcc(
            y=y,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )
        return mfccs
    
    def extract_pitch(self, y: np.ndarray) -> np.ndarray:
        """
        Extract fundamental frequency (F0/pitch).
        
        Args:
            y: Audio time series
            
        Returns:
            Pitch values (Hz)
        """
        pitches, magnitudes = librosa.piptrack(
            y=y,
            sr=self.sample_rate,
            hop_length=self.hop_length,
            fmin=self.fmin,
            fmax=self.fmax,
            threshold=0.1
        )
        
        # Extract pitch values
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        return np.array(pitch_values) if pitch_values else np.array([0.0])
    
    def extract_energy(self, y: np.ndarray) -> np.ndarray:
        """
        Extract energy (RMS) features.
        
        Args:
            y: Audio time series
            
        Returns:
            Energy values
        """
        energy = librosa.feature.rms(
            y=y,
            hop_length=self.hop_length,
            frame_length=self.n_fft
        )[0]
        return energy
    
    def calculate_speech_rate(self, y: np.ndarray, 
                            energy_threshold: float = 0.01) -> float:
        """
        Estimate speech rate (syllables per second).
        
        Uses energy-based voice activity detection and estimates
        syllable rate from energy peaks.
        
        Args:
            y: Audio time series
            energy_threshold: Threshold for voice activity detection
            
        Returns:
            Estimated speech rate (syllables per second)
        """
        energy = self.extract_energy(y)
        
        # Voice activity detection
        voice_frames = energy > energy_threshold
        
        if not np.any(voice_frames):
            return 0.0
        
        # Estimate syllables from energy peaks
        from scipy.signal import find_peaks
        
        # Smooth energy signal
        from scipy.ndimage import gaussian_filter1d
        smoothed_energy = gaussian_filter1d(energy, sigma=2)
        
        # Find peaks (potential syllables)
        peaks, _ = find_peaks(smoothed_energy, 
                             height=energy_threshold,
                             distance=int(self.sample_rate / self.hop_length / 5))  # Min distance between peaks
        
        # Calculate rate
        duration = len(y) / self.sample_rate
        if duration > 0:
            speech_rate = len(peaks) / duration
        else:
            speech_rate = 0.0
        
        return speech_rate
    
    def calculate_pause_statistics(self, y: np.ndarray,
                                  energy_threshold: float = 0.01,
                                  min_pause_duration: float = 0.1) -> Dict[str, float]:
        """
        Calculate pause statistics.
        
        Args:
            y: Audio time series
            energy_threshold: Threshold for voice activity
            min_pause_duration: Minimum pause duration (seconds)
            
        Returns:
            Dictionary with pause statistics
        """
        energy = self.extract_energy(y)
        frame_duration = self.hop_length / self.sample_rate
        
        # Voice activity detection
        voice_frames = energy > energy_threshold
        
        # Find pause segments
        pause_segments = []
        in_pause = False
        pause_start = 0
        
        for i, is_voice in enumerate(voice_frames):
            if not is_voice and not in_pause:
                pause_start = i
                in_pause = True
            elif is_voice and in_pause:
                pause_duration = (i - pause_start) * frame_duration
                if pause_duration >= min_pause_duration:
                    pause_segments.append(pause_duration)
                in_pause = False
        
        # Handle pause at end
        if in_pause:
            pause_duration = (len(voice_frames) - pause_start) * frame_duration
            if pause_duration >= min_pause_duration:
                pause_segments.append(pause_duration)
        
        if pause_segments:
            return {
                'num_pauses': len(pause_segments),
                'avg_pause_duration': float(np.mean(pause_segments)),
                'total_pause_time': float(np.sum(pause_segments)),
                'pause_rate': len(pause_segments) / (len(y) / self.sample_rate) if len(y) > 0 else 0.0
            }
        else:
            return {
                'num_pauses': 0,
                'avg_pause_duration': 0.0,
                'total_pause_time': 0.0,
                'pause_rate': 0.0
            }
    
    def extract_spectral_features(self, y: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral features.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with spectral features
        """
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y, hop_length=self.hop_length)[0]
        
        return {
            'spectral_centroid_mean': float(np.mean(spectral_centroids)),
            'spectral_centroid_std': float(np.std(spectral_centroids)),
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_rolloff_std': float(np.std(spectral_rolloff)),
            'zcr_mean': float(np.mean(zcr)),
            'zcr_std': float(np.std(zcr))
        }
    
    def extract_features(self, audio_path: Path) -> Dict[str, any]:
        """
        Extract all features from audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with all extracted features
        """
        # Load audio
        y, sr = librosa.load(str(audio_path), sr=self.sample_rate)
        
        if len(y) == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")
        
        # Extract features
        mfccs = self.extract_mfccs(y)
        pitch = self.extract_pitch(y)
        energy = self.extract_energy(y)
        
        # Calculate statistics
        mfcc_stats = {
            'mfcc_mean': np.mean(mfccs, axis=1).tolist(),
            'mfcc_std': np.std(mfccs, axis=1).tolist(),
            'mfcc_max': np.max(mfccs, axis=1).tolist(),
            'mfcc_min': np.min(mfccs, axis=1).tolist()
        }
        
        pitch_stats = {
            'pitch_mean': float(np.mean(pitch[pitch > 0])) if np.any(pitch > 0) else 0.0,
            'pitch_std': float(np.std(pitch[pitch > 0])) if np.any(pitch > 0) else 0.0,
            'pitch_max': float(np.max(pitch)) if len(pitch) > 0 else 0.0,
            'pitch_min': float(np.min(pitch[pitch > 0])) if np.any(pitch > 0) else 0.0,
            'pitch_range': float(np.max(pitch) - np.min(pitch[pitch > 0])) if np.any(pitch > 0) else 0.0
        }
        
        energy_stats = {
            'energy_mean': float(np.mean(energy)),
            'energy_std': float(np.std(energy)),
            'energy_max': float(np.max(energy)),
            'energy_min': float(np.min(energy))
        }
        
        # Speech rate and pauses
        speech_rate = self.calculate_speech_rate(y)
        pause_stats = self.calculate_pause_statistics(y)
        
        # Spectral features
        spectral_features = self.extract_spectral_features(y)
        
        # Combine all features into single vector
        # Flatten to 1D array
        feature_vector = np.concatenate([
            np.array(mfcc_stats['mfcc_mean']),
            np.array(mfcc_stats['mfcc_std']),
            np.array([pitch_stats['pitch_mean'], pitch_stats['pitch_std'],
                     pitch_stats['pitch_max'], pitch_stats['pitch_min'],
                     pitch_stats['pitch_range']]),
            np.array([energy_stats['energy_mean'], energy_stats['energy_std'],
                     energy_stats['energy_max'], energy_stats['energy_min']]),
            np.array([speech_rate]),
            np.array([pause_stats['num_pauses'], pause_stats['avg_pause_duration'],
                     pause_stats['total_pause_time'], pause_stats['pause_rate']]),
            np.array([spectral_features['spectral_centroid_mean'],
                     spectral_features['spectral_centroid_std'],
                     spectral_features['spectral_rolloff_mean'],
                     spectral_features['spectral_rolloff_std'],
                     spectral_features['zcr_mean'], spectral_features['zcr_std']])
        ])
        
        return {
            'features': feature_vector.tolist(),
            'duration': len(y) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'detailed_stats': {
                'mfcc': mfcc_stats,
                'pitch': pitch_stats,
                'energy': energy_stats,
                'speech_rate': speech_rate,
                'pauses': pause_stats,
                'spectral': spectral_features
            }
        }
    
    def extract_batch(self, audio_dir: Path,
                     output_file: Optional[Path] = None) -> Dict[str, Dict]:
        """
        Extract features from multiple audio files.
        
        Args:
            audio_dir: Directory containing audio files
            output_file: Optional JSON file to save features
            
        Returns:
            Dictionary mapping user_id to features
        """
        audio_files = list(audio_dir.glob("*.wav")) + \
                     list(audio_dir.glob("*.mp3"))
        
        all_features = {}
        
        for audio_path in audio_files:
            user_id = audio_path.stem
            try:
                features = self.extract_features(audio_path)
                all_features[user_id] = features
                print(f"Extracted features from {user_id}")
            except Exception as e:
                print(f"Error processing {user_id}: {str(e)}")
        
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(all_features, f, indent=2)
        
        return all_features
