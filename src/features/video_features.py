"""Video feature extraction using MediaPipe Face Mesh."""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json


class VideoFeatureExtractor:
    """
    Extract facial and behavioral features from video using MediaPipe.
    
    Features extracted:
    - Facial landmarks (468 points)
    - Blink rate (eye aspect ratio)
    - Head pose (pitch, yaw, roll)
    - Expression intensity (smile/frown)
    - Temporal aggregations (mean, std, min, max)
    """
    
    def __init__(self, fps: int = 30, 
                 face_mesh_confidence: float = 0.5,
                 min_detection_confidence: float = 0.5,
                 temporal_window: int = 30):
        """
        Initialize video feature extractor.
        
        Args:
            fps: Frames per second for processing
            face_mesh_confidence: MediaPipe face mesh confidence threshold
            min_detection_confidence: Minimum detection confidence
            temporal_window: Number of frames for temporal aggregation
        """
        self.fps = fps
        self.temporal_window = temporal_window
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=face_mesh_confidence
        )
        
        # Landmark indices for key facial features
        self.LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.MOUTH_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        self.NOSE_TIP = 4
        self.FACE_OUTLINE = [10, 151, 9, 175, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127]
    
    def extract_landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract facial landmarks from a single frame.
        
        Args:
            frame: BGR image frame
            
        Returns:
            Array of landmark coordinates (x, y, z) or None if no face detected
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Get first face
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        landmarks = np.array([
            [lm.x * w, lm.y * h, lm.z * w] 
            for lm in face_landmarks.landmark
        ])
        
        return landmarks
    
    def calculate_eye_aspect_ratio(self, landmarks: np.ndarray, 
                                  eye_indices: List[int]) -> float:
        """
        Calculate Eye Aspect Ratio (EAR) for blink detection.
        
        Args:
            landmarks: Facial landmarks
            eye_indices: Indices of eye landmarks
            
        Returns:
            Eye aspect ratio
        """
        eye_points = landmarks[eye_indices]
        
        # Calculate vertical distances
        vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
        vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
        
        # Calculate horizontal distance
        horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
        
        # EAR formula
        if horizontal == 0:
            return 0.0
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def calculate_head_pose(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Estimate head pose (pitch, yaw, roll) from landmarks.
        
        Args:
            landmarks: Facial landmarks
            
        Returns:
            Dictionary with pitch, yaw, roll angles
        """
        # Use key points for pose estimation
        nose_tip = landmarks[self.NOSE_TIP]
        face_center = landmarks[10]  # Forehead center
        chin = landmarks[152]
        left_cheek = landmarks[234]
        right_cheek = landmarks[454]
        
        # Calculate pitch (vertical rotation)
        pitch_vector = nose_tip - face_center
        pitch = np.arctan2(pitch_vector[1], pitch_vector[2]) * 180 / np.pi
        
        # Calculate yaw (horizontal rotation)
        yaw_vector = nose_tip - (left_cheek + right_cheek) / 2
        yaw = np.arctan2(yaw_vector[0], yaw_vector[2]) * 180 / np.pi
        
        # Calculate roll (tilt)
        roll_vector = right_cheek - left_cheek
        roll = np.arctan2(roll_vector[1], roll_vector[0]) * 180 / np.pi
        
        return {
            'pitch': float(pitch),
            'yaw': float(yaw),
            'roll': float(roll)
        }
    
    def calculate_mouth_opening(self, landmarks: np.ndarray) -> float:
        """
        Calculate mouth opening ratio.
        
        Args:
            landmarks: Facial landmarks
            
        Returns:
            Mouth opening ratio
        """
        mouth_points = landmarks[self.MOUTH_INDICES]
        
        # Vertical distance (mouth opening)
        vertical = np.linalg.norm(mouth_points[2] - mouth_points[10])
        
        # Horizontal distance (mouth width)
        horizontal = np.linalg.norm(mouth_points[0] - mouth_points[6])
        
        if horizontal == 0:
            return 0.0
        
        return float(vertical / horizontal)
    
    def extract_frame_features(self, frame: np.ndarray) -> Optional[Dict[str, float]]:
        """
        Extract all features from a single frame.
        
        Args:
            frame: BGR image frame
            
        Returns:
            Dictionary of features or None if no face detected
        """
        landmarks = self.extract_landmarks(frame)
        if landmarks is None:
            return None
        
        # Eye aspect ratios
        left_ear = self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE_INDICES)
        right_ear = self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE_INDICES)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Head pose
        pose = self.calculate_head_pose(landmarks)
        
        # Mouth opening (smile/frown indicator)
        mouth_opening = self.calculate_mouth_opening(landmarks)
        
        # Facial symmetry (left vs right)
        left_face = landmarks[:234].mean(axis=0)
        right_face = landmarks[234:].mean(axis=0)
        symmetry = 1.0 - np.linalg.norm(left_face - right_face) / 100.0
        
        features = {
            'left_ear': float(left_ear),
            'right_ear': float(right_ear),
            'avg_ear': float(avg_ear),
            'pitch': pose['pitch'],
            'yaw': pose['yaw'],
            'roll': pose['roll'],
            'mouth_opening': float(mouth_opening),
            'facial_symmetry': float(symmetry)
        }
        
        return features
    
    def aggregate_temporal_features(self, frame_features: List[Dict[str, float]]) -> np.ndarray:
        """
        Aggregate temporal features into fixed-length vector.
        
        Args:
            frame_features: List of feature dictionaries per frame
            
        Returns:
            Aggregated feature vector
        """
        if not frame_features:
            # Return zero vector if no features
            return np.zeros(36)  # 9 features * 4 statistics
        
        # Convert to array
        feature_array = np.array([[f[k] for k in sorted(frame_features[0].keys())] 
                                  for f in frame_features])
        
        # Calculate statistics: mean, std, min, max
        mean_features = np.mean(feature_array, axis=0)
        std_features = np.std(feature_array, axis=0)
        min_features = np.min(feature_array, axis=0)
        max_features = np.max(feature_array, axis=0)
        
        # Calculate blink rate (frames with EAR < threshold)
        ear_values = feature_array[:, 2]  # avg_ear column
        blink_threshold = 0.25
        blink_rate = np.mean(ear_values < blink_threshold)
        
        # Concatenate all features
        aggregated = np.concatenate([
            mean_features,
            std_features,
            min_features,
            max_features
        ])
        
        # Add blink rate
        aggregated = np.append(aggregated, blink_rate)
        
        return aggregated
    
    def extract_features(self, video_path: Path) -> Dict[str, any]:
        """
        Extract features from entire video.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with features and metadata
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        frame_features = []
        frame_count = 0
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        
        # Process every Nth frame based on desired FPS
        frame_skip = max(1, int(fps_video / self.fps))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                features = self.extract_frame_features(frame)
                if features:
                    frame_features.append(features)
            
            frame_count += 1
        
        cap.release()
        
        if not frame_features:
            raise ValueError(f"No face detected in video: {video_path}")
        
        # Aggregate temporal features
        feature_vector = self.aggregate_temporal_features(frame_features)
        
        return {
            'features': feature_vector.tolist(),
            'num_frames_processed': len(frame_features),
            'video_fps': float(fps_video),
            'total_frames': frame_count
        }
    
    def extract_batch(self, video_dir: Path, 
                     output_file: Optional[Path] = None) -> Dict[str, Dict]:
        """
        Extract features from multiple videos.
        
        Args:
            video_dir: Directory containing video files
            output_file: Optional JSON file to save features
            
        Returns:
            Dictionary mapping user_id to features
        """
        video_files = list(video_dir.glob("*.mp4")) + \
                     list(video_dir.glob("*.avi")) + \
                     list(video_dir.glob("*.mov"))
        
        all_features = {}
        
        for video_path in video_files:
            user_id = video_path.stem
            try:
                features = self.extract_features(video_path)
                all_features[user_id] = features
                print(f"Extracted features from {user_id}")
            except Exception as e:
                print(f"Error processing {user_id}: {str(e)}")
        
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(all_features, f, indent=2)
        
        return all_features
