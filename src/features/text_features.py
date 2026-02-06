"""Text feature extraction using sentence transformers."""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import Dict, List, Optional
import json


class TextFeatureExtractor:
    """
    Extract text features using pretrained sentence transformers.
    
    Uses sentence-transformers/all-MiniLM-L6-v2 for generating
    embeddings from questionnaire responses.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 max_length: int = 512):
        """
        Initialize text feature extractor.
        
        Args:
            model_name: Name of sentence transformer model
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.max_length = max_length
        print(f"Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully")
    
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Extract embeddings from list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of embeddings (n_texts, embedding_dim)
        """
        # Handle empty or None texts
        texts = [str(text) if text and not pd.isna(text) else "" for text in texts]
        
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        
        return embeddings
    
    def extract_features_from_responses(self, df: pd.DataFrame,
                                       question_columns: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Extract features from questionnaire responses.
        
        Args:
            df: DataFrame with text responses
            question_columns: List of column names containing questions.
                            If None, auto-detect (exclude user_id and label)
        
        Returns:
            Dictionary mapping user_id to embedding vector
        """
        if question_columns is None:
            exclude_cols = ['user_id', 'label']
            question_columns = [col for col in df.columns 
                              if col not in exclude_cols]
        
        if not question_columns:
            raise ValueError("No question columns found in DataFrame")
        
        # Combine all responses per user
        user_embeddings = {}
        
        for _, row in df.iterrows():
            user_id = str(row['user_id'])
            
            # Combine all question responses into single text
            responses = []
            for col in question_columns:
                if col in row and pd.notna(row[col]):
                    responses.append(str(row[col]))
            
            combined_text = " ".join(responses)
            
            # Extract embedding
            embedding = self.extract_embeddings([combined_text])[0]
            user_embeddings[user_id] = embedding
        
        return user_embeddings
    
    def extract_features(self, text_file: Path,
                        question_columns: Optional[List[str]] = None) -> Dict[str, Dict]:
        """
        Extract features from text responses file.
        
        Args:
            text_file: Path to CSV file with responses
            question_columns: Optional list of question column names
        
        Returns:
            Dictionary mapping user_id to features
        """
        df = pd.read_csv(text_file)
        
        # Extract embeddings
        user_embeddings = self.extract_features_from_responses(df, question_columns)
        
        # Format output
        features = {}
        for user_id, embedding in user_embeddings.items():
            features[user_id] = {
                'features': embedding.tolist(),
                'embedding_dim': len(embedding)
            }
        
        return features
    
    def extract_batch(self, text_file: Path,
                     output_file: Optional[Path] = None) -> Dict[str, Dict]:
        """
        Extract features from text responses and save.
        
        Args:
            text_file: Path to CSV file with responses
            output_file: Optional JSON file to save features
        
        Returns:
            Dictionary mapping user_id to features
        """
        features = self.extract_features(text_file)
        
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(features, f, indent=2)
        
        return features
