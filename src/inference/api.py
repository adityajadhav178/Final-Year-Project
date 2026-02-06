"""FastAPI backend for inference."""

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Optional, List
from pathlib import Path
import tempfile
import yaml
import argparse


# Load configuration
def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# Initialize FastAPI app
app = FastAPI(
    title="Multimodal Mental Health Risk Assessment API",
    description="Research-oriented API for mental health risk assessment using video, audio, and text modalities",
    version="1.0.0"
)


# Request/Response models
class TextResponses(BaseModel):
    """Text responses model."""
    responses: Dict[str, str]


class PredictionResponse(BaseModel):
    """Prediction response model."""
    probabilities: Dict[str, float]
    risk_score: float
    modality_predictions: Dict[str, Optional[Dict[str, float]]]
    disclaimer: str


# Global pipeline instance
pipeline = None


@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup."""
    global pipeline
    if pipeline is None:
        # This will be set by the main function
        pass


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Multimodal Mental Health Risk Assessment API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Submit video, audio, and/or text for prediction",
            "/health": "GET - Health check"
        },
        "disclaimer": "This system is experimental and not for clinical use."
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return {"status": "healthy", "pipeline_loaded": pipeline is not None}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    video: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    text_responses: Optional[str] = Form(None)
):
    """
    Predict mental health risk from multimodal inputs.
    
    Args:
        video: Optional video file (multipart/form-data)
        audio: Optional audio file (multipart/form-data)
        text_responses: Optional JSON string with text responses
    
    Returns:
        Prediction results with probabilities and risk score
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    if not video and not audio and not text_responses:
        raise HTTPException(
            status_code=400,
            detail="At least one modality (video, audio, or text) must be provided"
        )
    
    # Handle video
    video_path = None
    if video:
        # Save uploaded video to temporary file
        suffix = Path(video.filename).suffix if video.filename else '.mp4'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await video.read()
            tmp.write(content)
            video_path = Path(tmp.name)
    
    # Handle audio
    audio_path = None
    if audio:
        suffix = Path(audio.filename).suffix if audio.filename else '.wav'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await audio.read()
            tmp.write(content)
            audio_path = Path(tmp.name)
    
    # Handle text responses
    text_dict = None
    if text_responses:
        import json
        try:
            text_dict = json.loads(text_responses)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=400,
                detail="Invalid JSON format for text_responses"
            )
    
    try:
        # Run prediction
        result = pipeline.predict(
            video_path=video_path,
            audio_path=audio_path,
            text_responses=text_dict
        )
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    finally:
        # Clean up temporary files
        if video_path and video_path.exists():
            video_path.unlink()
        if audio_path and audio_path.exists():
            audio_path.unlink()


def main():
    """Main function to run the API server."""
    parser = argparse.ArgumentParser(description="Run inference API server")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to config file")
    parser.add_argument("--model_dir", type=str, required=True,
                       help="Directory containing trained models")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                       help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000,
                       help="Port to bind to")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(Path(args.config))
    
    # Initialize pipeline
    global pipeline
    from src.inference.pipeline import InferencePipeline
    pipeline = InferencePipeline(Path(args.model_dir), config)
    
    print(f"Pipeline loaded successfully")
    print(f"Starting API server on {args.host}:{args.port}")
    
    # Run server
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
