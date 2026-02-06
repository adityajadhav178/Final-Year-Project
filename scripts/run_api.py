"""Convenience script to run the inference API."""

import subprocess
import sys
from pathlib import Path


def main():
    """Run the API server."""
    import argparse
    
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
    
    # Run the API module
    cmd = [
        sys.executable, "-m", "src.inference.api",
        "--config", args.config,
        "--model_dir", args.model_dir,
        "--host", args.host,
        "--port", str(args.port)
    ]
    
    subprocess.run(cmd)


if __name__ == "__main__":
    main()
