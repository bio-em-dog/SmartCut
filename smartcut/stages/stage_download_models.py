"""
Stage: Download Models

Downloads AI models for SmartCut.
"""

import logging
import urllib.request
from pathlib import Path
import argparse
from typing import Any


def run_download_models(args: argparse.Namespace, config: Any, logger: logging.Logger) -> int:
    """
    Execute download models command.
    
    Args:
        args: Parsed command-line arguments
        config: Configuration object
        logger: Logger instance
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading models to: {output_dir}")
    
    models_to_download = args.models
    if 'all' in models_to_download:
        models_to_download = ['retinaface', 'arcface', 'transnetv2']
    
    success_count = 0
    
    for model_name in models_to_download:
        logger.info(f"Downloading {model_name}...")
        try:
            if model_name == 'retinaface':
                _download_retinaface(output_dir, logger)
            elif model_name == 'arcface':
                _download_arcface(output_dir, logger)
            elif model_name == 'transnetv2':
                _download_transnetv2(output_dir, logger)
            success_count += 1
        except Exception as e:
            logger.error(f"Failed to download {model_name}: {e}")
    
    logger.info(f"Downloaded {success_count}/{len(models_to_download)} models")
    logger.info(f"Models saved to: {output_dir.absolute()}")
    logger.info("You can set the model path in config.yaml or use environment variable:")
    logger.info(f"  export INSIGHTFACE_HOME=\"{output_dir.absolute()}\"")
    
    return 0 if success_count == len(models_to_download) else 1


def _download_retinaface(output_dir: Path, logger: logging.Logger):
    """Download RetinaFace model using insightface."""
    try:
        import insightface
        import os
        
        os.environ['INSIGHTFACE_HOME'] = str(output_dir)
        
        app = insightface.app.FaceAnalysis(name='buffalo_l', root=str(output_dir))
        app.prepare(ctx_id=-1)
        
        logger.info("RetinaFace model downloaded successfully")
    except ImportError:
        logger.error("insightface not installed. Run: pip install insightface")
        raise


def _download_arcface(output_dir: Path, logger: logging.Logger):
    """Download ArcFace model using insightface."""
    logger.info("ArcFace is included in buffalo_l package, already downloaded with RetinaFace")


def _download_transnetv2(output_dir: Path, logger: logging.Logger):
    """Download TransNet V2 model."""
    model_url = "https://huggingface.co/Thouph/TransNetV2/resolve/main/transnetv2-pytorch-weights.pth"
    model_path = output_dir / "transnetv2.pth"
    
    if model_path.exists():
        logger.info("TransNet V2 model already exists")
        return
    
    logger.info(f"Downloading TransNet V2 from {model_url}...")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        request = urllib.request.Request(model_url, headers=headers)
        
        with urllib.request.urlopen(request, timeout=300) as response:
            with open(model_path, 'wb') as f:
                f.write(response.read())
        
        logger.info(f"TransNet V2 saved to {model_path}")
    except Exception as e:
        logger.error(f"Failed to download: {e}")
        logger.info("Please manually download from: https://huggingface.co/Thouph/TransNetV2")
        logger.info("Or use: wget/curl to download")
        raise
