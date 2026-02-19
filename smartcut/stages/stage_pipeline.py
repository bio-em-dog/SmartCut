"""
Stage: Pipeline

Runs the full pipeline (stage1 + stage2 + stage3).
"""

import logging
import argparse
from typing import Any

from smartcut.core.pipeline import Pipeline


def run_pipeline(args: argparse.Namespace, config: Any, logger: logging.Logger) -> int:
    """
    Execute full pipeline command.
    
    Args:
        args: Parsed command-line arguments
        config: Configuration object
        logger: Logger instance
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    pipeline = Pipeline(config, logger)
    
    results = pipeline.run_full_pipeline(
        video_path=args.input,
        output_dir=args.output_dir,
        target_person_id=args.target,
        skip_stage1=args.skip_stage1,
        skip_stage2=args.skip_stage2,
    )
    
    failed_stages = [name for name, result in results.items() if not result.success]
    
    if failed_stages:
        logger.error(f"Pipeline failed at stages: {failed_stages}")
        return 1
    
    logger.info("Pipeline completed successfully")
    return 0
