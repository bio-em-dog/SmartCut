"""
Stage: Video Export

Exports video segments to final output.
"""

import logging
from pathlib import Path
from typing import Any
import argparse

from smartcut.utils.file_utils import load_json
from smartcut.utils.video_utils import merge_segments_to_video, extract_segment


def run_export(args: argparse.Namespace, config: Any, logger: logging.Logger) -> int:
    """
    Export video segments to final output.
    
    Args:
        args: Parsed command-line arguments
        config: Configuration object
        logger: Logger instance
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    input_video = args.input
    if input_video is None:
        try:
            if hasattr(config, 'project') and config.project:
                config_video = getattr(config.project, 'input_video', None)
                if config_video:
                    input_video = config_video
                    logger.info(f"Using input video from config: {input_video}")
        except:
            pass
    
    if input_video is None:
        logger.error("No input video specified. Use -i or run 'smartcut init' first.")
        return 1
    
    if args.output is None:
        segments_path = Path(args.segments)
        args.output = str(segments_path.parent / "output.mp4")
        logger.info(f"Using default output path: {args.output}")
    
    try:
        segments_data = load_json(args.segments)
    except FileNotFoundError:
        logger.error(f"Segments file not found: {args.segments}")
        return 1
    
    segments = segments_data.get('segments', [])
    
    if not segments:
        logger.warning("No segments to export")
        return 0
    
    # Check if frame cache is available
    frames_dir = None
    if hasattr(config, 'cache') and config.cache:
        if getattr(config.cache, 'extract_frames', False):
            frames_dir = getattr(config.cache, 'frames_dir', 'frames/')
            frames_dir = Path(frames_dir)
            if not frames_dir.is_absolute():
                frames_dir = Path.cwd() / frames_dir
            if not frames_dir.exists():
                frames_dir = None
            else:
                logger.info(f"Using frame cache from: {frames_dir}")
    
    try:
        if args.split:
            output_dir = Path(args.output).parent / Path(args.output).stem
            output_dir.mkdir(parents=True, exist_ok=True)
            for i, seg in enumerate(segments):
                seg_output = output_dir / f"segment_{i+1:03d}.mp4"
                extract_segment(
                    video_path=input_video,
                    output_path=str(seg_output),
                    start_time=seg['start_time'],
                    end_time=seg['end_time'],
                    frames_dir=str(frames_dir) if frames_dir else None,
                )
                logger.info(f"Exported segment {i+1}/{len(segments)}: {seg_output}")
            logger.info(f"Exported {len(segments)} segments to {output_dir}")
        else:
            merge_segments_to_video(
                segments=segments,
                video_path=input_video,
                output_path=args.output,
                quality=args.quality,
                frames_dir=str(frames_dir) if frames_dir else None,
            )
            logger.info(f"Exported video to {args.output}")
        return 0
    except Exception as e:
        logger.error(f"Export failed: {e}")
        return 1
