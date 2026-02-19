"""
Command Line Interface for SmartCut.

Provides commands for running each stage of the pipeline and managing the workflow.
"""

import argparse
import os
import sys
import logging
from pathlib import Path
from typing import Optional

from smartcut import __version__
from smartcut.core.config import Config
from smartcut.core.pipeline import Pipeline
from smartcut.stages.stage_init import run_init
from smartcut.stages.stage_export import run_export
from smartcut.stages.stage_cluster import run_cluster
from smartcut.stages.stage_pipeline import run_pipeline
from smartcut.stages.stage_download_models import run_download_models


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Setup logging configuration."""
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
    )
    
    return logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog='smartcut',
        description='SmartCut - Video Person Tracking and Clipping Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Run stage 1 (shot segmentation)
  smartcut stage1 -i movie.mp4 -o shots.json
  
  # Run stage 2 (person discovery)
  smartcut stage2 -i movie.mp4 --shots shots.json -o ./stage2
  
  # Run stage 3 (segment tracking) in full mode
  # Run stage 3 with cluster ID (requires stage2 dir in config)
  smartcut stage3 -i movie.mp4 --target-cluster c001 -o segments.json
  
  # Run stage 3 with explicit clusters.json path
  smartcut stage3 -i movie.mp4 --target-cluster ./stage2/clusters.json:c001 -o segments.json
  
  # Run stage 3 with folder
  smartcut stage3 -i movie.mp4 --target-folder ./my_faces -o segments.json
  
  # Run stage 3 in quick mode
  smartcut stage3 -i movie.mp4 --target-cluster c001 -o segments.json --mode quick
  
  # Run full pipeline
  smartcut pipeline -i movie.mp4 -o ./output --target c001
  
  # Run full pipeline without target (will skip stage3)
  smartcut pipeline -i movie.mp4 -o ./output
        '''
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version=f'SmartCut {__version__}'
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Init: Initialize project
    init_parser = subparsers.add_parser(
        'init',
        help='Initialize a new SmartCut project'
    )
    init_parser.add_argument(
        '--input', '-i',
        required=False,
        default=None,
        help='Input video file path (optional)'
    )
    init_parser.add_argument(
        '--preset', '-p',
        choices=['lightweight', 'accurate'],
        default='lightweight',
        help='Configuration preset (default: lightweight)'
    )
    init_parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='Use custom config file (overrides --preset)'
    )
    init_parser.add_argument(
        '--cache',
        type=str,
        default=None,
        choices=['true', 'false'],
        help='Enable or disable frame caching (true/false)'
    )
    init_parser.add_argument(
        '--stage1-model',
        type=str,
        default=None,
        choices=['transnetv2', 'pyscenedetect', 'simple'],
        help='Stage 1 shot segmentation model'
    )
    init_parser.add_argument(
        '--stage2-face-model',
        type=str,
        default=None,
        choices=['retinaface', 'dlib_hog', 'mtcnn', 'yunet', 'yolov8_face'],
        help='Stage 2 face detection model'
    )
    init_parser.add_argument(
        '--stage2-feature-model',
        type=str,
        default=None,
        choices=['lbph', 'mobilefacenet', 'arcface', 'facenet'],
        help='Stage 2 feature extraction model'
    )
    init_parser.add_argument(
        '--stage3-threshold',
        type=float,
        default=None,
        help='Stage 3 matching threshold (0-1)'
    )
    
    # Stage 1: Shot Segmentation
    stage1_parser = subparsers.add_parser(
        'stage1',
        help='Stage 1: Shot segmentation - detect shot boundaries'
    )
    stage1_parser.add_argument(
        '--input', '-i',
        required=False,
        default=None,
        help='Input video file path (optional if in config)'
    )
    stage1_parser.add_argument(
        '--output', '-o',
        required=False,
        default=None,
        help='Output JSON file path (default: stage1/shots.json)'
    )
    stage1_parser.add_argument(
        '--model', '-m',
        choices=['transnetv2', 'pyscenedetect', 'simple'],
        default=None,
        help='Shot segmentation model (default: from config)'
    )
    stage1_parser.add_argument(
        '--threshold',
        type=float,
        default=None,
        help='Shot boundary detection threshold (default: from config)'
    )
    stage1_parser.add_argument(
        '--max-shot-length',
        type=int,
        default=None,
        help='Maximum shot length in seconds (default: from config)'
    )
    stage1_parser.add_argument(
        '--force', '-f',
        action='store_true',
        help='Force overwrite existing shots.json instead of skipping'
    )
    
    # Stage 2: Person Discovery
    stage2_parser = subparsers.add_parser(
        'stage2',
        help='Stage 2: Person discovery - detect and cluster faces'
    )
    stage2_parser.add_argument(
        '--input', '-i',
        required=False,
        default=None,
        help='Input video file path (optional if project.json exists)'
    )
    stage2_parser.add_argument(
        '--shots',
        required=False,
        default=None,
        help='Path to shots.json from stage 1 (default: stage1/shots.json)'
    )
    stage2_parser.add_argument(
        '--output-dir', '-o',
        required=False,
        default=None,
        help='Output directory for faces and clusters (default: stage2)'
    )
    stage2_parser.add_argument(
        '--detection-model',
        choices=['retinaface', 'dlib_hog', 'mtcnn', 'yunet', 'yolov8_face'],
        default=None,
        help='Face detection model (default: from config)'
    )
    stage2_parser.add_argument(
        '--detection-threshold',
        type=float,
        default=None,
        help='Face detection confidence threshold (default: from config)'
    )
    stage2_parser.add_argument(
        '--extraction-model',
        choices=['arcface', 'mobilefacenet', 'facenet'],
        default=None,
        help='Feature extraction model (default: from config)'
    )
    stage2_parser.add_argument(
        '--sample-rate',
        type=int,
        default=None,
        help='Number of frames to sample per shot (default: from config)'
    )
    stage2_parser.add_argument(
        '--cluster-threshold',
        type=float,
        default=None,
        help='Clustering threshold (default: from config)'
    )
    stage2_parser.add_argument(
        '--skip-detection',
        action='store_true',
        help='Skip face detection, use cached features.json (default: False)'
    )
    stage2_parser.add_argument(
        '--force-detection',
        action='store_true',
        help='Force re-detect faces even if cached data exists (default: False)'
    )
    
    # Stage 3: Segment Tracking
    stage3_parser = subparsers.add_parser(
        'stage3',
        help='Stage 3: Segment tracking - find target person segments'
    )
    stage3_parser.add_argument(
        '--input', '-i',
        required=False,
        default=None,
        help='Input video file path (optional if project.json exists)'
    )
    stage3_parser.add_argument(
        '--target-cluster',
        type=str,
        default=None,
        help='Target cluster ID(s): single (c184) or comma-separated (c184,c200)'
    )
    stage3_parser.add_argument(
        '--target-folder',
        type=str,
        default=None,
        help='Folder containing face images to use as template'
    )
    stage3_parser.add_argument(
        '--shots',
        required=False,
        default=None,
        help='Path to shots.json from stage 1 (enables shot-by-shot processing)'
    )
    stage3_parser.add_argument(
        '--output', '-o',
        required=False,
        default=None,
        help='Output JSON file path (default: stage3/segments.json)'
    )
    stage3_parser.add_argument(
        '--mode',
        choices=['full', 'quick'],
        default='full',
        help='Tracking mode: full (accurate) or quick (fast) (default: full)'
    )
    stage3_parser.add_argument(
        '--similarity-threshold',
        type=float,
        default=None,
        help='Face matching similarity threshold (default: from config)'
    )
    stage3_parser.add_argument(
        '--min-duration',
        type=float,
        default=None,
        help='Minimum segment duration in seconds (default: from config)'
    )
    stage3_parser.add_argument(
        '--workers', '-w',
        type=int,
        default=None,
        help='Number of parallel workers for shot-by-shot processing (default: auto, 0 for sequential)'
    )
    stage3_parser.add_argument(
        '--feature-model',
        type=str,
        default='lbph',
        choices=['lbph', 'mobilefacenet'],
        help='Feature extraction model for face matching (default: lbph)'
    )
    stage3_parser.add_argument(
        '--force', '-f',
        action='store_true',
        help='Force overwrite existing segments.json instead of resuming'
    )
    stage3_parser.add_argument(
        '--matches-cache',
        type=str,
        default=None,
        help='Path to save/load frame-level match cache for fast threshold changes'
    )
    
    # Cluster: Manage clusters (list, export faces)
    cluster_parser = subparsers.add_parser(
        'cluster',
        help='Cluster management - list or export cluster faces'
    )
    cluster_parser.add_argument(
        '--input-dir', '-i',
        required=False,
        default=None,
        help='Input directory containing clusters.json and faces/ (default: stage2)'
    )
    cluster_parser.add_argument(
        '--list',
        action='store_true',
        help='List all clusters with face counts'
    )
    cluster_parser.add_argument(
        '--export',
        type=str,
        default=None,
        metavar='CLUSTER_ID',
        help='Export specific cluster by ID (e.g., c001)'
    )
    cluster_parser.add_argument(
        '--top',
        type=int,
        default=0,
        help='Export top N clusters by face count'
    )
    cluster_parser.add_argument(
        '--output-dir', '-o',
        default=None,
        help='Output directory (default: <input-dir>/topN)'
    )
    
    # Full Pipeline
    pipeline_parser = subparsers.add_parser(
        'pipeline',
        help='Run full pipeline (all stages)'
    )
    pipeline_parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input video file path'
    )
    pipeline_parser.add_argument(
        '--output-dir', '-o',
        required=True,
        help='Output directory'
    )
    pipeline_parser.add_argument(
        '--target',
        help='Target person cluster ID (for stage 3)'
    )
    pipeline_parser.add_argument(
        '--skip-stage1',
        action='store_true',
        help='Skip stage 1 (use existing shots.json)'
    )
    pipeline_parser.add_argument(
        '--skip-stage2',
        action='store_true',
        help='Skip stage 2 (use existing clusters.json)'
    )
    
    # Export Video
    export_parser = subparsers.add_parser(
        'export',
        help='Export segments to video file'
    )
    export_parser.add_argument(
        '--input', '-i',
        required=False,
        default=None,
        help='Input video file path (optional if project.json exists)'
    )
    export_parser.add_argument(
        '--segments',
        required=False,
        default='stage3/segments.json',
        help='Path to segments.json from stage 3 (default: stage3/segments.json)'
    )
    export_parser.add_argument(
        '--output', '-o',
        required=False,
        default=None,
        help='Output video file path (default: same directory as segments.json)'
    )
    export_parser.add_argument(
        '--split',
        action='store_true',
        help='Export each segment as separate video files instead of merging'
    )
    export_parser.add_argument(
        '--quality',
        choices=['low', 'medium', 'high'],
        default='high',
        help='Output video quality (default: high)'
    )
    
    # Download Models
    download_parser = subparsers.add_parser(
        'download-models',
        help='Pre-download required models'
    )
    download_parser.add_argument(
        '--output', '-o',
        default='./models',
        help='Output directory for models (default: ./models)'
    )
    download_parser.add_argument(
        '--models',
        nargs='+',
        choices=['all', 'retinaface', 'arcface', 'transnetv2'],
        default=['all'],
        help='Models to download (default: all)'
    )
    
    return parser


def cmd_stage1(args: argparse.Namespace, config: Config, logger: logging.Logger) -> int:
    """Execute stage 1 command."""
    from smartcut.stages.stage1_shot_segmentation import Stage1ShotSegmentation
    from smartcut.utils.file_utils import safe_write_json
    import shutil
    from pathlib import Path
    
    project_dir = Path.cwd()
    config_file = project_dir / "config.yaml"
    
    # Check if config exists, if not create it
    if not config_file.exists():
        try:
            import smartcut
            source_config = Path(smartcut.__file__).parent.parent / "config" / "config_lightweight.yaml"
            if source_config.exists():
                shutil.copy2(source_config, config_file)
                logger.info(f"Created config: {config_file}")
        except Exception as e:
            logger.warning(f"Could not create config file: {e}")
    
    # Try to get input video from config first
    input_video = None
    try:
        if hasattr(config, 'project') and config.project:
            input_video = getattr(config.project, 'input_video', None)
    except:
        pass
    
    # Override with CLI argument if provided
    if args.input:
        input_video = args.input
    
    # Ask for input if not found
    if not input_video:
        logger.error("No input video specified. Use -i or run 'smartcut init' first.")
        return 1
    
    # Update config with input video if not already there
    if input_video and config_file.exists():
        try:
            import yaml
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f) or {}
            
            if 'project' not in config_data:
                config_data['project'] = {}
            
            if 'input_video' not in config_data.get('project', {}):
                config_data['project']['input_video'] = str(Path(input_video).resolve())
                with open(config_file, 'w', encoding='utf-8') as f:
                    yaml.dump(config_data, f, default_flow_style=False)
                logger.info(f"Added input video to config: {input_video}")
        except Exception as e:
            logger.warning(f"Could not update config: {e}")
    
    # Override config with CLI args (only if provided)
    if args.model:
        config.stage1.model_name = args.model
    if args.threshold is not None:
        config.stage1.threshold = args.threshold
    if args.max_shot_length is not None:
        config.stage1.max_shot_length = args.max_shot_length
    
    # Set default output if not provided
    output_path = args.output if args.output else "stage1/shots.json"
    
    stage = Stage1ShotSegmentation(config.stage1, logger, cache_config=config.cache)
    result = stage.run(input_video)
    
    if result.success:
        stage.save_output(result.data, output_path)
        logger.info(f"Saved shots to {output_path}")
        return 0
    else:
        logger.error(f"Stage 1 failed: {result.errors}")
        return 1


def cmd_stage2(args: argparse.Namespace, config: Config, logger: logging.Logger) -> int:
    """Execute stage 2 command."""
    from smartcut.stages.stage2_person_discovery import Stage2PersonDiscovery
    from smartcut.utils.file_utils import load_json
    
    # Try to get input video from config
    project_dir = Path.cwd()
    input_video = args.input
    
    try:
        if hasattr(config, 'project') and config.project:
            config_video = getattr(config.project, 'input_video', None)
            if input_video is None and config_video:
                input_video = config_video
                logger.info(f"Using input video from config: {input_video}")
    except:
        pass
    
    if input_video is None:
        logger.error("No input video specified. Use -i or run 'smartcut init' first.")
        return 1
    
    # Override config with CLI args (only if provided)
    if args.detection_model:
        config.stage2.face_detection.model = args.detection_model
    if args.detection_threshold is not None:
        config.stage2.face_detection.confidence_threshold = args.detection_threshold
    if args.extraction_model:
        config.stage2.feature_extraction.model = args.extraction_model
    if args.sample_rate is not None:
        config.stage2.clustering.sample_rate = args.sample_rate
    if args.cluster_threshold is not None:
        config.stage2.clustering.threshold = args.cluster_threshold
    
    # Save config changes if CLI args were provided
    config_changed = False
    if args.cluster_threshold is not None or args.sample_rate is not None or args.detection_model or args.detection_threshold is not None or args.extraction_model:
        config_changed = True
    
    # Set default paths if not provided
    shots_path = args.shots if args.shots else "stage1/shots.json"
    output_dir = args.output_dir if args.output_dir else "stage2"
    
    # Load shots data
    try:
        shots_data = load_json(shots_path)
    except FileNotFoundError:
        logger.error(f"Shots file not found: {shots_path}")
        return 1
    
    stage = Stage2PersonDiscovery(config.stage2, logger, cache_config=config.cache)
    # Determine whether to skip or force detection
    result = stage.run(
        input_video, 
        shots_data, 
        output_dir, 
        skip_detection=args.skip_detection,
        force_detection=args.force_detection
    )
    
    if result.success:
        logger.info(f"Saved clusters to {output_dir}/clusters.json")
        
        # Save config changes
        if config_changed:
            config_path = Path.cwd() / "config.yaml"
            config.save(str(config_path))
            logger.info(f"Updated config: {config_path}")
        
        return 0
    else:
        logger.error(f"Stage 2 failed: {result.errors}")
        return 1


def cmd_stage3(args: argparse.Namespace, config: Config, logger: logging.Logger) -> int:
    """Execute stage 3 command."""
    from smartcut.stages.stage3_segment_tracking import Stage3SegmentTracking
    from smartcut.utils.file_utils import load_json
    from pathlib import Path
    
    # Try to get input video from config
    project_dir = Path.cwd()
    input_video = args.input
    
    try:
        if hasattr(config, 'project') and config.project:
            config_video = getattr(config.project, 'input_video', None)
            if input_video is None and config_video:
                input_video = config_video
                logger.info(f"Using input video from config: {input_video}")
    except:
        pass
    
    if input_video is None:
        logger.error("No input video specified. Use -i or run stage1 first.")
        return 1
    
    # Validate target parameters
    # Priority: CLI args > config file
    target_cluster_id = None
    stage2_dir = None
    
    # Check if CLI specifies target cluster
    cli_specified = args.target_cluster is not None
    
    # Get target cluster from config if not specified in CLI
    if args.target_cluster is None:
        config_clusters = getattr(config.stage3, 'target_clusters', None)
        if config_clusters and len(config_clusters) > 0:
            args.target_cluster = ",".join(config_clusters) if isinstance(config_clusters, list) else config_clusters
            logger.info(f"Using target clusters from config: {args.target_cluster}")
    
    # Final validation
    if args.target_cluster is None and args.target_folder is None:
        logger.error("Please specify either --target-cluster or --target-folder")
        return 1
    
    if args.target_cluster is not None and args.target_folder is not None:
        logger.error("Cannot specify both --target-cluster and --target-folder")
        return 1
    
    # Parse target_cluster (format: "c184" or "c184,c200" or "path/to/clusters.json:c184")
    target_cluster_ids = []
    if args.target_cluster:
        cluster_arg = args.target_cluster
        
        # Check if it contains comma (multiple clusters)
        if ',' in cluster_arg:
            # Multiple clusters: "c184,c200"
            parts = [p.strip() for p in cluster_arg.split(',')]
            for part in parts:
                if ':' in part:
                    clusters_path_str, cluster_id = part.rsplit(':', 1)
                    clusters_path = Path(clusters_path_str)
                    if clusters_path.exists():
                        stage2_dir = str(clusters_path.parent)
                    else:
                        logger.error(f"Clusters file not found: {clusters_path}")
                        return 1
                    target_cluster_ids.append(cluster_id)
                else:
                    target_cluster_ids.append(part)
        else:
            # Single cluster
            if ':' in cluster_arg:
                clusters_path_str, cluster_id = cluster_arg.rsplit(':', 1)
                clusters_path = Path(clusters_path_str)
                if clusters_path.exists():
                    stage2_dir = str(clusters_path.parent)
                else:
                    logger.error(f"Clusters file not found: {clusters_path}")
                    return 1
                target_cluster_ids.append(cluster_id)
            else:
                target_cluster_ids.append(cluster_arg)
                if not config.stage2.output_dir:
                    config.stage2.output_dir = "./stage2"
                stage2_dir = config.stage2.output_dir
        
        logger.info(f"Target clusters: {target_cluster_ids}")
    
    # Set default output path if not specified
    if args.output is None:
        args.output = "stage3/segments.json"
        logger.info(f"Using default output path: {args.output}")
    
    # Set default matches cache path if not specified
    if args.matches_cache is None:
        args.matches_cache = "stage3/matches_cache.json"
    
    # Set default shots file if not specified
    # Only auto-load shots file for full mode (quick mode uses cluster-based)
    if args.shots is None and args.mode != 'quick':
        default_shots = "stage1/shots.json"
        if Path(default_shots).exists():
            args.shots = default_shots
            logger.info(f"Using default shots file: {args.shots}")
    
    # Check for existing output file - auto overwrite when using cache
    # (only prompt when force mode which means recompute from video)
    if args.mode != 'quick' and os.path.exists(args.output) and args.force:
        logger.info(f"Force mode: will overwrite existing {args.output}")
    
    # Override config with CLI args (only if provided)
    if args.similarity_threshold is not None:
        config.stage3.matching.threshold = args.similarity_threshold
    if args.min_duration is not None:
        config.stage3.filtering.min_duration = args.min_duration
    
    stage = Stage3SegmentTracking(config.stage3, logger, cache_config=config.cache)
    result = stage.run(
        input_video,
        target_cluster_ids=target_cluster_ids if target_cluster_ids else None,
        target_folder=args.target_folder,
        stage2_output_dir=stage2_dir,
        shots_file=args.shots,
        mode=args.mode,
        output_path=args.output,
        num_workers=args.workers,
        feature_model=args.feature_model,
        force=args.force,
        matches_cache_path=args.matches_cache,
    )
    
    if result.success:
        stage.save_output(result.data, args.output)
        logger.info(f"Saved segments to {args.output}")
        
        # Save target cluster to config if specified via CLI
        if cli_specified and args.target_cluster:
            clusters_list = [c.strip() for c in args.target_cluster.split(',')]
            config.stage3.target_clusters = clusters_list
            config_path = Path.cwd() / "config.yaml"
            config.save(str(config_path))
            logger.info(f"Saved target clusters to config: {clusters_list}")
        
        # Print summary
        data = result.data
        logger.info(f"Found {data['total_segments']} segments, "
                   f"total duration: {data['total_duration']:.1f}s")
        return 0
    else:
        logger.error(f"Stage 3 failed: {result.errors}")
        return 1


def main(args: Optional[list] = None) -> int:
    """Main entry point."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)
    
    if not parsed_args.command:
        parser.print_help()
        return 1
    
    # Load configuration
    config = Config()
    
    # Setup logging first (needed for config loading messages)
    log_level = "DEBUG" if parsed_args.verbose else config.logging.level
    logger = setup_logging(log_level, config.logging.file)
    
    logger.debug(f"SmartCut v{__version__}")
    logger.debug(f"Command: {parsed_args.command}")
    
    # Auto-discover config from current directory or use defaults
    try:
        config = Config.load()
        logger.debug(f"Loaded config from discovered config file")
    except FileNotFoundError:
        logger.debug("No config file found, using defaults")
    
    # Update log level from loaded config
    log_level = "DEBUG" if parsed_args.verbose else config.logging.level
    logger = setup_logging(log_level, config.logging.file)
    
    # Execute command
    try:
        if parsed_args.command == 'init':
            return run_init(parsed_args, logger)
        elif parsed_args.command == 'stage1':
            return cmd_stage1(parsed_args, config, logger)
        elif parsed_args.command == 'stage2':
            return cmd_stage2(parsed_args, config, logger)
        elif parsed_args.command == 'stage3':
            return cmd_stage3(parsed_args, config, logger)
        elif parsed_args.command == 'pipeline':
            return run_pipeline(parsed_args, config, logger)
        elif parsed_args.command == 'export':
            return run_export(parsed_args, config, logger)
        elif parsed_args.command == 'cluster':
            return run_cluster(parsed_args, config, logger)
        elif parsed_args.command == 'download-models':
            return run_download_models(parsed_args, config, logger)
        else:
            parser.print_help()
            return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 130
    except Exception as e:
        logger.exception("Unexpected error")
        return 1


if __name__ == '__main__':
    sys.exit(main())
