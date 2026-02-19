"""
Stage: Project Initialization

Initializes a new SmartCut project with configuration file.
"""

import shutil
import logging
from pathlib import Path
from typing import Optional, Any
from datetime import datetime
import argparse


def run_init(args: argparse.Namespace, logger: logging.Logger) -> int:
    """
    Initialize a new SmartCut project.
    
    Args:
        args: Parsed command-line arguments
        logger: Logger instance
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    project_dir = Path.cwd()
    config_file = project_dir / "config.yaml"
    source_config_name = ""
    
    if not config_file.exists():
        try:
            import smartcut
            config_preset = args.preset
            custom_config = args.config
            
            if custom_config:
                source_config = Path(custom_config)
                source_config_name = custom_config
                if not source_config.exists():
                    logger.error(f"Custom config file not found: {custom_config}")
                    return 1
            elif config_preset == 'lightweight':
                source_config = Path(smartcut.__file__).parent.parent / "config" / "config_lightweight.yaml"
                source_config_name = "config_lightweight.yaml"
            elif config_preset == 'accurate':
                source_config = Path(smartcut.__file__).parent.parent / "config" / "config_accurate.yaml"
                source_config_name = "config_accurate.yaml"
            else:
                source_config = Path(smartcut.__file__).parent.parent / "config" / "config_lightweight.yaml"
                source_config_name = "config_lightweight.yaml"
            
            if source_config.exists():
                shutil.copy2(source_config, config_file)
                logger.info(f"Created config: {config_file}")
            else:
                logger.error(f"Config template not found: {source_config}")
                return 1
        except Exception as e:
            logger.error(f"Failed to copy config: {e}")
            return 1
    else:
        logger.info(f"Using existing config: {config_file}")
        source_config_name = "existing config"
    
    try:
        import yaml
        with open(config_file, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f) or {}
        
        input_video = args.input
        if input_video is None:
            existing_input = config_data.get('project', {}).get('input_video', '')
            if existing_input:
                logger.info(f"Using existing input video: {existing_input}")
            else:
                input_video = input("Enter input video path (press Enter to skip): ").strip()
        
        if input_video:
            config_data['project'] = {'input_video': str(Path(input_video).resolve())}
            logger.info(f"Added input video: {input_video}")
        
        if args.cache is not None:
            cache_enabled = args.cache.lower() == 'true'
            if 'cache' not in config_data:
                config_data['cache'] = {}
            config_data['cache']['extract_frames'] = cache_enabled
            logger.info(f"Frame cache: {'enabled' if cache_enabled else 'disabled'}")
        
        if args.stage1_model:
            if 'stage1' not in config_data:
                config_data['stage1'] = {}
            if 'model' not in config_data['stage1']:
                config_data['stage1']['model'] = {}
            config_data['stage1']['model']['name'] = args.stage1_model
            logger.info(f"Stage 1 model: {args.stage1_model}")
        
        if args.stage2_face_model:
            if 'stage2' not in config_data:
                config_data['stage2'] = {}
            if 'face_detection' not in config_data['stage2']:
                config_data['stage2']['face_detection'] = {}
            config_data['stage2']['face_detection']['model'] = args.stage2_face_model
            logger.info(f"Stage 2 face model: {args.stage2_face_model}")
        
        if args.stage2_feature_model:
            if 'stage2' not in config_data:
                config_data['stage2'] = {}
            if 'feature_extraction' not in config_data['stage2']:
                config_data['stage2']['feature_extraction'] = {}
            config_data['stage2']['feature_extraction']['model'] = args.stage2_feature_model
            logger.info(f"Stage 2 feature model: {args.stage2_feature_model}")
        
        if args.stage3_threshold is not None:
            if 'stage3' not in config_data:
                config_data['stage3'] = {}
            if 'matching' not in config_data['stage3']:
                config_data['stage3']['matching'] = {}
            config_data['stage3']['matching']['threshold'] = args.stage3_threshold
            logger.info(f"Stage 3 threshold: {args.stage3_threshold}")
        
        # Ensure required top-level fields exist
        required_fields = {
            'version': '1.0',
            'project': config_data.get('project', {}),
            'stage1': config_data.get('stage1', {}),
            'stage2': config_data.get('stage2', {}),
            'stage3': config_data.get('stage3', {}),
            'output': config_data.get('output', {}),
            'performance': config_data.get('performance', {}),
            'cache': config_data.get('cache', {}),
            'logging': config_data.get('logging', {}),
        }
        for key, value in required_fields.items():
            if key not in config_data:
                config_data[key] = value
        
        # Add header comments before dumping
        header_lines = [
            "# SmartCut Configuration",
            f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"# Source: {source_config_name}",
            "#",
            "# Edit this file to customize your SmartCut project.",
            ""
        ]
        header_text = "\n".join(header_lines) + "\n"
        
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(header_text)
            yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)
        
    except Exception as e:
        logger.warning(f"Could not update config: {e}")
    
    logger.info("SmartCut project initialized!")
    logger.info(f"Config: {config_file}")
    return 0
