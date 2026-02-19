"""
Stage: Cluster Management

Manages face clusters from stage 2.
"""

import shutil
import logging
from pathlib import Path
import argparse
from typing import Any

from smartcut.utils.file_utils import load_json


def run_cluster(args: argparse.Namespace, config: Any, logger: logging.Logger) -> int:
    """
    Execute cluster management command.
    
    Args:
        args: Parsed command-line arguments
        config: Configuration object
        logger: Logger instance
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    input_dir = Path(args.input_dir) if args.input_dir else Path.cwd() / "stage2"
    clusters_file = input_dir / "clusters.json"
    
    if not clusters_file.exists():
        logger.error(f"clusters.json not found at {clusters_file}")
        return 1
    
    try:
        data = load_json(clusters_file)
    except Exception as e:
        logger.error(f"Failed to load clusters.json: {e}")
        return 1
    
    clusters = data.get('clusters', [])
    
    if not clusters:
        logger.warning("No clusters found")
        return 0
    
    if args.list:
        sorted_clusters = sorted(clusters, key=lambda x: x.get('face_count', 0), reverse=True)
        print(f"\n{'Cluster ID':<12} {'Face Count':<12} {'Sample IDs'}")
        print("-" * 50)
        for cluster in sorted_clusters:
            cluster_id = cluster.get('cluster_id', 'unknown')
            face_count = cluster.get('face_count', 0)
            face_ids = cluster.get('face_ids', [])[:3]
            sample_ids = ', '.join(str(fid) for fid in face_ids)
            print(f"{cluster_id:<12} {face_count:<12} {sample_ids}")
        print(f"\nTotal clusters: {len(clusters)}")
        return 0
    
    if args.export:
        target_cluster_id = args.export
        target_cluster = None
        for cluster in clusters:
            if cluster.get('cluster_id') == target_cluster_id:
                target_cluster = cluster
                break
        
        if target_cluster is None:
            logger.error(f"Cluster {target_cluster_id} not found")
            return 1
        
        faces_dir = input_dir / "faces"
        output_dir = Path(args.output_dir) / target_cluster_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        face_ids = target_cluster.get('face_ids', [])
        copied_count = 0
        
        for face_id in face_ids:
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                src_file = faces_dir / f"{face_id}{ext}"
                if src_file.exists():
                    dst_file = output_dir / f"{face_id}{ext}"
                    shutil.copy2(src_file, dst_file)
                    copied_count += 1
                    break
        
        logger.info(f"Exported {copied_count} faces to {output_dir}")
        return 0
    
    if args.top > 0:
        sorted_clusters = sorted(clusters, key=lambda x: x.get('face_count', 0), reverse=True)
        top_clusters = sorted_clusters[:args.top]
        
        faces_dir = input_dir / "faces"
        
        if args.output_dir:
            output_base = Path(args.output_dir)
        else:
            output_base = input_dir / "exported_faces"
        
        output_base.mkdir(parents=True, exist_ok=True)
        
        total_exported = 0
        num_digits = len(str(len(top_clusters)))
        
        for idx, cluster in enumerate(top_clusters):
            cluster_id = cluster.get('cluster_id', 'unknown')
            face_ids = cluster.get('face_ids', [])
            
            folder_name = f"{str(idx+1).zfill(num_digits)}_{cluster_id}"
            output_dir = output_base / folder_name
            output_dir.mkdir(parents=True, exist_ok=True)
            
            copied_count = 0
            for face_id in face_ids:
                for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                    src_file = faces_dir / f"{face_id}{ext}"
                    if src_file.exists():
                        dst_file = output_dir / f"{face_id}{ext}"
                        shutil.copy2(src_file, dst_file)
                        copied_count += 1
                        break
            
            logger.info(f"Cluster {cluster_id}: {copied_count} faces -> {output_dir}")
            total_exported += copied_count
        
        logger.info(f"Total exported: {total_exported} faces from {len(top_clusters)} clusters")
        return 0
    
    logger.error("No action specified. Use --list, --export, or --top")
    return 1
