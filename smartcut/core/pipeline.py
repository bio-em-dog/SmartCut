"""
Main pipeline orchestrator for SmartCut.

Coordinates the execution of all three stages and provides a unified interface.
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

from smartcut.core.config import Config
from smartcut.core.base_stage import StageResult
from smartcut.stages.stage1_shot_segmentation import Stage1ShotSegmentation
from smartcut.stages.stage2_person_discovery import Stage2PersonDiscovery
from smartcut.stages.stage3_segment_tracking import Stage3SegmentTracking


class Pipeline:
    """
    Main pipeline for video person tracking and clipping.
    
    Orchestrates the three-stage process:
    1. Shot Segmentation - Detect shot boundaries
    2. Person Discovery - Cluster faces to find people
    3. Segment Tracking - Find all appearances of target person
    
    Example:
        >>> config = Config.load("config.yaml")
        >>> pipeline = Pipeline(config)
        >>> 
        >>> # Run full pipeline
        >>> shots = pipeline.stage1.process("movie.mp4")
        >>> clusters = pipeline.stage2.process("movie.mp4", shots)
        >>> segments = pipeline.stage3.process("movie.mp4", clusters, target_id="c001")
    """
    
    def __init__(self, config: Optional[Config] = None, logger: Optional[logging.Logger] = None):
        """
        Initialize the pipeline.
        
        Args:
            config: Configuration object. If None, uses default config.
            logger: Optional logger instance
        """
        self.config = config or Config()
        self.logger = logger or logging.getLogger(__name__)
        
        # Validate configuration
        self.config.validate()
        self.logger.info("Configuration validated successfully")
        
        # Initialize stages
        self._stage1: Optional[Stage1ShotSegmentation] = None
        self._stage2: Optional[Stage2PersonDiscovery] = None
        self._stage3: Optional[Stage3SegmentTracking] = None
    
    @property
    def stage1(self) -> Stage1ShotSegmentation:
        """Get or create Stage 1 instance."""
        if self._stage1 is None:
            self._stage1 = Stage1ShotSegmentation(self.config.stage1, self.logger)
        return self._stage1
    
    @property
    def stage2(self) -> Stage2PersonDiscovery:
        """Get or create Stage 2 instance."""
        if self._stage2 is None:
            self._stage2 = Stage2PersonDiscovery(self.config.stage2, self.logger)
        return self._stage2
    
    @property
    def stage3(self) -> Stage3SegmentTracking:
        """Get or create Stage 3 instance."""
        if self._stage3 is None:
            self._stage3 = Stage3SegmentTracking(self.config.stage3, self.logger)
        return self._stage3
    
    def run_full_pipeline(
        self,
        video_path: str,
        output_dir: str,
        target_person_id: Optional[str] = None,
        skip_stage1: bool = False,
        skip_stage2: bool = False,
    ) -> Dict[str, StageResult]:
        """
        Run the complete pipeline from start to finish.
        
        Args:
            video_path: Path to input video
            output_dir: Directory for all outputs
            target_person_id: Target person cluster ID (for stage 3)
            skip_stage1: If True, skip stage 1 (use existing shots.json)
            skip_stage2: If True, skip stage 2 (use existing clusters.json)
            
        Returns:
            Dictionary with results from each stage
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # Stage 1: Shot Segmentation
        if not skip_stage1:
            self.logger.info("=" * 50)
            self.logger.info("Stage 1: Shot Segmentation")
            self.logger.info("=" * 50)
            
            stage1_result = self.stage1.run(video_path)
            results['stage1'] = stage1_result
            
            if stage1_result.success:
                shots_path = output_dir / "shots.json"
                self.stage1.save_output(stage1_result.data, str(shots_path))
                shots = stage1_result.data
            else:
                self.logger.error("Stage 1 failed, aborting pipeline")
                return results
        else:
            shots_path = output_dir / "shots.json"
            shots = self.stage1.load_input(str(shots_path))
            results['stage1'] = StageResult(success=True, data=shots)
        
        # Stage 2: Person Discovery
        if not skip_stage2:
            self.logger.info("=" * 50)
            self.logger.info("Stage 2: Person Discovery")
            self.logger.info("=" * 50)
            
            stage2_output_dir = output_dir / "stage2"
            stage2_result = self.stage2.run(video_path, shots, str(stage2_output_dir))
            results['stage2'] = stage2_result
            
            if not stage2_result.success:
                self.logger.error("Stage 2 failed, aborting pipeline")
                return results
        else:
            clusters_path = output_dir / "stage2" / "clusters.json"
            clusters = self.stage2.load_input(str(clusters_path))
            results['stage2'] = StageResult(success=True, data=clusters)
        
        # Stage 3: Segment Tracking
        if target_person_id:
            self.logger.info("=" * 50)
            self.logger.info("Stage 3: Segment Tracking")
            self.logger.info("=" * 50)
            
            stage3_result = self.stage3.run(
                video_path,
                target_person_id,
                str(output_dir / "stage2")
            )
            results['stage3'] = stage3_result
            
            if stage3_result.success:
                segments_path = output_dir / "segments.json"
                self.stage3.save_output(stage3_result.data, str(segments_path))
        
        return results
    
    def export_video(
        self,
        segments: List[Dict[str, Any]],
        video_path: str,
        output_path: str,
        codec: str = "h264",
        quality: str = "high",
    ) -> bool:
        """
        Export segments as a single video file.
        
        Args:
            segments: List of segment dictionaries with start_time and end_time
            video_path: Source video path
            output_path: Output video path
            codec: Video codec to use
            quality: Output quality (low/medium/high)
            
        Returns:
            True if successful, False otherwise
        """
        from smartcut.utils.video_utils import merge_segments_to_video
        
        try:
            merge_segments_to_video(
                segments=segments,
                video_path=video_path,
                output_path=output_path,
                codec=codec,
                quality=quality,
            )
            self.logger.info(f"Exported video to {output_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to export video: {e}")
            return False
    
    def get_stage_info(self) -> Dict[str, Any]:
        """
        Get information about all stages.
        
        Returns:
            Dictionary with stage information
        """
        return {
            'stage1': {
                'name': 'Shot Segmentation',
                'description': 'Detect shot boundaries in video',
                'model': self.config.stage1.model_name,
            },
            'stage2': {
                'name': 'Person Discovery',
                'description': 'Detect and cluster faces to find people',
                'detection_model': self.config.stage2.face_detection.model,
                'feature_model': self.config.stage2.feature_extraction.model,
                'clustering_algorithm': self.config.stage2.clustering.algorithm,
            },
            'stage3': {
                'name': 'Segment Tracking',
                'description': 'Find all appearances of target person',
                'matching_algorithm': self.config.stage3.matching.algorithm,
            },
        }
