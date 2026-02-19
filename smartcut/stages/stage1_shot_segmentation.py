"""
Stage 1: Shot Segmentation

Detects shot boundaries in video using TransNet V2 or other algorithms.
Outputs a list of shot boundaries with timecodes.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import logging

from smartcut.core.base_stage import BaseStage, StageResult
from smartcut.core.config import Stage1Config
from smartcut.utils.video_utils import get_video_info, extract_frames_batch
from smartcut.utils.timecode_utils import frame_to_timecode, frame_to_seconds


class Shot:
    """Represents a video shot (continuous sequence between cuts)."""
    
    def __init__(
        self,
        shot_id: int,
        start_frame: int,
        end_frame: int,
        fps: float,
    ):
        self.shot_id = shot_id
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.fps = fps
        self.frame_count = end_frame - start_frame
        self.duration = self.frame_count / fps
    
    @property
    def start_time(self) -> float:
        """Start time in seconds."""
        return frame_to_seconds(self.start_frame, self.fps)
    
    @property
    def end_time(self) -> float:
        """End time in seconds."""
        return frame_to_seconds(self.end_frame, self.fps)
    
    @property
    def start_timecode(self) -> str:
        """Start time as timecode string."""
        return frame_to_timecode(self.start_frame, self.fps, format="ffmpeg")
    
    @property
    def end_timecode(self) -> str:
        """End time as timecode string."""
        return frame_to_timecode(self.end_frame, self.fps, format="ffmpeg")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'shot_id': self.shot_id,
            'start_frame': self.start_frame,
            'end_frame': self.end_frame,
            'start_time': self.start_timecode,
            'end_time': self.end_timecode,
            'duration': round(self.duration, 3),
        }


class Stage1ShotSegmentation(BaseStage):
    """
    Stage 1: Detect shot boundaries in video.
    
    Uses TransNet V2 or frame difference methods to identify shot transitions.
    """
    
    def __init__(self, config: Stage1Config, logger: Optional[logging.Logger] = None, cache_config: Optional[Any] = None):
        super().__init__(config, logger)
        self.config = config
        self._model = None
        self.cache_config = cache_config
    
    def _load_model(self):
        """Lazy load the segmentation model based on configuration."""
        if self._model is None:
            self.logger.info(f"Loading shot segmentation model: {self.config.model_name}")
            
            # Get model factory
            model_factory = self._get_model_factory()
            self._model = model_factory()
            
        return self._model
    
    def _get_model_path(self, filename: str) -> Path:
        """Get model path with priority: user config > project models folder."""
        # Priority 1: user-specified path in config
        if self.config.model_path:
            user_path = Path(self.config.model_path)
            if user_path.exists():
                return user_path
        
        # Priority 2: models folder in project root (c:\Code\SmartCut\models)
        project_models = Path(__file__).parent.parent.parent / "models" / filename
        if project_models.exists():
            return project_models
        
        # Fallback to config path (may not exist, let caller handle error)
        return Path(self.config.model_path) if self.config.model_path else project_models
    
    def _get_model_factory(self):
        """Get model factory function based on model name."""
        factories = {
            "transnetv2": self._create_transnetv2,
            "pyscenedetect": self._create_pyscenedetect,
            "simple": self._create_simple,
        }
        
        if self.config.model_name not in factories:
            raise ValueError(f"Unknown model: {self.config.model_name}")
        
        return factories[self.config.model_name]
    
    def _create_transnetv2(self):
        """Create TransNet V2 detector."""
        model_path = self._get_model_path("transnetv2.pth")
        return TransNetV2Detector(
            model_path=str(model_path),
            device=self.config.device,
            threshold=self.config.threshold
        )
    
    def _create_pyscenedetect(self):
        """Create PySceneDetect detector."""
        return PySceneDetectDetector(
            threshold=self.config.threshold
        )
    
    def _create_simple(self):
        """Create simple frame difference detector."""
        return SimpleFrameDifferenceDetector(
            threshold=self.config.threshold,
            min_shot_length=10,  # frames
        )
    
    def process(self, video_path: str) -> StageResult:
        """
        Process video and detect shot boundaries.
        
        Args:
            video_path: Path to input video file
            
        Returns:
            StageResult containing list of Shot objects
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            return StageResult(
                success=False,
                errors=[f"Video file not found: {video_path}"]
            )
        
        # Get video info
        try:
            video_info = get_video_info(str(video_path))
        except Exception as e:
            return StageResult(success=False, errors=[str(e)])
        
        self.logger.info(f"Processing video: {video_path.name}")
        self.logger.info(f"Duration: {video_info['duration']:.2f}s, "
                        f"Frames: {video_info['frame_count']}, "
                        f"FPS: {video_info['fps']}")
        
        # Load model
        detector = self._load_model()
        
        # Detect boundaries
        try:
            boundary_frames = detector.detect(str(video_path))
        except Exception as e:
            return StageResult(success=False, errors=[f"Detection failed: {str(e)}"])
        
        # Create shots from boundaries
        shots = self._create_shots(
            boundary_frames,
            video_info['frame_count'],
            video_info['fps']
        )
        
        self.logger.info(f"Detected {len(shots)} shots")
        
        # Extract frames if cache is enabled
        frames_extracted = False
        if self.cache_config and getattr(self.cache_config, 'extract_frames', False):
            frames_dir = getattr(self.cache_config, 'frames_dir', 'frames/')
            frames_dir = Path(frames_dir)
            
            # Handle relative paths - resolve relative to current working directory (project folder)
            if not frames_dir.is_absolute():
                frames_dir = Path.cwd() / frames_dir
            
            # Check if cache exists and is complete
            metadata_path = frames_dir / 'metadata.json'
            cache_valid = False
            if metadata_path.exists():
                try:
                    import json
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    cached_frame_count = metadata.get('frame_count', 0)
                    cached_video_path = metadata.get('video_path', '')
                    # Check if frame count matches and video path matches
                    if cached_frame_count == video_info['frame_count'] and cached_video_path == str(video_path):
                        cache_valid = True
                        self.logger.info(f"Frame cache already exists and is valid: {frames_dir}")
                except Exception:
                    pass
            
            if cache_valid:
                frames_extracted = True
            else:
                frames_dir.mkdir(parents=True, exist_ok=True)
                self.logger.info(f"Extracting frames to {frames_dir}...")
                try:
                    import cv2
                    cap = cv2.VideoCapture(str(video_path))
                    frame_idx = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
                        cv2.imwrite(str(frame_path), frame)
                        frame_idx += 1
                    cap.release()
                    
                    frames_metadata = {
                        'version': '1.0',
                        'video_path': str(video_path),
                        'frame_count': frame_idx,
                        'frames_dir': str(frames_dir),
                        'fps': video_info['fps'],
                    }
                    metadata_path = frames_dir / 'metadata.json'
                    import json
                    with open(metadata_path, 'w') as f:
                        json.dump(frames_metadata, f, indent=2)
                    
                    frames_extracted = True
                    self.logger.info(f"Extracted {frame_idx} frames to {frames_dir}")
                except Exception as e:
                    self.logger.warning(f"Failed to extract frames: {e}")
        
        # Prepare output data
        output_data = {
            'version': '1.0',
            'video_path': str(video_path),
            'video_info': video_info,
            'total_shots': len(shots),
            'shots': [shot.to_dict() for shot in shots],
            'model_info': {
                'name': self.config.model_name,
                'settings': {
                    'threshold': self.config.threshold,
                    'device': self.config.device,
                }
            }
        }
        
        return StageResult(
            success=True,
            data=output_data,
            metadata={
                'detector': self.config.model_name,
                'threshold': self.config.threshold,
            }
        )
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available shot segmentation models."""
        return Stage1Config.get_available_models()
    
    def _create_shots(
        self,
        boundary_frames: List[int],
        total_frames: int,
        fps: float,
    ) -> List[Shot]:
        """
        Create Shot objects from boundary frame numbers.
        
        Args:
            boundary_frames: List of frame numbers where cuts occur
            total_frames: Total number of frames in video
            fps: Frames per second
            
        Returns:
            List of Shot objects
        """
        shots = []
        
        # Add start and end boundaries
        all_boundaries = [0] + sorted(boundary_frames) + [total_frames]
        
        for i in range(len(all_boundaries) - 1):
            start_frame = all_boundaries[i]
            end_frame = all_boundaries[i + 1]
            
            # Check max shot length
            duration = (end_frame - start_frame) / fps
            if duration > self.config.max_shot_length:
                self.logger.warning(
                    f"Shot {i+1} exceeds max length ({duration:.1f}s > "
                    f"{self.config.max_shot_length}s), splitting"
                )
                # Split long shot
                sub_shots = self._split_long_shot(
                    start_frame, end_frame, fps, len(shots) + 1
                )
                shots.extend(sub_shots)
            else:
                shot = Shot(
                    shot_id=len(shots) + 1,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    fps=fps,
                )
                shots.append(shot)
        
        return shots
    
    def _split_long_shot(
        self,
        start_frame: int,
        end_frame: int,
        fps: float,
        start_id: int,
    ) -> List[Shot]:
        """Split a long shot into multiple shorter shots."""
        max_frames = int(self.config.max_shot_length * fps)
        shots = []
        
        current_start = start_frame
        shot_id = start_id
        
        while current_start < end_frame:
            current_end = min(current_start + max_frames, end_frame)
            
            shot = Shot(
                shot_id=shot_id,
                start_frame=current_start,
                end_frame=current_end,
                fps=fps,
            )
            shots.append(shot)
            
            current_start = current_end
            shot_id += 1
        
        return shots
    
    def export(self, data: Dict[str, Any], output_path: str) -> None:
        """Export shot data to JSON file."""
        self.save_output(data, output_path)


class SimpleFrameDifferenceDetector:
    """
    Simple shot boundary detector using frame difference.
    
    This is a fallback implementation. In production, use TransNet V2.
    """
    
    def __init__(self, threshold: float = 0.5, min_shot_length: int = 10):
        self.threshold = threshold
        self.min_shot_length = min_shot_length
    
    def detect(self, video_path: str) -> List[int]:
        """
        Detect shot boundaries using frame histogram differences.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frame numbers where shots end (cuts occur)
        """
        import cv2
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        boundaries = []
        prev_hist = None
        frame_num = 0
        last_boundary = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Calculate histogram
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                hist = cv2.normalize(hist, hist).flatten()
                
                if prev_hist is not None:
                    # Calculate correlation
                    correlation = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                    
                    # Detect cut (low correlation)
                    if correlation < (1 - self.threshold):
                        if frame_num - last_boundary >= self.min_shot_length:
                            boundaries.append(frame_num)
                            last_boundary = frame_num
                
                prev_hist = hist
                frame_num += 1
                
                # Progress logging every 1000 frames
                if frame_num % 1000 == 0:
                    logging.getLogger(__name__).debug(f"Processed {frame_num} frames")
        
        finally:
            cap.release()
        
        return boundaries


class TransNetV2Detector:
    """
    TransNet V2 shot boundary detector.
    
    This is a placeholder for the actual TransNet V2 implementation.
    The actual implementation would load the PyTorch model and run inference.
    """
    
    def __init__(self, model_path: str, device: str = "cuda", threshold: float = 0.5):
        self.model_path = model_path
        self.device = device
        self.threshold = threshold
        self.model = None
    
    def _load_model(self):
        """Load TransNet V2 model."""
        if self.model is None:
            # TODO: Implement actual model loading
            # import torch
            # self.model = torch.load(self.model_path)
            # self.model.to(self.device)
            # self.model.eval()
            pass
        return self.model
    
    def detect(self, video_path: str) -> List[int]:
        """
        Detect shot boundaries using TransNet V2.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frame numbers where shots end
        """
        # TODO: Implement actual TransNet V2 inference
        # For now, fall back to simple detector
        fallback = SimpleFrameDifferenceDetector(threshold=self.threshold)
        return fallback.detect(video_path)


class PySceneDetectDetector:
    """
    PySceneDetect shot boundary detector (lightweight).
    
    Uses traditional image analysis algorithms, no deep learning required.
    Runs entirely on CPU, very fast.
    """
    
    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
    
    def detect(self, video_path: str) -> List[int]:
        """
        Detect shot boundaries using PySceneDetect's content-aware algorithm.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frame numbers where shots end
        """
        # TODO: Implement PySceneDetect integration
        # For now, use simple detector with higher threshold
        # PySceneDetect would be: scenedetect.detect(video_path, method='content', threshold=30)
        detector = SimpleFrameDifferenceDetector(threshold=self.threshold)
        return detector.detect(video_path)
