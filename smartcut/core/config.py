"""
Configuration management for SmartCut.

Handles loading, validation, and access to application configuration.
Supports YAML configuration files with environment variable substitution.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class Stage1Config:
    """Configuration for Stage 1: Shot Segmentation."""
    model_name: str = "transnetv2"
    model_path: str = ""
    device: str = "cuda"
    threshold: float = 0.5
    max_shot_length: int = 900  # seconds
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available shot segmentation models."""
        return {
            "transnetv2": {
                "name": "TransNet V2",
                "description": "Deep learning model, high accuracy, supports soft cuts",
                "requires_gpu": True,
                "speed": "medium"
            },
            "pyscenedetect": {
                "name": "PySceneDetect",
                "description": "Traditional image analysis, fast, CPU-only",
                "requires_gpu": False,
                "speed": "fast"
            },
            "simple": {
                "name": "Simple Frame Difference",
                "description": "Basic frame difference, very fast, low accuracy",
                "requires_gpu": False,
                "speed": "very fast"
            }
        }


@dataclass
class FaceDetectionConfig:
    """Configuration for face detection."""
    model: str = "retinaface"
    backbone: str = "resnet50"
    confidence_threshold: float = 0.8
    nms_threshold: float = 0.4
    model_path: str = ""
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available face detection models."""
        return {
            "retinaface": {
                "name": "RetinaFace",
                "description": "High accuracy, supports multi-scale and profile views",
                "requires_gpu": True,
                "speed": "medium"
            },
            "dlib_hog": {
                "name": "Dlib HOG",
                "description": "Fast, CPU-only, good for front-facing faces",
                "requires_gpu": False,
                "speed": "fast"
            },
            "mtcnn": {
                "name": "MTCNN",
                "description": "Traditional cascade, good alignment",
                "requires_gpu": False,
                "speed": "slow"
            },
            "yunet": {
                "name": "YuNet",
                "description": "Ultra-lightweight, fast, CPU/GPU",
                "requires_gpu": False,
                "speed": "very fast"
            }
        }


@dataclass
class FeatureExtractionConfig:
    """Configuration for feature extraction."""
    model: str = "arcface"
    backbone: str = "r50"
    feature_dim: int = 512
    device: str = "cuda"
    model_path: str = ""
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available feature extraction models."""
        return {
            "arcface": {
                "name": "ArcFace",
                "description": "High accuracy, 512-dimensional features, good for clustering",
                "requires_gpu": True,
                "speed": "medium"
            },
            "mobilefacenet": {
                "name": "MobileFaceNet",
                "description": "Lightweight, 128-dimensional features, fast",
                "requires_gpu": False,
                "speed": "fast"
            },
            "facenet": {
                "name": "FaceNet",
                "description": "Classic, 128-dimensional features, balanced",
                "requires_gpu": False,
                "speed": "medium"
            }
        }


@dataclass
class ClusteringConfig:
    """Configuration for clustering algorithm."""
    algorithm: str = "hierarchical"
    linkage: str = "average"
    threshold: float = 0.6
    sample_rate: int = 5  # frames per shot


@dataclass
class Stage2Config:
    """Configuration for Stage 2: Person Discovery."""
    output_dir: str = "./stage2"
    face_detection: FaceDetectionConfig = field(default_factory=FaceDetectionConfig)
    feature_extraction: FeatureExtractionConfig = field(default_factory=FeatureExtractionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)


@dataclass
class MatchingConfig:
    """Configuration for face matching."""
    algorithm: str = "cosine"
    threshold: float = 0.45
    top_k: int = 3
    feature_model: str = "mobilefacenet"
    feature_dim: int = 128
    model_path: str = ""


@dataclass
class FilteringConfig:
    """Configuration for segment filtering."""
    min_duration: float = 1.0
    merge_gap: float = 1.0


@dataclass
class Stage3Config:
    """Configuration for Stage 3: Segment Tracking."""
    target_clusters: List[str] = field(default_factory=list)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    filtering: FilteringConfig = field(default_factory=FilteringConfig)


@dataclass
class OutputConfig:
    """Configuration for output settings."""
    format: str = "mp4"
    codec: str = "h264"
    quality: str = "high"
    export_edl: bool = True
    export_xml: bool = False


@dataclass
class ProjectConfig:
    """Configuration for project settings."""
    input_video: str = ""
    project_dir: str = ""


@dataclass
class PerformanceConfig:
    """Configuration for performance tuning."""
    batch_size: int = 32
    num_workers: int = 4
    gpu_memory_fraction: float = 0.8


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Optional[str] = "logs/smartcut.log"
    max_size: str = "100MB"
    backup_count: int = 5


@dataclass
class CacheConfig:
    """Configuration for frame caching."""
    extract_frames: bool = False
    frames_dir: str = "frames/"


class Config:
    """
    Main configuration class for SmartCut.
    
    Loads configuration from YAML files and provides typed access to settings.
    Supports default values and environment variable overrides.
    
    Example:
        >>> config = Config.load("config.yaml")
        >>> print(config.stage1.threshold)
        0.5
    """
    
    def __init__(
        self,
        stage1: Optional[Stage1Config] = None,
        stage2: Optional[Stage2Config] = None,
        stage3: Optional[Stage3Config] = None,
        output: Optional[OutputConfig] = None,
        performance: Optional[PerformanceConfig] = None,
        logging: Optional[LoggingConfig] = None,
        project: Optional[ProjectConfig] = None,
        cache: Optional[CacheConfig] = None,
    ):
        self.stage1 = stage1 or Stage1Config()
        self.stage2 = stage2 or Stage2Config()
        self.stage3 = stage3 or Stage3Config()
        self.output = output or OutputConfig()
        self.performance = performance or PerformanceConfig()
        self.logging = logging or LoggingConfig()
        self.project = project or ProjectConfig()
        self.cache = cache or CacheConfig()
    
    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        """
        Load configuration from a YAML file.
        
        If no path provided, auto-discover config file.
        
        Args:
            path: Path to the YAML configuration file. If None, auto-discover.
            
        Returns:
            Config instance with loaded settings.
            
        Raises:
            FileNotFoundError: If configuration file doesn't exist.
            ValueError: If configuration is invalid.
        """
        # Auto-discover config if not provided
        if path is None:
            # Try config.yaml first, then lightweight
            for filename in ["config.yaml", "config_lightweight.yaml"]:
                found = cls._find_config_file(filename)
                if found:
                    path = str(found)
                    break
        
        if path is None:
            # Use default config if no file found
            return cls.create_lightweight()
        
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if not data:
            data = {}
        
        return cls._from_dict(data)
    
    @classmethod
    def _find_config_file(cls, filename: str = "config_lightweight.yaml") -> Optional[Path]:
        """
        Search for config file in multiple locations.
        
        Search order:
        1. Current directory
        2. User home directory (.smartcut/)
        3. Installation directory
        
        Args:
            filename: Config file name to search for
            
        Returns:
            Path to config file if found, None otherwise
        """
        search_paths = [
            Path.cwd() / filename,
            Path.cwd() / "config" / filename,
            Path.home() / ".smartcut" / filename,
        ]
        
        import smartcut
        package_dir = Path(smartcut.__file__).parent.parent
        search_paths.append(package_dir / "config" / filename)
        
        for path in search_paths:
            if path.exists():
                return path
        
        return None
    
    @classmethod
    def create_lightweight(cls) -> "Config":
        """
        Create lightweight configuration optimized for low-end hardware.
        
        Returns:
            Config instance with lightweight settings.
        """
        config = cls()
        
        # Stage 1: Use PySceneDetect
        config.stage1.model_name = "pyscenedetect"
        config.stage1.device = "cpu"
        config.stage1.threshold = 0.8
        
        # Stage 2: Use lightweight models
        config.stage2.face_detection.model = "dlib_hog"
        config.stage2.feature_extraction.model = "mobilefacenet"
        config.stage2.feature_extraction.feature_dim = 128
        config.stage2.clustering.sample_rate = 2
        
        # Stage 3: Use quick mode defaults
        config.stage3.filtering.min_duration = 5.0
        
        return config
    
    @classmethod
    def create_high_accuracy(cls) -> "Config":
        """
        Create high accuracy configuration optimized for best results.
        
        Returns:
            Config instance with high accuracy settings.
        """
        config = cls()
        
        # Stage 1: Use TransNet V2
        config.stage1.model_name = "transnetv2"
        config.stage1.device = "cuda"
        config.stage1.threshold = 0.5
        
        # Stage 2: Use high accuracy models
        config.stage2.face_detection.model = "retinaface"
        config.stage2.feature_extraction.model = "arcface"
        config.stage2.feature_extraction.feature_dim = 512
        config.stage2.clustering.sample_rate = 5
        
        return config
    
    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Config":
        """Create Config from dictionary."""
        # Parse Stage1 config
        stage1_data = data.get('stage1', {})
        stage1 = Stage1Config(
            model_name=stage1_data.get('model', {}).get('name', 'transnetv2'),
            model_path=stage1_data.get('model', {}).get('model_path', ''),
            device=stage1_data.get('model', {}).get('device', 'cuda'),
            threshold=stage1_data.get('parameters', {}).get('threshold', 0.5),
            max_shot_length=stage1_data.get('parameters', {}).get('max_shot_length', 900),
        )
        
        # Parse Stage2 config
        stage2_data = data.get('stage2', {})
        face_detection = FaceDetectionConfig(
            model=stage2_data.get('face_detection', {}).get('model', 'retinaface'),
            backbone=stage2_data.get('face_detection', {}).get('backbone', 'resnet50'),
            confidence_threshold=stage2_data.get('face_detection', {}).get('confidence_threshold', 0.8),
            model_path=stage2_data.get('face_detection', {}).get('model_path', ''),
        )
        feature_extraction = FeatureExtractionConfig(
            model=stage2_data.get('feature_extraction', {}).get('model', 'arcface'),
            backbone=stage2_data.get('feature_extraction', {}).get('backbone', 'r50'),
            feature_dim=stage2_data.get('feature_extraction', {}).get('feature_dim', 512),
            model_path=stage2_data.get('feature_extraction', {}).get('model_path', ''),
        )
        clustering = ClusteringConfig(
            algorithm=stage2_data.get('clustering', {}).get('algorithm', 'hierarchical'),
            linkage=stage2_data.get('clustering', {}).get('linkage', 'average'),
            threshold=stage2_data.get('clustering', {}).get('threshold', 0.6),
            sample_rate=stage2_data.get('clustering', {}).get('sample_rate', 5),
        )
        stage2 = Stage2Config(
            face_detection=face_detection,
            feature_extraction=feature_extraction,
            clustering=clustering,
        )
        
        # Parse Stage3 config
        stage3_data = data.get('stage3', {})
        target_clusters = stage3_data.get('target_clusters', [])
        matching = MatchingConfig(
            algorithm=stage3_data.get('matching', {}).get('algorithm', 'cosine'),
            threshold=stage3_data.get('matching', {}).get('threshold', 0.8),
            top_k=stage3_data.get('matching', {}).get('top_k', 3),
            model_path=stage3_data.get('matching', {}).get('model_path', ''),
        )
        filtering = FilteringConfig(
            min_duration=stage3_data.get('filtering', {}).get('min_duration', 1.0),
            merge_gap=stage3_data.get('filtering', {}).get('merge_gap', 1.0),
        )
        stage3 = Stage3Config(target_clusters=target_clusters, matching=matching, filtering=filtering)
        
        # Parse Output config
        output_data = data.get('output', {})
        output = OutputConfig(
            format=output_data.get('format', 'mp4'),
            codec=output_data.get('codec', 'h264'),
            quality=output_data.get('quality', 'high'),
            export_edl=output_data.get('export_edl', True),
            export_xml=output_data.get('export_xml', False),
        )
        
        # Parse Performance config
        perf_data = data.get('performance', {})
        performance = PerformanceConfig(
            batch_size=perf_data.get('batch_size', 32),
            num_workers=perf_data.get('num_workers', 4),
            gpu_memory_fraction=perf_data.get('gpu_memory_fraction', 0.8),
        )
        
        # Parse Logging config
        logging_data = data.get('logging', {})
        logging = LoggingConfig(
            level=logging_data.get('level', 'INFO'),
            format=logging_data.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
            file=logging_data.get('file', 'logs/smartcut.log'),
            max_size=logging_data.get('max_size', '100MB'),
            backup_count=logging_data.get('backup_count', 5),
        )
        
        # Parse Project config
        project_data = data.get('project', {})
        project = ProjectConfig(
            input_video=project_data.get('input_video', ''),
            project_dir=project_data.get('project_dir', ''),
        )
        
        # Parse Cache config
        cache_data = data.get('cache', {})
        cache = CacheConfig(
            extract_frames=cache_data.get('extract_frames', False),
            frames_dir=cache_data.get('frames_dir', 'frames/'),
        )
        
        return cls(
            stage1=stage1,
            stage2=stage2,
            stage3=stage3,
            output=output,
            performance=performance,
            logging=logging,
            project=project,
            cache=cache,
        )
    
    def save(self, path: str) -> None:
        """
        Save configuration to a YAML file.
        
        Args:
            path: Path where to save the configuration.
        """
        data = self._to_dict()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    
    def _to_dict(self) -> Dict[str, Any]:
        """Convert Config to dictionary."""
        return {
            'stage1': {
                'model': {
                    'name': self.stage1.model_name,
                    'model_path': self.stage1.model_path,
                    'device': self.stage1.device,
                },
                'parameters': {
                    'threshold': self.stage1.threshold,
                    'max_shot_length': self.stage1.max_shot_length,
                },
            },
            'stage2': {
                'face_detection': {
                    'model': self.stage2.face_detection.model,
                    'backbone': self.stage2.face_detection.backbone,
                    'confidence_threshold': self.stage2.face_detection.confidence_threshold,
                    'model_path': self.stage2.face_detection.model_path,
                },
                'feature_extraction': {
                    'model': self.stage2.feature_extraction.model,
                    'backbone': self.stage2.feature_extraction.backbone,
                    'feature_dim': self.stage2.feature_extraction.feature_dim,
                    'model_path': self.stage2.feature_extraction.model_path,
                },
                'clustering': {
                    'algorithm': self.stage2.clustering.algorithm,
                    'linkage': self.stage2.clustering.linkage,
                    'threshold': self.stage2.clustering.threshold,
                    'sample_rate': self.stage2.clustering.sample_rate,
                },
            },
            'stage3': {
                'matching': {
                    'algorithm': self.stage3.matching.algorithm,
                    'threshold': self.stage3.matching.threshold,
                    'top_k': self.stage3.matching.top_k,
                    'model_path': self.stage3.matching.model_path,
                },
                'filtering': {
                    'min_duration': self.stage3.filtering.min_duration,
                    'merge_gap': self.stage3.filtering.merge_gap,
                },
            },
            'output': {
                'format': self.output.format,
                'codec': self.output.codec,
                'quality': self.output.quality,
                'export_edl': self.output.export_edl,
                'export_xml': self.output.export_xml,
            },
            'performance': {
                'batch_size': self.performance.batch_size,
                'num_workers': self.performance.num_workers,
                'gpu_memory_fraction': self.performance.gpu_memory_fraction,
            },
            'logging': {
                'level': self.logging.level,
                'format': self.logging.format,
                'file': self.logging.file,
                'max_size': self.logging.max_size,
                'backup_count': self.logging.backup_count,
            },
            'project': {
                'input_video': self.project.input_video,
                'project_dir': self.project.project_dir,
            },
            'cache': {
                'extract_frames': self.cache.extract_frames,
                'frames_dir': self.cache.frames_dir,
            },
        }
    
    def validate(self) -> None:
        """
        Validate configuration values.
        
        Raises:
            ValueError: If any configuration value is invalid.
        """
        # Validate Stage1
        if not 0 <= self.stage1.threshold <= 1:
            raise ValueError(f"stage1.threshold must be in [0, 1], got {self.stage1.threshold}")
        if self.stage1.max_shot_length < 1:
            raise ValueError(f"stage1.max_shot_length must be positive, got {self.stage1.max_shot_length}")
        
        # Validate Stage2
        if not 0 <= self.stage2.face_detection.confidence_threshold <= 1:
            raise ValueError("stage2.face_detection.confidence_threshold must be in [0, 1]")
        if not 0 <= self.stage2.clustering.threshold <= 1:
            raise ValueError("stage2.clustering.threshold must be in [0, 1]")
        if self.stage2.clustering.sample_rate < 1:
            raise ValueError("stage2.clustering.sample_rate must be positive")
        
        # Validate Stage3
        if not 0 <= self.stage3.matching.threshold <= 1:
            raise ValueError("stage3.matching.threshold must be in [0, 1]")
        if self.stage3.filtering.min_duration < 0:
            raise ValueError("stage3.filtering.min_duration must be non-negative")
        
        # Validate Performance
        if self.performance.batch_size < 1:
            raise ValueError("performance.batch_size must be positive")
        if self.performance.num_workers < 1:
            raise ValueError("performance.num_workers must be positive")
        if not 0 < self.performance.gpu_memory_fraction <= 1:
            raise ValueError("performance.gpu_memory_fraction must be in (0, 1]")
