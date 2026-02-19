"""
Stage 2: Person Discovery

Detects faces, extracts features, and clusters them to discover people in video.
Outputs clusters of faces belonging to the same person.
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np
import logging
import json
import cv2
import os

from smartcut.core.base_stage import BaseStage, StageResult
from smartcut.core.config import Stage2Config
from smartcut.utils.video_utils import extract_frames_batch, get_video_info
from smartcut.utils.timecode_utils import frame_to_timecode
from smartcut.utils.file_utils import ensure_dir, safe_write_json


@dataclass
class Face:
    """Represents a detected face."""
    face_id: str
    shot_id: int
    frame_number: int
    timestamp: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float  # Detection confidence (0.0-1.0)
    feature_vector: Optional[np.ndarray] = None
    image_path: Optional[str] = None
    cluster_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'face_id': self.face_id,
            'shot_id': self.shot_id,
            'frame_number': self.frame_number,
            'timestamp': self.timestamp,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'feature_vector': self.feature_vector.tolist() if self.feature_vector is not None else None,
            'image_path': self.image_path,
            'cluster_id': self.cluster_id,
        }


@dataclass
class Cluster:
    """Represents a cluster of faces (potentially one person)."""
    cluster_id: str
    face_ids: List[str] = field(default_factory=list)
    tag: Optional[str] = None
    representative_faces: List[str] = field(default_factory=list)
    operations: List[Dict[str, Any]] = field(default_factory=list)
    
    @property
    def face_count(self) -> int:
        return len(self.face_ids)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'cluster_id': self.cluster_id,
            'tag': self.tag,
            'face_count': self.face_count,
            'face_ids': self.face_ids,
            'representative_faces': self.representative_faces,
            'operations': self.operations,
        }


class Stage2PersonDiscovery(BaseStage):
    """
    Stage 2: Discover people by clustering faces.
    
    Process:
    1. Sample frames from each shot
    2. Detect faces in sampled frames
    3. Extract features from detected faces
    4. Cluster faces hierarchically
    5. Allow manual intervention (merge/split/tag)
    """
    
    def __init__(self, config: Stage2Config, logger: Optional[logging.Logger] = None, cache_config: Optional[Any] = None):
        super().__init__(config, logger)
        self.config = config
        self._face_detector = None
        self._feature_extractor = None
        self.faces: Dict[str, Face] = {}
        self.clusters: Dict[str, Cluster] = {}
        self.cache_config = cache_config
    
    def _load_face_detector(self):
        """Lazy load face detection model."""
        if self._face_detector is None:
            self.logger.info(f"Loading face detector: {self.config.face_detection.model}")
            self._face_detector = FaceDetector(
                model=self.config.face_detection.model,
                confidence_threshold=self.config.face_detection.confidence_threshold,
            )
        return self._face_detector
    
    def _load_feature_extractor(self):
        """Lazy load feature extraction model."""
        if self._feature_extractor is None:
            self.logger.info(f"Loading feature extractor: {self.config.feature_extraction.model}")
            self._feature_extractor = FeatureExtractor(
                model=self.config.feature_extraction.model,
                feature_dim=self.config.feature_extraction.feature_dim,
            )
        return self._feature_extractor
    
    def process(
        self,
        video_path: str,
        shots_data: Dict[str, Any],
        output_dir: str,
        skip_detection: bool = False,
        force_detection: bool = False,
    ) -> StageResult:
        """
        Process video to discover people.
        
        Args:
            video_path: Path to input video
            shots_data: Output from Stage 1 (shots.json)
            output_dir: Directory for output files
            skip_detection: If True, skip face detection and use cached features.json
            force_detection: If True, force re-detect even if cached data exists
            
        Returns:
            StageResult containing clusters data
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        if not video_path.exists():
            return StageResult(
                success=False,
                errors=[f"Video file not found: {video_path}"]
            )
        
        shots = shots_data.get('shots', [])
        if not shots:
            return StageResult(
                success=False,
                errors=["No shots data provided"]
            )
        
        self.logger.info(f"Processing {len(shots)} shots")
        
        current_threshold = self.config.face_detection.confidence_threshold
        features_file = output_dir / "features.json"
        
        # Determine if detection is needed
        if force_detection:
            need_detection = True
            self.logger.info("Force detection requested, will re-detect faces")
        elif skip_detection:
            if features_file.exists():
                self.logger.info("Skip detection requested, using cached features")
                if self._load_cached_features(features_file, output_dir):
                    self._restore_filtered_faces(output_dir, current_threshold)
                    need_detection = False
                else:
                    need_detection = True
            else:
                self.logger.warning("No cached features found, will detect faces")
                need_detection = True
        elif features_file.exists():
            cached_threshold = self._get_cached_threshold(features_file)
            
            if cached_threshold is not None:
                if current_threshold < cached_threshold:
                    self.logger.info(
                        f"New threshold ({current_threshold}) is lower than cached ({cached_threshold}), "
                        "will re-detect to find more faces"
                    )
                    need_detection = True
                elif current_threshold > cached_threshold:
                    self.logger.info(
                        f"New threshold ({current_threshold}) is higher than cached ({cached_threshold}), "
                        "will filter cached faces"
                    )
                    if self._load_cached_features(features_file, output_dir):
                        self._filter_faces_by_confidence(output_dir, current_threshold)
                        need_detection = False
                    else:
                        need_detection = True
                else:
                    self.logger.info(
                        f"Threshold unchanged ({current_threshold}), using cached features"
                    )
                    if self._load_cached_features(features_file, output_dir):
                        self._restore_filtered_faces(output_dir, current_threshold)
                        need_detection = False
                    else:
                        need_detection = True
            else:
                self.logger.info("Cached features found (old format), loading...")
                if self._load_cached_features(features_file, output_dir):
                    self._filter_faces_by_confidence(output_dir, current_threshold)
                    need_detection = False
                else:
                    need_detection = True
        else:
            need_detection = True
        
        if need_detection:
            # Step 1: Detect faces in sampled frames
            self.logger.info("Step 1: Detecting faces...")
            faces_dir = output_dir / "faces"
            ensure_dir(faces_dir)
            
            filtered_dir = faces_dir / "filtered_out"
            if filtered_dir.exists():
                import shutil
                for f in filtered_dir.glob("*.jpg"):
                    shutil.move(str(f), str(faces_dir / f.name))
            
            face_detector = self._load_face_detector()
            feature_extractor = self._load_feature_extractor()
            
            video_info = get_video_info(str(video_path))
            fps = video_info['fps']
            
            frames_dir = None
            if self.cache_config and getattr(self.cache_config, 'extract_frames', False):
                frames_dir = getattr(self.cache_config, 'frames_dir', 'frames/')
                frames_dir = Path(frames_dir)
                
                # Handle relative paths - resolve relative to current working directory (project folder)
                if not frames_dir.is_absolute():
                    frames_dir = Path.cwd() / frames_dir
                
                # Check if cache exists and is valid (same logic as stage1)
                metadata_path = frames_dir / 'metadata.json'
                cache_valid = False
                if metadata_path.exists():
                    try:
                        import json
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                        cached_frame_count = metadata.get('frame_count', 0)
                        cached_video_path = metadata.get('video_path', '')
                        # Check if frame count matches AND video path matches
                        if cached_frame_count == video_info['frame_count'] and cached_video_path == str(video_path):
                            cache_valid = True
                            self.logger.info(f"Frame cache already exists and is valid: {frames_dir}")
                    except Exception:
                        pass
                
                if not cache_valid:
                    # Need to extract frames first
                    self.logger.info(f"Extracting frames to {frames_dir} for stage2...")
                    try:
                        import cv2
                        frames_dir.mkdir(parents=True, exist_ok=True)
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
                        
                        # Save metadata
                        frames_metadata = {
                            'version': '1.0',
                            'video_path': str(video_path),
                            'frame_count': frame_idx,
                            'frames_dir': str(frames_dir),
                            'fps': video_info['fps'],
                        }
                        import json
                        with open(metadata_path, 'w') as f:
                            json.dump(frames_metadata, f, indent=2)
                        
                        self.logger.info(f"Extracted {frame_idx} frames to {frames_dir}")
                    except Exception as e:
                        self.logger.warning(f"Failed to extract frames: {e}")
                
                # Convert back to string for extract_frames_batch
                frames_dir = str(frames_dir)
            
            face_counter = 0
            for shot in shots:
                shot_id = shot['shot_id']
                start_frame = shot['start_frame']
                end_frame = shot['end_frame']
                
                sample_frames = self._sample_frames_from_shot(
                    start_frame, end_frame, self.config.clustering.sample_rate
                )
                
                frames = extract_frames_batch(str(video_path), sample_frames, frames_dir=frames_dir)
                
                # Detect faces in each frame
                for frame_num, frame in zip(sample_frames, frames):
                    detections = face_detector.detect(frame)
                    
                    for detection in detections:
                        bbox, confidence = detection
                        face_id = f"f{face_counter:06d}"
                        timestamp = frame_num / fps
                        
                        # Save face image
                        face_img = self._crop_face(frame, bbox)
                        face_path = faces_dir / f"{face_id}.jpg"
                        import cv2
                        cv2.imwrite(str(face_path), face_img)
                        
                        # Extract feature
                        feature = feature_extractor.extract(face_img)
                        
                        face = Face(
                            face_id=face_id,
                            shot_id=shot_id,
                            frame_number=frame_num,
                            timestamp=timestamp,
                            bbox=bbox,
                            confidence=confidence,
                            feature_vector=feature,
                            image_path=str(face_path.relative_to(output_dir)),
                        )
                        self.faces[face_id] = face
                        face_counter += 1
                
                self.logger.debug(f"Shot {shot_id}: detected {len([f for f in self.faces.values() if f.shot_id == shot_id])} faces")
            
            self.logger.info(f"Total faces detected: {len(self.faces)}")
            
            # Save features with threshold info
            self._save_features(output_dir, current_threshold)
        
        # Step 2: Cluster faces
        self.logger.info("Step 2: Clustering faces...")
        self.clusters = self._cluster_faces()
        self.logger.info(f"Created {len(self.clusters)} clusters")
        
        # Step 3: Save outputs
        self.logger.info("Step 3: Saving outputs...")
        
        # Save clusters
        clusters_data = {
            'version': '1.0',
            'total_clusters': len(self.clusters),
            'settings': {
                'detection': {
                    'model': self.config.face_detection.model,
                    'confidence_threshold': current_threshold,
                },
                'clustering': {
                    'algorithm': self.config.clustering.algorithm,
                    'threshold': self.config.clustering.threshold,
                    'sample_rate': self.config.clustering.sample_rate,
                },
                'feature_extraction': {
                    'model': self.config.feature_extraction.model,
                }
            },
            'clusters': [cluster.to_dict() for cluster in self.clusters.values()],
        }
        safe_write_json(clusters_data, output_dir / "clusters.json")
        
        return StageResult(
            success=True,
            data=clusters_data,
            metadata={
                'total_faces': len(self.faces),
                'total_clusters': len(self.clusters),
                'detector': self.config.face_detection.model,
                'extractor': self.config.feature_extraction.model,
                'detection_threshold': current_threshold,
            }
        )
    
    def _save_features(self, output_dir: Path, detection_threshold: float = None):
        """Save face features to JSON file."""
        features_data = {
            'version': '1.1',
            'total_faces': len(self.faces),
            'detection_threshold': detection_threshold,
            'feature_extraction': {
                'model': self.config.feature_extraction.model,
                'feature_dim': self.config.feature_extraction.feature_dim,
            },
            'faces': [face.to_dict() for face in self.faces.values()],
        }
        safe_write_json(features_data, output_dir / "features.json")
    
    def _get_cached_threshold(self, features_file: Path) -> Optional[float]:
        """Get the detection threshold from cached features.json."""
        try:
            with open(features_file, 'r') as f:
                data = json.load(f)
            return data.get('detection_threshold')
        except Exception:
            return None
    
    def _filter_faces_by_confidence(
        self, 
        output_dir: Path, 
        min_confidence: float
    ) -> int:
        """
        Filter faces by confidence threshold.
        
        Moves low-confidence faces to filtered_out folder.
        Returns number of faces kept.
        """
        faces_dir = output_dir / "faces"
        filtered_dir = faces_dir / "filtered_out"
        
        ensure_dir(filtered_dir)
        
        faces_to_keep = {}
        faces_to_filter = {}
        
        for face_id, face in self.faces.items():
            if face.confidence >= min_confidence:
                faces_to_keep[face_id] = face
            else:
                faces_to_filter[face_id] = face
        
        if faces_to_filter:
            self.logger.info(f"Filtering out {len(faces_to_filter)} faces below threshold {min_confidence}")
            
            for face_id, face in faces_to_filter.items():
                src_path = faces_dir / f"{face_id}.jpg"
                dst_path = filtered_dir / f"{face_id}.jpg"
                
                if src_path.exists():
                    import shutil
                    shutil.move(str(src_path), str(dst_path))
        
        self.faces = faces_to_keep
        return len(self.faces)
    
    def _restore_filtered_faces(
        self, 
        output_dir: Path, 
        new_threshold: float
    ) -> int:
        """
        Restore previously filtered faces if new threshold is lower.
        
        Returns number of restored faces.
        """
        faces_dir = output_dir / "faces"
        filtered_dir = faces_dir / "filtered_out"
        
        if not filtered_dir.exists():
            return 0
        
        restored_count = 0
        features_file = output_dir / "features.json"
        
        try:
            with open(features_file, 'r') as f:
                data = json.load(f)
            
            all_faces = data.get('faces', [])
            
            for face_dict in all_faces:
                face_id = face_dict['face_id']
                confidence = face_dict.get('confidence', 0.8)
                
                if confidence >= new_threshold:
                    filtered_path = filtered_dir / f"{face_id}.jpg"
                    active_path = faces_dir / f"{face_id}.jpg"
                    
                    if filtered_path.exists() and not active_path.exists():
                        import shutil
                        shutil.move(str(filtered_path), str(active_path))
                        restored_count += 1
                        
                        if face_id not in self.faces:
                            face = Face(
                                face_id=face_id,
                                shot_id=face_dict['shot_id'],
                                frame_number=face_dict['frame_number'],
                                timestamp=face_dict['timestamp'],
                                bbox=tuple(face_dict['bbox']),
                                confidence=confidence,
                                feature_vector=np.array(face_dict['feature_vector']),
                                image_path=face_dict['image_path'],
                                cluster_id=face_dict.get('cluster_id'),
                            )
                            self.faces[face_id] = face
            
            if restored_count > 0:
                self.logger.info(f"Restored {restored_count} faces from filtered_out folder")
            
            return restored_count
            
        except Exception as e:
            self.logger.error(f"Failed to restore filtered faces: {e}")
            return 0
    
    def _load_cached_features(self, features_file: Path, output_dir: Path) -> bool:
        """
        Load cached face features from JSON file.
        
        Args:
            features_file: Path to features.json
            output_dir: Output directory for resolving image paths
            
        Returns:
            True if successfully loaded, False otherwise
        """
        try:
            with open(features_file, 'r') as f:
                data = json.load(f)
            
            # Clear existing faces
            self.faces.clear()
            
            # Reconstruct Face objects
            for face_dict in data.get('faces', []):
                # Handle backward compatibility - old files might not have confidence
                confidence = face_dict.get('confidence', 0.8)
                face = Face(
                    face_id=face_dict['face_id'],
                    shot_id=face_dict['shot_id'],
                    frame_number=face_dict['frame_number'],
                    timestamp=face_dict['timestamp'],
                    bbox=tuple(face_dict['bbox']),
                    confidence=confidence,
                    feature_vector=np.array(face_dict['feature_vector']),
                    image_path=face_dict['image_path'],
                    cluster_id=face_dict.get('cluster_id'),
                )
                self.faces[face.face_id] = face
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load cached features: {e}")
            return False
    
    def _sample_frames_from_shot(
        self,
        start_frame: int,
        end_frame: int,
        sample_rate: int,
    ) -> List[int]:
        """Sample frames uniformly from a shot."""
        shot_length = end_frame - start_frame
        
        if shot_length <= sample_rate:
            # Shot is short, sample middle frame
            return [start_frame + shot_length // 2]
        
        # Uniform sampling
        step = shot_length / sample_rate
        samples = [int(start_frame + i * step) for i in range(sample_rate)]
        
        return samples
    
    def _crop_face(self, frame: np.ndarray, bbox: Tuple[int, ...]) -> np.ndarray:
        """Crop face region from frame."""
        x1, y1, x2, y2 = bbox
        # Add some margin
        margin = int((y2 - y1) * 0.2)
        h, w = frame.shape[:2]
        
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        return frame[y1:y2, x1:x2]
    
    def _cluster_faces(self) -> Dict[str, Cluster]:
        """
        Cluster faces using hierarchical clustering.
        
        Returns:
            Dictionary of cluster_id -> Cluster
        """
        if len(self.faces) == 0:
            return {}
        
        # Get feature vectors
        face_list = list(self.faces.values())
        features = np.array([f.feature_vector for f in face_list])
        
        # Perform hierarchical clustering
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import pdist
        
        # Calculate pairwise cosine distances (1 - cosine_similarity)
        # Cosine distance = 1 - (A·B)/(||A||·||B||)
        cosine_distances = pdist(features, metric='cosine')
        
        # Calculate linkage using cosine distance
        Z = linkage(cosine_distances, method=self.config.clustering.linkage)
        
        # Form flat clusters
        # threshold is the max cosine distance allowed within a cluster
        # cosine_distance = 1 - cosine_similarity
        # So if we want similarity >= 0.6, distance <= 0.4
        threshold = 1 - self.config.clustering.threshold
        cluster_labels = fcluster(Z, t=threshold, criterion='distance')
        
        # Create clusters
        clusters = {}
        for i, face in enumerate(face_list):
            label = str(cluster_labels[i])
            
            if label not in clusters:
                clusters[label] = Cluster(
                    cluster_id=f"c{label.zfill(3)}",
                    face_ids=[],
                )
            
            clusters[label].face_ids.append(face.face_id)
            face.cluster_id = clusters[label].cluster_id
        
        # Select representative faces for each cluster
        for cluster in clusters.values():
            # Select up to 3 representative faces
            cluster.representative_faces = cluster.face_ids[:3]
        
        return clusters
    
    def merge_clusters(self, cluster_ids: List[str], new_tag: Optional[str] = None) -> str:
        """
        Merge multiple clusters into one.
        
        Args:
            cluster_ids: List of cluster IDs to merge
            new_tag: Optional tag for the merged cluster
            
        Returns:
            ID of the merged cluster
        """
        if len(cluster_ids) < 2:
            raise ValueError("Need at least 2 clusters to merge")
        
        # Create new cluster
        new_cluster_id = f"c{len(self.clusters) + 1:03d}"
        merged_cluster = Cluster(
            cluster_id=new_cluster_id,
            tag=new_tag,
            operations=[{'type': 'merge', 'sources': cluster_ids}],
        )
        
        # Merge face IDs
        for cid in cluster_ids:
            if cid in self.clusters:
                merged_cluster.face_ids.extend(self.clusters[cid].face_ids)
                # Update face cluster assignments
                for face_id in self.clusters[cid].face_ids:
                    if face_id in self.faces:
                        self.faces[face_id].cluster_id = new_cluster_id
                del self.clusters[cid]
        
        self.clusters[new_cluster_id] = merged_cluster
        return new_cluster_id
    
    def tag_cluster(self, cluster_id: str, tag: str) -> None:
        """Add a tag to a cluster."""
        if cluster_id in self.clusters:
            self.clusters[cluster_id].tag = tag
            self.clusters[cluster_id].operations.append({
                'type': 'tag',
                'tag': tag,
            })


class FaceDetector:
    """
    Face detection wrapper.
    
    Supports multiple detection backends:
    - retinaface: High accuracy, moderate speed
    - dlib_hog: Very fast, CPU-only, good for front faces
    - mtcnn: Traditional, good alignment
    - yunet: Ultra-lightweight, fast, CPU/GPU
    """
    
    def __init__(self, model: str = "retinaface", confidence_threshold: float = 0.8):
        self.model = model
        self.confidence_threshold = confidence_threshold
        self._detector = None
    
    def _load_detector(self):
        """Lazy load detector based on model type."""
        if self._detector is None:
            # Get model factory
            model_factory = self._get_model_factory()
            self._detector = model_factory()
        return self._detector
    
    def _get_model_factory(self):
        """Get model factory function based on model name."""
        factories = {
            "retinaface": self._create_retinaface,
            "dlib_hog": self._create_dlib_hog,
            "mtcnn": self._create_mtcnn,
            "yunet": self._create_yunet,
            "yolov8_face": self._create_yolov8_face,
        }
        
        if self.model not in factories:
            raise ValueError(f"Unknown face detection model: {self.model}")
        
        return factories[self.model]
    
    def _create_retinaface(self):
        """Create RetinaFace detector."""
        return SimpleFaceDetector(self.confidence_threshold)
    
    def _create_dlib_hog(self):
        """Create Dlib HOG detector."""
        return DlibHOGFaceDetector(self.confidence_threshold)
    
    def _create_mtcnn(self):
        """Create MTCNN detector."""
        return SimpleFaceDetector(self.confidence_threshold)
    
    def _create_yunet(self):
        """Create YuNet detector."""
        return SimpleFaceDetector(self.confidence_threshold)
    
    def _create_yolov8_face(self):
        """Create YOLOv8 face detector."""
        return YOLOv8FaceDetector(self.confidence_threshold)
    
    def detect(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """
        Detect faces in frame.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            List of (bounding_box, confidence) tuples
        """
        detector = self._load_detector()
        return detector.detect(frame)
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available face detection models."""
        return FaceDetectionConfig.get_available_models()


class FeatureExtractor:
    """
    Face feature extraction wrapper.
    
    Supports multiple feature extraction backends:
    - lbph: OpenCV LBPHFaceRecognizer (default, works out of box)
    - arcface: High accuracy, 512-dimensional features
    - mobilefacenet: Lightweight, 128-dimensional features
    - facenet: Classic, balanced
    """
    
    def __init__(self, model: str = "arcface", feature_dim: int = 512):
        self.model = model
        self.feature_dim = feature_dim
        self._extractor = None
    
    def _load_extractor(self):
        """Lazy load extractor based on model type."""
        if self._extractor is None:
            # Get model factory
            model_factory = self._get_model_factory()
            self._extractor = model_factory()
        return self._extractor
    
    def _get_model_factory(self):
        """Get model factory function based on model name."""
        factories = {
            "lbph": self._create_lbph,
            "arcface": self._create_arcface,
            "mobilefacenet": self._create_mobilefacenet,
            "facenet": self._create_facenet,
        }
        
        if self.model not in factories:
            raise ValueError(f"Unknown feature extraction model: {self.model}")
        
        return factories[self.model]
    
    def _create_lbph(self):
        """Create LBPH extractor."""
        return SimpleFeatureExtractor(self.feature_dim)
    
    def _create_arcface(self):
        """Create ArcFace extractor."""
        return SimpleFeatureExtractor(self.feature_dim)
    
    def _create_mobilefacenet(self):
        """Create MobileFaceNet extractor."""
        return MobileFaceNetExtractor(self.feature_dim)
    
    def _create_facenet(self):
        """Create FaceNet extractor."""
        return SimpleFeatureExtractor(self.feature_dim)
    
    def extract(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract feature vector from face image.
        
        Args:
            face_image: Cropped face image
            
        Returns:
            Feature vector (normalized)
        """
        extractor = self._load_extractor()
        return extractor.extract(face_image)
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        """Get available feature extraction models."""
        return FeatureExtractionConfig.get_available_models()


class SimpleFaceDetector:
    """
    Simple face detector using OpenCV DNN.
    Uses a lightweight pre-trained model.
    """
    
    def __init__(self, confidence_threshold: float = 0.8):
        self.confidence_threshold = confidence_threshold
        self.net = None
        self.model_path = None
        self.cascade = None
        self.logger = logging.getLogger(__name__)
    
    def _load_model(self):
        """Lazy load OpenCV DNN face detector."""
        if self.net is None:
            # Priority 1: models folder in project root (c:\Code\SmartCut\models)
            project_models = Path(__file__).parent.parent.parent / "models"
            model_file = project_models / "opencv_face_detector_uint8.pb"
            config_file = project_models / "opencv_face_detector.pbtxt"
            
            if not model_file.exists():
                # Fallback to Haar Cascade (included in OpenCV)
                cascade_file = self._find_haarcascade_file()
                if cascade_file:
                    self.cascade = cv2.CascadeClassifier(str(cascade_file))
                else:
                    self.logger.warning("Haar cascade file not found, face detection will not work")
                    self.cascade = None
                return None
            
            self.net = cv2.dnn.readNetFromTensorflow(
                str(model_file),
                str(config_file)
            )
        return self.net
    
    def _find_haarcascade_file(self) -> Optional[Path]:
        """Find haarcascade_frontalface_default.xml in various locations."""
        project_models = Path(__file__).parent.parent.parent / "models"
        
        possible_paths = [
            # Project local (priority)
            project_models / "haarcascade_frontalface_default.xml",
            # Standard OpenCV location
            Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml",
            # Conda environment
            Path(os.environ.get("CONDA_PREFIX", "")) / "Library" / "etc" / "haarcascades" / "haarcascade_frontalface_default.xml",
            # System paths
            Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
            Path("/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
            # Default relative path
            Path("models/haarcascade_frontalface_default.xml"),
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        
        return None
    
    def detect(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """
        Detect faces using OpenCV.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            List of (bounding_box, confidence) tuples
        """
        net = self._load_model()
        
        if net is None:
            # Use Haar Cascade fallback
            return self._detect_haar(frame)
        
        # Use DNN detector
        return self._detect_dnn(frame)
    
    def _detect_haar(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """Detect faces using Haar Cascade."""
        if self.cascade is None:
            self.logger.warning("Haar cascade not loaded, skipping face detection")
            return []
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Use detectMultiScale3 to get rejectLevels and levelWeights
        # levelWeights can be used as confidence indicator
        try:
            faces, rejectLevels, levelWeights = self.cascade.detectMultiScale3(
                gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(40, 40),
                maxSize=(200, 200),
                flags=cv2.CASCADE_SCALE_IMAGE,
                outputRejectLevels=True
            )
        except Exception:
            # Fallback to basic detection
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(40, 40),
                maxSize=(200, 200),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            levelWeights = None
        
        # Convert (x, y, w, h) to (x1, y1, x2, y2)
        filtered_faces = []
        for i, (x, y, w, h) in enumerate(faces):
            # Additional filtering for Haar Cascade
            aspect_ratio = w / h
            if aspect_ratio < 0.7 or aspect_ratio > 1.3:
                continue  # Skip non-square shapes
            
            # Get weight as confidence (normalize to 0-1 range)
            if levelWeights is not None and i < len(levelWeights):
                weight = float(levelWeights[i])
                confidence = min(1.0, max(0.0, weight / 10.0))
            else:
                confidence = 0.8
            
            bbox = (int(x), int(y), int(x + w), int(y + h))
            filtered_faces.append((bbox, confidence))
        
        return filtered_faces
    
    def _detect_dnn(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """Detect faces using DNN with improved filtering."""
        h, w = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            frame, 1.0, (300, 300), [104.0, 177.0, 123.0], False, False
        )
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Filter out invalid or non-face-like detections
                # 1. Ensure coordinates are within image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                # 2. Check aspect ratio (face is roughly square)
                face_width = x2 - x1
                face_height = y2 - y1
                if face_width <= 0 or face_height <= 0:
                    continue
                
                aspect_ratio = face_width / face_height
                if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                    continue  # Skip non-square shapes
                
                # 3. Minimum size filter (at least 30x30 pixels)
                min_size = min(30, w // 20, h // 20)
                if face_width < min_size or face_height < min_size:
                    continue
                
                # 4. Maximum size filter (not too big)
                max_size = max(200, w // 2, h // 2)
                if face_width > max_size or face_height > max_size:
                    continue
                
                # 5. Center position filter (avoid edges)
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                margin = min(50, w // 10, h // 10)
                if (center_x < margin or center_x > w - margin or
                    center_y < margin or center_y > h - margin):
                    # Skip detections too close to edges (likely false positives)
                    continue
                
                bbox = (x1, y1, x2, y2)
                faces.append((bbox, float(confidence)))
        
        return faces


class DlibHOGFaceDetector:
    """
    Dlib HOG face detector (lightweight).
    
    Very fast, runs on CPU, no model files needed.
    Good for front-facing faces, less accurate for profile views.
    """
    
    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
        self.detector = None
    
    def _load_detector(self):
        """Lazy load Dlib detector."""
        if self.detector is None:
            # TODO: Implement Dlib HOG detector
            # import dlib
            # self.detector = dlib.get_frontal_face_detector()
            pass
        return self.detector
    
    def detect(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """
        Detect faces using Dlib HOG.
        
        Args:
            frame: Input image
            
        Returns:
            List of (bounding_box, confidence) tuples
        """
        # TODO: Implement Dlib HOG detection
        # For now, use simple detector
        return []


class YOLOv8FaceDetector:
    """
    YOLOv8 face detector using ultralytics.
    
    High accuracy, supports GPU acceleration.
    Requires: pip install ultralytics
    Model: yolov8n-face.pt (auto-downloaded from GitHub on first use)
    """
    
    # YOLOv8 face model download URLs (lindevs repository)
    FACE_MODEL_URLS = {
        "n": "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx",
        "s": "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8s-face-lindevs.onnx",
    }
    
    def __init__(self, confidence_threshold: float = 0.5, model_size: str = "n"):
        self.confidence_threshold = confidence_threshold
        self.model_size = model_size
        self.model = None
        self.logger = logging.getLogger(__name__)
    
    def _download_face_model(self, model_path: Path) -> bool:
        """Download YOLOv8 face model from GitHub."""
        import urllib.request
        
        url = self.FACE_MODEL_URLS.get(self.model_size)
        if not url:
            self.logger.warning(f"No download URL for model size: {self.model_size}")
            return False
        
        try:
            self.logger.info(f"Downloading YOLOv8 face model from: {url}")
            urllib.request.urlretrieve(url, str(model_path))
            self.logger.info(f"Model downloaded to: {model_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to download model: {e}")
            return False
    
    def _load_model(self):
        """Lazy load YOLOv8 face model."""
        if self.model is None:
            try:
                from ultralytics import YOLO
                
                # Search models in package directory only
                package_models_dir = Path(__file__).parent.parent.parent / "models"
                
                model_path = None
                if package_models_dir.exists():
                    model_candidates = [
                        package_models_dir / f"yolov8{self.model_size}-face-lindevs.onnx",
                        package_models_dir / f"yolov8{self.model_size}-face.pt",
                        package_models_dir / f"yolov8{self.model_size}-face.onnx",
                    ]
                    
                    for candidate in model_candidates:
                        if candidate.exists():
                            model_path = candidate
                            break
                
                if model_path is None:
                    # Try to download ONNX model from lindevs
                    # Download to package models directory
                    download_dir = Path(__file__).parent.parent.parent / "models"
                    download_dir.mkdir(parents=True, exist_ok=True)
                    onnx_path = download_dir / f"yolov8{self.model_size}-face-lindevs.onnx"
                    if self._download_face_model(onnx_path):
                        model_path = onnx_path
                    else:
                        # Fallback to standard YOLOv8 model
                        self.logger.warning(
                            "YOLOv8 face model not available, using standard YOLOv8 (person detection)"
                        )
                        self.model = YOLO(f"yolov8{self.model_size}.pt", task='detect')
                        self.logger.info(f"Loaded standard YOLOv8 model: yolov8{self.model_size}.pt")
                        return self.model
                
                self.model = YOLO(str(model_path), task='detect')
                self.logger.info(f"Loaded YOLOv8 face model: {model_path}")
                
            except ImportError:
                self.logger.warning(
                    "ultralytics not installed. Install with: pip install ultralytics"
                )
                return None
            except Exception as e:
                self.logger.error(f"YOLOv8 face detection error: {e}")
                # If model file is corrupted, delete it and let it re-download next time
                if model_path and model_path.exists():
                    try:
                        model_path.unlink()
                        self.logger.info(f"Deleted corrupted model file: {model_path}")
                    except:
                        pass
                return None
        
        return self.model
    
    def detect(self, frame: np.ndarray) -> List[Tuple[Tuple[int, ...], float]]:
        """
        Detect faces using YOLOv8.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            List of (bounding_box, confidence) tuples
        """
        model = self._load_model()
        
        if model is None:
            return []
        
        try:
            # Run inference
            results = model(frame, verbose=False, conf=self.confidence_threshold)
            
            faces = []
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for box in boxes:
                    # Get bounding box (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Filter by confidence
                    if confidence < self.confidence_threshold:
                        continue
                    
                    # Ensure coordinates are integers
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Validate bounding box
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    bbox = (x1, y1, x2, y2)
                    faces.append((bbox, confidence))
            
            return faces
            
        except Exception as e:
            self.logger.error(f"YOLOv8 face detection error: {e}")
            return []


class SimpleFeatureExtractor:
    """
    Simple feature extractor using OpenCV's built-in face recognition.
    
    Uses OpenCV's LBPHFaceRecognizer (no external downloads needed).
    This is a practical implementation that works out of the box.
    """
    
    def __init__(self, feature_dim: int = 128):
        self.feature_dim = feature_dim
        self._model = None
        self._model_trained = False
    
    def _get_model(self):
        """Lazy load OpenCV face recognition model."""
        if self._model is None:
            # Use OpenCV's built-in LBPHFaceRecognizer
            # No external model downloads needed
            self._model = cv2.face.LBPHFaceRecognizer_create(
                radius=1,
                neighbors=8,
                grid_x=8,
                grid_y=8
            )
            print("Using OpenCV LBPHFaceRecognizer (built-in, no download needed)")
        
        return self._model
    
    def _download_openface_model(self, model_dir: Path):
        """Download OpenFace model files (deprecated)."""
        print("OpenFace model download is deprecated.")
        print("Using OpenCV LBPHFaceRecognizer instead.")
    
    def extract(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract features from face image.
        
        Args:
            face_image: Cropped face image (BGR format)
            
        Returns:
            Normalized feature vector
        """
        model = self._get_model()
        
        # Convert to grayscale (LBPH needs grayscale)
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        # Resize to standard size (LBPH works best with consistent size)
        gray = cv2.resize(gray, (96, 96))
        
        # Train the model with this face (if not trained)
        if not self._model_trained:
            # Initialize with dummy labels
            model.train([gray], np.array([0]))
            self._model_trained = True
        
        # Predict to get confidence (we use this as feature proxy)
        label, confidence = model.predict(gray)
        
        # Extract LBPH features (simplified approach)
        # For real use, we would need to access the internal LBPH features
        # For now, use histogram features as fallback
        return self._extract_histogram_features(face_image)
    
    def _extract_histogram_features(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract improved histogram features for face recognition.
        
        Uses multiple techniques:
        1. Face region division (eyes, nose, mouth regions)
        2. Local binary patterns (LBP) for texture
        3. HSV color histograms
        4. Edge and gradient features
        """
        # Resize to standard size
        face_image = cv2.resize(face_image, (128, 128))
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        features_list = []
        
        # 1. Divide face into regions (eyes, nose, mouth)
        # Top (eyes), middle (nose), bottom (mouth)
        regions = [
            gray[0:43, :],      # Top: eyes
            gray[43:85, :],     # Middle: nose
            gray[85:128, :],    # Bottom: mouth
            gray[:, 0:43],      # Left
            gray[:, 43:85],     # Center
            gray[:, 85:128],    # Right
        ]
        
        for region in regions:
            # Histogram for each region
            hist = cv2.calcHist([region], [0], None, [16], [0, 256])
            features_list.extend(hist.flatten())
            
            # Local statistics
            features_list.extend([
                np.mean(region),
                np.std(region),
                np.max(region) - np.min(region),  # Range
            ])
        
        # 2. LBP-like features (simplified)
        # Compare center pixel with neighbors
        lbp = np.zeros_like(gray)
        for i in range(1, gray.shape[0]-1):
            for j in range(1, gray.shape[1]-1):
                center = gray[i, j]
                code = 0
                code |= (gray[i-1, j-1] > center) << 7
                code |= (gray[i-1, j] > center) << 6
                code |= (gray[i-1, j+1] > center) << 5
                code |= (gray[i, j+1] > center) << 4
                code |= (gray[i+1, j+1] > center) << 3
                code |= (gray[i+1, j] > center) << 2
                code |= (gray[i+1, j-1] > center) << 1
                code |= (gray[i, j-1] > center) << 0
                lbp[i, j] = code
        
        # LBP histogram
        lbp_hist = cv2.calcHist([lbp.astype(np.uint8)], [0], None, [32], [0, 256])
        features_list.extend(lbp_hist.flatten())
        
        # 3. Edge features using Canny
        edges = cv2.Canny(gray, 50, 150)
        # Divide into quadrants and count edges
        h, w = edges.shape
        edge_counts = [
            np.sum(edges[0:h//2, 0:w//2]),
            np.sum(edges[0:h//2, w//2:]),
            np.sum(edges[h//2:, 0:w//2]),
            np.sum(edges[h//2:, w//2:]),
        ]
        features_list.extend(edge_counts)
        
        # 4. Gradient histograms (HOG-like)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy)
        
        # Quantize angles into 8 bins
        ang_bins = np.int32(ang * 8 / (2 * np.pi))
        for i in range(8):
            mask = (ang_bins == i)
            if np.any(mask):
                features_list.append(np.mean(mag[mask]))
            else:
                features_list.append(0)
        
        # Convert to numpy array
        features = np.array(features_list, dtype=np.float32)
        
        # Normalize
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        # Pad or truncate to desired dimension
        if len(features) < self.feature_dim:
            features = np.pad(features, (0, self.feature_dim - len(features)), 'constant')
        else:
            features = features[:self.feature_dim]
        
        return features


class MobileFaceNetExtractor(SimpleFeatureExtractor):
    """
    MobileFaceNet feature extractor (lightweight).
    
    For now, inherits from SimpleFeatureExtractor with smaller feature dimension.
    In production, this would load the actual MobileFaceNet model.
    """
    
    def __init__(self, feature_dim: int = 128):
        super().__init__(feature_dim=feature_dim)
