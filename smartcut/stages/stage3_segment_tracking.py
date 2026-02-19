"""
Stage 3: Segment Tracking

Finds all appearances of a target person in the video.
Uses face feature matching to locate segments where the target appears.
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import logging
import json
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Tuple, List, Optional

from smartcut.core.base_stage import BaseStage, StageResult
from smartcut.core.config import Stage3Config
from smartcut.stages.stage2_person_discovery import FeatureExtractor
from smartcut.utils.video_utils import get_video_info, extract_frames_batch
from smartcut.utils.timecode_utils import frame_to_timecode, frame_to_seconds
from smartcut.utils.file_utils import load_json, safe_write_json


@dataclass
class Segment:
    """Represents a video segment where target person appears."""
    segment_id: int
    start_frame: int
    end_frame: int
    fps: float
    confidence: float
    
    @property
    def start_time(self) -> float:
        """Start time in seconds."""
        return frame_to_seconds(self.start_frame, self.fps)
    
    @property
    def end_time(self) -> float:
        """End time in seconds."""
        return frame_to_seconds(self.end_frame, self.fps)
    
    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return self.end_time - self.start_time
    
    @property
    def frame_count(self) -> int:
        """Number of frames in segment."""
        return self.end_frame - self.start_frame
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        start_frame = self.start_frame
        end_frame = self.end_frame
        
        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
        
        start_time = frame_to_timecode(start_frame, self.fps, format="ffmpeg")
        end_time = frame_to_timecode(end_frame, self.fps, format="ffmpeg")
        
        duration = (end_frame - start_frame) / self.fps
        frame_count = end_frame - start_frame
        
        return {
            'segment_id': self.segment_id,
            'start_time': start_time,
            'end_time': end_time,
            'duration': round(duration, 3),
            'frame_count': frame_count,
            'confidence': round(self.confidence, 3),
        }


class Stage3SegmentTracking(BaseStage):
    """
    Stage 3: Track target person and find all their segments.
    
    Two modes:
    - Full mode: Scan entire video, match faces to target
    - Quick mode: Use Stage 2 clustering results directly
    """
    
    def __init__(self, config: Stage3Config, logger: Optional[logging.Logger] = None, cache_config: Optional[Any] = None):
        super().__init__(config, logger)
        self.config = config
        self._feature_extractor = None
        self._face_detector = None
        self._stage2_dir = None
        self.cache_config = cache_config
    
    def process(
        self,
        video_path: str,
        target_cluster_ids: Optional[List[str]] = None,
        target_cluster_id: Optional[str] = None,  # Deprecated, use target_cluster_ids
        target_folder: Optional[str] = None,
        stage2_output_dir: Optional[str] = None,
        shots_file: Optional[str] = None,
        mode: str = "full",
        output_path: Optional[str] = None,
        num_workers: Optional[int] = None,
        feature_model: str = "mobilefacenet",
        force: bool = False,
        matches_cache_path: Optional[str] = None,
    ) -> StageResult:
        """
        Find all segments containing the target person.
        
        Args:
            video_path: Path to input video
            target_cluster_ids: List of target person cluster IDs (from stage 2)
            target_cluster_id: Single cluster ID (deprecated, use target_cluster_ids)
            target_folder: Folder containing face images as template
            stage2_output_dir: Directory containing Stage 2 outputs
            shots_file: Optional path to shots.json for shot-by-shot processing
            mode: 'full' for complete scan, 'quick' for cluster-based
            output_path: Optional path to save intermediate results
            num_workers: Number of parallel workers (None=auto, 0=sequential)
            feature_model: Feature extraction model name
            
        Returns:
            StageResult containing segments data
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            return StageResult(
                success=False,
                errors=[f"Video file not found: {video_path}"]
            )
        
        # Check if frame extraction is needed (stage1 should have done this, but ensure it exists)
        self._frames_dir = None
        if self.cache_config and getattr(self.cache_config, 'extract_frames', False):
            frames_dir = getattr(self.cache_config, 'frames_dir', 'frames/')
            frames_dir = Path(frames_dir)
            
            # Handle relative paths - resolve relative to current working directory (project folder)
            if not frames_dir.is_absolute():
                frames_dir = Path.cwd() / frames_dir
            
            # Check if cache exists and is valid (same logic as stage1)
            video_info = get_video_info(str(video_path))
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
                        self._frames_dir = str(frames_dir)
                except Exception:
                    pass
            
            if not cache_valid:
                # Need to extract frames first
                self.logger.info(f"Extracting frames to {frames_dir} for stage3...")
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
                    self._frames_dir = str(frames_dir)
                except Exception as e:
                    self.logger.warning(f"Failed to extract frames: {e}")
        
        # Get target features
        # Support multiple clusters
        if target_cluster_ids is None and target_cluster_id:
            # Backward compatibility: convert single to list
            target_cluster_ids = [target_cluster_id]
        
        if target_folder:
            target_features = self._get_features_from_folder(target_folder, feature_model)
            if len(target_features) == 0:
                return StageResult(
                    success=False,
                    errors=[f"No valid face images found in folder: {target_folder}"]
                )
            target_name = Path(target_folder).name
        elif target_cluster_ids:
            # Process multiple clusters - combine features from all
            all_target_features = []
            all_target_features_per_cluster = []  # Track features per cluster
            all_target_names = []
            
            if not stage2_output_dir:
                return StageResult(
                    success=False,
                    errors=["stage2_output_dir is required when using target_cluster_ids"]
                )
            stage2_dir = Path(stage2_output_dir)
            self._stage2_dir = stage2_dir
            
            # Load Stage 2 data
            try:
                clusters_data = load_json(stage2_dir / "clusters.json")
                features_data = load_json(stage2_dir / "features.json")
            except FileNotFoundError as e:
                return StageResult(success=False, errors=[str(e)])
            
            # Get features from each cluster
            for target_cluster_id in target_cluster_ids:
                target_cluster = None
                for cluster in clusters_data.get('clusters', []):
                    if cluster['cluster_id'] == target_cluster_id:
                        target_cluster = cluster
                        break
                
                if target_cluster is None:
                    self.logger.warning(f"Target cluster {target_cluster_id} not found, skipping")
                    continue
                
                cluster_features = self._get_target_features(
                    target_cluster['face_ids'],
                    features_data['faces']
                )
                
                if len(cluster_features) > 0:
                    all_target_features_per_cluster.append(cluster_features)
                    all_target_features.extend(cluster_features)
                    tag = target_cluster.get('tag')
                    if tag:
                        all_target_names.append(tag)
                    else:
                        all_target_names.append(target_cluster_id)
            
            if len(all_target_features) == 0:
                return StageResult(
                    success=False,
                    errors=["No feature vectors found for any target cluster"]
                )
            
            target_features = all_target_features
            target_name = "+".join(all_target_names) if all_target_names else "unknown"
            self.logger.info(f"Tracking {len(target_cluster_ids)} targets: {target_name}")
            
            # Create cluster->features mapping for multi-cluster matching
            self._cluster_features_dict = {}
            current_idx = 0
            for i, cluster_id in enumerate(target_cluster_ids):
                cluster_size = len(all_target_features_per_cluster[i])
                self._cluster_features_dict[cluster_id] = all_target_features[current_idx:current_idx + cluster_size]
                current_idx += cluster_size
        else:
            return StageResult(
                success=False,
                errors=["Either target_cluster_ids or target_folder must be specified"]
            )
        
        self.logger.info(f"Tracking target: {target_name} ({len(target_features)} template faces)")
        
        # Get video info
        video_info = get_video_info(str(video_path))
        fps = video_info['fps']
        total_frames = video_info['frame_count']
        
        # Check for existing segments and determine resume point
        resume_from_shot = 0
        if not force and shots_file and output_path and os.path.exists(output_path):
            try:
                existing_data = load_json(output_path)
                if existing_data.get('mode') == 'shot_by_shot' and 'processed_shots' in existing_data:
                    resume_from_shot = existing_data['processed_shots']
                    self.logger.info(f"Found existing segments.json, resuming from shot {resume_from_shot + 1}")
            except Exception:
                pass
        
        # Find segments based on mode and shots_file
        all_matches = None
        
        # Force mode: ignore cache, delete and re-scan
        if force and matches_cache_path and os.path.exists(matches_cache_path):
            try:
                os.remove(matches_cache_path)
                self.logger.info(f"Force mode: deleted existing cache")
            except Exception as e:
                self.logger.warning(f"Failed to delete cache: {e}")
        
        if matches_cache_path and os.path.exists(matches_cache_path):
            self.logger.info(f"Loading matches from cache: {matches_cache_path}")
            try:
                cache_data = load_json(matches_cache_path)
                cached_clusters = cache_data.get('target_clusters', [])
                current_cluster = target_cluster_id if target_cluster_id else (target_cluster_ids[0] if target_cluster_ids else None)
                
                if current_cluster and cached_clusters and current_cluster not in cached_clusters:
                    self.logger.warning(f"Cache target_clusters {cached_clusters} don't match current {current_cluster}, will re-scan")
                    all_matches = None
                else:
                    all_matches = cache_data.get('matches', [])
                    if len(all_matches) == 0:
                        self.logger.warning("Cache is empty, will re-scan video")
                        all_matches = None
                    else:
                        self.logger.info(f"Loaded {len(all_matches)} matches from cache")
            except Exception as e:
                self.logger.warning(f"Failed to load cache: {e}")
                all_matches = None
        
        segments = []
        
        if all_matches is not None:
            self.logger.info("Using cached matches to filter segments")
            threshold = self.config.matching.threshold
            filtered = [m for m in all_matches if m.get('confidence', 0) >= threshold]
            self.logger.info(f"Filtered {len(filtered)}/{len(all_matches)} matches above threshold {threshold}")
            
            if filtered:
                fps_value = fps
                segments = self._create_segments_from_matches_list(filtered, fps_value)
                self.logger.info(f"Created {len(segments)} segments from cache")
        elif matches_cache_path:
            self.logger.info("No cache found, will scan video and save all matches")
        
        # Resume tracking: pass cached matches to continue from where we left off
        cached_matches = all_matches if all_matches is not None else []
        
        if not segments:
            if shots_file:
                self.logger.info(f"Processing shot-by-shot with shots from: {shots_file}")
                segments = self._find_segments_by_shots(
                    str(video_path),
                    target_features,
                    shots_file,
                    fps,
                    output_path=output_path,
                    num_workers=num_workers,
                    feature_model=feature_model,
                    resume_from_shot=resume_from_shot,
                    matches_cache_path=matches_cache_path,
                    existing_matches=cached_matches,
                    target_cluster_id=target_cluster_id,
                )
            elif mode == "quick" and target_cluster_id:
                self.logger.info("Using quick mode (cluster-based)")
                segments = self._find_segments_quick(
                    target_cluster['face_ids'],
                    features_data['faces'],
                    fps,
                )
            else:
                if not target_cluster_id:
                    self.logger.warning("Quick mode requires cluster data, using full mode instead")
                self.logger.info("Using full mode (complete scan)")
                segments = self._find_segments_full(
                    str(video_path),
                    target_features,
                    target_cluster_ids,
                    fps,
                    total_frames,
                    matches_cache_path if not force else None,
                    frames_dir=self._frames_dir,
                )
        
        # Filter and merge segments
        segments = self._filter_segments(segments)
        segments = self._merge_adjacent_segments(segments)
        
        # Final normalization to ensure no negative durations
        final_segments = []
        for seg in segments:
            start_f, end_f = seg.start_frame, seg.end_frame
            if start_f > end_f:
                start_f, end_f = end_f, start_f
            final_segments.append(Segment(
                segment_id=seg.segment_id,
                start_frame=start_f,
                end_frame=end_f,
                fps=seg.fps,
                confidence=seg.confidence,
            ))
        segments = final_segments
        
        self.logger.info(f"Found {len(segments)} segments")
        
        # Prepare output
        total_duration = sum(s.duration for s in segments)
        
        # Determine target cluster IDs for output
        output_cluster_ids = target_cluster_ids if target_cluster_ids else (
            [target_cluster_id] if target_cluster_id else []
        )
        
        output_data = {
            'version': '1.0',
            'target_type': 'folder' if target_folder else 'cluster',
            'target_clusters': output_cluster_ids,
            'target_folder': target_folder,
            'target_name': target_name,
            'mode': mode,
            'total_segments': len(segments),
            'total_duration': round(total_duration, 3),
            'video_info': video_info,
            'segments': [seg.to_dict() for seg in segments],
            'filter_params': {
                'min_duration': self.config.filtering.min_duration,
                'similarity_threshold': self.config.matching.threshold,
            },
        }
        
        return StageResult(
            success=True,
            data=output_data,
            metadata={
                'mode': mode,
                'total_segments': len(segments),
                'total_duration': total_duration,
            }
        )
    
    def _get_target_features(
        self,
        target_face_ids: List[str],
        all_faces: List[Dict[str, Any]],
    ) -> List[np.ndarray]:
        """Extract feature vectors for target faces."""
        features = []
        face_dict = {f['face_id']: f for f in all_faces}
        
        for face_id in target_face_ids:
            if face_id in face_dict:
                feature = face_dict[face_id].get('feature_vector')
                if feature is not None:
                    features.append(np.array(feature))
        
        return features
    
    def _get_features_from_folder(
        self,
        folder_path: str,
        feature_model: str = "mobilefacenet",
    ) -> List[np.ndarray]:
        """Extract feature vectors from face images in a folder."""
        import cv2
        from pathlib import Path
        
        folder = Path(folder_path)
        if not folder.exists():
            self.logger.error(f"Folder not found: {folder_path}")
            return []
        
        supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = [f for f in folder.iterdir() if f.suffix.lower() in supported_extensions]
        
        if not image_files:
            self.logger.error(f"No image files found in: {folder_path}")
            return []
        
        self.logger.info(f"Extracting features from {len(image_files)} images...")
        
        feature_extractor = FeatureExtractor(model=feature_model)
        
        features = []
        for img_file in image_files:
            img = cv2.imread(str(img_file))
            if img is None:
                self.logger.warning(f"Failed to read image: {img_file}")
                continue
            
            feature = feature_extractor.extract(img)
            if feature is not None:
                features.append(feature)
        
        self.logger.info(f"Extracted {len(features)} features from {len(image_files)} images")
        return features
    
    def _find_segments_quick(
        self,
        target_face_ids: List[str],
        all_faces: List[Dict[str, Any]],
        fps: float,
    ) -> List[Segment]:
        """
        Quick mode: Find segments based on Stage 2 face timestamps.
        
        This is fast but may miss faces not sampled in Stage 2.
        """
        # Get timestamps of all target faces
        face_dict = {f['face_id']: f for f in all_faces}
        timestamps = []
        
        for face_id in target_face_ids:
            if face_id in face_dict:
                face = face_dict[face_id]
                timestamps.append({
                    'frame': face['frame_number'],
                    'timestamp': face['timestamp'],
                    'confidence': 1.0,  # From clustering, assume high confidence
                })
        
        # Sort by frame
        timestamps.sort(key=lambda x: x['frame'])
        
        if not timestamps:
            return []
        
        # Validate and fix timestamps order
        for i in range(len(timestamps) - 1):
            if timestamps[i]['frame'] > timestamps[i + 1]['frame']:
                self.logger.warning(f"Timestamp order issue at index {i}, fixing")
                timestamps.sort(key=lambda x: x['frame'])
                break
        
        # Group into segments
        segments = []
        if not timestamps:
            return segments
        
        current_seg = {
            'start_frame': timestamps[0]['frame'],
            'end_frame': timestamps[0]['frame'],
            'confidences': [timestamps[0]['confidence']],
        }
        
        merge_gap_frames = int(self.config.filtering.merge_gap * fps)
        
        for ts in timestamps[1:]:
            frame = ts['frame']
            
            if frame - current_seg['end_frame'] <= merge_gap_frames:
                # Extend current segment
                current_seg['end_frame'] = frame
                current_seg['confidences'].append(ts['confidence'])
            else:
                # Save current segment and start new one
                segments.append(Segment(
                    segment_id=len(segments) + 1,
                    start_frame=current_seg['start_frame'],
                    end_frame=current_seg['end_frame'],
                    fps=fps,
                    confidence=np.mean(current_seg['confidences']),
                ))
                current_seg = {
                    'start_frame': frame,
                    'end_frame': frame,
                    'confidences': [ts['confidence']],
                }
        
        # Don't forget the last segment
        segments.append(Segment(
            segment_id=len(segments) + 1,
            start_frame=current_seg['start_frame'],
            end_frame=current_seg['end_frame'],
            fps=fps,
            confidence=np.mean(current_seg['confidences']),
        ))
        
        return segments
    
    def _find_segments_full(
        self,
        video_path: str,
        target_features: List[np.ndarray],
        target_cluster_ids: Optional[List[str]],
        fps: float,
        total_frames: int,
        matches_cache_path: Optional[str] = None,
        frames_dir: Optional[str] = None,
    ) -> List[Segment]:
        """
        Full mode: Scan entire video and match faces.
        
        This is slower but more accurate.
        """
        face_detector = self._load_face_detector()
        feature_extractor = self._load_feature_extractor()
        
        frames_dir_path = Path(frames_dir) if frames_dir else None
        use_frame_cache = frames_dir_path and frames_dir_path.exists()
        
        if use_frame_cache:
            self.logger.info(f"Using frame cache from: {frames_dir}")
        
        import cv2
        
        matches = []
        all_matches_for_cache = []
        
        if use_frame_cache:
            for frame_num in range(total_frames):
                frame_path = frames_dir_path / f"frame_{frame_num:06d}.jpg"
                if not frame_path.exists():
                    continue
                
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    continue
                
                detections = face_detector.detect(frame)
                
                if detections:
                    for detection in detections:
                        if len(detection) >= 2:
                            bbox, conf = detection[0], detection[1]
                        else:
                            bbox = detection[0]
                        face_img = self._crop_face(frame, bbox)
                        if face_img is None:
                            continue
                        
                        feature = feature_extractor.extract(face_img)
                        similarity, cluster_info = self._match_features_with_clusters(
                            feature, target_features, target_cluster_ids
                        )
                        
                        all_matches_for_cache.append({
                            'frame': frame_num,
                            'confidence': similarity,
                            'clusters': cluster_info,
                        })
                        
                        threshold = self.config.matching.threshold
                        if similarity >= threshold:
                            matches.append({
                                'frame': frame_num,
                                'confidence': similarity,
                                'clusters': cluster_info,
                            })
                
                if (frame_num + 1) % 500 == 0:
                    self.logger.info(f"Processed {frame_num + 1}/{total_frames} frames")
        else:
            cap = cv2.VideoCapture(video_path)
            frame_num = 0
            
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    detections = face_detector.detect(frame)
                    
                    if detections:
                        for detection in detections:
                            if len(detection) >= 2:
                                bbox, conf = detection[0], detection[1]
                            else:
                                bbox = detection[0]
                            face_img = self._crop_face(frame, bbox)
                            if face_img is None:
                                continue
                            
                            feature = feature_extractor.extract(face_img)
                            similarity, cluster_info = self._match_features_with_clusters(
                                feature, target_features, target_cluster_ids
                            )
                            
                            all_matches_for_cache.append({
                                'frame': frame_num,
                                'confidence': similarity,
                                'clusters': cluster_info,
                            })
                            
                            threshold = self.config.matching.threshold
                            if similarity >= threshold:
                                matches.append({
                                    'frame': frame_num,
                                    'confidence': similarity,
                                    'clusters': cluster_info,
                                })
                    
                    frame_num += 1
                    if frame_num % 500 == 0:
                        self.logger.info(f"Processed {frame_num} frames")
            finally:
                cap.release()
        
        # Save cache
        if matches_cache_path and all_matches_for_cache:
            all_matches_sorted = sorted(all_matches_for_cache, key=lambda x: x.get('frame', 0))
            cache_data = {
                'version': '1.0',
                'target_clusters': target_cluster_ids if target_cluster_ids else [],
                'video_path': str(video_path),
                'matches': all_matches_sorted,
            }
            safe_write_json(cache_data, matches_cache_path)
            self.logger.info(f"Saved {len(all_matches_sorted)} matches to cache")
        
        # Group matches into segments
        segments = []
        if not matches:
            return segments
        
        # Sort by frame
        matches.sort(key=lambda x: x['frame'])
        
        if not matches:
            return segments
        
        # Debug: check if matches are properly sorted
        if len(matches) > 1 and matches[-1]['frame'] < matches[0]['frame']:
            self.logger.error(f"Matches not sorted! First: {matches[0]['frame']}, Last: {matches[-1]['frame']}")
        
        # Group into segments
        current_seg = {
            'start_frame': matches[0]['frame'],
            'end_frame': matches[0]['frame'],
            'confidences': [matches[0]['confidence']],
        }
        
        merge_gap_frames = int(self.config.filtering.merge_gap * fps)
        
        for match in matches[1:]:
            frame = match['frame']
            
            if frame - current_seg['end_frame'] <= merge_gap_frames:
                current_seg['end_frame'] = frame
                current_seg['confidences'].append(match['confidence'])
            else:
                segments.append(Segment(
                    segment_id=len(segments) + 1,
                    start_frame=current_seg['start_frame'],
                    end_frame=current_seg['end_frame'],
                    fps=fps,
                    confidence=np.mean(current_seg['confidences']),
                ))
                current_seg = {
                    'start_frame': frame,
                    'end_frame': frame,
                    'confidences': [match['confidence']],
                }
        
        # Last segment
        segments.append(Segment(
            segment_id=len(segments) + 1,
            start_frame=current_seg['start_frame'],
            end_frame=current_seg['end_frame'],
            fps=fps,
            confidence=np.mean(current_seg['confidences']),
        ))
        
        # Save all matches to cache
        if matches_cache_path and all_matches_for_cache:
            from smartcut.utils.file_utils import safe_write_json
            # Sort by frame number
            all_matches_sorted = sorted(all_matches_for_cache, key=lambda x: x.get('frame', 0))
            cache_data = {
                'version': '1.0',
                'target_clusters': target_cluster_ids if target_cluster_ids else [],
                'video_path': video_path,
                'matches': all_matches_sorted,
            }
            safe_write_json(cache_data, matches_cache_path)
            self.logger.info(f"Saved {len(all_matches_sorted)} matches to cache: {matches_cache_path}")
        
        return segments
    
    def _process_shot_parallel(
        self,
        args: Tuple,
    ) -> dict:
        """Process a single shot in parallel."""
        shot_id, start_frame, end_frame, video_path, target_features, target_cluster_ids, config_dict, fps = args
        
        import cv2
        from smartcut.stages.stage2_person_discovery import FeatureExtractor
        from smartcut.stages.stage2_person_discovery import FaceDetector
        
        face_detector = FaceDetector('retinaface', confidence_threshold=config_dict.get('confidence_threshold', 0.5))
        feature_extractor = FeatureExtractor(model=config_dict.get('feature_model', 'mobilefacenet'), feature_dim=config_dict.get('feature_dim', 128))
        
        cap = cv2.VideoCapture(video_path)
        matches = []
        all_matches_for_cache = []  # Save ALL matches for cache with cluster_id
        
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_num = start_frame
            
            while frame_num <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                detections = face_detector.detect(frame)
                
                for detection in detections:
                    if len(detection) >= 2:
                        bbox, conf = detection[0], detection[1]
                    else:
                        bbox = detection[0]
                        conf = 1.0
                    
                    face_img = self._crop_face(frame, bbox)
                    
                    if face_img is not None:
                        feature = feature_extractor.extract(face_img)
                        
                        if feature is not None:
                            similarity = self._match_features(feature, target_features)
                            
                            # Find all matching clusters
                            cluster_matches = []
                            
                            if target_cluster_ids and len(target_cluster_ids) > 1:
                                # Multiple clusters - calculate similarity for each
                                for cluster_id, cluster_features in self._cluster_features_dict.items():
                                    cluster_sim = self._match_features(feature, cluster_features)
                                    cluster_matches.append({
                                        'cluster_id': cluster_id,
                                        'confidence': cluster_sim,
                                    })
                                # Use the best match for threshold check
                                best_similarity = max(c['confidence'] for c in cluster_matches)
                            else:
                                # Single cluster
                                best_similarity = similarity
                                if target_cluster_ids:
                                    cluster_matches.append({
                                        'cluster_id': target_cluster_ids[0],
                                        'confidence': similarity,
                                    })
                            
                            # Save ALL matches for cache with all cluster info
                            all_matches_for_cache.append({
                                'frame': frame_num,
                                'confidence': best_similarity,
                                'clusters': cluster_matches,
                            })
                            
                            if best_similarity >= config_dict.get('threshold', 0.45):
                                matches.append({
                                    'frame': frame_num,
                                    'confidence': best_similarity,
                                    'clusters': cluster_matches,
                                })
                
                frame_num += 1
        finally:
            cap.release()
        
        if matches:
            matches.sort(key=lambda x: x['frame'])
            return {
                'shot_id': shot_id,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'has_target': True,
                'start_frame_result': matches[0]['frame'],
                'end_frame_result': matches[-1]['frame'],
                'confidence': np.mean([m['confidence'] for m in matches]),
                'all_matches_for_cache': all_matches_for_cache,
            }
        else:
            return {
                'shot_id': shot_id,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'has_target': False,
                'all_matches_for_cache': all_matches_for_cache,
            }
    
    def _find_segments_by_shots(
        self,
        video_path: str,
        target_features: List[np.ndarray],
        shots_file: str,
        fps: float,
        output_path: Optional[str] = None,
        num_workers: Optional[int] = None,
        feature_model: str = "mobilefacenet",
        resume_from_shot: int = 0,
        matches_cache_path: Optional[str] = None,
        existing_matches: Optional[List[dict]] = None,
        target_cluster_id: Optional[str] = None,
    ) -> List[Segment]:
        """
        Process video shot-by-shot, optionally in parallel.
        
        Args:
            video_path: Path to video file
            target_features: Target face feature vectors
            shots_file: Path to shots.json
            fps: Video fps
            output_path: Path to save intermediate results
            num_workers: Number of parallel workers (None = auto, 0 = sequential)
            feature_model: Feature extraction model name
            resume_from_shot: Shot index to resume from (0 = start from beginning)
            matches_cache_path: Path to save frame-level match cache
            existing_matches: Existing matches from previous run (for resume)
            target_cluster_id: Target cluster ID for cache metadata
        """
        # Convert single target_cluster_id to list for compatibility
        if target_cluster_id:
            target_cluster_ids = [target_cluster_id]
        else:
            target_cluster_ids = None
            
        from smartcut.utils.file_utils import load_json, safe_write_json
        
        shots_data = load_json(shots_file)
        shots = shots_data.get('shots', [])
        
        if not shots:
            self.logger.warning("No shots found in shots.json")
            return []
        
        num_cpus = os.cpu_count() or 4
        
        if num_workers is None:
            num_workers = max(1, num_cpus - 1)
        
        use_parallel = num_workers > 1
        
        self.logger.info(f"Processing {len(shots)} shots... (workers: {num_workers})")
        
        feature_dim = 128
        if feature_model == "arcface" or feature_model == "facenet":
            feature_dim = 512
        
        config_dict = {
            'confidence_threshold': self.config.matching.threshold,
            'threshold': self.config.matching.threshold,
            'feature_model': feature_model,
            'feature_dim': feature_dim,
        }
        
        all_segments = []
        shot_results = []
        
        # Use existing matches from caller (for resume) or load from cache
        if existing_matches is not None:
            all_matches = existing_matches
            self.logger.info(f"Using {len(all_matches)} existing matches for resume")
        else:
            all_matches = []  # For cache
            
            # Load existing matches from cache if resuming
            if matches_cache_path and os.path.exists(matches_cache_path):
                try:
                    cache_data = load_json(matches_cache_path)
                    cached_clusters = cache_data.get('target_clusters', [])
                    current_cluster = target_cluster_id if target_cluster_id else (target_cluster_ids[0] if target_cluster_ids else None)
                    
                    if current_cluster and cached_clusters and current_cluster not in cached_clusters:
                        self.logger.warning(f"Cache target_clusters {cached_clusters} don't match current {current_cluster}, will re-scan")
                        all_matches = []
                    else:
                        all_matches = cache_data.get('matches', [])
                        
                        # Add cluster info to matches if not present
                        if all_matches and len(all_matches) > 0:
                            first_match = all_matches[0]
                            if 'clusters' not in first_match:
                                self.logger.warning("Cache format incompatible, will re-scan")
                                all_matches = []
                        
                        if len(all_matches) == 0:
                            self.logger.warning("Cache is empty, will re-scan")
                            all_matches = []
                        else:
                            self.logger.info(f"Loaded {len(all_matches)} existing matches from cache")
                except Exception as e:
                    self.logger.warning(f"Failed to load cache: {e}")
                    all_matches = []
        
        if resume_from_shot > 0 and output_path and os.path.exists(output_path):
            try:
                existing_data = load_json(output_path)
                if existing_data.get('shot_results'):
                    for sr in existing_data['shot_results']:
                        if sr.get('has_target') and sr.get('segment'):
                            segment = Segment(
                                segment_id=len(all_segments) + 1,
                                start_frame=sr['segment']['start_frame'],
                                end_frame=sr['segment']['end_frame'],
                                fps=fps,
                                confidence=sr['segment']['confidence'],
                            )
                            all_segments.append(segment)
                        shot_results.append(sr)
                    self.logger.info(f"Loaded {len(shot_results)} existing results")
            except Exception:
                pass
        
        if use_parallel:
            target_features_list = [f.tolist() if isinstance(f, np.ndarray) else f for f in target_features]
            
            remaining_shots = shots[resume_from_shot:]
            
            task_args = [
                (shot.get('shot_id'), shot.get('start_frame', 0), shot.get('end_frame', 0),
                 video_path, target_features_list, target_cluster_ids, config_dict, fps)
                for shot in remaining_shots
            ]
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {executor.submit(self._process_shot_parallel, args): args[0] for args in task_args}
                
                # Handle Ctrl+C gracefully
                def signal_handler(signum, frame):
                    self.logger.info("Received interrupt signal, cancelling remaining tasks...")
                    for f in futures:
                        f.cancel()
                    executor.shutdown(wait=False)
                    raise KeyboardInterrupt("Interrupted by user")
                
                signal.signal(signal.SIGINT, signal_handler)
                
                completed = resume_from_shot
                try:
                    for future in as_completed(futures):
                        shot_id = futures[future]
                        try:
                            result = future.result()
                            
                            # Collect all matches for cache
                            if 'all_matches_for_cache' in result and result['all_matches_for_cache']:
                                all_matches.extend(result['all_matches_for_cache'])
                            
                            if result['has_target']:
                                start_f = result['start_frame_result']
                                end_f = result['end_frame_result']
                                if start_f > end_f:
                                    self.logger.warning(f"Invalid segment: start_frame ({start_f}) > end_frame ({end_f}), swapping")
                                    start_f, end_f = end_f, start_f
                                segment = Segment(
                                    segment_id=len(all_segments) + 1,
                                    start_frame=start_f,
                                    end_frame=end_f,
                                    fps=fps,
                                    confidence=result['confidence'],
                                )
                                all_segments.append(segment)
                                shot_results.append({
                                    'shot_id': result['shot_id'],
                                    'start_frame': result['start_frame'],
                                    'end_frame': result['end_frame'],
                                    'has_target': True,
                                    'segment': segment.to_dict(),
                                })
                            else:
                                shot_results.append({
                                    'shot_id': result['shot_id'],
                                    'start_frame': result['start_frame'],
                                    'end_frame': result['end_frame'],
                                    'has_target': False,
                                    'segment': None,
                                })
                            
                            completed += 1
                            self.logger.info(f"Progress: {completed}/{len(shots)} - Shot {result['shot_id']}: {'Found target' if result['has_target'] else 'No target'}")
                            
                            if output_path and completed % 10 == 0:
                                intermediate_data = {
                                    'version': '1.0',
                                    'target_cluster': target_cluster_ids[0] if target_cluster_ids else (target_cluster_id or 'unknown'),
                                    'mode': 'shot_by_shot',
                                    'total_shots': len(shots),
                                    'processed_shots': completed,
                                    'shot_results': shot_results,
                                }
                                safe_write_json(intermediate_data, output_path)
                            
                            if matches_cache_path and completed % 10 == 0 and len(all_matches) > 0:
                                all_matches_sorted = sorted(all_matches, key=lambda x: x.get('frame', 0))
                                cache_data = {
                                    'version': '1.0',
                                    'target_clusters': target_cluster_ids if target_cluster_ids else [target_cluster_id],
                                    'video_path': video_path,
                                    'matches': all_matches_sorted,
                                }
                                safe_write_json(cache_data, matches_cache_path)
                        
                        except Exception as e:
                            self.logger.error(f"Error processing shot {shot_id}: {e}")
                
                except KeyboardInterrupt:
                    self.logger.info("Interrupted by user, saving current progress...")
                    if output_path:
                        intermediate_data = {
                            'version': '1.0',
                            'target_cluster': target_cluster_ids[0] if target_cluster_ids else (target_cluster_id or 'unknown'),
                            'mode': 'shot_by_shot',
                            'total_shots': len(shots),
                            'processed_shots': completed,
                            'shot_results': shot_results,
                        }
                        safe_write_json(intermediate_data, output_path)
                    if matches_cache_path and len(all_matches) > 0:
                        all_matches_sorted = sorted(all_matches, key=lambda x: x.get('frame', 0))
                        cache_data = {
                            'version': '1.0',
                            'target_clusters': target_cluster_ids if target_cluster_ids else [target_cluster_id],
                            'video_path': video_path,
                            'matches': all_matches_sorted,
                        }
                        safe_write_json(cache_data, matches_cache_path)
                    raise
        
        else:
            import cv2
            face_detector = self._load_face_detector()
            feature_extractor = self._load_feature_extractor()
            
            cap = cv2.VideoCapture(video_path)
            
            try:
                for idx, shot in enumerate(shots):
                    if idx < resume_from_shot:
                        continue
                    
                    shot_id = shot.get('shot_id')
                    start_frame = shot.get('start_frame', 0)
                    end_frame = shot.get('end_frame', 0)
                    
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    
                    matches = []
                    frame_num = start_frame
                    
                    while frame_num <= end_frame:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        detections = face_detector.detect(frame)
                        
                        for detection in detections:
                            if len(detection) >= 2:
                                bbox, conf = detection[0], detection[1]
                            else:
                                bbox = detection[0]
                                conf = 1.0
                            
                            face_img = self._crop_face(frame, bbox)
                            
                            if face_img is not None:
                                feature = feature_extractor.extract(face_img)
                                
                                if feature is not None:
                                    similarity = self._match_features(feature, target_features)
                                    
                                    # Find all matching clusters
                                    cluster_matches = []
                                    
                                    if target_cluster_ids and len(target_cluster_ids) > 1:
                                        for cluster_id, cluster_features in self._cluster_features_dict.items():
                                            cluster_sim = self._match_features(feature, cluster_features)
                                            cluster_matches.append({
                                                'cluster_id': cluster_id,
                                                'confidence': cluster_sim,
                                            })
                                        best_similarity = max(c['confidence'] for c in cluster_matches)
                                    else:
                                        best_similarity = similarity
                                        if target_cluster_ids:
                                            cluster_matches.append({
                                                'cluster_id': target_cluster_ids[0],
                                                'confidence': similarity,
                                            })
                                    
                                    # Save ALL matches to cache with cluster info
                                    all_matches.append({
                                    'frame': frame_num,
                                    'confidence': best_similarity,
                                    'clusters': cluster_matches,
                                })
                                
                                if best_similarity >= self.config.matching.threshold:
                                    matches.append({
                                        'frame': frame_num,
                                        'confidence': best_similarity,
                                        'clusters': cluster_matches,
                                    })
                        
                        frame_num += 1
                    
                    shot_segment = self._create_segment_from_matches(matches, fps, len(all_segments) + 1)
                    
                    if shot_segment:
                        all_segments.append(shot_segment)
                        shot_results.append({
                            'shot_id': shot_id,
                            'start_frame': start_frame,
                            'end_frame': end_frame,
                            'has_target': True,
                            'segment': shot_segment.to_dict(),
                        })
                    else:
                        shot_results.append({
                            'shot_id': shot_id,
                            'start_frame': start_frame,
                            'end_frame': end_frame,
                            'has_target': False,
                            'segment': None,
                        })
                    
                    self.logger.info(f"Shot {idx+1}/{len(shots)}: {'Found target' if shot_segment else 'No target'}")
                    
                    if output_path and idx > 0 and idx % 10 == 0:
                        intermediate_data = {
                            'version': '1.0',
                            'target_cluster': target_cluster_ids[0] if target_cluster_ids else (target_cluster_id or 'unknown'),
                            'mode': 'shot_by_shot',
                            'total_shots': len(shots),
                            'processed_shots': idx + 1,
                            'shot_results': shot_results,
                        }
                        safe_write_json(intermediate_data, output_path)
                    
                    if matches_cache_path and idx > 0 and idx % 10 == 0 and len(all_matches) > 0:
                        all_matches_sorted = sorted(all_matches, key=lambda x: x.get('frame', 0))
                        cache_data = {
                            'version': '1.0',
                            'target_clusters': target_cluster_ids if target_cluster_ids else [target_cluster_id],
                            'video_path': video_path,
                            'matches': all_matches_sorted,
                        }
                        safe_write_json(cache_data, matches_cache_path)
            
            finally:
                cap.release()
        
        if matches_cache_path and all_matches is not None and len(all_matches) > 0:
            # Sort matches by frame number before saving
            all_matches_sorted = sorted(all_matches, key=lambda x: x.get('frame', 0))
            cache_data = {
                'version': '1.0',
                'target_clusters': target_cluster_ids if target_cluster_ids else [target_cluster_id],
                'video_path': video_path,
                'matches': all_matches_sorted,
            }
            safe_write_json(cache_data, matches_cache_path)
            self.logger.info(f"Saved {len(all_matches_sorted)} matches to cache: {matches_cache_path}")
        
        return all_segments
    
    def _create_segment_from_matches(
        self,
        matches: List[dict],
        fps: float,
        segment_id: int,
    ) -> Optional[Segment]:
        """Create a Segment from matches list."""
        if not matches:
            return None
        
        matches.sort(key=lambda x: x['frame'])
        
        start_frame = matches[0]['frame']
        end_frame = matches[-1]['frame']
        
        if start_frame > end_frame:
            self.logger.warning(f"Invalid segment: start_frame ({start_frame}) > end_frame ({end_frame}), swapping")
            start_frame, end_frame = end_frame, start_frame
        
        return Segment(
            segment_id=segment_id,
            start_frame=start_frame,
            end_frame=end_frame,
            fps=fps,
            confidence=np.mean([m['confidence'] for m in matches]),
        )
    
    def _create_segments_from_matches_list(
        self,
        matches: List[dict],
        fps: float,
    ) -> List[Segment]:
        """Create multiple segments from matches list, grouped by gap."""
        if not matches:
            return []
        
        matches.sort(key=lambda x: x['frame'])
        
        merge_gap_frames = int(self.config.filtering.merge_gap * fps)
        
        segments = []
        current_seg = {
            'start_frame': matches[0]['frame'],
            'end_frame': matches[0]['frame'],
            'confidences': [matches[0]['confidence']],
        }
        
        for match in matches[1:]:
            frame = match['frame']
            
            if frame - current_seg['end_frame'] <= merge_gap_frames:
                current_seg['end_frame'] = frame
                current_seg['confidences'].append(match['confidence'])
            else:
                start_f = current_seg['start_frame']
                end_f = current_seg['end_frame']
                if start_f > end_f:
                    start_f, end_f = end_f, start_f
                segments.append(Segment(
                    segment_id=len(segments) + 1,
                    start_frame=start_f,
                    end_frame=end_f,
                    fps=fps,
                    confidence=np.mean(current_seg['confidences']),
                ))
                current_seg = {
                    'start_frame': frame,
                    'end_frame': frame,
                    'confidences': [match['confidence']],
                }
        
        if current_seg['confidences']:
            start_f = current_seg['start_frame']
            end_f = current_seg['end_frame']
            if start_f > end_f:
                start_f, end_f = end_f, start_f
            segments.append(Segment(
                segment_id=len(segments) + 1,
                start_frame=start_f,
                end_frame=end_f,
                fps=fps,
                confidence=np.mean(current_seg['confidences']),
            ))
        
        return segments
    
    def _match_features(
        self,
        feature: np.ndarray,
        target_features: List[np.ndarray],
    ) -> float:
        """
        Match feature vector against target templates.
        
        Uses cosine similarity with top-k voting.
        """
        similarities = []
        
        for target in target_features:
            # Cosine similarity
            similarity = np.dot(feature, target) / (
                np.linalg.norm(feature) * np.linalg.norm(target)
            )
            similarities.append(similarity)
        
        # Top-k voting
        k = min(self.config.matching.top_k, len(similarities))
        top_k = sorted(similarities, reverse=True)[:k]
        
        return np.mean(top_k)
    
    def _match_features_with_clusters(
        self,
        feature: np.ndarray,
        target_features: List[np.ndarray],
        target_cluster_ids: Optional[List[str]],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Match feature against target and return similarity with cluster info.
        
        Returns:
            Tuple of (best_similarity, cluster_matches_list)
        """
        similarity = self._match_features(feature, target_features)
        
        cluster_matches = []
        
        if target_cluster_ids and len(target_cluster_ids) > 1:
            for cluster_id, cluster_features in self._cluster_features_dict.items():
                cluster_sim = self._match_features(feature, cluster_features)
                cluster_matches.append({
                    'cluster_id': cluster_id,
                    'confidence': cluster_sim,
                })
            best_similarity = max(c['confidence'] for c in cluster_matches)
        else:
            best_similarity = similarity
            if target_cluster_ids:
                cluster_matches.append({
                    'cluster_id': target_cluster_ids[0],
                    'confidence': similarity,
                })
        
        return best_similarity, cluster_matches
    
    def _filter_segments(self, segments: List[Segment]) -> List[Segment]:
        """Filter segments by minimum duration."""
        # Normalize segments first (ensure start_frame <= end_frame)
        normalized = []
        for seg in segments:
            start_f, end_f = seg.start_frame, seg.end_frame
            if start_f > end_f:
                start_f, end_f = end_f, start_f
            normalized.append(Segment(
                segment_id=seg.segment_id,
                start_frame=start_f,
                end_frame=end_f,
                fps=seg.fps,
                confidence=seg.confidence,
            ))
        
        min_duration = self.config.filtering.min_duration
        filtered = [s for s in normalized if s.duration >= min_duration]
        
        removed = len(normalized) - len(filtered)
        if removed > 0:
            self.logger.info(f"Filtered out {removed} short segments (< {min_duration}s)")
        
        return filtered
    
    def _merge_adjacent_segments(
        self,
        segments: List[Segment],
        max_gap: float = 1.0,
    ) -> List[Segment]:
        """Merge segments that are close together."""
        if len(segments) <= 1:
            return segments
        
        # Normalize segments first (ensure start_frame <= end_frame)
        normalized = []
        for seg in segments:
            start_f, end_f = seg.start_frame, seg.end_frame
            if start_f > end_f:
                start_f, end_f = end_f, start_f
            normalized.append(Segment(
                segment_id=seg.segment_id,
                start_frame=start_f,
                end_frame=end_f,
                fps=seg.fps,
                confidence=seg.confidence,
            ))
        
        merged = []
        current = normalized[0]
        
        for next_seg in normalized[1:]:
            gap = next_seg.start_time - current.end_time
            
            if gap <= max_gap:
                # Merge
                current.end_frame = next_seg.end_frame
                current.confidence = (current.confidence + next_seg.confidence) / 2
            else:
                merged.append(current)
                current = next_seg
        
        merged.append(current)
        return merged
    
    def _load_face_detector(self):
        """Lazy load face detector."""
        # Import here to avoid circular dependency
        from smartcut.stages.stage2_person_discovery import FaceDetector
        
        if not hasattr(self, '_face_detector') or self._face_detector is None:
            self._face_detector = FaceDetector()
        return self._face_detector
    
    def _load_feature_extractor(self):
        """Lazy load feature extractor - auto-detect from stage2 metadata."""
        from smartcut.stages.stage2_person_discovery import FeatureExtractor
        
        if not hasattr(self, '_feature_extractor') or self._feature_extractor is None:
            # Try to read feature extraction config from stage2 features.json
            stage2_dir = self._stage2_dir
            features_file = stage2_dir / "features.json"
            
            model = 'lbph'
            feature_dim = 128
            
            if features_file.exists():
                try:
                    with open(features_file, 'r') as f:
                        data = json.load(f)
                    fe_config = data.get('feature_extraction', {})
                    model = fe_config.get('model', 'lbph')
                    feature_dim = fe_config.get('feature_dim', 128)
                    self.logger.info(f"Auto-detected feature extraction: {model}, {feature_dim}D")
                except Exception as e:
                    self.logger.warning(f"Could not read features.json: {e}")
            
            self._feature_extractor = FeatureExtractor(model=model, feature_dim=feature_dim)
        
        return self._feature_extractor
    
    def _crop_face(self, frame: np.ndarray, bbox: Tuple[int, ...]) -> np.ndarray:
        """Crop face region from frame."""
        x1, y1, x2, y2 = bbox
        margin = int((y2 - y1) * 0.2)
        h, w = frame.shape[:2]
        
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        return frame[y1:y2, x1:x2]
    
    def export(self, data: Dict[str, Any], output_path: str) -> None:
        """Export segments data to JSON."""
        safe_write_json(data, output_path)
