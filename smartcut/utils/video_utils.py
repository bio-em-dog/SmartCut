"""
Video processing utilities.

Provides functions for video information extraction, frame extraction,
and video manipulation using OpenCV and FFmpeg.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any
import subprocess
import logging

logger = logging.getLogger(__name__)


def _timecode_to_seconds(timecode: str) -> float:
    """
    Convert timecode string to seconds.
    
    Args:
        timecode: Timecode string (HH:MM:SS.mmm or HH:MM:SS,mmm)
        
    Returns:
        Time in seconds
    """
    timecode = timecode.replace(',', '.')
    parts = timecode.split(':')
    if len(parts) != 3:
        raise ValueError(f"Invalid timecode format: {timecode}")
    
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    
    return hours * 3600 + minutes * 60 + seconds


def get_video_info(video_path: str) -> Dict[str, Any]:
    """
    Get video file information.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video metadata
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video cannot be opened
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        return {
            'path': str(video_path),
            'fps': fps,
            'frame_count': frame_count,
            'width': width,
            'height': height,
            'duration': duration,
            'resolution': f"{width}x{height}",
        }
    finally:
        cap.release()


def extract_frame(
    video_path: str,
    frame_number: int,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Extract a single frame from video.
    
    Args:
        video_path: Path to video file
        frame_number: Frame number to extract (0-indexed)
        output_path: Optional path to save the frame
        
    Returns:
        Frame as numpy array (BGR format)
        
    Raises:
        ValueError: If frame number is out of range
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_number < 0 or frame_number >= total_frames:
            raise ValueError(
                f"Frame number {frame_number} out of range [0, {total_frames})"
            )
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        if not ret or frame is None:
            raise ValueError(f"Failed to read frame {frame_number}")
        
        if output_path:
            cv2.imwrite(output_path, frame)
            logger.debug(f"Saved frame to {output_path}")
        
        return frame
    finally:
        cap.release()


def extract_frames_batch(
    video_path: str,
    frame_numbers: List[int],
    resize: Optional[Tuple[int, int]] = None,
    frames_dir: Optional[str] = None,
) -> List[np.ndarray]:
    """
    Extract multiple frames from video efficiently.
    
    Args:
        video_path: Path to video file
        frame_numbers: List of frame numbers to extract
        resize: Optional (width, height) to resize frames
        frames_dir: Optional directory to load frames from cache
        
    Returns:
        List of frames as numpy arrays
    """
    frames_dir_path = Path(frames_dir) if frames_dir else None
    
    if frames_dir_path and frames_dir_path.exists():
        frames = []
        for frame_num in frame_numbers:
            frame_path = frames_dir_path / f"frame_{frame_num:06d}.jpg"
            if frame_path.exists():
                frame = cv2.imread(str(frame_path))
                if resize:
                    frame = cv2.resize(frame, resize)
                frames.append(frame)
            else:
                logger.warning(f"Frame not found in cache: {frame_path}")
                frames.append(None)
        
        if any(f is not None for f in frames):
            return frames
        else:
            logger.warning("No frames found in cache, falling back to video")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    frames = []
    try:
        sorted_indices = sorted(enumerate(frame_numbers), key=lambda x: x[1])
        
        for orig_idx, frame_num in sorted_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if ret and frame is not None:
                if resize:
                    frame = cv2.resize(frame, resize)
                frames.append((orig_idx, frame))
            else:
                logger.warning(f"Failed to read frame {frame_num}")
        
        frames.sort(key=lambda x: x[0])
        return [f[1] for f in frames]
    finally:
        cap.release()


def extract_segment(
    video_path: str,
    output_path: str,
    start_time: str,
    end_time: str,
    codec: str = "h264",
    quality: str = "high",
    frames_dir: str = None,
) -> None:
    """
    Extract a single segment from video.
    
    Args:
        video_path: Source video path
        output_path: Output video path
        start_time: Start time (seconds or timecode string HH:MM:SS.mmm)
        end_time: End time (seconds or timecode string HH:MM:SS.mmm)
        codec: Video codec
        quality: Quality preset (low/medium/high)
        frames_dir: Optional path to cached frames directory
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    quality_presets = {
        'low': '28',
        'medium': '23',
        'high': '18',
    }
    crf = quality_presets.get(quality, '18')
    
    if isinstance(start_time, str):
        start_time = _timecode_to_seconds(start_time)
    if isinstance(end_time, str):
        end_time = _timecode_to_seconds(end_time)
    
    duration = end_time - start_time
    
    # Check if frame cache is available
    frames_dir_path = Path(frames_dir) if frames_dir else None
    use_frame_cache = frames_dir_path and frames_dir_path.exists()
    
    if use_frame_cache:
        # Use FFmpeg to create video from cached frames (better quality than OpenCV)
        import cv2
        
        # Get video fps from metadata
        metadata_path = frames_dir_path / 'metadata.json'
        fps = 30  # default
        if metadata_path.exists():
            try:
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                fps = metadata.get('fps', 30)
            except Exception:
                pass
        
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        # Check if frames exist
        sample_frame = frames_dir_path / f"frame_{start_frame:06d}.jpg"
        if sample_frame.exists():
            # Use FFmpeg to create video from frames
            frame_pattern = str(frames_dir_path / "frame_%06d.jpg")
            
            cmd = [
                'ffmpeg',
                '-y',
                '-start_number', str(start_frame),
                '-i', frame_pattern,
                '-vframes', str(end_frame - start_frame),
                '-r', str(fps),
                '-c:v', 'h264',
                '-b:v', '8M',
                '-pix_fmt', 'yuv420p',
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return
            # If FFmpeg fails, fall through to default ffmpeg extraction
    
    # Original ffmpeg-based extraction
    cmd = [
        'ffmpeg',
        '-y',
        '-ss', str(start_time),
        '-t', str(duration),
        '-i', str(video_path),
        '-c:v', 'h264',
        '-b:v', '8M',
        '-pix_fmt', 'yuv420p',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-avoid_negative_ts', 'make_zero',
        str(output_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr}")


def merge_segments_to_video(
    segments: List[Dict[str, Any]],
    video_path: str,
    output_path: str,
    codec: str = "h264",
    quality: str = "high",
    frames_dir: str = None,
) -> None:
    """
    Merge video segments into a single output video.
    
    Uses FFmpeg for precise cutting and merging.
    
    Args:
        segments: List of segments with 'start_time' and 'end_time' (seconds)
        video_path: Source video path
        output_path: Output video path
        codec: Video codec
        quality: Quality preset (low/medium/high)
        frames_dir: Optional path to cached frames directory
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if frame cache is available
    frames_dir_path = Path(frames_dir) if frames_dir else None
    use_frame_cache = frames_dir_path and frames_dir_path.exists()
    
    # Quality presets
    quality_presets = {
        'low': '28',
        'medium': '23',
        'high': '18',
    }
    
    crf = quality_presets.get(quality, '18')
    
    # Get video fps from metadata if using frame cache
    fps = 30  # default
    if use_frame_cache:
        metadata_path = frames_dir_path / 'metadata.json'
        if metadata_path.exists():
            try:
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                fps = metadata.get('fps', 30)
            except Exception:
                pass
    
    # Create concat file list
    concat_file = output_path.parent / "concat_list.txt"
    segment_files = []
    
    try:
        # Extract each segment
        for i, segment in enumerate(segments):
            start_time = segment['start_time']
            end_time = segment['end_time']
            
            # Convert timecode to seconds if needed
            if isinstance(start_time, str):
                start_time = _timecode_to_seconds(start_time)
            if isinstance(end_time, str):
                end_time = _timecode_to_seconds(end_time)
            
            duration = end_time - start_time
            
            segment_file = output_path.parent / f"segment_{i:04d}.mp4"
            segment_files.append(segment_file)
            
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)
            
            use_opencv_fallback = False
            
            if use_frame_cache:
                # Use FFmpeg to create video from cached frames (better quality than OpenCV)
                import cv2
                
                # Get first frame to determine size
                sample_frame_path = None
                for fn in range(start_frame, end_frame):
                    fp = frames_dir_path / f"frame_{fn:06d}.jpg"
                    if fp.exists():
                        sample_frame_path = fp
                        break
                
                if sample_frame_path:
                    frame = cv2.imread(str(sample_frame_path))
                    if frame is not None:
                        # Use FFmpeg to create video from frames
                        frame_pattern = frames_dir_path / f"frame_%06d.jpg"
                        pattern_str = str(frame_pattern)
                        
                        cmd = [
                            'ffmpeg',
                            '-y',
                            '-start_number', str(start_frame),
                            '-i', pattern_str,
                            '-vframes', str(end_frame - start_frame),
                            '-r', str(fps),
                            '-c:v', 'h264',
                            '-b:v', '8M',
                            '-pix_fmt', 'yuv420p',
                            str(segment_file)
                        ]
                        
                        result = subprocess.run(cmd, capture_output=True, text=True)
                        if result.returncode != 0:
                            use_opencv_fallback = True
                        else:
                            continue
                
                # Fallback to OpenCV if we couldn't get frame info
                use_opencv_fallback = True
            
            if not use_frame_cache or use_opencv_fallback:
                # Original ffmpeg-based extraction
                cmd = [
                    'ffmpeg',
                    '-y',
                    '-ss', str(start_time),
                    '-t', str(duration),
                    '-i', str(video_path),
                    '-c:v', 'h264',
                    '-b:v', '8M',
                    '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac',
                    '-b:a', '192k',
                    '-avoid_negative_ts', 'make_zero',
                    str(segment_file)
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    raise RuntimeError(f"FFmpeg failed: {result.stderr}")
        
        # Create concat list
        with open(concat_file, 'w') as f:
            for seg_file in segment_files:
                f.write(f"file '{seg_file.name}'\n")
        
        # Concatenate segments with re-encoding for compatibility
        cmd = [
            'ffmpeg',
            '-y',
            '-f', 'concat',
            '-safe', '0',
            '-i', str(concat_file),
            '-c:v', 'h264',
            '-b:v', '8M',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac',
            '-b:a', '192k',
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg concat failed: {result.stderr}")
        
        logger.info(f"Merged {len(segments)} segments to {output_path}")
        
    finally:
        # Cleanup temporary files
        for seg_file in segment_files:
            if seg_file.exists():
                seg_file.unlink()
        if concat_file.exists():
            concat_file.unlink()


def resize_video(
    video_path: str,
    output_path: str,
    width: int,
    height: int,
    keep_aspect: bool = True,
) -> None:
    """
    Resize video to specified dimensions.
    
    Args:
        video_path: Source video path
        output_path: Output video path
        width: Target width
        height: Target height
        keep_aspect: If True, maintain aspect ratio with padding
    """
    if keep_aspect:
        # Get original dimensions
        info = get_video_info(video_path)
        orig_w, orig_h = info['width'], info['height']
        orig_aspect = orig_w / orig_h
        target_aspect = width / height
        
        if orig_aspect > target_aspect:
            # Video is wider, fit to width
            new_w = width
            new_h = int(width / orig_aspect)
        else:
            # Video is taller, fit to height
            new_h = height
            new_w = int(height * orig_aspect)
        
        filter_str = f"scale={new_w}:{new_h}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    else:
        filter_str = f"scale={width}:{height}"
    
    cmd = [
        'ffmpeg',
        '-y',
        '-i', video_path,
        '-vf', filter_str,
        '-c:v', 'h264',
        '-crf', '23',
        '-c:a', 'copy',
        output_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg resize failed: {result.stderr}")
    
    logger.info(f"Resized video to {width}x{height}: {output_path}")


def sample_frames_uniform(
    video_path: str,
    num_samples: int,
) -> List[int]:
    """
    Sample frame numbers uniformly across video.
    
    Args:
        video_path: Path to video file
        num_samples: Number of frames to sample
        
    Returns:
        List of frame numbers
    """
    info = get_video_info(video_path)
    total_frames = info['frame_count']
    
    if num_samples >= total_frames:
        return list(range(total_frames))
    
    # Uniform sampling
    step = total_frames / num_samples
    frame_numbers = [int(i * step) for i in range(num_samples)]
    
    return frame_numbers
