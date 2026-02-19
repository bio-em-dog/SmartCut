"""
Timecode utilities for video processing.

Provides functions for converting between frames, timecodes, and seconds.
"""

from typing import Union


def frame_to_timecode(frame: int, fps: float, format: str = "srt") -> str:
    """
    Convert frame number to timecode string.
    
    Args:
        frame: Frame number (0-indexed)
        fps: Frames per second
        format: Output format ('srt' for HH:MM:SS,mmm or 'ffmpeg' for HH:MM:SS.mmm)
        
    Returns:
        Timecode string
        
    Example:
        >>> frame_to_timecode(1250, 24.0)
        '00:00:52,083'
    """
    total_seconds = frame / fps
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    milliseconds = int((total_seconds % 1) * 1000)
    
    if format == "srt":
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    else:  # ffmpeg format
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def timecode_to_frame(timecode: str, fps: float) -> int:
    """
    Convert timecode string to frame number.
    
    Args:
        timecode: Timecode string (HH:MM:SS.mmm or HH:MM:SS,mmm)
        fps: Frames per second
        
    Returns:
        Frame number (0-indexed)
        
    Example:
        >>> timecode_to_frame("00:00:52.083", 24.0)
        1250
    """
    # Normalize timecode
    timecode = timecode.replace(',', '.')
    
    parts = timecode.split(':')
    if len(parts) != 3:
        raise ValueError(f"Invalid timecode format: {timecode}")
    
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    
    total_seconds = hours * 3600 + minutes * 60 + seconds
    return int(total_seconds * fps)


def format_timecode(seconds: float, format: str = "standard") -> str:
    """
    Format seconds as timecode string.
    
    Args:
        seconds: Time in seconds
        format: Output format ('standard', 'compact', or 'milliseconds')
        
    Returns:
        Formatted timecode string
        
    Example:
        >>> format_timecode(3661.5)
        '01:01:01'
        >>> format_timecode(3661.5, 'compact')
        '1:01:01'
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    
    if format == "standard":
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    elif format == "compact":
        if hours > 0:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes}:{secs:02d}"
    elif format == "milliseconds":
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    else:
        raise ValueError(f"Unknown format: {format}")


def parse_timecode(timecode: str) -> float:
    """
    Parse timecode string to seconds.
    
    Args:
        timecode: Timecode string (HH:MM:SS.mmm or HH:MM:SS,mmm or MM:SS)
        
    Returns:
        Time in seconds
        
    Example:
        >>> parse_timecode("01:30:45.500")
        5445.5
    """
    timecode = timecode.replace(',', '.')
    parts = timecode.split(':')
    
    if len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        return hours * 3600 + minutes * 60 + seconds
    elif len(parts) == 2:
        minutes = int(parts[0])
        seconds = float(parts[1])
        return minutes * 60 + seconds
    elif len(parts) == 1:
        return float(parts[0])
    else:
        raise ValueError(f"Invalid timecode format: {timecode}")


def frame_to_seconds(frame: int, fps: float) -> float:
    """
    Convert frame number to seconds.
    
    Args:
        frame: Frame number (0-indexed)
        fps: Frames per second
        
    Returns:
        Time in seconds
    """
    return frame / fps


def seconds_to_frame(seconds: float, fps: float) -> int:
    """
    Convert seconds to frame number.
    
    Args:
        seconds: Time in seconds
        fps: Frames per second
        
    Returns:
        Frame number (0-indexed)
    """
    return int(seconds * fps)


def duration_between(timecode1: str, timecode2: str) -> float:
    """
    Calculate duration between two timecodes.
    
    Args:
        timecode1: Start timecode
        timecode2: End timecode
        
    Returns:
        Duration in seconds
    """
    t1 = parse_timecode(timecode1)
    t2 = parse_timecode(timecode2)
    return abs(t2 - t1)
