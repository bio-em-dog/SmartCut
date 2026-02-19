"""
File and directory utilities.

Provides functions for file operations, path handling, and data persistence.
"""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Union, Optional, Any
import logging

logger = logging.getLogger(__name__)


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_hash(filepath: Union[str, Path], algorithm: str = "md5") -> str:
    """
    Calculate file hash.
    
    Args:
        filepath: Path to file
        algorithm: Hash algorithm ('md5', 'sha256')
        
    Returns:
        Hex digest of file hash
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    hash_obj = hashlib.new(algorithm)
    
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hash_obj.update(chunk)
    
    return hash_obj.hexdigest()


def copy_file(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    """
    Copy file to destination.
    
    Args:
        src: Source file path
        dst: Destination file path
        
    Returns:
        Destination path
    """
    src = Path(src)
    dst = Path(dst)
    
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    logger.debug(f"Copied {src} to {dst}")
    
    return dst


def move_file(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    """
    Move file to destination.
    
    Args:
        src: Source file path
        dst: Destination file path
        
    Returns:
        Destination path
    """
    src = Path(src)
    dst = Path(dst)
    
    ensure_dir(dst.parent)
    shutil.move(str(src), str(dst))
    logger.debug(f"Moved {src} to {dst}")
    
    return dst


def safe_write_json(data: Any, filepath: Union[str, Path], indent: int = 2) -> None:
    """
    Safely write JSON data to file (atomic write).
    
    Args:
        data: Data to serialize
        filepath: Target file path
        indent: JSON indentation
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    # Write to temporary file first
    temp_path = filepath.with_suffix('.tmp')
    
    try:
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        
        # Atomic rename
        temp_path.replace(filepath)
        logger.debug(f"Wrote JSON to {filepath}")
        
    except Exception as e:
        # Clean up temp file on error
        if temp_path.exists():
            temp_path.unlink()
        raise e


def load_json(filepath: Union[str, Path]) -> Any:
    """
    Load JSON data from file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Parsed JSON data
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_directory_size(path: Union[str, Path]) -> int:
    """
    Calculate total size of directory in bytes.
    
    Args:
        path: Directory path
        
    Returns:
        Total size in bytes
    """
    path = Path(path)
    total = 0
    
    if path.is_file():
        return path.stat().st_size
    
    for item in path.rglob('*'):
        if item.is_file():
            total += item.stat().st_size
    
    return total


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def clean_directory(path: Union[str, Path], keep_extensions: Optional[list] = None) -> None:
    """
    Clean directory contents, optionally keeping specific file types.
    
    Args:
        path: Directory path
        keep_extensions: List of extensions to keep (e.g., ['.json', '.yaml'])
    """
    path = Path(path)
    
    if not path.exists():
        return
    
    for item in path.iterdir():
        if item.is_file():
            if keep_extensions and item.suffix.lower() in keep_extensions:
                continue
            item.unlink()
            logger.debug(f"Removed {item}")
        elif item.is_dir():
            shutil.rmtree(item)
            logger.debug(f"Removed directory {item}")


def find_files(
    directory: Union[str, Path],
    pattern: str = "*",
    recursive: bool = True,
) -> list:
    """
    Find files matching pattern.
    
    Args:
        directory: Directory to search
        pattern: Glob pattern
        recursive: Whether to search recursively
        
    Returns:
        List of matching file paths
    """
    directory = Path(directory)
    
    if recursive:
        return list(directory.rglob(pattern))
    else:
        return list(directory.glob(pattern))
