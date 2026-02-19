"""
Base class for all pipeline stages.

Provides common functionality for data validation, error handling, and progress tracking.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, List
from pathlib import Path
import json
import logging
from datetime import datetime


@dataclass
class StageResult:
    """
    Standard result container for stage execution.
    
    Attributes:
        success: Whether the stage completed successfully
        data: Output data from the stage
        metadata: Additional information about the execution
        errors: List of error messages if any
    """
    success: bool
    data: Any = None
    metadata: Dict[str, Any] = None
    errors: List[str] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.errors is None:
            self.errors = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'success': self.success,
            'data': self.data,
            'metadata': self.metadata,
            'errors': self.errors,
        }


class BaseStage(ABC):
    """
    Abstract base class for all pipeline stages.
    
    All stages (Stage1, Stage2, Stage3) should inherit from this class
    and implement the process method.
    
    Example:
        >>> class MyStage(BaseStage):
        ...     def process(self, input_data):
        ...         # Implementation
        ...         return StageResult(success=True, data=output)
    """
    
    def __init__(self, config: Any, logger: Optional[logging.Logger] = None):
        """
        Initialize the stage.
        
        Args:
            config: Configuration object for this stage
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self._start_time: Optional[datetime] = None
        self._end_time: Optional[datetime] = None
    
    @abstractmethod
    def process(self, *args, **kwargs) -> StageResult:
        """
        Execute the stage processing logic.
        
        This method must be implemented by subclasses.
        
        Returns:
            StageResult containing the processing outcome
        """
        pass
    
    def run(self, *args, **kwargs) -> StageResult:
        """
        Run the stage with timing and error handling.
        
        This is the public interface for executing a stage.
        It wraps the process method with logging and error handling.
        
        Returns:
            StageResult with success status and data
        """
        self._start_time = datetime.now()
        stage_name = self.__class__.__name__
        
        self.logger.info(f"Starting {stage_name}")
        
        try:
            result = self.process(*args, **kwargs)
            
            if result.success:
                self.logger.info(f"{stage_name} completed successfully")
            else:
                self.logger.warning(f"{stage_name} completed with errors: {result.errors}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"{stage_name} failed: {str(e)}", exc_info=True)
            return StageResult(
                success=False,
                errors=[str(e)],
                metadata={'exception_type': type(e).__name__}
            )
        finally:
            self._end_time = datetime.now()
            if self._start_time:
                duration = (self._end_time - self._start_time).total_seconds()
                self.logger.info(f"{stage_name} duration: {duration:.2f}s")
    
    def save_output(self, data: Any, output_path: str, format: str = 'json') -> None:
        """
        Save stage output to file.
        
        Args:
            data: Data to save
            output_path: Path to output file
            format: Output format ('json' or 'auto' based on extension)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json' or output_path.suffix == '.json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Saved output to {output_path}")
        else:
            raise ValueError(f"Unsupported output format: {format}")
    
    def load_input(self, input_path: str, format: str = 'json') -> Any:
        """
        Load stage input from file.
        
        Args:
            input_path: Path to input file
            format: Input format ('json' or 'auto' based on extension)
            
        Returns:
            Loaded data
        """
        input_path = Path(input_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        
        if format == 'json' or input_path.suffix == '.json':
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.logger.info(f"Loaded input from {input_path}")
            return data
        else:
            raise ValueError(f"Unsupported input format: {format}")
    
    def validate_input(self, input_data: Any) -> bool:
        """
        Validate input data before processing.
        
        Override this method in subclasses to add specific validation.
        
        Args:
            input_data: Data to validate
            
        Returns:
            True if valid, False otherwise
        """
        return True
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about the stage execution.
        
        Returns:
            Dictionary with execution metadata
        """
        metadata = {
            'stage_name': self.__class__.__name__,
            'config': self._config_to_dict(),
        }
        
        if self._start_time:
            metadata['start_time'] = self._start_time.isoformat()
        if self._end_time:
            metadata['end_time'] = self._end_time.isoformat()
        if self._start_time and self._end_time:
            duration = (self._end_time - self._start_time).total_seconds()
            metadata['duration_seconds'] = duration
        
        return metadata
    
    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for metadata."""
        if hasattr(self.config, '__dict__'):
            return self.config.__dict__
        return {}
