"""
SmartCut - 视频人物追踪剪辑软件

用于从电影、电视剧等视频中追踪特定人物的全部出镜片段并合并剪辑。
"""

__version__ = "1.0.0"
__author__ = "SmartCut Team"

from smartcut.core.pipeline import Pipeline
from smartcut.core.config import Config

__all__ = ["Pipeline", "Config"]
