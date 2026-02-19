# SmartCut 技术规范文档

**版本**：1.0  
**日期**：2026-02-02  
**状态**：已确定

---

## 文档目录

1. [系统架构说明](#1-系统架构说明)
2. [核心功能模块详解](#2-核心功能模块详解)
3. [API接口规范](#3-api接口规范)
4. [开发环境配置指南](#4-开发环境配置指南)
5. [部署流程](#5-部署流程)
6. [常见问题解决方案](#6-常见问题解决方案)
7. [维护指南](#7-维护指南)
8. [更新说明](#8-更新说明)

---

## 1. 系统架构说明

### 1.1 架构设计原则

SmartCut 采用**三阶段流水线架构**，各阶段完全解耦，通过文件系统交换数据。这种设计遵循以下原则：

- **单一职责**：每个阶段专注于特定任务
- **故障隔离**：任一阶段崩溃可从检查点恢复
- **人工干预**：阶段间允许人工检查、修改中间结果
- **可扩展性**：各阶段可独立优化、替换实现
- **多模型支持**：既支持强大的模型，又支持轻量化替代方案，适应不同硬件配置

### 1.1.1 模型选择机制

SmartCut 采用**手动模型选择机制**，允许用户根据硬件配置和需求选择最合适的算法。每个模块都提供多种模型选项：

#### 镜头分割模型

| 模型 | 类型 | 精度 | 速度 | 硬件需求 | 适用场景 |
|-----|------|------|------|---------|---------|
| **TransNet V2** | 深度学习 | 高 | 中等 | GPU | 追求最佳精度 |
| **PySceneDetect** | 传统算法 | 中 | 快 | CPU | 低配置电脑、快速处理 |

> 注：原 "Simple Frame Difference" 模型已移除

#### 人脸检测模型

| 模型 | 类型 | 精度 | 速度 | 硬件需求 | 适用场景 |
|-----|------|------|------|---------|---------|
| **YOLOv8 Face** | 深度学习 | 高 | 快 | GPU/CPU | 实时检测、平衡精度速度 |
| **RetinaFace** | 深度学习 | 高 | 中等 | GPU | 复杂场景、侧脸检测 |
| **Dlib HOG** | 传统算法 | 中 | 快 | CPU | 正面人脸、低配置 |
| **YuNet** | 轻量深度学习 | 中 | 极快 | CPU/GPU | 移动设备、实时处理 |
| **MTCNN** | 传统级联 | 中 | 慢 | CPU | 人脸对齐需求 |

#### 特征提取模型

| 模型 | 类型 | 精度 | 速度 | 特征维度 | 适用场景 |
|-----|------|------|------|---------|---------|
| **LBPH** | 传统算法 | 中 | 极快 | 128d | 低配置、快速处理 |
| **MobileFaceNet** | 轻量深度学习 | 中 | 快 | 128d | 低配置、快速处理 |
| **ArcFace** | 深度学习 | 高 | 中等 | 512d | 高精度聚类 |

### 1.1.2 配置方式

#### 命令行参数选择

用户可通过命令行参数直接选择模型：

```bash
# 选择 PySceneDetect 进行镜头分割
smartcut stage1 --model pyscenedetect -i video.mp4 -o shots.json

# 选择 Dlib HOG 进行人脸检测
smartcut stage2 --detection-model dlib_hog -i video.mp4 --shots shots.json -o ./output

# 选择 MobileFaceNet 进行特征提取
smartcut stage2 --extraction-model mobilefacenet -i video.mp4 --shots shots.json -o ./output
```

#### 配置文件预设

通过配置文件可以预设模型选择：

```yaml
# config_lightweight.yaml
stage1:
  model:
    name: "pyscenedetect"
    device: "cpu"

stage2:
  face_detection:
    model: "dlib_hog"
  feature_extraction:
    model: "mobilefacenet"
```

使用预设配置初始化项目：
```bash
smartcut init --preset lightweight
```

### 1.1.3 实现细节

#### 工厂模式设计

SmartCut 采用工厂模式设计，便于扩展新模型：

```python
class Stage1ShotSegmentation(BaseStage):
    def _get_model_factory(self):
        """Get model factory function based on model name."""
        factories = {
            "transnetv2": self._create_transnetv2,
            "pyscenedetect": self._create_pyscenedetect,
            "simple": self._create_simple,
        }
        return factories[self.config.model_name]
    
    def _create_transnetv2(self):
        """Create TransNet V2 detector."""
        return TransNetV2Detector(
            model_path=self.config.model_path,
            device=self.config.device,
            threshold=self.config.threshold
        )
```

#### 模型注册机制

每个配置类提供 `get_available_models()` 方法，返回可用模型列表：

```python
class Stage1Config:
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, str]]:
        return {
            "transnetv2": {
                "name": "TransNet V2",
                "description": "Deep learning model, high accuracy",
                "requires_gpu": True,
                "speed": "medium"
            },
            # 其他模型...
        }
```

#### 动态切换

模型选择在运行时动态确定，无需重新编译代码：

```python
# 运行时切换模型
config.stage1.model_name = "pyscenedetect"
stage = Stage1ShotSegmentation(config.stage1)
result = stage.run(video_path)
```

### 1.1.4 模型扩展

添加新模型只需两步：

1. **实现模型类**：
```python
class NewDetector:
    def detect(self, video_path: str) -> List[int]:
        # 实现新检测算法
        pass
```

2. **注册到工厂**：
```python
class Stage1ShotSegmentation(BaseStage):
    def _get_model_factory(self):
        factories = {
            "new_model": self._create_new_model,
            # 其他模型...
        }
        
    def _create_new_model(self):
        return NewDetector()
```

这种设计符合开闭原则，新模型可独立添加，不影响现有代码.

### 1.2 系统架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              用户交互层                                  │
│                    ┌──────────────┬──────────────┐                      │
│                    │     GUI      │     CLI      │                      │
│                    └──────┬───────┴──────┬───────┘                      │
└───────────────────────────┼──────────────┼─────────────────────────────┘
                            │              │
                            ▼              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                              业务逻辑层                                  │
│                                                                         │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │    阶段1        │    │    阶段2        │    │    阶段3        │     │
│  │  镜头分割模块   │───▶│  人物发现模块   │───▶│  片段追踪模块   │     │
│  │                 │    │                 │    │                 │     │
│  │ • TransNet V2   │    │ • RetinaFace    │    │ • 余弦相似度    │     │
│  │ • 镜头边界检测  │    │ • ArcFace       │    │ • 特征匹配      │     │
│  │ • 时间码导出    │    │ • 层次聚类      │    │ • 片段生成      │     │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘     │
│           │                      │                      │              │
│           ▼                      ▼                      ▼              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                        数据存储层                                │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │   │
│  │  │ 视频文件 │  │ JSON数据 │  │ 人脸图片 │  │ 人物库   │        │   │
│  │  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.3 数据流说明

```
输入视频
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ 阶段1: 镜头分割                                              │
│ 输出: shots.json [ {shot_id, start_time, end_time}, ... ]   │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ 阶段2: 人物发现                                              │
│ 输出:                                                        │
│   - clusters.json [ {cluster_id, face_ids, tag}, ... ]      │
│   - faces/ 目录 (人脸图片)                                   │
│   - features.json (特征向量)                                 │
└─────────────────────────────────────────────────────────────┘
    │
    ▼ (用户选择目标人物)
┌─────────────────────────────────────────────────────────────┐
│ 阶段3: 片段追踪                                              │
│ 输出: segments.json [ {start, end, confidence}, ... ]       │
│   或直接使用聚类时间码 (快速模式)                            │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
输出视频 / EDL / XML
```

### 1.4 模块依赖关系

| 模块 | 输入依赖 | 输出产物 | 可选依赖 |
|-----|---------|---------|---------|
| 阶段1 | 原始视频 | shots.json | - |
| 阶段2 | shots.json + 视频 | clusters.json, faces/, features.json | 阶段1 |
| 阶段3 | clusters.json + 视频 + 目标人物ID | segments.json / 剪辑视频 | 阶段1, 阶段2 |

### 1.5 模型扩展机制

SmartCut 采用工厂模式设计，便于扩展新模型：

```python
# 扩展新模型示例
class NewDetector:
    def detect(self, video_path: str) -> List[int]:
        # 实现新检测算法
        pass

# 在 Stage1ShotSegmentation 中添加
class Stage1ShotSegmentation(BaseStage):
    def _get_model_factory(self):
        factories = {
            "new_model": self._create_new_model,
            # 其他模型...
        }
        
    def _create_new_model(self):
        return NewDetector()
```

### 1.6 项目目录结构

```
SmartCut/
├── smartcut/                    # 主代码包
│   ├── __init__.py             # 包初始化
│   ├── __main__.py             # 模块入口
│   ├── core/                   # 核心模块
│   │   ├── __init__.py
│   │   ├── config.py           # 配置管理
│   │   ├── base_stage.py       # 阶段基类
│   │   └── pipeline.py         # 流水线编排
│   ├── stages/                 # 各阶段实现
│   │   ├── __init__.py
│   │   ├── stage1_shot_segmentation.py   # 镜头分割
│   │   ├── stage2_person_discovery.py    # 人物发现
│   │   ├── stage3_segment_tracking.py   # 片段追踪
│   │   ├── stage_init.py       # 初始化
│   │   ├── stage_export.py     # 导出
│   │   ├── stage_cluster.py    # 聚类管理
│   │   ├── stage_pipeline.py   # 流水线
│   │   └── stage_download_models.py  # 模型下载
│   ├── utils/                  # 工具模块
│   │   ├── __init__.py
│   │   ├── video_utils.py      # 视频处理
│   │   ├── timecode_utils.py   # 时间码处理
│   │   └── file_utils.py       # 文件操作
│   └── cli/                    # 命令行接口
│       ├── __init__.py
│       └── main.py             # CLI主程序
├── config/
│   ├── config_lightweight.yaml # 轻量化配置
│   └── config_accurate.yaml    # 高精度配置
├── docs/                       # 文档
├── pyproject.toml              # 项目配置
└── README.md
```

---

## 2. 核心功能模块详解

### 2.1 阶段1：镜头分割模块

#### 2.1.1 功能职责

- 检测视频中的镜头边界（硬切、软切）
- 生成标准化的镜头时间码列表
- 支持超长镜头自动截断

#### 2.1.2 技术实现

| 组件 | 技术选型 | 版本 | 说明 |
|-----|---------|------|------|
| 核心算法 | TransNet V2 / PySceneDetect | v2.0+ / 0.10+ | 镜头边界检测 |
| 推理框架 | PyTorch | 2.0+ | TransNet V2 推理 |
| 视频处理 | OpenCV / FFmpeg | 4.8+ / 6.0+ | 视频解码/编码 |
| 时间码处理 | FFmpeg | 6.0+ | 精确时间码转换 |

### 2.1.3 接口定义

```python
class ShotSegmentation:
    """镜头分割模块"""
    
    def __init__(self, model_path: str, threshold: float = 0.5):
        """
        初始化分割器
        
        Args:
            model_path: TransNet V2 模型路径
            threshold: 边界检测阈值 (0-1)
        """
        pass
    
    def process(self, video_path: str) -> List[Shot]:
        """
        处理视频，返回镜头列表
        
        Args:
            video_path: 输入视频路径
            
        Returns:
            List[Shot]: 镜头列表，每个包含起止时间码
        """
        pass
    
    def export_shots(self, shots: List[Shot], output_path: str):
        """导出镜头列表到 JSON"""
        pass
```

#### 2.1.4 输出格式

```json
{
  "version": "1.0",
  "video_path": "/path/to/movie.mp4",
  "total_shots": 150,
  "shots": [
    {
      "shot_id": 1,
      "start_frame": 0,
      "end_frame": 245,
      "start_time": "00:00:00.000",
      "end_time": "00:00:10.208",
      "duration": 10.208
    }
  ]
}
```

### 2.2 阶段2：人物发现模块

#### 2.2.1 功能职责

- 人脸检测与对齐
- 人脸特征提取
- 局部聚类（镜头内）+ 全局聚类（跨镜头）
- 人工干预支持（合并、剔除、打标签）

#### 2.2.2 技术实现

| 组件 | 技术选型 | 版本 | 说明 |
|-----|---------|------|------|
| 人脸检测 | YOLOv8 Face / RetinaFace / Dlib HOG | - | 多模型支持 |
| 特征提取 | LBPH / MobileFaceNet / ArcFace | - | 多维度特征向量 |
| 聚类算法 | 层次聚类 / DBSCAN / HDBSCAN | scipy 1.11+ | 多种聚类算法 |
| 距离计算 | 余弦相似度 / 欧氏距离 | - | 特征向量比对 |

#### 2.2.3 处理流程

```
输入: 视频 + shots.json

步骤1: 局部聚类（每个镜头）
  ├─ 采样关键帧
  ├─ 人脸检测（YOLOv8 Face / RetinaFace / Dlib HOG）
  ├─ 特征提取（LBPH / MobileFaceNet / ArcFace）
  └─ 镜头内初步聚类

步骤2: 全局聚类
  ├─ 汇总所有镜头代表性人脸
  ├─ 层次聚类 / DBSCAN / HDBSCAN 构建聚类树
  └─ 生成人物簇

步骤3: 人工干预
  ├─ 可视化聚类结果
  ├─ 支持合并/拆分/剔除
  └─ 打标签保存

输出: clusters.json + faces/ + features.json
```

#### 2.2.4 输出格式

**clusters.json:**
```json
{
  "version": "1.0",
  "total_clusters": 12,
  "clusters": [
    {
      "cluster_id": "c001",
      "tag": "主角-张三",
      "face_count": 156,
      "representative_faces": ["f001.jpg", "f045.jpg", "f128.jpg"],
      "operations": [
        {"type": "merge", "source": "c002", "timestamp": "2026-02-02T10:30:00"}
      ]
    }
  ]
}
```

**features.json:**
```json
{
  "face_id": "f001",
  "cluster_id": "c001",
  "shot_id": 5,
  "frame_number": 1250,
  "timestamp": "00:02:05.417",
  "bbox": [120, 80, 280, 320],
  "feature_vector": [0.023, -0.156, ..., 0.089],
  "image_path": "faces/shot_005/f001.jpg"
}
```

### 2.3 阶段3：片段追踪模块

#### 2.3.1 功能职责

- 根据目标人物特征模板遍历全片匹配
- 生成精确的时间码列表
- 支持快速模式（跳过检索）
- 片段筛选与合并

#### 2.3.2 技术实现

| 组件 | 技术选型 | 说明 |
|-----|---------|------|
| 匹配算法 | 余弦相似度 | 特征向量夹角计算 |
| 阈值策略 | 动态阈值 | 基于簇内样本自适应 |
| 片段合并 | 时序合并 | 相邻片段自动合并 |
| 视频处理 | FFmpeg | 精确剪辑 |
| 缓存机制 | 帧级匹配缓存 | 支持阈值调整不断点续传 |

##### 缓存机制

阶段3支持帧级匹配缓存功能：
- **首次扫描**：保存每帧的匹配置信度到 `matches_cache.json`
- **阈值调整**：直接从缓存筛选，无需重新扫描视频
- **断点续传**：支持中断后从上次位置继续
- **增量写入**：每处理10个镜头自动保存缓存

#### 2.3.3 两种工作模式

**完整模式：**
```
输入: 视频 + 目标人物特征模板
流程:
  1. 遍历全片每一帧
  2. 检测人脸并提取特征
  3. 与模板计算余弦相似度
  4. 阈值筛选得到匹配帧
  5. 时序合并生成片段
输出: 精确的时间码列表
优点: 召回率高，不漏片段
缺点: 耗时较长（约20-40分钟/2小时电影）
```

**快速模式：**
```
输入: 阶段2聚类结果 + 目标人物ID
流程:
  1. 提取目标簇所有人脸的时间码
  2. 去重排序
  3. 合并相邻片段
输出: 近似的时间码列表
优点: 极速（秒级）
缺点: 依赖阶段2采样密度，可能漏检
```

#### 2.3.4 输出格式

```json
{
  "version": "1.0",
  "target_cluster": "c001",
  "mode": "full",
  "total_segments": 23,
  "total_duration": 1250.5,
  "segments": [
    {
      "segment_id": 1,
      "start_time": "00:05:23.125",
      "end_time": "00:05:45.708",
      "duration": 22.583,
      "confidence": 0.92,
      "frame_count": 542
    }
  ],
  "filter_params": {
    "min_duration": 1.0,
    "similarity_threshold": 0.8
  }
}
```

---

## 3. API接口规范

### 3.1 命令行接口 (CLI)

#### 3.1.1 全局参数

```bash
smartcut [-h] [--version] [--verbose] {init,stage1,stage2,stage3,export,download-models,cluster} ...
```

| 参数 | 类型 | 说明 |
|-----|------|------|
| `-h, --help` | - | 显示帮助信息 |
| `--version` | - | 显示版本号 |
| `--verbose` | flag | 详细输出模式 |

> **💡 使用建议**：建议先创建项目文件夹（如 `mkdir myproject && cd myproject`），然后在其中执行 `smartcut init` 初始化配置。后续所有命令都默认在项目文件夹内运行，这样配置文件的路径参数都可以省略。

#### 3.1.2 初始化命令

**项目文件夹概念**：SmartCut 使用"项目文件夹"来管理一个视频项目的所有输出。建议用户先创建项目文件夹（如 `mkdir myproject && cd myproject`），后续所有命令都在该文件夹下执行。

`init` 命令会在当前目录创建/更新 `config.yaml` 配置文件：

```bash
# 在项目文件夹内执行 init
smartcut init --input video.mp4 --preset lightweight
```

```bash
smartcut init [--input INPUT] [--preset PRESET]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 否 | path | - | 输入视频路径 |
| `--preset, -p` | 否 | enum | lightweight | 配置预设: lightweight/accurate |

#### 3.1.3 阶段1命令

```bash
smartcut stage1 -i INPUT -o OUTPUT [--model MODEL] [--threshold THRESHOLD] [--max-shot-length MAX_SHOT_LENGTH]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 是 | path | - | 输入视频路径 |
| `--output, -o` | 是 | path | - | 输出 JSON 路径 |
| `--model` | 否 | enum | pyscenedetect | 分割模型: transnetv2/pyscenedetect |
| `--threshold` | 否 | float | 0.8 | 边界检测阈值 |
| `--max-shot-length` | 否 | int | 900 | 最大镜头长度（秒） |

#### 3.1.4 阶段2命令

```bash
smartcut stage2 -i INPUT --shots SHOTS -o OUTPUT_DIR [--detection-model MODEL] [--extraction-model MODEL] [--sample-rate N] [--cluster-threshold THRESHOLD] [--skip-detection] [--force-detection]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 否 | path | config | 输入视频路径 |
| `--shots` | 是 | path | - | 阶段1输出的 shots.json |
| `--output-dir, -o` | 是 | path | - | 输出目录 |
| `--detection-model` | 否 | enum | yolov8_face | 人脸检测: retinaface/dlib_hog/mtcnn/yunet/yolov8_face |
| `--detection-threshold` | 否 | float | config | 人脸检测置信度阈值 |
| `--extraction-model` | 否 | enum | lbph | 特征提取: lbph/mobilefacenet/arcface |
| `--sample-rate` | 否 | int | 2 | 每镜头采样帧数 |
| `--cluster-threshold` | 否 | float | 0.6 | 聚类切割阈值 |
| `--skip-detection` | 否 | flag | false | 跳过检测，使用缓存的 features.json |
| `--force-detection` | 否 | flag | false | 强制重新检测人脸 |

#### 3.1.5 阶段3命令

**完整模式：**
```bash
smartcut stage3 -i INPUT --target-cluster CLUSTER [-o OUTPUT] [--shots SHOTS] [--similarity-threshold THRESHOLD] [--min-duration SECONDS] [--workers N]
```

**快速模式：**
```bash
smartcut stage3 -i INPUT --target-cluster CLUSTER [-o OUTPUT] --mode quick
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 否 | path | config | 输入视频路径 |
| `--target-cluster` | 是* | string | - | 目标人物 cluster ID |
| `--target-folder` | 是* | path | - | 目标人脸图片文件夹 |
| `--shots` | 否 | path | stage1/shots.json | 镜头文件（启用逐镜头处理） |
| `--output, -o` | 否 | path | stage3/segments.json | 输出 JSON 路径 |
| `--mode` | 否 | enum | full | 工作模式: full/quick |
| `--similarity-threshold` | 否 | float | 0.8 | 相似度阈值 |
| `--min-duration` | 否 | float | 1.0 | 最小片段时长（秒） |
| `--workers, -w` | 否 | int | auto | 并行 worker 数量 |
| `--feature-model` | 否 | enum | mobilefacenet | 特征提取: lbph/mobilefacenet/arcface |
| `--force, -f` | 否 | flag | false | 强制重新计算（忽略缓存） |
| `--matches-cache` | 否 | path | stage3/matches_cache.json | 匹配缓存文件路径 |

*注：必须指定 `--target-cluster` 或 `--target-folder` 之一

#### 3.1.6 导出命令

```bash
smartcut export [-i INPUT] [--segments SEGMENTS] [-o OUTPUT] [--split] [--quality QUALITY]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 否 | path | config | 输入视频路径 |
| `--segments` | 否 | path | stage3/segments.json | 片段文件路径 |
| `--output, -o` | 否 | path | 同segments目录 | 输出视频路径 |
| `--split` | 否 | flag | false | 分段导出为多个文件 |
| `--quality` | 否 | enum | high | 输出质量: low/medium/high |

#### 3.1.7 聚类管理命令

```bash
smartcut cluster -i INPUT_DIR [--list] [--export CLUSTER_ID] [--top N] [-o OUTPUT_DIR]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input-dir, -i` | 是 | path | - | 包含 clusters.json 和 faces/ 的目录 |
| `--list` | 否 | flag | false | 列出所有聚类及人脸数量 |
| `--export` | 否 | string | - | 导出指定 cluster ID 的人脸 |
| `--top` | 否 | int | 0 | 按人脸数量导出前 N 个聚类 |
| `--output-dir, -o` | 否 | path | cluster_faces | 输出目录 |

#### 3.1.8 下载模型命令

```bash
smartcut download-models [-o OUTPUT_DIR] [--models MODELS]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--output-dir, -o` | 否 | path | ./models | 模型下载目录 |
| `--models` | 否 | list | all | 要下载的模型: all/retinaface/arcface/transnetv2 |

#### 3.1.9 一键执行命令

```bash
smartcut pipeline -i INPUT -o OUTPUT_DIR --target TARGET_CLUSTER_ID [--preset PRESET] [--skip-stage1] [--skip-stage2]
```

| 参数 | 必需 | 类型 | 默认值 | 说明 |
|-----|------|------|--------|------|
| `--input, -i` | 是 | path | - | 输入视频路径 |
| `--output-dir, -o` | 否 | path | ./output | 输出目录 |
| `--target` | 是 | string | - | 目标聚类 ID (如 c001) |
| `--preset` | 否 | enum | default | 配置预设: lightweight/accurate |
| `--skip-stage1` | 否 | flag | false | 跳过阶段1 (使用已有的 shots.json) |
| `--skip-stage2` | 否 | flag | false | 跳过阶段2 (使用已有的 clusters.json) |

**示例:**
```bash
# 完整流程
smartcut pipeline -i video.mp4 -o output --target c001

# 跳过阶段1，直接使用已有的 shots.json
smartcut pipeline -i video.mp4 -o output --target c001 --skip-stage1

# 使用轻量化预设
smartcut pipeline -i video.mp4 -o output --target c001 --preset lightweight
```

### 3.2 配置文件规范

SmartCut 提供两种预设配置文件：

- **config_lightweight.yaml** - 轻量化配置，适合低配置电脑
- **config_accurate.yaml** - 高精度配置，适合追求最佳效果

**config.yaml:**

```yaml
# SmartCut 配置文件

version: "1.0"

# 阶段1: 镜头分割
stage1:
  model:
    name: "pyscenedetect"       # 分割模型: transnetv2, pyscenedetect
    model_path: ""               # 自定义模型路径（留空使用默认）
    device: "cpu"                # cuda / cpu
  parameters:
    threshold: 0.8              # 边界检测阈值 (0-1)
    max_shot_length: 900        # 最大镜头长度（秒）

# 阶段2: 人物发现
stage2:
  face_detection:
    model: "yolov8_face"        # 人脸检测: retinaface, dlib_hog, mtcnn, yunet, yolov8_face
    backbone: "yolov8"          # 模型骨干网络
    confidence_threshold: 0.5   # 人脸检测置信度阈值
    model_path: ""               # 自定义模型路径（留空使用默认）
  feature_extraction:
    model: "lbph"               # 特征提取: lbph, mobilefacenet, arcface
    feature_dim: 128            # 特征向量维度
    model_path: ""               # 自定义模型路径（留空使用默认）
  clustering:
    algorithm: "hierarchical"   # 聚类算法: hierarchical, dbscan, hdbscan
    linkage: "average"          # 链接方法: ward, complete, average
    threshold: 0.6              # 聚类阈值 (余弦相似度, 0-1)
    sample_rate: 2              # 每镜头采样帧数

# 阶段3: 片段追踪
stage3:
  target_clusters: []           # 目标人物聚类 ID（由 stage3 自动设置）
  matching:
    algorithm: "cosine"          # 匹配算法: cosine, euclidean
    threshold: 0.6               # 相似度阈值 (0-1)
    top_k: 3                    # 多模板投票数
    model_path: ""               # 自定义模型路径（留空使用默认）
  filtering:
    min_duration: 1.0           # 最小片段时长（秒）
    merge_gap: 2.0               # 合并间隔（秒）

# 缓存设置
cache:
  extract_frames: false          # 是否提取视频帧到本地目录
  frames_dir: "frames/"          # 帧图片目录（位于项目文件夹根目录）

# 输出设置
output:
  format: "mp4"
  codec: "h264"
  quality: "high"                # low / medium / high
  export_edl: false
  export_xml: false

# 性能设置
performance:
  batch_size: 16
  num_workers: 2
  gpu_memory_fraction: 0.5

# 日志设置
logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "logs/smartcut.log"
  max_size: "100MB"
  backup_count: 5
```

### 3.3 Python API

```python
from smartcut import Pipeline, Stage1, Stage2, Stage3

# 完整流水线
pipeline = Pipeline(config_path="config.yaml")

# 阶段1: 镜头分割
shots = pipeline.stage1.process("movie.mp4")
pipeline.stage1.export(shots, "shots.json")

# 阶段2: 人物发现
clusters = pipeline.stage2.process("movie.mp4", "shots.json")
pipeline.stage2.export(clusters, "./output/")

# 人工干预后加载
clusters = pipeline.stage2.load("./output/clusters.json")
target_person = clusters.get("c001")

# 阶段3: 片段追踪
segments = pipeline.stage3.process(
    video_path="movie.mp4",
    target=target_person,
    mode="full"  # 或 "quick"
)

# 生成剪辑视频
pipeline.export_video(segments, "output.mp4")
```

---

## 4. 开发环境配置指南

### 4.1 系统要求

| 组件 | 最低配置 | 推荐配置 |
|-----|---------|---------|
| 操作系统 | Ubuntu 20.04 / Windows 10 | Ubuntu 22.04 LTS |
| CPU | 4核 | 8核+ |
| 内存 | 16GB | 32GB+ |
| GPU | NVIDIA GTX 1060 6GB | NVIDIA RTX 3060 12GB |
| 显存 | 6GB | 8GB+ |
| 存储 | 50GB SSD | 200GB+ NVMe SSD |

### 4.2 依赖安装

#### 4.2.1 Anaconda 环境配置（推荐）

**步骤1：安装 Anaconda**
- 下载地址：https://www.anaconda.com/download
- 安装时勾选 "Add Anaconda to my PATH environment variable"

**步骤2：创建 Conda 环境**

```powershell
# 创建 Python 3.10 环境
conda create -n smartcut python=3.10 -y

# 激活环境
conda activate smartcut
```

**步骤3：根据硬件选择安装方案**

##### 方案A：CPU 极简模式（推荐新手/低配置电脑）
仅运行简单模型，无需 GPU，安装包最小：

```powershell
# 安装 CPU 版 PyTorch
conda install pytorch torchvision cpuonly -c pytorch -y

# 安装基础依赖
conda install numpy scipy scikit-learn opencv av -c conda-forge -y

# 安装 Python 依赖
pip install pyyaml
```

##### 方案B：CPU 完整模式（支持所有模型）
支持全部模型（包括深度学习模型），但使用 CPU 运行：

```powershell
# 安装 CPU 版 PyTorch
conda install pytorch torchvision cpuonly -c pytorch -y

# 安装基础依赖
conda install numpy scipy scikit-learn opencv av -c conda-forge -y

# 安装 Python 依赖
pip install pyyaml

# 安装人脸处理库（CPU 版本）
pip install insightface onnxruntime

# 安装镜头分割库
pip install scenedetect
```

##### 方案C：GPU 完整模式（推荐高性能电脑）
使用 NVIDIA GPU 加速，性能最佳：

```powershell
# 安装 GPU 版 PyTorch（CUDA 11.8）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 安装基础依赖
conda install numpy scipy scikit-learn opencv av -c conda-forge -y

# 安装 Python 依赖
pip install pyyaml

# 安装人脸处理库（GPU 版本）
pip install insightface onnxruntime-gpu

# 安装镜头分割库
pip install scenedetect
```

**步骤4：安装 SmartCut**

```powershell
# 进入项目目录
cd c:\Code\SmartCut

# 开发模式安装
pip install -e .
```

#### 4.2.2 传统 Python 虚拟环境（备选）

**Ubuntu:**
```bash
sudo apt update
sudo apt install -y ffmpeg libsm6 libxext6 libgl1-mesa-glx
sudo apt install -y python3-pip python3-venv

# 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 安装依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python-headless numpy scipy scikit-learn
pip install insightface onnxruntime-gpu
pip install av pyyaml
```

**Windows:**
```powershell
# 安装 FFmpeg
# 下载地址: https://ffmpeg.org/download.html
# 添加到系统 PATH

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate

# 安装依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python-headless numpy scipy scikit-learn
pip install av pyyaml
```

#### 4.2.3 模型下载

SmartCut 提供**三种模型获取方式**，用户可根据需求选择：

##### 方式1：首次运行时自动下载（推荐新手）

使用 `insightface` 库时，模型会在首次运行时自动下载到本地缓存目录：

```python
import insightface

# 首次使用时会自动下载模型到 ~/.insightface/models/
app = insightface.app.FaceAnalysis()
app.prepare(ctx_id=0, det_size=(640, 640))
```

**特点：**
- ✅ 无需手动操作，开箱即用
- ✅ 自动管理模型版本
- ⚠️ 首次运行需要网络，下载时间约 1-5 分钟
- ⚠️ 模型存储在用户目录，占用 C 盘空间

自动下载的模型包括：
- **RetinaFace** (人脸检测): `det_10g.onnx` (~130MB)
- **ArcFace** (特征提取): `w600k_r50.onnx` (~170MB)

**模型缓存位置：**

| 平台 | 默认缓存路径 |
|-----|-------------|
| Windows | `C:\Users\<用户名>\.insightface\models\` |
| Linux/Mac | `~/.insightface/models/` |

##### 方式2：预下载脚本（推荐团队部署）

使用 CLI 命令提前下载模型，避免首次运行等待：

```powershell
smartcut download-models --output ./models
```

**特点：**
- ✅ 提前准备，首次运行无等待
- ✅ 可指定下载位置，便于管理
- ✅ 适合团队统一环境配置
- ⚠️ 需要提前运行脚本

##### 方式3：手动下载（推荐高级用户）

完全手动管理模型文件，适合离线环境或自定义模型：

```bash
# 步骤1：创建模型目录
mkdir -p models/insightface/buffalo_l

# 步骤2：手动下载模型文件
# 从 https://github.com/deepinsight/insightface/releases 下载
# - det_10g.onnx (RetinaFace)
# - w600k_r50.onnx (ArcFace)

# 步骤3：放置到指定目录
# models/
#   └── insightface/
#       └── buffalo_l/
#           ├── det_10g.onnx
#           └── w600k_r50.onnx

# 步骤4：配置模型路径
export INSIGHTFACE_HOME="./models"
# 或在 config.yaml 中设置
# model_path: "models/insightface"
```

**特点：**
- ✅ 完全控制模型版本和位置
- ✅ 适合离线环境
- ✅ 可替换为自定义训练模型
- ⚠️ 需要手动管理模型更新

**三种方式对比：**

| 方式 | 适用场景 | 网络需求 | 操作复杂度 | 灵活性 |
|-----|---------|---------|-----------|--------|
| 自动下载 | 个人用户、快速体验 | 首次需要 | 低 | 中 |
| 预下载脚本 | 团队部署、批量配置 | 准备时需要 | 中 | 中 |
| 手动下载 | 离线环境、自定义模型 | 不需要 | 高 | 高 |

**自定义模型路径配置：**

```python
# 方式1：环境变量
import os
os.environ['INSIGHTFACE_HOME'] = './models'

# 方式2：配置文件
# config.yaml
stage2:
  face_detection:
    model_path: "models/insightface"
  feature_extraction:
    model_path: "models/insightface"

# 方式3：代码中指定
from smartcut.core.config import Config
config = Config()
config.stage2.face_detection.model_path = "models/insightface"
```

**TransNet V2 模型下载：**

```bash
# 创建模型目录
mkdir -p models

# 下载 TransNet V2
wget https://github.com/soCzech/TransNetV2/releases/download/v1.0/transnetv2-pytorch-weights.pth -O models/transnetv2.pth
```

### 4.3 验证安装

**基础环境验证：**

```powershell
# 验证 Python
python --version  # 应显示 Python 3.10.x

# 验证 PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

# 验证 OpenCV
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"

# 验证其他依赖
python -c "import numpy; import scipy; import sklearn; print('所有依赖正常')"

# 验证 SmartCut 安装
python -c "from smartcut import __version__; print(f'SmartCut v{__version__}')"
```

**完整功能验证：**

```powershell
# 查看帮助
smartcut --help

# 查看可用模型
python -c "from smartcut.core.config import Stage1Config, FaceDetectionConfig; print('Stage1:', list(Stage1Config.get_available_models().keys()))"
```

### 4.4 环境管理命令

**安装 SmartCut：**

```powershell
# 克隆项目
git clone https://github.com/your-org/smartcut.git
cd smartcut

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖（使用 pyproject.toml）
pip install -e .
```

**验证安装：**

```powershell
# 查看版本
smartcut --version

# 查看帮助
smartcut --help
```

---

## 5. 部署流程

### 5.1 生产环境部署

#### 5.1.1 Docker部署（推荐）

**Dockerfile:**
```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    ffmpeg python3-pip python3-venv \
    libsm6 libxext6 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制项目
COPY . /app

# 安装Python依赖（使用 pyproject.toml）
RUN pip install -e .

# 下载模型
RUN smartcut download-models

# 设置入口点
ENTRYPOINT ["python", "-m", "smartcut"]
```

**构建与运行:**
```bash
# 构建镜像
docker build -t smartcut:latest .

# 运行容器
docker run --gpus all -v /path/to/videos:/data \
    smartcut:latest stage1 -i /data/movie.mp4 -o /data/shots.json
```

#### 5.1.2 裸机部署

```bash
# 1. 克隆仓库
git clone https://github.com/your-org/smartcut.git
cd smartcut

# 2. 安装依赖
pip install -e .

# 3. 下载模型
smartcut download-models

# 4. 验证
python -m smartcut --version

# 5. 运行
python -m smartcut stage1 -i input.mp4 -o output.json
```

### 5.2 配置文件管理

**环境特定配置:**
```bash
# 开发环境
cp config/config.dev.yaml config.yaml

# 生产环境
cp config/config.prod.yaml config.yaml

# 自定义配置
export SMARTCUT_CONFIG=/path/to/config.yaml
```

### 5.3 日志与监控

**日志配置:**
```yaml
# config.yaml
logging:
  level: INFO  # DEBUG / INFO / WARNING / ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "logs/smartcut.log"
  max_size: 100MB
  backup_count: 5
```

**性能监控:**
```python
# 启用性能分析
smartcut stage1 -i video.mp4 --profile

# 输出报告
# - 各阶段耗时
# - GPU利用率
# - 内存使用峰值
```

---

## 6. 常见问题解决方案

### 6.1 安装问题

#### Q1: CUDA版本不匹配

**症状:**
```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**解决:**
```bash
# 检查CUDA版本
nvidia-smi
nvcc --version

# 安装匹配版本的PyTorch
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### Q2: 模型下载失败

**症状:**
```
HTTPError: 404 Client Error: Not Found for url: ...
```

**解决:**
```bash
# 手动下载模型
wget https://alternative-mirror.com/transnetv2.pth -O models/transnetv2.pth

# 或使用代理
export HTTP_PROXY=http://proxy.example.com:8080
smartcut download-models
```

### 6.2 运行问题

#### Q3: 显存不足 (OOM)

**症状:**
```
RuntimeError: CUDA out of memory
```

**解决:**
```yaml
# config.yaml 中降低批大小
performance:
  batch_size: 8  # 从32降低
  gpu_memory_fraction: 0.6  # 限制GPU内存使用
```

或使用CPU模式:
```bash
smartcut stage1 -i video.mp4 --device cpu
```

#### Q4: 镜头分割漏检

**症状:** 软切（淡入淡出）未被识别

**解决:**
```bash
# 降低阈值
smartcut stage1 -i video.mp4 --threshold 0.3

# 或使用备选方案
smartcut stage1 -i video.mp4 --detector pyscenedetect
```

#### Q5: 聚类结果不准确

**症状:** 同一人物被分到不同簇

**解决:**
1. 调整聚类阈值:
```bash
smartcut stage2 --cluster-threshold 0.5  # 更宽松的阈值
```

2. 增加采样率:
```bash
smartcut stage2 --sample-rate 10  # 每镜头采样10帧
```

3. 手动合并簇（通过GUI或编辑clusters.json）

### 6.3 性能问题

#### Q6: 处理速度过慢

**优化策略:**

| 优化项 | 方法 | 预期提升 |
|-------|------|---------|
| 降低分辨率 | 预处理视频至720p | 2-3x |
| 减少采样 | stage2 --sample-rate 3 | 1.5x |
| 使用快速模式 | stage3 --mode quick | 10x+ |
| 启用半精度 | config: fp16: true | 1.5x |
| 多GPU并行 | CUDA_VISIBLE_DEVICES=0,1 | 线性提升 |

### 6.4 输出问题

#### Q7: 剪辑视频音画不同步

**解决:**
```bash
# 使用精确时间码
smartcut stage3 --precise-cut

# 或重新编码
ffmpeg -i input.mp4 -ss 00:05:23.125 -t 22.583 -c:v libx264 -c:a aac output.mp4
```

---

## 7. 维护指南

### 7.1 日常维护

#### 7.1.1 日志检查

```bash
# 查看最近错误
tail -n 100 logs/smartcut.log | grep ERROR

# 查看性能统计
grep "Performance" logs/smartcut.log
```

#### 7.1.2 模型更新

```bash
# 更新模型
smartcut download-models
```

#### 7.1.3 人物库备份

```bash
# 备份人物库
tar -czf persona_backup_$(date +%Y%m%d).tar.gz data/personas/

# 恢复人物库
tar -xzf persona_backup_20260202.tar.gz -C data/
```

### 7.2 故障排查

#### 7.2.1 诊断工具

```bash
# 查看帮助获取可用命令
smartcut --help
```

#### 7.2.2 常见问题排查流程

```
问题发生
    │
    ▼
查看日志 logs/smartcut.log
    │
    ├── 安装错误? ──▶ 检查依赖版本
    │
    ├── OOM错误? ──▶ 降低批大小/使用CPU
    │
    ├── 模型错误? ──▶ 重新下载模型
    │
    └── 其他错误? ──▶ 运行 diagnose.py
                        │
                        ▼
                   提交 Issue 到 GitHub
```

### 7.3 版本升级

#### 7.3.1 升级流程

```bash
# 1. 备份数据
cp -r data/ data_backup_$(date +%Y%m%d)/

# 2. 拉取新版本
git pull origin main

# 3. 更新依赖
pip install -e . --upgrade
```

#### 7.3.2 兼容性说明

| 版本 | 数据格式兼容性 |
|-----|--------------|
| 1.0.x | 完全兼容 |

### 7.4 安全建议

#### 7.4.1 数据安全

- **人脸数据**: 本地存储，不上传云端
- **访问控制**: 设置文件权限 `chmod 600 data/*`
- **定期备份**: 建议每日自动备份人物库

#### 7.4.2 模型安全

- 仅从官方渠道下载模型文件
- 验证模型文件哈希值
- 定期检查模型文件完整性

---

## 8. 更新说明

### TODO
打码遮挡、打tag复用、镜头裁切、焦点固定 、多人追踪、多人筛选、 性能优化与计算效率。Stage2的模型可以改为all in one的InsightFace，实现检测、对齐、特征提取、聚类同一个模型完成。多做全局检查。何时更新config。

### V1.0 - 基础功能版本

**已完成功能：**

| 模块 | 功能 | 说明 |
|-----|------|------|
| **Stage1 镜头分割** | TransNet V2 / PySceneDetect | 镜头边界检测，输出 shots.json |
| **Stage2 人物发现** | 多人脸检测 + 特征提取 + 聚类 | 支持 YOLOv8 Face、RetinaFace、Dlib、YuNet、MTCNN；特征提取支持 LBPH、MobileFaceNet、ArcFace；层次/DBSCAN/HDBSCAN 聚类 |
| **Stage3 片段追踪** | 人脸匹配 + 片段生成 | 全量扫描 / 快速模式；帧级缓存支持阈值调整和断点续传；支持多人多 cluster 追踪；支持片段筛选与合并 |
| **CLI 命令行** | init / stage1 / stage2 / stage3 / export / cluster / pipeline | 配置文件支持；多模型选择；断点续传 |
| **导出功能** | FFmpeg 视频剪辑 | 合并导出 / 分段导出；支持帧缓存加速 |

**技术特性：**
- 三阶段流水线架构，阶段间解耦
- 帧级匹配缓存机制（matches_cache.json）
- 并行处理支持（多 worker）
- 信号处理支持 Ctrl+C 中断
- 最小片段时长可配置
- 相似度阈值可调整

**待实现：**
- 打码遮挡、镜头裁切、焦点固定
- 性能优化与计算效率提升


---

## 附录

### A. 术语表

| 术语 | 英文 | 说明 |
|-----|------|------|
| 镜头 | Shot | 两次剪辑间的连续画面 |
| 时间码 | Timecode | 视频中的时间标记 (HH:MM:SS.mmm) |
| 特征向量 | Feature Vector | 人脸的高维数学表示 (512维) |
| 聚类 | Clustering | 将相似样本分组的过程 |
| 余弦相似度 | Cosine Similarity | 向量夹角的余弦值，范围[-1, 1] |

### B. 参考资源

- [TransNet V2 Paper](https://arxiv.org/abs/2006.07990)
- [ArcFace Paper](https://arxiv.org/abs/1801.07698)
- [RetinaFace Paper](https://arxiv.org/abs/1905.00641)
- [InsightFace GitHub](https://github.com/deepinsight/insightface)

### C. 更新日志

| 版本 | 日期 | 变更内容 |
|-----|------|---------|
| 1.0 | 2026-02-02 | 初始版本，基础三阶段功能 |

---

*本文档与 README.md 功能区分明确：README 面向项目概述和用户介绍，本文档面向开发者和系统管理员。*
