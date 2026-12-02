# 06 · Data Process 感知与数据处理组

负责相机/观测数据契约、视觉目标检测、示范数据校验清洗、episode 级数据集划分与模型数据格式转换。负责人：待认领。总分工见 [协作手册](../docs/development/README.md)。

> 本组交付当前只保留 round-table 瓶子任务。`06_data_process/tests/` 使用合成 episode 和合成瓶子帧完成回归；2026-11-28 的 round-table 交付通过 [import_delivery.py](import_delivery.py) 导入后运行 06.2/06.3。

## 现有文件

### 06.1 感知

| 文件 | 能力 |
|---|---|
| [perception/observation.py](perception/observation.py) | RGB、状态、指令、时间戳；跨组共享，不能删除 |
| [perception/camera.py](perception/camera.py) | 场景总览相机与图片保存（01/02/07 共享，不进入 VLA） |
| [perception/target.py](perception/target.py) | `TargetEstimate(...)` 契约；瓶子路径使用 `frame="camera_pixel"` |
| [perception/red_region.py](perception/red_region.py) | 通用 HSV 红色候选；供瓶子红盖检测使用 |
| [perception/bottle.py](perception/bottle.py) | 交付视频的 RGB-only 瓶子/红盖检测 |
| [perception/video.py](perception/video.py) | 2026-11-28 交付 MP4 的有界顺序读取与元数据校验 |
| [detect_video_target.py](detect_video_target.py) | 在 2026-11-28 交付 MP4 上逐帧运行瓶子 RGB 目标检测 |
| [configs/perception.yaml](configs/perception.yaml) | 瓶子红盖 HSV、面积/尺寸/置信度门限 |

`TargetEstimate` 设计为 01/02 的视觉目标输入。瓶子路径没有深度，因此返回 `position_world=None`、`frame="camera_pixel"`、2D bbox/像素中心/confidence；未检出返回 invalid。

### 06.2 数据质量

| 文件 | 能力 |
|---|---|
| [dataset/validator.py](dataset/validator.py) | schema、形状、有限值、时间连续性、状态连续性、重复时间/重复转移、丢帧、图像存在/解码、图像索引/时延、可选 actions、特权字段声明 |
| [dataset/processor.py](dataset/processor.py) | 校验后导出 `transitions.npz` + `report.json` + `manifest.json`，剔除 `qpos/qvel` |
| [dataset/split.py](dataset/split.py) | 确定性 episode 级 train/val/test 划分；禁止同一 episode 跨集合 |
| [dataset/timing.py](dataset/timing.py) | RGB/控制时间对齐、最近图像索引与延迟统计 |
| [dataset/statistics.py](dataset/statistics.py) | 数据集级样本、时长、成功率、图像、警告和来源统计 |
| [process_episode.py](process_episode.py) | 单 episode 处理入口（兼容旧调用） |
| [process_dataset.py](process_dataset.py) | 批量处理；坏 episode 记录错误但不影响其他 episode |
| [import_delivery.py](import_delivery.py) | 把 2026-11-28 的 MP4+NPZ+JSONL 交付格式转换为 `episode-1.0` |
| [dataset/delivery.py](dataset/delivery.py) | 交付格式读取、时间/动作/状态一致性校验、MP4 帧抽取 |
| [validate_dataset.py](validate_dataset.py) | 批量校验并写完整错误/警告报告 |
| [split_dataset.py](split_dataset.py) | 原始或已处理 episode 的划分清单 |
| [dataset_report.py](dataset_report.py) | 已处理数据集的汇总统计 |

### 06.3 格式转换

| 文件 | 能力 |
|---|---|
| [dataset/contract.py](dataset/contract.py) | `ModelDataContract`、episode/processed/dataset/split schema 常量 |
| [dataset/export.py](dataset/export.py) | 按契约导出 `dataset.json`、`episodes/*.npz`、图像、`normalization.json` |
| [dataset/normalization.py](dataset/normalization.py) | 只从训练集统计 state/action 均值、标准差、极值 |
| [export_dataset.py](export_dataset.py) | 导出 CLI；无 `actions` 时明确拒绝，不把 `actuator_ctrl` 当模型 Action |
| [configs/round_table_contract.yaml](configs/round_table_contract.yaml) | round-table 瓶子交付契约 |

## 运行

在项目根目录执行。处理单个已存在的 03 episode：

```bash
.venv/bin/python 06_data_process/process_episode.py \
  --input out/team03/episode_001 --output out/team06/episode_001 \
  --copy-images
```

批量校验、处理、划分和统计：

```bash
.venv/bin/python 06_data_process/validate_dataset.py \
  --input out/team03 --output out/team06/validation.json

.venv/bin/python 06_data_process/process_dataset.py \
  --input out/team03 --output out/team06/processed --copy-images

.venv/bin/python 06_data_process/split_dataset.py \
  --processed --input out/team06/processed \
  --output out/team06/split.json --seed 7

.venv/bin/python 06_data_process/dataset_report.py \
  --input out/team06/processed --output out/team06/summary.json
```

模型数据导出（需要 episode 含语义 `actions` 和 `action_order`）：

```bash
.venv/bin/python 06_data_process/export_dataset.py \
  --episodes out/team06/processed \
  --split out/team06/split.json \
  --contract 06_data_process/configs/round_table_contract.yaml \
  --output out/team06/dataset_v1
```

2026-11-28 round-table 交付（`scenes/episodes`，MP4+NPZ+JSONL）先转换再处理：

```bash
# 1) 06 适配：抽取 head/wrist 帧，写 episode-1.0
.venv/bin/python 06_data_process/import_delivery.py \
  --input scenes/episodes --output out/team06/delivery_raw

# 2) 校验/清洗
.venv/bin/python 06_data_process/process_dataset.py \
  --input out/team06/delivery_raw --output out/team06/delivery_processed

# 3) 按 episode 划分
.venv/bin/python 06_data_process/split_dataset.py --processed \
  --input out/team06/delivery_processed \
  --output out/team06/delivery_split.json --seed 7

# 4) 数据集统计
.venv/bin/python 06_data_process/dataset_report.py \
  --input out/team06/delivery_processed \
  --output out/team06/delivery_summary.json

# 5) 模型数据导出；--link-images 可硬链接帧，避免复制 10 万张图
.venv/bin/python 06_data_process/export_dataset.py \
  --episodes out/team06/delivery_processed \
  --split out/team06/delivery_split.json \
  --contract 06_data_process/configs/round_table_contract.yaml \
  --output out/team06/delivery_dataset_v1 \
  --link-images
```

`import_delivery.py` 默认会核验 `manifest.json`/`delivery_verification.json` 的帧数、视频 20 Hz/320×240、`motion.npz` 与 `trajectory.jsonl` 的 observation/action 一致性。它不修改 `scenes/episodes` 原始交付。

2026-11-28 交付视频的 RGB-only 瓶子目标检测（无深度，不读 `pos` 真值）：

```bash
.venv/bin/python 06_data_process/detect_video_target.py \
  --input scenes/episodes --camera head \
  --output out/team06/perception_delivery_v1

# 单 episode、抽帧叠加框
.venv/bin/python 06_data_process/detect_video_target.py \
  --input scenes/episodes --limit 1 --camera head \
  --overlay-every 100 \
  --output out/team06/perception_delivery_smoke
```

输出 `TargetEstimate.position_world=None`、`frame="camera_pixel"`；只返回 2D bbox、像素中心和 confidence。

## 2026-11-28 交付运行结果

- `import_delivery.py`：100/100 episode 转换成功；100 个 episode、51,884 个控制周期、103,768 张 head/wrist 帧
- `validate_dataset.py --no-verify-images`：100 valid，0 invalid
- `process_dataset.py`：100 成功，0 失败
- `split_dataset.py`：train 80 / val 10 / test 10，seed 7
- `dataset_report.py`：51,884 samples、总时长 2,594.2 s、成功率 100%
- `export_dataset.py --link-images`：100 episodes；state 9 维、action 6 维；
  `normalization.json` 只使用 80 个 train episode；图像硬链接，不额外复制

关键产物：

```text
out/team06/delivery_raw/           # 转换后的 episode-1.0 + 帧
out/team06/delivery_processed/     # 06.2 校验/清洗结果
out/team06/delivery_split.json
out/team06/delivery_summary.json
out/team06/delivery_validation.json
out/team06/delivery_dataset_v1/    # 06.3 模型数据
```

## 验收与边界

- **06.1**：当前只保留 round-table 瓶子 RGB 目标。合成测试覆盖红盖检出、无目标、大红墙拒绝；现有交付实测：100/100 episodes、51,884/51,884 head 帧检出红盖，valid_ratio=1.0，全局平均 confidence 0.822，输出 `frame="camera_pixel"`。交付无深度，因此不伪造 `position_world`。
- **06.2**：正常 episode、非法数值、时间断裂、缺失图像、重复时间/重复转移、图像解码失败、元数据计数不一致；坏数据必须失败，不静默跳过；`qpos/qvel` 必须从策略数据剔除；同一 episode 不得跨训练/验证集。
- **06.3**：使用 `configs/round_table_contract.yaml`；归一化只从训练集统计；`actuator_ctrl` 不得作为模型 Action。`vla_training_dataset: true` 仅表示导出格式满足契约，不代表已有可用模型或已训练。

详细字段见 [DATA_CONTRACT.md](DATA_CONTRACT.md) 和 [MODEL_DATA_CONTRACT.md](MODEL_DATA_CONTRACT.md)。

## 测试

```bash
.venv/bin/python -m pytest -q
```

`pytest.ini` 同时收集 `05_benchmark/tests` 与 `06_data_process/tests`。06 测试不依赖 03 数据：

- `test_bottle.py`：交付视频的 RGB-only 瓶子红盖检测、无目标/大红墙拒绝
- `test_validator.py`：非法数值、时间断裂、缺失图像、重复时间、actions/action_order
- `test_processor.py`：特权字段剔除、输出目录保护、图像复制/引用
- `test_split.py`：确定性、episode 级互斥、processed 数据划分
- `test_timing.py`：RGB/控制时间对齐、最近图像索引与最大延迟
- `test_delivery.py`：MP4+NPZ+JSONL 交付转换、语义 action 映射、导出契约
- `test_export.py`：契约导出、训练集归一化、缺失语义动作拒绝
- `test_statistics.py`：数据集统计和来源汇总
