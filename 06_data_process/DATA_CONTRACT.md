# 03 → 06 → 02 数据契约

版本：`data-contract-1.0`（2026-11-25）

## 1. 03 → 06：原始 episode

目录结构：

```text
episode_dir/
├── episode.json
├── trajectory.npz
├── images/                 # 可选
│   ├── 000000_head.png
│   ├── 000000_wrist.png
│   └── ...
└── stages/                 # 03 的诊断产物，06 不依赖
```

`episode.json` 必需字段：

| 字段 | 要求 |
|---|---|
| `schema_version` | `episode-1.0` |
| `samples` | 正整数，与数组第一维一致 |
| `state_order` | 非空、唯一字符串列表 |
| `actuator_order` | 非空、唯一字符串列表 |
| `images` | 图像个数，`0` 表示无图像 |
| `control_hz`, `camera_hz` | 正数，建议 `camera_hz <= control_hz` |
| `action_semantics` | 字符串；说明动作语义 |
| `state_units` | 字符串；米/弧度/夹爪标定 |
| `instruction` | 字符串 |
| `controller` | 字符串 |
| `seed` | 整数 |
| `scene_sha256` | 64 位 SHA-256 hex |
| `result` | 对象，至少含布尔 `success` |
| `privileged_fields` | 可选；包含 `qpos/qvel` 时应声明 |
| `episode_id` | 可选；稳定 ID，缺省用目录名 |
| `action_order` | 含语义 `actions` 时必需 |
| `action_semantics` | 含语义动作时建议明确写 `semantic action contract` |

`trajectory.npz` 必需数组：

| 数组 | 形状 | 说明 |
|---|---|---|
| `time` | `(N,)` | tick 开始仿真时间 |
| `next_time` | `(N,)` | tick 结束仿真时间，等于 `time + 1/control_hz` |
| `state` | `(N, len(state_order))` | tick 开始状态 |
| `next_state` | `(N, len(state_order))` | tick 结束状态；`state[1:] == next_state[:-1]` |
| `actuator_ctrl` | `(N, len(actuator_order))` | MuJoCo 底层执行器控制，**不是模型 Action** |
| `image_index` | `(N,)` int | 本 tick 结束后的图像索引；无图像为 `-1` |
| `image_time` | `(images,)` | 每张图采样时间，严格递增 |
| `actions` | 可选 `(N, len(action_order))` | 语义 Action；06.3 导出必需 |
| `qpos/qvel` | 可选 | 仿真特权真值，06 输出时剔除 |

图像约定：

- 文件名 `%06d_head.png` / `%06d_wrist.png`，索引对应 `image_time`。
- 图像为 RGB uint8 HWC，保留原始相机方向。
- 图像索引引用必须满足 `0 <= image_index < images`，且 `0 <= next_time - image_time[index] <= 1/camera_hz`。

06 的失败原则：非法数值、形状不匹配、时间断裂、状态断裂、缺图、图像解码失败、重复时间/重复转移都会失败；不静默跳过。

## 1b. 2026-11-28 round-table 交付格式

`scenes/episodes/episode_XXX/` 包含：

```text
motion.npz              # timestamp, observation_state, action, actuator_ctrl_last_substep,
                        # actuator_names, phase, frame_index
trajectory.jsonl        # 每行 diagnostics（t, observation_t, pos, tcp, ...）
metrics.json            # passed, peak_lift_m, ... 
d435i_camera_rgb.mp4    # head 320x240, 20 Hz
d405_rgb.mp4            # wrist 320x240, 20 Hz
```

`scenes/manifest.json` 与 `delivery_verification.json` 提供 100 个 episode 的帧数、轨迹 hash、
成功率、抬升/倾斜等汇总。

06 的 `import_delivery.py` 会把它转换为 `episode-1.0`：

| 交付字段 | 06 字段 |
|---|---|
| `observation_state[:, 6:9]` | `base_x/base_y/base_yaw` |
| `observation_state[:, 0:5]` | `lift/arm/wrist_yaw/wrist_pitch/wrist_roll` |
| `observation_state[:, 5]` | `gripper_raw` |
| `action[:, :5]` + `action[:, 5]` | `actions`（`lift/arm/wrist_yaw/wrist_pitch/wrist_roll/gripper`） |
| `actuator_ctrl_last_substep` | `actuator_ctrl` |
| `timestamp` | `time` / `image_time` |
| `frame_index` | `image_index` |
| MP4 第 i 帧 | `images/%06d_head.png`、`images/%06d_wrist.png` |

转换后 `state_order` 为
`base_x, base_y, base_yaw, lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper_raw`；
`action_order` 为
`lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper`。
`pos`/`tcp` 等瓶子特权诊断只保留在 delivery provenance 中，不进入模型 Observation。

## 2. 06 → 01/02：在线观测与目标

`perception.observation.Observation` 保持现有 RGB/状态/时间字段；当前 round-table 瓶子交付使用视频帧，不包含深度字段：

```python
Observation(
    instruction, state, images, image_time,
    embodiment="stretch3",
)
```

`TargetEstimate`：

```python
TargetEstimate(
    position_world: np.ndarray | None,
    confidence: float,
    timestamp: float,
    valid: bool,
    reason: str,
    camera: str,
    bbox_xywh: tuple[int, int, int, int] | None,
    pixel_uv: tuple[float, float] | None,
    depth_m: float | None,
    frame: str = "world_z_up",
)
```

调用方只应依据 `valid` 分支。无效时 `position_world is None`。

当前只保留 round-table 瓶子路径：

- `label="bottle"`
- `frame="camera_pixel"`
- `position_world=None`
- 有效目标只提供 2D `bbox_xywh`、`pixel_uv`、`confidence`

交付没有深度，06.1 不伪造三维坐标。`TargetEstimate` 的 `position_world`/`depth_m` 字段保留为未来扩展，但瓶子路径不使用。

瓶子检测的常见 `reason`：

- `no_red_cap`
- `rejected_candidates:cap_too_large`（红色墙面/大平面）
- `rejected_candidates:cap_aspect`
- `rejected_candidates:cap_fill`
- `rejected_candidates:low_confidence`
- `invalid_rgb`

## 3. 06 → 02：处理后数据

`process_episode` 输出：

```text
processed_dir/
├── transitions.npz
├── report.json
├── manifest.json
└── images/                 # --copy-images 时
```

`transitions.npz` 只保留：

`time, next_time, state, next_state, actuator_ctrl, image_index, image_time`，以及可选 `actions`。
`qpos/qvel` 永远不进入该文件。

`report.json` 保持旧字段并新增：

- `episode_id`
- `quality`：样本、图像、重复、丢帧、文件 hash 等
- `warnings`
- `provenance`
- `excluded_privileged_fields`
- 可选 `actions_shape` / `action_order`
- `vla_training_dataset: false`：单 episode 处理结果不是训练数据集

## 4. 06.3 模型数据导出

见 [MODEL_DATA_CONTRACT.md](MODEL_DATA_CONTRACT.md)。核心约束：

1. 必须先有 `actions` 和 `action_order`；`actuator_ctrl` 不被接受。
2. 归一化统计只来自 train split。
3. 数据集清单必须记录 contract、split、episode 来源、图像和版本。
4. 不含 `qpos/qvel`。
