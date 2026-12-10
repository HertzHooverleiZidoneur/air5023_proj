# 06.3 模型数据契约与导出格式

版本：`model-data-contract-1.0`

当前只保留 `configs/round_table_contract.yaml`，用于 2026-11-28 的 round-table 瓶子交付。02 选定 checkpoint 后，应复制该文件并修改 `target_model`、字段顺序或增加专属 adapter。

## 1. 字段

### state

默认顺序：

```text
base_x, base_y, base_yaw,
lift, arm, wrist_yaw, wrist_pitch, wrist_roll,
gripper
```

- 单位：米/弧度。
- `base_*` 为世界坐标，Z 向上。
- `gripper` 归一化到 `[0, 1]`；源字段 `gripper_raw` 使用官方 `[-0.376, 0.56]` 标定：
  `gripper = (gripper_raw + 0.376) / 0.936`。

### action

默认顺序：

```text
lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper
```

- `lift/arm`：米。
- 角度：弧度。
- `gripper`：0 闭合、1 张开。
- 交付本身没有底盘速度/头部动作，契约不伪造这些字段。
- **不接受 `actuator_ctrl`**。03 必须记录语义 `actions`，或 02/03 先定义并文档化显式映射；06 不隐式猜测。

### images

- 默认 `head`、`wrist` 两路 RGB。
- 输出为 PNG；可选 resize。
- `normalize: true` 时，导出器生成训练集图像均值/标准差，像素本身保持 0..1 可解码 PNG；模型 adapter 负责应用。
- 图像索引和时间保留在 `episodes/*.npz`。

## 2. 导出产物

```text
dataset_v1/
├── dataset.json          # contract、split、episode 清单、版本
├── normalization.json    # 仅 train split
├── episodes/
│   ├── ep0.npz            # time, next_time, state, actions, image_index, image_time
│   └── ...
└── images/
    ├── ep0/
    │   ├── 000000_head.png
    │   ├── 000000_wrist.png
    │   └── index.json
    └── ...
```

`dataset.json` 关键字段：

- `schema_version: dataset-1.0`
- `contract`
- `split`（seed、ratios、counts）
- `episodes[]`：id、split、npz、images、samples、success、scene_sha256、seed、source、provenance
- `normalization: normalization.json`
- `privileged_fields_excluded: [qpos, qvel]`
- `vla_training_dataset: true`
- `requires_model_adapter: true`

## 3. 划分

- 划分单位是 **episode**，不是 transition。
- 同一 episode 只能属于 train/val/test 之一。
- `normalization.json` 只统计 train split；测试 `test_export.py` 验证 train episode 数量。
- `--split` 可指定固定清单；否则按 `--seed` 自动生成并写出 `*_split.json`。

## 4. 02 需要确认的事项

1. 具体 checkpoint 名称与输入张量布局。
2. 是否需要图像 resize、颜色空间、归一化，以及是否使用两路图像。
3. 动作是绝对目标还是增量；动作块长度；时间对齐。
4. state/action 字段顺序是否采用 `round_table_contract.yaml`。
5. 是否需要 lerobot/OpenPI/GR00T 等专属格式导出器；若是，在 `dataset/export.py` 增加 adapter，而不是改变现有契约语义。

## 5. 为什么现在还标记 `vla_training_dataset: false`

单 episode 处理结果（`process_episode.py`）只是校验后的过渡数据，不含 split/normalization，因此明确标记 false。
只有 `export_dataset.py` 在契约、split、语义 actions 和归一化都具备时，才输出 `vla_training_dataset: true`。
这表示“格式可训练”，不表示已有可用 checkpoint 或已训练模型。

## 6. 2026-11-28 round-table 交付契约

`configs/round_table_contract.yaml` 用于 `scenes/episodes` 的瓶子交付：

- state：`base_x, base_y, base_yaw, lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper`
  - 源字段 `gripper_raw` 是测得夹爪角度，按官方 `[-0.376,0.56]` 归一化。
- action：`lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper`
  - 交付本身没有底盘速度/头部动作，契约不伪造这些字段。
- 图像：head/wrist 两路 320×240、20 Hz。
- 特权信息：`trajectory.jsonl` 的 `pos`/`tcp` 等只保留在 delivery provenance，不进入模型数据。

`import_delivery.py` 先转换，再按通用流程处理/划分/导出。
