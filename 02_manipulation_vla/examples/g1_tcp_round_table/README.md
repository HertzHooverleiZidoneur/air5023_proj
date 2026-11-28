# G1 示教迁移到 Stretch 3 圆桌抓放

将 G1 真机抓瓶示教在 Isaac 中对齐回放，提取右手捏合中心近似位置（TCP）和开合事件。Stretch 使用自身 IK 跟踪世界坐标中的三维目标。目标夹爪在落桌时沿 Z 下探，确认有桌面承托后松开，停顿 0.55 秒，再撤手。水瓶为自由刚体，夹持和放置依靠接触物理。

示例在固定圆桌和水瓶初始位置上验证。轨迹以仿真中的瓶子位置完成初始对齐。底盘可以从保存的停靠状态起步，也可以使用 01 的导航流程抵达停靠点。200 集 Isaac G1 训练数据由原数据项目管理。

## 运行

从项目根目录运行。首次使用先按[项目安装说明](../../../README.md#快速运行)生成默认厨房。

```bash
.venv/bin/python 03_data_generate/build_round_table.py
.venv/bin/python 02_manipulation_vla/run_tcp_retarget.py --output out/round_table_demo
```

第一条命令用默认厨房（layout 1、style 0、seed 7）生成 `scenes/round_table/generated/kitchen_round_table.xml`。变体以直径 0.90 m、高 0.76 m 的圆桌替换岛台组，并加载水瓶模型。第二条命令从固定停靠状态运行抓放，默认在每个 20 Hz 控制周期采集一对头部和腕部 RGB。采集结果保存在 `--output` 目录，每次使用新目录。

| 输出 | 内容 |
|---|---|
| `images/000000_head.png` 和 `images/000000_wrist.png` | 首个控制样本的两路机载 RGB，保留相机原始方向 |
| `samples.jsonl` | 图像路径、动作前的状态和仿真时间、接下来下发的关节目标及夹爪指令 |
| `episode.json` | 任务文字、采样率、字段顺序、相机尺寸和验收结果 |
| `metrics.json` 和 `trajectory.jsonl` | 抓放判据和控制周期结束后的仿真记录 |

`samples.jsonl` 中 `time_s` 与 `image_time_s` 对齐，动作在此后的一次控制周期内执行，`next_time_s` 为该周期的结束时间。`episode.json` 在整集执行完毕后写出，可据此选择通过验收的示范，再转换成训练端使用的格式。

无窗口采集使用 EGL。加 `--no-cameras` 可跳过 RGB 采集，加 `--gui` 可用 MuJoCo 实时查看，`--render` 可额外保存场景总览图。

生成圆桌后，可从导航场景的起点运行完整流程。

```bash
.venv/bin/python 03_data_generate/build_round_table_navigation.py
.venv/bin/python 02_manipulation_vla/run_tcp_retarget.py --navigate --output out/round_table_integrated
```

导航复用 LiDAR 地图与定位，使用 A* 规划并停到 A 点。停稳后检查位置误差和朝向误差（05 的默认上限是 5 cm 和 5°）以及导航期间的非地面接触。通过检查后，同一台仿真机器人从当前位置执行水瓶抓放。`navigation/` 保存停靠结果和里程计轨迹，根目录的 `metrics.json` 汇总两个阶段的结果。追加 `--gui` 可在同一个窗口观看导航和抓放。

直接跟踪对照使用 `--no-support-projection --no-release-adapt`。使用 `--no-release-adapt` 保留落桌高度修正并跳过松爪停顿和专门撤手。退出码 1 表示物理判据未通过或操作中止。

## 交接文件

| 文件 | 用途 |
|---|---|
| [g1_tcp_source.npz](g1_tcp_source.npz) | 单条示教从 Isaac 回放提取的时间、TCP 位置、XY 旋转和开合事件 |
| [source_manifest.json](source_manifest.json) | 源示教 ID、回放版本、校验值、采样率、标定窗口和字段定义 |
| [Stretch 复跑示例轨迹 CSV](stretch_example_trajectory.csv) | 单次通过验收的 MuJoCo 圆桌抓放记录，包含 518 个控制周期 |
| [场景变体及初始状态](../../../scenes/round_table) | `objects.xml` 和 `assets/` 记录从 G1 圆桌和水瓶模型导出的几何、材质和碰撞。`dock.json` 按名称保存 Stretch 初始关节状态，底盘四元数顺序为 `wxyz` |
| [原实验仿真录像](../../../media/stretch_g1_round_table.mp4) | 从停靠点开始的完整抓放 |

示例 CSV 来自 Stretch 3 执行抓放时的实际仿真记录。每行对应一个 20 Hz 控制周期，`time_s` 以第一个采样为零点，范围为 0.00–25.85 秒。`phase` 标记动作阶段。`base_*`、`tcp_*` 和 `bottle_*` 使用场景世界坐标，长度单位为米，底盘航向为弧度。`tcp_goal_*` 是当期目标，保持阶段沿用关节目标时该列留空。

`target_*` 是当期关节指令，`actual_*` 是周期结束时测得的关节位置。`lift` 与总伸臂量 `arm` 以米计，腕部角以弧度计。`gripper_open_cmd` 记录开合指令，1 为张开，0 为闭合。

源轨迹为 433 帧、24 Hz，时间从 0 到 18 s。闭合和打开分别发生在 2.875 s、13.25 s。执行时对位置做 9 帧二阶 Savitzky–Golay 平滑，以闭合帧为原点，将 XY 位移旋转约 −117.57°，保持位移比例 1，并插值到 20 Hz 控制周期。腕部的姿态仅在离线提取 TCP 时用于计算捏合中心。执行时的 IK 约束 Stretch 的 TCP 位置。

源文件 `replay.usda` 和 `trajectory.jsonl` 来自 `g1_bottle_1103` 的 `left_hand_clear_fixed` 对齐回放。运行示例使用仓库内的 NPZ 和资产。如果已有源回放及其引用的 USD 资源，可在装有 `pxr` 的 Python 环境重新提取：

```bash
mkdir -p out/g1_extract
python 06_data_process/extract_g1_tcp.py \
  /path/to/left_hand_clear_fixed/replay.usda \
  /path/to/left_hand_clear_fixed/trajectory.jsonl \
  out/g1_extract/g1_tcp_source.npz
```

`TcpReplay.load(...)` 校验并加载轨迹。`run_retarget(robot, replay, ...)` 在调用方提供的 MuJoCo 实例中执行，需要机器人已停稳在示例 dock 附近。固定 dock 模式调用 `restore_dock(...)` 初始化，`--navigate` 则直接从导航结束时的仿真状态接续。

## 验收

物理步进为 500 Hz，接触验收每 20 Hz 控制周期采样一次。通过条件包括：

- 两侧橡胶夹爪垫均有受力接触，瓶底比初始稳定位置抬高超过 5 cm 且离开支撑，持续至少 1 秒。
- 松爪前有桌面承托，撤手后 1.5 秒仅由桌面承托，倾角小于 6°，平动速度小于 0.025 m/s。

接触使用 0.01 N 的法向力阈值。`metrics.json` 记录抬升、稳定放置、TCP 跟踪误差和水平落点偏移。落点偏移作为测量项，当前通过条件允许放置在桌面上的不同位置。

`trajectory.jsonl` 包含仿真时间、阶段、世界坐标中的 TCP 目标与实测位置、瓶底位置和接触状态。`target_q` 和 `actual_q` 的顺序是 `lift, arm, wrist_yaw, wrist_pitch, wrist_roll`。前两项单位为米，后三项单位为弧度。这里的 `gripper_command` 表示开度（1 张开、0 闭合），源 NPZ 的 `close` 表示闭合请求。

下表为固定停靠状态起步的实测结果。

| 模式 | 释放与放置结果 |
|---|---|
| 直接跟踪 | 抬升 8.41 cm。松爪前瓶底高于初始稳定位置 4.47 cm，桌面无承托，最终侧倒 |
| 仅修正落桌高度 | 松爪前有桌面承托，随后瓶子倾倒 |
| 下探、承托确认、停顿和撤手 | 抬升 8.41 cm，双垫夹持离桌且高度超过阈值 2.20 s，最终由桌面承托并直立 1.50 s |

完整模式的 TCP 跟踪 RMSE 为 1.56 cm，最终落点距初始位置 6.69 cm。20 Hz 验收采样中无超过阈值的 Stretch 与圆桌接触。重新提取的四个样例数组与仓库文件一致。

固定停靠模式开启默认相机采集后复跑通过。一集包含 518 对头部和腕部 RGB，以及对齐的状态和动作，采样率为 20 Hz。

使用团队导航场景以 `--navigate` 复跑时，A 点停靠的位置误差为 4.53 cm，航向误差为 1.46°。随后抓放也通过验收，最终落点距初始位置 4.31 cm。
