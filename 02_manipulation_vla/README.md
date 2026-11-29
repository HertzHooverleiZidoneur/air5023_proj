# 02 · Manipulation & VLA 操作与模型组

负责机械臂、夹爪、抓取规划、VLA 推理与适配，以及整项任务的编排。负责人：待认领。总分工见 [协作手册](../docs/development/README.md)。

## 现有文件和运行

| 文件 | 当前能力 |
|---|---|
| [manipulation/arm_controller.py](manipulation/arm_controller.py) | 五个独立手臂坐标的有界 IK |
| [manipulation/grasp.py](manipulation/grasp.py) | 抓取候选、路径碰撞检查、到位判定和失败恢复 |
| [manipulation/tcp_retarget.py](manipulation/tcp_retarget.py) | G1 TCP 位置迁移、圆桌承托检查和撤手 |
| [tasks/task_execution.py](tasks/task_execution.py) | 任务状态机、状态预算、重试与验收 |
| [vla/policy_interface.py](vla/policy_interface.py) | `reset/predict` 协议和动作块执行循环 |
| [vla/observation_adapter.py](vla/observation_adapter.py) | 明确状态顺序、图像、时间与夹爪归一化 |
| [vla/action_adapter.py](vla/action_adapter.py) | 标准 Action、范围校验与执行 |
| [vla/octo_policy.py](vla/octo_policy.py) | 02.2 的 Octo 客户端、图像处理与 CMU Stretch 动作映射 |
| [serve_octo.py](serve_octo.py) | 独立加载固定版本的 Octo 权重并提供本机推理 |
| [run_task.py](run_task.py) | GUI / headless 入口，可选脚本、视觉、VLA 或混合抓取 |
| [run_tcp_retarget.py](run_tcp_retarget.py) | 圆桌水瓶抓放，可从固定 dock 起步或先导航到桌边 |

在项目根目录运行。默认使用脚本策略，加 `--linger 30` 可在任务结束后保留仿真窗口。

```bash
.venv/bin/python 02_manipulation_vla/run_task.py --linger 30
.venv/bin/python 02_manipulation_vla/run_task.py --headless --no-cameras --output out/team02/scripted
.venv/bin/python 02_manipulation_vla/run_task.py --headless --strategy visual --output out/team02/visual
.venv/bin/python 02_manipulation_vla/run_task.py --headless --strategy vla \
  --policy vla.mock_policy:HoldPositionPolicy --output out/team02/vla_mock
```

各条路线均先调用 01 的导航接口停靠岛台，再用 05 的物理判据验收抓取。`scripted` 使用仿真杯子位置。`visual` 和 `hybrid` 使用 06 的红色检测、头部相机位姿和固定厨房的台面标定来估计杯子位置。可以用 `--target-provider 模块:工厂` 接入 06 的后续实现，工厂返回一个接收 `Observation` 并输出世界坐标 `[x, y, z]` 或 `None` 的函数。`vla` 将停靠后的 `Observation` 交给 `--policy` 指定的策略。`hybrid` 先通过逆运动学对准杯子，再调用模型夹持，由控制器锁爪和抬升。

`HoldPositionPolicy` 用于验证 VLA 接口和超时路径。它保持原位，预期以 `policy_budget_exhausted` 和退出码 1 结束。接真实模型时，工厂返回实现 `reset/predict` 的对象，并在实际加载 checkpoint 后提供 `checkpoint_id`。推理客户端应设置自己的墙钟超时，状态机预算用仿真时间计算。

## 圆桌水瓶抓放

`run_retarget(robot, replay, ...)` 接收已停稳的机器人实例。示例入口默认使用 `dock.json`，加 `--navigate` 可先自主停靠，再用同一个仿真实例抓放。运行命令、输入数据和验收结果见 [抓放交接说明](examples/g1_tcp_round_table/README.md)。

## 参数与日志

- [grasp.yaml](../configs/grasp.yaml) 配置候选、夹爪补偿、预抓取距离与到位容差。02.1 在独立的仿真状态中检查离散路径，执行中每个控制周期检查接触。夹空时张开夹爪、检查退回路径并尝试下一候选。
- [task_execution.yaml](../configs/task_execution.yaml) 配置 02.3 的导航、定位、操作和策略预算。导航与定位各有重试上限，抓取候选列表限制操作尝试次数。
- `state_trace.json` 记录状态转换、起止时间和重试原因。`metrics.json` 记录是否成功、失败阶段、抓取候选结果和模型状态。`stages.json` 和 `success_trace.json` 保留物理状态与接触记录。

## 02.2 · Octo Small 1.5

模型使用公开的 Octo Small 1.5 预训练权重和 checkpoint 自带的 `cmu_stretch` 动作统计。安装器将推理依赖装进 `.tools/octo-venv`，并下载约 547 MB 的权重到 `.cache/octo`。安装完成后，服务默认通过 CPU 在本机推理。 [模型卡](https://huggingface.co/rail-berkeley/octo-small-1.5) · [公开 CMU Stretch 数据](https://huggingface.co/datasets/lerobot/cmu_stretch)

首次安装并在一个终端启动服务。

```bash
bash 02_manipulation_vla/install_octo.sh
.tools/octo-venv/bin/python 02_manipulation_vla/serve_octo.py
```

看到 `Octo available` 后，在另一个终端运行仿真。下面的命令在停靠岛台后执行一次模型动作并结束，适合验证接线。

```bash
.venv/bin/python 02_manipulation_vla/run_task.py --headless --strategy vla \
  --policy vla.octo_policy:create_policy --policy-seconds 0.2 \
  --output out/team02/octo_smoke
```

单次推理验收看 `metrics.json` 中的 `vla_loaded: true`、`checkpoint` 和 `policy_ticks: 4`。短跑预期结束于 `policy_budget_exhausted`。进行完整抓取评测时可省略 `--policy-seconds`。本机服务默认为 `http://127.0.0.1:8765`，客户端可通过 `AIR5023_OCTO_URL` 和 `AIR5023_OCTO_TIMEOUT` 配置地址和单请求的墙钟超时。

| 项目 | 适配约定 |
|---|---|
| 观测 | 停靠后传入抓取指令。原始头部 RGB 顺时针旋转 90°，缩放为 `256×256`，保留两帧历史和有效掩码。推理服务只接收图像、文字、掩码和采样种子。 |
| 动作 | Octo 返回 4 步、每步 7 维的预测，服务用 `cmu_stretch` 的统计数据反归一化。该数据的第 0 维为伸缩增量，第 2 维为升降增量，单位为米，第 6 维为夹爪开合，0 闭合、1 张开。横移与旋转维度为零。 |
| 执行 | 每次执行预测中的首步并重新观察。以测得的伸缩、升降位置和上次下发的目标为基础，将增量转换成绝对关节目标。5 Hz 模型步在默认 20 Hz 控制频率下保持 4 个周期，底盘停驻。 |

在固定厨房中，单次预测成功转换并执行了 4 个控制周期。完整试跑执行了 225 次预测、900 个控制周期，夹爪未接触红杯，任务以 `policy_budget_exhausted` 结束。仿真抓取结果以 05 的物理判据为准。

### 用 Octo 夹持并抬起红杯

看到 `Octo available` 后，运行正式入口的混合策略。若推理服务用 `--port 8767` 启动，在运行命令前设置 `AIR5023_OCTO_URL=http://127.0.0.1:8767`。

```bash
.venv/bin/python 02_manipulation_vla/run_task.py --strategy hybrid \
  --policy vla.octo_policy:create_policy --linger 20 --output out/team02/octo_hybrid
```

窗口在模型接管夹持时对准夹爪。双指连续接触杯子 0.2 秒后，控制器锁爪并执行带碰撞检查的抬升。每个候选位置的模型夹持预算由 `hybrid_policy_timeout_seconds` 配置，默认 6 仿真秒。加 `--headless` 可从终端运行。`metrics.json` 中的 `success`、`checkpoint` 和 `policy_ticks` 记录任务是否通过、加载的模型和执行的模型动作周期数。

05 的 Benchmark 提供 `hybrid_red_cup` 用于独立评分。运行命令见 [Benchmark v2 指南](../05_benchmark/V2_GUIDE.md#策略与权限)。

## 交接和验收

01 提供导航，06 提供观测/处理后的数据，07 提供仿真执行，04 后续提供真实执行后端，05 提供统一判据。

`Policy.predict(Observation)` 返回 `Sequence[Action]`，一个 Action 对应一个控制周期，当前动作块最多 1 秒。测试覆盖三个可达位置、不可达、阻挡、夹空后重试、到位超时和任务状态转换。运行 `.venv/bin/python -m pytest -q` 执行回归。抓取场景测试需要先生成厨房。
