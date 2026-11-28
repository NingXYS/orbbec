# Orbbec RGB-D Robotic Manipulation & Wire Harness Assembly

> **Orbbec RGB-D Perception · YOLO-Seg / SAM2 · GraspNet 6-DoF · VLM Grounding · MoveIt 2 · Piper X & AR6E-R700 Real Robot**

一个面向真实机器人操作场景的 RGB-D 视觉感知与运动规划工程仓库。项目围绕 **Orbbec 深度相机 + ROS 2 / MoveIt 2** 技术栈，完整沉淀了三个递进演进的子项目，涵盖从通用桌面 6-DoF 抓取、语义目标定位，到工业线束识别与自动装配的全链路实现。

---

## 子项目总览（Projects Overview）

| 子项目 | 状态 | 相机 | 机械臂 / 平台 | 核心链路 | 主入口 |
|---|---|---|---|---|---|
| **1. 线束视觉识别与自动抓取装配** | **当前主力** | Gemini 305（SW 对齐） / DaBai DC1 | AgileX **Piper X**（ROS 2 Humble + MoveIt 2） | YOLO-Seg 两级分割（+ SAM2 兜底）→ 3D 弧长 14 mm 夹持策略 → 抓取 / 预旋转 / 直线装配 / 回起始位 | `scripts/start_host_ui.sh` 或 `scripts/run_auto_wire_grasp.sh` |
| **2. GraspNet + VLM 语义目标定位** | 早期项目 | Gemini 336L / DaBai DC1 / Astra Pro Plus | 离线 / 桌面实机感知闭环 | RGB-D 对齐 → 点云 → GraspNet-baseline 6-DoF 候选 + VLM 自然语言点名 3D 质心匹配 | `scripts/run_live_gui.py` / `scripts/run_pipeline.py` |
| **3. AR6E-R700 双臂 MoveIt 2 安全执行** | 独立验证 | — | **AR6E-R700**（Humble ↔ Jazzy 跨机） | 关节姿态示教录制 → YAML 管理 → 限位失败路径测试 → 真机双位姿执行验收 | `arm/moveit_two_joint_goals.py` |

---

## 项目一：线束视觉识别与 Piper X 自动抓取装配系统

面向柔性线束（金属端子 + 绝缘线身）的视觉定位、防碰撞抓取与固定工位装配系统，支持**本地 Web 上位机**与**命令行全自动**两种作业模式。

### 系统架构

```mermaid
flowchart LR
    CAM["Orbbec Gemini 305<br/>(SW Align 1280×800)"] --> DAEMON["常驻视觉守护服务<br/>camera / yolo / can_feedback"]
    DAEMON --> SEG["YOLO-Seg 两级分割<br/>+ 间隙/端子深度桥接"]
    SEG -.->|未训练线材兜底| SAM2["SAM2 交互确认"]
    SEG --> POLICY["3D 弧长 14 mm 夹持策略<br/>闭合轴 ⟂ 局部切向 (85–90°)"]
    SAM2 --> POLICY
    POLICY --> GATE["手眼标定 + 135 mm TCP<br/>+ 来源/安全门控"]
    GATE --> MOVEIT["Piper X MoveIt 2<br/>抓取 → 预旋转 → -Y 30 mm 装配 → +Y 退刀 → 回起始位"]
    UI["本地 Web 上位机<br/>127.0.0.1:8765"] <--> DAEMON
    UI <--> MOVEIT
```

### 核心能力

- **Gemini 305 软件对齐深度与局部支撑面**：使用 `AlignFilter(TargetDistortion=1.0)` 将 `1280×800` 深度软件对齐到彩色帧，自动从对齐点云拟合局部支撑面法向与真实 3D 线身弧长，无需棋盘格入镜；同时保留 `DaBai DC1` 固定平面兼容模式。
- **YOLO-Seg 两级分割与深度/间隙桥接**：第一级 YOLOv8x-seg 分割线身与金属端子，第二级局部暗线追踪与间隙桥接修复短线/遮挡断裂，端子深度锚点桥接处理高台边缘悬空线身双目遮挡；遇未训练线材可无缝切换 SAM2 交互兜底。
- **Fail-Closed 夹持策略**：沿金属/绝缘交界后退 **14 mm** 真实 3D 弧长作为夹持中心，要求夹爪闭合方向垂直于线身切向（85–90° 校验）；缺少真实尺度、路径歧义或有效深度不足时显式阻断，绝不把相机系预览冒充机器人可执行位姿。
- **全链路 MoveIt 2 装配与回起始位**：支持固定装配终点示教、预旋转角度/支点/速度校验、沿 `base_link -Y` 直线 30 mm 恒速插入（≤ 10 mm/s）、装配后自动松爪、沿 `+Y` 直线 30 mm 退刀及安全回起始位。
- **工业级本地 Web 上位机（`web_ui/`）**：基于 `Starlette + Uvicorn + SSE`（零外部 CDN，离线可用），严格限定 `127.0.0.1` 回环监听与双 Python 环境硬隔离（`.conda` 视觉后端 + `/usr/bin/python3` ROS 2 5 Hz 遥测桥接），支持 CAN0 只读检查、驱动启停、拖动示教记录、深度悬停探针与分步/一键安全执行。
- **常驻视觉守护服务（`vision_daemons.sh`）**：提供 `camera_daemon`、`yolo_daemon`、`can_feedback_daemon` 常驻进程，消除重复冷启动开销。

### 快速启动

**方式 A：本地 Web 上位机（推荐）**

```bash
cd /home/ning/orbbec/graspnet_orbbec
bash scripts/start_host_ui.sh
# 浏览器打开 http://127.0.0.1:8765/
# 纯离线查看历史快照/报告：bash scripts/start_host_ui.sh --no-ros-bridge
```

**方式 B：双终端命令行全自动抓取**

```bash
# 终端 A：启动 Piper X 官方驱动、MoveIt 2 与 RViz（默认 auto_enable=false，5% 速度门控）
cd /home/ning/orbbec
bash bringup/piper_x/start_real_control.sh

# 终端 B：一键采图 → 自动识别 → 选最优候选 → MoveIt 规划验收（默认不发真机运动）
cd /home/ning/orbbec/graspnet_orbbec
bash scripts/run_auto_wire_grasp.sh

# 确认规划无误后下发真机执行（带固定装配转移）：
bash scripts/run_auto_wire_grasp.sh --execute
```

详细操作与故障排查见 [Web 上位机操作手册](graspnet_orbbec/docs/HOST_UI.md) 与 [Piper X 真机抓取日常手册](graspnet_orbbec/docs/REAL_GRASP_STARTUP.md)。

---

## 项目二：GraspNet + VLM 语义目标定位与 6-DoF 抓取规划

面向通用桌面物体的 RGB-D 感知、自然语言目标点名与 6-DoF 抓取候选生成系统，重点验证感知几何链路与真实失败边界。

### 感知流程

```mermaid
flowchart LR
    CAM["Orbbec RGB-D<br/>(336L / DC1 / Astra)"] --> ALIGN["RGB-D 对齐"]
    ALIGN --> CLOUD["点云反投影与工作空间裁剪"]
    ALIGN --> VLM["VLM 自然语言点名 → 2D BBox"]
    CLOUD --> GN["GraspNet-baseline 6-DoF 推理"]
    VLM --> LOC["中位数带宽稳健 3D 质心"]
    GN --> MATCH["几何过滤与目标候选匹配"]
    LOC --> MATCH
    MATCH --> GUI["实时连续推理 GUI / 3D 可视化"]
```

### 已验证定量指标与系统边界

| 子系统 | 实测结果（带测试场景边界） |
|---|---|
| **Gemini 336L 取流** | 短时复测 **30.06 FPS**；长时稳定性约 **29.96 FPS / 1031 s / 30,901 帧 / 0 错误** |
| **GraspNet 推理** | 平均约 **176 ms / 5.68 FPS**（冻结场景，RTX 4060 Laptop） |
| **VLM 目标点名** | **36 / 36 = 100%**，平均 **1.15 s**、最大 **2.36 s**（冻结桌面评测集） |
| **BBox → 3D 质心** | 平均 **0.45 ms**、最大 **0.63 ms**；有效深度不足显式抛出 `InsufficientDepthError` |

> **负结果记录（Phase 2）**：在侧视办公桌场景中，VLM 点名虽达 36/36，但“目标 → GraspNet 最近候选”闭环高亮为 **0/33**，原因为侧视视角、有效抓取候选集中在错误工作区、白色/反光物体深度空洞以及未做俯视工位手眼标定。仓库保留该负结果而非包装为成功 Demo。

### 快速启动

```bash
cd /home/ning/orbbec/graspnet_orbbec
source scripts/activate.sh

python scripts/run_live_gui.py --no-target          # 实时连续抓取 GUI
python scripts/run_pipeline.py --once --live        # 单帧 RGB-D + GraspNet 推理并存盘
python infer/run_demo.py                            # 官方 example_data 离线单次验证
```

---

## 项目三：AR6E-R700 双臂 MoveIt 2 跨机通信与安全执行

针对致行 AR6E-R700 双臂机器人的 ROS 2 跨机（笔记本 Humble ↔ 控制器 Jazzy）MoveIt 2 控制工具链：

- **工具链模块**（`graspnet_orbbec/arm/`）：`record_joint_pose.py`（关节姿态录制）、`poses_io.py`（YAML 姿态管理）、`moveit_two_joint_goals.py`（双目标规划与执行）、`move_errors.py`（限位/超限失败路径分类）。
- **真机实测结果（2026-09-14）**：在 `dual_arms` 规划组、速度缩放 `0.10` 条件下完成 pose **B → A**（最大关节误差 **0.278°**，约 **2.19 s**）与 **A → B**（最大关节误差 **0.315°**，约 **2.19 s**）的授权真机执行验收。

---

## 多相机后端与 SDK 隔离

代码通过 `capture/` 后端隔离不同版本的 Orbbec SDK，避免在同一进程混用：

| 相机型号 | SDK 后端 | 对齐方式与用途 |
|---|---|---|
| **Gemini 305** | PyOrbbecSDK v2 | **当前线束装配主力**；`1280×800` 软件 D2C 对齐（含畸变目标），自动拟合局部支撑面 |
| **DaBai DC1** | PyOrbbecSDK v1 | 硬件 D2C（`640×480`）；用于桌面抓取与线材固定平面兼容模式 |
| **Gemini 336L** | PyOrbbecSDK v2 | 阶段二 RGB-D / VLM / GraspNet 定量评测设备 |
| **Astra Pro Plus** | PyOrbbecSDK v1 + V4L2 回退 | 阶段一对比验证 |

---

## 仓库目录结构

```text
orbbec/
├── README.md                       # 仓库总览与三项目分块说明
├── SECURITY.md                     # 凭据管理与机器人安全边界规范
├── bringup/
│   └── piper_x/                    # Piper X 官方真机驱动、MoveIt 与 RViz 统一启动入口
├── scripts/                        # 顶层环境激活脚本
└── graspnet_orbbec/
    ├── web_ui/                     # 本地 Web 上位机（Starlette + SSE + ROS 2 桥接 + Canvas UI）
    ├── segmentation/               # YOLO-Seg 两级分割、SAM2 交互分割、3D 弧长夹持策略
    ├── arm/                        # Piper X 装配目标/守护进程/手眼桥接 & AR6E MoveIt 工具链
    ├── capture/                    # 多相机后端（Gemini 305 / DC1 / 336L / Astra）与对齐
    ├── pointcloud/                 # 点云反投影、工作空间裁剪与质量评估
    ├── infer/                      # GraspNet-baseline 6-DoF 推理与几何过滤
    ├── vlm/                        # VLM 自然语言点名与中位数带宽 3D 定位
    ├── viz/                        # RGB / 点云 / 抓取框三图与 3D 可视化
    ├── common/                     # 配置加载、路径管理与守护进程 IPC
    ├── configs/                    # 相机参数、手眼/工具标定、固定装配点与起始位配置
    ├── scripts/                    # 启动脚本、守护管理、评测与标定记录工具
    ├── docs/                       # 核心文档（含 docs/README.md 索引与 docs/archive/ 归档）
    └── tests/                      # 离线单元测试套件
```

---

## 环境部署与自动化测试

仓库使用**项目内隔离的 Conda 环境**（`graspnet_orbbec/.conda/`），不污染全局环境；Web 上位机与官方驱动严格隔离系统 `/usr/bin/python3`（ROS 2 Humble）。

```bash
git clone https://github.com/NingXYS/orbbec.git
cd orbbec/graspnet_orbbec

bash scripts/setup_env.sh          # 首次部署：安装依赖并编译 CUDA 扩展
source scripts/activate.sh         # 激活仓库内环境
sudo bash scripts/install_udev.sh  # 安装 Orbbec USB 权限规则
```

运行离线自动化测试套件：

```bash
cd /home/ning/orbbec/graspnet_orbbec
./.conda/bin/pytest -q
```

---

## 文档导航

完整索引见 [graspnet_orbbec/docs/README.md](graspnet_orbbec/docs/README.md)：

- **线束装配（Piper X）**：[Web 上位机手册](graspnet_orbbec/docs/HOST_UI.md) · [真机日常手册](graspnet_orbbec/docs/REAL_GRASP_STARTUP.md) · [故障排查](graspnet_orbbec/docs/REAL_GRASP_TROUBLESHOOTING.md) · [固定装配目标](graspnet_orbbec/docs/ASSEMBLY_FIXED_TARGET.md) · [MoveIt 抓取适配](graspnet_orbbec/docs/MOVEIT_VISION_GRASP.md) · [夹持策略](graspnet_orbbec/docs/WIRE_GRASP_POLICY.md) · [迁移部署](graspnet_orbbec/docs/PORTABLE_DEPLOYMENT.md)
- **GraspNet + VLM**：[阶段一部署](graspnet_orbbec/docs/DEPLOY.md) · [DaBai DC1 接入](graspnet_orbbec/docs/DABAI_DC1.md) · [阶段一报告](graspnet_orbbec/docs/STAGE1_TEST_REPORT.md) · [阶段二报告](graspnet_orbbec/docs/phase2_report.md)
- **AR6E-R700 MoveIt 2**：[跨机 ROS 实测](graspnet_orbbec/docs/cross_host_ros.md) · [安全执行](graspnet_orbbec/docs/moveit_safe_exec.md) · [双位姿验收记录](graspnet_orbbec/docs/MoveIt双位姿验证记录_20260914.md)

---

## 安全边界与相关仓库

- **感知不是运动指令**：相机系检测框、VLM 坐标与抓取预览均不可直接转为机械臂运动指令，必须经过手眼标定、TCP 补偿、关节限位与工作空间门控。详见 [SECURITY.md](SECURITY.md)。
- **凭据安全**：云端 API 密钥仅通过环境变量或被 `.gitignore` 排除的本地文件注入，严禁提交至 Git。
- **相关仓库**：[voice_control](https://github.com/NingXYS/voice_control)（机器人语音交互）· [voice_hub](https://github.com/NingXYS/voice_hub)（多机器人流式语音 Agent 服务）。
