# `graspnet_orbbec` 核心工程模块

> 仓库整体介绍、三大子项目架构与演示说明请见 [根目录 README](../README.md)；完整文档索引请见 [docs/README.md](docs/README.md)。

本目录承载核心视觉感知、线束分割与夹持策略、机械臂 MoveIt 2 适配、本地 Web 上位机及离线测试套件。

---

## 模块职责与独立入口

| 目录 | 职责 | 常用入口 |
|---|---|---|
| `web_ui/` | 本地 Web 上位机（Starlette + SSE + ROS 2 桥接 + Canvas UI） | `bash scripts/start_host_ui.sh` |
| `segmentation/` | YOLO-Seg 两级线束/端子分割、间隙桥接、SAM2 兜底与 3D 夹持策略 | `bash scripts/run_auto_wire_grasp.sh` |
| `arm/` | Piper X 装配目标/守护进程/手眼桥接 & AR6E MoveIt 双目标工具链 | `bash scripts/run_moveit_wire_grasp.sh` |
| `capture/` | Gemini 305 / DaBai DC1 / Gemini 336L / Astra Pro Plus 取流与对齐 | `python capture/run_capture.py --preview` |
| `pointcloud/` | RGB-D 点云反投影、工作空间裁剪与对齐质量评估 | `python pointcloud/run_pointcloud.py --live --save` |
| `infer/` | GraspNet-baseline 6-DoF 抓取推理与几何过滤 | `python infer/run_infer.py --live` |
| `vlm/` | VLM 自然语言目标点名与中位数带宽稳健 3D 质心定位 | `python vlm/run_locator.py` |
| `viz/` | RGB / 点云 / 抓取框三图与 3D 交互可视化 | `python viz/run_viz.py --from-dir output/...` |
| `common/` | 配置加载、路径解析与常驻守护进程 IPC | — |

---

## 日常常用命令

### 1. Piper X 线束视觉抓取与装配

- **Web 上位机（推荐）**：
  ```bash
  cd /home/ning/orbbec/graspnet_orbbec
  bash scripts/start_host_ui.sh
  ```
- **命令行全自动（双终端）**：
  ```bash
  # 终端 A：启动官方驱动与 MoveIt 2
  cd /home/ning/orbbec && bash bringup/piper_x/start_real_control.sh

  # 终端 B：只规划验收 / 真机执行
  cd /home/ning/orbbec/graspnet_orbbec
  bash scripts/run_auto_wire_grasp.sh
  bash scripts/run_auto_wire_grasp.sh --execute
  ```
- 详细手册：[HOST_UI.md](docs/HOST_UI.md) · [REAL_GRASP_STARTUP.md](docs/REAL_GRASP_STARTUP.md) · [REAL_GRASP_TROUBLESHOOTING.md](docs/REAL_GRASP_TROUBLESHOOTING.md)

### 2. GraspNet + VLM 桌面抓取与离线验证

```bash
cd /home/ning/orbbec/graspnet_orbbec
source scripts/activate.sh

python scripts/run_live_gui.py --no-target    # 连续推理 GUI
python scripts/run_pipeline.py --once --live  # 单帧完整推理并保存
python infer/run_demo.py                      # 官方 example_data 单次验证
```

### 3. 离线自动化测试

```bash
cd /home/ning/orbbec/graspnet_orbbec
./.conda/bin/pytest -q
```

---

## 环境与硬件部署

- **仓库内 Conda 环境**：`graspnet_orbbec/.conda/`（Python 3.10 + PyTorch CUDA），通过 `source scripts/activate.sh` 激活。
- **双环境隔离**：ROS 2 Humble 节点与 `web_ui/ros_bridge.py` 强制使用系统 `/usr/bin/python3`，与 `.conda` 隔离。
- **USB 权限**：`sudo bash scripts/install_udev.sh`。
- **跨机迁移**：目录布局与重编译约定见 [PORTABLE_DEPLOYMENT.md](docs/PORTABLE_DEPLOYMENT.md)。
