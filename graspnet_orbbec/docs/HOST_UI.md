# Piper X 线材视觉抓取与装配 — 本地 Web 上位机操作手册

本手册说明本地 Web 上位机（`graspnet_orbbec/web_ui/`）的架构设计、启动方法、日常操作流程、安全边界及故障排查。

---

## 一、架构与环境隔离说明

上位机严格遵守工程内 **双 Python 环境硬隔离** 与 **本机回环安全边界**：

1. **Web 后端与视觉产物层（`graspnet_orbbec/.conda/bin/python`）**
   - 基于仓库 `.conda` 已安装的 `starlette` + `uvicorn` + 原生 Server-Sent Events（`GET /api/events`）运行，**零外部在线依赖**，离线即开即用。
   - 默认且仅允许监听本机回环地址 `127.0.0.1:8765`（传入 `0.0.0.0` 等非回环地址会被直接拒绝）。
   - 负责只读检查 `can0`、管理官方驱动进程组、调度互斥任务（采图 / YOLO-Seg 识别 / SAM2 兜底 / 示教点位记录 / MoveIt 规划与执行），并提供 RGB、对齐深度伪彩与单点毫米深度查询接口。
2. **ROS 2 状态桥接子进程（系统 `/usr/bin/python3` + ROS 2 Humble）**
   - `web_ui/ros_bridge.py` 作为独立子进程运行，在启动前显式清空所有 `CONDA_*` / `PYTHONPATH` / `LD_LIBRARY_PATH`，加载 `/opt/ros/humble` 与 `agilex_official_ws/install_humble`，固定 `ROS_DOMAIN_ID=93`、`ROS_LOCALHOST_ONLY=1`、`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`。
   - 以 5 Hz 推送六轴角度、法兰与 135 mm 抓取 TCP 位姿、夹爪开口、三大控制器状态与电机/夹爪诊断，并代理 `/piper_x/enable_agx_arm` 与 `/piper_x/emergency_stop`。
3. **Web 前端界面（`web_ui/static/`）**
   - 纯原生 HTML5 + CSS3 + ES Modules + Canvas 2D，**无任何外部 CDN 链接**，内网离线环境 100% 可用。

---

## 二、快速启动

### 1. 日常真机/联调启动（默认启用 ROS 2 状态桥接）

```bash
cd /home/ning/orbbec/graspnet_orbbec
bash scripts/start_host_ui.sh
```

启动后在本地浏览器打开：`http://127.0.0.1:8765/`

### 2. 纯离线查看模式（不启动 ROS 2 桥接，仅浏览历史快照/深度/识别/报告）

```bash
cd /home/ning/orbbec/graspnet_orbbec
bash scripts/start_host_ui.sh --no-ros-bridge
```

可选参数：`--port <端口号>`（默认 `8765`），`--host 127.0.0.1`（仅允许 `127.0.0.1` / `localhost` / `::1`）。

---

## 三、启动前准备：CAN0 只读检查

上位机**绝不在后台执行 `sudo`**。顶部栏 `can0` 徽标实时显示 `/sys/class/net/can0/flags` 与 `ip -details -statistics link show can0` 的只读结果。

若显示 `DOWN` / `STOPPED` / `BUS-OFF`，请先确认旧官方驱动已完全退出，再在终端手动配置 1 Mbps CAN：

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only off
sudo ip link set dev can0 up
ip -details -statistics link show can0
```

确认输出包含 `UP` 与 `bitrate 1000000` 后，点击顶部 `can0` 徽标弹窗中的【刷新状态】。

---

## 四、核心功能操作流程

### 1. 驱动启停与机械臂连接
- **启动驱动**：勾选或取消顶部 `RViz` 复选框（官方 `demo.launch.py` 支持透传 `use_rviz:=false`），点击【启动驱动】，后端以独立进程组启动 `bringup/piper_x/start_real_control.sh`（沿用 `/tmp/piper_x_official_can0.lock` 单实例锁、默认 `auto_enable=false`、5% 速度门控）。
- **安全停止**：点击【安全停止】向驱动进程组发送 `SIGINT`（超时后升级 `SIGTERM`），避免只关 RViz 导致后台节点残留。若驱动是在外部终端启动的，上位机仅提示并禁止强杀，请回原终端 `Ctrl+C`。
- **使能 / 失能**：驱动在线且无任务运行时，点击顶部【使能】或【失能】调用 `/piper_x/enable_agx_arm`。
- **软件急停**：顶部红色【软件急停】按钮常驻可用，会立刻中断当前任务并调用 `/piper_x/emergency_stop`。**重要：发生任何异常时务必优先拍下实体急停按钮！**

### 2. 物理拖动示教设置“开始位置”与“装配终点”
两个点位均采用**物理拖动真机 + 被动双采样 CAN**（两次采样偏差 ≤ 0.5 mm / 0.1° / 各轴 0.1°、核对官方 URDF 六轴限位、自动备份旧配置、原子替换）：

- **开始位置（拍照 / 待命位）** → 保存至 `configs/wire_start_pose.json`：
  1. 将机械臂切入拖动示教模式，摆到合适的拍照/待命安全姿态并放手停稳。
  2. 点击左侧【物理拖动后记录开始位】（约 6 秒，全程被动读取 CAN，不发送使能或运动）。
  3. 记录完成后**退出示教模式**，可先点【仅规划回开始位】验证轨迹，再按需点【移动到开始位】（带二次确认弹窗）。
- **固定装配终点** → 更新 `configs/wire_assembly_fixed_20261106.json`：
  1. 拖动至最终装配点（不是提前 30 mm 入口），停稳后点击【物理拖动后记录装配终点】。
  2. 记录自动保留 `final_approach`（沿 `base_link -Y` 直线 30 mm、限速 ≤ 10 mm/s）。记录后必须退出示教并重新只规划验收。

### 3. 视觉图像、对齐深度图与抓取方向检视
- 中栏顶部下拉框支持选择最新或历史快照（`output/wire_grasp/real_*`）与识别目录（`output/wire_grasp/recognition_*`、`output/wire/*`）。
- 四种视图模式：**RGB 原图** | **对齐深度伪彩图** | **抓取位置与方向** | **分屏对比（左抓取 / 右深度，同步缩放平移与联动十字光标）**。
- **对齐深度伪彩图**：底部展示色标刻度、有效深度范围、空洞率与分辨率；**鼠标悬停在深度图任意像素上，实时显示 `(u, v)` 坐标、真实深度（mm）与 3×3 邻域中值**。
- **抓取位置与方向视图**：支持滚轮以光标为中心缩放、左键拖拽平移、双击/点【复位】复原，独立开关中心线、金属/绝缘交界点（粉）、3D 抓取中心投影（绿）、夹爪闭合双箭头（青）与线身切线（黄）、ID 标牌及 `overlay.png` 底图。点击画布目标或下方候选表格行即可切换目标候选 ID。
- **候选抓取列表**：展示全部候选的 `candidate_id`、状态（`base_frame_preview_ready` 等）、置信度、`grasp_base` (mm)、闭合方向与夹角（85–90° 校验）及 `readiness_blockers`（红标直出，不可跳过）。

### 4. 作业模式与“装配完成回到开始位置”独立开关
- **独立流程开关**：
  - **启用固定装配转移**（默认开）：抓取抬升后到装配入口，再沿 `base_link -Y` 直线 30 mm 到固定装配终点。
  - **装配到位后自动松爪**（默认关）：到达装配终点并稳定验收通过后，调用夹爪打开并核验开口反馈。
  - **装配完成后自动回开始位置**（默认关）：开启前须已配置有效的 `configs/wire_start_pose.json`。执行时**严禁直接做普通关节规划回位**，而是先执行 **`assembly_retract`**（沿 `base_link +Y` 直线退出 30 mm，固定姿态，`GetCartesianPath` + `validate_y_approach` + 限速 ≤ 10 mm/s + 逐点碰撞检查），再执行 **`return_start`**（MoveIt 关节规划回到记录六轴并稳定验收）。
  - **联动安全警告**：若开启“自动回开始位置”但关闭“自动松爪”，界面与确认弹窗均显示醒目黄色警告（提示“保持夹持状态退回，仅用于空跑/验证”）。
- **分步确认模式（默认）**：
  1. 【1. 拍照采图】→ 生成静止配对快照；
  2. 【2. YOLO-Seg 识别定位】→ 自动计算 3D 夹持点与方向（遇未训练线材/遮挡可点击【SAM2 人工确认兜底】打开交互窗口，按 `S` 保存、`Q` 退出）；
  3. 【3. 只规划验收（不动真机）】→ 完整规划全部勾选阶段（含 `assembly_retract` 与 `return_start`），在右栏查看 `report.json` 摘要；
  4. 【4. 执行真机抓取】→ 全部门控通过后可点，必须通过含候选与开关核对清单的二次确认弹窗才下发 `--execute`。
- **一键自动模式**：点击【一键自动执行】，在强制确认弹窗中明确选择“仅规划验收（默认）”或“真机执行（`--execute`）”及是否复用已有快照，任一门控或检查不通过立即中止。

---

## 五、安全红线与故障排查

- **绝不绕过门控**：若存在 `readiness_blockers`、闭合夹角超出 85–90°、机械臂处于示教模式、未使能、控制器未全部 `active` 或电机/夹爪诊断报警，真机执行按钮自动禁用并列出具体阻断项。
- **报告中 `physical_motion_performed = null`**：表示已尝试下发动作但运动反馈证据不足，**绝不能当作“未动”**，界面会以红色警示，请先核查现场与右栏日志/报告再处理。
- **任务互斥（HTTP 409）**：采图、识别、示教记录、规划、真机执行同一时刻仅允许运行一个任务；如需中止请点击右栏【中断任务】或顶部【软件急停】。
- **单实例锁冲突**：若提示 `/tmp/piper_x_official_can0.lock` 被占用，请检查是否已有外部终端运行 `start_real_control.sh`，退出旧会话后再由上位机启动。

---

## 六、尚未在真机上验证的边界项

以下项目已在离线单元测试、历史快照与本地端到端联调中验证逻辑正确性，但**尚未连接 Piper X 真机进行物理动作验收**，首次真机使用前须按规范逐步验证：

1. `scripts/record_start_pose.sh` 在真机示教模式下的被动双采样 CAN 实际记录与 `configs/wire_start_pose.json` 生成。
2. `scripts/move_to_start_pose.sh` 在真机上的 `plan_only` 及授权 `--execute` 到位验收。
3. 完整链路开启 `--release-after-assembly` 与 `--return-to-start`（装配到位 → 松爪 → 沿 `base_link +Y` 直线 30 mm 退刀 → 关节规划回开始位）的真机 `plan_only` 与小步带负载实测（注意：当前 MoveIt 场景不包含桌面、装配工装、相机支架与附着线材，现场避碰须由操作者目视复核）。
4. 顶部【启动驱动】（含 `use_rviz:=false`）/【安全停止】、实时 5 Hz `ros_bridge.py` 真机遥测及 `/piper_x/enable_agx_arm`、`/piper_x/emergency_stop` 服务的真机联调验收。
