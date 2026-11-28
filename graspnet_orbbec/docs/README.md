# 文档索引

本目录按仓库的三个核心子项目组织核心文档，阶段性实验报告、历史交接记录与早期排错日志已归档至 [`archive/`](archive/)。

---

## 一、线束视觉识别与 Piper X 自动抓取装配（当前主力）

- [本地 Web 上位机操作手册](HOST_UI.md) — `web_ui/` 架构、127.0.0.1 安全边界、CAN 检查、拖动示教、分步/一键作业
- [Piper X 真机视觉抓取日常手册](REAL_GRASP_STARTUP.md) — YOLO-Seg 全自动流程与 SAM2 人工确认兜底
- [Piper X 真机故障排查手册](REAL_GRASP_TROUBLESHOOTING.md) — CAN、驱动、识别、规划与执行常见异常排查
- [线材固定装配目标说明](ASSEMBLY_FIXED_TARGET.md) — 固定装配点记录、`-Y` 30 mm 直线插入与安全门控
- [视觉坐标到官方 MoveIt 抓取适配](MOVEIT_VISION_GRASP.md) — 视觉坐标、工具偏置与 MoveIt 规划/执行接口
- [线材夹持中心策略](WIRE_GRASP_POLICY.md) — 金属/绝缘交界与沿 3D 中心线弧长后退夹持策略
- [线材分割与端部识别](WIRE_SEGMENTATION.md) — SAM2 线材分割、中心线提取与原图复现
- [路径与迁移部署约定](PORTABLE_DEPLOYMENT.md) — 跨机迁移、目录约定与环境重建

---

## 二、GraspNet + VLM 语义目标定位与 6-DoF 抓取规划

- [阶段一部署文档](DEPLOY.md) — 环境搭建、CUDA 扩展编译与官方 Demo 验证
- [DaBai DC1 相机接入说明](DABAI_DC1.md) — SDK v1 硬件 D2C 与多相机后端隔离
- [阶段一测试报告（Astra Pro Plus）](STAGE1_TEST_REPORT.md) — 取流、点云与 GraspNet 推理基线
- [阶段二测试报告（Gemini 336L + VLM 点名闭环）](phase2_report.md) — VLM 定位指标与侧视场景边界分析

---

## 三、AR6E-R700 双臂 MoveIt 2 跨机通信与安全执行

- [跨机 ROS 2 连通性实测](cross_host_ros.md) — Humble ↔ Jazzy 跨机通信与 RViz 跟随
- [MoveIt 编程接口安全执行](moveit_safe_exec.md) — 双目标规划与安全执行约束
- [MoveIt 双位姿真机验证记录（2026-09-14）](MoveIt双位姿验证记录_20260914.md) — B → A → B 真机执行验收
- [厂家控制器环境侦察报告](controller_recon.md) — Jetson Thor 控制器环境只读侦察

---

## 四、历史归档（`archive/`）

阶段性交接文档、早期试验记录、单日验证报告及实验性功能说明已统一归档至 `docs/archive/`，仅供追溯，不作为当前日常操作入口：

- `交接文档_官方MoveIt接视觉_20261103.md` / `PIPER_X_OFFICIAL_BRINGUP_HISTORY.md`
- `REAL_GRASP_HISTORY.md` / `AUDIT_FIXES_20261104.md` / `task3_closeout.md`
- `DABAI_DC1_TEST_REPORT.md` / `YOLO_TEST.md` / `FIXED_VIEW_ROI_037K.md`
- `WIRE_HANDEYE_TRIAL.md` / `WIRE_HANDEYE_TRIAL_20261030.md` / `WIRE_HANDEYE_RAISED_20261030.md`
- `WIRE_OFFLINE_PHASE18.md` / `WIRE_REPAIR_REPORT.md` / `WIRE_INSTANCES.md` / `WIRE_NEGATIVE_PROMPTS.md` / `WIRE_SEED_REGIONS.md`
- `MANUAL_WIRE_CORRECTION.md` / `TERMINAL_INSTANCE_ASSOCIATION.md` / `MULTIFRAME_STABILITY.md`
- `STATIONARY_RGB_SEQUENCE.md` / `VISUAL_PATH_COMPATIBILITY.md` / `VISUAL_PATH_VALIDATION.md`
