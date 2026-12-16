# 线束端子自动装配与台面视觉归零策略方案（Visual Homing + 工具系 -Y/-Z）

> **适用平台**：AgileX Piper X（ROS 2 Humble + MoveIt 2）+ 眼在手 Orbbec Gemini 305（`1280×800`，`.conda` 已内置 OpenCV `4.10.0` `cv2.aruco.CharucoDetector`）
> **首批验证范围**：单次抓取验证，优先打通白板**左侧胶壳工位（`fixture_left`，ID 段 `0–7`）**的单个孔位；数据结构原生兼容多孔位、多工位（左/中/右）及未来双臂独立作业。

---

## 1. 已对齐的核心需求与工程边界

| 维度 | 已确认结论 | 对实现方案的直接约束 |
|---|---|---|
| **台面移动工况** | 按批次/换工位偶尔移动，移动后在整批装配期间保持静止 | 解耦为“移台后一键重定位台面”+“批次内零额外延迟高速装配” |
| **首批验证范围** | 单次抓取、白板**左侧装配台（`fixture_left`）**单孔先跑通 | 优先交付 `fixture_left`（单孔），但按“工位基准 + 孔位相对偏置/阵列”建模，无缝扩展多孔/多工位/双臂 |
| **末端硬件边界** | 相机固连在夹爪上，**不拆装末端**，零新增相机/六维力传感器 | 摒弃需拆换标定针方案，采用现有眼在手相机做 Visual Homing |
| **定位核心痛点** | 当前手眼标定 RMS 约 `6.2 mm`（`configs/wire_handeye_00R6.json`），单 ArUco PnP 放大角度误差 | 采用**数学上精确抵消 `T_flange_cam` 误差**的图像归零位姿传递，而非单帧绝对 PnP |
| **插装几何约束** | 按当前抓持位（`offset_mm: 18`）一次插到底不撞胶壳；V 支架已唯一限定有效朝向，无需 180° 正反面辨别 | 采用单段沿**工具/夹爪坐标系 `link6 -Y`** 恒速（≤10 mm/s）直线插入（`pre_rotation_deg` 默认 `0°` 保留配置项），松爪后沿**工具系 `link6 -Z`** 垂直退刀 |
| **精度与容错边界** | 孔口间隙紧（约 ±0.5–1 mm）；沿线 Y 轴因线材柔性有容错，Z 轴抓取波动需重点验证与兜底 | 软件高精度归零 + 允许免拆极简物理容错（夹指内侧超薄 V 型自定心垫片 / 胶壳口可拆微导向喇叭口） |
| **集成与触发方式** | 作为独立“一键重定位台面”能力接入 CLI 与现有 Web 上位机 | 移台偏移默认 ±10 cm 内直接入镜；超视野时支持小范围网格搜寻或提示点动入镜 |

---

## 2. 系统总体架构

```mermaid
flowchart TB
    subgraph S1["阶段一：首次建档（fixture_left 仅做一次）"]
        A1["在左侧胶壳支架旁 5–8 cm 白板粘贴<br/>64×64 mm（含白边 74×74 mm）ChArUco 小标定片（ID 0–7）"] --> A2["移至舒适拍照位 T_photo0（距板 22–25 cm）<br/>采集基准角点像素 u* 与法兰位姿"]
        A2 --> A3["反向夹持示教法：手工插好真实端子后<br/>拖动夹爪自然贴合并夹持，记录 T_slot0 与参考构型 q_slot0"]
        A3 --> A4["计算并保存不变刚体偏置<br/>T_delta = inv(T_photo0) @ T_slot0"]
    end

    subgraph S2["阶段二：移台后一键重定位（移台后执行一次，约 5–10 秒）"]
        B1["触发重定位（CLI / Web 上位机按钮）<br/>机械臂飞至名义拍照位 T_photo0"] --> B2{"检测到 ID 0–7<br/>ChArUco 角点？"}
        B2 -- 否 --> B3["执行 3×3 小范围网格搜寻<br/>或 Fail-Closed 提示点动入镜"]
        B2 -- 是 --> B4["3–5 步阻尼迭代视觉伺服<br/>将当前角点像素 u 拉至与 u* 重合（< 0.3 px）"]
        B4 --> B5["读取收敛后的静止法兰位姿 T_photo_new<br/>更新 T_slot_new = T_photo_new @ T_delta"]
    end

    subgraph S3["阶段三：批次高速自动装配（单次或循环执行）"]
        C1["视觉识别与抓取 V 支架线束<br/>（沿用现有抓取链路，可选 V 槽垫片锁 Z）"] --> C2["MoveIt 锚定构型 IK 求解终点 q_slot_new<br/>沿工具 +Y 反向生成 30 mm 直线轨迹"]
        C2 --> C3["（可选）绕工具 Y 预旋转 pre_rotation_deg=0°"]
        C3 --> C4["沿工具 link6 -Y 直线恒速（≤10 mm/s）<br/>推入 30 mm 至 T_slot_new 并 0.5 s 稳态验收"]
        C4 --> C5["打开夹爪 → 沿工具 link6 -Z 垂直退刀 40 mm<br/>→ 安全回起始位"]
    end

    S1 --> S2 --> S3
```

---

## 3. 核心数学原理：Visual Homing 精确抵消手眼外参误差

1. 首次建档时（安装台位姿 0），记拍照位法兰为 $T_{\text{photo},0}$，装配完成位法兰为 $T_{\text{slot},0}$，参考图像角点集合为 $u^*$。记录纯机械臂刚体偏置：
   $$T_{\Delta} = \left(T_{\text{photo},0}\right)^{-1} T_{\text{slot},0}$$
2. 安装台整体发生未知刚体移动 $M \in SE(3)$ 后，机械臂经 3–5 步闭环迭代移动至 $T_{\text{photo,new}}$，使同一组角点与 $u^*$ 像素重合（均值误差 $< 0.3\text{ px}$、最大误差 $< 0.5\text{ px}$）。
3. 图像重合意味着 $T_{\text{cam,new}}^{\text{board,new}} = T_{\text{cam},0}^{\text{board},0}$，因此：
   $$T_{\text{base}}^{\text{cam,new}} = M \cdot T_{\text{base}}^{\text{cam},0}$$
4. 由于相机与法兰刚性固连（$T_{\text{flange}}^{\text{cam}}$ 不变），两边右乘 $\left(T_{\text{flange}}^{\text{cam}}\right)^{-1}$：
   $$T_{\text{photo,new}} = M \cdot T_{\text{photo},0} \implies M = T_{\text{photo,new}} \left(T_{\text{photo},0}\right)^{-1}$$
5. 因此新的装配完成法兰位姿为：
   $$T_{\text{slot,new}} = M \cdot T_{\text{slot},0} = T_{\text{photo,new}} \cdot T_{\Delta}$$

**关键结论**：最终结果完全不含手眼外参 $T_{\text{flange}}^{\text{cam}}$！手眼标定（即使当前 RMS 为 `6.2 mm`）仅用于提供迭代步进方向，收敛不动点严格唯一且不受手眼误差影响。

---

## 4. ChArUco 小标定片规格与工位 ID 规划

- **字典**：`cv2.aruco.DICT_4X4_50`
- **规格**：`4×4` 棋盘格（内部交点 `3×3 = 9` 个棋盘角点，嵌入 `8` 个 ArUco 码），单格 `16 mm`，码边长 `12 mm`，**有效区 `64×64 mm`，含 5 mm 静默白边总尺寸 `74×74 mm`**。
- **打印与粘贴**：300 DPI 无缩放 1:1 激光打印在**亚光白纸/亚光 PVC 贴纸**上（随图附带 50 mm 实寸校验尺，打印后用游标卡尺核对误差 ≤ 0.2 mm），平整贴于白板表面、**距对应黑色胶壳中心 `5–8 cm`**，避开支架投影。
- **多工位 / 双臂防串扰 ID 段**：
  - **`fixture_left`（首批验证）**：ID `0–7`（左侧胶壳支架旁，位置宽裕）
  - `fixture_center`（预留）：ID `10–17`
  - `fixture_right`（预留）：ID `20–27`
  - 检测时严格按目标工位 `id_offset` 对应的 ID 段过滤，确保多码入镜或未来双臂协同零串扰。

---

## 5. “反向夹持示教法”与工位配置 Schema

### 5.1 首次建档步骤（`fixture_left`）
1. **拍照位建档**：将机械臂移到 `fixture_left` 标定片正前方 `22–25 cm` 处（标定片居中完整、无反光阴影），连续采集 10 帧角点取中位数记录 `reference_corners_px`，被动只读采样记录 `T_base_flange_photo0` 和 `joint_positions_rad_photo0`。
2. **反向夹持示教**：
   - 先**手工把真实线束端子完全插入左侧黑胶壳目标孔并卡紧锁死**；
   - 拖动机械臂使张开的夹爪在标称抓持距（`offset_mm: 18`）处自然包覆顺直线身，确保夹爪 `-Y` 轴与插孔轴线共线；
   - 轻合夹爪夹住导线（不掰弯），静止只读采样记录 `T_slot0` 与 `seed_joint_positions_rad`，自动保存 $T_{\Delta} = \left(T_{\text{photo},0}\right)^{-1} T_{\text{slot},0}$。

### 5.2 工位配置文件 Schema（`configs/assembly_fixtures/fixture_left.json`）
```json
{
  "schema_version": 2,
  "fixture_id": "fixture_left",
  "robot_model": "piper_x",
  "reference_frame": "base_link",
  "tool": {
    "file": "configs/wire_tool_piper_x_135mm_00R6.json",
    "sha256": "<sha256>"
  },
  "charuco": {
    "dictionary": "DICT_4X4_50",
    "squares_x": 4,
    "squares_y": 4,
    "square_length_m": 0.016,
    "marker_length_m": 0.012,
    "id_offset": 0,
    "expected_corner_count": 9
  },
  "homing_reference": {
    "T_base_flange_photo0": [[...]],
    "joint_positions_rad_photo0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "reference_corners_px": { "0": [512.3, 384.1] },
    "camera_serial": "CV2C861000R6",
    "image_size_wh": [1280, 800]
  },
  "slots": {
    "row0_col0": {
      "T_photo0_flange_slot": [[...]],
      "seed_joint_positions_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "fine_offset_tool_m": [0.0, 0.0, 0.0],
      "insertion": {
        "approach_frame": "link6",
        "approach_axis": "y",
        "approach_direction": -1,
        "approach_distance_m": 0.030,
        "max_speed_m_s": 0.010,
        "pre_rotation_deg": 0.0,
        "rotation_pivot": "grasp_tcp",
        "retract_frame": "link6",
        "retract_axis": "z",
        "retract_direction": -1,
        "retract_distance_m": 0.040,
        "retract_speed_m_s": 0.030
      }
    }
  },
  "latest_homing": {
    "status": "converged",
    "homed_at": null,
    "T_base_flange_photo_new": null,
    "mean_corner_error_px": null,
    "max_corner_error_px": null,
    "iterations": 0,
    "board_shift_mm": null,
    "board_rot_deg": null
  }
}
```
> 后续扩展同一胶壳多孔位时，可通过首尾两孔反向示教线性插值或按孔距生成 `slots["row0_col1"] ...`，无需更改主流程代码。

---

## 6. Visual Homing 迭代控制律与 Fail-Closed 门控

1. **入镜与搜寻**：飞至 `T_photo0`；若检出公共棋盘角点 `< 6` 个，执行步长 `±6 cm` 的 `3×3` 平面微搜寻；仍未检出则显式阻断提示点动入镜。
2. **收敛判定**：公共角点 `≥ 6` 且非共线，连续 2 帧满足 **`mean_error < 0.30 px` 且 `max_error < 0.50 px`**，记录静止法兰位姿 `T_photo_new`。
3. **阻尼步进（SE(3) 对数/指数映射）**：
   $$\Delta T_{\text{cam}} = T_{\text{cam},k}^{\text{board}} \left(T_{\text{cam},0}^{\text{board}}\right)^{-1}$$
   $$\Delta T_{\text{flange}} = \exp\left(\lambda \cdot \log\left(T_{\text{flange}}^{\text{cam}} \cdot \Delta T_{\text{cam}} \cdot \left(T_{\text{flange}}^{\text{cam}}\right)^{-1}\right)\right), \quad \lambda = 0.7$$
4. **安全门控（Fail-Closed）**：单步平移上限 `80 mm`、单步旋转上限 `15°`、最大迭代 `8` 步；若连续 2 步像素误差不下降或 MoveIt 规划失败，立即中止且**绝不覆盖**原有 `latest_homing`。

---

## 7. 工具系（`link6`）`-Y` 插入与 `-Z` 退刀升级要点

在保留现有 [assembly_target.py](file:///home/ning/orbbec/graspnet_orbbec/arm/assembly_target.py) 旧版固定目标 100% 向后兼容的前提下，扩展支持工位文件与工具系运动：

1. **终点位姿计算与校验**：$T_{\text{slot,new}} = T_{\text{photo,new}} \cdot T_{\text{photo0,slot}} \cdot T_{\text{fine,tool}}$；强制检查 `latest_homing.status == "converged"`、`camera_serial` 与 `tool.sha256`。
2. **锚定构型 IK**：以 `seed_joint_positions_rad` 为种子调用 MoveIt `GetPositionIK` 求解 $q_{\text{slot,new}}$，校验 URDF 限位且单轴相对种子跳变不超过 `60°`（防翻肘）。
3. **工具系 `-Y` 直线插入**：
   - 入口位 $T_{\text{entry,new}} = T_{\text{slot,new}} \cdot \text{Trans}(0, +d, 0)$（默认 $d = 30\text{ mm}$）；
   - 从终点 $q_{\text{slot,new}}$ 反向调用 `GetCartesianPath` 至入口再反转时序与速度；
   - 新增通用工具系直线复核 `validate_tool_axis_approach()`：将各点正解左乘 $T_{\text{slot,new}}^{-1}$ 变到工具局部系，校验横向（`X/Z`）偏差 `≤ 0.2 mm`、姿态偏差 `≤ 0.1°`、沿 `-Y` 严格单调且长度准确；
   - 保留 `spline_flange_speed_bound` 恒速上限 `≤ 10 mm/s` 与 100% 完整率校验。
4. **松爪与工具系 `-Z` 安全退刀**：到位通过 `0.5 s` 严格稳态验收（`≤ 2 mm / 0.01 rad / 0.005 rad`）后打开夹爪，再沿工具系 `-Z` 直线退刀 `40 mm`（`≤ 30 mm/s`），随后安全回起始位。
5. **Z 轴最后 0.5 mm 兜底**：先在无物理改动下实测连续 10 次抓取的 Z 向落点极差；若波动超过 `0.5 mm`，则在夹指内侧面贴/套 `1–2 mm` 厚超薄 3D 打印 **V 型自定心指垫**（免拆末端）和/或在胶壳口卡配可拆微导向喇叭口。

---

## 8. 模块清单与分阶段实施计划

### 8.1 代码与脚本清单（注意仓库双 Python 环境硬隔离）
- **视觉/纯数学层（`.conda/bin/python`）**：
  - `graspnet_orbbec/arm/charuco_homing.py`：300 DPI 打印图生成、按 ID 段过滤检测、SE(3) 阻尼归零控制律、位姿传递纯数学库。
  - `graspnet_orbbec/arm/assembly_fixture.py`：Schema v2 工位/多孔位配置校验、$T_{\text{slot,new}}$ 计算、工具系 `-Y/-Z` 轨迹检验（含 `validate_tool_axis_approach`）。
  - `graspnet_orbbec/scripts/generate_charuco_boards.py`：生成 `fixture_left`（及预留 `center/right`）1:1 实寸打印 PNG/PDF（含 50 mm 刻度尺）。
  - `graspnet_orbbec/tests/test_charuco_homing.py` & `graspnet_orbbec/tests/test_tool_frame_assembly.py`：离线单测（覆盖 10 mm / 5° 手眼大误差下的收敛验证、多码 ID 隔离、任意姿态工具系 `-Y/-Z` 轨迹检验与 Fail-Closed 门控）。
- **ROS 2 / MoveIt 执行层（`/usr/bin/python3` + Humble）**：
  - `graspnet_orbbec/scripts/teach_assembly_fixture.py`（+ `.sh`）：被动只读建档脚本（支持 `--mode photo` 与 `--mode slot` 反向夹持示教）。
  - `graspnet_orbbec/scripts/home_assembly_fixture.py`（+ `.sh`）：独立一键重定位台面脚本（默认 `--plan-only`，显式 `--execute` 才发真机运动）。
  - 增量改造 `graspnet_orbbec/arm/assembly_target.py`、`graspnet_orbbec/arm/moveit_wire_adapter.py` 与 `graspnet_orbbec/scripts/run_moveit_wire_grasp.py`：支持 `--assembly-fixture configs/assembly_fixtures/fixture_left.json --slot row0_col0`。
- **Web 上位机集成（`web_ui/`）**：
  - 增量改造 `web_ui/server.py`、`web_ui/process_manager.py`、`web_ui/static/`：新增“一键重定位台面”按钮、工位/孔位下拉选择与归零残差状态徽章。

### 8.2 分阶段执行与验收顺序
- **Phase 0（先落地核心算法与打印图）**：实现 `charuco_homing.py`、`assembly_fixture.py`、`generate_charuco_boards.py` 及全套离线单元测试；生成 `fixture_left`（ID `0–7`，`64×64 mm`）1:1 打印文件供现场打印粘贴。
- **Phase 1（建档与移台归零实机验收）**：实现 `teach_assembly_fixture.py` 与 `home_assembly_fixture.py`；现场粘贴标定片、建档 `fixture_left`，故意平移/偏转台面后验证一键归零（目标 `≤ 5` 步、`< 0.3 px`、孔口实测误差 `< 0.5 mm`）。
- **Phase 2（工具系 `-Y/-Z` 插装链路与单次带线验证）**：接入 `moveit_wire_adapter.py` 与 `run_moveit_wire_grasp.py`，先 `--plan-only` 验收再真机执行单次抓取 → 工具系 `-Y` 插入 → 开爪 → 工具系 `-Z` 退刀 → 回起始位。
- **Phase 3（Web 上位机集成与扩展）**：接入 Web 上位机“一键重定位台面”按钮与状态展示，按需扩展多孔阵列与其他工位。
