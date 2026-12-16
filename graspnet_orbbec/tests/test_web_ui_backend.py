"""离线后端与 API 测试：覆盖 ros_bridge 解析、vision_io 真实历史产物、process_manager 与 server 安全门控。

严格离线执行：绝不连接真机、绝不启动真实官方驱动、绝不发送任何使能/运动命令。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_ui import process_manager, ros_bridge, server, vision_io


# ── 1. ros_bridge 离线解析测试 ─────────────────────────────────────────────


def test_ros_bridge_parsers_and_tcp_offset():
    # JointState parsing
    js_msg = SimpleNamespace(
        name=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
        position=[0.0, math.pi / 2, -math.pi / 2, 0.5, 0.0, -0.5, 0.042],
        velocity=[0.0] * 7,
        effort=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.5],
    )
    js = ros_bridge.parse_joint_state_msg(js_msg)
    assert len(js["joints_rad"]) == 6
    assert js["joints_deg"][1] == pytest.approx(90.0, abs=0.05)
    assert js["joints_deg"][2] == pytest.approx(-90.0, abs=0.05)
    assert js["gripper_width_mm"] == pytest.approx(42.0, abs=0.05)
    assert js["gripper_force_n"] == pytest.approx(1.5, abs=0.01)

    # PoseStamped + TCP offset cross-check against real wire_assembly_fixed_20261106.json
    asm = json.loads((ROOT / "configs" / "wire_assembly_fixed_20261106.json").read_text(encoding="utf-8"))
    fg = asm["flange_goal"]
    pose_msg = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=fg["position_m"][0], y=fg["position_m"][1], z=fg["position_m"][2]),
            orientation=SimpleNamespace(
                x=fg["quaternion_xyzw"][0],
                y=fg["quaternion_xyzw"][1],
                z=fg["quaternion_xyzw"][2],
                w=fg["quaternion_xyzw"][3],
            ),
        )
    )
    flange = ros_bridge.parse_pose_stamped_msg(pose_msg)
    for got, exp in zip(flange["position_mm"], fg["position_mm"]):
        assert got == pytest.approx(exp, abs=0.05)
    for got, exp in zip(flange["rpy_deg"], fg["rpy_deg"]):
        assert got == pytest.approx(exp, abs=0.2)

    tcp = ros_bridge.compute_tcp_pose_from_flange(flange, asm["tool"]["T_flange_grasp"])
    for got, exp in zip(tcp["position_mm"], asm["grasp_tcp_goal"]["position_mm"]):
        assert got == pytest.approx(exp, abs=0.1)


def test_ros_bridge_diagnostics_and_controllers():
    arm_msg = SimpleNamespace(
        status=[
            SimpleNamespace(
                level=b"\x00",
                message="arm_status=0, err_status=0",
                values=[
                    SimpleNamespace(key="ctrl_mode", value="2"),
                    SimpleNamespace(key="teach_status", value="2"),
                    SimpleNamespace(key="arm_status", value="0"),
                    SimpleNamespace(key="err_status", value="0"),
                    SimpleNamespace(key="joint_angle_limit", value="[false, false, false, false, false, false]"),
                ],
            )
        ]
    )
    arm_st = ros_bridge.parse_arm_status_msg(arm_msg)
    assert arm_st["ctrl_mode"] == 2
    assert arm_st["in_teach_mode"] is True
    assert arm_st["teach_status_label"] == "已结束拖动"
    assert arm_st["level"] == "OK"

    # Once ctrl_mode switches back to CAN (1) while teach_status remains 2 (ended), in_teach_mode MUST be False
    arm_can_msg = SimpleNamespace(
        status=[
            SimpleNamespace(
                level=b"\x00",
                message="arm_status=0, err_status=0",
                values=[
                    SimpleNamespace(key="ctrl_mode", value="1"),
                    SimpleNamespace(key="teach_status", value="2"),
                    SimpleNamespace(key="arm_status", value="0"),
                    SimpleNamespace(key="err_status", value="0"),
                ],
            )
        ]
    )
    arm_can = ros_bridge.parse_arm_status_msg(arm_can_msg)
    assert arm_can["ctrl_mode"] == 1
    assert arm_can["in_teach_mode"] is False

    motor_msg = SimpleNamespace(
        status=[
            SimpleNamespace(
                name=f"joint{i}",
                hardware_id=f"can0:{i}",
                level=2 if i == 3 else 0,
                message="motor_overtemp" if i == 3 else "enabled",
                values=[
                    SimpleNamespace(key="enabled", value="true"),
                    SimpleNamespace(key="motor_overtemp", value="true" if i == 3 else "false"),
                    SimpleNamespace(key="bus_voltage_v", value="24.2"),
                ],
            )
            for i in range(1, 7)
        ]
    )
    motors, all_enabled = ros_bridge.parse_motor_status_msg(motor_msg)
    assert len(motors) == 6
    assert all_enabled is True
    assert motors[2]["faults"] == ["motor_overtemp"]
    assert motors[0]["faults"] == []

    grip_msg = SimpleNamespace(
        status=[
            SimpleNamespace(
                level=0,
                message="enabled",
                values=[
                    SimpleNamespace(key="driver_enable_status", value="true"),
                    SimpleNamespace(key="homing_status", value="true"),
                    SimpleNamespace(key="voltage_too_low", value="false"),
                ],
            )
        ]
    )
    grip = ros_bridge.parse_gripper_status_msg(grip_msg)
    assert grip["enabled"] is True
    assert grip["faults"] == []

    ctrl_resp = SimpleNamespace(
        controller=[
            SimpleNamespace(name="joint_state_broadcaster", state="active"),
            SimpleNamespace(name="arm_controller", state="active"),
            SimpleNamespace(name="gripper_controller", state="inactive"),
        ]
    )
    ctrls = ros_bridge.parse_controllers_response(ctrl_resp)
    assert ctrls["available"] is True
    assert ctrls["arm_controller"] == "active"
    assert ctrls["gripper_controller"] == "inactive"
    assert ctrls["all_active"] is False

    offline = ros_bridge.build_offline_telemetry()
    assert offline["online"] is False
    assert offline["controllers"]["all_active"] is False


def test_ros_bridge_system_python_help_isolated():
    """Verify ros_bridge.py runs cleanly under system /usr/bin/python3 without Conda."""
    env = {"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}
    proc = subprocess.run(
        ["/usr/bin/python3", str(ROOT / "web_ui" / "ros_bridge.py"), "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc.returncode == 0
    assert "--namespace" in proc.stdout


# ── 2. vision_io 真实历史产物测试 ──────────────────────────────────────────


def test_vision_io_real_snapshots_depth_and_recognitions():
    vio = vision_io.VisionIO(ROOT)
    snaps = vio.list_snapshots(limit=20)
    assert len(snaps) > 0
    real_snaps = [s for s in snaps if s["id"].startswith("real_") and s["has_depth"]]
    assert real_snaps, "需要存在真实历史 real_* 快照"
    snap = real_snaps[0]
    snap_id = snap["id"]

    # Depth metadata & colorbar
    meta = vio.get_depth_meta(snap_id, colormap="turbo")
    assert meta["width"] > 0 and meta["height"] > 0
    assert meta["valid_pixels"] > 0
    assert 0.0 < meta["valid_ratio"] <= 1.0
    assert meta["hole_ratio"] == pytest.approx(1.0 - meta["valid_ratio"], abs=1e-3)
    assert len(meta["colorbar_stops"]) == 11
    assert meta["display_max_mm"] > meta["display_min_mm"]

    # Render pseudo-color PNG and verify decodable 3-channel PNG of matching shape
    png_bytes = vio.render_depth_colormap_png(snap_id, colormap="turbo")
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape[:2] == (meta["height"], meta["width"])

    # Verify exact single-pixel depth query matches raw 16-bit depth * depth_scale_mm_per_unit
    depth_path = vio.resolve_snapshot_dir(snap_id) / "capture" / "depth.png"
    raw_arr = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    ys, xs = np.nonzero(raw_arr)
    u, v = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
    q = vio.query_depth_pixel(snap_id, u, v)
    assert q["in_bounds"] is True
    assert q["valid"] is True
    assert q["raw_value"] == int(raw_arr[v, u])
    assert q["depth_mm"] == pytest.approx(raw_arr[v, u] * meta["depth_scale_mm_per_unit"], abs=0.05)

    # Out-of-bounds query returns in_bounds=False cleanly
    oob = vio.query_depth_pixel(snap_id, 99999, 99999)
    assert oob["in_bounds"] is False and oob["valid"] is False

    # Recognitions parsing
    recs = vio.list_recognitions(limit=20)
    assert len(recs) > 0
    rec_with_ready = next((r for r in recs if r["ready_count"] > 0), recs[0])
    detail = vio.load_recognition_detail(rec_with_ready["id"])
    assert detail["image_width"] > 0 and detail["image_height"] > 0
    assert len(detail["candidates"]) > 0
    cand = detail["candidates"][0]
    assert "candidate_id" in cand
    assert "grasp_base_mm" in cand
    assert "readiness_blockers" in cand
    assert "closing_direction_base" in cand
    assert "closing_2d_vec" in cand and "tangent_2d_vec" in cand
    if cand["ready"]:
        assert cand["closing_angle_deg"] is not None
        assert cand["closing_2d_vec"] is not None

    # Reports & Poses
    reports = vio.list_reports(limit=20)
    assert len(reports) > 0
    rep_detail = vio.load_report_detail(reports[0]["id"])
    assert "status" in rep_detail
    assert "physical_motion_performed" in rep_detail
    assert isinstance(rep_detail["warnings"], list)

    poses = vio.get_poses_summary()
    assert poses["assembly_target"]["configured"] is True
    assert poses["assembly_target"]["valid"] is True
    assert len(poses["assembly_target"]["joint_positions_deg"]) == 6
    assert "start_pose" in poses


def test_vision_io_path_traversal_blocked():
    vio = vision_io.VisionIO(ROOT)
    for bad in ("../configs", "../../etc", "a/b", "real_1/../../x", ".", "..", "", "foo\x00bar"):
        with pytest.raises(vision_io.PathValidationError):
            vio.resolve_snapshot_dir(bad)
        with pytest.raises(vision_io.PathValidationError):
            vio.resolve_recognition_dir(bad)
        with pytest.raises(vision_io.PathValidationError):
            vio.resolve_report_path(bad)


# ── 3. process_manager 离线互斥任务、阶段解析与安全检查测试 ──────────────────


def test_process_manager_can0_rviz_and_mutex_tasks():
    can_info = process_manager.inspect_can0("can0")
    assert can_info["interface"] == "can0"
    assert "setup_hint" in can_info and "bitrate 1000000" in can_info["setup_hint"]
    assert process_manager.check_rviz_launch_arg_supported(ROOT.parent) is True

    pm = process_manager.ProcessManager(ROOT, enable_ros_bridge=False)
    # Launch a harmless local python sleep/print task to test mutex + stage parsing + cancellation
    t1 = pm.start_task(
        kind="test_stage",
        label="离线测试任务",
        cmd=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('[1/4] 采图'); print('pregrasp'); time.sleep(3)",
        ],
        active_stages=["capture", "pregrasp", "grasp"],
    )
    assert t1["running"] is True
    assert t1["stage"] == "capture"

    # Second concurrent task MUST be rejected
    with pytest.raises(process_manager.TaskBusyError):
        pm.start_task(
            kind="test_busy",
            label="冲突任务",
            cmd=[sys.executable, "-c", "print('hi')"],
            active_stages=[],
        )

    # Wait briefly for stage progression to pregrasp, then cancel safely
    deadline = time.time() + 2.0
    while time.time() < deadline:
        st = pm.get_task_state()
        if st["stage"] == "pregrasp":
            break
        time.sleep(0.05)
    assert pm.get_task_state()["stage"] == "pregrasp"

    assert pm.cancel_task() is True
    deadline = time.time() + 3.0
    while time.time() < deadline and pm.get_task_state()["running"]:
        time.sleep(0.05)
    final_st = pm.get_task_state()
    assert final_st["running"] is False
    assert final_st["status"] == "cancelled"

    logs = pm.get_logs()
    assert any("pregrasp" in entry["line"] for entry in logs)
    pm.clear_logs()
    assert pm.get_logs() == []


def test_clean_subprocess_env_and_log_spam_suppression():
    """cv2-injected Qt plugin env MUST be stripped for rviz2; 200Hz repeated WARN spam MUST collapse."""
    polluted = {
        "PATH": "/usr/bin:/bin",
        "DISPLAY": ":0",
        "QT_QPA_PLATFORM_PLUGIN_PATH": "/home/ning/orbbec/graspnet_orbbec/.conda/lib/python3.10/site-packages/cv2/qt/plugins",
        "QT_QPA_FONTDIR": "/home/ning/orbbec/graspnet_orbbec/.conda/lib/python3.10/site-packages/cv2/qt/fonts",
        "CONDA_PREFIX": "/home/ning/orbbec/graspnet_orbbec/.conda",
        "PYTHONPATH": "/home/ning/orbbec/graspnet_orbbec",
    }
    ros_env = process_manager.build_clean_subprocess_env(strip_conda=True, base_env=polluted)
    assert ros_env["DISPLAY"] == ":0"
    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in ros_env
    assert "QT_QPA_FONTDIR" not in ros_env
    assert "CONDA_PREFIX" not in ros_env
    assert "PYTHONPATH" not in ros_env

    pm = process_manager.ProcessManager(ROOT, enable_ros_bridge=False)
    for i in range(250):
        pm.append_log(
            "driver",
            f"\x1b[33m[agx_arm_ctrl_single-1] [WARN] [1795675680.{100000000 + i}] "
            f"[piper_x.agx_arm_ctrl_single_node]: Agx_arm is not enabled, cannot control\x1b[0m",
        )
    pm.append_log("driver", "[move_group-3] You can start planning now!")
    entries = pm.get_logs()
    assert len(entries) == 3
    assert "\x1b[" not in entries[0]["line"]
    assert "已折叠重复 249 次" in entries[1]["line"]
    assert "You can start planning now!" in entries[2]["line"]


def test_terminate_process_group_cleans_detached_child_session():
    """Child process placed in its own session (like ros2 launch nodes) MUST be cleaned up."""
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "c = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
                "signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)'], start_new_session=True); "
                "print(c.pid, flush=True); time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert parent.stdout is not None
    child_pid = int(parent.stdout.readline().strip())
    assert process_manager._pid_alive(child_pid) is True
    process_manager._terminate_process_group(
        parent, sigint_timeout=0.4, sigterm_timeout=0.4, cleanup_descendants=True
    )
    assert parent.poll() is not None
    assert process_manager._pid_alive(child_pid) is False


# ── 4. FastAPI/Starlette HTTP & SSE 接口与门控端到端离线测试 ───────────────


def test_server_endpoints_and_safety_gates(tmp_path: Path):
    # Create an isolated lightweight workspace pointing to real output/configs (without start_pose)
    # so we can deterministically test missing start_pose gate without modifying real configs/.
    app = server.create_app(
        project_root=ROOT,
        enable_ros_bridge=False,
        start_background_threads=False,
    )
    with TestClient(app) as client:
        # Root & status
        r_root = client.get("/")
        assert r_root.status_code == 200
        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert st["safety"]["bind_host"] == "127.0.0.1"
        assert st["telemetry"]["online"] is False
        assert "can0" in st and "driver" in st and "task" in st and "poses" in st

        # SSE one-shot snapshot stream
        r_sse = client.get("/api/events?once=1")
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers["content-type"]
        assert "event: status\n" in r_sse.text
        assert "event: log_history\n" in r_sse.text

        # Snapshots, RGB, Depth colormap, Depth meta, Depth query
        snaps = client.get("/api/vision/snapshots").json()["items"]
        real_snap = next(s for s in snaps if s["id"].startswith("real_") and s["has_depth"])
        sid = real_snap["id"]
        assert client.get(f"/api/vision/snapshots/{sid}/rgb").headers["content-type"] == "image/png"
        assert client.get(f"/api/vision/snapshots/{sid}/depth-colormap").headers["content-type"] == "image/png"
        dm = client.get(f"/api/vision/snapshots/{sid}/depth-meta").json()
        assert dm["valid_pixels"] > 0
        dq = client.get(f"/api/vision/snapshots/{sid}/depth-query?u=640&v=400").json()
        assert dq["in_bounds"] is True

        # Recognitions & overlay
        recs = client.get("/api/vision/recognitions").json()["items"]
        ready_rec = next(r for r in recs if r["ready_count"] > 0)
        rid = ready_rec["id"]
        r_rec = client.get(f"/api/vision/recognitions/{rid}")
        assert r_rec.status_code == 200
        rec_data = r_rec.json()
        ready_cand = next(c for c in rec_data["candidates"] if c["ready"])
        if rec_data["has_overlay"]:
            assert client.get(f"/api/vision/recognitions/{rid}/overlay").status_code == 200

        # Reports
        reps = client.get("/api/reports").json()["items"]
        assert len(reps) > 0
        assert client.get(f"/api/reports/{reps[0]['id']}").status_code == 200

        # Path traversal rejected
        assert client.get("/api/vision/snapshots/..%2Fconfigs/rgb").status_code in (400, 404)
        assert client.get("/api/vision/recognitions/..%2Fconfigs").status_code in (400, 404)
        assert client.get("/api/reports/..%2Fconfigs").status_code in (400, 404)

        # Safety gates: execute=true without confirm=true MUST be rejected
        r_no_confirm = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": rid,
                "candidate_id": ready_cand["candidate_id"],
                "execute": True,
                "confirm": False,
            },
        )
        assert r_no_confirm.status_code == 400
        assert "operator_confirmation_required" in r_no_confirm.json()["blockers"]

        # Safety gates: return_to_start without use_assembly MUST be rejected
        r_ret_no_asm = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": rid,
                "candidate_id": ready_cand["candidate_id"],
                "execute": False,
                "use_assembly": False,
                "return_to_start": True,
            },
        )
        assert r_ret_no_asm.status_code == 400
        assert "return_to_start_requires_assembly_target" in r_ret_no_asm.json()["blockers"]

        # Safety gates: release_after_assembly without use_assembly MUST be rejected
        r_rel_no_asm = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": rid,
                "candidate_id": ready_cand["candidate_id"],
                "execute": False,
                "use_assembly": False,
                "release_after_assembly": True,
            },
        )
        assert r_rel_no_asm.status_code == 400
        assert "release_requires_assembly_target" in r_rel_no_asm.json()["blockers"]

        # Safety gates: auto-grasp with auto_enable=True and execute=False MUST be rejected
        r_ae = client.post(
            "/api/tasks/auto-grasp",
            json={"execute": False, "auto_enable": True},
        )
        assert r_ae.status_code == 400
        assert "auto_enable_requires_execute" in r_ae.json()["blockers"]

        # Safety gates: nonexistent candidate rejected
        r_bad_cand = client.post(
            "/api/tasks/moveit-grasp",
            json={"recognition_id": rid, "candidate_id": "NONEXISTENT_ID"},
        )
        assert r_bad_cand.status_code == 400

        # Enable offline returns 503 cleanly without crashing
        r_en = client.post("/api/robot/enable", json={"enable": True})
        assert r_en.status_code == 503
        assert r_en.json()["ok"] is False

        # E-stop offline returns 200 with physical_estop_note
        r_estop = client.post("/api/robot/estop", json={})
        assert r_estop.status_code == 200
        assert "实体急停" in r_estop.json()["physical_estop_note"]

        # Wake-gripper MUST require confirm=true
        r_wake_no_confirm = client.post("/api/robot/wake-gripper", json={"confirm": False})
        assert r_wake_no_confirm.status_code == 400
        assert "operator_confirmation_required" in r_wake_no_confirm.json()["blockers"]


def test_missing_start_pose_gate_blocks_return_and_move(tmp_path: Path):
    """When configs/wire_start_pose.json is absent, move-to-start and return_to_start MUST be blocked."""
    fake_root = tmp_path / "proj"
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "output" / "wire_grasp").mkdir(parents=True)
    shutil.copy(
        ROOT / "configs" / "wire_assembly_fixed_20261106.json",
        fake_root / "configs" / "wire_assembly_fixed_20261106.json",
    )
    shutil.copy(
        ROOT / "configs" / "wire_tool_piper_x_135mm.json",
        fake_root / "configs" / "wire_tool_piper_x_135mm.json",
    )

    app = server.create_app(
        project_root=fake_root,
        enable_ros_bridge=False,
        start_background_threads=False,
    )
    with TestClient(app) as client:
        poses = client.get("/api/poses").json()
        assert poses["start_pose"]["configured"] is False
        assert poses["assembly_target"]["configured"] is True

        r_move = client.post("/api/tasks/move-to-start", json={"execute": False})
        assert r_move.status_code == 400
        assert "start_pose_not_configured" in r_move.json()["blockers"]

        r_auto = client.post(
            "/api/tasks/auto-grasp",
            json={"execute": False, "use_assembly": True, "return_to_start": True},
        )
        assert r_auto.status_code == 400
        assert "start_pose_not_configured" in r_auto.json()["blockers"]


def test_server_refuses_non_loopback_bind():
    with pytest.raises(SystemExit):
        server.main(["--host", "0.0.0.0", "--port", "8765"])


def test_stage1_cli_wiring_with_valid_start_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify exact CLI flags passed to Stage 1 scripts without executing real ROS/hardware."""
    fake_root = tmp_path / "proj"
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "output" / "wire_grasp").mkdir(parents=True)

    # Copy real assembly target + tool + create valid start_pose from assembly target schema
    asm_path = fake_root / "configs" / "wire_assembly_fixed_20261106.json"
    shutil.copy(ROOT / "configs" / "wire_assembly_fixed_20261106.json", asm_path)
    shutil.copy(ROOT / "configs" / "wire_tool_piper_x_135mm.json", fake_root / "configs" / "wire_tool_piper_x_135mm.json")
    sp_data = json.loads(asm_path.read_text(encoding="utf-8"))
    sp_data["target_id"] = "wire_start_pose_test"
    sp_data.pop("final_approach", None)
    (fake_root / "configs" / "wire_start_pose.json").write_text(
        json.dumps(sp_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for script_name in (
        "move_to_start_pose.sh",
        "record_start_pose.sh",
        "record_assembly_target.sh",
        "run_moveit_wire_grasp.sh",
        "run_auto_wire_grasp.sh",
    ):
        (fake_root / "scripts" / script_name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    # Copy one real recognition dir with ready candidate
    real_recs = vision_io.VisionIO(ROOT).list_recognitions(limit=20)
    src_rec_item = next(r for r in real_recs if r["ready_count"] > 0 and r["source_group"] == "wire_grasp")
    src_rec_dir = ROOT / src_rec_item["path"]
    dst_rec_dir = fake_root / "output" / "wire_grasp" / src_rec_dir.name
    dst_rec_dir.mkdir(parents=True)
    shutil.copy(src_rec_dir / "recognition.json", dst_rec_dir / "recognition.json")
    ready_cand_id = src_rec_item["best_candidate_id"]

    app = server.create_app(
        project_root=fake_root,
        enable_ros_bridge=False,
        start_background_threads=False,
    )
    captured_calls = []

    def _fake_start_task(**kwargs):
        captured_calls.append(kwargs)
        return {
            "running": False,
            "task_id": "mock_task",
            "kind": kwargs["kind"],
            "label": kwargs["label"],
            "status": "succeeded",
            "command": list(kwargs["cmd"]),
            "active_stages": list(kwargs["active_stages"]),
        }

    monkeypatch.setattr(app.state.proc_mgr, "start_task", _fake_start_task)

    with TestClient(app) as client:
        # 1) move-to-start (plan_only)
        r1 = client.post("/api/tasks/move-to-start", json={"execute": False})
        assert r1.status_code == 202
        cmd1 = captured_calls[-1]["cmd"]
        assert any(str(c).endswith("move_to_start_pose.sh") for c in cmd1)
        assert "--start-pose" in cmd1 and "--execute" not in cmd1

        # 2) move-to-start (execute + confirm=True)
        r2 = client.post("/api/tasks/move-to-start", json={"execute": True, "confirm": True})
        assert r2.status_code == 202
        cmd2 = captured_calls[-1]["cmd"]
        assert "--execute" in cmd2

        # 3) moveit-grasp with assembly + release + return-to-start
        r3 = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": src_rec_dir.name,
                "candidate_id": ready_cand_id,
                "execute": True,
                "confirm": True,
                "use_assembly": True,
                "release_after_assembly": True,
                "return_to_start": True,
            },
        )
        assert r3.status_code == 202
        cmd3 = captured_calls[-1]["cmd"]
        assert "--assembly-target" in cmd3
        assert "--release-after-assembly" in cmd3
        assert "--return-to-start" in cmd3
        assert "--start-pose" in cmd3
        assert "--execute" in cmd3
        assert "assembly_retract" in captured_calls[-1]["active_stages"]
        assert "return_start" in captured_calls[-1]["active_stages"]

        # 4) auto-grasp with release + return-to-start (plan_only)
        r4 = client.post(
            "/api/tasks/auto-grasp",
            json={
                "execute": False,
                "use_assembly": True,
                "release_after_assembly": True,
                "return_to_start": True,
            },
        )
        assert r4.status_code == 202
        cmd4 = captured_calls[-1]["cmd"]
        assert any(str(c).endswith("run_auto_wire_grasp.sh") for c in cmd4)
        assert "--release-after-assembly" in cmd4
        assert "--return-to-start" in cmd4
        assert "--start-pose" in cmd4
        assert "--execute" not in cmd4

        # 5) sam2-preview uses default SAM2 config (must NOT force gemini305_yolo_seg.yaml)
        snap_dir = fake_root / "output" / "wire_grasp" / "real_dummy" / "capture"
        snap_dir.mkdir(parents=True)
        (snap_dir / "rgb.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        r5 = client.post("/api/tasks/sam2-preview", json={"snapshot_id": "real_dummy"})
        assert r5.status_code == 202
        cmd5 = captured_calls[-1]["cmd"]
        assert "preview" in cmd5
        assert "configs/gemini305_yolo_seg.yaml" not in cmd5


def test_report_preserves_null_physical_motion_and_static_assets_served(tmp_path: Path):
    """physical_motion_performed=null MUST NOT be coerced to False; static assets must be served."""
    fake_root = tmp_path / "proj"
    rep_dir = fake_root / "output" / "wire_grasp" / "moveit_null_evidence"
    rep_dir.mkdir(parents=True)
    (rep_dir / "report.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "execute_requested": True,
                "physical_motion_performed": None,
                "error": "motion evidence inconclusive",
            }
        ),
        encoding="utf-8",
    )
    vio = vision_io.VisionIO(fake_root)
    items = vio.list_reports(limit=10)
    assert items[0]["physical_motion_performed"] is None
    detail = vio.load_report_detail("moveit_null_evidence")
    assert detail["physical_motion_performed"] is None

    # Regression: linked_snapshot_id MUST read grasp_policy.capture_snapshot even if timestamps differ
    snap_dir = fake_root / "output" / "wire_grasp" / "real_20261126_160747_988339" / "capture"
    snap_dir.mkdir(parents=True)
    (snap_dir / "rgb.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    rec_dir = fake_root / "output" / "wire_grasp" / "recognition_20261126_161125_849725"
    rec_dir.mkdir(parents=True)
    (rec_dir / "recognition.json").write_text(
        json.dumps(
            {
                "grasp_policy": {
                    "capture_snapshot": str(fake_root / "output" / "wire_grasp" / "real_20261126_160747_988339")
                },
                "grasp_plans": [],
            }
        ),
        encoding="utf-8",
    )
    rec_detail = vio.load_recognition_detail("recognition_20261126_161125_849725")
    assert rec_detail["linked_snapshot_id"] == "real_20261126_160747_988339"

    app = server.create_app(
        project_root=ROOT,
        enable_ros_bridge=False,
        start_background_threads=False,
    )
    with TestClient(app) as client:
        for asset in ("/", "/static/styles.css", "/static/app.js", "/static/canvas_viewer.js"):
            resp = client.get(asset)
            assert resp.status_code == 200, f"{asset} returned {resp.status_code}"
        html = client.get("/").text
        for elem_id in ("btn-home-fixture-exec", "btn-home-fixture-plan", "sel-fixture", "sel-fixture-slot", "sel-assembly-mode"):
            assert elem_id in html


def test_web_ui_fixtures_api_homing_and_grasp_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Phase 3 Web 上位机：工位列表、一键重定位台面门控、与 moveit-grasp/auto-grasp 工位模式联调。"""
    fake_root = tmp_path / "proj"
    (fake_root / "configs" / "assembly_fixtures").mkdir(parents=True)
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "output" / "wire_grasp").mkdir(parents=True)

    # 复制真实工具文件、固定装配与开始位
    tool_rel = "configs/wire_tool_piper_x_135mm_00R6.json"
    shutil.copy(ROOT / tool_rel, fake_root / tool_rel)
    shutil.copy(ROOT / "configs" / "wire_tool_piper_x_135mm.json", fake_root / "configs" / "wire_tool_piper_x_135mm.json")
    asm_path = fake_root / "configs" / "wire_assembly_fixed_20261106.json"
    shutil.copy(ROOT / "configs" / "wire_assembly_fixed_20261106.json", asm_path)
    sp_data = json.loads(asm_path.read_text(encoding="utf-8"))
    sp_data["target_id"] = "wire_start_pose_phase3"
    sp_data.pop("final_approach", None)
    (fake_root / "configs" / "wire_start_pose.json").write_text(json.dumps(sp_data, indent=2), encoding="utf-8")

    # 构造两个 Schema v2 工位（fixture_left 已收敛，fixture_center 未归零）+ 一个备份文件（应被自动忽略）
    from arm.handeye_bridge import sha256 as _sha256

    tool_sha = _sha256(fake_root / tool_rel)
    eye = np.eye(4).tolist()
    ref_corners = {str(r * 3 + c): [580.0 + c * 40.0, 340.0 + r * 40.0] for r in range(3) for c in range(3)}

    def _fixture_doc(fid: str, id_offset: int, converged: bool):
        return {
            "schema_version": 2,
            "fixture_id": fid,
            "robot_model": "piper_x",
            "reference_frame": "base_link",
            "tool": {"file": tool_rel, "sha256": tool_sha},
            "charuco": {
                "dictionary": "DICT_4X4_50",
                "squares_x": 4,
                "squares_y": 4,
                "square_length_m": 0.016,
                "marker_length_m": 0.012,
                "id_offset": id_offset,
                "expected_corner_count": 9,
            },
            "homing_reference": {
                "T_base_flange_photo0": eye,
                "joint_positions_rad_photo0": [0.5, 1.5, -2.0, 0.3, 0.5, 0.2],
                "reference_corners_px": ref_corners,
                "camera_serial": "CV2C861000R6",
                "image_size_wh": [1280, 800],
            },
            "slots": {
                "row0_col0": {
                    "T_photo0_flange_slot": eye,
                    "seed_joint_positions_rad": [0.5, 1.5, -2.0, 0.3, 0.5, 0.2],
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
                        "retract_speed_m_s": 0.030,
                    },
                }
            },
            "latest_homing": (
                {
                    "status": "converged",
                    "homed_at": "2026-12-15T21:23:23+08:00",
                    "T_base_flange_photo_new": eye,
                    "mean_corner_error_px": 0.92,
                    "max_corner_error_px": 1.18,
                    "iterations": 4,
                    "board_shift_mm": 12.5,
                    "board_rot_deg": 0.4,
                }
                if converged
                else {
                    "status": "unhomed",
                    "homed_at": None,
                    "T_base_flange_photo_new": None,
                    "mean_corner_error_px": None,
                    "max_corner_error_px": None,
                    "iterations": 0,
                    "board_shift_mm": None,
                    "board_rot_deg": None,
                }
            ),
        }

    (fake_root / "configs/assembly_fixtures/fixture_left.json").write_text(
        json.dumps(_fixture_doc("fixture_left", 0, True), indent=2), encoding="utf-8"
    )
    (fake_root / "configs/assembly_fixtures/fixture_center.json").write_text(
        json.dumps(_fixture_doc("fixture_center", 10, False), indent=2), encoding="utf-8"
    )
    (fake_root / "configs/assembly_fixtures/fixture_left_backup_20261215.json").write_text(
        json.dumps(_fixture_doc("fixture_left", 0, False), indent=2), encoding="utf-8"
    )

    for script_name in (
        "home_assembly_fixture.sh",
        "teach_assembly_fixture.sh",
        "run_moveit_wire_grasp.sh",
        "run_auto_wire_grasp.sh",
    ):
        (fake_root / "scripts" / script_name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    # 拷贝一个含 ready 候选的真实识别目录
    real_recs = vision_io.VisionIO(ROOT).list_recognitions(limit=20)
    src_rec_item = next(r for r in real_recs if r["ready_count"] > 0 and r["source_group"] == "wire_grasp")
    src_rec_dir = ROOT / src_rec_item["path"]
    dst_rec_dir = fake_root / "output" / "wire_grasp" / src_rec_dir.name
    dst_rec_dir.mkdir(parents=True)
    shutil.copy(src_rec_dir / "recognition.json", dst_rec_dir / "recognition.json")
    ready_cand_id = src_rec_item["best_candidate_id"]

    app = server.create_app(
        project_root=fake_root,
        enable_ros_bridge=False,
        start_background_threads=False,
    )
    captured_calls = []

    def _fake_start_task(**kwargs):
        captured_calls.append(kwargs)
        return {
            "running": False,
            "task_id": "mock_phase3_task",
            "kind": kwargs["kind"],
            "label": kwargs["label"],
            "status": "succeeded",
            "command": list(kwargs["cmd"]),
        }

    monkeypatch.setattr(app.state.proc_mgr, "start_task", _fake_start_task)

    with TestClient(app) as client:
        # 1) GET /api/fixtures & /api/poses 忽略 backup，正确摘要 converged/unhomed
        fx_resp = client.get("/api/fixtures")
        assert fx_resp.status_code == 200
        items = fx_resp.json()["items"]
        assert [it["fixture_id"] for it in items] == ["fixture_center", "fixture_left"]
        left = next(it for it in items if it["fixture_id"] == "fixture_left")
        center = next(it for it in items if it["fixture_id"] == "fixture_center")
        assert left["valid"] is True and left["latest_homing"]["converged"] is True
        assert left["slots"][0]["tcp_xyz_mm"] is not None
        assert center["valid"] is True and center["latest_homing"]["converged"] is False

        poses = client.get("/api/poses").json()
        assert len(poses["assembly_fixtures"]) == 2

        # 2) POST /api/tasks/home-fixture 安全门控与命令拼装
        assert client.post("/api/tasks/home-fixture", json={"fixture_id": "../etc", "execute": False}).status_code == 400
        assert client.post("/api/tasks/home-fixture", json={"fixture_id": "fixture_left_backup_20261215", "execute": False}).status_code == 400
        assert client.post("/api/tasks/home-fixture", json={"fixture_id": "missing_fx", "execute": False}).status_code == 404
        r_no_confirm = client.post("/api/tasks/home-fixture", json={"fixture_id": "fixture_left", "execute": True, "confirm": False})
        assert r_no_confirm.status_code == 400
        assert "operator_confirmation_required" in r_no_confirm.json()["blockers"]

        r_home_plan = client.post("/api/tasks/home-fixture", json={"fixture_id": "fixture_left", "execute": False})
        assert r_home_plan.status_code == 202
        call_plan = captured_calls[-1]
        assert any(str(c).endswith("home_assembly_fixture.sh") for c in call_plan["cmd"])
        assert "--execute" not in call_plan["cmd"]
        assert call_plan["poses_changed_on_success"] is True

        r_home_exec = client.post("/api/tasks/home-fixture", json={"fixture_id": "fixture_left", "execute": True, "confirm": True})
        assert r_home_exec.status_code == 202
        call_exec = captured_calls[-1]
        assert "--execute" in call_exec["cmd"]
        assert "configs/assembly_fixtures/fixture_left.json" in call_exec["cmd"]

        # 3) moveit-grasp & auto-grasp：未归零工位阻断，已归零工位正确传 --assembly-fixture --slot
        r_unhomed = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": src_rec_dir.name,
                "candidate_id": ready_cand_id,
                "execute": False,
                "use_assembly": True,
                "assembly_mode": "fixture",
                "fixture_id": "fixture_center",
                "slot_id": "row0_col0",
            },
        )
        assert r_unhomed.status_code == 400
        assert "assembly_fixture_not_homed" in r_unhomed.json()["blockers"]

        r_grasp_fx = client.post(
            "/api/tasks/moveit-grasp",
            json={
                "recognition_id": src_rec_dir.name,
                "candidate_id": ready_cand_id,
                "execute": True,
                "confirm": True,
                "use_assembly": True,
                "assembly_mode": "fixture",
                "fixture_id": "fixture_left",
                "slot_id": "row0_col0",
                "release_after_assembly": True,
                "return_to_start": True,
            },
        )
        assert r_grasp_fx.status_code == 202
        cmd_fx = captured_calls[-1]["cmd"]
        assert "--assembly-fixture" in cmd_fx and "configs/assembly_fixtures/fixture_left.json" in cmd_fx
        assert "--slot" in cmd_fx and "row0_col0" in cmd_fx
        assert "--assembly-target" not in cmd_fx
        assert "--release-after-assembly" in cmd_fx and "--return-to-start" in cmd_fx

        r_auto_unhomed = client.post(
            "/api/tasks/auto-grasp",
            json={
                "execute": False,
                "use_assembly": True,
                "assembly_mode": "fixture",
                "fixture_id": "fixture_center",
                "slot_id": "row0_col0",
            },
        )
        assert r_auto_unhomed.status_code == 400
        assert "assembly_fixture_not_homed" in r_auto_unhomed.json()["blockers"]

        r_auto_fx = client.post(
            "/api/tasks/auto-grasp",
            json={
                "execute": False,
                "use_assembly": True,
                "assembly_mode": "fixture",
                "fixture_id": "fixture_left",
                "slot_id": "row0_col0",
                "release_after_assembly": True,
                "return_to_start": True,
            },
        )
        assert r_auto_fx.status_code == 202
        cmd_auto = captured_calls[-1]["cmd"]
        assert any(str(c).endswith("run_auto_wire_grasp.sh") for c in cmd_auto)
        assert "--assembly-fixture" in cmd_auto and "configs/assembly_fixtures/fixture_left.json" in cmd_auto
        assert "--slot" in cmd_auto and "row0_col0" in cmd_auto
        assert "--assembly-target" not in cmd_auto

        # 4) POST /api/fixtures/{id}/slots/{slot}/fine-offset 安全限幅与原子更新
        r_bad_range = client.post(
            "/api/fixtures/fixture_left/slots/row0_col0/fine-offset",
            json={"fine_offset_mm": [6.0, 0.0, 0.0]},
        )
        assert r_bad_range.status_code == 400
        assert "fine_offset_out_of_range" in r_bad_range.json()["blockers"]

        r_missing_slot = client.post(
            "/api/fixtures/fixture_left/slots/no_such_slot/fine-offset",
            json={"fine_offset_mm": [-1.0, 0.0, 0.0]},
        )
        assert r_missing_slot.status_code == 404

        r_fine_ok = client.post(
            "/api/fixtures/fixture_left/slots/row0_col0/fine-offset",
            json={"fine_offset_mm": [-1.0, 0.5, -0.2]},
        )
        assert r_fine_ok.status_code == 200
        fine_body = r_fine_ok.json()
        assert fine_body["ok"] is True
        assert fine_body["fine_offset_mm"] == [-1.0, 0.5, -0.2]
        assert fine_body["backup"] is not None
        fx_after = next(f for f in fine_body["poses"]["assembly_fixtures"] if f["fixture_id"] == "fixture_left")
        assert fx_after["slots"][0]["fine_offset_tool_m"] == [-0.001, 0.0005, -0.0002]
        assert fx_after["slots"][0]["tcp_xyz_mm"] == [-1.0, 0.5, 134.8]

        # 5) POST /api/tasks/teach-fixture-slot 参数校验与命令拼装
        r_teach_unhomed = client.post(
            "/api/tasks/teach-fixture-slot",
            json={"fixture_id": "fixture_center", "slot_id": "row0_col0", "from_latest_homing": True},
        )
        assert r_teach_unhomed.status_code == 400
        assert "assembly_fixture_not_homed" in r_teach_unhomed.json()["blockers"]

        r_teach_ok = client.post(
            "/api/tasks/teach-fixture-slot",
            json={"fixture_id": "fixture_left", "slot_id": "row0_col0"},
        )
        assert r_teach_ok.status_code == 202
        call_teach = captured_calls[-1]
        assert call_teach["kind"] == "teach_fixture_slot"
        assert call_teach["poses_changed_on_success"] is True
        assert any(str(c).endswith("teach_assembly_fixture.sh") for c in call_teach["cmd"])
        assert "--mode" in call_teach["cmd"] and "slot" in call_teach["cmd"]
        assert "--from-latest-homing" in call_teach["cmd"]
        assert "--slot" in call_teach["cmd"] and "row0_col0" in call_teach["cmd"]
        assert "--fine-offset-mm" in call_teach["cmd"]

