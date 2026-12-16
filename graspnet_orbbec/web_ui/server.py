"""本地工业级机械臂视觉抓取上位机 Web 后端（Starlette + Uvicorn + 原生 SSE）。

技术栈说明（零外部在线依赖，直接使用仓库内 .conda 现有包）：
- Starlette 1.6.0 + Uvicorn 0.52.4 提供异步 ASGI REST API 与静态资源托管。
- 实时推送通道采用标准 Server-Sent Events (GET /api/events, text/event-stream)，
  前端使用浏览器原生 EventSource，无需 websockets/wsproto 外部包。
- 默认严格仅绑定 127.0.0.1:8765；所有涉及 ROS 2 的桥接与 MoveIt 执行均在独立子进程中
  以干净的系统 /usr/bin/python3 + ROS 2 Humble 环境运行，与 .conda 环境硬隔离。
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from web_ui.process_manager import (
    PHYSICAL_ESTOP_NOTE,
    ProcessManager,
    TaskBusyError,
)
from web_ui.vision_io import (
    DEFAULT_ASSEMBLY_TARGET_REL,
    DEFAULT_BINDING_REL,
    DEFAULT_START_POSE_REL,
    DEFAULT_TOOL_REL,
    DEFAULT_VISION_CONFIG_REL,
    PathValidationError,
    VisionIO,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_UI_FINE_OFFSET_MM = 5.0
_SLOT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _error_json(
    message: str,
    *,
    status_code: int = 400,
    blockers: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> JSONResponse:
    body: Dict[str, Any] = {
        "ok": False,
        "error": message,
        "blockers": list(blockers or []),
    }
    if extra:
        body.update(extra)
    return JSONResponse(body, status_code=status_code)


async def _read_json_body(request: Request) -> Dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"请求体不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("请求体必须是 JSON 对象")
    return data


def _parse_optional_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    parsed = float(val)
    if parsed != parsed:  # NaN
        raise ValueError("数值不能为 NaN")
    return parsed


def _build_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _validate_start_pose_strict(project_root: Path, start_pose_rel: str) -> Tuple[bool, Optional[str]]:
    full = (project_root / start_pose_rel).resolve()
    if not full.is_file():
        return False, f"尚未配置开始位置文件 {start_pose_rel}，请先拖动示教并记录开始位置"
    try:
        from arm.start_pose import JOINT_NAMES, load_start_pose

        load_start_pose(full, root=project_root, frame_id="base_link", joints=JOINT_NAMES)
        return True, None
    except Exception as exc:
        return False, f"开始位置配置校验未通过: {exc}"


def _validate_assembly_target_strict(
    project_root: Path,
    assembly_rel: str,
    *,
    require_final_approach: bool = False,
) -> Tuple[bool, Optional[str]]:
    full = (project_root / assembly_rel).resolve()
    if not full.is_file():
        return False, f"固定装配目标文件不存在: {assembly_rel}"
    try:
        from arm.assembly_target import JOINT_NAMES, load_assembly_target

        stage = load_assembly_target(full, root=project_root, frame_id="base_link", joints=JOINT_NAMES)
        if require_final_approach and not stage.get("final_approach"):
            return False, "固定装配目标缺少 final_approach 末段直线进给定义，无法执行 +Y 退刀"
        return True, None
    except Exception as exc:
        return False, f"固定装配目标校验未通过: {exc}"


def _validate_assembly_fixture_strict(
    project_root: Path,
    fixture_path: Path,
    slot_id: str,
    *,
    require_converged: bool = True,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """严格校验 Schema v2 工位与目标孔位；返回 (ok, error_msg, blocker_code)。"""
    if not fixture_path.is_file():
        return False, f"工位配置文件不存在: {fixture_path.name}", "assembly_fixture_missing"
    try:
        from arm.assembly_fixture import JOINT_NAMES, load_assembly_fixture, load_fixture_slot_stage

        loaded = load_assembly_fixture(fixture_path, root=project_root, require_converged=False)
        if require_converged and loaded["latest_homing"].get("status") != "converged":
            return (
                False,
                f"工位 {loaded['fixture_id']} 尚未完成视觉归零收敛，请先执行【一键重定位台面】",
                "assembly_fixture_not_homed",
            )
        load_fixture_slot_stage(
            fixture_path,
            slot_id,
            root=project_root,
            frame_id="base_link",
            joints=JOINT_NAMES,
            require_converged=require_converged,
        )
        return True, None, None
    except Exception as exc:
        return False, f"工位配置校验未通过: {exc}", "assembly_fixture_invalid"


def create_app(
    *,
    project_root: Optional[Path] = None,
    enable_ros_bridge: bool = True,
    enable_vision_daemons: bool = True,
    start_background_threads: bool = True,
    bind_host: str = DEFAULT_HOST,
    bind_port: int = DEFAULT_PORT,
) -> Starlette:
    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    static_dir = root / "web_ui" / "static"
    vision = VisionIO(root)
    proc_mgr = ProcessManager(
        root,
        enable_ros_bridge=enable_ros_bridge,
        enable_vision_daemons=enable_vision_daemons,
    )

    def _build_full_status() -> Dict[str, Any]:
        return {
            "can0": proc_mgr.get_can0_status(),
            "driver": proc_mgr.get_driver_status(),
            "telemetry": proc_mgr.get_telemetry(),
            "task": proc_mgr.get_task_state(),
            "poses": vision.get_poses_summary(),
            "vision_daemons": proc_mgr.get_vision_daemons_status(),
            "safety": {
                "bind_host": bind_host,
                "bind_port": bind_port,
                "physical_estop_note": PHYSICAL_ESTOP_NOTE,
            },
        }

    # ── Index & Static ───────────────────────────────────────────────────

    async def index_page(_request: Request) -> Response:
        index_file = static_dir / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file), media_type="text/html; charset=utf-8")
        return HTMLResponse(
            "<!doctype html><meta charset='utf-8'><title>Piper X 上位机</title>"
            "<body style='background:#0f141c;color:#e6edf3;font-family:sans-serif;padding:24px'>"
            "<h2>Piper X 视觉抓取本地上位机后端运行中</h2>"
            "<p>前端静态文件 <code>web_ui/static/index.html</code> 尚未就绪。</p>"
            "<p>API 状态检查：<a style='color:#58a6ff' href='/api/status'>/api/status</a></p>"
            "</body>"
        )

    # ── Status, Driver, Enable, E-Stop ───────────────────────────────────

    async def api_status(request: Request) -> JSONResponse:
        if request.query_params.get("refresh_can") in ("1", "true", "yes"):
            proc_mgr.get_can0_status(refresh=True)
        return JSONResponse(_build_full_status())

    async def api_poses(_request: Request) -> JSONResponse:
        return JSONResponse(vision.get_poses_summary())

    async def api_list_fixtures(_request: Request) -> JSONResponse:
        return JSONResponse({"items": vision.list_assembly_fixtures()})

    async def api_update_fixture_slot_fine_offset(request: Request) -> JSONResponse:
        fixture_id = str(request.path_params.get("fixture_id") or "").strip()
        slot_id = str(request.path_params.get("slot_id") or "").strip()
        if not slot_id or not _SLOT_ID_RE.match(slot_id) or slot_id in (".", ".."):
            return _error_json(f"无效孔位名称: {slot_id!r}", status_code=400, blockers=["assembly_slot_invalid"])

        if proc_mgr.get_task_state().get("status") == "running":
            return _error_json(
                "当前存在运行中的任务，请等待任务结束后再保存工具系微调偏置",
                status_code=409,
                blockers=["task_busy"],
            )

        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        raw_vec = body.get("fine_offset_mm")
        if raw_vec is not None:
            if not isinstance(raw_vec, list) or len(raw_vec) != 3:
                return _error_json("fine_offset_mm 必须为长度 3 的数组 [dx, dy, dz]", status_code=400)
            vals_raw = raw_vec
        else:
            vals_raw = [body.get("dx_mm", 0.0), body.get("dy_mm", 0.0), body.get("dz_mm", 0.0)]

        try:
            vals_mm = [float(v) for v in vals_raw]
        except (TypeError, ValueError):
            return _error_json("工具系微调偏置必须为有效数值（mm）", status_code=400)
        if not all(math.isfinite(v) for v in vals_mm):
            return _error_json("工具系微调偏置必须为有限数值（mm）", status_code=400)
        if any(abs(v) > MAX_UI_FINE_OFFSET_MM + 1e-9 for v in vals_mm):
            return _error_json(
                f"工具系精调偏置单轴必须在 [-{MAX_UI_FINE_OFFSET_MM:g}, +{MAX_UI_FINE_OFFSET_MM:g}] mm 安全范围内",
                status_code=400,
                blockers=["fine_offset_out_of_range"],
            )

        try:
            fixture_path = vision.resolve_fixture_path(fixture_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404, blockers=["assembly_fixture_missing"])

        try:
            from arm.assembly_fixture import update_fixture_slot_fine_offset_atomic

            result = update_fixture_slot_fine_offset_atomic(
                fixture_path,
                slot_id,
                [v * 0.001 for v in vals_mm],
                root=root,
                max_abs_offset_m=MAX_UI_FINE_OFFSET_MM * 0.001,
                create_backup=True,
            )
        except KeyError as exc:
            return _error_json(str(exc), status_code=404, blockers=["assembly_slot_missing"])
        except ValueError as exc:
            return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
        except Exception as exc:
            return _error_json(f"保存工具系精调偏置失败: {exc}", status_code=500)

        proc_mgr.bus.publish("artifacts", {"poses_changed": True})
        return JSONResponse(
            {
                "ok": True,
                "fixture_id": result["fixture_id"],
                "slot_id": result["slot_id"],
                "fine_offset_mm": result["fine_offset_mm"],
                "fine_offset_tool_m": result["fine_offset_tool_m"],
                "backup": result["backup"],
                "poses": vision.get_poses_summary(),
            }
        )

    async def api_task_teach_fixture_slot(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        fixture_id = str(body.get("fixture_id") or "fixture_left").strip()
        slot_id = str(body.get("slot_id") or "row0_col0").strip()
        if not slot_id or not _SLOT_ID_RE.match(slot_id) or slot_id in (".", ".."):
            return _error_json(f"无效孔位名称: {slot_id!r}", status_code=400, blockers=["assembly_slot_invalid"])

        try:
            fixture_path = vision.resolve_fixture_path(fixture_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404, blockers=["assembly_fixture_missing"])

        try:
            from arm.assembly_fixture import load_assembly_fixture

            loaded = load_assembly_fixture(fixture_path, root=root, require_converged=False)
        except Exception as exc:
            return _error_json(f"工位配置校验失败: {exc}", status_code=400, blockers=["assembly_fixture_invalid"])

        converged = loaded["latest_homing"].get("status") == "converged"
        raw_from_latest = body.get("from_latest_homing")
        from_latest_homing = converged if raw_from_latest is None else bool(raw_from_latest)
        if from_latest_homing and not converged:
            return _error_json(
                f"工位 {loaded['fixture_id']} 尚未完成视觉归零收敛，无法基于最新归零位更新孔位；请先执行【一键重定位台面】",
                status_code=400,
                blockers=["assembly_fixture_not_homed"],
            )

        script = root / "scripts" / "teach_assembly_fixture.sh"
        if not script.is_file():
            return _error_json(f"缺少脚本 {script.name}", status_code=500)

        fixture_rel = str(fixture_path.relative_to(root))
        cmd = [
            "bash",
            str(script),
            "--mode",
            "slot",
            "--fixture-id",
            loaded["fixture_id"],
            "--fixture",
            fixture_rel,
            "--slot",
            slot_id,
            "--binding",
            DEFAULT_BINDING_REL,
            "--tool",
            DEFAULT_TOOL_REL,
            "--fine-offset-mm",
            "0",
            "0",
            "0",
        ]
        if from_latest_homing:
            cmd.append("--from-latest-homing")

        existing_slot = loaded["slots"].get(slot_id)
        if existing_slot and isinstance(existing_slot.get("insertion"), dict):
            ins = existing_slot["insertion"]
            cmd.extend(
                [
                    "--approach-distance-mm",
                    f"{float(ins['approach_distance_m']) * 1000.0:.3f}",
                    "--max-speed-mm-s",
                    f"{float(ins['max_speed_m_s']) * 1000.0:.3f}",
                    "--pre-rotation-deg",
                    f"{float(ins['pre_rotation_deg']):.3f}",
                    "--rotation-pivot",
                    str(ins["rotation_pivot"]),
                    "--retract-distance-mm",
                    f"{float(ins['retract_distance_m']) * 1000.0:.3f}",
                    "--retract-speed-mm-s",
                    f"{float(ins['retract_speed_m_s']) * 1000.0:.3f}",
                ]
            )

        try:
            task = proc_mgr.start_task(
                kind="teach_fixture_slot",
                label=f"拖动示教更新工装孔位 [{loaded['fixture_id']}:{slot_id}]（被动双采样 CAN）",
                cmd=cmd,
                active_stages=[],
                params={
                    "fixture_id": loaded["fixture_id"],
                    "slot_id": slot_id,
                    "from_latest_homing": from_latest_homing,
                },
                poses_changed_on_success=True,
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_home_fixture(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        fixture_id = str(body.get("fixture_id") or "fixture_left").strip()
        execute = bool(body.get("execute", False))
        confirm = bool(body.get("confirm", False))
        probe_vision_in_plan_only = bool(body.get("probe_vision_in_plan_only", False))

        if execute and not confirm:
            return _error_json(
                "真机执行视觉归零（一键重定位台面）必须通过二次确认弹窗并传入 confirm=true",
                status_code=400,
                blockers=["operator_confirmation_required"],
            )

        try:
            fixture_path = vision.resolve_fixture_path(fixture_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404, blockers=["assembly_fixture_missing"])

        try:
            from arm.assembly_fixture import load_assembly_fixture

            loaded = load_assembly_fixture(fixture_path, root=root, require_converged=False)
        except Exception as exc:
            return _error_json(f"工位配置校验失败: {exc}", status_code=400, blockers=["assembly_fixture_invalid"])

        fixture_rel = str(fixture_path.relative_to(root))
        stamp = _build_stamp()
        report_id = f"home_fixture_{loaded['fixture_id']}_{stamp}"
        report_rel = f"output/wire_grasp/{report_id}/report.json"

        cmd = [
            "bash",
            str(root / "scripts" / "home_assembly_fixture.sh"),
            "--fixture",
            fixture_rel,
            "--binding",
            DEFAULT_BINDING_REL,
            "--report",
            report_rel,
        ]
        if execute:
            cmd.append("--execute")
        elif probe_vision_in_plan_only:
            cmd.append("--probe-vision-in-plan-only")

        try:
            task = proc_mgr.start_task(
                kind="home_fixture_execute" if execute else "home_fixture_plan",
                label=(
                    f"一键重定位台面 [{loaded['fixture_id']}]（真机归零）"
                    if execute
                    else f"台面视觉归零仅规划 [{loaded['fixture_id']}]"
                ),
                cmd=cmd,
                active_stages=[],
                params={
                    "fixture_id": loaded["fixture_id"],
                    "fixture_path": fixture_rel,
                    "execute": execute,
                },
                initial_artifacts={
                    "report_id": report_id,
                    "report_path": report_rel,
                },
                poses_changed_on_success=True,
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_driver_start(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)
        use_rviz = bool(body.get("use_rviz", True))
        ok, message, driver = proc_mgr.start_driver(use_rviz=use_rviz)
        code = 200 if ok else 400
        return JSONResponse({"ok": ok, "message": message, "driver": driver}, status_code=code)

    async def api_driver_stop(_request: Request) -> JSONResponse:
        ok, message, driver = await asyncio.to_thread(proc_mgr.stop_driver)
        code = 200 if ok else 409
        return JSONResponse({"ok": ok, "message": message, "driver": driver}, status_code=code)

    async def api_robot_enable(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)
        if "enable" not in body or not isinstance(body["enable"], bool):
            return _error_json("必须提供布尔字段 enable (true/false)", status_code=400)
        result = await asyncio.to_thread(proc_mgr.call_enable, body["enable"])
        return JSONResponse(result, status_code=200 if result["ok"] else 503)

    async def api_robot_estop(_request: Request) -> JSONResponse:
        result = await asyncio.to_thread(proc_mgr.emergency_stop)
        return JSONResponse(result, status_code=200)

    async def api_robot_wake_gripper(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)
        if not bool(body.get("confirm", False)):
            return _error_json(
                "唤醒夹爪会驱动夹爪张开至 50mm，必须通过二次确认弹窗传入 confirm=true",
                status_code=400,
                blockers=["operator_confirmation_required"],
            )
        cmd = proc_mgr.build_wake_gripper_command(width_m=0.05)
        try:
            task = proc_mgr.start_task(
                kind="wake_gripper",
                label="唤醒夹爪（50mm 开口 + 自动关控门控）",
                cmd=cmd,
                active_stages=[],
                params={"width_m": 0.05},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    # ── Vision & Reports ─────────────────────────────────────────────────

    async def api_list_snapshots(request: Request) -> JSONResponse:
        limit = min(200, max(1, int(request.query_params.get("limit", "80"))))
        return JSONResponse({"items": vision.list_snapshots(limit=limit)})

    async def api_snapshot_rgb(request: Request) -> Response:
        snapshot_id = request.path_params["snapshot_id"]
        try:
            path = vision.get_snapshot_rgb_path(snapshot_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        return FileResponse(str(path), media_type="image/png")

    async def api_snapshot_depth_colormap(request: Request) -> Response:
        snapshot_id = request.path_params["snapshot_id"]
        try:
            min_mm = _parse_optional_float(request.query_params.get("min_mm"))
            max_mm = _parse_optional_float(request.query_params.get("max_mm"))
            colormap = request.query_params.get("colormap", "turbo")
            png_bytes = await asyncio.to_thread(
                vision.render_depth_colormap_png,
                snapshot_id,
                min_mm=min_mm,
                max_mm=max_mm,
                colormap=colormap,
            )
        except (PathValidationError, ValueError) as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        return Response(content=png_bytes, media_type="image/png")

    async def api_snapshot_depth_meta(request: Request) -> JSONResponse:
        snapshot_id = request.path_params["snapshot_id"]
        try:
            min_mm = _parse_optional_float(request.query_params.get("min_mm"))
            max_mm = _parse_optional_float(request.query_params.get("max_mm"))
            colormap = request.query_params.get("colormap", "turbo")
            meta = await asyncio.to_thread(
                vision.get_depth_meta,
                snapshot_id,
                min_mm=min_mm,
                max_mm=max_mm,
                colormap=colormap,
            )
        except (PathValidationError, ValueError) as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        return JSONResponse(meta)

    async def api_snapshot_depth_query(request: Request) -> JSONResponse:
        snapshot_id = request.path_params["snapshot_id"]
        try:
            u_raw = request.query_params.get("u")
            v_raw = request.query_params.get("v")
            if u_raw is None or v_raw is None:
                return _error_json("缺少像素坐标参数 u 和 v", status_code=400)
            u = int(round(float(u_raw)))
            v = int(round(float(v_raw)))
            res = vision.query_depth_pixel(snapshot_id, u, v)
        except (PathValidationError, ValueError) as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        return JSONResponse(res)

    async def api_list_recognitions(request: Request) -> JSONResponse:
        limit = min(200, max(1, int(request.query_params.get("limit", "80"))))
        return JSONResponse({"items": vision.list_recognitions(limit=limit)})

    async def api_recognition_detail(request: Request) -> JSONResponse:
        rec_id = request.path_params["rec_id"]
        try:
            detail = vision.load_recognition_detail(rec_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        except Exception as exc:
            return _error_json(f"解析 recognition.json 失败: {exc}", status_code=500)
        return JSONResponse(detail)

    async def api_recognition_image(request: Request) -> Response:
        rec_id = request.path_params["rec_id"]
        kind = "overlay" if request.url.path.endswith("/overlay") else "color"
        try:
            path = vision.get_recognition_image_path(rec_id, kind)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        return FileResponse(str(path), media_type="image/png")

    async def api_list_reports(request: Request) -> JSONResponse:
        limit = min(200, max(1, int(request.query_params.get("limit", "50"))))
        return JSONResponse({"items": vision.list_reports(limit=limit)})

    async def api_report_detail(request: Request) -> JSONResponse:
        report_id = request.path_params["report_id"]
        try:
            detail = vision.load_report_detail(report_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)
        except Exception as exc:
            return _error_json(f"解析 report.json 失败: {exc}", status_code=500)
        return JSONResponse(detail)

    # ── Tasks (Mutually Exclusive) ───────────────────────────────────────

    async def api_task_current(_request: Request) -> JSONResponse:
        return JSONResponse({"task": proc_mgr.get_task_state(), "logs": proc_mgr.get_logs()})

    async def api_task_cancel(_request: Request) -> JSONResponse:
        cancelled = await asyncio.to_thread(proc_mgr.cancel_task)
        return JSONResponse(
            {
                "ok": True,
                "cancelled": cancelled,
                "task": proc_mgr.get_task_state(),
                "message": "已中断当前任务" if cancelled else "当前无运行中任务",
            }
        )

    async def api_logs_clear(_request: Request) -> JSONResponse:
        proc_mgr.clear_logs()
        return JSONResponse({"ok": True})

    async def api_task_capture(_request: Request) -> JSONResponse:
        stamp = _build_stamp()
        snap_id = f"real_{stamp}"
        out_rel = f"output/wire_grasp/{snap_id}"
        cmd = [
            "bash",
            str(root / "scripts" / "run_wire_grasp.sh"),
            "--binding",
            DEFAULT_BINDING_REL,
            "capture",
            "--out",
            out_rel,
        ]
        try:
            task = proc_mgr.start_task(
                kind="capture",
                label="拍照采图（静止配对快照）",
                cmd=cmd,
                active_stages=["capture"],
                params={"snapshot_id": snap_id},
                initial_artifacts={"snapshot_id": snap_id},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_recognize(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
            snapshot_id = str(body.get("snapshot_id", "")).strip()
            snap_dir = vision.resolve_snapshot_dir(snapshot_id)
        except (ValueError, PathValidationError) as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)

        stamp = (
            snapshot_id[len("real_") :]
            if snapshot_id.startswith("real_")
            else _build_stamp()
        )
        rec_id = f"recognition_{stamp}"
        if (root / "output" / "wire_grasp" / rec_id).exists():
            rec_id = f"recognition_{_build_stamp()}"
        out_rel = f"output/wire_grasp/{rec_id}"
        snap_rel = str(snap_dir.relative_to(root))
        cmd = [
            "bash",
            str(root / "scripts" / "run_wire_grasp.sh"),
            "--binding",
            DEFAULT_BINDING_REL,
            "--config",
            DEFAULT_VISION_CONFIG_REL,
            "recognize",
            "--snapshot",
            snap_rel,
            "--same-installation-confirmed",
            "--tool",
            DEFAULT_TOOL_REL,
            "--out",
            out_rel,
            "--quiet",
        ]
        try:
            task = proc_mgr.start_task(
                kind="recognize",
                label=f"YOLO-Seg 自动识别 ({snapshot_id})",
                cmd=cmd,
                active_stages=["recognize"],
                params={"snapshot_id": snapshot_id, "recognition_id": rec_id},
                initial_artifacts={"snapshot_id": snapshot_id, "recognition_id": rec_id},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_sam2_preview(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
            snapshot_id = str(body.get("snapshot_id", "")).strip()
            snap_dir = vision.resolve_snapshot_dir(snapshot_id)
        except (ValueError, PathValidationError) as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)

        snap_rel = str(snap_dir.relative_to(root))
        # SAM2 人工兜底不传 gemini305_yolo_seg.yaml，沿用标定绑定默认的 SAM2 配置 (configs/gemini305.yaml)
        cmd = [
            "bash",
            str(root / "scripts" / "run_wire_grasp.sh"),
            "--binding",
            DEFAULT_BINDING_REL,
            "preview",
            "--snapshot",
            snap_rel,
            "--same-installation-confirmed",
            "--tool",
            DEFAULT_TOOL_REL,
        ]
        try:
            task = proc_mgr.start_task(
                kind="sam2_preview",
                label=f"SAM2 人工确认兜底窗口 ({snapshot_id})",
                cmd=cmd,
                active_stages=["recognize"],
                params={"snapshot_id": snapshot_id},
                initial_artifacts={"snapshot_id": snapshot_id},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_record_start_pose(_request: Request) -> JSONResponse:
        script = root / "scripts" / "record_start_pose.sh"
        if not script.is_file():
            return _error_json(f"缺少脚本 {script.name}", status_code=500)
        cmd = [
            "bash",
            str(script),
            "--target",
            DEFAULT_START_POSE_REL,
            "--binding",
            DEFAULT_BINDING_REL,
            "--tool",
            DEFAULT_TOOL_REL,
        ]
        try:
            task = proc_mgr.start_task(
                kind="record_start_pose",
                label="记录开始位置（被动双采样 CAN）",
                cmd=cmd,
                active_stages=[],
                params={"target": DEFAULT_START_POSE_REL},
                poses_changed_on_success=True,
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_record_assembly_target(_request: Request) -> JSONResponse:
        script = root / "scripts" / "record_assembly_target.sh"
        if not script.is_file():
            return _error_json(f"缺少脚本 {script.name}", status_code=500)
        cmd = ["bash", str(script)]
        try:
            task = proc_mgr.start_task(
                kind="record_assembly_target",
                label="记录固定装配终点（被动双采样 CAN）",
                cmd=cmd,
                active_stages=[],
                params={"target": DEFAULT_ASSEMBLY_TARGET_REL},
                poses_changed_on_success=True,
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_move_to_start(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        execute = bool(body.get("execute", False))
        confirm = bool(body.get("confirm", False))
        if execute and not confirm:
            return _error_json(
                "真机移动到开始位置必须显式 confirm=true（通过二次确认弹窗）",
                status_code=400,
                blockers=["operator_confirmation_required"],
            )

        ok_sp, sp_err = _validate_start_pose_strict(root, DEFAULT_START_POSE_REL)
        if not ok_sp:
            return _error_json(sp_err or "开始位置未就绪", status_code=400, blockers=["start_pose_not_configured"])

        script = root / "scripts" / "move_to_start_pose.sh"
        if not script.is_file():
            return _error_json(f"缺少脚本 {script.name}", status_code=500)

        stamp = _build_stamp()
        report_id = f"move_to_start_{stamp}"
        report_rel = f"output/wire_grasp/{report_id}/report.json"
        cmd = [
            "bash",
            str(script),
            "--start-pose",
            DEFAULT_START_POSE_REL,
            "--report",
            report_rel,
        ]
        if execute:
            cmd.append("--execute")

        try:
            task = proc_mgr.start_task(
                kind="move_to_start_execute" if execute else "move_to_start_plan",
                label="移动到开始位置（真机执行）" if execute else "回开始位置（仅规划验收）",
                cmd=cmd,
                active_stages=["return_start"],
                params={"execute": execute, "start_pose": DEFAULT_START_POSE_REL},
                initial_artifacts={"report_id": report_id, "report_path": report_rel},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_moveit_grasp(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        rec_id = str(body.get("recognition_id", "")).strip()
        candidate_id = str(body.get("candidate_id", "")).strip()
        execute = bool(body.get("execute", False))
        confirm = bool(body.get("confirm", False))
        use_assembly = bool(body.get("use_assembly", True))
        raw_assembly_mode = body.get("assembly_mode")
        fixture_id = str(body.get("fixture_id") or "").strip() or None
        slot_id = str(body.get("slot_id") or "row0_col0").strip() or "row0_col0"
        if raw_assembly_mode is None:
            assembly_mode = "fixture" if fixture_id else "fixed"
        else:
            assembly_mode = str(raw_assembly_mode).strip().lower()
        if assembly_mode not in ("fixed", "fixture"):
            return _error_json(
                f"不支持的 assembly_mode: {assembly_mode!r}（仅支持 'fixed' 或 'fixture'）",
                status_code=400,
                blockers=["assembly_mode_invalid"],
            )
        release_after_assembly = bool(body.get("release_after_assembly", False))
        return_to_start = bool(body.get("return_to_start", False))
        allow_nominal_urdf_tool = bool(body.get("allow_nominal_urdf_tool", False))

        if execute and not confirm:
            return _error_json(
                "真机执行抓取必须通过二次确认弹窗并传入 confirm=true",
                status_code=400,
                blockers=["operator_confirmation_required"],
            )
        if not rec_id:
            return _error_json("缺少 recognition_id", status_code=400)
        if not candidate_id:
            return _error_json("缺少 candidate_id", status_code=400)

        try:
            rec_dir = vision.resolve_recognition_dir(rec_id)
            rec_detail = vision.load_recognition_detail(rec_id)
        except PathValidationError as exc:
            return _error_json(str(exc), status_code=400)
        except FileNotFoundError as exc:
            return _error_json(str(exc), status_code=404)

        cand = next((c for c in rec_detail["candidates"] if c["candidate_id"] == candidate_id), None)
        if cand is None:
            return _error_json(f"识别结果 {rec_id} 中不存在候选 {candidate_id}", status_code=400)
        if not cand["ready"]:
            blockers = list(cand.get("readiness_blockers") or [])
            if cand.get("status") != "base_frame_preview_ready":
                blockers.append(f"status={cand.get('status')}")
            if not cand.get("boundary_confirmed"):
                blockers.append("boundary_not_confirmed")
            return _error_json(
                f"候选 {candidate_id} 未通过就绪门控，禁止规划或执行",
                status_code=400,
                blockers=blockers,
            )

        if release_after_assembly and not use_assembly:
            return _error_json(
                "开启【装配后松爪】必须同时启用【固定装配转移】",
                status_code=400,
                blockers=["release_requires_assembly_target"],
            )
        if return_to_start and not use_assembly:
            return _error_json(
                "开启【自动回开始位置】必须同时启用【固定装配转移】",
                status_code=400,
                blockers=["return_to_start_requires_assembly_target"],
            )
        fixture_rel: Optional[str] = None
        if use_assembly:
            if assembly_mode == "fixture":
                if not fixture_id:
                    return _error_json(
                        "视觉归零工位模式必须指定 fixture_id",
                        status_code=400,
                        blockers=["assembly_fixture_missing"],
                    )
                try:
                    fixture_path = vision.resolve_fixture_path(fixture_id)
                except PathValidationError as exc:
                    return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
                except FileNotFoundError as exc:
                    return _error_json(str(exc), status_code=404, blockers=["assembly_fixture_missing"])
                ok_fix, fix_err, fix_blocker = _validate_assembly_fixture_strict(
                    root, fixture_path, slot_id, require_converged=True
                )
                if not ok_fix:
                    return _error_json(
                        fix_err or "工位配置不可用",
                        status_code=400,
                        blockers=[fix_blocker or "assembly_fixture_invalid"],
                    )
                fixture_rel = str(fixture_path.relative_to(root))
            else:
                ok_asm, asm_err = _validate_assembly_target_strict(
                    root, DEFAULT_ASSEMBLY_TARGET_REL, require_final_approach=return_to_start
                )
                if not ok_asm:
                    return _error_json(asm_err or "固定装配目标不可用", status_code=400, blockers=["assembly_target_invalid"])
        if return_to_start:
            ok_sp, sp_err = _validate_start_pose_strict(root, DEFAULT_START_POSE_REL)
            if not ok_sp:
                return _error_json(sp_err or "开始位置未配置", status_code=400, blockers=["start_pose_not_configured"])

        stamp = _build_stamp()
        report_id = f"{'moveit' if execute else 'plan'}_{stamp}_{candidate_id}"
        report_rel = f"output/wire_grasp/{report_id}/report.json"
        rec_file_rel = str((rec_dir / "recognition.json").relative_to(root))

        cmd = [
            "bash",
            str(root / "scripts" / "run_moveit_wire_grasp.sh"),
            "--recognition",
            rec_file_rel,
            "--binding",
            DEFAULT_BINDING_REL,
            "--candidate-id",
            candidate_id,
            "--report",
            report_rel,
        ]
        active_stages = ["pregrasp", "grasp", "gripper_close", "lift"]
        if use_assembly:
            if assembly_mode == "fixture" and fixture_rel:
                cmd.extend(["--assembly-fixture", fixture_rel, "--slot", slot_id])
            else:
                cmd.extend(["--assembly-target", DEFAULT_ASSEMBLY_TARGET_REL])
            active_stages.extend(["assembly_entry", "assembly"])
        if release_after_assembly:
            cmd.append("--release-after-assembly")
            active_stages.append("gripper_release")
        if return_to_start:
            cmd.extend(["--return-to-start", "--start-pose", DEFAULT_START_POSE_REL])
            active_stages.extend(["assembly_retract", "return_start"])
        if allow_nominal_urdf_tool:
            cmd.append("--allow-nominal-urdf-tool")
        if execute:
            cmd.append("--execute")

        try:
            task = proc_mgr.start_task(
                kind="moveit_execute" if execute else "moveit_plan",
                label=f"MoveIt {'真机抓取执行' if execute else '仅规划验收'} (候选 {candidate_id})",
                cmd=cmd,
                active_stages=active_stages,
                params={
                    "recognition_id": rec_id,
                    "candidate_id": candidate_id,
                    "execute": execute,
                    "use_assembly": use_assembly,
                    "assembly_mode": assembly_mode if use_assembly else "none",
                    "fixture_id": fixture_id if (use_assembly and assembly_mode == "fixture") else None,
                    "slot_id": slot_id if (use_assembly and assembly_mode == "fixture") else None,
                    "release_after_assembly": release_after_assembly,
                    "return_to_start": return_to_start,
                },
                initial_artifacts={
                    "snapshot_id": rec_detail.get("linked_snapshot_id"),
                    "recognition_id": rec_id,
                    "report_id": report_id,
                    "report_path": report_rel,
                },
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    async def api_task_auto_grasp(request: Request) -> JSONResponse:
        try:
            body = await _read_json_body(request)
        except ValueError as exc:
            return _error_json(str(exc), status_code=400)

        snapshot_id = body.get("snapshot_id")
        candidate_id = body.get("candidate_id")
        execute = bool(body.get("execute", False))
        auto_enable = bool(body.get("auto_enable", False))
        confirm = bool(body.get("confirm", False))
        use_assembly = bool(body.get("use_assembly", True))
        raw_assembly_mode = body.get("assembly_mode")
        fixture_id = str(body.get("fixture_id") or "").strip() or None
        slot_id = str(body.get("slot_id") or "row0_col0").strip() or "row0_col0"
        if raw_assembly_mode is None:
            assembly_mode = "fixture" if fixture_id else "fixed"
        else:
            assembly_mode = str(raw_assembly_mode).strip().lower()
        if assembly_mode not in ("fixed", "fixture"):
            return _error_json(
                f"不支持的 assembly_mode: {assembly_mode!r}（仅支持 'fixed' 或 'fixture'）",
                status_code=400,
                blockers=["assembly_mode_invalid"],
            )
        release_after_assembly = bool(body.get("release_after_assembly", False))
        return_to_start = bool(body.get("return_to_start", False))

        if auto_enable and not execute:
            return _error_json(
                "auto_enable 仅可与 execute=true 同时使用",
                status_code=400,
                blockers=["auto_enable_requires_execute"],
            )
        if execute and not confirm:
            return _error_json(
                "一键自动真机执行必须通过确认弹窗并传入 confirm=true",
                status_code=400,
                blockers=["operator_confirmation_required"],
            )
        if release_after_assembly and not use_assembly:
            return _error_json(
                "开启【装配后松爪】必须同时启用【固定装配转移】",
                status_code=400,
                blockers=["release_requires_assembly_target"],
            )
        if return_to_start and not use_assembly:
            return _error_json(
                "开启【自动回开始位置】必须同时启用【固定装配转移】",
                status_code=400,
                blockers=["return_to_start_requires_assembly_target"],
            )
        fixture_rel: Optional[str] = None
        if use_assembly:
            if assembly_mode == "fixture":
                if not fixture_id:
                    return _error_json(
                        "视觉归零工位模式必须指定 fixture_id",
                        status_code=400,
                        blockers=["assembly_fixture_missing"],
                    )
                try:
                    fixture_path = vision.resolve_fixture_path(fixture_id)
                except PathValidationError as exc:
                    return _error_json(str(exc), status_code=400, blockers=["assembly_fixture_invalid"])
                except FileNotFoundError as exc:
                    return _error_json(str(exc), status_code=404, blockers=["assembly_fixture_missing"])
                ok_fix, fix_err, fix_blocker = _validate_assembly_fixture_strict(
                    root, fixture_path, slot_id, require_converged=True
                )
                if not ok_fix:
                    return _error_json(
                        fix_err or "工位配置不可用",
                        status_code=400,
                        blockers=[fix_blocker or "assembly_fixture_invalid"],
                    )
                fixture_rel = str(fixture_path.relative_to(root))
            else:
                ok_asm, asm_err = _validate_assembly_target_strict(
                    root, DEFAULT_ASSEMBLY_TARGET_REL, require_final_approach=return_to_start
                )
                if not ok_asm:
                    return _error_json(asm_err or "固定装配目标不可用", status_code=400, blockers=["assembly_target_invalid"])
        if return_to_start:
            ok_sp, sp_err = _validate_start_pose_strict(root, DEFAULT_START_POSE_REL)
            if not ok_sp:
                return _error_json(sp_err or "开始位置未配置", status_code=400, blockers=["start_pose_not_configured"])

        snap_rel: Optional[str] = None
        if snapshot_id:
            try:
                snap_dir = vision.resolve_snapshot_dir(str(snapshot_id))
                snap_rel = str(snap_dir.relative_to(root))
            except PathValidationError as exc:
                return _error_json(str(exc), status_code=400)
            except FileNotFoundError as exc:
                return _error_json(str(exc), status_code=404)

        cmd = ["bash", str(root / "scripts" / "run_auto_wire_grasp.sh")]
        active_stages: List[str] = []
        if snap_rel:
            cmd.extend(["--snapshot", snap_rel])
        else:
            active_stages.append("capture")
        active_stages.extend(["recognize", "pregrasp", "grasp", "gripper_close", "lift"])

        if candidate_id:
            cmd.extend(["--candidate-id", str(candidate_id).strip()])
        if use_assembly:
            if assembly_mode == "fixture" and fixture_rel:
                cmd.extend(["--assembly-fixture", fixture_rel, "--slot", slot_id])
            else:
                cmd.extend(["--assembly-target", DEFAULT_ASSEMBLY_TARGET_REL])
            active_stages.extend(["assembly_entry", "assembly"])
        else:
            cmd.append("--no-assembly")
        if release_after_assembly:
            cmd.append("--release-after-assembly")
            active_stages.append("gripper_release")
        if return_to_start:
            cmd.extend(["--return-to-start", "--start-pose", DEFAULT_START_POSE_REL])
            active_stages.extend(["assembly_retract", "return_start"])
        if execute:
            cmd.append("--execute")
            if auto_enable:
                cmd.append("--auto-enable")

        try:
            task = proc_mgr.start_task(
                kind="auto_execute" if execute else "auto_plan",
                label="一键自动模式（真机执行）" if execute else "一键自动模式（仅规划验收）",
                cmd=cmd,
                active_stages=active_stages,
                params={
                    "snapshot_id": snapshot_id,
                    "candidate_id": candidate_id,
                    "execute": execute,
                    "auto_enable": auto_enable,
                    "use_assembly": use_assembly,
                    "assembly_mode": assembly_mode if use_assembly else "none",
                    "fixture_id": fixture_id if (use_assembly and assembly_mode == "fixture") else None,
                    "slot_id": slot_id if (use_assembly and assembly_mode == "fixture") else None,
                    "release_after_assembly": release_after_assembly,
                    "return_to_start": return_to_start,
                },
                initial_artifacts={"snapshot_id": str(snapshot_id) if snapshot_id else None},
            )
        except TaskBusyError as exc:
            return _error_json(str(exc), status_code=409)
        return JSONResponse({"ok": True, "task": task}, status_code=202)

    # ── Server-Sent Events (SSE) Real-Time Stream ────────────────────────

    def _format_sse(event: str, payload: Dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"

    async def api_events(request: Request) -> StreamingResponse:
        once = request.query_params.get("once") in ("1", "true", "yes")
        loop = asyncio.get_running_loop()
        q = proc_mgr.bus.subscribe(loop)

        async def _stream() -> AsyncIterator[str]:
            try:
                yield _format_sse("status", _build_full_status())
                yield _format_sse("log_history", {"lines": proc_mgr.get_logs()})
                if once:
                    return
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield _format_sse(msg["event"], msg["data"])
                    except asyncio.TimeoutError:
                        yield _format_sse("heartbeat", {"ts": round(datetime.now().timestamp(), 3)})
            finally:
                proc_mgr.bus.unsubscribe(q)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    routes: List[Any] = [
        Route("/", index_page, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/poses", api_poses, methods=["GET"]),
        Route("/api/fixtures", api_list_fixtures, methods=["GET"]),
        Route(
            "/api/fixtures/{fixture_id:str}/slots/{slot_id:str}/fine-offset",
            api_update_fixture_slot_fine_offset,
            methods=["POST"],
        ),
        Route("/api/events", api_events, methods=["GET"]),
        Route("/api/driver/start", api_driver_start, methods=["POST"]),
        Route("/api/driver/stop", api_driver_stop, methods=["POST"]),
        Route("/api/robot/enable", api_robot_enable, methods=["POST"]),
        Route("/api/robot/wake-gripper", api_robot_wake_gripper, methods=["POST"]),
        Route("/api/robot/estop", api_robot_estop, methods=["POST"]),
        Route("/api/vision/snapshots", api_list_snapshots, methods=["GET"]),
        Route("/api/vision/snapshots/{snapshot_id:str}/rgb", api_snapshot_rgb, methods=["GET"]),
        Route(
            "/api/vision/snapshots/{snapshot_id:str}/depth-colormap",
            api_snapshot_depth_colormap,
            methods=["GET"],
        ),
        Route(
            "/api/vision/snapshots/{snapshot_id:str}/depth-meta",
            api_snapshot_depth_meta,
            methods=["GET"],
        ),
        Route(
            "/api/vision/snapshots/{snapshot_id:str}/depth-query",
            api_snapshot_depth_query,
            methods=["GET"],
        ),
        Route("/api/vision/recognitions", api_list_recognitions, methods=["GET"]),
        Route("/api/vision/recognitions/{rec_id:str}", api_recognition_detail, methods=["GET"]),
        Route("/api/vision/recognitions/{rec_id:str}/overlay", api_recognition_image, methods=["GET"]),
        Route("/api/vision/recognitions/{rec_id:str}/color", api_recognition_image, methods=["GET"]),
        Route("/api/reports", api_list_reports, methods=["GET"]),
        Route("/api/reports/{report_id:str}", api_report_detail, methods=["GET"]),
        Route("/api/tasks/current", api_task_current, methods=["GET"]),
        Route("/api/tasks/cancel", api_task_cancel, methods=["POST"]),
        Route("/api/tasks/capture", api_task_capture, methods=["POST"]),
        Route("/api/tasks/recognize", api_task_recognize, methods=["POST"]),
        Route("/api/tasks/sam2-preview", api_task_sam2_preview, methods=["POST"]),
        Route("/api/tasks/record-start-pose", api_task_record_start_pose, methods=["POST"]),
        Route("/api/tasks/record-assembly-target", api_task_record_assembly_target, methods=["POST"]),
        Route("/api/tasks/move-to-start", api_task_move_to_start, methods=["POST"]),
        Route("/api/tasks/home-fixture", api_task_home_fixture, methods=["POST"]),
        Route("/api/tasks/teach-fixture-slot", api_task_teach_fixture_slot, methods=["POST"]),
        Route("/api/tasks/moveit-grasp", api_task_moveit_grasp, methods=["POST"]),
        Route("/api/tasks/auto-grasp", api_task_auto_grasp, methods=["POST"]),
        Route("/api/logs/clear", api_logs_clear, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(static_dir), check_dir=False), name="static"),
    ]

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        if start_background_threads:
            proc_mgr.start()
        try:
            yield
        finally:
            if start_background_threads:
                proc_mgr.shutdown()

    app = Starlette(debug=False, routes=routes, lifespan=lifespan)
    app.state.vision = vision
    app.state.proc_mgr = proc_mgr
    app.state.project_root = root
    return app


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Piper X 本地视觉抓取上位机 Web 后端")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"监听地址（默认仅本机 {DEFAULT_HOST}）")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"监听端口（默认 {DEFAULT_PORT}）")
    p.add_argument("--no-ros-bridge", action="store_true", help="禁用系统 ROS 2 桥接子进程（纯离线查看模式）")
    p.add_argument("--no-vision-daemons", action="store_true", help="禁用常驻视觉守护自动拉起")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    import uvicorn

    args = build_arg_parser().parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            f"安全限制：上位机仅允许绑定本机回环地址 (127.0.0.1/localhost)，拒绝绑定 {args.host!r}"
        )
    app = create_app(
        enable_ros_bridge=not args.no_ros_bridge,
        enable_vision_daemons=not args.no_vision_daemons,
        bind_host=args.host,
        bind_port=args.port,
    )
    print(f"[Host UI] 启动本地上位机服务: http://{args.host}:{args.port}/", flush=True)
    print(f"[Host UI] 安全提示: {PHYSICAL_ESTOP_NOTE}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
