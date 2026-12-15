"""Gemini 305 SDK 软件对齐深度接入、局部支撑面拟合、三维线材定位与门控测试。"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arm import stationary_capture as single
from arm.handeye_bridge import HandeyeBundle, WireHandeyeBridge, sha256
from arm.moveit_wire_adapter import build_motion_spec
from arm.wire_geometry import (
    build_plane_fused_wire_path,
    extract_wire_depth_path,
    fit_depth_support_plane,
    fit_tilted_plate_support_plane,
    fuse_wire_height_over_plane,
    measure_wire_height_over_plane,
    normalize_depth_strategy,
    pixels_on_plane,
    pixels_with_aligned_depth,
)
from capture import gemini305, usb_detect
from capture.camera import load_rgbd_dir, open_camera, save_rgbd_dir
from capture.gemini305 import Gemini305Camera
from common.config import Config, load_config
from pointcloud.backproject import frame_to_cloud
from segmentation.grasp_policy import apply_grasp_policy, confirm_body_boundary
from segmentation.wire import analyze_instance_masks
from test_stationary_sequence import PairHelper, write
from vlm.target_locator import locate_target


# CV2C861000R6 实机 1280x800 标定内参与 8 参数 Brown-Conrady 畸变
K_00R6 = np.array([[613.05719, 0.0, 637.506226], [0.0, 612.823853, 402.238525], [0.0, 0.0, 1.0]], dtype=np.float64)
D_00R6 = np.array([-1.21538, 0.784241, -0.000218, 0.000104, -0.15574, -1.196992, 0.75963, -0.145993], dtype=np.float64)
T_GRIPPER_RGB_TSAI = [
    [0.9963153733771256, 0.0830430558123826, 0.02143659613231992, -0.016157821093900557],
    [-0.08537958815815376, 0.9366781813044297, 0.33962377801645427, -0.0738799158822374],
    [0.00812420447445365, -0.3402026389515038, 0.9403170538451858, 0.048477707571796175],
    [0.0, 0.0, 0.0, 1.0],
]


def _synth_aligned_plane_depth(w, h, k, d, normal, origin, *, scale_mm=0.1):
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    uv = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(uv, k, d).reshape(h * w, 2)
    rays3 = np.c_[rays, np.ones(len(rays))]
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    o = np.asarray(origin, dtype=np.float64)
    z = (o @ n) / (rays3 @ n)
    return z.reshape(h, w)


def test_usb_detect_gemini305_priority_and_dispatch(monkeypatch):
    monkeypatch.setattr(usb_detect, "list_orbbec_usb", lambda: [{"pid": 0x0807}, {"pid": 0x0840}])
    assert usb_detect.detect_capture_backend() == "gemini305"
    assert isinstance(open_camera(Config({"camera": {"backend": "gemini305"}})), Gemini305Camera)


def test_gemini305_camera_rejects_bad_mode_and_old_sdk(monkeypatch):
    cam_bad = Gemini305Camera(Config({"camera": {"backend": "gemini305", "align_mode": "HW"}}))
    with pytest.raises(ValueError, match="align_mode=SW"):
        cam_bad.open()

    old_sdk = NS(get_version_major=lambda: 2, get_version_minor=lambda: 1, get_version_patch=lambda: 2)
    monkeypatch.setattr(gemini305, "import_sdk_v2", lambda: old_sdk)
    cam_old = Gemini305Camera(Config({"camera": {"backend": "gemini305", "align_mode": "SW"}}))
    with pytest.raises(RuntimeError, match=">= 2.10"):
        cam_old.open()


def test_gemini305_camera_mock_align_filter_and_01mm_roundtrip(monkeypatch, tmp_path):
    w, h = 160, 120
    k_small = np.array([[150.0, 0.0, 80.0], [0.0, 150.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_small = D_00R6.copy()
    intr_obj = NS(fx=150.0, fy=150.0, cx=80.0, cy=60.0, width=w, height=h)
    dist_obj = NS(**dict(zip(("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"), d_small.tolist())))

    filter_calls = {}

    class MockAlignFilter:
        def __init__(self, align_to_stream=None):
            filter_calls["stream"] = align_to_stream
            filter_calls["configs"] = {}

        def set_match_target_resolution(self, flag):
            filter_calls["match_res"] = flag

        def set_config_value(self, key, val):
            filter_calls["configs"][key] = val

        def process(self, frames):
            return NS(as_frame_set=lambda: frames)

    prof = NS(
        get_intrinsic=lambda: intr_obj,
        get_distortion=lambda: dist_obj,
        get_extrinsic_to=lambda other: NS(rot=np.eye(3).ravel().tolist(), transform=[0.0, 0.0, 0.0]),
    )
    seq = {"t": 100_000}

    def next_frames(_timeout):
        seq["t"] += 33_000
        color_data = np.full((h, w, 3), 120, dtype=np.uint8)
        depth_data = np.full((h, w), 3255, dtype=np.uint16)  # 3255 * 0.1 mm = 0.3255 m
        cf = NS(
            get_width=lambda: w,
            get_height=lambda: h,
            get_format=lambda: "RGB",
            get_data=lambda: color_data,
            get_system_timestamp_us=lambda t=seq["t"]: t,
        )
        df = NS(
            get_width=lambda: w,
            get_height=lambda: h,
            get_format=lambda: "Y16",
            get_depth_scale=lambda: 0.1,
            get_data=lambda: depth_data.tobytes(),
            get_stream_profile=lambda: NS(as_video_stream_profile=lambda: prof),
            get_system_timestamp_us=lambda t=seq["t"]: t + 500,
        )
        return NS(get_color_frame=lambda: cf, get_depth_frame=lambda: df)

    laser_state = {"val": 0}
    info = NS(
        get_serial_number=lambda: "CV2C861000R6",
        get_pid=lambda: 0x0840,
        get_vid=lambda: 0x2BC5,
        get_name=lambda: "Orbbec Gemini 305",
        get_firmware_version=lambda: "1.1.20",
    )
    device = NS(
        get_device_info=lambda: info,
        is_property_supported=lambda prop, perm: prop in (1, 2),
        get_bool_property=lambda prop: False,
        get_int_property=lambda prop: laser_state["val"],
        set_int_property=lambda prop, val: laser_state.update(val=val),
    )
    devices = NS(get_count=lambda: 1, get_device_by_index=lambda i: device)
    pipe = NS(
        get_stream_profile_list=lambda sensor: NS(get_video_stream_profile=lambda *a: prof),
        start=lambda cfg: None,
        stop=lambda: None,
        wait_for_frames=next_frames,
    )
    sdk = NS(
        get_version_major=lambda: 2,
        get_version_minor=lambda: 10,
        get_version_patch=lambda: 6,
        Context=lambda: NS(query_devices=lambda: devices),
        Pipeline=lambda dev: pipe,
        Config=lambda: NS(
            enable_stream=lambda p: None,
            set_align_mode=lambda m: None,
            set_frame_aggregate_output_mode=lambda m: None,
        ),
        AlignFilter=MockAlignFilter,
        OBSensorType=NS(COLOR_SENSOR=1, DEPTH_SENSOR=2),
        OBStreamType=NS(COLOR_STREAM=2),
        OBFormat=NS(RGB=1, Y16=2),
        OBAlignMode=NS(DISABLE=0),
        OBFrameAggregateOutputMode=NS(FULL_FRAME_REQUIRE=1),
        OBPermissionType=NS(PERMISSION_READ=1, PERMISSION_READ_WRITE=2),
        OBPropertyID=NS(
            OB_PROP_COLOR_MIRROR_BOOL=10,
            OB_PROP_COLOR_FLIP_BOOL=11,
            OB_PROP_DEPTH_MIRROR_BOOL=12,
            OB_PROP_DEPTH_FLIP_BOOL=13,
            OB_PROP_LASER_CONTROL_INT=1,
            OB_PROP_LASER_BOOL=2,
        ),
    )
    monkeypatch.setattr(gemini305, "import_sdk_v2", lambda: sdk)
    cfg = Config(
        {
            "camera": {
                "backend": "gemini305",
                "align_mode": "SW",
                "target_distortion": True,
                "color_width": w,
                "color_height": h,
                "depth_width": w,
                "depth_height": h,
                "warmup_frames": 1,
                "min_depth_m": 0.07,
                "max_depth_m": 1.50,
            }
        }
    )
    with Gemini305Camera(cfg) as cam:
        frame = cam.read()
        assert laser_state["val"] == 1
        assert filter_calls["match_res"] is True
        assert filter_calls["configs"]["TargetDistortion"] == 1.0
        assert filter_calls["configs"]["GapFillCopy"] == 0.0
        assert frame.aligned is True
        assert frame.depth_scale == pytest.approx(0.1)
        assert frame.depth_u16[10, 10] == 3255
        assert frame.depth_m[10, 10] == pytest.approx(0.3255, abs=1e-5)
        assert frame.extra["factor_depth"] == pytest.approx(10000.0)
        assert frame.extra["target_distortion"] is True

        save_rgbd_dir(frame, tmp_path)
        loaded = load_rgbd_dir(tmp_path)
        assert loaded.depth_u16[10, 10] == 3255
        assert loaded.depth_m[10, 10] == pytest.approx(0.3255, abs=1e-5)
        assert loaded.extra["target_distortion"] is True

        # 验证 pointcloud 与 target_locator 使用 8 参数畸变反投影
        pt3 = np.array([[0.12, -0.08, 0.3255]], dtype=np.float64)
        uv_dist = cv2.projectPoints(pt3, np.zeros(3), np.zeros(3), k_small, d_small)[0].ravel()
        ui, vi = int(round(uv_dist[0])), int(round(uv_dist[1]))
        cloud = frame_to_cloud(loaded)
        expected_ray = cv2.undistortPoints(np.array([[[float(ui), float(vi)]]]), k_small, d_small).ravel() * 0.3255
        np.testing.assert_allclose(cloud.xyz[vi, ui], [expected_ray[0], expected_ray[1], 0.3255], atol=1e-4)

        loc = locate_target(loaded, [max(0, ui - 10), max(0, vi - 10), min(w - 1, ui + 10), min(h - 1, vi + 10)])
        assert abs(loc.xyz_m[2] - 0.3255) < 1e-4
    assert laser_state["val"] == 0


def test_pixels_with_aligned_depth_roundtrip_8param_brown():
    pts = np.array(
        [
            [-0.18, -0.12, 0.28],
            [0.0, 0.0, 0.32],
            [0.21, 0.14, 0.36],
            [-0.10, 0.11, 0.25],
        ],
        dtype=np.float64,
    )
    uv = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K_00R6, D_00R6)[0].reshape(-1, 2)
    recovered = pixels_with_aligned_depth(uv, K_00R6, D_00R6, pts[:, 2])
    np.testing.assert_allclose(recovered, pts, atol=1e-9)


def test_fit_depth_support_plane_deterministic_and_excludes_wire():
    w, h = 320, 240
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = D_00R6.copy()
    true_normal = np.array([0.05, -0.08, -1.0], dtype=np.float64)
    true_normal /= np.linalg.norm(true_normal)
    true_origin = np.array([0.0, 0.0, 0.26], dtype=np.float64)
    depth = _synth_aligned_plane_depth(w, h, k, d, true_normal, true_origin)

    exclude = np.zeros((h, w), dtype=bool)
    exclude[110:122, 60:260] = True
    depth[exclude] -= 0.012  # 线身比桌面高 12mm
    depth[10:20, 10:20] = 0.0  # 空洞

    plane1 = fit_depth_support_plane(depth, k, d, exclude_mask=exclude, focus_xyxy=[60, 110, 260, 122])
    plane2 = fit_depth_support_plane(depth, k, d, exclude_mask=exclude, focus_xyxy=[60, 110, 260, 122])
    assert plane1 == plane2
    assert plane1["source"] == "sdk_sw_aligned_depth_local_plane"
    assert plane1["depth_used"] is True
    assert plane1["normal_camera"][2] < 0
    angle = np.degrees(np.arccos(np.clip(np.dot(plane1["normal_camera"], true_normal), -1, 1)))
    assert angle < 0.05
    assert plane1["inlier_rms_m"] < 1e-4

    with pytest.raises(ValueError, match="有效背景点不足"):
        fit_depth_support_plane(np.zeros((h, w)), k, d)


def test_extract_wire_depth_path_smoothing_holes_and_rejection():
    w, h = 320, 240
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(8, dtype=np.float64)
    plane = {"normal_camera": [0.0, 0.0, -1.0], "origin_camera_m": [0.0, 0.0, 0.28]}

    depth = np.full((h, w), 0.28, dtype=np.float64)
    owner = np.zeros((h, w), dtype=bool)
    owner[118:123, 50:210] = True
    # 线身真实深度 0.265 m，叠加 0.1 mm 量化台阶
    xs_wire = np.arange(50, 210)
    z_wire = np.round((0.265 + 0.0002 * np.sin(xs_wire * 0.2)) / 0.0001) * 0.0001
    depth[119:122, 50:210] = z_wire[None, :]
    # 掩码上下缘故意带入背景桌面像素（+15 mm 深），测试前景消歧
    depth[118, 50:210] = 0.28
    depth[122, 50:210] = 0.28
    # 局部 8 px 物理空洞（经 5x5 邻域采样后对应 4 点缺失）应可插值通过
    depth[118:123, 70:78] = 0.0

    path_xy = np.column_stack([xs_wire, np.full_like(xs_wire, 120)])
    xyz, z_smooth, diag = extract_wire_depth_path(path_xy, depth, k, d, owner_mask=owner, plane=plane)
    assert xyz.shape == (len(path_xy), 3)
    assert np.max(np.abs(z_smooth - 0.265)) < 0.001
    assert diag["max_head_gap_px"] == 4

    # 在前段制造 20 px 连续大空洞，必须明确拒收
    depth_bad = depth.copy()
    depth_bad[117:124, 55:76] = 0.0
    with pytest.raises(ValueError, match="不足或空洞过大"):
        extract_wire_depth_path(path_xy, depth_bad, k, d, owner_mask=owner, plane=plane)


def _make_depth_snapshot_bundle(tmp_path):
    report = tmp_path / "handeye/report"
    report.mkdir(parents=True)
    cfg_dir = tmp_path / "handeye/configs"
    cfg_dir.mkdir(parents=True)

    camera_used = {
        "serial": "CV2C861000R6",
        "model": "Orbbec Gemini 305",
        "geometry_verified": True,
        "geometry_scope": "rgb_only",
        "rgb": {
            "source": "orbbec_viewer_ini",
            "model": "brown_conrady",
            "image_mode": "raw_distorted",
            "width": 1280,
            "height": 800,
            "K": K_00R6.tolist(),
            "D": D_00R6.tolist(),
        },
    }
    rgbd_params = {
        "serial": "CV2C861000R6",
        "model": "Orbbec Gemini 305",
        "geometry_verified": True,
        "geometry_evidence": "test_only",
        "raw_depth_backprojection_approved": True,
        "depth_geometry": "raw_unaligned",
        "rgb": deepcopy(camera_used["rgb"]),
        "depth": {
            "source": "orbbec_sdk_stream_profile",
            "model": "brown_conrady",
            "image_mode": "raw_distorted",
            "width": 1280,
            "height": 800,
            "K": [[623.47888, 0.0, 628.5], [0.0, 623.47888, 397.0], [0.0, 0.0, 1.0]],
            "D": [0.0] * 8,
        },
        "T_rgb_depth": np.eye(4).tolist(),
    }
    robot_conv = {
        "translation_unit": "m",
        "angle_unit": "rad",
        "representation": "euler",
        "reference": "base_flange",
        "euler_convention": "extrinsic_xyz_RzRyRx",
        "firmware_version": "S-V1.9-1",
        "audited_source_sha": "TEST",
    }
    session = {
        "calibration_mode": "eye_in_hand",
        "robot": robot_conv,
        "camera": {"serial": "CV2C861000R6", "width": 1280, "height": 800},
        "board": {"inner_corners": [11, 8], "square_size_m": 0.015},
    }
    result_json = {
        "methods": {
            "TSAI": {
                "T_gripper_rgb": T_GRIPPER_RGB_TSAI,
                "validation": {"translation_rms_m": 0.00619, "translation_max_m": 0.0108},
            }
        }
    }
    write(report / "camera_used.json", camera_used)
    write(report / "config_used.json", session)
    write(report / "result.json", result_json)
    write(cfg_dir / "rgbd.json", rgbd_params)

    binding_path = tmp_path / "binding_00R6.json"
    write(
        binding_path,
        {
            "schema_version": 1,
            "handeye_root": str(tmp_path / "handeye"),
            "calibration_report": "report",
            "rgbd_parameter_file": "configs/rgbd.json",
            "camera_serial": "CV2C861000R6",
            "method": "TSAI",
            "localization_mode": "sdk_sw_aligned_depth",
            "channel": "can0",
            "sha256": {
                "result": sha256(report / "result.json"),
                "camera": sha256(report / "camera_used.json"),
                "session": sha256(report / "config_used.json"),
                "rgbd_parameters": sha256(cfg_dir / "rgbd.json"),
            },
        },
    )
    bundle = HandeyeBundle(binding_path)

    snap = tmp_path / "snapshot"
    (snap / "capture").mkdir(parents=True)
    w, h = 1280, 800
    image = np.full((h, w, 3), 130, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(mask, (480, 400), (760, 400), 1, 5)
    image[mask > 0] = 25
    assert cv2.imwrite(str(snap / "capture/rgb.png"), image)

    plane_n = np.array([0.02, -0.03, -1.0], dtype=np.float64)
    plane_n /= np.linalg.norm(plane_n)
    depth_m = _synth_aligned_plane_depth(w, h, K_00R6, D_00R6, plane_n, [0.0, 0.0, 0.28])
    depth_m[mask > 0] -= 0.008  # 线材中心比桌面高 8mm
    depth_u16 = np.rint(depth_m / 0.0001).astype(np.uint16)  # 0.1mm/unit
    assert cv2.imwrite(str(snap / "capture/depth.png"), depth_u16)

    actual_cam = deepcopy(camera_used)
    actual_cam.update(
        geometry_verified=False,
        depth_geometry="sdk_sw_aligned_to_raw_distorted_rgb",
        depth={**deepcopy(camera_used["rgb"]), "source": "orbbec_sdk_align_filter_sw", "image_mode": "sdk_sw_aligned_to_raw_distorted_rgb"},
        pipeline_parameter_image_is_mirrored=0,
        pipeline_rgb_intrinsics_match_stream=1,
        capture_pixel_processing={
            "align_mode": "sdk_v2_align_filter_sw_color_target_distortion",
            "align_filter": {"align_to": "COLOR_STREAM", "TargetDistortion": 1.0, "MatchTargetRes": 1.0, "GapFillCopy": 0.0},
            "rgb_decode": "RGB_to_BGR",
            "software_crop_resize_mirror_flip_undistort": "none",
        },
    )
    write(snap / "capture/camera.json", actual_cam)
    write(
        snap / "capture/frames.json",
        {
            "rgb": {"host_receive_timestamp_us": "1000000000"},
            "depth": {"host_receive_timestamp_us": "1000002000"},
            "depth_scale_mm_per_unit": 0.1,
            "depth_aligned_to_rgb": True,
            "target_distortion": True,
        },
    )
    (snap / "capture/COMPLETE").write_text("RGB and SDK SW-aligned Depth saved\n")
    samples = [
        {"host_kernel_timestamp_s": 999 + i * 0.005, "arrival_monotonic_s": 99 + i * 0.005, "pose_m_rad": [0.25, 0.0, 0.35, 3.1, 0.0, 0.0]}
        for i in range(601)
    ]
    write(
        snap / "robot.json",
        {
            "status": "passed",
            "firmware_version": "S-V1.9-1",
            "source_sha": "TEST",
            "application_frames_sent_by_tool": 0,
            "sdk_session_connected": False,
            "channel": "can0",
            "samples": samples,
        },
    )
    from arm.wire_geometry import flange_transform

    t_bf = flange_transform([0.25, 0.0, 0.35, 3.1, 0.0, 0.0])
    write(
        snap / "pair.json",
        {
            "status": "paired_stationary",
            "data_origin": "physical_camera",
            "capture_schema_version": 2,
            "capture_kind": "single_stationary_snapshot",
            "calibration_sha256": bundle.settings["sha256"],
            "T_base_flange": t_bf.tolist(),
            "image_sha256": sha256(snap / "capture/rgb.png"),
        },
    )
    tool_path = tmp_path / "tool.json"
    write(
        tool_path,
        {
            "verified": True,
            "evidence": "TEST ONLY",
            "camera_serial": "CV2C861000R6",
            "frame_definition": "x_closing_y_cross_z_approach",
            "T_flange_grasp": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.135], [0, 0, 0, 1]],
        },
    )
    return bundle, binding_path, snap, tool_path, image, mask


def test_end_to_end_depth_bundle_bridge_and_gates(tmp_path, monkeypatch):
    bundle, binding_path, snap, tool_path, image, mask = _make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: PairHelper)

    bridge = WireHandeyeBridge(bundle, snap, installation_confirmed=True, tool_file=tool_path)
    result = analyze_instance_masks(image, [mask > 0], scores=[0.95])
    cfg = load_config(ROOT / "configs/gemini305.yaml")
    apply_grasp_policy(result, cfg)
    chosen = confirm_body_boundary(result, [485, 400], cfg)
    bridge.apply(result, cfg)

    data = result.to_dict()
    plan = next(p for p in data["grasp_plans"] if p["candidate_id"] == chosen)
    assert plan["status"] == "base_frame_preview_ready"
    assert plan["depth_positioning_verified"] is True
    assert plan["surface_projection_only"] is False
    assert plan["readiness_blockers"] == []
    assert plan["coordinate_verification"]["metric_mode"] == "sdk_sw_aligned_depth"
    assert abs(plan["center_height_over_board_m"] - 0.008) < 0.001

    spec = build_motion_spec(data, chosen, binding_file=binding_path)
    assert spec["visual_path_review"]["passed"], spec["visual_path_review"]
    assert spec["source_review"]["passed"], spec["source_review"]
    assert spec["closing_angle_review"]["passed"], spec["closing_angle_review"]
    assert spec["execution_allowed"] is True


@pytest.mark.parametrize(
    "tamper",
    ["depth_png", "depth_scale", "target_distortion", "path_depth_z", "rgb_png", "rgbd_parameters", "focus_xyxy"],
)
def test_depth_tampering_blocked_by_gates(tmp_path, monkeypatch, tamper):
    bundle, binding_path, snap, tool_path, image, mask = _make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: PairHelper)

    bridge = WireHandeyeBridge(bundle, snap, installation_confirmed=True, tool_file=tool_path)
    result = analyze_instance_masks(image, [mask > 0], scores=[0.95])
    cfg = load_config(ROOT / "configs/gemini305.yaml")
    apply_grasp_policy(result, cfg)
    chosen = confirm_body_boundary(result, [485, 400], cfg)
    bridge.apply(result, cfg)
    data = result.to_dict()
    plan = next(p for p in data["grasp_plans"] if p["candidate_id"] == chosen)

    if tamper == "depth_png":
        d = cv2.imread(str(snap / "capture/depth.png"), cv2.IMREAD_UNCHANGED)
        d[400, 500] += 50
        cv2.imwrite(str(snap / "capture/depth.png"), d)
    elif tamper == "depth_scale":
        f = json.loads((snap / "capture/frames.json").read_text())
        f["depth_scale_mm_per_unit"] = 1.0
        write(snap / "capture/frames.json", f)
    elif tamper == "target_distortion":
        c = json.loads((snap / "capture/camera.json").read_text())
        c["capture_pixel_processing"]["align_filter"]["TargetDistortion"] = 0.0
        write(snap / "capture/camera.json", c)
    elif tamper == "path_depth_z":
        plan["coordinate_verification"]["path_depth_z_m"][0] += 0.005
    elif tamper == "rgb_png":
        cv2.imwrite(str(snap / "capture/rgb.png"), np.zeros_like(image))
    elif tamper == "rgbd_parameters":
        (tmp_path / "handeye/configs/rgbd.json").write_text("{}")
    elif tamper == "focus_xyxy":
        plan["coordinate_verification"]["focus_xyxy"][0] += 10.0

    spec = build_motion_spec(data, chosen, binding_file=binding_path)
    assert spec["execution_allowed"] is False


def test_suspended_wire_plane_bleed_rejection_and_blind_dropout_fail_closed(tmp_path, monkeypatch):
    bundle, binding_path, snap, tool_path, image, mask = _make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: PairHelper)

    w, h = 1280, 800
    plane_n = np.array([0.04, -0.05, -1.0], dtype=np.float64)
    plane_n /= np.linalg.norm(plane_n)
    depth_m = _synth_aligned_plane_depth(w, h, K_00R6, D_00R6, plane_n, [0.0, 0.0, 0.292])
    # 线身架空在 ~50 mm 高垫块上方（0.242 m）；过 14 mm 夹持点后的中段（x=529..680）
    # 线芯双目失效（0.0），仅掩码边缘残余 0.292 m 背景桌面深度
    depth_m[398:403, 480:529] = 0.242
    depth_m[399:402, 529:681] = 0.0
    depth_m[398:403, 681:761] = 0.242
    assert cv2.imwrite(str(snap / "capture/depth.png"), np.rint(depth_m / 0.0001).astype(np.uint16))

    bridge = WireHandeyeBridge(bundle, snap, installation_confirmed=True, tool_file=tool_path)
    result = analyze_instance_masks(image, [mask > 0], scores=[0.95])
    cfg = load_config(ROOT / "configs/gemini305.yaml")
    apply_grasp_policy(result, cfg)
    chosen = confirm_body_boundary(result, [485, 400], cfg)
    bridge.apply(result, cfg)

    data = result.to_dict()
    plan = next(p for p in data["grasp_plans"] if p["candidate_id"] == chosen)
    diag = plan["coordinate_verification"]["depth_diagnostics"]
    assert plan["status"] == "base_frame_preview_ready"
    assert plan["readiness_blockers"] == []
    assert diag["plane_bleed_rejected"] > 0
    assert abs(plan["grasp_camera_m"][2] - 0.242) < 0.001

    spec = build_motion_spec(data, chosen, binding_file=binding_path)
    assert spec["visual_path_review"]["passed"], spec["visual_path_review"]
    assert spec["source_review"]["passed"], spec["source_review"]
    assert spec["execution_blockers"] == []
    assert spec["status"] == "moveit_ready"
    assert spec["execution_allowed"] is True

    # 若交界点选在盲区边缘，使 14 mm 夹持点落入无前景深度的桌面漏入段，必须明确拒收
    cand = next(c for c in data["candidates"] if c["id"] == chosen)
    with pytest.raises(ValueError, match="不足或空洞过大"):
        extract_wire_depth_path(
            cand["inward_path_xy"],
            depth_m,
            K_00R6,
            D_00R6,
            owner_mask=(mask > 0),
            plane=bridge.plane,
            boundary_xy=[520.0, 400.0],
        )

    result_blind = analyze_instance_masks(image, [mask > 0], scores=[0.95])
    apply_grasp_policy(result_blind, cfg)
    chosen_blind = confirm_body_boundary(result_blind, [560, 400], cfg)
    bridge.apply(result_blind, cfg)
    plan_blind = next(p for p in result_blind.grasp_plans if p["candidate_id"] == chosen_blind)
    assert "wire_depth_insufficient" in plan_blind["readiness_blockers"]
    assert plan_blind["status"] != "base_frame_preview_ready"


def test_extract_wire_depth_path_sloped_wire_both_ends():
    w, h = 320, 240
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(8, dtype=np.float64)
    plane = {"normal_camera": [0.0, 0.0, -1.0], "origin_camera_m": [0.0, 0.0, 0.28]}

    depth = np.full((h, w), 0.28, dtype=np.float64)
    owner = np.zeros((h, w), dtype=bool)
    owner[118:123, 40:200] = True
    xs = np.arange(40, 200)
    z_slope = np.linspace(0.230, 0.277, len(xs))
    depth[119:122, 40:200] = z_slope[None, :]
    path_xy = np.column_stack([xs, np.full_like(xs, 120)])

    # 高端点击（50 mm 上方）与低端贴桌面点击（3 mm 上方）都应连续保留整条斜坡
    _, z_top, diag_top = extract_wire_depth_path(
        path_xy, depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[45.0, 120.0]
    )
    assert diag_top["plane_bleed_rejected"] == 0
    assert np.max(np.abs(z_top - z_slope)) < 0.001

    _, z_bot, diag_bot = extract_wire_depth_path(
        path_xy[::-1], depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[195.0, 120.0]
    )
    assert diag_bot["plane_bleed_rejected"] == 0
    assert np.max(np.abs(z_bot - z_slope[::-1])) < 0.001


def test_gemini305_yaml_config():
    cfg = load_config(ROOT / "configs/gemini305.yaml")
    assert cfg.get_path("camera.backend") == "gemini305"
    assert cfg.get_path("camera.align_mode") == "SW"
    assert cfg.get_path("camera.target_distortion") is True
    assert cfg.get_path("wire.auto.roi_xyxy") is None
    assert cfg.get_path("wire.grasp_policy.offset_mm") == 14


def test_real_00r6_binding_audit():
    if not (ROOT / "../../PIPER X/hand-eye-calibration").exists():
        pytest.skip("sandbox isolated from external handeye repo")
    bundle = HandeyeBundle(ROOT / "configs/wire_handeye_00R6.json")
    info = bundle.info()
    assert info["camera_serial"] == "CV2C861000R6"
    assert info["method"] == "TSAI"
    assert info["depth_positioning_enabled"] is True


def test_cliff_edge_terminal_bridge_recovers_occlusion_shadow_and_fails_closed():
    w, h = 320, 240
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(8, dtype=np.float64)
    plane = {"normal_camera": [0.0, 0.0, -1.0], "origin_camera_m": [0.0, 0.0, 0.240]}

    # 桌面 240mm，高台端子 186mm，紧邻高台左侧 70px 处于遮挡阴影读出 235mm 桌面，之后高架线身恢复 200mm
    depth = np.full((h, w), 0.240, dtype=np.float64)
    t_mask = np.zeros((h, w), bool)
    t_mask[115:125, 220:260] = True
    depth[t_mask] = 0.186
    owner = np.zeros((h, w), bool)
    owner[118:123, 60:220] = True
    depth[119:122, 150:220] = 0.235  # 70px 悬崖盲区
    depth[119:122, 60:150] = 0.200   # 远端高架线身

    xs = np.arange(220, 60, -1)
    path_xy = np.column_stack([xs, np.full_like(xs, 120)])

    # 不传 terminal_mask 时仍应按盲区拒收
    with pytest.raises(ValueError, match="不足或空洞过大"):
        extract_wire_depth_path(path_xy, depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[220.0, 120.0])

    # 传入 terminal_mask 后应通过端子锚点恢复平滑深度
    _, z_smooth, diag = extract_wire_depth_path(
        path_xy, depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[220.0, 120.0], terminal_mask=t_mask
    )
    assert diag["terminal_anchor_used"] is True
    assert 0.185 <= z_smooth[0] <= 0.195
    assert 0.190 <= z_smooth[40] <= 0.202

    # 若远端也无高架线身且近端为盲区空洞，必须 fail-closed
    depth_bad = depth.copy()
    depth_bad[117:124, 150:220] = 0.0
    depth_bad[117:124, 60:150] = 0.240
    with pytest.raises(ValueError, match="不足或空洞过大"):
        extract_wire_depth_path(
            path_xy, depth_bad, k, d, owner_mask=owner, plane=plane, boundary_xy=[220.0, 120.0], terminal_mask=t_mask
        )


def test_stereo_quantization_step_does_not_trigger_metric_direction_discontinuity():
    from segmentation.path_validation import build_path_validation

    w, h = 320, 240
    k = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(8, dtype=np.float64)
    plane = {"normal_camera": [0.0, 0.0, -1.0], "origin_camera_m": [0.0, 0.0, 0.240]}

    # 水平线含 2mm 正常双目深度量化台阶（187mm -> 189mm）
    depth = np.full((h, w), 0.240, dtype=np.float64)
    owner = np.zeros((h, w), bool)
    owner[116:125, 60:220] = True
    depth[116:125, 165:220] = 0.189
    depth[116:125, 60:165] = 0.187

    image = np.full((h, w, 3), 180, np.uint8)
    result = analyze_instance_masks(image, [owner], scores=[0.95])
    cfg = load_config(ROOT / "configs/gemini305.yaml")
    apply_grasp_policy(result, cfg)
    cid = confirm_body_boundary(result, [219.0, 120.0], cfg)
    cand = next(c for c in result.candidates if c["id"] == cid)
    xyz_m, _, _ = extract_wire_depth_path(
        cand["inward_path_xy"], depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[219.0, 120.0]
    )
    apply_grasp_policy(
        result, cfg, {cid: [219.0, 120.0]},
        {cid: {"xyz_m": xyz_m, "plane_normal": plane["normal_camera"]}},
    )
    plan = next(p for p in result.grasp_plans if p["candidate_id"] == cid)
    vpv = build_path_validation(result, cand, plan, xyz_m)
    assert vpv["passed"] is True, vpv

    # 真实陡峭 3D 跳变（10px 内骤降 50mm）仍必须被 metric_direction_discontinuity 拦截
    xyz_cliff = xyz_m.copy()
    xyz_cliff[15:, 2] += 0.050
    apply_grasp_policy(
        result, cfg, {cid: [219.0, 120.0]},
        {cid: {"xyz_m": xyz_cliff, "plane_normal": plane["normal_camera"]}},
    )
    plan_bad = next(p for p in result.grasp_plans if p["candidate_id"] == cid)
    vpv_bad = build_path_validation(result, cand, plan_bad, xyz_cliff)
    assert "visual_path_metric_direction_discontinuity" in vpv_bad["rejection_reasons"]


def test_sunken_stereo_ghost_near_terminal_rejected_and_bridged():
    from segmentation.phase17_geometry.policy import select_center

    w, h = 320, 240
    k = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(8, dtype=np.float64)
    plane = {"normal_camera": [0.0, 0.0, -1.0], "origin_camera_m": [0.0, 0.0, 0.232]}

    depth = np.full((h, w), 0.232, dtype=np.float64)
    t_mask = np.zeros((h, w), bool)
    t_mask[115:125, 220:260] = True
    depth[t_mask] = 0.190

    owner = np.zeros((h, w), bool)
    owner[118:123, 60:220] = True
    # idx 0..6 (x=219..213): true wire 0.189m
    depth[119:122, 213:220] = 0.189
    # idx 7..14 (x=212..205): 0.0 dropout
    depth[119:122, 205:213] = 0.0
    # idx 15..22 (x=204..197): sunken stereo ghost 0.218m
    depth[119:122, 197:205] = 0.218
    # idx 23..27 (x=196..192): 0.0 dropout
    depth[119:122, 192:197] = 0.0
    # idx 28..74 (x=191..145): sunken stereo ghost 0.206m
    depth[119:122, 145:192] = 0.206
    # idx 75..159 (x=144..60): true wire 0.189m
    depth[119:122, 60:145] = 0.189

    xs = np.arange(219, 59, -1)
    path_xy = np.column_stack([xs, np.full_like(xs, 120)])

    # Without terminal_mask, must fail closed
    with pytest.raises(ValueError):
        extract_wire_depth_path(
            path_xy, depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[219.0, 120.0]
        )

    # With terminal_mask, must reject ghost, bridge via terminal anchor, and yield planar tangent
    xyz, z_smooth, diag = extract_wire_depth_path(
        path_xy, depth, k, d, owner_mask=owner, plane=plane, boundary_xy=[219.0, 120.0], terminal_mask=t_mask
    )
    assert diag["plane_bleed_rejected"] > 0
    assert diag["terminal_anchor_used"] is True
    assert np.all((z_smooth[:50] >= 0.187) & (z_smooth[:50] <= 0.192))

    sel = select_center(
        xyz, anchor_kind="original_boundary", direction="toward_insulation", scale_evidence="MODEL_DERIVED"
    )
    assert abs(sel["tangent"][2]) < 0.15
    assert sel["segment_index"] >= 25


def _synth_tilted_bracket_scene(w=1280, h=800, *, wire_height_m=0.029, wire_dropout=False):
    """合成倾斜银白安装板 + 上下27mm白色支架(实测间距42mm) + 下方悬空断层 + 上方铝型材 + 垂落线束。"""
    true_normal = np.array([0.22, -0.35, -1.0], dtype=np.float64)
    true_normal /= np.linalg.norm(true_normal)
    true_origin = np.array([0.0, 0.0, 0.28], dtype=np.float64)
    plane_true = {"normal_camera": true_normal.tolist(), "origin_camera_m": true_origin.tolist()}

    # 基准倾斜银白板深度图
    depth_plate = _synth_aligned_plane_depth(w, h, K_00R6, D_00R6, true_normal, true_origin)
    depth = depth_plate.copy()

    # 上方铝型材/顶框（与银白板不同平面）
    depth[:210, :] = 0.205
    # 下方悬空断层/地面（远在 0.85m 处，像素面积大于银白板）
    depth[470:, :] = 0.850

    # 上下两个高 27mm 的白色支架（水平跨越 x=540..700）
    # 在约 0.28m 处 ~2.2px/mm：上支架 y=275..318，42mm空档 y=318..410，下支架 y=410..468
    bracket_origin = true_origin + true_normal * 0.027
    depth_bracket = _synth_aligned_plane_depth(w, h, K_00R6, D_00R6, true_normal, bracket_origin)
    depth[275:318, 540:700] = depth_bracket[275:318, 540:700]
    depth[410:468, 540:700] = depth_bracket[410:468, 540:700]

    # 竖直金属端子（y=265..312）与垂落线束（y=312..720，穿过下支架直达下方断层）
    term_mask = np.zeros((h, w), dtype=bool)
    term_mask[265:312, 634:646] = True
    wire_mask = np.zeros((h, w), dtype=bool)
    wire_mask[312:720, 637:643] = True

    wire_origin = true_origin + true_normal * float(wire_height_m)
    depth_wire = _synth_aligned_plane_depth(w, h, K_00R6, D_00R6, true_normal, wire_origin)
    if wire_dropout:
        depth[wire_mask] = 0.0
        depth[term_mask] = 0.0
    else:
        depth[wire_mask] = depth_wire[wire_mask]
        depth[term_mask] = depth_wire[term_mask]
        # 下方悬空段线束也随重力垂入断层更深处
        depth[470:720, 637:643] = 0.420

    path_xy = np.column_stack([np.full(405, 640.0), np.arange(314.0, 719.0)])
    cand = {
        "id": "A",
        "instance_id": "W001",
        "inward_path_xy": path_xy.tolist(),
        "path_ambiguous": False,
        "terminal_model_evidence": [{"id": "T1", "confidence": 0.92}],
    }
    return depth, plane_true, wire_mask, term_mask, cand, [640.0, 314.0]


def test_gemini305_yolo_seg_yaml_plane_fused_18mm_config():
    cfg = load_config(ROOT / "configs/gemini305_yolo_seg.yaml")
    assert cfg.get_path("wire.grasp_policy.offset_mm") == 18
    assert cfg.get_path("wire.grasp_policy.along_wire_compensation_mm") == pytest.approx(-6.5)
    assert cfg.get_path("wire.grasp_policy.gripper_width_along_wire_mm") == pytest.approx(25.0)
    assert cfg.get_path("wire.grasp_policy.tip_below_wire_mm") == pytest.approx(6.0)
    strat = normalize_depth_strategy(cfg)
    assert strat["mode"] == "plane_fused_height"
    assert strat["nominal_height_mm"] == pytest.approx(27.0)
    assert strat["height_min_mm"] == pytest.approx(19.0)
    assert strat["height_max_mm"] == pytest.approx(35.0)
    assert strat["wire_height_weight"] == pytest.approx(0.5)
    assert strat["fallback_to_nominal"] is True
    assert strat["plane_band_along_min_mm"] == pytest.approx(8.0)
    assert strat["plane_band_along_max_mm"] == pytest.approx(36.0)
    assert strat["wire_height_along_min_mm"] == pytest.approx(6.0)
    assert strat["wire_height_along_max_mm"] == pytest.approx(36.0)


def test_tilted_plate_band_ignores_white_brackets_top_frame_and_bottom_cliff():
    depth, plane_true, wire_mask, term_mask, cand, boundary = _synth_tilted_bracket_scene(wire_height_m=0.029)
    cfg = load_config(ROOT / "configs/gemini305_yolo_seg.yaml")
    strat = normalize_depth_strategy(cfg)
    exclude = wire_mask | term_mask

    p1 = fit_tilted_plate_support_plane(
        depth, K_00R6, D_00R6, [cand], {"A": boundary},
        exclude_mask=exclude, owner_masks={"W001": wire_mask}, terminal_masks={"T1": term_mask},
        strategy=strat,
    )
    p2 = fit_tilted_plate_support_plane(
        depth, K_00R6, D_00R6, [cand], {"A": boundary},
        exclude_mask=exclude, owner_masks={"W001": wire_mask}, terminal_masks={"T1": term_mask},
        strategy=strat,
    )
    assert p1 == p2
    assert p1["source"] == "sdk_sw_aligned_depth_tilted_plate_band"
    assert p1["fg_constraint_used"] is True
    assert abs(p1["fg_height_over_plane_m"] - 0.029) < 0.002

    true_n = np.asarray(plane_true["normal_camera"], float)
    true_o = np.asarray(plane_true["origin_camera_m"], float)
    fit_n = np.asarray(p1["normal_camera"], float)
    fit_o = np.asarray(p1["origin_camera_m"], float)
    angle_err_deg = float(np.degrees(np.arccos(np.clip(fit_n @ true_n, -1.0, 1.0))))
    plane_offset_err_m = abs(float((fit_o - true_o) @ true_n))
    assert angle_err_deg < 0.1
    assert plane_offset_err_m < 0.0005
    assert p1["inlier_rms_m"] < 0.001

    # 即使线束与端子完全无深度（盲区），定向带仍应仅拟合银白板而非下方断层或支架
    depth_drop, _, _, _, _, _ = _synth_tilted_bracket_scene(wire_height_m=0.029, wire_dropout=True)
    p_drop = fit_tilted_plate_support_plane(
        depth_drop, K_00R6, D_00R6, [cand], {"A": boundary},
        exclude_mask=exclude, owner_masks={"W001": wire_mask}, terminal_masks={"T1": term_mask},
        strategy=strat,
    )
    drop_n = np.asarray(p_drop["normal_camera"], float)
    drop_err_deg = float(np.degrees(np.arccos(np.clip(drop_n @ true_n, -1.0, 1.0))))
    assert drop_err_deg < 0.1


def test_plane_fused_height_scheme_b_fusion_clamping_and_dropout_fallback():
    cfg = load_config(ROOT / "configs/gemini305_yolo_seg.yaml")
    strat = normalize_depth_strategy(cfg)

    # 1) 方案B正常融合：实测 29mm + 标称 27mm (alpha=0.5) -> 28mm
    depth, plane_true, wire_mask, _, cand, boundary = _synth_tilted_bracket_scene(wire_height_m=0.029)
    xyz, z_s, diag = build_plane_fused_wire_path(
        cand["inward_path_xy"], depth, K_00R6, D_00R6, plane_true,
        owner_mask=wire_mask, boundary_xy=boundary, strategy=strat,
    )
    assert diag["wire_depth_usable"] is True
    assert diag["height_source"] == "fused"
    assert diag["clamped"] is False
    assert abs(diag["measured_height_m"] - 0.029) < 0.0005
    assert abs(diag["final_height_m"] - 0.028) < 0.0005
    # 投影后整条3D路径严格平行银白板，法向高度恒等于 final_height_m
    n = np.asarray(plane_true["normal_camera"], float)
    o = np.asarray(plane_true["origin_camera_m"], float)
    heights = (xyz - o) @ n
    np.testing.assert_allclose(heights, diag["final_height_m"], atol=1e-9)
    np.testing.assert_allclose(z_s, xyz[:, 2], atol=1e-12)

    # 2) 限幅保护：过高（50mm -> raw 38.5mm -> 限幅 35mm）与过低（5mm -> raw 16mm -> 限幅 19mm）
    f_hi = fuse_wire_height_over_plane(0.050, nominal_height_m=0.027, height_min_m=0.019, height_max_m=0.035, wire_height_weight=0.5)
    assert f_hi["final_height_m"] == pytest.approx(0.035)
    assert f_hi["clamped"] is True and f_hi["height_source"] == "fused_clamped"

    f_lo = fuse_wire_height_over_plane(0.005, nominal_height_m=0.027, height_min_m=0.019, height_max_m=0.035, wire_height_weight=0.5)
    assert f_lo["final_height_m"] == pytest.approx(0.019)
    assert f_lo["clamped"] is True and f_lo["height_source"] == "fused_clamped"

    # 3) 细线深度全缺失 -> 安全回退至 27mm 标称平面高度
    depth_drop, _, _, _, _, _ = _synth_tilted_bracket_scene(wire_height_m=0.029, wire_dropout=True)
    xyz_fb, _, diag_fb = build_plane_fused_wire_path(
        cand["inward_path_xy"], depth_drop, K_00R6, D_00R6, plane_true,
        owner_mask=wire_mask, boundary_xy=boundary, strategy=strat,
    )
    assert diag_fb["wire_depth_usable"] is False
    assert diag_fb["height_source"] == "plane_fixed_fallback"
    assert diag_fb["final_height_m"] == pytest.approx(0.027)
    np.testing.assert_allclose((xyz_fb - o) @ n, 0.027, atol=1e-9)

    # 4) 禁用回退时，深度缺失必须 fail-closed
    strat_no_fb = dict(strat, fallback_to_nominal=False)
    with pytest.raises(ValueError, match="未启用标称平面高度回退"):
        build_plane_fused_wire_path(
            cand["inward_path_xy"], depth_drop, K_00R6, D_00R6, plane_true,
            owner_mask=wire_mask, boundary_xy=boundary, strategy=strat_no_fb,
        )


def test_end_to_end_tilted_plate_18mm_scheme_b_and_execution_gates(tmp_path, monkeypatch):
    bundle, binding_path, snap, tool_path, _, _ = _make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: PairHelper)

    depth, plane_true, wire_mask, term_mask, _, boundary = _synth_tilted_bracket_scene(wire_height_m=0.029)
    h, w = depth.shape
    image = np.full((h, w, 3), 185, dtype=np.uint8)
    image[wire_mask] = [30, 120, 30]
    image[term_mask] = [210, 210, 210]
    assert cv2.imwrite(str(snap / "capture/rgb.png"), image)
    assert cv2.imwrite(str(snap / "capture/depth.png"), np.rint(depth / 0.0001).astype(np.uint16))
    pair = json.loads((snap / "pair.json").read_text())
    pair["image_sha256"] = sha256(snap / "capture/rgb.png")
    write(snap / "pair.json", pair)

    bridge = WireHandeyeBridge(bundle, snap, installation_confirmed=True, tool_file=tool_path)
    result = analyze_instance_masks(image, [wire_mask], scores=[0.96])
    result.terminal_detections = [{"id": "T1", "confidence": 0.92, "bbox_xyxy": [634, 265, 646, 312]}]
    result.terminal_masks = [term_mask]

    cfg = load_config(ROOT / "configs/gemini305_yolo_seg.yaml")
    apply_grasp_policy(result, cfg)
    chosen = confirm_body_boundary(result, [640, 315], cfg)
    bridge.apply(result, cfg)

    data = result.to_dict()
    plan = next(p for p in data["grasp_plans"] if p["candidate_id"] == chosen)
    assert plan["status"] == "base_frame_preview_ready"
    assert plan["offset_mm"] == 18
    assert plan["policy_version"] == "wire-v2-total18mm"
    assert plan["metric_model"] == "sdk_sw_aligned_depth_plane_fused_height"
    assert plan["coordinate_verification"]["localization_strategy"] == "plane_fused_height"
    assert plan["readiness_blockers"] == []
    assert abs(plan["center_height_over_board_m"] - 0.028) < 0.0005
    assert plan["along_wire_compensation_mm"] == pytest.approx(-6.5)
    assert plan["effective_offset_mm"] == pytest.approx(11.5)
    assert plan["selection_v2"]["offset_m"] == pytest.approx(0.0115)
    assert plan["selection_v2"]["occupancy_along_wire_m"] == pytest.approx(0.025)
    assert plan["selection_v2"]["near_nominal_m"] == pytest.approx(-0.001)
    assert plan["selection_v2"]["far_nominal_m"] == pytest.approx(0.024)
    assert data["grasp_policy"]["along_wire_compensation_mm"] == pytest.approx(-6.5)
    assert data["grasp_policy"]["gripper_width_along_wire_mm"] == pytest.approx(25.0)
    assert data["grasp_policy"]["tip_below_wire_mm"] == pytest.approx(6.0)

    # 验证姿态几何：夹爪Z严格垂直倾斜银白板向下，Y严格平行线束，X严格垂直线束(90°)
    t_base_rgb = np.asarray(plan["coordinate_verification"]["T_base_rgb"], float)
    t_base_grasp = np.asarray(plan["T_base_grasp"], float)
    n_base = t_base_rgb[:3, :3] @ np.asarray(plane_true["normal_camera"], float)
    t_wire_base = t_base_rgb[:3, :3] @ np.asarray(plan["wire_tangent_camera"], float)
    t_wire_base /= np.linalg.norm(t_wire_base)
    assert float(np.degrees(np.arccos(np.clip(t_base_grasp[:3, 2] @ (-n_base), -1.0, 1.0)))) < 0.1
    assert float(np.degrees(np.arccos(np.clip(abs(t_base_grasp[:3, 1] @ t_wire_base), -1.0, 1.0)))) < 0.1
    assert abs(float(t_base_grasp[:3, 0] @ t_wire_base)) < 1e-6

    spec = build_motion_spec(data, chosen, binding_file=binding_path)
    assert spec["visual_path_review"]["passed"], spec["visual_path_review"]
    assert spec["source_review"]["passed"], spec["source_review"]
    assert spec["closing_angle_review"]["passed"], spec["closing_angle_review"]
    assert spec["closing_angle_review"]["angle_deg"] > 89.9
    assert spec["execution_allowed"] is True

    # 篡改融合策略权重或最终高度必须被门控阻断
    tampered_h = deepcopy(data)
    next(p for p in tampered_h["grasp_plans"] if p["candidate_id"] == chosen)["center_height_over_board_m"] += 0.003
    assert build_motion_spec(tampered_h, chosen, binding_file=binding_path)["execution_allowed"] is False

    tampered_w = deepcopy(data)
    tampered_w["grasp_policy"]["depth_strategy"]["wire_height_weight"] = 0.0
    assert build_motion_spec(tampered_w, chosen, binding_file=binding_path)["execution_allowed"] is False

    tampered_c = deepcopy(data)
    tampered_c["grasp_policy"]["along_wire_compensation_mm"] = 0.0
    assert build_motion_spec(tampered_c, chosen, binding_file=binding_path)["execution_allowed"] is False
