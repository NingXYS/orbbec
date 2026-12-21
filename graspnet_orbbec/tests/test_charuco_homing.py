"""Visual Homing 核心数学、多码 ID 隔离、大误差手眼收敛与 Fail-Closed 门控离线单测。"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.charuco_homing import (
    DEFAULT_CHARUCO_SPEC,
    FIXTURE_CHARUCO_PRESETS,
    HomingGateConfig,
    HomingGateError,
    HomingSession,
    aggregate_reference_corners,
    build_charuco_board,
    compute_damped_flange_step,
    compute_photo_to_slot_delta,
    corner_reprojection_stats,
    detect_charuco_corners,
    estimate_board_pose,
    generate_search_grid_poses,
    project_board_corners,
    render_charuco_print_sheet,
    rotation_angle_rad,
    save_print_sheet,
    se3_exp,
    se3_log,
    so3_exp,
    so3_log,
    transfer_slot_pose,
    validate_charuco_spec,
)
from scripts.generate_charuco_boards import generate_boards


def _make_transform(rotvec_deg, trans_m):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = so3_exp(np.deg2rad(np.asarray(rotvec_deg, dtype=np.float64)))
    T[:3, 3] = np.asarray(trans_m, dtype=np.float64)
    return T


def _gemini305_intrinsics():
    K = np.array(
        [[912.5, 0.0, 642.0], [0.0, 911.8, 398.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D = np.array([-0.045, 0.022, -0.0005, 0.0004, -0.005], dtype=np.float64)
    return K, D


# ---------------------------------------------------------------------------
# 1. SE(3) / SO(3) 李代数与规格校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'rotvec_deg,trans_m',
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([1e-5, -2e-5, 3e-5], [0.001, -0.002, 0.003]),
        ([12.0, -25.0, 40.0], [0.08, -0.12, 0.25]),
        ([0.0, 0.0, 179.999], [0.05, 0.02, -0.04]),
    ],
)
def test_se3_log_exp_roundtrip_and_half_step(rotvec_deg, trans_m):
    T = _make_transform(rotvec_deg, trans_m)
    xi = se3_log(T)
    T_back = se3_exp(xi)
    assert np.allclose(T_back, T, atol=1e-7)

    half = se3_exp(0.5 * xi)
    assert np.allclose(half @ half, T, atol=1e-7)


def test_validate_charuco_spec_presets_and_rejections():
    for fid, spec in FIXTURE_CHARUCO_PRESETS.items():
        norm = validate_charuco_spec(spec)
        assert norm['expected_corner_count'] == 9
        assert len(norm['marker_ids']) == 8
    assert validate_charuco_spec(FIXTURE_CHARUCO_PRESETS['fixture_left'])['marker_ids'] == list(range(0, 8))
    assert validate_charuco_spec(FIXTURE_CHARUCO_PRESETS['fixture_center'])['marker_ids'] == list(range(10, 18))
    assert validate_charuco_spec(FIXTURE_CHARUCO_PRESETS['fixture_right'])['marker_ids'] == list(range(20, 28))

    bad_offset = dict(DEFAULT_CHARUCO_SPEC, id_offset=45)
    with pytest.raises(ValueError, match='越界'):
        validate_charuco_spec(bad_offset)

    bad_marker = dict(DEFAULT_CHARUCO_SPEC, marker_length_m=0.018)
    with pytest.raises(ValueError, match='严格小于'):
        validate_charuco_spec(bad_marker)

    bad_dict = dict(DEFAULT_CHARUCO_SPEC, dictionary='DICT_UNKNOWN')
    with pytest.raises(ValueError, match='不支持'):
        validate_charuco_spec(bad_dict)


# ---------------------------------------------------------------------------
# 2. 300 DPI 打印图生成与多码同帧 ID 严格隔离
# ---------------------------------------------------------------------------

def test_render_and_save_300dpi_print_sheet(tmp_path):
    img, meta = render_charuco_print_sheet(
        FIXTURE_CHARUCO_PRESETS['fixture_left'],
        fixture_id='fixture_left',
        dpi=300,
    )
    assert abs(meta['actual_printed_active_mm'][0] - 64.0) < 0.05
    assert abs(meta['actual_printed_ruler_mm'] - 50.0) < 0.05

    png_path = save_print_sheet(img, tmp_path / 'fixture_left.png', dpi=300)
    pdf_path = save_print_sheet(img, tmp_path / 'fixture_left.pdf', dpi=300)
    assert png_path.is_file() and pdf_path.is_file()
    with Image.open(png_path) as im:
        dpi_x, dpi_y = im.info['dpi']
        assert dpi_x == pytest.approx(300.0, abs=0.5)
        assert dpi_y == pytest.approx(300.0, abs=0.5)

    det = detect_charuco_corners(img, FIXTURE_CHARUCO_PRESETS['fixture_left'], min_corners=9)
    assert det['ok'] is True
    assert det['corner_count'] == 9
    assert det['marker_ids'] == list(range(0, 8))
    assert det['rejected_foreign_marker_ids'] == []


def test_multi_board_same_frame_id_isolation_and_duplicate_rejection():
    b_left, _, _ = build_charuco_board(FIXTURE_CHARUCO_PRESETS['fixture_left'])
    b_center, _, _ = build_charuco_board(FIXTURE_CHARUCO_PRESETS['fixture_center'])
    b_right, _, _ = build_charuco_board(FIXTURE_CHARUCO_PRESETS['fixture_right'])

    img_l = b_left.generateImage((320, 320), marginSize=24, borderBits=1)
    img_c = b_center.generateImage((320, 320), marginSize=24, borderBits=1)
    img_r = b_right.generateImage((320, 320), marginSize=24, borderBits=1)

    # 三套不同 ID 段的标定片同时出现在同一帧中
    canvas = np.full((500, 1200), 255, dtype=np.uint8)
    canvas[90:410, 40:360] = img_l
    canvas[90:410, 440:760] = img_c
    canvas[90:410, 840:1160] = img_r

    expected_x_bounds = {
        'fixture_left': (40, 360),
        'fixture_center': (440, 760),
        'fixture_right': (840, 1160),
    }
    for fid, (x_lo, x_hi) in expected_x_bounds.items():
        spec = FIXTURE_CHARUCO_PRESETS[fid]
        det = detect_charuco_corners(canvas, spec, min_corners=9)
        assert det['ok'] is True
        assert det['corner_count'] == 9
        assert det['marker_ids'] == list(range(spec['id_offset'], spec['id_offset'] + 8))
        assert len(det['rejected_foreign_marker_ids']) == 16
        xs = [uv[0] for uv in det['corners_px'].values()]
        assert min(xs) > x_lo and max(xs) < x_hi

    # 仅出现外部工位码时，目标工位必须 Fail-Closed 失败
    foreign_only = np.full((500, 500), 255, dtype=np.uint8)
    foreign_only[90:410, 90:410] = img_c
    det_miss = detect_charuco_corners(foreign_only, FIXTURE_CHARUCO_PRESETS['fixture_left'])
    assert det_miss['ok'] is False
    assert det_miss['corner_count'] == 0
    assert det_miss['rejected_foreign_marker_ids'] == list(range(10, 18))

    # 同帧出现重复目标 ID 码时，必须 Fail-Closed 拒绝
    dup_canvas = np.full((500, 800), 255, dtype=np.uint8)
    dup_canvas[90:410, 40:360] = img_l
    dup_canvas[90:410, 440:760] = img_l
    det_dup = detect_charuco_corners(dup_canvas, FIXTURE_CHARUCO_PRESETS['fixture_left'])
    assert det_dup['ok'] is False
    assert '重复' in (det_dup['reason'] or '')


def test_generate_boards_cli_pipeline(tmp_path):
    manifest = generate_boards(tmp_path, fixtures=['fixture_left', 'fixture_center'], dpi=300)
    assert (tmp_path / 'manifest.json').is_file()
    assert Path(manifest['fixtures']['fixture_left']['files']['a4_pdf']).is_file()
    assert Path(manifest['combined_a4']['files']['pdf']).is_file()
    assert manifest['combined_a4']['self_check']['fixture_left']['ok'] is True
    assert manifest['combined_a4']['self_check']['fixture_center']['ok'] is True


# ---------------------------------------------------------------------------
# 3. 核心数学验证：10 mm / 5° 手眼大误差下的闭环收敛与无误差位姿传递
# ---------------------------------------------------------------------------

def test_visual_homing_cancels_10mm_5deg_handeye_error():
    """手眼存在 10 mm 平移 + 5° 旋转误差时，Visual Homing 仍精确收敛并完全抵消外参误差。"""
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']

    # 真实手眼外参 & 施加 10 mm / 5° 误差后的估计手眼外参
    T_flange_cam_true = _make_transform([2.0, -3.0, 90.0], [0.035, -0.025, 0.065])
    handeye_err_dir = np.array([1.0, -2.0, 1.5], dtype=np.float64)
    handeye_err_dir /= np.linalg.norm(handeye_err_dir)
    t_err_dir = np.array([0.6, -0.5, 0.6245], dtype=np.float64)
    t_err_dir /= np.linalg.norm(t_err_dir)
    T_handeye_error = _make_transform(handeye_err_dir * 5.0, t_err_dir * 0.010)
    T_flange_cam_est = T_flange_cam_true @ T_handeye_error

    # 验证施加的手眼误差确实达到 10 mm 和 5°
    assert np.linalg.norm(T_handeye_error[:3, 3]) == pytest.approx(0.010, abs=1e-6)
    assert math.degrees(rotation_angle_rad(np.eye(3), T_handeye_error[:3, :3])) == pytest.approx(5.0, abs=1e-6)

    # 建档状态 0：拍照位法兰、真实标定板位姿、装配终点位姿
    T_photo0 = _make_transform([-110.0, 15.0, -45.0], [0.18, 0.14, 0.34])
    T_cam0_board0 = _make_transform([4.0, -5.0, 2.0], [-0.032, -0.032, 0.235])
    T_base_board0 = T_photo0 @ T_flange_cam_true @ T_cam0_board0

    # 装配孔位相对拍照位有约 12 cm 偏置和明显姿态变化
    T_slot0 = T_photo0 @ _make_transform([25.0, -18.0, 35.0], [0.08, -0.06, 0.09])
    T_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)

    # 参考角点 u* 由真实相机在 photo0 处观测
    ref_corners = project_board_corners(T_cam0_board0, spec, K, D)
    ref_pnp = estimate_board_pose(ref_corners, spec, K, D)
    assert ref_pnp['reproj_rms_px'] < 1e-4

    # 台面发生未知 6DoF 刚体移动 M（约 55 mm 平移 + 11° 综合旋转，位于单步门控内）
    M_shift = _make_transform([3.0, -4.0, 10.0], [0.042, -0.031, 0.014])
    T_base_board_new = M_shift @ T_base_board0
    T_slot_gt = M_shift @ T_slot0

    # 从名义拍照位 T_photo0 开始，使用带 10 mm / 5° 误差的 T_flange_cam_est 做闭环归零（严格数学阈值 0.30/0.50 px）
    session = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=ref_pnp['T_cam_board'],
        reference_corners_px=ref_corners,
        T_flange_cam=T_flange_cam_est,
        board_spec=spec,
        gate=HomingGateConfig(mean_error_threshold_px=0.30, max_error_threshold_px=0.50),
    )

    T_curr = T_photo0.copy()
    outcome = None
    for _ in range(15):
        T_cam_curr_board = np.linalg.inv(T_curr @ T_flange_cam_true) @ T_base_board_new
        curr_corners = project_board_corners(T_cam_curr_board, spec, K, D)
        curr_pnp = estimate_board_pose(curr_corners, spec, K, D)
        decision = session.step(T_curr, curr_corners, curr_pnp['T_cam_board'])
        if decision['action'] == 'move':
            T_curr = decision['T_base_flange_next']
        elif decision['action'] == 'hold_verify':
            # 原地静止再采第 2 帧复验
            continue
        else:
            outcome = decision
            break

    assert outcome is not None and outcome['action'] == 'converged', f'未收敛：{outcome}'
    assert outcome['iterations'] <= 6
    assert outcome['mean_corner_error_px'] < 0.30
    assert outcome['max_corner_error_px'] < 0.50

    # 关键验收：尽管手眼有 10 mm / 5° 大误差，传递后的装配终点应精确匹配真值 M @ T_slot0！
    T_slot_new, _ = transfer_slot_pose(T_photo0, outcome['T_base_flange_photo_new'], T_delta)
    pos_err_mm = float(np.linalg.norm(T_slot_new[:3, 3] - T_slot_gt[:3, 3])) * 1000.0
    ori_err_deg = math.degrees(rotation_angle_rad(T_slot_new[:3, :3], T_slot_gt[:3, :3]))
    assert pos_err_mm < 0.15, f'传递终点位置误差过大：{pos_err_mm:.4f} mm'
    assert ori_err_deg < 0.05, f'传递终点姿态误差过大：{ori_err_deg:.4f} deg'


def test_visual_homing_with_subpixel_noise_stays_under_half_mm():
    """叠加 0.08 px 亚像素检测噪声 + 10 mm / 5° 手眼误差（采用 15° 微倾拍照视角 + 5 帧中位数），孔位误差 < 0.5 mm。"""
    rng = np.random.default_rng(42)
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']

    T_flange_cam_true = _make_transform([0.0, 0.0, 90.0], [0.03, -0.02, 0.06])
    T_flange_cam_est = T_flange_cam_true @ _make_transform([3.0, -3.0, 2.65], [0.006, 0.006, 0.0053])
    T_photo0 = _make_transform([-105.0, 12.0, -50.0], [0.16, 0.12, 0.32])
    # 相对标定板法向带约 15° 微倾视角，消除平面 PnP 法向歧义与反光
    T_cam0_board0 = _make_transform([15.0, -7.5, 0.0], [-0.032, -0.032, 0.230])
    T_base_board0 = T_photo0 @ T_flange_cam_true @ T_cam0_board0
    T_slot0 = T_photo0 @ _make_transform([15.0, -10.0, 20.0], [0.06, -0.05, 0.07])
    T_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)

    ref_corners = project_board_corners(T_cam0_board0, spec, K, D)
    ref_pnp = estimate_board_pose(ref_corners, spec, K, D)
    M_shift = _make_transform([1.5, -2.0, 8.0], [0.035, 0.025, -0.008])
    T_base_board_new = M_shift @ T_base_board0
    T_slot_gt = M_shift @ T_slot0

    session = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=ref_pnp['T_cam_board'],
        reference_corners_px=ref_corners,
        T_flange_cam=T_flange_cam_est,
        board_spec=spec,
        gate=HomingGateConfig(mean_error_threshold_px=0.30, max_error_threshold_px=0.50),
    )
    T_curr = T_photo0.copy()
    outcome = None
    for _ in range(15):
        T_cam_curr_board = np.linalg.inv(T_curr @ T_flange_cam_true) @ T_base_board_new
        clean_corners = project_board_corners(T_cam_curr_board, spec, K, D)
        # 静止状态下连续采 5 帧取中位数（~0.16 s），显著抑制单帧 PnP 噪声
        frames = [
            {
                'corners_px': {
                    k: [v[0] + float(rng.normal(0.0, 0.08)), v[1] + float(rng.normal(0.0, 0.08))]
                    for k, v in clean_corners.items()
                }
            }
            for _ in range(5)
        ]
        med_corners = aggregate_reference_corners(frames, board_spec=spec, min_frames=5)['reference_corners_px']
        curr_pnp = estimate_board_pose(med_corners, spec, K, D)
        decision = session.step(T_curr, med_corners, curr_pnp['T_cam_board'])
        if decision['action'] == 'move':
            T_curr = decision['T_base_flange_next']
        elif decision['action'] == 'hold_verify':
            continue
        else:
            outcome = decision
            break

    assert outcome is not None and outcome['action'] == 'converged'
    T_slot_new, _ = transfer_slot_pose(T_photo0, outcome['T_base_flange_photo_new'], T_delta)
    pos_err_mm = float(np.linalg.norm(T_slot_new[:3, 3] - T_slot_gt[:3, 3])) * 1000.0
    assert pos_err_mm < 0.5


# ---------------------------------------------------------------------------
# 4. Fail-Closed 门控、连续帧复验、网格搜寻与多帧聚合测试
# ---------------------------------------------------------------------------

def test_fail_closed_step_translation_and_rotation_limits():
    T_photo0 = np.eye(4)
    T_fc = np.eye(4)
    T_ref = _make_transform([0.0, 0.0, 0.0], [0.0, 0.0, 0.24])

    # 平移步长超限：0.7 * 0.15m = 0.105m > 0.080m
    T_big_trans = _make_transform([0.0, 0.0, 0.0], [0.15, 0.0, 0.24])
    with pytest.raises(HomingGateError, match='平移'):
        compute_damped_flange_step(T_photo0, T_big_trans, T_ref, T_fc, damping=0.7)

    # 旋转步长超限：0.7 * 25° = 17.5° > 15°
    T_big_rot = _make_transform([0.0, 0.0, 25.0], [0.0, 0.0, 0.24])
    with pytest.raises(HomingGateError, match='旋转'):
        compute_damped_flange_step(T_photo0, T_big_rot, T_ref, T_fc, damping=0.7)


def test_fail_closed_corner_count_and_collinearity():
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']
    T_ref = _make_transform([0.0, 0.0, 0.0], [-0.032, -0.032, 0.24])
    ref_corners = project_board_corners(T_ref, spec, K, D)

    # 仅 5 个公共角点（< 6）
    subset5 = {str(i): ref_corners[str(i)] for i in range(5)}
    st5 = corner_reprojection_stats(subset5, ref_corners, min_common_corners=6, board_spec=spec)
    assert st5['ok'] is False

    # 6 个共线像素点（即使数量 >= 6 也必须拒绝）
    collinear_ref = {str(i): [100.0 + i * 20.0, 200.0] for i in range(6)}
    st_col = corner_reprojection_stats(collinear_ref, collinear_ref, min_common_corners=6)
    assert st_col['ok'] is False and st_col['non_collinear'] is False


def test_homing_session_non_decreasing_and_max_iterations_abort():
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']
    T_photo0 = np.eye(4)
    T_fc = np.eye(4)
    T_ref = _make_transform([0.0, 0.0, 0.0], [-0.032, -0.032, 0.24])
    ref_corners = project_board_corners(T_ref, spec, K, D)

    # 场景 A：连续 2 步像素误差不下降 -> 立即 abort
    session_stall = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=T_ref,
        reference_corners_px=ref_corners,
        T_flange_cam=T_fc,
        board_spec=spec,
    )
    T_stuck = _make_transform([0.0, 0.0, 0.0], [-0.022, -0.032, 0.24])
    stuck_corners = project_board_corners(T_stuck, spec, K, D)
    d1 = session_stall.step(T_photo0, stuck_corners, T_stuck)
    d2 = session_stall.step(T_photo0, stuck_corners, T_stuck)
    d3 = session_stall.step(T_photo0, stuck_corners, T_stuck)
    assert d1['action'] == 'move'
    assert d2['action'] == 'move'
    assert d3['action'] == 'abort'
    assert '未下降' in d3['reason']

    # 场景 B：误差缓慢下降但超过 max_iterations=2 -> 立即 abort
    session_max = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=T_ref,
        reference_corners_px=ref_corners,
        T_flange_cam=T_fc,
        board_spec=spec,
        gate=HomingGateConfig(max_iterations=2),
    )
    for shift_x in (0.015, 0.010, 0.005):
        T_s = _make_transform([0.0, 0.0, 0.0], [-0.032 + shift_x, -0.032, 0.24])
        c_s = project_board_corners(T_s, spec, K, D)
        res = session_max.step(T_photo0, c_s, T_s)
    assert res['action'] == 'abort'
    assert '最大迭代步数' in res['reason']


def test_homing_session_requires_two_consecutive_converged_frames():
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']
    T_photo0 = np.eye(4)
    T_ref = _make_transform([0.0, 0.0, 0.0], [-0.032, -0.032, 0.24])
    ref_corners = project_board_corners(T_ref, spec, K, D)

    session = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=T_ref,
        reference_corners_px=ref_corners,
        T_flange_cam=np.eye(4),
        board_spec=spec,
        gate=HomingGateConfig(consecutive_converged_frames=2),
    )
    # 第 1 帧达标 -> hold_verify
    r1 = session.step(T_photo0, ref_corners, T_ref)
    assert r1['action'] == 'hold_verify'

    # 中间突然抖动 -> 重置计数并进入 move
    T_spike = _make_transform([0.0, 0.0, 0.0], [-0.029, -0.032, 0.24])
    spike_corners = project_board_corners(T_spike, spec, K, D)
    r2 = session.step(T_photo0, spike_corners, T_spike)
    assert r2['action'] == 'move'

    # 再次连续两帧达标 -> hold_verify 后 converged
    r3 = session.step(T_photo0, ref_corners, T_ref)
    r4 = session.step(T_photo0, ref_corners, T_ref)
    assert r3['action'] == 'hold_verify'
    assert r4['action'] == 'converged'


def test_search_grid_poses_and_reference_corner_aggregation():
    T_photo0 = _make_transform([10.0, -5.0, 30.0], [0.2, 0.1, 0.3])
    T_fc = _make_transform([0.0, 0.0, 90.0], [0.03, -0.02, 0.06])
    grid = generate_search_grid_poses(T_photo0, step_m=0.060, grid_radius=1, T_flange_cam=T_fc)
    assert len(grid) == 8
    # 前 4 个应为正交四邻域（距离 60 mm），后 4 个为对角（距离 60*sqrt(2) mm）
    dists = [float(np.linalg.norm(item['T_base_flange'][:3, 3] - T_photo0[:3, 3])) for item in grid]
    assert all(d == pytest.approx(0.060, abs=1e-6) for d in dists[:4])
    assert all(d == pytest.approx(0.060 * math.sqrt(2.0), abs=1e-6) for d in dists[4:])

    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']
    T_ref = _make_transform([0.0, 0.0, 0.0], [-0.032, -0.032, 0.24])
    base = project_board_corners(T_ref, spec, K, D)
    rng = np.random.default_rng(7)
    frames = [
        {'corners_px': {k: [v[0] + float(rng.normal(0, 0.05)), v[1] + float(rng.normal(0, 0.05))] for k, v in base.items()}}
        for _ in range(10)
    ]
    agg = aggregate_reference_corners(frames, board_spec=spec)
    assert agg['corner_count'] == 9
    assert agg['max_jitter_px'] < 0.5
    # 抖动过大时必须拒绝
    frames[-1]['corners_px']['0'][0] += 5.0
    with pytest.raises(ValueError, match='抖动'):
        aggregate_reference_corners(frames, board_spec=spec, max_jitter_px=1.0)


def test_smooth_step_clamp_converges_70mm_shift_while_preserving_hard_gate():
    """验证 25 mm / 6° 平滑限幅可平稳收敛 70.5 mm 移台，同时 80 mm / 15° 硬门控依然 Fail-Closed。"""
    K, D = _gemini305_intrinsics()
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']
    T_fc = _make_transform([0.0, 0.0, 90.0], [0.025, -0.020, 0.060])
    T_photo0 = _make_transform([0.0, 0.0, 15.0], [0.22, 0.12, 0.35])
    T_cb0 = _make_transform([8.0, -5.0, 0.0], [-0.032, -0.032, 0.24])
    T_base_board0 = T_photo0 @ T_fc @ T_cb0
    ref_corners = project_board_corners(T_cb0, spec, K, D)
    ref_pnp = estimate_board_pose(ref_corners, spec, K, D)

    # 1) 70.5 mm + 2.0° 移台：未限幅时首步阻尼 49.4 mm (< 80 mm 硬门控)，限幅后每步 <= 25 mm 并平滑收敛
    M_70 = _make_transform([0.5, -0.5, 2.0], [0.040, -0.058, 0.005])
    T_base_board_70 = M_70 @ T_base_board0
    gate = HomingGateConfig(
        damping=0.7,
        mean_error_threshold_px=0.50,
        max_error_threshold_px=0.80,
        max_step_translation_m=0.080,
        max_step_rotation_deg=15.0,
        step_clamp_translation_m=0.025,
        step_clamp_rotation_deg=6.0,
        max_iterations=12,
    )
    session = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=ref_pnp['T_cam_board'],
        reference_corners_px=ref_corners,
        T_flange_cam=T_fc,
        board_spec=spec,
        gate=gate,
    )
    T_curr = T_photo0.copy()
    clamped_steps = 0
    max_step_seen_mm = 0.0
    final_res = None
    for _ in range(16):
        T_cb = np.linalg.inv(T_curr @ T_fc) @ T_base_board_70
        corners = project_board_corners(T_cb, spec, K, D)
        pnp = estimate_board_pose(corners, spec, K, D)
        res = session.step(T_curr, corners, pnp['T_cam_board'])
        if res['action'] == 'move':
            assert res['step_translation_m'] <= 0.025 + 1e-6
            assert res['step_rotation_deg'] <= 6.0 + 1e-4
            max_step_seen_mm = max(max_step_seen_mm, res['step_translation_m'] * 1000.0)
            if res['step_clamped']:
                clamped_steps += 1
            T_curr = res['T_base_flange_next']
        elif res['action'] == 'hold_verify':
            continue
        else:
            final_res = res
            break

    assert final_res is not None and final_res['action'] == 'converged'
    assert clamped_steps >= 2
    assert max_step_seen_mm <= 25.001
    assert final_res['iterations'] <= 8

    # 2) 160 mm 异常大跳变（0.7 * 160 = 112 mm > 80 mm）：即使启用 25 mm 平滑限幅也必须先触发硬门控中止
    T_cb_far = np.linalg.inv(T_photo0 @ T_fc) @ (_make_transform([0.0, 0.0, 0.0], [0.160, 0.0, 0.0]) @ T_base_board0)
    with pytest.raises(HomingGateError, match='单步归零平移'):
        compute_damped_flange_step(
            T_photo0,
            T_cb_far,
            ref_pnp['T_cam_board'],
            T_fc,
            damping=0.7,
            max_step_translation_m=0.080,
            max_step_rotation_deg=15.0,
            step_clamp_translation_m=0.025,
            step_clamp_rotation_deg=6.0,
        )


def test_validate_cartesian_geodesic_motion_accepts_line_and_rejects_detours():
    from arm.assembly_fixture import validate_cartesian_geodesic_motion

    T0 = _make_transform([-100.0, 12.0, -45.0], [0.30, 0.20, 0.45])
    T1 = _make_transform([-97.0, 14.0, -41.0], [0.32, 0.18, 0.46])
    omega = so3_log(T0[:3, :3].T @ T1[:3, :3])
    dp = T1[:3, 3] - T0[:3, 3]

    good = []
    for alpha in np.linspace(0.0, 1.0, 11):
        Ti = np.eye(4, dtype=np.float64)
        Ti[:3, :3] = T0[:3, :3] @ so3_exp(alpha * omega)
        Ti[:3, 3] = T0[:3, 3] + alpha * dp
        good.append(Ti)

    res = validate_cartesian_geodesic_motion(good, T0, T1, label='归零测试')
    assert res['max_lateral_error_m'] < 1e-9
    assert res['max_orientation_error_deg'] < 1e-4
    assert res['fk_samples'] == 11

    # 中途横向偏移 5 mm 必须拒绝
    bad_lat = [m.copy() for m in good]
    bad_lat[5][:3, 3] += np.array([0.0, 0.0, 0.005])
    with pytest.raises(ValueError, match='直线与测地姿态插值'):
        validate_cartesian_geodesic_motion(bad_lat, T0, T1, label='归零测试')

    # 中途姿态偏离测地线 3° 必须拒绝
    bad_ori = [m.copy() for m in good]
    bad_ori[5][:3, :3] = bad_ori[5][:3, :3] @ so3_exp([math.radians(3.0), 0.0, 0.0])
    with pytest.raises(ValueError, match='直线与测地姿态插值'):
        validate_cartesian_geodesic_motion(bad_ori, T0, T1, label='归零测试')

    # 终点误差超限必须拒绝
    bad_end = [m.copy() for m in good]
    bad_end[-1][:3, 3] += np.array([0.003, 0.0, 0.0])
    with pytest.raises(ValueError, match='终点偏差过大'):
        validate_cartesian_geodesic_motion(bad_end, T0, T1, label='归零测试')
