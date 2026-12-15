"""原始RGB射线、支撑平面与法兰工具变换；此模块不访问机械臂。"""

import cv2
import numpy as np


def fk(mdh, joints, *, frames=False):
    """按已核实的SDK名义MDH计算几何；结果不代表实测位姿。"""
    table, joints = np.asarray(mdh, float), np.asarray(joints, float)
    if table.shape != (6, 4) or joints.shape != (6,) or not np.isfinite(table).all() or not np.isfinite(joints).all():
        raise ValueError('需要SDK六轴MDH和有限关节弧度')
    total, chain = np.eye(4), []
    for (d, a, alpha, offset), angle in zip(table, joints):
        ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(angle+offset), np.sin(angle+offset)
        link = np.array([[ct, -st, 0, a], [ca*st, ca*ct, -sa, -sa*d],
                         [sa*st, sa*ct, ca, ca*d], [0, 0, 0, 1]])
        total = total @ link
        chain.append(total.copy())
    return chain if frames else total


def rigid_transform(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-9)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-6):
        raise ValueError('需要米制、右手系4×4刚体变换')
    return t.copy()


def flange_transform(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError('法兰反馈须为[x,y,z,roll,pitch,yaw]，单位m/rad')
    x, y, z = p[3:]
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rz @ ry @ rx, p[:3]
    return t


def board_plane(image, k, d, board, max_reprojection_px=1.0):
    """法向统一朝相机，避免棋盘角点顺序翻转改变线材高度的正方向。"""
    size = tuple(board['inner_corners'])
    points = np.zeros((size[0] * size[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:size[0], 0:size[1]].T.reshape(-1, 2) * board['square_size_m']
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, size)
    detector = 'classic_subpixel'
    if found:
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
    else:
        # 项目隔离环境OpenCV 4.10对倾斜棋盘可能漏检；SB仍须完整40角点和相同RMS门槛。
        found, corners = cv2.findChessboardCornersSB(gray, size,
                                                     cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        detector = 'sector_based'
    if not found:
        raise ValueError('当前原图未完整看到棋盘；平面模式需要棋盘与线材同时可见')
    ok, rvec, tvec = cv2.solvePnP(points, corners, k, d)
    if not ok:
        raise ValueError('棋盘PnP失败')
    rotation = cv2.Rodrigues(rvec)[0]
    xyz = points @ rotation.T + tvec.reshape(3)
    if np.any(xyz[:, 2] <= 0):
        raise ValueError('棋盘PnP落在相机后方')
    projected = cv2.projectPoints(points, rvec, tvec, k, d)[0]
    rms = float(np.sqrt(np.mean(np.sum((projected-corners)**2, axis=2))))
    if not np.isfinite(rms) or rms > max_reprojection_px:
        raise ValueError(f'棋盘重投影RMS过大：{rms:.3f}px')
    normal = rotation[:, 2]
    origin = tvec.reshape(3)
    if normal @ origin > 0:
        normal = -normal
    return {'normal_camera': normal.tolist(), 'origin_camera_m': origin.tolist(),
            'reprojection_rms_px': rms, 'corner_count': len(corners), 'detector': detector,
            'source': 'current_raw_rgb_chessboard_pnp', 'depth_used': False}


def pixels_on_plane(pixels, k, d, plane, height_m=0.0):
    uv = np.asarray(pixels, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not np.isfinite(uv).all():
        raise ValueError('路径必须为有限Nx2原图像素')
    height_m = float(height_m)
    if not np.isfinite(height_m):
        raise ValueError('相对棋盘平面的有符号高度必须为有限米数')
    rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, d).reshape(-1, 2)
    rays = np.c_[rays, np.ones(len(rays))]
    n = np.asarray(plane['normal_camera'], dtype=float)
    origin = np.asarray(plane['origin_camera_m'], dtype=float)
    if (n.shape != (3,) or origin.shape != (3,) or not np.isfinite(n).all()
            or not np.isfinite(origin).all() or abs(np.linalg.norm(n)-1) > 1e-6):
        raise ValueError('支撑平面需要单位法向与有限原点')
    denominator = rays @ n
    if np.any(np.abs(denominator) < 1e-6):
        raise ValueError('射线与平面近似平行')
    scale = (origin @ n + height_m) / denominator
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('射线平面交点位于相机后方或无效')
    return rays * scale[:, None]


def pixels_with_aligned_depth(pixels, k, d, depth_z_m):
    """用对齐深度（相机系 Z，米）结合原始 Brown 畸变内参反投影到相机三维系。"""
    uv = np.asarray(pixels, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not np.isfinite(uv).all():
        raise ValueError('路径必须为有限Nx2原图像素')
    z = np.asarray(depth_z_m, dtype=float)
    if z.shape != (len(uv),) or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError('对齐深度值必须为与像素一一对应的正有限米数')
    rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), np.asarray(k, float), np.asarray(d, float)).reshape(-1, 2)
    return np.c_[rays[:, 0] * z, rays[:, 1] * z, z]


def fit_depth_support_plane(depth_m, k, d, *, exclude_mask=None, focus_xyxy=None,
                            roi_mask=None, fg_points_camera_m=None, fg_height_range_m=None,
                            min_depth_m=0.07, max_depth_m=1.50,
                            inlier_threshold_m=0.004, min_inliers=300):
    """从对齐深度图确定性拟合局部支撑平面；排除前景掩码并保证法向朝向相机。"""
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2:
        raise ValueError('对齐深度图必须为二维矩阵')
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth >= float(min_depth_m)) & (depth <= float(max_depth_m))
    if exclude_mask is not None:
        mask = np.asarray(exclude_mask, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError('exclude_mask尺寸与深度图不一致')
        dilated = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        valid = valid & ~dilated
    if roi_mask is not None:
        rmask = np.asarray(roi_mask, dtype=bool)
        if rmask.shape != depth.shape:
            raise ValueError('roi_mask尺寸与深度图不一致')
        valid = valid & rmask
    elif focus_xyxy is not None:
        box = np.asarray(focus_xyxy, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError('focus_xyxy必须为4个有限数值')
        x1 = max(0, int(np.floor(box[0])) - 120)
        y1 = max(0, int(np.floor(box[1])) - 120)
        x2 = min(w, int(np.ceil(box[2])) + 120)
        y2 = min(h, int(np.ceil(box[3])) + 120)
        if x2 > x1 and y2 > y1:
            local = np.zeros_like(valid)
            local[y1:y2, x1:x2] = valid[y1:y2, x1:x2]
            if int(local.sum()) >= max(int(min_inliers) * 2, 800):
                valid = local
    ys, xs = np.nonzero(valid)
    if len(xs) < int(min_inliers):
        raise ValueError('对齐深度有效背景点不足，无法拟合局部支撑平面')
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 4096), dtype=int)
    uv = np.column_stack([xs[idx], ys[idx]]).astype(float)
    pts = pixels_with_aligned_depth(uv, k, d, depth[ys[idx], xs[idx]])

    fg_pts = None
    fg_lo = fg_hi = None
    if fg_points_camera_m is not None and fg_height_range_m is not None:
        arr = np.asarray(fg_points_camera_m, dtype=float).reshape(-1, 3)
        if len(arr) > 0 and np.isfinite(arr).all():
            fg_lo, fg_hi = float(fg_height_range_m[0]), float(fg_height_range_m[1])
            if np.isfinite(fg_lo) and np.isfinite(fg_hi) and fg_lo <= fg_hi:
                fg_pts = arr

    m = len(pts)
    s1 = max(1, m // 7)
    s2 = max(2, m // 3)
    if s2 % m == 0:
        s2 = 2
    if s1 == s2:
        s2 = (s1 + 1) % m
    best_count = -1
    best_err_sum = float('inf')
    best_normal = None
    best_origin = None
    best_fg_count = -1
    best_fg_err_sum = float('inf')
    best_fg_normal = None
    best_fg_origin = None
    for t in range(256):
        i0 = (t * 97) % m
        i1 = (i0 + s1 + (t * 17)) % m
        i2 = (i0 + s2 + (t * 31)) % m
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        n = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        if float(n @ pts[i0]) > 0:
            n = -n
        dist = np.abs((pts - pts[i0]) @ n)
        mask_in = dist <= float(inlier_threshold_m)
        cnt = int(mask_in.sum())
        err_sum = float(dist[mask_in].sum()) if cnt > 0 else float('inf')
        if cnt > best_count or (cnt == best_count and err_sum < best_err_sum):
            best_count = cnt
            best_err_sum = err_sum
            best_normal = n
            best_origin = pts[i0]
        if fg_pts is not None and cnt >= int(min_inliers):
            h_fg = float(np.median((fg_pts - pts[i0]) @ n))
            if fg_lo <= h_fg <= fg_hi:
                if cnt > best_fg_count or (cnt == best_fg_count and err_sum < best_fg_err_sum):
                    best_fg_count = cnt
                    best_fg_err_sum = err_sum
                    best_fg_normal = n
                    best_fg_origin = pts[i0]

    fg_constraint_used = False
    if (fg_pts is not None and best_fg_normal is not None
            and best_fg_count >= int(min_inliers)
            and best_fg_count >= int(0.25 * max(best_count, 1))):
        normal = best_fg_normal
        origin = best_fg_origin
        fg_constraint_used = True
    elif best_normal is not None and best_count >= int(min_inliers):
        normal = best_normal
        origin = best_origin
    else:
        raise ValueError('对齐深度无法拟合稳定的局部支撑平面')

    for _ in range(2):
        inlier_mask = np.abs((pts - origin) @ normal) <= float(inlier_threshold_m)
        if int(inlier_mask.sum()) < int(min_inliers):
            raise ValueError('对齐深度无法拟合稳定的局部支撑平面')
        inliers = pts[inlier_mask]
        origin = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - origin, full_matrices=False)
        normal = vt[-1]
        normal /= np.linalg.norm(normal)

    inlier_mask = np.abs((pts - origin) @ normal) <= float(inlier_threshold_m)
    inlier_count = int(inlier_mask.sum())
    if inlier_count < int(min_inliers):
        raise ValueError('对齐深度无法拟合稳定的局部支撑平面')
    inliers = pts[inlier_mask]
    origin = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - origin, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    if float(normal @ origin) > 0:
        normal = -normal
    rms = float(np.sqrt(np.mean(((inliers - origin) @ normal) ** 2)))
    if not np.isfinite(rms) or rms > 0.006:
        raise ValueError('对齐深度无法拟合稳定的局部支撑平面')
    out = {
        'normal_camera': normal.tolist(),
        'origin_camera_m': origin.tolist(),
        'inlier_count': int(inlier_count),
        'sample_count': int(m),
        'inlier_rms_m': float(rms),
        'inlier_threshold_m': float(inlier_threshold_m),
        'source': 'sdk_sw_aligned_depth_local_plane',
        'depth_used': True,
    }
    if fg_pts is not None:
        out['fg_constraint_used'] = bool(fg_constraint_used)
        out['fg_height_over_plane_m'] = float(np.median((fg_pts - origin) @ normal))
    return out


DEFAULT_PLANE_FUSED_STRATEGY = {
    'mode': 'plane_fused_height',
    'nominal_height_mm': 27.0,
    'height_min_mm': 19.0,
    'height_max_mm': 35.0,
    'wire_height_weight': 0.5,
    'fallback_to_nominal': True,
    'plane_band_along_min_mm': 8.0,
    'plane_band_along_max_mm': 36.0,
    'plane_band_lateral_mm': 120.0,
    'plane_band_fallback_along_px': [20.0, 110.0],
    'plane_band_fallback_lateral_px': 240.0,
    'plane_bracket_clearance_m': 0.012,
    'plane_max_below_wire_m': 0.065,
    'wire_height_along_min_mm': 6.0,
    'wire_height_along_max_mm': 36.0,
}


def normalize_depth_strategy(cfg_or_dict):
    """解析并校验深度定位策略配置；未配置时保持历史 wire_depth_direct 行为。"""
    raw = None
    if cfg_or_dict is None:
        raw = None
    elif hasattr(cfg_or_dict, 'get_path'):
        raw = cfg_or_dict.get_path('wire.grasp_policy.depth_strategy', None)
    elif isinstance(cfg_or_dict, dict):
        if 'mode' in cfg_or_dict:
            raw = cfg_or_dict
        elif isinstance(cfg_or_dict.get('wire'), dict):
            raw = (cfg_or_dict.get('wire') or {}).get('grasp_policy', {}).get('depth_strategy')
    if not raw:
        return {'mode': 'wire_depth_direct'}
    if not isinstance(raw, dict):
        raise ValueError('depth_strategy必须为字典配置')
    mode = str(raw.get('mode', 'wire_depth_direct'))
    if mode == 'wire_depth_direct':
        return {'mode': 'wire_depth_direct'}
    if mode != 'plane_fused_height':
        raise ValueError(f'不支持的深度定位策略模式：{mode}')
    cfg = dict(DEFAULT_PLANE_FUSED_STRATEGY)
    cfg.update(raw)
    nominal_mm = float(cfg['nominal_height_mm'])
    h_min_mm = float(cfg['height_min_mm'])
    h_max_mm = float(cfg['height_max_mm'])
    weight = float(cfg['wire_height_weight'])
    along_min_mm = float(cfg['plane_band_along_min_mm'])
    along_max_mm = float(cfg['plane_band_along_max_mm'])
    lateral_mm = float(cfg['plane_band_lateral_mm'])
    fb_along = [float(v) for v in cfg['plane_band_fallback_along_px']]
    fb_lat = float(cfg['plane_band_fallback_lateral_px'])
    bracket_clr_m = float(cfg['plane_bracket_clearance_m'])
    max_below_m = float(cfg['plane_max_below_wire_m'])
    wh_min_mm = float(cfg['wire_height_along_min_mm'])
    wh_max_mm = float(cfg['wire_height_along_max_mm'])
    if (not all(np.isfinite(v) for v in (
            nominal_mm, h_min_mm, h_max_mm, weight, along_min_mm, along_max_mm,
            lateral_mm, fb_lat, bracket_clr_m, max_below_m, wh_min_mm, wh_max_mm))
            or len(fb_along) != 2 or not all(np.isfinite(v) for v in fb_along)):
        raise ValueError('depth_strategy包含非有限数值')
    if not (0.0 <= h_min_mm <= nominal_mm <= h_max_mm <= 150.0):
        raise ValueError('高度参数须满足 0 <= height_min_mm <= nominal_height_mm <= height_max_mm <= 150')
    if not (0.0 <= weight <= 1.0):
        raise ValueError('wire_height_weight必须在[0, 1]范围内')
    if not (0.0 <= along_min_mm < along_max_mm <= 200.0) or not (10.0 <= lateral_mm <= 500.0):
        raise ValueError('银白板定向带状采样尺寸无效')
    if not (0.0 <= fb_along[0] < fb_along[1] <= 1000.0) or not (10.0 <= fb_lat <= 1000.0):
        raise ValueError('银白板像素回退采样带尺寸无效')
    if not (0.0 <= bracket_clr_m < max_below_m <= 0.30):
        raise ValueError('前景与银白板深度分层阈值无效')
    if not (0.0 <= wh_min_mm < wh_max_mm <= 200.0):
        raise ValueError('线束高度采样走廊参数无效')
    return {
        'mode': 'plane_fused_height',
        'nominal_height_mm': nominal_mm,
        'height_min_mm': h_min_mm,
        'height_max_mm': h_max_mm,
        'wire_height_weight': weight,
        'fallback_to_nominal': bool(cfg['fallback_to_nominal']),
        'plane_band_along_min_mm': along_min_mm,
        'plane_band_along_max_mm': along_max_mm,
        'plane_band_lateral_mm': lateral_mm,
        'plane_band_fallback_along_px': fb_along,
        'plane_band_fallback_lateral_px': fb_lat,
        'plane_bracket_clearance_m': bracket_clr_m,
        'plane_max_below_wire_m': max_below_m,
        'wire_height_along_min_mm': wh_min_mm,
        'wire_height_along_max_mm': wh_max_mm,
    }


def _candidate_2d_frame(candidate, boundary_xy=None):
    """提取交界锚点及沿线/横向二维单位方向（用于定向银白板采样带）。"""
    path = np.asarray(candidate.get('inward_path_xy', []), dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
        return None
    if boundary_xy is not None:
        b_pt = np.asarray(boundary_xy, dtype=float)
        if b_pt.shape != (2,) or not np.isfinite(b_pt).all():
            return None
        b_idx = int(np.linalg.norm(path - b_pt, axis=1).argmin())
    else:
        b_idx = 0
    anchor = path[b_idx]
    tail = path[b_idx:]
    if len(tail) < 2:
        return None
    seg_lens = np.linalg.norm(np.diff(tail, axis=0), axis=1)
    cum = np.r_[0.0, seg_lens.cumsum()]
    end_rel = min(int(np.searchsorted(cum, 40.0, side='left')), len(tail) - 1)
    vec = tail[end_rel] - anchor
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        vec = tail[-1] - anchor
        norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        tang = candidate.get('tangent_xy')
        if tang is None:
            return None
        vec = np.asarray(tang, dtype=float)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
    t2 = vec / norm
    u2 = np.array([-t2[1], t2[0]], dtype=float)
    return anchor, b_idx, t2, u2


def _estimate_candidate_fg_point(depth, k, d, candidate, b_idx, *,
                                 owner_mask=None, terminal_mask=None,
                                 min_depth_m=0.07, max_depth_m=1.50):
    """在交界近端线身/端子处估计一个稳健前景三维点，用于抗支架/抗断层平面分层。"""
    h, w = depth.shape
    path = np.asarray(candidate.get('inward_path_xy', []), dtype=float)
    tail = path[b_idx:]
    seg_lens = np.linalg.norm(np.diff(tail, axis=0), axis=1) if len(tail) >= 2 else np.array([], float)
    cum = np.r_[0.0, seg_lens.cumsum()]
    near_end = min(int(np.searchsorted(cum, 100.0, side='left')) + 1, len(tail))
    sample_mask = np.zeros((h, w), dtype=bool)
    for pt in tail[:near_end]:
        ci, ri = int(round(pt[0])), int(round(pt[1]))
        if 0 <= ci < w and 0 <= ri < h:
            sample_mask[max(0, ri - 2):min(h, ri + 3), max(0, ci - 2):min(w, ci + 3)] = True
    if owner_mask is not None:
        om = np.asarray(owner_mask, dtype=bool)
        if om.shape == (h, w):
            sample_mask &= om
    if terminal_mask is not None:
        tm = np.asarray(terminal_mask, dtype=bool)
        if tm.shape == (h, w):
            sample_mask |= tm
    valid = sample_mask & np.isfinite(depth) & (depth >= float(min_depth_m)) & (depth <= float(max_depth_m))
    ys, xs = np.nonzero(valid)
    if len(xs) < 10:
        return None, None
    z_vals = depth[ys, xs]
    q15 = float(np.percentile(z_vals, 15.0))
    keep = (z_vals >= q15 - 0.005) & (z_vals <= q15 + 0.012)
    if int(keep.sum()) < 6:
        return None, None
    ys_k, xs_k, zs_k = ys[keep], xs[keep], z_vals[keep]
    if len(xs_k) > 256:
        sel = np.linspace(0, len(xs_k) - 1, 256, dtype=int)
        ys_k, xs_k, zs_k = ys_k[sel], xs_k[sel], zs_k[sel]
    uv = np.column_stack([xs_k, ys_k]).astype(float)
    pts3 = pixels_with_aligned_depth(uv, k, d, zs_k)
    fg_pt = np.median(pts3, axis=0)
    return fg_pt, float(np.median(zs_k))


def fit_tilted_plate_support_plane(depth_m, k, d, candidates, boundaries=None, *,
                                   exclude_mask=None, owner_masks=None, terminal_masks=None,
                                   strategy=None, min_depth_m=0.07, max_depth_m=1.50,
                                   inlier_threshold_m=0.004, min_inliers=300):
    """在两支架之间的定向银白板采样带内在线拟合倾斜安装台平面，避开白色支架与下方断层。"""
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2:
        raise ValueError('对齐深度图必须为二维矩阵')
    h, w = depth.shape
    strat = normalize_depth_strategy(strategy)
    if strat['mode'] != 'plane_fused_height':
        strat = normalize_depth_strategy({'mode': 'plane_fused_height'})
    boundaries = boundaries or {}
    owner_masks = owner_masks or {}
    terminal_masks = terminal_masks or {}

    selected = [
        c for c in candidates
        if c.get('id') in boundaries and len(c.get('inward_path_xy', [])) >= 2
    ]
    if not selected:
        selected = [c for c in candidates if len(c.get('inward_path_xy', [])) >= 2]
    selected = sorted(selected, key=lambda c: str(c.get('id', '')))
    if not selected:
        raise ValueError('缺少有效线材候选，无法构建倾斜安装板采样带')

    k_arr = np.asarray(k, dtype=float)
    f_px = 0.5 * (float(k_arr[0, 0]) + float(k_arr[1, 1]))
    nominal_m = strat['nominal_height_mm'] * 0.001
    along_min_m = strat['plane_band_along_min_mm'] * 0.001
    along_max_m = strat['plane_band_along_max_mm'] * 0.001
    lateral_m = strat['plane_band_lateral_mm'] * 0.001
    fb_a0, fb_a1 = strat['plane_band_fallback_along_px']
    fb_lat = strat['plane_band_fallback_lateral_px']

    dilated_excl = np.zeros((h, w), dtype=bool)
    if exclude_mask is not None:
        em = np.asarray(exclude_mask, dtype=bool)
        if em.shape != (h, w):
            raise ValueError('exclude_mask尺寸与深度图不一致')
        dilated_excl = cv2.dilate(em.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    fg_points = []
    band_polygons = []
    scale_sources = []

    for cand in selected:
        cid = cand.get('id')
        frame = _candidate_2d_frame(cand, boundaries.get(cid))
        if frame is None:
            continue
        anchor, b_idx, t2, u2 = frame
        om = owner_masks.get(cand.get('instance_id'))
        ev = cand.get('terminal_model_evidence') or []
        tm = terminal_masks.get(ev[0].get('id')) if ev else None
        fg_pt, z_fg = _estimate_candidate_fg_point(
            depth, k, d, cand, b_idx,
            owner_mask=om, terminal_mask=tm,
            min_depth_m=min_depth_m, max_depth_m=max_depth_m,
        )
        if fg_pt is not None:
            fg_points.append(fg_pt)

        if z_fg is not None and np.isfinite(z_fg) and z_fg > 0:
            z_plate_est = z_fg + nominal_m
            px_per_m = f_px / z_plate_est
            a0 = float(np.clip(along_min_m * px_per_m, 4.0, 0.8 * max(h, w)))
            a1 = float(np.clip(along_max_m * px_per_m, a0 + 12.0, 0.9 * max(h, w)))
            lat = float(np.clip(lateral_m * px_per_m, 40.0, max(h, w)))
            scale_sources.append('fg_depth')
        else:
            fb_corners = np.array([
                anchor + fb_a0 * t2 - fb_lat * u2,
                anchor + fb_a1 * t2 - fb_lat * u2,
                anchor + fb_a1 * t2 + fb_lat * u2,
                anchor + fb_a0 * t2 + fb_lat * u2,
            ], dtype=float)
            fb_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(fb_mask, np.rint(fb_corners).astype(np.int32), 1)
            fb_valid = (fb_mask > 0) & ~dilated_excl & np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
            fb_zs = depth[fb_valid]
            if fb_zs.size >= 100:
                z_plate_est = float(np.percentile(fb_zs, 30.0))
                px_per_m = f_px / z_plate_est
                a0 = float(np.clip(along_min_m * px_per_m, 4.0, 0.8 * max(h, w)))
                a1 = float(np.clip(along_max_m * px_per_m, a0 + 12.0, 0.9 * max(h, w)))
                lat = float(np.clip(lateral_m * px_per_m, 40.0, max(h, w)))
                scale_sources.append('band_near_percentile')
            else:
                a0, a1, lat = fb_a0, fb_a1, fb_lat
                scale_sources.append('pixel_fallback')

        corners = np.array([
            anchor + a0 * t2 - lat * u2,
            anchor + a1 * t2 - lat * u2,
            anchor + a1 * t2 + lat * u2,
            anchor + a0 * t2 + lat * u2,
        ], dtype=float)
        cv2.fillConvexPoly(roi_mask, np.rint(corners).astype(np.int32), 1)
        band_polygons.append({
            'candidate_id': cid,
            'corners_xy': corners.tolist(),
            'along_px': [a0, a1],
            'lateral_px': lat,
        })

    if not band_polygons:
        raise ValueError('无法构建倾斜安装板定向采样带')

    plane = fit_depth_support_plane(
        depth, k, d,
        exclude_mask=exclude_mask,
        roi_mask=(roi_mask > 0),
        fg_points_camera_m=fg_points if fg_points else None,
        fg_height_range_m=(strat['plane_bracket_clearance_m'], strat['plane_max_below_wire_m']),
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        inlier_threshold_m=inlier_threshold_m,
        min_inliers=min_inliers,
    )
    plane['source'] = 'sdk_sw_aligned_depth_tilted_plate_band'
    plane['roi_band_polygons'] = band_polygons
    plane['roi_scale_sources'] = scale_sources
    plane['roi_pixel_count'] = int((roi_mask > 0).sum())
    return plane


def measure_wire_height_over_plane(inward_path_xy, depth_m, k, d, plane, *,
                                   owner_mask=None, boundary_xy=None,
                                   nominal_height_m=0.027, along_min_m=0.006, along_max_m=0.036,
                                   height_min_m=0.019, height_max_m=0.035,
                                   min_valid_samples=8, min_depth_m=0.07, max_depth_m=1.50):
    """在两支架之间的夹持走廊内读取线束相对当前倾斜平面的法向高度。"""
    uv = np.asarray(inward_path_xy, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) < 2 or not np.isfinite(uv).all():
        raise ValueError('路径必须为至少两点的有限Nx2像素')
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2:
        raise ValueError('对齐深度图必须为二维矩阵')
    h, w = depth.shape
    mask_arr = None
    if owner_mask is not None:
        mask_arr = np.asarray(owner_mask, dtype=bool)
        if mask_arr.shape != depth.shape:
            raise ValueError('owner_mask尺寸与深度图不一致')
    normal = np.asarray(plane['normal_camera'], dtype=float)
    origin = np.asarray(plane['origin_camera_m'], dtype=float)
    if normal.shape != (3,) or origin.shape != (3,) or abs(np.linalg.norm(normal) - 1.0) > 1e-6:
        raise ValueError('支撑平面参数无效')

    b_idx = 0
    if boundary_xy is not None:
        b_pt = np.asarray(boundary_xy, dtype=float)
        if b_pt.shape != (2,) or not np.isfinite(b_pt).all():
            raise ValueError('交界位置必须是有限原图像素坐标')
        b_idx = int(np.linalg.norm(uv - b_pt, axis=1).argmin())

    xyz_nom = pixels_on_plane(uv, k, d, plane, float(nominal_height_m))
    tail_nom = xyz_nom[b_idx:]
    seg_m = np.linalg.norm(np.diff(tail_nom, axis=0), axis=1) if len(tail_nom) >= 2 else np.array([], float)
    cum_m = np.r_[0.0, seg_m.cumsum()]
    corridor_rel = np.flatnonzero((cum_m >= float(along_min_m)) & (cum_m <= float(along_max_m)))
    if len(corridor_rel) == 0:
        corridor_rel = np.flatnonzero(cum_m <= float(along_max_m))
    corridor_idx = b_idx + corridor_rel

    rays2 = cv2.undistortPoints(uv.reshape(-1, 1, 2), np.asarray(k, float), np.asarray(d, float)).reshape(-1, 2)
    rays3 = np.c_[rays2, np.ones(len(rays2))]

    min_d, max_d = float(min_depth_m), float(max_depth_m)
    # 高于银白板但滤除背景渗透（底板处 h≈0）和异常前飘飞点
    bleed_floor_m = max(0.008, float(height_min_m) - 0.010)
    ceiling_m = float(height_max_m) + 0.025
    measured_heights = []
    bleed_rejected = 0
    outlier_rejected = 0

    for i in corridor_idx:
        ci, ri = int(round(uv[i, 0])), int(round(uv[i, 1]))
        if not (0 <= ci < w and 0 <= ri < h):
            continue
        x0, x1 = max(0, ci - 2), min(w, ci + 3)
        y0, y1 = max(0, ri - 2), min(h, ri + 3)
        patch = depth[y0:y1, x0:x1]
        valid_patch = np.isfinite(patch) & (patch >= min_d) & (patch <= max_d)
        if mask_arr is not None:
            vals = patch[valid_patch & mask_arr[y0:y1, x0:x1]]
            if vals.size == 0:
                cx0, cx1 = max(0, ci - 1), min(w, ci + 2)
                cy0, cy1 = max(0, ri - 1), min(h, ri + 2)
                p3 = depth[cy0:cy1, cx0:cx1]
                vals = p3[np.isfinite(p3) & (p3 >= min_d) & (p3 <= max_d)]
        else:
            vals = patch[valid_patch]
        if vals.size == 0:
            continue
        # 将当前像素邻域深度沿射线转换为相对倾斜平面的法向高度 h = (ray * z - origin) @ normal
        r_dot_n = float(rays3[i] @ normal)
        o_dot_n = float(origin @ normal)
        h_patch = r_dot_n * vals - o_dot_n
        if float(h_patch.max() - h_patch.min()) > 0.006:
            fg_cut = float(np.percentile(h_patch, 65.0)) - 0.004
            fg_h = h_patch[h_patch >= fg_cut]
            if fg_h.size > 0:
                h_patch = fg_h
        h_med = float(np.median(h_patch))
        if h_med < bleed_floor_m:
            bleed_rejected += 1
            continue
        if h_med > ceiling_m:
            outlier_rejected += 1
            continue
        measured_heights.append(h_med)

    corridor_total = int(len(corridor_idx))
    valid_count = int(len(measured_heights))
    req_samples = min(int(min_valid_samples), max(3, corridor_total // 2)) if corridor_total > 0 else int(min_valid_samples)
    if valid_count < req_samples:
        return None, {
            'corridor_samples': corridor_total,
            'valid_samples': valid_count,
            'required_samples': int(req_samples),
            'plane_bleed_rejected': int(bleed_rejected),
            'outlier_rejected': int(outlier_rejected),
            'measured_height_m': None,
            'measured_iqr_m': None,
            'wire_depth_usable': False,
            'fallback_reason': 'insufficient_valid_wire_samples',
        }
    arr = np.asarray(measured_heights, dtype=float)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    if iqr > 0.012:
        return None, {
            'corridor_samples': corridor_total,
            'valid_samples': valid_count,
            'required_samples': int(req_samples),
            'plane_bleed_rejected': int(bleed_rejected),
            'outlier_rejected': int(outlier_rejected),
            'measured_height_m': float(med),
            'measured_iqr_m': iqr,
            'wire_depth_usable': False,
            'fallback_reason': 'wire_height_iqr_too_large',
        }
    return float(med), {
        'corridor_samples': corridor_total,
        'valid_samples': valid_count,
        'required_samples': int(req_samples),
        'plane_bleed_rejected': int(bleed_rejected),
        'outlier_rejected': int(outlier_rejected),
        'measured_height_m': float(med),
        'measured_iqr_m': iqr,
        'measured_min_m': float(arr.min()),
        'measured_max_m': float(arr.max()),
        'wire_depth_usable': True,
        'fallback_reason': None,
    }


def fuse_wire_height_over_plane(measured_height_m, *, nominal_height_m=0.027,
                                height_min_m=0.019, height_max_m=0.035,
                                wire_height_weight=0.5, fallback_to_nominal=True):
    """将线束实测高度与银白板标称高度按权重融合并做安全限幅。"""
    nom = float(nominal_height_m)
    h_lo, h_hi = float(height_min_m), float(height_max_m)
    alpha = float(wire_height_weight)
    if not (np.isfinite(nom) and np.isfinite(h_lo) and np.isfinite(h_hi) and np.isfinite(alpha)):
        raise ValueError('高度融合参数必须为有限实数')
    if not (0.0 <= h_lo <= nom <= h_hi) or not (0.0 <= alpha <= 1.0):
        raise ValueError('高度融合范围或权重无效')
    if measured_height_m is None or not np.isfinite(float(measured_height_m)):
        if not fallback_to_nominal:
            raise ValueError('线束有效深度不足，且未启用标称平面高度回退')
        final_h = float(np.clip(nom, h_lo, h_hi))
        return {
            'final_height_m': final_h,
            'raw_fused_height_m': nom,
            'nominal_height_m': nom,
            'measured_height_m': None,
            'wire_height_weight': alpha,
            'clamped': False,
            'height_source': 'plane_fixed_fallback',
        }
    meas = float(measured_height_m)
    raw = (1.0 - alpha) * nom + alpha * meas
    final_h = float(np.clip(raw, h_lo, h_hi))
    clamped = abs(final_h - raw) > 1e-12
    if alpha <= 0.0:
        source = 'plane_fixed'
    elif alpha >= 1.0:
        source = 'wire_measured_clamped' if clamped else 'wire_measured'
    else:
        source = 'fused_clamped' if clamped else 'fused'
    return {
        'final_height_m': final_h,
        'raw_fused_height_m': float(raw),
        'nominal_height_m': nom,
        'measured_height_m': meas,
        'wire_height_weight': alpha,
        'clamped': bool(clamped),
        'height_source': source,
    }


def build_plane_fused_wire_path(inward_path_xy, depth_m, k, d, plane, *,
                                owner_mask=None, boundary_xy=None, strategy=None,
                                min_depth_m=0.07, max_depth_m=1.50):
    """结合倾斜银白板平面与线束实测高度，将二维中心线投影到等高工作面生成三维路径。"""
    strat = normalize_depth_strategy(strategy)
    if strat['mode'] != 'plane_fused_height':
        strat = normalize_depth_strategy({'mode': 'plane_fused_height'})
    nominal_m = strat['nominal_height_mm'] * 0.001
    h_min_m = strat['height_min_mm'] * 0.001
    h_max_m = strat['height_max_mm'] * 0.001
    measured_m, meas_diag = measure_wire_height_over_plane(
        inward_path_xy, depth_m, k, d, plane,
        owner_mask=owner_mask,
        boundary_xy=boundary_xy,
        nominal_height_m=nominal_m,
        along_min_m=strat['wire_height_along_min_mm'] * 0.001,
        along_max_m=strat['wire_height_along_max_mm'] * 0.001,
        height_min_m=h_min_m,
        height_max_m=h_max_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )
    fusion = fuse_wire_height_over_plane(
        measured_m,
        nominal_height_m=nominal_m,
        height_min_m=h_min_m,
        height_max_m=h_max_m,
        wire_height_weight=strat['wire_height_weight'],
        fallback_to_nominal=strat['fallback_to_nominal'],
    )
    xyz_m = pixels_on_plane(inward_path_xy, k, d, plane, fusion['final_height_m'])
    z_smooth = xyz_m[:, 2].copy()
    diag = {
        'strategy_mode': 'plane_fused_height',
        **meas_diag,
        **fusion,
        'z_min_m': float(z_smooth.min()),
        'z_max_m': float(z_smooth.max()),
    }
    return xyz_m, z_smooth, diag


def _reject_elevated_plane_bleed(raw_z, s, z_plane_path, boundary_xy, b_idx, *, terminal_depth_m=None):
    """在架空线场景剔除空洞边缘漏入的背景支撑面深度，保留与线身连续的有效段。"""
    n_pts = len(raw_z)
    elev = z_plane_path - raw_z
    w0 = max(0, b_idx - 25)
    w1 = min(n_pts, 80 if boundary_xy is None else (b_idx + 45))
    win_idx = np.arange(w0, w1)
    win_ok = win_idx[np.isfinite(elev[w0:w1])]

    win_ref_elev = 0.0
    if win_ok.size > 0:
        win_vals = elev[win_ok]
        if float(win_vals.max() - win_vals.min()) > 0.015:
            fg_vals = win_vals[win_vals >= float(np.percentile(win_vals, 65)) - 0.008]
            win_ref_elev = float(np.median(fg_vals)) if fg_vals.size > 0 else float(np.median(win_vals))
        else:
            win_ref_elev = float(np.median(win_vals))

    if boundary_xy is not None:
        near_mask = np.isfinite(elev) & (np.abs(s - s[b_idx]) <= 12.0)
        if int(near_mask.sum()) >= 3:
            near_elev = float(np.median(elev[near_mask]))
            if near_elev >= 0.015:
                win_ref_elev = max(win_ref_elev, near_elev)
    if terminal_depth_m is not None and np.isfinite(z_plane_path[b_idx]):
        term_elev = float(z_plane_path[b_idx] - terminal_depth_m)
        if term_elev >= 0.015:
            win_ref_elev = max(win_ref_elev, term_elev)

    all_ok = elev[np.isfinite(elev)]
    high_all = all_ok[all_ok >= 0.020]
    globally_elevated = high_all.size >= min(20, max(8, all_ok.size // 6))
    if win_ref_elev < 0.015 and not globally_elevated:
        return raw_z, 0

    keep = np.zeros(n_pts, dtype=bool)
    if win_ref_elev >= 0.015:
        seed_floor = max(0.012, win_ref_elev - 0.012)
        keep[np.isfinite(elev) & (elev >= seed_floor)] = True
    else:
        keep[np.isfinite(elev) & (elev >= 0.015)] = True

    if keep.any():
        valid_idx = np.flatnonzero(np.isfinite(raw_z) & (raw_z > 0))
        changed = True
        while changed:
            changed = False
            for pos in range(len(valid_idx) - 1):
                ia, ib = int(valid_idx[pos]), int(valid_idx[pos + 1])
                if keep[ia] != keep[ib]:
                    ds_ab = float(abs(s[ib] - s[ia]))
                    dz_ab = float(abs(raw_z[ib] - raw_z[ia]))
                    target = ib if keep[ia] else ia
                    on_plane = bool(np.isfinite(elev[target]) and elev[target] < 0.008)
                    max_dz = (0.003 + 0.0012 * ds_ab) if on_plane else (0.006 + 0.0015 * ds_ab)
                    if ds_ab <= 15.0 and dz_ab <= max_dz:
                        keep[ia] = keep[ib] = True
                        changed = True

    filtered = raw_z.copy()
    before_n = int(np.isfinite(filtered).sum())
    filtered[~keep] = np.nan
    return filtered, before_n - int(np.isfinite(filtered).sum())


def _corridor_depth_stats(uv, k, d, s, raw_z, valid_mask, boundary_xy, b_idx, offset_m):
    """核验夹持走廊有效深度占比、最大空洞及夹持点到最近有效深度的距离。"""
    n_pts = len(uv)
    z_interp = np.interp(s, s[valid_mask], raw_z[valid_mask])
    if boundary_xy is not None:
        xyz_tent = pixels_with_aligned_depth(uv, k, d, z_interp)
        tail_tent = xyz_tent[b_idx:]
        if len(tail_tent) >= 2:
            cum_m = np.r_[0.0, np.linalg.norm(np.diff(tail_tent, axis=0), axis=1).cumsum()]
            g_rel = min(int(np.searchsorted(cum_m, float(offset_m), side='left')), len(tail_tent) - 1)
            g_idx = b_idx + g_rel
        else:
            g_idx = n_pts - 1
        if abs(float(xyz_tent[g_idx, 2] - xyz_tent[b_idx, 2])) > 0.75 * float(offset_m):
            raise ValueError('线身近端存在异常深度跳变')
        c_start = max(0, b_idx - 10)
        c_end = min(n_pts, g_idx + 1)
    else:
        c_start = 0
        c_end = min(n_pts, 80)
        g_idx = c_end - 1

    corridor_valid = valid_mask[c_start:c_end]
    head_ratio = float(corridor_valid.mean()) if len(corridor_valid) > 0 else 0.0
    total_ratio = float(valid_mask.mean())
    max_head_gap = 0
    cur_gap = 0
    for ok in corridor_valid:
        if ok:
            cur_gap = 0
        else:
            cur_gap += 1
            if cur_gap > max_head_gap:
                max_head_gap = cur_gap
    grasp_nearest_valid_px = float(np.min(np.abs(s[valid_mask] - s[g_idx])))
    if (int(corridor_valid.sum()) < min(8, len(corridor_valid))
            or head_ratio < 0.5
            or (boundary_xy is None and total_ratio < 0.5)
            or max_head_gap > 15
            or (boundary_xy is not None and grasp_nearest_valid_px > 12.0)):
        raise ValueError('线身有效对齐深度不足或空洞过大')
    return z_interp, head_ratio, total_ratio, max_head_gap, grasp_nearest_valid_px


def _terminal_anchor_depth(terminal_mask, depth_m, z_plane_ref, min_d, max_d):
    """提取金属端子表面稳定深度，仅在端子显著高于支撑面时作为悬崖盲区锚点。"""
    tmask = np.asarray(terminal_mask, dtype=bool)
    if tmask.shape != depth_m.shape or not tmask.any():
        return None
    vals = depth_m[tmask]
    ok = np.isfinite(vals) & (vals >= min_d) & (vals <= max_d)
    if np.isfinite(z_plane_ref) and z_plane_ref > 0:
        ok &= vals <= z_plane_ref + 0.008
    vals = vals[ok]
    if vals.size < 30 or (vals.size / max(int(tmask.sum()), 1)) < 0.30:
        return None
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    if iqr > 0.008:
        return None
    if np.isfinite(z_plane_ref) and z_plane_ref > 0 and (z_plane_ref - float(med)) < 0.015:
        return None
    return float(med), iqr, int(vals.size)


def _cliff_edge_terminal_bridge(uv, s, depth_m, z_plane_path, raw_z, terminal_mask, b_idx, min_d, max_d):
    """当高台边缘悬空线身因双目遮挡丢失近端深度时，用端子自身深度与远端高架线身做桥接。"""
    if terminal_mask is None or z_plane_path is None:
        return None
    anchor = _terminal_anchor_depth(terminal_mask, depth_m, float(z_plane_path[b_idx]), min_d, max_d)
    if anchor is None:
        return None
    z_term, term_iqr, term_n = anchor

    h, w = depth_m.shape
    n_pts = len(uv)
    bridge_z = raw_z.copy()
    s0 = float(s[b_idx])
    elevated_pts = []

    for i in range(b_idx + 1, n_pts):
        ds = float(s[i] - s0)
        if ds > 200.0:
            break
        zp = float(z_plane_path[i])
        if not (np.isfinite(zp) and zp > 0):
            continue
        z_cur = bridge_z[i]
        max_dz = min(0.035, 0.010 + 0.00025 * ds)
        if np.isfinite(z_cur) and (zp - z_cur) >= 0.012 and abs(z_cur - z_term) <= max_dz:
            elevated_pts.append((ds, i, float(z_cur)))

    far_pts = [p for p in elevated_pts if p[0] >= 15.0]
    if len(far_pts) < 8:
        seen = {p[1] for p in elevated_pts}
        for i in range(b_idx + 1, n_pts):
            ds = float(s[i] - s0)
            if ds > 200.0:
                break
            if i in seen:
                continue
            zp = float(z_plane_path[i])
            if not (np.isfinite(zp) and zp > 0):
                continue
            ci, ri = int(round(uv[i, 0])), int(round(uv[i, 1]))
            if not (0 <= ci < w and 0 <= ri < h):
                continue
            max_dz = min(0.035, 0.008 + 0.00025 * ds)
            patch = depth_m[max(0, ri - 4):min(h, ri + 5), max(0, ci - 4):min(w, ci + 5)]
            vals = patch[np.isfinite(patch) & (patch >= min_d) & (patch <= zp - 0.012)]
            vals = vals[np.abs(vals - z_term) <= max_dz]
            if vals.size >= 2:
                z_fg = float(np.percentile(vals, 25.0))
                bridge_z[i] = z_fg
                elevated_pts.append((ds, i, z_fg))
        elevated_pts.sort(key=lambda x: x[0])
        far_pts = [p for p in elevated_pts if p[0] >= 15.0]

    if len(far_pts) < 8:
        return None
    first_ds, _, first_z = far_pts[0]
    if first_ds > 140.0 or not (-0.012 <= (first_z - z_term) <= 0.035):
        return None

    bridge_z[b_idx] = z_term
    valid_bridge = np.isfinite(bridge_z) & (bridge_z > 0)
    if int(valid_bridge.sum()) < min(8, n_pts):
        return None
    z_interp = np.interp(s, s[valid_bridge], bridge_z[valid_bridge])
    return z_interp, valid_bridge, {
        'terminal_anchor_used': True,
        'terminal_depth_m': z_term,
        'terminal_depth_iqr_m': term_iqr,
        'terminal_depth_pixels': term_n,
        'bridge_first_wire_px': float(first_ds),
    }


def extract_wire_depth_path(inward_path_xy, depth_m, k, d, *, owner_mask=None,
                            plane=None, boundary_xy=None, offset_m=0.014,
                            min_depth_m=0.07, max_depth_m=1.50, terminal_mask=None):
    """沿二维中心线提取对齐深度，前景消歧、弧长插值与局部线性平滑后输出三维路径。"""
    uv = np.asarray(inward_path_xy, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) < 2 or not np.isfinite(uv).all():
        raise ValueError('路径必须为至少两点的有限Nx2像素')
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2:
        raise ValueError('对齐深度图必须为二维矩阵')
    h, w = depth.shape
    mask_arr = None
    if owner_mask is not None:
        mask_arr = np.asarray(owner_mask, dtype=bool)
        if mask_arr.shape != depth.shape:
            raise ValueError('owner_mask尺寸与深度图不一致')
    b_idx = 0
    if boundary_xy is not None:
        b_pt = np.asarray(boundary_xy, dtype=float)
        if b_pt.shape != (2,) or not np.isfinite(b_pt).all():
            raise ValueError('交界位置必须是有限原图像素坐标')
        b_idx = int(np.linalg.norm(uv - b_pt, axis=1).argmin())
    if not np.isfinite(offset_m) or float(offset_m) <= 0:
        raise ValueError('偏移距离必须为正数，单位米')

    z_plane_path = None
    if plane is not None:
        n = np.asarray(plane['normal_camera'], dtype=float)
        o = np.asarray(plane['origin_camera_m'], dtype=float)
        if n.shape != (3,) or o.shape != (3,) or abs(np.linalg.norm(n) - 1) > 1e-6:
            raise ValueError('支撑平面参数无效')
        rays2 = cv2.undistortPoints(uv.reshape(-1, 1, 2), np.asarray(k, float), np.asarray(d, float)).reshape(-1, 2)
        rays3 = np.c_[rays2, np.ones(len(rays2))]
        den = rays3 @ n
        o_dot_n = float(o @ n)
        z_plane_path = np.where(np.abs(den) > 1e-6, o_dot_n / den, np.inf)

    n_pts = len(uv)
    raw_z = np.full(n_pts, np.nan, dtype=float)
    min_d, max_d = float(min_depth_m), float(max_depth_m)
    for i in range(n_pts):
        ci = int(round(uv[i, 0]))
        ri = int(round(uv[i, 1]))
        if not (0 <= ci < w and 0 <= ri < h):
            continue
        x0, x1 = max(0, ci - 2), min(w, ci + 3)
        y0, y1 = max(0, ri - 2), min(h, ri + 3)
        patch = depth[y0:y1, x0:x1]
        valid_patch = np.isfinite(patch) & (patch >= min_d) & (patch <= max_d)
        if mask_arr is not None:
            vals = patch[valid_patch & mask_arr[y0:y1, x0:x1]]
            if vals.size == 0:
                cx0, cx1 = max(0, ci - 1), min(w, ci + 2)
                cy0, cy1 = max(0, ri - 1), min(h, ri + 2)
                p3 = depth[cy0:cy1, cx0:cx1]
                vals = p3[np.isfinite(p3) & (p3 >= min_d) & (p3 <= max_d)]
        else:
            vals = patch[valid_patch]
        if z_plane_path is not None and vals.size > 0 and np.isfinite(z_plane_path[i]) and z_plane_path[i] > 0:
            vals = vals[vals <= z_plane_path[i] + 0.008]
        if vals.size == 0:
            continue
        if float(vals.max() - vals.min()) > 0.006:
            cutoff = float(np.percentile(vals, 35)) + 0.004
            fg = vals[vals <= cutoff]
            if fg.size > 0:
                vals = fg
        raw_z[i] = float(np.median(vals))

    s = np.r_[0.0, np.linalg.norm(np.diff(uv, axis=0), axis=1).cumsum()]
    plane_bleed_rejected = 0
    if z_plane_path is not None:
        term_depth_m = None
        if terminal_mask is not None:
            term_anchor = _terminal_anchor_depth(terminal_mask, depth, float(z_plane_path[b_idx]), min_d, max_d)
            if term_anchor is not None:
                term_depth_m = term_anchor[0]
        raw_z, plane_bleed_rejected = _reject_elevated_plane_bleed(
            raw_z, s, z_plane_path, boundary_xy, b_idx, terminal_depth_m=term_depth_m,
        )

    valid_mask = np.isfinite(raw_z) & (raw_z > 0)
    anchor_diag = {'terminal_anchor_used': False}
    try:
        if int(valid_mask.sum()) < min(8, n_pts):
            raise ValueError('线身有效对齐深度不足或空洞过大')
        z_interp, head_ratio, total_ratio, max_head_gap, grasp_nearest_valid_px = _corridor_depth_stats(
            uv, k, d, s, raw_z, valid_mask, boundary_xy, b_idx, offset_m
        )
    except ValueError:
        if terminal_mask is None or boundary_xy is None or z_plane_path is None:
            raise
        bridged = _cliff_edge_terminal_bridge(
            uv, s, depth, z_plane_path, raw_z, terminal_mask, b_idx, min_d, max_d
        )
        if bridged is None:
            raise
        z_interp, valid_mask, anchor_diag = bridged
        head_ratio = float(valid_mask[max(0, b_idx - 10):min(n_pts, b_idx + 60)].mean())
        total_ratio = float(valid_mask.mean())
        max_head_gap = 0
        grasp_nearest_valid_px = 0.0

    half = min(14, max(2, n_pts // 4))
    z_smooth = np.empty(n_pts, dtype=float)
    for i in range(n_pts):
        lo = max(0, i - half)
        hi = min(n_pts, i + half + 1)
        sw = s[lo:hi] - s[i]
        zw = z_interp[lo:hi]
        s_mean = float(sw.mean())
        z_mean = float(zw.mean())
        denom = float(np.sum((sw - s_mean) ** 2))
        if len(sw) >= 2 and denom > 1e-12:
            slope = float(np.sum((sw - s_mean) * (zw - z_mean)) / denom)
            val = z_mean - slope * s_mean
        else:
            val = z_mean
        z_smooth[i] = val if (np.isfinite(val) and min_d <= val <= max_d) else float(z_interp[i])

    xyz_m = pixels_with_aligned_depth(uv, k, d, z_smooth)
    diagnostics = {
        'valid_samples': int(valid_mask.sum()),
        'total_samples': int(n_pts),
        'head_valid_ratio': head_ratio,
        'total_valid_ratio': total_ratio,
        'max_head_gap_px': int(max_head_gap),
        'grasp_nearest_valid_px': grasp_nearest_valid_px,
        'plane_bleed_rejected': int(plane_bleed_rejected),
        **anchor_diag,
        'z_min_m': float(z_smooth.min()),
        'z_max_m': float(z_smooth.max()),
    }
    return xyz_m, z_smooth, diagnostics


def grasp_transforms(plan, t_base_rgb, t_flange_grasp=None, clearance_m=0.03):
    """工具坐标定义：X为闭合轴、Z为朝支撑面的接近轴，Y补成右手系。"""
    base_rgb = rigid_transform(t_base_rgb)
    center = np.asarray(plan['grasp_camera_m'], float)
    closing = np.asarray(plan['closing_direction_camera'], float)
    outward = np.asarray(plan['support_plane_normal'], float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (center, closing, outward)):
        raise ValueError('缺少完整的三维夹持中心和方向')
    x = closing / np.linalg.norm(closing)
    z = -outward / np.linalg.norm(outward)
    y = np.cross(z, x)
    if np.linalg.norm(y) < 1e-6:
        raise ValueError('闭合方向与接近轴退化')
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    rgb_grasp = np.eye(4)
    rgb_grasp[:3, :3] = np.column_stack([x, y, z])
    rgb_grasp[:3, 3] = center
    base_grasp = rigid_transform(base_rgb @ rgb_grasp)
    result = {'T_base_grasp': base_grasp.tolist(),
              'grasp_base_m': base_grasp[:3, 3].tolist(),
              'closing_direction_base': (base_rgb[:3, :3] @ closing).tolist(),
              'approach_direction_base': base_grasp[:3, 2].tolist(),
              'tcp_compensation_applied': False}
    if t_flange_grasp is not None:
        if not np.isfinite(clearance_m) or clearance_m <= 0:
            raise ValueError('预抓取净空必须为正数，单位米')
        tool = rigid_transform(t_flange_grasp)
        pregrasp = base_grasp.copy()
        pregrasp[:3, 3] -= pregrasp[:3, 2] * clearance_m
        result.update(T_base_flange_grasp=(base_grasp @ np.linalg.inv(tool)).tolist(),
                      T_base_flange_pregrasp=(pregrasp @ np.linalg.inv(tool)).tolist(),
                      tcp_compensation_applied=True)
    return result


def fit_pivot(transforms):
    """同一刚性测点、多朝向最小二乘；只能求位置，不能据此推断工具轴向。"""
    ts = [rigid_transform(t) for t in transforms]
    if len(ts) < 6:
        raise ValueError('至少6个不同朝向的同点接触姿态')
    a = np.vstack([np.c_[t[:3, :3], -np.eye(3)] for t in ts])
    b = np.concatenate([-t[:3, 3] for t in ts])
    solution, _, rank, singular = np.linalg.lstsq(a, b, rcond=None)
    if rank != 6 or singular[-1] / singular[0] < 0.03:
        raise ValueError('朝向激励不足，TCP求解退化；需要绕不同轴改变姿态')
    residuals = np.linalg.norm((a @ solution-b).reshape(-1, 3), axis=1)
    return {'tcp_translation_flange_m': solution[:3].tolist(),
            'fixed_point_base_m': solution[3:].tolist(),
            'rms_m': float(np.sqrt(np.mean(residuals**2))),
            'max_m': float(residuals.max()), 'sample_count': len(ts),
            'orientation_calibrated': False, 'verified': False,
            'scope': 'measured_rigid_point_only_not_automatically_grasp_center'}
