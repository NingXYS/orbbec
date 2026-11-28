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
    if focus_xyxy is not None:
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
        dist = np.abs((pts - pts[i0]) @ n)
        mask_in = dist <= float(inlier_threshold_m)
        cnt = int(mask_in.sum())
        err_sum = float(dist[mask_in].sum()) if cnt > 0 else float('inf')
        if cnt > best_count or (cnt == best_count and err_sum < best_err_sum):
            best_count = cnt
            best_err_sum = err_sum
            best_normal = n
            best_origin = pts[i0]
    if best_normal is None or best_count < int(min_inliers):
        raise ValueError('对齐深度无法拟合稳定的局部支撑平面')

    normal = best_normal
    origin = best_origin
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
    return {
        'normal_camera': normal.tolist(),
        'origin_camera_m': origin.tolist(),
        'inlier_count': int(inlier_count),
        'sample_count': int(m),
        'inlier_rms_m': float(rms),
        'inlier_threshold_m': float(inlier_threshold_m),
        'source': 'sdk_sw_aligned_depth_local_plane',
        'depth_used': True,
    }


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
