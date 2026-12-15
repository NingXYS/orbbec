"""端子/绝缘交界后的夹持中心策略；位置与工具TCP补偿分别处理。"""

import copy
import hashlib

import numpy as np


def plan_candidate(candidate, boundary_xy, *, offset_mm=10, path_xyz_m=None, plane_normal=None):
    """保留旧版计算供历史比较；新主流程14mm走plan_candidate_v2，均无执行授权。"""
    offset_mm = float(offset_mm)
    if not np.isfinite(offset_mm) or offset_mm <= 0:
        raise ValueError('夹持中心后退距离必须为正数，单位mm')
    plan = {
        'candidate_id': candidate['id'], 'anchor': 'terminal_insulation_boundary',
        'offset_mm': offset_mm, 'closing_rule': 'perpendicular_to_local_wire_tangent',
        'boundary_confirmed': False, 'boundary_xy': None, 'grasp_xy_preview': None,
        'grasp_camera_m': None, 'closing_direction_camera': None,
        'robot_pose_valid': False, 'tcp_compensation_applied': False,
        'policy_version': 'legacy-comparison-only', 'validity': 'PREVIEW_ONLY',
        'executable': False, 'planning_allowed': False,
        'rejection_reasons': ['LEGACY_OFFSET_COMPARISON_ONLY'],
    }
    if boundary_xy is None:
        return dict(plan, status='boundary_required')
    path = np.asarray(candidate.get('inward_path_xy', []), dtype=float)
    point = np.asarray(boundary_xy, dtype=float)
    if path.ndim != 2 or path.shape[1:] != (2,) or len(path) < 2 or not np.isfinite(path).all():
        return dict(plan, status='path_unavailable')
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('交界位置必须是有限原图像素坐标')
    distance = np.linalg.norm(path - point, axis=1)
    index = int(distance.argmin())
    if distance[index] > 12:
        return dict(plan, status='boundary_outside_path')
    plan.update(boundary_confirmed=True, boundary_xy=path[index].tolist(),
                boundary_input_xy=point.tolist(), boundary_path_index=index)
    if candidate.get('path_ambiguous', False):
        return dict(plan, status='wire_instance_ambiguous')
    if path_xyz_m is None:
        return dict(plan, status='metric_path_required')
    xyz = np.asarray(path_xyz_m, dtype=float)
    if xyz.shape != (len(path), 3) or not np.isfinite(xyz).all() or np.any(xyz[:,2] <= 0):
        raise ValueError('米制相机路径必须为与像素路径对应的Nx3有限坐标，且Z为正')
    tail = xyz[index:]
    if len(tail) < 2:
        return dict(plan, status='insufficient_wire_length')
    lengths = np.linalg.norm(np.diff(tail, axis=0), axis=1)
    cumulative = np.r_[0., lengths.cumsum()]
    required = offset_mm / 1000
    if cumulative[-1] + 1e-12 < required:
        return dict(plan, status='insufficient_wire_length')
    j = min(int(np.searchsorted(cumulative, required, side='left')), len(tail)-1)
    if j == 0 or lengths[j-1] <= 0:
        return dict(plan, status='degenerate_metric_path')
    fraction = float((required - cumulative[j-1]) / lengths[j-1])
    center = tail[j-1] + fraction * (tail[j] - tail[j-1])
    uv = path[index+j-1] + fraction * (path[index+j] - path[index+j-1])
    tangent = tail[j] - tail[j-1]
    tangent /= np.linalg.norm(tangent)
    plan.update(grasp_camera_m=center.tolist(), grasp_xy_preview=uv.tolist(),
                wire_tangent_camera=tangent.tolist(), status='support_plane_required')
    if plane_normal is not None:
        normal = np.array(plane_normal, dtype=float, copy=True)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
            raise ValueError('支撑面法向必须是有限非零三维向量')
        normal /= np.linalg.norm(normal)
        closing = np.cross(normal, tangent)
        if np.linalg.norm(closing) < 0.5:
            return dict(plan, status='wire_direction_inconsistent_with_plane')
        closing /= np.linalg.norm(closing)
        plan.update(closing_direction_camera=closing.tolist(), support_plane_normal=normal.tolist(),
                    status='camera_frame_preview_ready')
    return plan


def _v2_policy_version(offset_mm):
    offset_mm = float(offset_mm)
    return 'wire-v2-total14mm' if abs(offset_mm - 14.0) < 1e-9 else f'wire-v2-total{offset_mm:g}mm'


def plan_candidate_v2(candidate, boundary_xy, *, offset_mm=14, path_xyz_m=None, plane_normal=None,
                      boundary_camera_m=None, input_quantity='original_camera_centerline',
                      gripper_width_along_wire_mm=None, along_wire_compensation_mm=0.0):
    """复用固定Phase1.7弧长算法，从原始交界按可配置offset_mm重算，禁止消费已偏移中心。"""
    from segmentation.phase17_geometry.policy import select_center
    from segmentation.phase17_geometry.boundary import project_boundary_to_path
    offset_mm = float(offset_mm)
    if not np.isfinite(offset_mm) or offset_mm <= 0:
        raise ValueError('夹持中心后退距离必须为正数，单位mm')
    comp_mm = float(along_wire_compensation_mm)
    if not np.isfinite(comp_mm) or comp_mm < -10.0 or comp_mm > 10.0:
        raise ValueError('沿线定向补偿必须在[-10, 10]mm范围内')
    effective_offset_mm = offset_mm + comp_mm
    if not np.isfinite(effective_offset_mm) or effective_offset_mm < 8.0 or effective_offset_mm > 50.0:
        raise ValueError('沿线补偿后的有效后退距离必须在[8, 50]mm范围内')
    occupancy_m = None
    if gripper_width_along_wire_mm is not None:
        w_mm = float(gripper_width_along_wire_mm)
        if not np.isfinite(w_mm) or w_mm <= 0 or w_mm > 100.0:
            raise ValueError('夹爪沿线宽度必须为(0, 100]范围内的有限正数，单位mm')
        occupancy_m = w_mm / 1000.0
    plan = plan_candidate(candidate, boundary_xy, offset_mm=offset_mm)
    plan.update(policy_version=_v2_policy_version(offset_mm), validity='PREVIEW_ONLY', executable=False,
                planning_allowed=False, rejection_reasons=['METRIC_SCALE_MISSING'])
    if abs(comp_mm) > 1e-12:
        plan['along_wire_compensation_mm'] = comp_mm
        plan['effective_offset_mm'] = effective_offset_mm
    if plan['status'] != 'metric_path_required' or path_xyz_m is None:
        return plan
    if input_quantity != 'original_camera_centerline':
        return dict(plan,status='rejected',validity='REJECTED',rejection_reasons=['OFFSET_ALREADY_APPLIED_OR_WRONG_ANCHOR'])
    xyz=np.asarray(path_xyz_m,float)
    path=np.asarray(candidate['inward_path_xy'],float)
    if xyz.shape!=(len(path),3) or not np.isfinite(xyz).all() or np.any(xyz[:,2]<=0):
        raise ValueError('米制相机路径必须与原图中心线对应，且为正Z有限Nx3')
    index=plan['boundary_path_index']
    if boundary_camera_m is None:
        tail=xyz[index:];anchor={'quality':'MODEL_DERIVED_VERTEX_SNAP','physical_boundary_verified':False}
    else:
        tail,anchor=project_boundary_to_path(xyz,boundary_camera_m)
    try:
        selected=select_center(tail,anchor_kind='original_boundary',direction='toward_insulation',
                               scale_evidence='MODEL_DERIVED',offset_m=effective_offset_mm/1000.0,
                               occupancy_along_wire_m=occupancy_m)
    except ValueError as e:
        return dict(plan,status='insufficient_wire_length',validity='REJECTED',rejection_reasons=[str(e)])
    center=np.asarray(selected['center_m']);tangent=np.asarray(selected['tangent'])
    # 显示像素仅为路径插值；正式带标定预览由适配器使用Brown投影覆盖。
    nearest=int(np.linalg.norm(xyz-center,axis=1).argmin())
    plan.update(grasp_camera_m=center.tolist(),grasp_xy_preview=path[nearest].tolist(),
                wire_tangent_camera=tangent.tolist(),selection_v2=selected,boundary_projection=anchor,
                status='support_plane_required',rejection_reasons=['SUPPORT_PLANE_MISSING'])
    if plane_normal is not None:
        normal=np.array(plane_normal,float,copy=True)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-9:
            raise ValueError('支撑面法向必须是有限非零三维向量')
        normal/=np.linalg.norm(normal);closing=np.cross(normal,tangent)
        if np.linalg.norm(closing)<0.5:return dict(plan,status='wire_direction_inconsistent_with_plane')
        closing/=np.linalg.norm(closing)
        plan.update(closing_direction_camera=closing.tolist(),support_plane_normal=normal.tolist(),
                    status='camera_frame_preview_ready',rejection_reasons=['TERMINAL_CONTOUR_REQUIRED','NOMINAL_TCP_NOT_PHYSICALLY_VERIFIED','PHASE2_BLOCKED'])
    return plan


def apply_grasp_policy(result, cfg, boundaries=None, metric_paths=None):
    """没有交界/真实三维路径时只记录待定位状态，不以像素冒充毫米。"""
    offset = float(cfg.get_path('wire.grasp_policy.offset_mm', 14))
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError('夹持中心后退距离必须为正数，单位mm')
    comp_mm = float(cfg.get_path('wire.grasp_policy.along_wire_compensation_mm', 0.0) or 0.0)
    if not np.isfinite(comp_mm) or comp_mm < -10.0 or comp_mm > 10.0:
        raise ValueError('沿线定向补偿必须在[-10, 10]mm范围内')
    raw_width_mm = cfg.get_path('wire.grasp_policy.gripper_width_along_wire_mm', None)
    gripper_width_mm = None if raw_width_mm is None else float(raw_width_mm)
    if gripper_width_mm is not None and (not np.isfinite(gripper_width_mm) or gripper_width_mm <= 0 or gripper_width_mm > 100.0):
        raise ValueError('夹爪沿线宽度必须为(0, 100]范围内的有限正数，单位mm')
    raw_tip_mm = cfg.get_path('wire.grasp_policy.tip_below_wire_mm', None)
    tip_below_wire_mm = None if raw_tip_mm is None else float(raw_tip_mm)
    if tip_below_wire_mm is not None and (not np.isfinite(tip_below_wire_mm) or tip_below_wire_mm < 0 or tip_below_wire_mm > 50.0):
        raise ValueError('线束外轮廓到夹爪尖端距离必须为[0, 50]范围内的有限非负数，单位mm')
    boundaries, metric_paths = boundaries or {}, metric_paths or {}
    unknown = set(boundaries) - {c['id'] for c in result.candidates}
    if unknown:
        raise ValueError(f'交界点对应的候选不存在：{sorted(unknown)}')
    plans = []
    from segmentation.path_validation import manual_mask_review
    mask_review = manual_mask_review(result)
    for candidate in result.candidates:
        data = metric_paths.get(candidate['id'], {})
        if offset >= 14.0:
            plan=plan_candidate_v2(candidate,boundaries.get(candidate['id']),offset_mm=offset,
                path_xyz_m=data.get('xyz_m'),plane_normal=data.get('plane_normal'),
                boundary_camera_m=data.get('boundary_camera_m'),
                input_quantity=data.get('input_quantity','original_camera_centerline'),
                gripper_width_along_wire_mm=gripper_width_mm,
                along_wire_compensation_mm=comp_mm)
        else:
            plan=plan_candidate(candidate,boundaries.get(candidate['id']),offset_mm=offset,
                path_xyz_m=data.get('xyz_m'),plane_normal=data.get('plane_normal'))
            plan.update(policy_version='legacy-comparison-only',validity='PREVIEW_ONLY',executable=False,
                        planning_allowed=False,rejection_reasons=['LEGACY_OFFSET_COMPARISON_ONLY','PHASE2_BLOCKED'])
        from segmentation.path_validation import build_path_validation
        source = candidate.get('boundary_confirmation_source')
        if source is None:
            source = ('model_prediction' if candidate.get('kind') == 'terminal_model_guided_boundary_path'
                      else 'manual' if candidate['id'] in boundaries else 'none')
        human = source == 'manual' and plan.get('boundary_confirmed') is True
        yolo_auto_allowed = (
            result.automation.get('method') == 'yolo_seg'
            and bool(cfg.get_path('wire.auto.yolo_seg.auto_confirm_boundary', False))
        )
        auto_verified = (
            yolo_auto_allowed
            and source == 'yolo_auto'
            and plan.get('boundary_confirmed') is True
            and candidate.get('yolo_boundary_stage') in ('stage1_matched', 'stage2_matched')
            and bool(candidate.get('terminal_model_evidence'))
        )
        boundary_verified = human or auto_verified
        plan['instance_id'] = candidate.get('instance_id')
        boundary_verif = {
            'source': source,
            'human_confirmed': human,
            'point_available': plan.get('boundary_confirmed') is True,
        }
        if auto_verified:
            boundary_verif['auto_confirmed'] = True
        plan['boundary_verification'] = boundary_verif
        validation = build_path_validation(result, candidate, plan, data.get('xyz_m'))
        plan['visual_path_validation'] = validation
        plan['readiness_blockers'] = list(validation['rejection_reasons'])
        plan['readiness_blockers'].extend(mask_review['rejection_reasons'])
        if plan.get('boundary_confirmed') and not boundary_verified:
            plan['readiness_blockers'].append('visual_path_boundary_not_manually_verified')
        verif_stages = {
            'boundary_source': source,
            'human_confirmed': human,
            'instance_path_verified': validation['passed'],
            'coordinate_calculation_succeeded': False,
        }
        if auto_verified:
            verif_stages['auto_confirmed'] = True
        plan['verification_stages'] = verif_stages
        plans.append(plan)
    yolo_auto_policy = (
        result.automation.get('method') == 'yolo_seg'
        and bool(cfg.get_path('wire.auto.yolo_seg.auto_confirm_boundary', False))
    )
    result.grasp_policy = {
        'anchor': 'terminal_insulation_boundary', 'offset_mm': offset,
        'closing_rule': 'perpendicular_to_local_wire_tangent',
        'closing_angle_range_deg': [85.0, 90.0],
        'closing_angle_preferred_deg': 90.0,
        'boundary_confirmation': 'yolo_auto_per_snapshot' if yolo_auto_policy else 'manual_per_snapshot',
        'metric_source': 'aligned_camera_path_m',
        'robot_pose_valid': False, 'tcp_compensation_applied': False,
        'policy_version': _v2_policy_version(offset) if offset >= 14.0 else 'legacy-comparison-only',
        'motion_commands_enabled': False, 'executable': False, 'phase2': 'BLOCKED',
        'local_path_validation_schema_version': 1,
        'mask_origin': result.automation.get('method', 'unspecified'),
        'manual_mask_review': mask_review,
        'image_rgb_sha256': hashlib.sha256(np.ascontiguousarray(result.image_bgr).tobytes()).hexdigest(),
        'visual_readiness_by_candidate': {p['candidate_id']: p['readiness_blockers'] for p in plans},
    }
    if abs(comp_mm) > 1e-12:
        result.grasp_policy['along_wire_compensation_mm'] = comp_mm
    if gripper_width_mm is not None:
        result.grasp_policy['gripper_width_along_wire_mm'] = gripper_width_mm
    if tip_below_wire_mm is not None:
        result.grasp_policy['tip_below_wire_mm'] = tip_below_wire_mm
    from segmentation.path_validation import encode_instance_evidence
    result.grasp_policy['instance_mask_evidence'] = encode_instance_evidence(result)
    result.grasp_plans = plans
    return result


def confirm_manual_mask(result, cfg):
    """操作者单独复核手动线身；不清除任何分叉、交叉或断线标记。"""
    from segmentation.wire import analyze_mask
    from segmentation.path_validation import instance_mask_digest
    if result.automation.get('method') != 'manual_prompts':
        raise ValueError('V用于复核手动纠正后的线身；自动结果可直接Shift确认交界')
    if len(result.instances) != 1 or result.instances[0].ambiguous:
        raise ValueError('手动掩码仍有实例歧义，请继续补点；不能强制复核通过')
    instance = result.instances[0]
    checked = analyze_mask(result.image_bgr, instance.mask, crop_xyxy=result.crop_xyxy)
    if (len(checked.instances) != 1 or checked.instances[0].ambiguous
            or len(checked.instances[0].paths_xy) != 1):
        raise ValueError('线身拓扑复核未通过，请重新纠正分割')
    result.automation['manual_mask_review'] = {
        'schema_version': 1, 'human_reviewed': True, 'instance_id': instance.instance_id,
        'image_rgb_sha256': hashlib.sha256(result.image_bgr.tobytes()).hexdigest(),
        'mask_sha256': instance_mask_digest(instance.mask),
        'operator_contract': 'target_body_mask_and_visible_no_touch_crossing_reviewed'}
    boundaries = {p['candidate_id']: p['boundary_input_xy'] for p in result.grasp_plans if p.get('boundary_confirmed')}
    apply_grasp_policy(result, cfg, boundaries)
    return instance.instance_id


def confirm_boundary(result, point, cfg):
    point = np.asarray(point, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('交界点必须为有限像素坐标')
    distances = []
    for candidate in result.candidates:
        path = np.asarray(candidate.get('inward_path_xy', []), dtype=float)
        if path.ndim == 2 and len(path):
            lateral = np.linalg.norm(path-point, axis=1)
            index = int(lateral.argmin())
            arc = float(np.linalg.norm(np.diff(path[:index+1], axis=0), axis=1).sum())
            distances.append((float(lateral[index]), arc, candidate['id']))
    distances.sort()
    if not distances or distances[0][0] > 12:
        raise ValueError('交界点离端部中心线太远，请点选端子侧的金属/绝缘交界')
    # 同根线两端共享中心线，按沿线距端点的弧长归属，不能只比较横向距离。
    close = sorted((row for row in distances if row[0] <= distances[0][0]+2), key=lambda row: row[1])
    if len(close) > 1 and close[1][1] - close[0][1] < 4:
        raise ValueError('该位置接近多个端部路径，请先分开线材或缩小分割区域')
    chosen = close[0][2]
    boundaries = {p['candidate_id']: p['boundary_input_xy'] for p in result.grasp_plans if p.get('boundary_confirmed')}
    boundaries[chosen] = point.tolist()
    # 先完成校验再替换结果，点击错误时保留上次确认。
    updated = copy.copy(result)
    updated.candidates = copy.deepcopy(result.candidates)
    next(c for c in updated.candidates if c['id'] == chosen)['boundary_confirmation_source'] = 'manual'
    apply_grasp_policy(updated, cfg, boundaries)
    result.candidates = updated.candidates
    result.grasp_policy, result.grasp_plans = updated.grasp_policy, updated.grasp_plans
    return chosen


def confirm_body_boundary(result, point, cfg):
    """人工确认线身掩码与金属的交界；不把自动排除的断口冒充物理线头。"""
    from segmentation.wire import _end_region
    point = np.asarray(point, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('交界点必须为有限像素坐标')
    owner = None
    matches = []
    for instance in result.instances:
        distance = min((float(np.linalg.norm(path-point, axis=1).min())
                        for path in instance.paths_xy if len(path)), default=np.inf)
        if distance <= 12:
            matches.append((distance, instance))
    if matches:
        matches.sort(key=lambda row: row[0])
        # 人工确认交界不等于确认交叉处的实例归属，禁止借主路径回退解除歧义。
        nearby = [instance for distance, instance in matches if distance <= matches[0][0]+2]
        if len(nearby) > 1 or nearby[0].ambiguous:
            raise ValueError('线材实例归属存在歧义，请分开接触/交叉线材或重新分割')
        owner = nearby[0]
    owner_mask = owner.mask if owner is not None else result.mask
    updated = copy.copy(result)
    updated.candidates = copy.deepcopy(result.candidates)
    updated.end_regions = list(result.end_regions)
    manual_fallback_blocked = False
    for rejected in result.automation.get('rejected_geometric_ends', []):
        if (np.linalg.norm(np.asarray(rejected['tip_xy'])-point) <= 12
                and (rejected.get('rejection_reason') != 'image_line_continues_past_mask_tip'
                     or rejected.get('path_ambiguous'))):
            manual_fallback_blocked = True
        if (rejected.get('rejection_reason') != 'image_line_continues_past_mask_tip'
                or rejected.get('path_ambiguous')
                or np.linalg.norm(np.asarray(rejected['tip_xy'])-point) > 12):
            continue
        if any(c.get('tip_xy') == rejected['tip_xy'] for c in updated.candidates):
            continue
        candidate = copy.deepcopy(rejected)
        candidate.update(id=f'J{len(updated.candidates)+1}',
                         kind='manually_confirmed_body_boundary_path',
                         terminal_status='manual_boundary_not_terminal_tip',
                         terminal_model_evidence=[], confirmed=False)
        updated.candidates.append(candidate)
        updated.end_regions.append(_end_region(owner_mask, candidate['tip_xy'], 24))
    # 真实端子交界常位于主中心线中部而非几何端点；人工点到主路径附近时，
    # 直接从该路径点沿较长一侧生成候选，避免强迫用户点击错误的块体端点。
    if not manual_fallback_blocked and not any(
        np.min(np.linalg.norm(
            np.asarray(candidate.get('inward_path_xy', [[np.inf, np.inf]]), float) - point,
            axis=1,
        )) <= 12
        for candidate in updated.candidates
    ):
        best = None
        for component_id, path in enumerate(result.paths_xy):
            points = np.asarray(path, float)
            if len(points) < 2:
                continue
            distances = np.linalg.norm(points - point, axis=1)
            index = int(distances.argmin())
            if best is None or distances[index] < best[0]:
                best = (float(distances[index]), component_id, points, index)
        if best is not None and best[0] <= 12:
            _, component_id, points, index = best
            left, right = points[:index + 1][::-1], points[index:]
            def length(path):
                return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            inward = left if length(left) >= length(right) else right
            if len(inward) >= 17:
                inset = float(cfg.get_path('wire.inset_px', 12))
                distances = np.r_[0.0, np.linalg.norm(np.diff(inward, axis=0), axis=1).cumsum()]
                near_index = min(int(np.searchsorted(distances, inset)), len(inward) - 1)
                a, b = max(0, near_index - 5), min(len(inward) - 1, near_index + 5)
                tangent = inward[b] - inward[a]
                norm = float(np.linalg.norm(tangent))
                if norm > 0:
                    candidate_id = f'M{len(updated.candidates) + 1}'
                    while any(c['id'] == candidate_id for c in updated.candidates):
                        candidate_id += 'M'
                    boundary = points[index]
                    candidate = {
                        'id': candidate_id,
                        'instance_id': owner.instance_id if owner is not None else None,
                        'component_id': component_id,
                        'tip_xy': np.rint(boundary).astype(int).tolist(),
                        'near_tip_xy': np.asarray(inward[near_index], dtype=int).tolist(),
                        'tangent_xy': (tangent / norm).tolist(),
                        'inward_path_xy': np.asarray(inward, dtype=int).tolist(),
                        'path_ambiguous': False,
                        'inset_px': float(distances[near_index]),
                        'end_region_pixels': 0,
                        'end_region_extent_px': float(2 * inset),
                        'kind': 'manual_main_path_boundary',
                        'confirmed': True,
                        'terminal_status': 'manual_boundary_on_main_path',
                        'terminal_model_evidence': [],
                    }
                    updated.candidates.append(candidate)
                    updated.end_regions.append(
                        _end_region(owner_mask, np.rint(boundary).astype(int), 2 * inset)
                    )
                    point = boundary
    chosen = confirm_boundary(updated, np.asarray(point, float), cfg)
    result.candidates, result.end_regions = updated.candidates, updated.end_regions
    result.grasp_policy, result.grasp_plans = updated.grasp_policy, updated.grasp_plans
    return chosen
