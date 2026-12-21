"""固定开始/拍照待命位置的数据校验与安全关节过渡规划辅助；不访问机械臂或 ROS。"""

from arm.assembly_fixture import (
    plan_safe_joint_transit_waypoint,
    validate_joint_trajectory_monotonic,
)
from arm.assembly_target import (
    JOINT_NAMES,
    load_fixed_joint_target,
    validate_runtime_joint_target,
    validate_urdf_joint_limits,
)

DEFAULT_START_POSE_RELPATH = 'configs/wire_start_pose.json'


def load_start_pose(path, *, root, frame_id='base_link', joints=JOINT_NAMES):
    """加载并严格校验开始/拍照待命位置配置；历史验证状态不代替本次运行检查。"""
    parsed = load_fixed_joint_target(
        path,
        root=root,
        frame_id=frame_id,
        joints=joints,
        label='开始位置',
    )
    data = parsed['data']
    return {
        'name': 'return_start',
        'kind': 'joint',
        'target_id': data.get('target_id'),
        'recorded_at': data.get('recorded_at'),
        'source': parsed['source'],
        'source_sha256': parsed['source_sha256'],
        'joint_names': parsed['joint_names'],
        'joint_positions_rad': parsed['joint_positions_rad'],
        'pose': parsed['pose'],
        'T_base_flange': parsed['T_base_flange'],
        'tool_file': parsed['tool_file'],
        'tool_sha256': parsed['tool_sha256'],
        'joint_goal_tolerance_rad': 0.001,
        'warnings': [
            'operator_requested_return_to_start_pose',
            'physical_obstacles_and_camera_mount_not_in_planning_scene',
        ],
    }


def validate_runtime_start_pose(stage, urdf, actual_flange):
    """对照运行模型 URDF 限位和 FK 正解，拒绝旧模型或错误关节/法兰配对。"""
    return validate_runtime_joint_target(stage, urdf, actual_flange, label='开始位置')


__all__ = [
    'DEFAULT_START_POSE_RELPATH',
    'JOINT_NAMES',
    'load_start_pose',
    'plan_safe_joint_transit_waypoint',
    'validate_joint_trajectory_monotonic',
    'validate_runtime_start_pose',
    'validate_urdf_joint_limits',
]
