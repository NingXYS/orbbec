"""YOLO-Seg 第一级线束与端子识别的离线单元测试（不依赖GPU或外部权重）。"""

from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from segmentation.automatic import AutomaticWireRecognizer
from segmentation.wire import analyze_mask
from segmentation.yolo_wire import (
    clean_wire_mask,
    filter_and_split_predictions,
    merge_wire_fragments,
)


def test_filter_and_split_predictions_keeps_low_conf_wire_and_dedups_terminals():
    h, w = 120, 200
    t_mask1 = np.zeros((h, w), bool)
    t_mask1[20:30, 20:40] = True
    t_mask2 = np.zeros((h, w), bool)
    t_mask2[21:31, 21:41] = True  # 与 t_mask1 高度重叠的重复端子框
    w_mask1 = np.zeros((h, w), bool)
    cv2.line(w_mask1.view(np.uint8), (40, 25), (120, 25), 1, 3)
    w_mask2 = np.zeros((h, w), bool)
    cv2.line(w_mask2.view(np.uint8), (100, 25), (180, 25), 1, 3)

    detections, term_masks, wire_masks, wire_scores = filter_and_split_predictions(
        boxes_xyxy=[[20, 20, 40, 30], [21, 21, 41, 31], [40, 23, 120, 27], [100, 23, 180, 27]],
        confidences=[0.90, 0.65, 0.85, 0.22],
        class_ids=[1, 1, 0, 0],
        masks=np.stack([t_mask1, t_mask2, w_mask1, w_mask2]),
        names={0: "wire", 1: "terminal"},
        cfg=Config(),
    )

    assert len(detections) == 1
    assert detections[0]["id"] == "T1"
    assert detections[0]["confidence"] == pytest.approx(0.90)
    assert len(term_masks) == 1
    assert len(wire_masks) == 2
    assert wire_scores == pytest.approx([0.85, 0.22])


def test_clean_wire_mask_fills_pinhole_and_splits_disconnected_parts():
    mask = np.zeros((100, 200), bool)
    cv2.line(mask.view(np.uint8), (10, 30), (80, 30), 1, 5)
    mask[30, 45] = False  # 内部单像素孔洞
    cv2.line(mask.view(np.uint8), (120, 70), (190, 70), 1, 3)  # 第二段不连通线身

    parts, stats = clean_wire_mask(mask)
    assert stats["holes_filled"] >= 1
    assert stats["split_components"] == 1
    assert len(parts) == 2
    assert parts[0][30, 45] or parts[1][30, 45]


def test_merge_wire_fragments_merges_collinear_and_rejects_crossing():
    h, w = 200, 300
    # 同线两段重叠碎片
    frag_a = np.zeros((h, w), np.uint8)
    cv2.line(frag_a, (20, 60), (160, 60), 1, 3)
    frag_b = np.zeros((h, w), np.uint8)
    cv2.line(frag_b, (110, 60), (260, 60), 1, 3)

    merged, scores, stats = merge_wire_fragments([frag_a > 0, frag_b > 0], [0.8, 0.25], Config())
    assert len(merged) == 1
    assert scores == pytest.approx([0.8])
    assert stats["merged_count"] == 1

    # 两条交叉线不应合并
    cross_a = np.zeros((h, w), np.uint8)
    cv2.line(cross_a, (40, 40), (200, 160), 1, 3)
    cross_b = np.zeros((h, w), np.uint8)
    cv2.line(cross_b, (40, 160), (200, 40), 1, 3)

    kept, _, cross_stats = merge_wire_fragments([cross_a > 0, cross_b > 0], [0.9, 0.85], Config())
    assert len(kept) == 2
    assert cross_stats["merged_count"] == 0


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    @property
    def shape(self):
        return self._arr.shape

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeYoloModel:
    task = "segment"

    def __init__(self, boxes, confs, classes, masks):
        self._boxes = boxes
        self._confs = confs
        self._classes = classes
        self._masks = masks

    def predict(self, image, **kwargs):
        boxes_obj = SimpleNamespace(
            xyxy=_FakeTensor(self._boxes),
            conf=_FakeTensor(self._confs),
            cls=_FakeTensor(self._classes),
            __len__=lambda self: len(self._boxes),
        )
        # SimpleNamespace doesn't use __len__ on instance; wrap boxes in a tiny class
        class _Boxes:
            def __init__(self, b, c, k):
                self.xyxy = _FakeTensor(b)
                self.conf = _FakeTensor(c)
                self.cls = _FakeTensor(k)
                self._n = len(b)

            def __len__(self):
                return self._n

        pred = SimpleNamespace(
            boxes=_Boxes(self._boxes, self._confs, self._classes),
            masks=SimpleNamespace(data=_FakeTensor(self._masks.astype(np.float32))),
            names={0: "wire", 1: "terminal"},
        )
        return [pred]


def test_recognizer_yolo_seg_never_loads_sam2_and_classifies_stage1():
    h, w = 240, 360
    roi = [20, 20, 340, 220]
    rh, rw = roi[3] - roi[1], roi[2] - roi[0]
    image = np.full((h, w, 3), 180, np.uint8)

    # 在 ROI 内构造：T1 接通一条线身；T2 孤立无接通线身
    wire_roi = np.zeros((rh, rw), np.uint8)
    cv2.line(wire_roi, (50, 60), (220, 60), 1, 4)
    t1_roi = np.zeros((rh, rw), bool)
    t1_roi[57:64, 34:54] = True
    t2_roi = np.zeros((rh, rw), bool)
    t2_roi[147:154, 80:100] = True

    fake_model = _FakeYoloModel(
        boxes=[[50, 58, 220, 62], [34, 57, 54, 64], [80, 147, 100, 154]],
        confs=[0.90, 0.92, 0.88],
        classes=[0, 1, 1],
        masks=np.stack([wire_roi > 0, t1_roi, t2_roi]),
    )

    cfg = Config(
        {
            "wire": {
                "auto": {
                    "method": "yolo_seg",
                    "roi_xyxy": roi,
                    "terminal_enabled": True,
                    "terminal_auto_boundary": True,
                    "terminal_path_max_distance_px": 20,
                    "terminal_match": {"max_gap_px": 10, "endpoint_zone_px": 40},
                    "yolo_seg": {"stage1_contact_gap_px": 10, "min_inward_px": 30, "stage2": {"enabled": False}},
                }
            }
        }
    )
    recognizer = AutomaticWireRecognizer(cfg)
    recognizer.yolo_seg_model = fake_model

    def _forbid_sam2():
        raise AssertionError("yolo_seg 主路径不应加载 SAM2")

    recognizer.segmenter._load = _forbid_sam2

    result = recognizer.recognize(image)
    assert result.automation["method"] == "yolo_seg"
    assert result.automation["sam_loaded"] is False
    report = result.automation["stage1_terminal_report"]
    assert report["counts"]["stage1_matched"] == 1
    assert report["counts"]["stage1_unmatched_needs_stage2"] == 1
    # 验证 ROI 坐标已恢复到原图坐标系
    t1_det = next(d for d in result.terminal_detections if d["id"] == "T1")
    assert t1_det["bbox_xyxy"][0] == pytest.approx(34 + roi[0])
    assert t1_det["bbox_xyxy"][1] == pytest.approx(57 + roi[1])


def test_terminal_subtraction_places_boundary_at_junction_not_tip():
    h, w = 240, 360
    image = np.full((h, w, 3), 180, np.uint8)

    # 线身掩码故意覆盖了金属端子（上->下 与 下->上 两个方向）
    w1 = np.zeros((h, w), np.uint8)
    cv2.line(w1, (40, 60), (220, 60), 1, 8)
    t1 = np.zeros((h, w), bool)
    t1[55:66, 40:80] = True  # 左端金属端子，交界在 x=80，金属尖端在 x=40

    w2 = np.zeros((h, w), np.uint8)
    cv2.line(w2, (60, 160), (260, 160), 1, 8)
    t2 = np.zeros((h, w), bool)
    t2[155:166, 220:260] = True  # 右端金属端子，交界在 x=220，金属尖端在 x=260

    fake_model = _FakeYoloModel(
        boxes=[[40, 56, 220, 64], [60, 156, 260, 164], [40, 55, 80, 66], [220, 155, 260, 166]],
        confs=[0.90, 0.90, 0.92, 0.91],
        classes=[0, 0, 1, 1],
        masks=np.stack([w1 > 0, w2 > 0, t1, t2]),
    )
    cfg = Config(
        {
            "wire": {
                "auto": {
                    "method": "yolo_seg",
                    "terminal_enabled": True,
                    "terminal_auto_boundary": True,
                    "terminal_path_max_distance_px": 20,
                    "terminal_match": {"max_gap_px": 10, "endpoint_zone_px": 40},
                    "yolo_seg": {
                        "subtract_terminals": True,
                        "min_wire_component_area": 100,
                        "prune_spur_px": 20.0,
                        "stage1_contact_gap_px": 10,
                        "min_inward_px": 30,
                    },
                }
            }
        }
    )
    rec = AutomaticWireRecognizer(cfg)
    rec.yolo_seg_model = fake_model
    rec.segmenter._load = lambda: (_ for _ in ()).throw(AssertionError("不应加载SAM2"))

    res = rec.recognize(image)
    report = res.automation["stage1_terminal_report"]
    assert report["counts"]["stage1_matched"] == 2
    t1_rep = next(t for t in report["terminals"] if t["terminal_id"] == "T1")
    t2_rep = next(t for t in report["terminals"] if t["terminal_id"] == "T2")
    assert abs(t1_rep["boundary_xy"][0] - 80.0) <= 6.0
    assert abs(t2_rep["boundary_xy"][0] - 220.0) <= 6.0


def test_prune_skeleton_spurs_removes_blunt_end_fork_but_preserves_real_crossing():
    h, w = 200, 300
    image = np.full((h, w, 3), 180, np.uint8)

    # 12px 宽平切端面线带，原始骨架会产生端面 Y 形毛刺
    ribbon = np.zeros((h, w), np.uint8)
    ribbon[94:106, 40:240] = 1
    res_pruned = analyze_mask(image, ribbon > 0, prune_spur_px=20.0)
    assert len(res_pruned.instances) == 1
    assert not res_pruned.instances[0].ambiguous
    assert res_pruned.instances[0].geometry["endpoint_count"] == 2
    assert res_pruned.instances[0].geometry["branch_pixels"] == 0

    # 真实长线交叉（分支 > 50px）必须保留歧义标记
    cross = np.zeros((h, w), np.uint8)
    cv2.line(cross, (40, 30), (240, 170), 1, 6)
    cv2.line(cross, (40, 170), (240, 30), 1, 6)
    res_cross = analyze_mask(image, cross > 0, prune_spur_px=20.0)
    assert len(res_cross.instances) == 1
    assert res_cross.instances[0].ambiguous
    assert "branch_or_crossing_unresolved" in res_cross.instances[0].ambiguity_reasons


def _stage2_cfg():
    return Config(
        {
            "wire": {
                "auto": {
                    "method": "yolo_seg",
                    "terminal_enabled": True,
                    "terminal_auto_boundary": True,
                    "terminal_path_max_distance_px": 20,
                    "terminal_match": {"max_gap_px": 10, "endpoint_zone_px": 40, "max_axis_angle_deg": 40},
                    "yolo_seg": {
                        "subtract_terminals": True,
                        "min_wire_component_area": 100,
                        "prune_spur_px": 20.0,
                        "keep_only_terminal_candidates": True,
                        "stage1_contact_gap_px": 10,
                        "min_inward_px": 30,
                        "stage2": {"enabled": True, "min_blackhat": 45.0, "trace_radius_px": 240},
                    },
                }
            }
        }
    )


def test_stage2_local_trace_rescues_unmatched_terminal_and_ignores_shadow():
    h, w = 240, 360
    image = np.full((h, w, 3), 200, np.uint8)
    # 左侧画深色线身（像素值 30），右侧画浅灰投影（像素值 165）
    cv2.line(image, (40, 120), (160, 120), (30, 30, 30), 4)
    cv2.line(image, (200, 120), (235, 120), (165, 165, 165), 4)
    t1 = np.zeros((h, w), bool)
    t1[116:125, 160:200] = True
    image[t1] = (150, 180, 180)

    fake_model = _FakeYoloModel(
        boxes=[[160, 116, 200, 125]],
        confs=[0.90],
        classes=[1],
        masks=np.stack([t1]),
    )
    rec = AutomaticWireRecognizer(_stage2_cfg())
    rec.yolo_seg_model = fake_model
    rec.segmenter._load = lambda: (_ for _ in ()).throw(AssertionError("不应加载SAM2"))

    res = rec.recognize(image)
    report = res.automation["stage1_terminal_report"]
    assert report["counts"]["stage2_matched"] == 1
    assert report["counts"]["total_matched"] == 1
    t1_rep = report["terminals"][0]
    assert t1_rep["status"] == "stage2_matched"
    assert abs(t1_rep["boundary_xy"][0] - 160.0) <= 6.0
    assert t1_rep["inward_length_px"] >= 80.0


def test_stage2_stitches_traced_wire_with_distant_yolo_fragment():
    h, w = 240, 420
    image = np.full((h, w, 3), 200, np.uint8)
    cv2.line(image, (40, 120), (260, 120), (30, 30, 30), 4)
    t1 = np.zeros((h, w), bool)
    t1[116:125, 260:300] = True
    # 远处 100px 外的 YOLO 线身碎片
    far_wire = np.zeros((h, w), bool)
    cv2.line(far_wire.view(np.uint8), (40, 120), (160, 120), 1, 4)

    fake_model = _FakeYoloModel(
        boxes=[[40, 118, 160, 122], [260, 116, 300, 125]],
        confs=[0.85, 0.91],
        classes=[0, 1],
        masks=np.stack([far_wire, t1]),
    )
    rec = AutomaticWireRecognizer(_stage2_cfg())
    rec.yolo_seg_model = fake_model
    rec.segmenter._load = lambda: (_ for _ in ()).throw(AssertionError("不应加载SAM2"))

    res = rec.recognize(image)
    report = res.automation["stage1_terminal_report"]
    assert report["counts"]["stage2_matched"] == 1
    assert len(res.instances) == 1
    assert report["terminals"][0]["inward_length_px"] >= 180.0


def test_stage2_fails_closed_on_blank_desk_or_ambiguous_both_ends():
    h, w = 240, 360
    t1 = np.zeros((h, w), bool)
    t1[116:125, 160:200] = True

    # 1) 空白桌面 -> stage2_no_wire_contrast_at_terminal
    blank_img = np.full((h, w, 3), 200, np.uint8)
    rec1 = AutomaticWireRecognizer(_stage2_cfg())
    rec1.yolo_seg_model = _FakeYoloModel([[160, 116, 200, 125]], [0.90], [1], np.stack([t1]))
    res1 = rec1.recognize(blank_img)
    rep1 = res1.automation["stage1_terminal_report"]
    assert rep1["counts"]["stage2_failed_needs_sam2"] == 1
    assert rep1["terminals"][0]["stage2_failure_reason"] == "stage2_no_wire_contrast_at_terminal"

    # 2) 两端都有同样深色线 -> stage2_both_ends_ambiguous
    both_img = np.full((h, w, 3), 200, np.uint8)
    cv2.line(both_img, (40, 120), (160, 120), (30, 30, 30), 4)
    cv2.line(both_img, (200, 120), (320, 120), (30, 30, 30), 4)
    rec2 = AutomaticWireRecognizer(_stage2_cfg())
    rec2.yolo_seg_model = _FakeYoloModel([[160, 116, 200, 125]], [0.90], [1], np.stack([t1]))
    res2 = rec2.recognize(both_img)
    rep2 = res2.automation["stage1_terminal_report"]
    assert rep2["counts"]["stage2_failed_needs_sam2"] == 1
    assert rep2["terminals"][0]["stage2_failure_reason"] == "stage2_both_ends_ambiguous"


def test_border_truncated_end_filtered_after_spur_pruning():
    h, w = 200, 200
    image = np.full((h, w, 3), 180, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    # 线带顶边触碰 y=0，底端在 y=150
    mask[0:150, 94:106] = 1
    res = analyze_mask(image, mask > 0, prune_spur_px=20.0)
    # 顶边截断端应被排除，只保留底端 1 个候选
    assert len(res.candidates) == 1
    assert res.candidates[0]["tip_xy"][1] > 100


def test_yolo_auto_boundary_passes_end_to_end_depth_bridge_and_moveit_gates(tmp_path, monkeypatch):
    import tests.test_gemini305_depth_grasp as depth_test
    from arm.handeye_bridge import HandeyeBundle, WireHandeyeBridge
    from arm.moveit_wire_adapter import build_motion_spec, select_best_auto_candidate
    from common.config import load_config
    from segmentation.grasp_policy import apply_grasp_policy

    bundle, binding_path, snap, tool_path, image, wire_mask = depth_test._make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(depth_test.single, "helpers", lambda b: depth_test.PairHelper)

    # 在 test_gemini305_depth_grasp 的合成水平线左端 (460..480, 398..403) 放一个端子掩码
    t_mask = np.zeros_like(wire_mask, dtype=bool)
    t_mask[397:404, 460:482] = True
    full_wire = (wire_mask > 0) | t_mask

    cfg = load_config(ROOT / "configs/gemini305_yolo_seg.yaml")
    rec = AutomaticWireRecognizer(cfg)
    rec.yolo_seg_model = _FakeYoloModel(
        boxes=[[460, 398, 760, 403], [460, 397, 482, 404]],
        confs=[0.92, 0.94],
        classes=[0, 1],
        masks=np.stack([full_wire, t_mask]),
    )
    rec.segmenter._load = lambda: (_ for _ in ()).throw(AssertionError("不应加载SAM2"))

    result = rec.recognize(image)
    boundaries = dict(result.automation.get("yolo_auto_boundaries", {}))
    assert boundaries, "YOLO-Seg 应自动产出交界点"
    apply_grasp_policy(result, cfg, boundaries)

    bridge = WireHandeyeBridge(bundle, snap, installation_confirmed=True, tool_file=tool_path)
    bridge.apply(result, cfg)

    data = result.to_dict()
    plan, _, meta = select_best_auto_candidate(data)
    assert meta["stage"] == "stage1_matched"
    assert plan["status"] == "base_frame_preview_ready"
    assert plan["readiness_blockers"] == []

    spec = build_motion_spec(data, meta["candidate_id"], binding_file=binding_path)
    assert spec["visual_path_review"]["passed"], spec["visual_path_review"]
    assert spec["source_review"]["passed"], spec["source_review"]
    assert spec["closing_angle_review"]["passed"], spec["closing_angle_review"]
    assert spec["execution_allowed"] is True


def test_forged_yolo_auto_on_non_yolo_method_is_blocked(tmp_path, monkeypatch):
    from arm.moveit_wire_adapter import build_motion_spec
    from tests.test_visual_path_gate import get_plan, setup_target

    result, chosen, bridge = setup_target()
    cand = next(c for c in result.candidates if c["id"] == chosen)
    cand["boundary_confirmation_source"] = "yolo_auto"
    cand["yolo_boundary_stage"] = "stage1_matched"
    bridge.apply(result, Config())
    data = result.to_dict()
    plan = get_plan(data, chosen)
    plan["boundary_verification"] = {"source": "yolo_auto", "human_confirmed": False, "auto_confirmed": True, "point_available": True}
    plan["verification_stages"]["boundary_source"] = "yolo_auto"
    plan["verification_stages"]["auto_confirmed"] = True
    spec = build_motion_spec(data, chosen)
    assert spec["execution_allowed"] is False


def test_select_best_auto_candidate_prefers_stage1_and_high_confidence():
    from arm.moveit_wire_adapter import select_best_auto_candidate

    rec = {
        "candidates": [
            {"id": "A", "yolo_boundary_stage": "stage2_matched", "terminal_model_evidence": [{"confidence": 0.99}]},
            {"id": "B", "yolo_boundary_stage": "stage1_matched", "terminal_model_evidence": [{"confidence": 0.85}]},
            {"id": "C", "yolo_boundary_stage": "stage1_matched", "terminal_model_evidence": [{"confidence": 0.93}]},
        ],
        "grasp_plans": [
            {"candidate_id": "A", "status": "base_frame_preview_ready", "boundary_confirmed": True, "readiness_blockers": []},
            {"candidate_id": "B", "status": "base_frame_preview_ready", "boundary_confirmed": True, "readiness_blockers": []},
            {"candidate_id": "C", "status": "base_frame_preview_ready", "boundary_confirmed": True, "readiness_blockers": []},
        ],
    }
    plan, _, meta = select_best_auto_candidate(rec)
    assert plan["candidate_id"] == "C"
    assert meta["stage"] == "stage1_matched"
    assert meta["terminal_confidence"] == pytest.approx(0.93)

    with pytest.raises(ValueError, match="没有可直接规划执行的就绪候选"):
        select_best_auto_candidate({"candidates": [], "grasp_plans": []})


def test_flip_parallel_jaw_stages_180_preserves_center_approach_and_angle():
    from arm.grasp_angle import closing_angle_deg
    from arm.moveit_wire_adapter import flip_parallel_jaw_stages_180

    t_grasp = np.eye(4)
    t_grasp[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    t_grasp[:3, 3] = [0.30, -0.09, 0.15]
    t_pre = t_grasp.copy()
    t_pre[:3, 3] = [0.30, -0.09, 0.18]
    center = [0.30, -0.09, 0.015]  # 沿法兰 Z 轴正下方 0.135m
    tangent = [1.0, 0.0, 0.0]

    spec = {
        "grasp_center_base_m": center,
        "grasp_closing_direction_base": [0.0, 1.0, 0.0],
        "approach_direction_base": [0.0, 0.0, -1.0],
        "stages": [
            {"name": "pregrasp", "T_base_flange": t_pre.tolist(), "pose": {}},
            {"name": "grasp", "T_base_flange": t_grasp.tolist(), "pose": {}},
            {"name": "lift", "T_base_flange": t_pre.tolist(), "pose": {}},
        ],
    }
    flipped = flip_parallel_jaw_stages_180(spec)
    assert flipped["grasp_center_base_m"] == center
    assert flipped["approach_direction_base"] == [0.0, 0.0, -1.0]
    assert flipped["grasp_closing_direction_base"] == pytest.approx([0.0, -1.0, 0.0])

    orig_f = np.array(spec["stages"][1]["T_base_flange"])[:3, :3]
    flip_f = np.array(flipped["stages"][1]["T_base_flange"])[:3, :3]
    assert np.linalg.det(flip_f) == pytest.approx(1.0)
    assert flip_f[:, 2] == pytest.approx(orig_f[:, 2])
    assert flip_f[:, 0] == pytest.approx(-orig_f[:, 0])
    assert flip_f.T @ np.array(flipped["grasp_closing_direction_base"]) == pytest.approx(
        orig_f.T @ np.array(spec["grasp_closing_direction_base"])
    )
    assert closing_angle_deg(flipped["grasp_closing_direction_base"], tangent) == pytest.approx(90.0)

    # 非轴对称工具偏移必须拒绝翻转
    bad = dict(spec, grasp_center_base_m=[0.31, -0.09, 0.015])
    with pytest.raises(ValueError, match="偏离法兰Z轴"):
        flip_parallel_jaw_stages_180(bad)


def test_wire_mask_nms_suppresses_duplicates_and_keeps_parallel_wires():
    h, w = 160, 240
    main_wire = np.zeros((h, w), bool)
    cv2.line(main_wire.view(np.uint8), (20, 40), (200, 40), 1, 5)
    # 半截重复碎片（被 main_wire 包含）
    half_dup = np.zeros((h, w), bool)
    cv2.line(half_dup.view(np.uint8), (60, 40), (140, 40), 1, 5)
    # 平行第二根线
    parallel = np.zeros((h, w), bool)
    cv2.line(parallel.view(np.uint8), (20, 75), (200, 75), 1, 5)
    # 低分碎片（在 wire_conf=0.45 时应被过滤）
    low_frag = np.zeros((h, w), bool)
    cv2.line(low_frag.view(np.uint8), (20, 120), (90, 120), 1, 5)

    cfg = Config({"wire": {"auto": {"yolo_seg": {"wire_conf": 0.45, "wire_mask_nms_iou": 0.45, "wire_mask_nms_containment": 0.70}}}})
    _, _, wire_masks, wire_scores = filter_and_split_predictions(
        boxes_xyxy=[[20, 37, 200, 43], [60, 37, 140, 43], [20, 72, 200, 78], [20, 117, 90, 123]],
        confidences=[0.90, 0.70, 0.85, 0.35],
        class_ids=[0, 0, 0, 0],
        masks=np.stack([main_wire, half_dup, parallel, low_frag]),
        names={0: "wire", 1: "terminal"},
        cfg=cfg,
    )
    assert len(wire_masks) == 2
    assert wire_scores == pytest.approx([0.90, 0.85])


def test_gap_bridge_rescues_1cm_truncated_wire_and_fails_closed():
    from segmentation.yolo_wire import bridge_wire_to_terminal

    h, w = 240, 360
    # 浅黄/亮背景 + 深色线材，模拟 00160 末端差 ~35px 未接触端子
    img = np.full((h, w, 3), (120, 210, 230), np.uint8)
    cv2.line(img, (40, 120), (160, 120), (25, 25, 25), 5)
    t_mask = np.zeros((h, w), bool)
    t_mask[116:125, 160:200] = True
    img[t_mask] = (170, 185, 190)

    # YOLO 只分出 x=40..125 的线身，距端子左端 x=160 差 35px
    w_mask = np.zeros((h, w), bool)
    cv2.line(w_mask.view(np.uint8), (40, 120), (125, 120), 1, 5)

    cfg = Config(
        {
            "wire": {
                "auto": {
                    "method": "yolo_seg",
                    "terminal_enabled": True,
                    "terminal_auto_boundary": True,
                    "terminal_path_max_distance_px": 20,
                    "terminal_match": {"max_gap_px": 10, "endpoint_zone_px": 40, "tangent_window_px": 24},
                    "yolo_seg": {
                        "wire_conf": 0.45,
                        "subtract_terminals": True,
                        "min_wire_component_area": 100,
                        "prune_spur_px": 20.0,
                        "stage1_contact_gap_px": 10,
                        "min_inward_px": 30,
                        "gap_bridge": {"enabled": True, "max_wire_endpoint_gap_px": 70.0, "min_blackhat": 35.0},
                        "stage2": {"enabled": True},
                    },
                }
            }
        }
    )
    rec = AutomaticWireRecognizer(cfg)
    rec.yolo_seg_model = _FakeYoloModel(
        boxes=[[40, 117, 125, 123], [160, 116, 200, 125]],
        confs=[0.88, 0.90],
        classes=[0, 1],
        masks=np.stack([w_mask, t_mask]),
    )
    rec.segmenter._load = lambda: (_ for _ in ()).throw(AssertionError("不应加载SAM2"))
    res = rec.recognize(img)
    rep = res.automation["stage1_terminal_report"]
    assert rep["counts"]["stage2_matched"] == 1
    assert abs(rep["terminals"][0]["boundary_xy"][0] - 160.0) <= 6.0
    assert res.automation["stage2_fallback"]["attempts"][0]["method"] == "gap_bridge"

    # 空白间隙应 fail-closed
    blank = np.full((h, w, 3), (120, 210, 230), np.uint8)
    fail_res = bridge_wire_to_terminal(blank, t_mask, [w_mask], cfg=cfg)
    assert fail_res["ok"] is False


def test_tip_hook_trim_avoids_false_tangent_discontinuity():
    h, w = 200, 300
    img = np.full((h, w, 3), 180, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.line(mask, (40, 100), (240, 100), 1, 5)
    # 远端加 8px 钩状毛刺（总长 > 64px，不应误判为切线突变）
    cv2.line(mask, (240, 100), (240, 108), 1, 3)
    res = analyze_mask(img, mask > 0, prune_spur_px=0.0)
    assert "tangent_discontinuity" not in res.instances[0].ambiguity_reasons


def test_yolo_daemon_unix_socket_roundtrip(tmp_path, monkeypatch):
    import tests.test_gemini305_depth_grasp as depth_test
    from common import daemon_ipc
    from segmentation.yolo_daemon import YoloRecognitionService

    bundle, binding_path, snap, tool_path, image, wire_mask = depth_test._make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(depth_test.single, "helpers", lambda b: depth_test.PairHelper)

    t_mask = np.zeros_like(wire_mask, dtype=bool)
    t_mask[397:404, 460:482] = True
    full_wire = (wire_mask > 0) | t_mask

    fake_model = _FakeYoloModel(
        boxes=[[460, 398, 760, 403], [460, 397, 482, 404]],
        confs=[0.92, 0.94],
        classes=[0, 1],
        masks=np.stack([full_wire, t_mask]),
    )
    sock = tmp_path / "yolo.sock"
    out_dir = tmp_path / "rec_out"
    service = YoloRecognitionService(
        ROOT / "configs/gemini305_yolo_seg.yaml",
        model_factory=lambda _w, _c: fake_model,
    )
    server = daemon_ipc.JsonUnixServer(sock, service.dispatch)
    server.serve_in_thread()
    try:
        h = daemon_ipc.request(sock, {"cmd": "health"})
        assert h["ok"] and h["ready"]
        reply = daemon_ipc.request(
            sock,
            {
                "cmd": "recognize",
                "binding": str(binding_path),
                "config": str(ROOT / "configs/gemini305_yolo_seg.yaml"),
                "snapshot": str(snap),
                "same_installation_confirmed": True,
                "tool": str(tool_path),
                "out": str(out_dir),
                "quiet": True,
            },
        )
        assert reply["ok"] is True
        assert (out_dir / "recognition.json").is_file()
        assert any(p["status"] == "base_frame_preview_ready" for p in reply["ready_plans"])
    finally:
        server.cleanup()


def test_terminal_sanity_filter_rejects_high_saturation_and_border():
    h, w = 120, 200
    img = np.full((h, w, 3), 200, np.uint8)
    # 1) 真实银灰金属端子（低饱和度，远离边界）
    t_real = np.zeros((h, w), bool)
    t_real[40:50, 80:120] = True
    img[t_real] = (140, 142, 145)
    # 2) 红块上误检的高饱和度假端子
    t_red = np.zeros((h, w), bool)
    t_red[80:90, 80:120] = True
    img[t_red] = (40, 50, 180)
    # 3) 贴近图像边界的截断假端子
    t_border = np.zeros((h, w), bool)
    t_border[20:30, 0:30] = True
    img[t_border] = (140, 142, 145)

    filtered = []
    dets, tmasks, _, _ = filter_and_split_predictions(
        boxes_xyxy=[[80, 40, 120, 50], [80, 80, 120, 90], [0, 20, 30, 30]],
        confidences=[0.80, 0.90, 0.95],
        class_ids=[1, 1, 1],
        masks=np.stack([t_real, t_red, t_border]),
        names={0: "wire", 1: "terminal"},
        cfg=Config({"wire": {"auto": {"yolo_seg": {"terminal_max_hsv_saturation": 60.0, "terminal_reject_border_px": 3}}}}),
        image_bgr=img,
        filtered_out=filtered,
    )
    assert len(dets) == 1
    assert dets[0]["confidence"] == pytest.approx(0.80)
    assert {f["reason"] for f in filtered} == {"terminal_hsv_saturation_too_high", "terminal_border_truncated"}


def test_yolo_daemon_code_fingerprint_and_stale_guard(tmp_path, monkeypatch):
    from common import daemon_ipc
    from segmentation.yolo_daemon import YoloRecognitionService
    from scripts import run_wire_grasp as cli
    from web_ui.process_manager import ProcessManager

    expected_fp = daemon_ipc.yolo_code_fingerprint(ROOT)
    assert len(expected_fp) == 16

    # 1) YoloRecognitionService health 返回一致的 code_fingerprint
    svc = YoloRecognitionService(
        ROOT / "configs/gemini305_yolo_seg.yaml",
        model_factory=lambda _w, _c: _FakeYoloModel([], [], [], np.zeros((0, 10, 10), bool)),
    )
    assert svc.dispatch({"cmd": "health"})["code_fingerprint"] == expected_fp

    # 2) 模拟旧版过期 yolo_daemon：CLI 应拒绝复用并回退，ProcessManager 应发送 shutdown
    sock = tmp_path / "stale_yolo.sock"
    cmds = []

    def stale_dispatch(msg):
        cmds.append(msg.get("cmd"))
        if msg.get("cmd") == "health":
            return {"ok": True, "ready": True, "code_fingerprint": "stale_old"}
        if msg.get("cmd") == "shutdown":
            return {"ok": True}
        return {"ok": False}

    server = daemon_ipc.JsonUnixServer(sock, stale_dispatch)
    server.serve_in_thread()
    try:
        monkeypatch.setenv("ORBBEC_YOLO_DAEMON_SOCK", str(sock))
        monkeypatch.delenv("ORBBEC_DISABLE_DAEMONS", raising=False)
        args = cli.parser().parse_args([
            "recognize", "--snapshot", str(tmp_path), "--out", str(tmp_path / "out"),
        ])
        assert cli._try_recognize_via_daemon(args) is None
        assert "recognize" not in cmds

        pm = ProcessManager(ROOT, enable_ros_bridge=False, enable_vision_daemons=False)
        monkeypatch.setattr(pm, "_vision_daemon_procs", {})
        # 仅验证过期检测会下发 shutdown（不实际拉起真实子进程）
        monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_spawn")))
        pm._ensure_vision_daemons_started()
        assert "shutdown" in cmds
    finally:
        server.cleanup()


def test_stage2_local_flank_background_survives_heavy_outer_dark_clutter():
    """大 ROI 内存在大面积型材黑缝/暗孔（拉高全图 bg_p90）时，Stage 2 仍应沿线两侧局部背景救回线身。"""
    h, w = 520, 520
    img = np.full((h, w, 3), 215, np.uint8)
    # 模拟上方深黑铝型材缝、下方黑色背景和周边暗孔，把全局 ROI 的 blackhat p90 拉到 >110
    img[0:115, :] = 25
    img[430:520, :] = 25
    for cx in range(40, 480, 45):
        cv2.circle(img, (cx, 175), 8, (20, 20, 20), -1)
        cv2.circle(img, (cx, 355), 8, (20, 20, 20), -1)
    # 端子位于中间偏上 (x=252..268, y=155..215)，线身从端子底端沿 +y 垂直向下延伸
    # 前 40px 模拟白色上支架出口（对比度略弱，灰度 ~105），其后模拟银白板上方深色线身（灰度 ~45）
    cv2.line(img, (260, 215), (260, 258), (105, 105, 105), 6)
    cv2.line(img, (260, 258), (260, 420), (45, 45, 45), 6)

    t1 = np.zeros((h, w), bool)
    t1[155:215, 252:268] = True

    rec = AutomaticWireRecognizer(_stage2_cfg())
    rec.yolo_seg_model = _FakeYoloModel([[252, 155, 268, 215]], [0.89], [1], np.stack([t1]))
    res = rec.recognize(img)
    rep = res.automation["stage1_terminal_report"]
    assert rep["counts"]["stage2_matched"] == 1
    assert rep["terminals"][0]["status"] == "stage2_matched"
    assert len(res.instances) == 1
    assert rep["terminals"][0]["inward_length_px"] >= 150.0
