#!/usr/bin/env python3
"""离线批量评测 YOLO-Seg 第一级在验证集上的表现，并生成可视化叠加图与 summary.json。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import load_config
from segmentation.automatic import AutomaticWireRecognizer
from segmentation.wire import draw_result


def _count_gt_terminals(label_path: Path, terminal_cls_id: int = 1) -> int | None:
    if not label_path.is_file():
        return None
    count = 0
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts and int(float(parts[0])) == terminal_cls_id:
            count += 1
    return count


def _draw_stage1_overlay(result) -> np.ndarray:
    vis = draw_result(result)
    report = result.automation.get("stage1_terminal_report", {})
    for entry in report.get("terminals", []):
        status = entry["status"]
        tid = entry["terminal_id"]
        if status in ("stage1_matched", "stage2_matched") and entry.get("boundary_xy"):
            bx, by = map(int, np.rint(entry["boundary_xy"]))
            color = (0, 255, 0) if status == "stage1_matched" else (0, 255, 255)
            cv2.drawMarker(vis, (bx, by), color, cv2.MARKER_DIAMOND, 14, 2)
            if status == "stage2_matched":
                cv2.putText(vis, f"{tid} STAGE2", (bx + 10, max(20, by + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            # 画出沿内移路径 40px 处的 2D 预览夹持点与垂直闭合方向
            inst = next((i for i in result.instances if i.instance_id == entry["instance_id"]), None)
            if inst is not None and inst.paths_xy:
                path = inst.paths_xy[0]
                idx = int(np.linalg.norm(path - np.asarray(entry["boundary_xy"]), axis=1).argmin())
                inward = path[idx:] if idx < len(path) // 2 else path[: idx + 1][::-1]
                if len(inward) >= 2:
                    arc = np.r_[0.0, np.linalg.norm(np.diff(inward, axis=0), axis=1).cumsum()]
                    g_idx = min(int(np.searchsorted(arc, 40.0)), len(inward) - 1)
                    gx, gy = map(int, np.rint(inward[g_idx]))
                    tang = inward[min(len(inward) - 1, g_idx + 5)] - inward[max(0, g_idx - 5)]
                    norm = float(np.linalg.norm(tang))
                    if norm > 0:
                        tang = tang / norm
                        normal = np.array([-tang[1], tang[0]])
                        p1 = tuple(np.rint(np.array([gx, gy]) - normal * 12).astype(int))
                        p2 = tuple(np.rint(np.array([gx, gy]) + normal * 12).astype(int))
                        cv2.line(vis, p1, p2, (0, 255, 0), 2)
                    cv2.circle(vis, (gx, gy), 5, (0, 255, 0), -1)
        elif status == "stage1_union_connected_but_instance_rejected":
            pt = entry.get("union_boundary_xy") or entry.get("terminal_centroid_xy")
            px, py = map(int, np.rint(pt))
            cv2.drawMarker(vis, (px, py), (0, 165, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
            reasons = ",".join(entry.get("rejection_reasons") or entry.get("instance_ambiguity_reasons") or ["rejected"])
            cv2.putText(vis, f"{tid} REJ:{reasons[:28]}", (px + 8, max(20, py + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
        else:
            pt = entry.get("terminal_centroid_xy")
            px, py = map(int, np.rint(pt))
            gap = entry.get("min_gap_to_wire_union_px")
            gap_str = f"{gap:.0f}px" if gap is not None else "inf"
            cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(vis, f"{tid} NEEDS_STAGE2 (gap={gap_str})", (px + 8, max(20, py + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2)
    return vis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=Path("/home/ning/Yolo/dataset/yolo_seg/images/val"))
    parser.add_argument("--labels-dir", type=Path, default=Path("/home/ning/Yolo/dataset/yolo_seg/labels/val"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gemini305_yolo_seg.yaml")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT.parent / "outputs/yolo_stage1_eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.weights is not None:
        cfg.data["wire"]["auto"]["yolo_seg"]["weights"] = str(args.weights)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    recognizer = AutomaticWireRecognizer(cfg)
    t_load0 = time.perf_counter()
    recognizer._load_yolo_seg_model()
    cold_load_s = time.perf_counter() - t_load0

    images = sorted(
        p for p in args.images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise FileNotFoundError(f"未找到验证图片: {args.images_dir}")

    # 预热一帧（不计入每帧推理统计）
    warm_img = cv2.imread(str(images[0]))
    if warm_img is not None:
        recognizer.recognize(warm_img)

    infer_times_ms = []
    total_gt_terminals = 0
    gt_available = True
    total_counts = {
        "stage1_matched": 0,
        "stage2_matched": 0,
        "stage1_union_connected_but_instance_rejected": 0,
        "stage1_unmatched_needs_stage2": 0,
        "stage2_failed_needs_sam2": 0,
    }
    failures = []
    per_image = []

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        t0 = time.perf_counter()
        result = recognizer.recognize(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        infer_times_ms.append(elapsed_ms)

        gt_t = _count_gt_terminals(args.labels_dir / f"{img_path.stem}.txt")
        if gt_t is None:
            gt_available = False
        else:
            total_gt_terminals += gt_t

        rep = result.automation.get("stage1_terminal_report", {})
        counts = rep.get("counts", {})
        for k in total_counts:
            total_counts[k] += int(counts.get(k, 0))

        for entry in rep.get("terminals", []):
            if entry["status"] not in ("stage1_matched", "stage2_matched"):
                failures.append({"image": img_path.name, **entry})

        overlay = _draw_stage1_overlay(result)
        cv2.imwrite(str(args.out_dir / f"overlay_{img_path.stem}.jpg"), overlay)
        per_image.append(
            {
                "image": img_path.name,
                "elapsed_ms": round(elapsed_ms, 2),
                "gt_terminals": gt_t,
                "detected_terminals": rep.get("total_terminals", 0),
                "counts": counts,
                "wire_instances": len(result.instances),
            }
        )

    total_det = sum(
        total_counts[k]
        for k in (
            "stage1_matched",
            "stage2_matched",
            "stage1_union_connected_but_instance_rejected",
            "stage1_unmatched_needs_stage2",
            "stage2_failed_needs_sam2",
        )
    )
    total_matched = total_counts["stage1_matched"] + total_counts["stage2_matched"]
    summary = {
        "total_images": len(per_image),
        "cold_load_s": round(cold_load_s, 3),
        "infer_ms_mean": round(statistics.mean(infer_times_ms), 2) if infer_times_ms else 0.0,
        "infer_ms_median": round(statistics.median(infer_times_ms), 2) if infer_times_ms else 0.0,
        "infer_ms_max": round(max(infer_times_ms), 2) if infer_times_ms else 0.0,
        "total_gt_terminals": total_gt_terminals if gt_available else None,
        "total_detected_terminals": total_det,
        "counts": total_counts,
        "stage1_matched_rate": round(total_counts["stage1_matched"] / total_det, 4) if total_det else 0.0,
        "stage2_rescued": total_counts["stage2_matched"],
        "total_matched": total_matched,
        "total_matched_rate": round(total_matched / total_det, 4) if total_det else 0.0,
        "failures": failures,
        "per_image": per_image,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"per_image", "failures"}}, ensure_ascii=False, indent=2))
    print(f"已保存评测结果: {summary_path}")


if __name__ == "__main__":
    main()
