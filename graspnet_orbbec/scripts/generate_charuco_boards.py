#!/usr/bin/env python3
"""生成 1:1 300 DPI 可直接打印的 ChArUco 工位标定片（含 5 mm 静默白边与 50 mm 实寸校验尺）。

请使用仓库 `.conda/bin/python` 运行，例如：
  ./.conda/bin/python scripts/generate_charuco_boards.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.charuco_homing import (
    FIXTURE_CHARUCO_PRESETS,
    build_charuco_board,
    detect_charuco_corners,
    mm_to_px,
    render_charuco_print_sheet,
    save_print_sheet,
)


def render_combined_a4_sheet(
    fixture_ids: Sequence[str],
    *,
    dpi: int = 300,
    quiet_margin_mm: float = 5.0,
    ruler_mm: float = 50.0,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """在一张 A4 (210x297 mm) 页面上按 1:1 实寸排布最多 3 个工位标定片与 50 mm 校验尺。"""
    canvas_w = mm_to_px(210.0, dpi)
    canvas_h = mm_to_px(297.0, dpi)
    canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    scale = dpi / 300.0
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        canvas,
        f'Piper X Assembly Visual Homing ChArUco Targets ({dpi} DPI, Print 100% / Actual Size)',
        (mm_to_px(12.0, dpi), mm_to_px(16.0, dpi)),
        font, 0.56 * scale, 0, max(2, int(round(1.8 * scale))), cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        'DICT_4X4_50 | 4x4 squares | square=16mm | marker=12mm | active=64x64mm | cutout=74x74mm',
        (mm_to_px(12.0, dpi), mm_to_px(23.0, dpi)),
        font, 0.44 * scale, 50, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
    )

    # 在 A4 上按 2x2 网格排布（最多 3 个标定片，第 4 象限留给 50 mm 校验尺与贴装说明）
    placements_mm = [
        (22.0, 42.0),
        (114.0, 42.0),
        (22.0, 146.0),
    ]
    quiet_px = mm_to_px(quiet_margin_mm, dpi)
    tick = mm_to_px(3.5, dpi)
    gap = mm_to_px(1.0, dpi)
    lw = max(1, dpi // 150)

    placed_meta: List[Dict[str, Any]] = []
    for idx, fid in enumerate(fixture_ids):
        if fid not in FIXTURE_CHARUCO_PRESETS:
            raise ValueError(f'未知工位预设：{fid!r}')
        if idx >= len(placements_mm):
            raise ValueError('单张 A4 组合页最多排布 3 个工位标定片')
        spec = FIXTURE_CHARUCO_PRESETS[fid]
        board, _, norm = build_charuco_board(spec)
        active_w_mm = norm['squares_x'] * norm['square_length_m'] * 1000.0
        active_h_mm = norm['squares_y'] * norm['square_length_m'] * 1000.0
        active_w_px = mm_to_px(active_w_mm, dpi)
        active_h_px = mm_to_px(active_h_mm, dpi)
        cut_w_px = active_w_px + 2 * quiet_px
        cut_h_px = active_h_px + 2 * quiet_px

        px_x0 = mm_to_px(placements_mm[idx][0], dpi)
        px_y0 = mm_to_px(placements_mm[idx][1], dpi)
        bx = px_x0 + quiet_px
        by = px_y0 + quiet_px
        board_img = board.generateImage((active_w_px, active_h_px), marginSize=0, borderBits=1)
        canvas[by:by + active_h_px, bx:bx + active_w_px] = board_img

        # 裁切角标（仅在外围，不侵入 5 mm 白边）
        for cx, cy, sx_dir, sy_dir in (
            (px_x0, px_y0, -1, -1),
            (px_x0 + cut_w_px, px_y0, 1, -1),
            (px_x0, px_y0 + cut_h_px, -1, 1),
            (px_x0 + cut_w_px, px_y0 + cut_h_px, 1, 1),
        ):
            cv2.line(canvas, (cx + sx_dir * gap, cy), (cx + sx_dir * (gap + tick), cy), 140, lw)
            cv2.line(canvas, (cx, cy + sy_dir * gap), (cx, cy + sy_dir * (gap + tick)), 140, lw)

        id_lo, id_hi = norm['marker_ids'][0], norm['marker_ids'][-1]
        cv2.putText(
            canvas,
            f'{fid} (IDs {id_lo}-{id_hi})',
            (px_x0 + quiet_px, px_y0 - mm_to_px(7.5, dpi)),
            font, 0.50 * scale, 0, max(1, int(round(1.5 * scale))), cv2.LINE_AA,
        )
        placed_meta.append({
            'fixture_id': fid,
            'marker_ids': norm['marker_ids'],
            'board_bbox_px': [bx, by, bx + active_w_px, by + active_h_px],
        })

    # 底部居中 50 mm 实寸校验尺
    ruler_px = mm_to_px(ruler_mm, dpi)
    rx0 = (canvas_w - ruler_px) // 2
    ry0 = mm_to_px(252.0, dpi)
    cv2.line(canvas, (rx0, ry0), (rx0 + ruler_px, ry0), 0, max(2, int(round(2 * scale))))
    for k in range(int(round(ruler_mm / 5.0)) + 1):
        mm_val = k * 5.0
        tx = rx0 + mm_to_px(mm_val, dpi)
        is_major = (k % 2 == 0)
        tick_h = mm_to_px(5.0 if is_major else 2.8, dpi)
        cv2.line(canvas, (tx, ry0 - tick_h), (tx, ry0), 0, max(1, int(round((2 if is_major else 1) * scale))))
        if is_major:
            cv2.putText(
                canvas, f'{int(mm_val)}', (tx - mm_to_px(2.0, dpi), ry0 + mm_to_px(5.0, dpi)),
                font, 0.44 * scale, 0, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
            )
    cv2.putText(
        canvas,
        f'{ruler_mm:.0f} mm Scale Verification Ruler (Verify with caliper <= 0.2 mm before mounting)',
        (mm_to_px(22.0, dpi), ry0 + mm_to_px(13.0, dpi)),
        font, 0.44 * scale, 20, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        'Mount flat on matte surface 5-8 cm from black housing; avoid glare and bracket shadows.',
        (mm_to_px(22.0, dpi), ry0 + mm_to_px(20.0, dpi)),
        font, 0.42 * scale, 50, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
    )
    return canvas, {
        'dpi': dpi,
        'a4_page': True,
        'canvas_size_px': [canvas_w, canvas_h],
        'ruler_mm': ruler_mm,
        'ruler_px': ruler_px,
        'actual_printed_ruler_mm': ruler_px * 25.4 / dpi,
        'fixtures': placed_meta,
    }


def generate_boards(
    output_dir: Path,
    *,
    fixtures: Sequence[str] = ('fixture_left', 'fixture_center', 'fixture_right'),
    dpi: int = 300,
) -> Dict[str, Any]:
    """生成指定工位的单张 PNG/PDF 与 A4 打印页，并自动执行 ID 隔离自检。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: Dict[str, Any] = {}

    for fid in fixtures:
        if fid not in FIXTURE_CHARUCO_PRESETS:
            raise ValueError(f'未知工位：{fid!r}，可选：{list(FIXTURE_CHARUCO_PRESETS)}')
        spec = FIXTURE_CHARUCO_PRESETS[fid]
        img, meta = render_charuco_print_sheet(spec, fixture_id=fid, dpi=dpi, a4_page=False)
        png_path = save_print_sheet(img, out_dir / f'{fid}_{dpi}dpi.png', dpi=dpi)
        pdf_path = save_print_sheet(img, out_dir / f'{fid}_{dpi}dpi.pdf', dpi=dpi)

        a4_img, a4_meta = render_charuco_print_sheet(spec, fixture_id=fid, dpi=dpi, a4_page=True)
        a4_pdf_path = save_print_sheet(a4_img, out_dir / f'{fid}_a4_{dpi}dpi.pdf', dpi=dpi)

        # 生成后立刻做自检：验证能稳定检出全部 9 个角点且仅包含目标 ID 段。
        det = detect_charuco_corners(img, spec, min_corners=spec['expected_corner_count'])
        if not det['ok'] or det['marker_ids'] != meta['charuco']['marker_ids']:
            raise RuntimeError(f'{fid} 打印图自检失败：{det}')

        records[fid] = {
            'files': {
                'png': str(png_path),
                'pdf': str(pdf_path),
                'a4_pdf': str(a4_pdf_path),
            },
            'metadata': meta,
            'a4_canvas_size_px': a4_meta['canvas_size_px'],
            'self_check': {
                'ok': det['ok'],
                'corner_count': det['corner_count'],
                'marker_ids': det['marker_ids'],
                'rejected_foreign_marker_ids': det['rejected_foreign_marker_ids'],
            },
        }

    combined_info = None
    if len(fixtures) >= 2:
        comb_img, comb_meta = render_combined_a4_sheet(fixtures, dpi=dpi)
        comb_png = save_print_sheet(comb_img, out_dir / f'all_fixtures_a4_{dpi}dpi.png', dpi=dpi)
        comb_pdf = save_print_sheet(comb_img, out_dir / f'all_fixtures_a4_{dpi}dpi.pdf', dpi=dpi)
        # 在组合图上逐个工位执行严格 ID 隔离自检！
        comb_checks = {}
        for fid in fixtures:
            spec = FIXTURE_CHARUCO_PRESETS[fid]
            det = detect_charuco_corners(comb_img, spec, min_corners=spec['expected_corner_count'])
            expected_ids = list(range(spec['id_offset'], spec['id_offset'] + 8))
            if not det['ok'] or det['marker_ids'] != expected_ids:
                raise RuntimeError(f'A4 组合页 {fid} ID 隔离自检失败：{det}')
            comb_checks[fid] = {
                'ok': det['ok'],
                'corner_count': det['corner_count'],
                'marker_ids': det['marker_ids'],
                'rejected_foreign_marker_ids': det['rejected_foreign_marker_ids'],
            }
        combined_info = {
            'files': {'png': str(comb_png), 'pdf': str(comb_pdf)},
            'metadata': comb_meta,
            'self_check': comb_checks,
        }

    manifest = {
        'schema_version': 1,
        'dpi': dpi,
        'fixtures': records,
        'combined_a4': combined_info,
    }
    manifest_path = out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=ROOT / 'output' / 'charuco_boards',
        help='打印图输出目录（默认 output/charuco_boards）',
    )
    parser.add_argument(
        '--fixtures',
        nargs='+',
        default=['fixture_left', 'fixture_center', 'fixture_right'],
        choices=list(FIXTURE_CHARUCO_PRESETS),
        help='要生成的工位标定片列表',
    )
    parser.add_argument('--dpi', type=int, default=300, choices=[300, 600], help='打印分辨率 DPI')
    args = parser.parse_args()

    manifest = generate_boards(args.out_dir, fixtures=args.fixtures, dpi=args.dpi)
    print(f'已生成 {len(args.fixtures)} 套 {args.dpi} DPI ChArUco 标定片至：{args.out_dir.resolve()}')
    for fid, rec in manifest['fixtures'].items():
        m = rec['metadata']
        print(
            f"  - {fid}: IDs {m['charuco']['marker_ids'][0]}-{m['charuco']['marker_ids'][-1]}, "
            f"active={m['actual_printed_active_mm'][0]:.3f}x{m['actual_printed_active_mm'][1]:.3f}mm, "
            f"ruler={m['actual_printed_ruler_mm']:.3f}mm, "
            f"self_check={rec['self_check']['corner_count']}/9 corners OK"
        )
        print(f"    A4 PDF: {rec['files']['a4_pdf']}")
    if manifest['combined_a4']:
        print(f"  - 组合 A4 PDF（含全部工位+50mm尺）: {manifest['combined_a4']['files']['pdf']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
