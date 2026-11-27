/**
 * 高清视觉与抓取矢量画布检视器（纯原生 Canvas 2D ES Module，零外部依赖）
 *
 * 支持模式：
 *   - 'rgb'   : RGB 原图
 *   - 'depth' : 对齐深度伪彩图 + 像素悬停查询
 *   - 'grasp' : RGB/overlay 底图 + 矢量抓取图层（中心线、交界点、3D抓取点投影、闭合方向双箭头、线身切线、候选ID）
 *   - 'split' : 左半区抓取视图 / 右半区对齐深度伪彩图，同步缩放平移与联动十字光标
 */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function norm2(vx, vy) {
  const len = Math.hypot(vx, vy);
  if (!Number.isFinite(len) || len < 1e-6) return null;
  return [vx / len, vy / len];
}

/**
 * 提取候选在像素坐标系下的线身切线与闭合方向 2D 单位向量。
 * 优先使用后端显式提供的 2D 投影向量；否则根据 camera 3D 向量或 boundary->grasp 方向稳健推导。
 */
function resolveCandidateVectors2D(cand) {
  const bx = Array.isArray(cand.boundary_xy) ? Number(cand.boundary_xy[0]) : NaN;
  const by = Array.isArray(cand.boundary_xy) ? Number(cand.boundary_xy[1]) : NaN;
  const gx = Array.isArray(cand.grasp_xy_preview) ? Number(cand.grasp_xy_preview[0]) : NaN;
  const gy = Array.isArray(cand.grasp_xy_preview) ? Number(cand.grasp_xy_preview[1]) : NaN;

  let tangent = null;
  if (Array.isArray(cand.tangent_2d_vec) && cand.tangent_2d_vec.length >= 2) {
    tangent = norm2(Number(cand.tangent_2d_vec[0]), Number(cand.tangent_2d_vec[1]));
  }
  if (!tangent && Array.isArray(cand.tangent_xy) && cand.tangent_xy.length >= 2) {
    tangent = norm2(Number(cand.tangent_xy[0]), Number(cand.tangent_xy[1]));
  }
  if (!tangent && Array.isArray(cand.wire_tangent_camera) && cand.wire_tangent_camera.length >= 2) {
    tangent = norm2(Number(cand.wire_tangent_camera[0]), Number(cand.wire_tangent_camera[1]));
  }
  if (!tangent && Number.isFinite(bx) && Number.isFinite(by) && Number.isFinite(gx) && Number.isFinite(gy)) {
    tangent = norm2(gx - bx, gy - by);
  }

  let closing = null;
  if (Array.isArray(cand.closing_2d_vec) && cand.closing_2d_vec.length >= 2) {
    closing = norm2(Number(cand.closing_2d_vec[0]), Number(cand.closing_2d_vec[1]));
  }
  if (!closing && Array.isArray(cand.closing_direction_xy) && cand.closing_direction_xy.length >= 2) {
    closing = norm2(Number(cand.closing_direction_xy[0]), Number(cand.closing_direction_xy[1]));
  }
  if (!closing && Array.isArray(cand.closing_direction_camera) && cand.closing_direction_camera.length >= 2) {
    closing = norm2(Number(cand.closing_direction_camera[0]), Number(cand.closing_direction_camera[1]));
  }
  if (!closing && tangent) {
    // 默认垂线方向
    closing = [-tangent[1], tangent[0]];
  }

  return { tangent, closing };
}

function drawArrowHead(ctx, x, y, dx, dy, size) {
  const ux = dx;
  const uy = dy;
  const px = -uy;
  const py = ux;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - ux * size + px * size * 0.48, y - uy * size + py * size * 0.48);
  ctx.lineTo(x - ux * size - px * size * 0.48, y - uy * size - py * size * 0.48);
  ctx.closePath();
  ctx.fill();
}

export class VisionCanvasViewer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} callbacks
   * @param {(candidateId: string) => void} [callbacks.onSelectCandidate]
   * @param {(info: {u: number, v: number, pane: 'rgb'|'depth'|'grasp', clientX: number, clientY: number} | null) => void} [callbacks.onPointerImageMove]
   * @param {(zoomPct: number) => void} [callbacks.onZoomChange]
   */
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.mode = 'grasp'; // 'rgb' | 'depth' | 'grasp' | 'split'
    this.useOverlayBase = false;

    this.layers = {
      centerline: true,
      boundary: true,
      grasp: true,
      directions: true,
      labels: true,
    };

    // 加载好的图像对象
    this.images = {
      rgb: null,
      depth: null,
      overlay: null,
    };
    this.imageUrls = {
      rgb: '',
      depth: '',
      overlay: '',
    };
    this.imageDims = { width: 1280, height: 800 };

    // 识别几何数据
    this.centerlines = []; // Array<Array<[x, y]>>
    this.candidates = [];
    this.selectedCandidateId = null;
    this.hoveredCandidateId = null;

    // 视图变换（以图像像素为中心坐标系的缩放和平移）
    this.zoom = 1.0;
    this.panX = 0; // 图像坐标系偏移（相对于画布中心）
    this.panY = 0;
    this.minZoom = 0.25;
    this.maxZoom = 12.0;

    // 交互状态
    this.isDragging = false;
    this.dragMoved = false;
    this.dragStartClientX = 0;
    this.dragStartClientY = 0;
    this.dragStartPanX = 0;
    this.dragStartPanY = 0;
    this.pointerImagePos = null; // { u, v, pane }

    // 命中测试缓存（逻辑 CSS 像素）
    this._hitTargets = [];
    this._rafId = null;

    this._bindEvents();
    this._setupResizeObserver();
    this.resize();
  }

  _setupResizeObserver() {
    if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
      this._resizeObserver = new ResizeObserver(() => {
        this.resize();
      });
      this._resizeObserver.observe(this.canvas.parentElement);
    }
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const cssW = Math.max(100, Math.floor(rect.width));
    const cssH = Math.max(100, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.cssWidth = cssW;
    this.cssHeight = cssH;
    this.dpr = dpr;

    const targetW = Math.floor(cssW * dpr);
    const targetH = Math.floor(cssH * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    this.requestRender();
  }

  setMode(mode) {
    if (!['rgb', 'depth', 'grasp', 'split'].includes(mode)) return;
    if (this.mode !== mode) {
      this.mode = mode;
      this.resetView();
    }
  }

  setUseOverlayBase(flag) {
    this.useOverlayBase = Boolean(flag);
    this.requestRender();
  }

  setLayerVisibility(layerKey, visible) {
    if (Object.prototype.hasOwnProperty.call(this.layers, layerKey)) {
      this.layers[layerKey] = Boolean(visible);
      this.requestRender();
    }
  }

  setImages({ rgbUrl = '', depthUrl = '', overlayUrl = '' }) {
    this._loadImageSlot('rgb', rgbUrl);
    this._loadImageSlot('depth', depthUrl);
    this._loadImageSlot('overlay', overlayUrl);
  }

  _loadImageSlot(slot, url) {
    const cleanUrl = url || '';
    if (this.imageUrls[slot] === cleanUrl && this.images[slot]) {
      return;
    }
    this.imageUrls[slot] = cleanUrl;
    if (!cleanUrl) {
      this.images[slot] = null;
      this.requestRender();
      return;
    }
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      // 防止旧请求覆盖新请求
      if (this.imageUrls[slot] !== cleanUrl) return;
      this.images[slot] = img;
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        const changed =
          this.imageDims.width !== img.naturalWidth ||
          this.imageDims.height !== img.naturalHeight;
        this.imageDims = { width: img.naturalWidth, height: img.naturalHeight };
        if (changed) {
          this.resetView();
          return;
        }
      }
      this.requestRender();
    };
    img.onerror = () => {
      if (this.imageUrls[slot] !== cleanUrl) return;
      this.images[slot] = null;
      this.requestRender();
    };
    img.src = cleanUrl;
  }

  setRecognitionData({ centerlines = [], candidates = [], selectedCandidateId = null }) {
    this.centerlines = Array.isArray(centerlines) ? centerlines : [];
    this.candidates = Array.isArray(candidates) ? candidates : [];
    this.selectedCandidateId = selectedCandidateId;
    this.requestRender();
  }

  setSelectedCandidate(candidateId) {
    this.selectedCandidateId = candidateId || null;
    this.requestRender();
  }

  resetView() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    if (this.callbacks.onZoomChange) {
      this.callbacks.onZoomChange(100);
    }
    this.requestRender();
  }

  zoomBy(factor, anchorCssX = null, anchorCssY = null) {
    const nextZoom = clamp(this.zoom * factor, this.minZoom, this.maxZoom);
    if (Math.abs(nextZoom - this.zoom) < 1e-4) return;

    const panes = this._computePanes();
    const targetPane =
      anchorCssX !== null && anchorCssY !== null
        ? this._paneAt(anchorCssX, anchorCssY, panes) || panes[0]
        : panes[0];

    if (targetPane && anchorCssX !== null && anchorCssY !== null) {
      const imgBefore = this._screenToImage(anchorCssX, anchorCssY, targetPane);
      this.zoom = nextZoom;
      const scaleAfter = targetPane.baseScale * this.zoom;
      const cx = targetPane.x + targetPane.w / 2;
      const cy = targetPane.y + targetPane.h / 2;
      // 保持光标下图像像素位置不变
      const desiredOffsetX = (anchorCssX - cx) / scaleAfter;
      const desiredOffsetY = (anchorCssY - cy) / scaleAfter;
      this.panX = desiredOffsetX - (imgBefore.x - this.imageDims.width / 2);
      this.panY = desiredOffsetY - (imgBefore.y - this.imageDims.height / 2);
    } else {
      this.zoom = nextZoom;
    }

    if (this.callbacks.onZoomChange) {
      this.callbacks.onZoomChange(Math.round(this.zoom * 100));
    }
    this.requestRender();
  }

  requestRender() {
    if (this._rafId !== null) return;
    this._rafId = window.requestAnimationFrame(() => {
      this._rafId = null;
      this.render();
    });
  }

  _computePanes() {
    const w = this.cssWidth || 640;
    const h = this.cssHeight || 400;
    const iw = this.imageDims.width || 1280;
    const ih = this.imageDims.height || 800;

    if (this.mode === 'split') {
      const gap = 4;
      const halfW = Math.floor((w - gap) / 2);
      const baseScale = Math.min((halfW - 12) / iw, (h - 12) / ih);
      return [
        { kind: 'grasp', label: 'RGB / 抓取叠加', x: 0, y: 0, w: halfW, h, baseScale },
        { kind: 'depth', label: '对齐深度伪彩图', x: halfW + gap, y: 0, w: w - halfW - gap, h, baseScale },
      ];
    }

    const baseScale = Math.min((w - 16) / iw, (h - 16) / ih);
    return [{ kind: this.mode, label: '', x: 0, y: 0, w, h, baseScale }];
  }

  _paneAt(cssX, cssY, panes) {
    for (const p of panes) {
      if (cssX >= p.x && cssX <= p.x + p.w && cssY >= p.y && cssY <= p.y + p.h) {
        return p;
      }
    }
    return null;
  }

  _imageToScreen(imgX, imgY, pane) {
    const scale = pane.baseScale * this.zoom;
    const cx = pane.x + pane.w / 2;
    const cy = pane.y + pane.h / 2;
    return {
      x: cx + (imgX - this.imageDims.width / 2 + this.panX) * scale,
      y: cy + (imgY - this.imageDims.height / 2 + this.panY) * scale,
      scale,
    };
  }

  _screenToImage(cssX, cssY, pane) {
    const scale = pane.baseScale * this.zoom;
    const cx = pane.x + pane.w / 2;
    const cy = pane.y + pane.h / 2;
    return {
      x: (cssX - cx) / scale + this.imageDims.width / 2 - this.panX,
      y: (cssY - cy) / scale + this.imageDims.height / 2 - this.panY,
    };
  }

  _bindEvents() {
    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        this.zoomBy(factor, cx, cy);
      },
      { passive: false }
    );

    this.canvas.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      this.isDragging = true;
      this.dragMoved = false;
      this.dragStartClientX = e.clientX;
      this.dragStartClientY = e.clientY;
      this.dragStartPanX = this.panX;
      this.dragStartPanY = this.panY;
      this.canvas.style.cursor = 'grabbing';
    });

    window.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const cssX = e.clientX - rect.left;
      const cssY = e.clientY - rect.top;
      const inside = cssX >= 0 && cssY >= 0 && cssX <= rect.width && cssY <= rect.height;

      if (this.isDragging) {
        const dx = e.clientX - this.dragStartClientX;
        const dy = e.clientY - this.dragStartClientY;
        if (Math.hypot(dx, dy) > 3) {
          this.dragMoved = true;
        }
        const panes = this._computePanes();
        const scale = (panes[0]?.baseScale || 1) * this.zoom;
        this.panX = this.dragStartPanX + dx / scale;
        this.panY = this.dragStartPanY + dy / scale;
        this.requestRender();
        return;
      }

      if (!inside) return;

      const panes = this._computePanes();
      const pane = this._paneAt(cssX, cssY, panes);
      if (!pane) return;

      // 候选命中检测（仅在非纯深度面板）
      let nextHovered = null;
      if (pane.kind === 'grasp') {
        nextHovered = this._hitTestCandidate(cssX, cssY);
      }
      if (nextHovered !== this.hoveredCandidateId) {
        this.hoveredCandidateId = nextHovered;
        this.requestRender();
      }
      this.canvas.style.cursor = nextHovered ? 'pointer' : 'crosshair';

      const imgPt = this._screenToImage(cssX, cssY, pane);
      const u = Math.floor(imgPt.x);
      const v = Math.floor(imgPt.y);
      const inBounds = u >= 0 && v >= 0 && u < this.imageDims.width && v < this.imageDims.height;

      if (inBounds) {
        this.pointerImagePos = { u, v, pane: pane.kind };
        if (this.mode === 'split') {
          this.requestRender();
        }
        if (this.callbacks.onPointerImageMove) {
          this.callbacks.onPointerImageMove({
            u,
            v,
            pane: pane.kind,
            clientX: e.clientX,
            clientY: e.clientY,
          });
        }
      } else {
        if (this.pointerImagePos !== null) {
          this.pointerImagePos = null;
          if (this.mode === 'split') this.requestRender();
        }
        if (this.callbacks.onPointerImageMove) {
          this.callbacks.onPointerImageMove(null);
        }
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (!this.isDragging) return;
      this.isDragging = false;
      this.canvas.style.cursor = 'crosshair';

      if (!this.dragMoved) {
        const rect = this.canvas.getBoundingClientRect();
        const cssX = e.clientX - rect.left;
        const cssY = e.clientY - rect.top;
        const hit = this._hitTestCandidate(cssX, cssY);
        if (hit && this.callbacks.onSelectCandidate) {
          this.callbacks.onSelectCandidate(hit);
        }
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      if (!this.isDragging) {
        this.pointerImagePos = null;
        this.hoveredCandidateId = null;
        if (this.callbacks.onPointerImageMove) {
          this.callbacks.onPointerImageMove(null);
        }
        this.requestRender();
      }
    });

    this.canvas.addEventListener('dblclick', () => {
      this.resetView();
    });
  }

  _hitTestCandidate(cssX, cssY) {
    let bestId = null;
    let bestDist = 26; // 点击容差半径（CSS像素）
    for (const t of this._hitTargets) {
      const d = Math.hypot(cssX - t.x, cssY - t.y);
      if (d < bestDist) {
        bestDist = d;
        bestId = t.id;
      }
    }
    return bestId;
  }

  render() {
    const ctx = this.ctx;
    if (!ctx) return;
    const dpr = this.dpr || 1;
    const w = this.cssWidth || 640;
    const h = this.cssHeight || 400;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 深色工控背景网格
    ctx.fillStyle = '#090d12';
    ctx.fillRect(0, 0, w, h);

    this._hitTargets = [];
    const panes = this._computePanes();

    for (const pane of panes) {
      this._renderPane(ctx, pane);
    }

    // 分屏分隔线
    if (this.mode === 'split' && panes.length === 2) {
      ctx.fillStyle = '#263344';
      ctx.fillRect(panes[0].x + panes[0].w, 0, 4, h);
    }

    ctx.restore();
  }

  _renderPane(ctx, pane) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(pane.x, pane.y, pane.w, pane.h);
    ctx.clip();

    // 选择底图
    let img = null;
    if (pane.kind === 'depth') {
      img = this.images.depth;
    } else if (pane.kind === 'grasp') {
      img = this.useOverlayBase && this.images.overlay ? this.images.overlay : this.images.rgb || this.images.overlay;
    } else {
      img = this.images.rgb;
    }

    const topLeft = this._imageToScreen(0, 0, pane);
    const drawW = this.imageDims.width * topLeft.scale;
    const drawH = this.imageDims.height * topLeft.scale;

    if (img) {
      ctx.imageSmoothingEnabled = this.zoom < 3.0;
      ctx.drawImage(img, topLeft.x, topLeft.y, drawW, drawH);
      // 图像边界微边框
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
      ctx.lineWidth = 1;
      ctx.strokeRect(topLeft.x, topLeft.y, drawW, drawH);
    } else {
      // 无图占位提示
      ctx.fillStyle = '#0e141c';
      ctx.fillRect(pane.x + 12, pane.y + 12, pane.w - 24, pane.h - 24);
      ctx.strokeStyle = '#1f2b3a';
      ctx.setLineDash([6, 6]);
      ctx.strokeRect(pane.x + 12, pane.y + 12, pane.w - 24, pane.h - 24);
      ctx.setLineDash([]);
      ctx.fillStyle = '#64748b';
      ctx.font = '13px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const msg =
        pane.kind === 'depth'
          ? '暂无对齐深度图（请先选择快照或执行拍照采图）'
          : '暂无图像（请先选择历史快照 / 识别目录或执行拍照采图）';
      ctx.fillText(msg, pane.x + pane.w / 2, pane.y + pane.h / 2);
    }

    // 抓取矢量叠加层
    if (pane.kind === 'grasp') {
      this._renderGraspVectors(ctx, pane);
    }

    // 分屏模式下联动十字光标
    if (this.mode === 'split' && this.pointerImagePos) {
      const p = this._imageToScreen(this.pointerImagePos.u + 0.5, this.pointerImagePos.v + 0.5, pane);
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(p.x - 10, p.y);
      ctx.lineTo(p.x + 10, p.y);
      ctx.moveTo(p.x, p.y - 10);
      ctx.lineTo(p.x, p.y + 10);
      ctx.stroke();
    }

    // 分屏角标
    if (pane.label) {
      ctx.fillStyle = 'rgba(11, 15, 20, 0.8)';
      ctx.fillRect(pane.x + 8, pane.y + 8, 128, 22);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.lineWidth = 1;
      ctx.strokeRect(pane.x + 8, pane.y + 8, 128, 22);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(pane.label, pane.x + 15, pane.y + 19);
    }

    ctx.restore();
  }

  _renderGraspVectors(ctx, pane) {
    // 1. 中心线图层
    if (this.layers.centerline && this.centerlines.length > 0) {
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const poly of this.centerlines) {
        if (!Array.isArray(poly) || poly.length < 2) continue;
        // 暗色底边增强对比度
        ctx.beginPath();
        for (let i = 0; i < poly.length; i++) {
          const pt = this._imageToScreen(poly[i][0], poly[i][1], pane);
          if (i === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.65)';
        ctx.lineWidth = 3.6;
        ctx.stroke();

        ctx.strokeStyle = '#f5b82e';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }

    // 2. 候选目标（先画未选中的，再画选中的置顶）
    const ordered = [...this.candidates].sort((a, b) => {
      const aSel = a.candidate_id === this.selectedCandidateId ? 1 : 0;
      const bSel = b.candidate_id === this.selectedCandidateId ? 1 : 0;
      return aSel - bSel;
    });

    for (const cand of ordered) {
      const cid = cand.candidate_id || '?';
      const isSelected = cid === this.selectedCandidateId;
      const isHovered = cid === this.hoveredCandidateId;
      const hasBlockers =
        Array.isArray(cand.readiness_blockers) && cand.readiness_blockers.length > 0;
      const isReady = cand.status === 'base_frame_preview_ready' && !hasBlockers;

      const bxy = cand.boundary_xy || cand.boundary_input_xy;
      const gxy = cand.grasp_xy_preview;
      const bPt = Array.isArray(bxy) && bxy.length >= 2 ? this._imageToScreen(bxy[0], bxy[1], pane) : null;
      const gPt = Array.isArray(gxy) && gxy.length >= 2 ? this._imageToScreen(gxy[0], gxy[1], pane) : null;

      if (gPt) {
        this._hitTargets.push({ id: cid, x: gPt.x, y: gPt.y });
      } else if (bPt) {
        this._hitTargets.push({ id: cid, x: bPt.x, y: bPt.y });
      }

      const alpha = isSelected || isHovered || !this.selectedCandidateId ? 1.0 : 0.6;
      ctx.save();
      ctx.globalAlpha = alpha;

      // 选中脉冲外圈
      if (gPt && (isSelected || isHovered)) {
        ctx.beginPath();
        ctx.arc(gPt.x, gPt.y, isSelected ? 22 : 18, 0, Math.PI * 2);
        ctx.strokeStyle = isSelected ? '#38bdf8' : 'rgba(56, 189, 248, 0.6)';
        ctx.lineWidth = isSelected ? 2.2 : 1.5;
        ctx.setLineDash(isSelected ? [] : [4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // 交界点 -> 抓取中心 偏移连接虚线
      if (this.layers.boundary && this.layers.grasp && bPt && gPt) {
        ctx.beginPath();
        ctx.moveTo(bPt.x, bPt.y);
        ctx.lineTo(gPt.x, gPt.y);
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
        ctx.lineWidth = 3.2;
        ctx.stroke();

        ctx.strokeStyle = '#fde047';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // 方向矢量（线身切线 + 夹爪闭合双箭头）
      if (this.layers.directions && gPt) {
        const { tangent, closing } = resolveCandidateVectors2D(cand);

        if (tangent) {
          const tLen = isSelected ? 36 : 26;
          ctx.beginPath();
          ctx.moveTo(gPt.x - tangent[0] * tLen, gPt.y - tangent[1] * tLen);
          ctx.lineTo(gPt.x + tangent[0] * tLen, gPt.y + tangent[1] * tLen);
          ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
          ctx.lineWidth = 3.4;
          ctx.stroke();

          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 1.6;
          ctx.setLineDash([5, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        if (closing) {
          const cLen = isSelected ? 34 : 24;
          const x1 = gPt.x - closing[0] * cLen;
          const y1 = gPt.y - closing[1] * cLen;
          const x2 = gPt.x + closing[0] * cLen;
          const y2 = gPt.y + closing[1] * cLen;

          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
          ctx.lineWidth = 4.2;
          ctx.stroke();

          ctx.strokeStyle = '#22d3ee';
          ctx.lineWidth = 2.2;
          ctx.stroke();

          // 夹爪向内闭合双箭头（指向抓取中心）
          ctx.fillStyle = '#22d3ee';
          const tipOffset = isSelected ? 10 : 8;
          drawArrowHead(
            ctx,
            gPt.x - closing[0] * tipOffset,
            gPt.y - closing[1] * tipOffset,
            closing[0],
            closing[1],
            isSelected ? 8 : 6.5
          );
          drawArrowHead(
            ctx,
            gPt.x + closing[0] * tipOffset,
            gPt.y + closing[1] * tipOffset,
            -closing[0],
            -closing[1],
            isSelected ? 8 : 6.5
          );
        }
      }

      // 金属/绝缘交界点（粉色）
      if (this.layers.boundary && bPt) {
        ctx.beginPath();
        ctx.arc(bPt.x, bPt.y, isSelected ? 6.5 : 5, 0, Math.PI * 2);
        ctx.fillStyle = '#ff4fa3';
        ctx.fill();
        ctx.strokeStyle = '#090d12';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // 3D 抓取中心投影（绿色十字 + 实心圆点）
      if (this.layers.grasp && gPt) {
        const r = isSelected ? 9 : 7;
        ctx.strokeStyle = '#090d12';
        ctx.lineWidth = 3.8;
        ctx.beginPath();
        ctx.moveTo(gPt.x - r, gPt.y);
        ctx.lineTo(gPt.x + r, gPt.y);
        ctx.moveTo(gPt.x, gPt.y - r);
        ctx.lineTo(gPt.x, gPt.y + r);
        ctx.stroke();

        ctx.strokeStyle = '#2ee68a';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gPt.x - r, gPt.y);
        ctx.lineTo(gPt.x + r, gPt.y);
        ctx.moveTo(gPt.x, gPt.y - r);
        ctx.lineTo(gPt.x, gPt.y + r);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(gPt.x, gPt.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = '#2ee68a';
        ctx.fill();
      }

      // 候选 ID 标牌
      if (this.layers.labels && (gPt || bPt)) {
        const anchor = gPt || bPt;
        const tagText =
          cand.closing_angle_deg != null
            ? `${cid} · ${Number(cand.closing_angle_deg).toFixed(1)}°`
            : `${cid}`;
        ctx.font = isSelected
          ? '700 12px ui-monospace, SFMono-Regular, monospace'
          : '600 11px ui-monospace, SFMono-Regular, monospace';
        const metrics = ctx.measureText(tagText);
        const padX = 7;
        const boxW = metrics.width + padX * 2 + 10;
        const boxH = 20;
        const bx = anchor.x + 12;
        const by = anchor.y - 26;

        ctx.fillStyle = isSelected ? 'rgba(14, 116, 144, 0.94)' : 'rgba(15, 23, 42, 0.88)';
        ctx.strokeStyle = isSelected ? '#38bdf8' : isReady ? '#22c55e' : '#ef4444';
        ctx.lineWidth = isSelected ? 1.8 : 1.2;

        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(bx, by, boxW, boxH, 4);
        } else {
          ctx.rect(bx, by, boxW, boxH);
        }
        ctx.fill();
        ctx.stroke();

        // 状态小圆点
        ctx.beginPath();
        ctx.arc(bx + 7, by + boxH / 2, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = isReady ? '#22c55e' : hasBlockers ? '#ef4444' : '#f59e0b';
        ctx.fill();

        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(tagText, bx + 14, by + boxH / 2 + 0.5);
      }

      ctx.restore();
    }
  }
}
