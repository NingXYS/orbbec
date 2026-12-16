/**
 * Piper X 线材视觉抓取与装配 Web 上位机前端主控（纯 ES Module，零外部依赖）
 *
 * 与后端 Starlette + Uvicorn REST API 及原生 SSE (/api/events) 100% 对齐。
 */

import { VisionCanvasViewer } from '/static/canvas_viewer.js';

const MAX_LOG_LINES = 600;
const DEPTH_QUERY_MIN_INTERVAL_MS = 55;

const $ = (id) => document.getElementById(id);

function diagLevel(obj) {
  return String(obj?.level || '').trim().toLowerCase();
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtNum(v, digits = 1) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}

function fmtVec3(arr, digits = 1, suffix = '') {
  if (!Array.isArray(arr) || arr.length < 3) return '—';
  return `[${fmtNum(arr[0], digits)}, ${fmtNum(arr[1], digits)}, ${fmtNum(arr[2], digits)}]${suffix}`;
}

function fmtJoints6(arr) {
  if (!Array.isArray(arr) || arr.length < 6) return '—';
  return arr.slice(0, 6).map((v) => fmtNum(v, 1)).join(', ');
}

function fmtTimeShort(isoOrEpoch) {
  if (!isoOrEpoch) return '—';
  if (typeof isoOrEpoch === 'number') {
    const d = new Date(isoOrEpoch > 1e12 ? isoOrEpoch : isoOrEpoch * 1000);
    return Number.isNaN(d.getTime()) ? '—' : d.toTimeString().slice(0, 8);
  }
  const s = String(isoOrEpoch);
  return s.length > 19 ? s.slice(0, 19).replace('T', ' ') : s;
}

/* ==================== 全局应用状态 ==================== */
const state = {
  sseConnected: false,
  status: null, // { can0, driver, telemetry, task, poses, safety }
  poses: { start_pose: null, assembly_target: null, assembly_fixtures: [] },
  assemblyMode: 'fixed', // 'fixed' | 'fixture'（若存在有效工位首次加载会自动切到 'fixture'）
  assemblyModeUserChosen: false,
  selectedFixtureId: '',
  selectedSlotId: 'row0_col0',

  mode: 'step', // 'step' | 'auto'
  switches: {
    use_assembly: true,
    release_after_assembly: false,
    return_to_start: false,
  },

  snapshots: [],
  recognitions: [],
  reports: [],

  selectedSnapshotId: '',
  selectedRecognitionId: '',
  selectedCandidateId: '',
  selectedReportId: '',

  currentRecognition: null,
  currentDepthMeta: null,
  currentReport: null,

  viewMode: 'grasp',
  logAutoScroll: true,
  logLines: [],

  // 深度查询节流状态
  depthQuery: {
    lastSentAt: 0,
    timerId: null,
    pending: null,
    lastResult: null,
    abortCtrl: null,
    lastReqKey: '',
  },
};

let viewer = null;
let eventSource = null;
let pendingLogEntries = [];
let logFlushTimerId = null;
let telemetryRafId = null;
let lastGateSig = '';

/* ==================== HTTP 工具 ==================== */
async function apiGet(url, options = {}) {
  const res = await fetch(url, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: options.signal,
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = { ok: false, error: `HTTP ${res.status}` };
  }
  if (!res.ok) {
    const err = new Error(data?.error || data?.message || `请求失败 (${res.status})`);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

async function apiPost(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = { ok: false, error: `HTTP ${res.status}` };
  }
  if (!res.ok || data?.ok === false) {
    const blockers = Array.isArray(data?.blockers) && data.blockers.length
      ? ` [${data.blockers.join(', ')}]`
      : '';
    const err = new Error((data?.error || data?.message || `操作失败 (${res.status})`) + blockers);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

/* ==================== Toast & 弹窗 ==================== */
function showToast(message, level = 'info', durationMs = 4200) {
  const stack = $('toast-stack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${level}`;
  el.textContent = message;
  stack.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, durationMs);
}

function openModal({ title, bodyHtml, buttons = [] }) {
  $('modal-title').textContent = title;
  $('modal-body').innerHTML = bodyHtml;
  const footer = $('modal-footer');
  footer.innerHTML = '';

  for (const btnCfg of buttons) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `btn ${btnCfg.className || ''}`;
    btn.textContent = btnCfg.label;
    if (btnCfg.id) btn.id = btnCfg.id;
    if (btnCfg.disabled) btn.disabled = true;
    btn.addEventListener('click', async () => {
      if (btnCfg.onClick) {
        const keepOpen = await btnCfg.onClick(btn);
        if (keepOpen === true) return;
      }
      closeModal();
    });
    footer.appendChild(btn);
  }

  $('modal-backdrop').classList.add('open');
}

function closeModal() {
  $('modal-backdrop').classList.remove('open');
}

/* ==================== 顶部状态栏渲染 ==================== */
function setPill(pillId, textId, level, text) {
  const pill = $(pillId);
  const span = $(textId);
  if (!pill || !span) return;
  pill.classList.remove('ok', 'warn', 'err', 'info');
  if (level) pill.classList.add(level);
  span.textContent = text;
}

function renderTopbar() {
  const st = state.status;
  if (!st) return;

  const { can0, driver, telemetry, safety } = st;

  if (safety?.bind_host) {
    const connText = state.sseConnected ? 'SSE 实时已连' : 'SSE 重连中…';
    $('connection-sub').textContent = `${safety.bind_host}:${safety.bind_port} · ${connText}`;
  }

  // 1. can0 徽标
  if (can0) {
    if (can0.exists && can0.up) {
      const br = can0.bitrate ? ` ${Math.round(can0.bitrate / 1000)}k` : '';
      setPill('pill-can0', 'pill-can0-text', 'ok', `can0: UP${br}`);
    } else if (can0.exists) {
      setPill('pill-can0', 'pill-can0-text', 'err', `can0: ${can0.state || 'DOWN'} (点此配置)`);
    } else {
      setPill('pill-can0', 'pill-can0-text', 'err', 'can0: 未检测到 (点此查看)');
    }
  }

  // 2. 官方驱动 + MoveIt 状态
  if (driver) {
    const rvizChk = $('chk-rviz');
    const rvizWrap = $('rviz-toggle-wrap');
    if (driver.use_rviz_supported === false) {
      rvizChk.disabled = true;
      rvizWrap.title = '当前官方 launch 不支持关闭 RViz（仅只读显示）';
    } else {
      rvizChk.disabled = Boolean(driver.running);
      rvizWrap.title = '启动官方驱动时是否显示 RViz 窗口';
    }

    const activeRun = Boolean(driver.running || driver.external_driver_running);
    if (driver.running && driver.managed) {
      setPill('pill-driver', 'pill-driver-text', 'ok', `驱动/MoveIt: 运行中 (PID ${driver.pid || '?'})`);
    } else if (driver.external_driver_running) {
      setPill('pill-driver', 'pill-driver-text', 'warn', '驱动/MoveIt: 外部运行中');
    } else if (driver.lock_held) {
      setPill('pill-driver', 'pill-driver-text', 'warn', '驱动/MoveIt: 锁被占用');
    } else {
      setPill('pill-driver', 'pill-driver-text', '', '驱动/MoveIt: 离线');
    }

    $('btn-driver-start').disabled = activeRun || Boolean(driver.lock_held);
    $('btn-driver-stop').disabled = !(driver.running && driver.managed);
  }

  // 3. 机械臂连接 / 使能 / 示教 / 诊断徽标
  const tel = telemetry || {};
  const online = Boolean(tel.online);
  const armSt = tel.arm_status || {};
  const gripper = tel.gripper || {};
  const motors = Array.isArray(tel.motors) ? tel.motors : [];

  if (!online) {
    setPill('pill-arm', 'pill-arm-text', '', '机械臂: 离线');
    setPill('pill-teach', 'pill-teach-text', '', '模式: 离线');
    setPill('pill-diag', 'pill-diag-text', '', '诊断: 离线');
  } else {
    if (tel.enabled === true) {
      setPill('pill-arm', 'pill-arm-text', 'ok', '机械臂: 已使能');
    } else if (tel.enabled === false) {
      setPill('pill-arm', 'pill-arm-text', 'warn', '机械臂: 未使能');
    } else {
      setPill('pill-arm', 'pill-arm-text', 'info', '机械臂: 在线');
    }

    if (armSt.in_teach_mode) {
      setPill('pill-teach', 'pill-teach-text', 'warn', `示教中 (${armSt.teach_status_label || armSt.teach_status})`);
    } else {
      setPill('pill-teach', 'pill-teach-text', 'ok', `模式: ${armSt.ctrl_mode_label || 'CAN正常'}`);
    }

    const motorErrors = motors.filter((m) => diagLevel(m) === 'error' || (Array.isArray(m.faults) && m.faults.length > 0));
    const gripperErr = diagLevel(gripper) === 'error' || (Array.isArray(gripper.faults) && gripper.faults.length > 0);
    const armErr = diagLevel(armSt) === 'error';

    if (motorErrors.length > 0 || gripperErr || armErr) {
      setPill('pill-diag', 'pill-diag-text', 'err', `诊断: 故障 (${motorErrors.length + (gripperErr ? 1 : 0) + (armErr ? 1 : 0)})`);
    } else if (diagLevel(armSt) === 'warn' || diagLevel(gripper) === 'warn' || (Array.isArray(tel.warnings) && tel.warnings.length > 0)) {
      setPill('pill-diag', 'pill-diag-text', 'warn', '诊断: 警告');
    } else {
      setPill('pill-diag', 'pill-diag-text', 'ok', '诊断: 正常');
    }
  }

  // 使能/失能/唤醒夹爪按钮可用性（需在线且非任务运行中）
  const taskRunning = Boolean(st.task?.running);
  $('btn-arm-enable').disabled = !online || taskRunning;
  $('btn-arm-disable').disabled = !online || taskRunning;

  const wakeBtn = $('btn-wake-gripper');
  if (wakeBtn) {
    const canWake = online && !taskRunning && tel.enabled === true && !armSt.in_teach_mode;
    wakeBtn.disabled = !canWake;
    if (canWake && gripper.enabled === false) {
      wakeBtn.className = 'btn btn-warn btn-sm';
      wakeBtn.title = '当前夹爪未使能：点击按官方流程短时开启控制门控发送 50mm 开口唤醒夹爪';
    } else {
      wakeBtn.className = 'btn btn-ghost btn-sm';
      wakeBtn.title = '按官方手册短时开控制门控发送 50mm 开口唤醒夹爪（需机械臂已使能且退出示教）';
    }
  }
}

function getAssemblyFixtures() {
  return Array.isArray(state.poses?.assembly_fixtures) ? state.poses.assembly_fixtures : [];
}

function getSelectedFixture() {
  const list = getAssemblyFixtures();
  if (!list.length) return null;
  return list.find((f) => f.fixture_id === state.selectedFixtureId) || list[0];
}

function getSelectedFixtureSlot() {
  const fx = getSelectedFixture();
  if (!fx || !Array.isArray(fx.slots) || !fx.slots.length) return null;
  return fx.slots.find((s) => s.slot_id === state.selectedSlotId) || fx.slots[0];
}

function getAssemblyRequestPayload() {
  if (!state.switches.use_assembly) {
    return { use_assembly: false };
  }
  if (state.assemblyMode === 'fixture') {
    const fx = getSelectedFixture();
    const sl = getSelectedFixtureSlot();
    return {
      use_assembly: true,
      assembly_mode: 'fixture',
      fixture_id: fx ? fx.fixture_id : state.selectedFixtureId || null,
      slot_id: sl ? sl.slot_id : state.selectedSlotId || 'row0_col0',
    };
  }
  return {
    use_assembly: true,
    assembly_mode: 'fixed',
  };
}

function renderFixtureCard() {
  const fixtures = getAssemblyFixtures();
  const selFx = $('sel-fixture');
  const selSlot = $('sel-fixture-slot');
  const badge = $('badge-fixture-homing');
  const btnPlan = $('btn-home-fixture-plan');
  const btnExec = $('btn-home-fixture-exec');
  const btnTeachSlot = $('btn-teach-fixture-slot');
  const btnSaveOff = $('btn-save-fixture-offset');
  const btnResetOff = $('btn-reset-fixture-offset');
  const inDx = $('fx-fine-dx');
  const inDy = $('fx-fine-dy');
  const inDz = $('fx-fine-dz');
  const fineLabel = $('fx-fine-offset');
  if (!selFx || !selSlot || !badge) return;

  const taskRunning = Boolean(state.status?.task?.running);
  const online = Boolean(state.status?.telemetry?.online);
  const inTeach = Boolean(state.status?.telemetry?.arm_status?.in_teach_mode);
  const enabled = state.status?.telemetry?.enabled === true;

  // 若存在有效工位且用户尚未手动切模式，优先展示视觉归零工位模式
  if (!state.assemblyModeUserChosen) {
    const anyValid = fixtures.some((f) => f.valid && Array.isArray(f.slots) && f.slots.length > 0);
    state.assemblyMode = anyValid ? 'fixture' : 'fixed';
  }

  if (!fixtures.length) {
    state.selectedFixtureId = '';
    state.selectedSlotId = 'row0_col0';
    selFx.innerHTML = '<option value="">无已建档工位</option>';
    selSlot.innerHTML = '<option value="">—</option>';
    selFx.disabled = true;
    selSlot.disabled = true;
    badge.className = 'badge';
    badge.textContent = '未建档';
    $('fx-homed-at').textContent = '请先运行 teach_assembly_fixture.sh 建档';
    $('fx-residual').textContent = '—';
    $('fx-shift').textContent = '—';
    $('fx-insertion').textContent = '—';
    $('fx-slot-tcp').textContent = '—';
    if (fineLabel) fineLabel.textContent = '—';
    if (btnPlan) btnPlan.disabled = true;
    if (btnExec) btnExec.disabled = true;
    if (btnTeachSlot) btnTeachSlot.disabled = true;
    if (btnSaveOff) btnSaveOff.disabled = true;
    if (btnResetOff) btnResetOff.disabled = true;
    if (inDx) inDx.disabled = true;
    if (inDy) inDy.disabled = true;
    if (inDz) inDz.disabled = true;
    return;
  }

  if (!fixtures.some((f) => f.fixture_id === state.selectedFixtureId)) {
    state.selectedFixtureId = fixtures[0].fixture_id;
  }
  const fx = getSelectedFixture();

  const fxHtml = fixtures
    .map((f) => {
      const ids = f.charuco?.marker_ids;
      const idRange = Array.isArray(ids) && ids.length ? ` (ID ${ids[0]}-${ids[ids.length - 1]})` : '';
      return `<option value="${escapeHtml(f.fixture_id)}">${escapeHtml(f.fixture_id + idRange)}</option>`;
    })
    .join('');
  if (selFx.dataset.sig !== fxHtml) {
    selFx.innerHTML = fxHtml;
    selFx.dataset.sig = fxHtml;
  }
  selFx.value = fx.fixture_id;
  selFx.disabled = taskRunning;

  const slots = Array.isArray(fx.slots) ? fx.slots : [];
  if (slots.length > 0) {
    if (!slots.some((s) => s.slot_id === state.selectedSlotId)) {
      state.selectedSlotId = slots[0].slot_id;
    }
    const slHtml = slots
      .map((s) => `<option value="${escapeHtml(s.slot_id)}">${escapeHtml(s.slot_id)}</option>`)
      .join('');
    if (selSlot.dataset.sig !== slHtml) {
      selSlot.innerHTML = slHtml;
      selSlot.dataset.sig = slHtml;
    }
    selSlot.value = state.selectedSlotId;
    selSlot.disabled = taskRunning;
  } else {
    state.selectedSlotId = '';
    selSlot.innerHTML = '<option value="">未示教孔位</option>';
    selSlot.dataset.sig = '';
    selSlot.disabled = true;
  }

  const slot = getSelectedFixtureSlot();
  const lh = fx.latest_homing || {};
  if (!fx.valid) {
    badge.className = 'badge err';
    badge.textContent = '配置无效';
    $('fx-homed-at').textContent = fx.error || '校验失败';
    $('fx-residual').textContent = '—';
    $('fx-shift').textContent = '—';
    $('fx-insertion').textContent = '—';
    $('fx-slot-tcp').textContent = '—';
  } else if (lh.converged) {
    badge.className = 'badge ok';
    badge.textContent = `已收敛 · ${fmtNum(lh.mean_corner_error_px, 2)}px`;
    $('fx-homed-at').textContent = fmtTimeShort(lh.homed_at);
    $('fx-residual').textContent = `mean ${fmtNum(lh.mean_corner_error_px, 3)} / max ${fmtNum(lh.max_corner_error_px, 3)} px (${lh.iterations || 0}步)`;
    $('fx-shift').textContent = `平移 ${fmtNum(lh.board_shift_mm, 2)} mm / 旋转 ${fmtNum(lh.board_rot_deg, 2)}°`;
  } else {
    badge.className = 'badge warn';
    badge.textContent = '未归零';
    $('fx-homed-at').textContent = '尚未执行视觉归零';
    $('fx-residual').textContent = '—';
    $('fx-shift').textContent = '—';
  }

  if (fx.valid && slot?.insertion) {
    const ins = slot.insertion;
    const aSign = ins.approach_direction < 0 ? '-' : '+';
    const rSign = ins.retract_direction < 0 ? '-' : '+';
    $('fx-insertion').textContent = `${ins.approach_frame} ${aSign}${String(ins.approach_axis || 'y').toUpperCase()} ${fmtNum((ins.approach_distance_m || 0) * 1000, 0)}mm / ${rSign}${String(ins.retract_axis || 'z').toUpperCase()} ${fmtNum((ins.retract_distance_m || 0) * 1000, 0)}mm`;
    $('fx-slot-tcp').textContent = slot.tcp_xyz_mm ? fmtVec3(slot.tcp_xyz_mm, 1, ' mm') : '归零后计算';
    const fineMm = Array.isArray(slot.fine_offset_tool_m) && slot.fine_offset_tool_m.length === 3
      ? slot.fine_offset_tool_m.map((v) => Number(v || 0) * 1000)
      : [0, 0, 0];
    if (fineLabel) {
      fineLabel.textContent = `[${fineMm.map((v) => v.toFixed(1)).join(', ')}] mm (link6)`;
    }
    const sig = `${fx.fixture_id}:${slot.slot_id}:${fineMm.map((v) => v.toFixed(3)).join(',')}`;
    const box = $('fixture-fine-offset-box');
    const activeEl = document.activeElement;
    const editingFine = activeEl === inDx || activeEl === inDy || activeEl === inDz;
    if (box && box.dataset.sig !== sig && !editingFine) {
      if (inDx) inDx.value = fineMm[0].toFixed(1);
      if (inDy) inDy.value = fineMm[1].toFixed(1);
      if (inDz) inDz.value = fineMm[2].toFixed(1);
      box.dataset.sig = sig;
    }
  } else if (fx.valid) {
    $('fx-insertion').textContent = '未示教孔位';
    $('fx-slot-tcp').textContent = '—';
    if (fineLabel) fineLabel.textContent = '—';
  }

  const fxValid = Boolean(fx && fx.valid);
  const hasSlot = Boolean(fxValid && slot && slot.slot_id);
  if (btnPlan) btnPlan.disabled = !fxValid || taskRunning;
  if (btnTeachSlot) {
    btnTeachSlot.disabled = !fxValid || taskRunning;
    const targetSlot = slot?.slot_id || 'row0_col0';
    btnTeachSlot.textContent = `物理拖动更新当前孔位 (${targetSlot})`;
    btnTeachSlot.title = lh.converged
      ? `基于最新归零位被动双采样更新 ${fx.fixture_id}:${targetSlot}（同时重置工具系微调为 0）`
      : `基于基准拍照位被动双采样更新 ${fx.fixture_id}:${targetSlot}`;
  }
  if (btnSaveOff) btnSaveOff.disabled = !hasSlot || taskRunning;
  if (btnResetOff) btnResetOff.disabled = !hasSlot || taskRunning;
  if (inDx) inDx.disabled = !hasSlot || taskRunning;
  if (inDy) inDy.disabled = !hasSlot || taskRunning;
  if (inDz) inDz.disabled = !hasSlot || taskRunning;
  if (btnExec) {
    btnExec.disabled = !fxValid || taskRunning || !online || inTeach || !enabled;
    if (!fxValid) {
      btnExec.title = '工位配置无效';
    } else if (!online) {
      btnExec.title = '机械臂离线，请先启动官方驱动';
    } else if (inTeach) {
      btnExec.title = '机械臂处于示教模式，请先切回 CAN 模式';
    } else if (!enabled) {
      btnExec.title = '机械臂未使能，请先点击顶部【使能】';
    } else {
      btnExec.title = '一键视觉归零当前工位（眼在手 ChArUco 闭环收敛并原子更新孔位）';
    }
  }
}

/* ==================== 左侧点位与开关渲染 ==================== */
function renderPoses() {
  renderFixtureCard();
  const sp = state.poses.start_pose;
  const ap = state.poses.assembly_target;
  const taskRunning = Boolean(state.status?.task?.running);
  const online = Boolean(state.status?.telemetry?.online);
  const inTeach = Boolean(state.status?.telemetry?.arm_status?.in_teach_mode);
  const enabled = state.status?.telemetry?.enabled === true;

  // 开始位置卡片
  const spBadge = $('badge-start-pose');
  if (sp && sp.configured && sp.valid) {
    spBadge.className = 'badge ok';
    spBadge.textContent = '已配置';
    $('sp-recorded-at').textContent = fmtTimeShort(sp.recorded_at);
    $('sp-joints').textContent = fmtJoints6(sp.joint_positions_deg);
    $('sp-flange').textContent = fmtVec3(sp.flange_pose?.position_mm, 1, ' mm');
    $('sp-tcp').textContent = fmtVec3(sp.tcp_pose?.position_mm, 1, ' mm');
  } else if (sp && sp.exists && !sp.valid) {
    spBadge.className = 'badge err';
    spBadge.textContent = '校验失败';
    $('sp-recorded-at').textContent = sp.error || '文件无效';
    $('sp-joints').textContent = '—';
    $('sp-flange').textContent = '—';
    $('sp-tcp').textContent = '—';
  } else {
    spBadge.className = 'badge warn';
    spBadge.textContent = '未配置';
    $('sp-recorded-at').textContent = '尚未示教记录';
    $('sp-joints').textContent = '—';
    $('sp-flange').textContent = '—';
    $('sp-tcp').textContent = '—';
  }

  const spReady = Boolean(sp && sp.configured && sp.valid);
  const gripperDisabled = state.status?.telemetry?.gripper?.enabled === false;
  $('btn-record-start').disabled = taskRunning;
  $('btn-plan-start').disabled = !spReady || taskRunning;
  const execStartBtn = $('btn-exec-start');
  execStartBtn.disabled = !spReady || taskRunning || !online || inTeach || !enabled || gripperDisabled;
  if (!spReady) {
    execStartBtn.title = '请先物理拖动并记录开始位置';
  } else if (!online) {
    execStartBtn.title = '机械臂离线，请先启动官方驱动';
  } else if (inTeach) {
    execStartBtn.title = '机械臂处于示教模式，请先切回 CAN 控制模式';
  } else if (!enabled) {
    execStartBtn.title = '机械臂未使能，请先点击顶部【使能】';
  } else if (gripperDisabled) {
    execStartBtn.title = '夹爪未使能：请先点击顶部【唤醒夹爪】';
  } else {
    execStartBtn.title = '向 MoveIt 发送真机回开始位指令（需二次确认）';
  }

  // 装配终点卡片
  const apBadge = $('badge-assembly-pose');
  if (ap && ap.configured && ap.valid) {
    apBadge.className = 'badge ok';
    apBadge.textContent = '已配置';
    $('ap-recorded-at').textContent = fmtTimeShort(ap.recorded_at);
    $('ap-joints').textContent = fmtJoints6(ap.joint_positions_deg);
    $('ap-flange').textContent = fmtVec3(ap.flange_pose?.position_mm, 1, ' mm');
    $('ap-tcp').textContent = fmtVec3(ap.tcp_pose?.position_mm, 1, ' mm');
    const fa = ap.final_approach;
    if (fa) {
      const sign = fa.direction < 0 ? '-' : '+';
      const distMm = Number(fa.distance_m || 0) * 1000;
      const spdMm = Number(fa.max_speed_m_s || 0) * 1000;
      $('ap-approach').textContent = `${fa.frame_id} ${sign}${String(fa.axis || 'y').toUpperCase()} ${fmtNum(distMm, 0)}mm ≤${fmtNum(spdMm, 0)}mm/s`;
    } else {
      $('ap-approach').textContent = '—';
    }
  } else {
    apBadge.className = 'badge err';
    apBadge.textContent = ap?.exists ? '校验失败' : '缺失';
    $('ap-recorded-at').textContent = ap?.error || '未找到装配配置文件';
    $('ap-joints').textContent = '—';
    $('ap-flange').textContent = '—';
    $('ap-tcp').textContent = '—';
    $('ap-approach').textContent = '—';
  }
  $('btn-record-assembly').disabled = taskRunning;

  renderWorkflowWarningsAndGates();
}

function getSelectedCandidate() {
  const cands = state.currentRecognition?.candidates || [];
  return cands.find((c) => c.candidate_id === state.selectedCandidateId) || null;
}

function computeExecutionBlockers() {
  const blockers = [];
  const taskRunning = Boolean(state.status?.task?.running);
  const tel = state.status?.telemetry || {};
  const armSt = tel.arm_status || {};
  const gripper = tel.gripper || {};
  const ctrls = tel.controllers || {};
  const sp = state.poses.start_pose;
  const ap = state.poses.assembly_target;
  const cand = getSelectedCandidate();

  if (taskRunning) blockers.push('当前已有任务正在执行中');
  if (!state.selectedRecognitionId || !state.currentRecognition) {
    blockers.push('尚未加载识别结果');
  } else if (
    state.selectedSnapshotId &&
    state.currentRecognition.linked_snapshot_id &&
    state.currentRecognition.linked_snapshot_id !== state.selectedSnapshotId
  ) {
    blockers.push(
      `识别结果属于快照 ${state.currentRecognition.linked_snapshot_id}，与当前所选快照 ${state.selectedSnapshotId} 不一致，请先重新识别`
    );
  } else if (!cand) {
    blockers.push('尚未选择候选抓取目标');
  } else {
    if (cand.status !== 'base_frame_preview_ready') {
      blockers.push(`候选 ${cand.candidate_id} 状态为 ${cand.status}（非 base_frame_preview_ready）`);
    }
    if (!cand.boundary_confirmed) {
      blockers.push(`候选 ${cand.candidate_id} 交界尚未确认`);
    }
    if (Array.isArray(cand.readiness_blockers) && cand.readiness_blockers.length > 0) {
      blockers.push(`候选阻断: ${cand.readiness_blockers.join(', ')}`);
    }
    if (cand.closing_angle_passed === false) {
      blockers.push(`闭合夹角 ${fmtNum(cand.closing_angle_deg, 1)}° 不在 85–90° 允许范围内`);
    }
  }

  if (state.switches.use_assembly) {
    if (state.assemblyMode === 'fixture') {
      const fx = getSelectedFixture();
      const sl = getSelectedFixtureSlot();
      if (!fx || !fx.valid) {
        blockers.push('已选择视觉归零工位装配，但未找到有效的工位配置');
      } else if (!fx.latest_homing?.converged) {
        blockers.push(`工位 ${fx.fixture_id} 尚未完成视觉归零收敛，请先点击【一键重定位台面】`);
      } else if (!sl) {
        blockers.push(`工位 ${fx.fixture_id} 尚未示教目标孔位`);
      }
    } else if (!(ap && ap.configured && ap.valid)) {
      blockers.push('已启用固定装配转移，但装配终点配置无效或缺失');
    }
  }
  if (state.switches.return_to_start && !(sp && sp.configured && sp.valid)) {
    blockers.push('已启用自动回开始位置，但尚未示教记录 wire_start_pose.json');
  }

  if (!tel.online) {
    blockers.push('机械臂 ROS 遥测离线（请先启动官方驱动并等待反馈）');
  } else {
    if (!ctrls.all_active) {
      blockers.push('MoveIt 三大控制器未全部 active');
    }
    if (armSt.in_teach_mode) {
      blockers.push('机械臂当前处于示教模式，必须退出示教');
    }
    if (tel.enabled !== true) {
      blockers.push('机械臂尚未使能（请先点击顶部【使能】）');
    }
    if (gripper.enabled === false) {
      blockers.push('夹爪驱动未使能');
    }
    const motors = Array.isArray(tel.motors) ? tel.motors : [];
    const badMotor = motors.find((m) => diagLevel(m) === 'error' || (m.faults && m.faults.length > 0));
    if (badMotor) {
      blockers.push(`电机诊断异常: ${badMotor.name || 'motor'} (${badMotor.message || badMotor.faults?.join(',')})`);
    }
    if (diagLevel(gripper) === 'error' || (gripper.faults && gripper.faults.length > 0)) {
      blockers.push(`夹爪诊断异常: ${gripper.message || gripper.faults?.join(',')}`);
    }
    if (diagLevel(armSt) === 'error') {
      blockers.push(`机械臂状态异常: ${armSt.message || armSt.err_status}`);
    }
  }

  return blockers;
}

function renderWorkflowWarningsAndGates() {
  const sp = state.poses.start_pose;
  const spReady = Boolean(sp && sp.configured && sp.valid);

  // 如果关闭固定装配转移，则松爪与回开始位自动置灰并取消勾选
  const swAssembly = $('sw-assembly');
  const swRelease = $('sw-release');
  const swReturn = $('sw-return-start');

  swAssembly.checked = state.switches.use_assembly;
  if (!state.switches.use_assembly) {
    state.switches.release_after_assembly = false;
    state.switches.return_to_start = false;
    swRelease.checked = false;
    swReturn.checked = false;
    swRelease.disabled = true;
    swReturn.disabled = true;
  } else {
    swRelease.disabled = false;
    swReturn.disabled = false;
    swRelease.checked = state.switches.release_after_assembly;
    swReturn.checked = state.switches.return_to_start;
  }

  const selAsmMode = $('sel-assembly-mode');
  if (selAsmMode) {
    selAsmMode.value = state.assemblyMode;
    selAsmMode.disabled = !state.switches.use_assembly || Boolean(state.status?.task?.running);
  }
  const fx = getSelectedFixture();
  const sl = getSelectedFixtureSlot();
  const isFixtureMode = state.switches.use_assembly && state.assemblyMode === 'fixture';
  const fixtureReady = Boolean(fx && fx.valid && fx.latest_homing?.converged && sl);

  const asmDesc = $('sw-assembly-desc');
  const retDesc = $('sw-return-desc');
  if (asmDesc) {
    asmDesc.textContent = isFixtureMode
      ? `工位 ${fx ? fx.fixture_id : '—'}:${sl ? sl.slot_id : '—'} · 沿 link6 -Y 恒速直线 30mm 插入`
      : '夹取抬升后沿 base_link -Y 直线 30mm 进入固定装配点';
  }
  if (retDesc) {
    retDesc.textContent = isFixtureMode
      ? '先沿工具系 link6 -Z 垂直退刀 40mm，再关节规划回开始位'
      : '先沿 base_link +Y 直线退刀 30mm，再关节规划回开始位';
  }

  const warnFxUnhomed = $('warn-fixture-unhomed');
  if (warnFxUnhomed) {
    warnFxUnhomed.classList.toggle('hidden', !(isFixtureMode && !fixtureReady));
  }

  const warnFixedInactive = $('warn-fixed-target-inactive');
  if (warnFixedInactive) {
    warnFixedInactive.classList.toggle('hidden', !isFixtureMode);
  }

  // 安全警告联动
  const showClosedReturnWarn =
    state.switches.use_assembly &&
    state.switches.return_to_start &&
    !state.switches.release_after_assembly;
  $('warn-closed-return').classList.toggle('hidden', !showClosedReturnWarn);

  const showMissingStartWarn = state.switches.return_to_start && !spReady;
  $('warn-missing-start').classList.toggle('hidden', !showMissingStartWarn);

  // 模式切换展示
  const isStep = state.mode === 'step';
  $('mode-btn-step').classList.toggle('active', isStep);
  $('mode-btn-auto').classList.toggle('active', !isStep);
  $('panel-step-actions').classList.toggle('hidden', !isStep);
  $('panel-auto-actions').classList.toggle('hidden', isStep);
  $('badge-mode-tag').textContent = isStep ? '分步确认' : '一键自动';
  $('badge-mode-tag').className = isStep ? 'badge info' : 'badge warn';

  // 选中候选标签
  const cand = getSelectedCandidate();
  const candBadge = $('badge-selected-cand');
  if (cand) {
    candBadge.textContent = `候选: ${cand.candidate_id}`;
    candBadge.className = cand.ready ? 'badge ok mono' : 'badge err mono';
  } else {
    candBadge.textContent = '候选: —';
    candBadge.className = 'badge mono';
  }

  const taskRunning = Boolean(state.status?.task?.running);
  $('btn-step-capture').disabled = taskRunning;
  $('btn-step-recognize').disabled = taskRunning || !state.selectedSnapshotId;
  $('btn-sam2-fallback').disabled = taskRunning || !state.selectedSnapshotId;

  const canPlan =
    !taskRunning &&
    Boolean(state.selectedRecognitionId) &&
    Boolean(cand) &&
    cand.status === 'base_frame_preview_ready' &&
    (!isFixtureMode || fixtureReady) &&
    (!state.switches.return_to_start || spReady);
  $('btn-step-plan').disabled = !canPlan;

  // 分步状态角标
  $('st-step-capture').textContent = state.selectedSnapshotId ? '已有快照' : '待采图';
  $('st-step-capture').className = state.selectedSnapshotId ? 'badge ok' : 'badge';

  $('st-step-recognize').textContent = state.selectedRecognitionId ? '已有识别' : '待识别';
  $('st-step-recognize').className = state.selectedRecognitionId ? 'badge ok' : 'badge';

  const rep = state.currentReport;
  if (rep && rep.status === 'planned_only') {
    $('st-step-plan').textContent = '已只规划';
    $('st-step-plan').className = 'badge ok';
  } else {
    $('st-step-plan').textContent = '建议先验收';
    $('st-step-plan').className = 'badge warn';
  }

  // 真机执行门控
  const blockers = computeExecutionBlockers();
  const execAllowed = blockers.length === 0;
  $('btn-step-execute').disabled = !execAllowed;
  $('st-step-execute').textContent = execAllowed ? '需二次确认' : `阻断(${blockers.length})`;
  $('st-step-execute').className = execAllowed ? 'badge warn' : 'badge err';

  const box = $('exec-blocker-box');
  const list = $('exec-blocker-list');
  if (blockers.length > 0 && isStep) {
    box.classList.remove('hidden');
    list.innerHTML = blockers.map((b) => `<li>${escapeHtml(b)}</li>`).join('');
  } else {
    box.classList.add('hidden');
    list.innerHTML = '';
  }

  $('btn-auto-run').disabled =
    taskRunning ||
    (isFixtureMode && !fixtureReady) ||
    (state.switches.return_to_start && !spReady);
}

/* ==================== 右栏遥测、任务进度、报告与日志 ==================== */
function renderTelemetry() {
  const tel = state.status?.telemetry;
  const hzBadge = $('badge-telemetry-hz');
  if (!tel || !tel.online) {
    hzBadge.className = 'badge mono';
    hzBadge.textContent = tel?.bridge_running ? '等待话题' : '离线';
    for (let i = 0; i < 6; i++) $(`j-val-${i}`).textContent = '—°';
    $('tel-flange-xyz').textContent = '—';
    $('tel-flange-rpy').textContent = '—';
    $('tel-tcp-xyz').textContent = '—';
    $('tel-gripper-mm').textContent = '—';
    setCtrlBadge('ctrl-jsb', 'joint_state_broadcaster', null);
    setCtrlBadge('ctrl-arm', 'arm_controller', null);
    setCtrlBadge('ctrl-grip', 'gripper_controller', null);
    $('tel-diag-detail').textContent = tel?.bridge_error
      ? `桥接错误: ${tel.bridge_error}`
      : '驱动未启动或尚未收到 /piper_x/feedback/*';
    return;
  }

  const ageMs = tel.age_s != null ? Math.round(tel.age_s * 1000) : null;
  hzBadge.className = ageMs != null && ageMs > 1500 ? 'badge warn mono' : 'badge ok mono';
  hzBadge.textContent = ageMs != null ? `在线 · ${ageMs}ms` : '在线';

  const jDeg = tel.joints_deg || [];
  for (let i = 0; i < 6; i++) {
    $(`j-val-${i}`).textContent = jDeg[i] != null ? `${fmtNum(jDeg[i], 2)}°` : '—°';
  }

  $('tel-flange-xyz').textContent = fmtVec3(tel.flange_pose?.position_mm, 1, ' mm');
  $('tel-flange-rpy').textContent = fmtVec3(tel.flange_pose?.rpy_deg, 1, '°');
  $('tel-tcp-xyz').textContent = fmtVec3(tel.tcp_pose?.position_mm, 1, ' mm');

  const g = tel.gripper || {};
  const gWidth = g.width_mm != null ? `${fmtNum(g.width_mm, 1)} mm` : '—';
  const gEn = g.enabled === true ? '使能' : g.enabled === false ? '未使能' : '';
  $('tel-gripper-mm').textContent = gEn ? `${gWidth} (${gEn})` : gWidth;

  const ctrls = tel.controllers || {};
  setCtrlBadge('ctrl-jsb', 'jsb', ctrls.joint_state_broadcaster);
  setCtrlBadge('ctrl-arm', 'arm', ctrls.arm_controller);
  setCtrlBadge('ctrl-grip', 'gripper', ctrls.gripper_controller);

  // 电机与夹爪诊断汇总
  const motors = Array.isArray(tel.motors) ? tel.motors : [];
  const enabledCnt = motors.filter((m) => m.enabled).length;
  const faultMotors = motors.filter((m) => Array.isArray(m.faults) && m.faults.length > 0);
  const parts = [];
  if (motors.length > 0) parts.push(`电机使能 ${enabledCnt}/${motors.length}`);
  if (faultMotors.length > 0) {
    parts.push(`报警: ${faultMotors.map((m) => `${m.name}:${m.faults.join('/')}`).join(' ')}`);
  }
  if (g.faults && g.faults.length > 0) {
    parts.push(`夹爪报警: ${g.faults.join('/')}`);
  }
  if (tel.arm_status?.message && diagLevel(tel.arm_status) !== 'ok') {
    parts.push(tel.arm_status.message);
  }
  $('tel-diag-detail').textContent = parts.length > 0 ? parts.join(' | ') : '全部正常（无故障报警）';
}

function setCtrlBadge(elId, shortName, value) {
  const el = $(elId);
  if (!el) return;
  if (value === 'active' || value === true) {
    el.className = 'badge ok';
    el.textContent = `${shortName}: active`;
  } else if (!value) {
    el.className = 'badge';
    el.textContent = `${shortName}: —`;
  } else {
    el.className = 'badge warn';
    el.textContent = `${shortName}: ${value}`;
  }
}

function renderTask() {
  const task = state.status?.task;
  const badge = $('badge-task-state');
  const label = $('task-current-label');
  const abortBtn = $('btn-task-abort');
  const chips = document.querySelectorAll('#stage-pipeline .stage-chip');

  if (!task) {
    badge.className = 'badge';
    badge.textContent = '空闲';
    label.textContent = '无运行中任务';
    abortBtn.disabled = true;
    chips.forEach((c) => c.classList.remove('done', 'active', 'failed', 'skipped'));
    return;
  }

  const stMap = {
    idle: ['badge', '空闲'],
    running: ['badge info', '运行中'],
    succeeded: ['badge ok', '已完成'],
    failed: ['badge err', '失败'],
    cancelled: ['badge warn', '已中断'],
  };
  const [cls, txt] = stMap[task.status] || ['badge', task.status || '未知'];
  badge.className = cls;
  badge.textContent = txt;
  abortBtn.disabled = !task.running;

  if (task.label) {
    const errSuffix = task.error ? ` — ${task.error}` : '';
    label.textContent = `${task.label} (${task.status})${errSuffix}`;
  } else {
    label.textContent = '无运行中任务';
  }

  // 更新 11 阶段进度条
  const stageById = new Map();
  if (Array.isArray(task.stages)) {
    for (const s of task.stages) {
      stageById.set(s.id, s);
    }
  }
  chips.forEach((chip) => {
    const sid = chip.getAttribute('data-stage');
    chip.classList.remove('done', 'active', 'failed', 'skipped');
    const info = stageById.get(sid);
    if (info && ['done', 'active', 'failed', 'skipped'].includes(info.state)) {
      chip.classList.add(info.state);
    }
  });
}

function renderReportSummary() {
  const rep = state.currentReport;
  if (!rep) {
    $('rep-status').textContent = '未选择报告';
    $('rep-motion').textContent = '—';
    $('rep-gates').textContent = '—';
    $('rep-blockers-wrap').classList.add('hidden');
    $('rep-warnings-wrap').classList.add('hidden');
    return;
  }

  const stEl = $('rep-status');
  stEl.textContent = `${rep.status || '—'}${rep.candidate_id ? ` (候选 ${rep.candidate_id})` : ''}`;
  stEl.style.color =
    rep.status === 'executed' || rep.status === 'planned_only'
      ? '#86efac'
      : rep.status && rep.status.includes('fail')
      ? '#fca5a5'
      : '#fde68a';

  const motEl = $('rep-motion');
  if (rep.physical_motion_performed === true) {
    motEl.textContent = 'true（已发生真机运动）';
    motEl.style.color = '#fcd34d';
  } else if (rep.physical_motion_performed === false) {
    motEl.textContent = 'false（未动真机）';
    motEl.style.color = '#86efac';
  } else {
    motEl.textContent = 'null（运动证据不足，须现场核查！）';
    motEl.style.color = '#fca5a5';
  }

  const blockers = Array.isArray(rep.execution_blockers) ? rep.execution_blockers : [];
  const warnings = Array.isArray(rep.warnings) ? rep.warnings : [];
  $('rep-gates').textContent = `blockers=${blockers.length} · warnings=${warnings.length}`;

  const bWrap = $('rep-blockers-wrap');
  if (blockers.length > 0 || rep.error) {
    bWrap.classList.remove('hidden');
    const items = [...blockers];
    if (rep.error) items.unshift(`错误: ${rep.error}`);
    bWrap.textContent = `阻断/错误: ${items.join(' | ')}`;
  } else {
    bWrap.classList.add('hidden');
  }

  const wWrap = $('rep-warnings-wrap');
  if (warnings.length > 0) {
    wWrap.classList.remove('hidden');
    wWrap.textContent = `警告: ${warnings.join(' | ')}`;
  } else {
    wWrap.classList.add('hidden');
  }
}

/* ==================== 日志终端流 ==================== */
function appendLogEntry(entry, batchMode = false) {
  if (!entry) return;
  state.logLines.push(entry);
  if (state.logLines.length > MAX_LOG_LINES) {
    state.logLines.splice(0, state.logLines.length - MAX_LOG_LINES);
  }
  if (!batchMode) {
    pendingLogEntries.push(entry);
    if (pendingLogEntries.length > MAX_LOG_LINES) {
      pendingLogEntries.splice(0, pendingLogEntries.length - MAX_LOG_LINES);
    }
    if (logFlushTimerId === null) {
      logFlushTimerId = window.setTimeout(flushPendingLogs, 100);
    }
  }
}

function flushPendingLogs() {
  logFlushTimerId = null;
  if (pendingLogEntries.length === 0) return;
  const term = $('log-terminal');
  if (!term) {
    pendingLogEntries = [];
    return;
  }
  const batch = pendingLogEntries;
  pendingLogEntries = [];
  const frag = document.createDocumentFragment();
  for (const entry of batch) {
    frag.appendChild(createLogDom(entry));
  }
  term.appendChild(frag);
  while (term.childElementCount > MAX_LOG_LINES) {
    term.removeChild(term.firstElementChild);
  }
  if (state.logAutoScroll) {
    term.scrollTop = term.scrollHeight;
  }
}

function classifyLogLevel(entry) {
  const line = String(entry.line || '');
  const stream = String(entry.stream || '').toLowerCase();
  if (stream === 'stderr' || /error|traceback|failed|阻断|异常|急停/i.test(line)) return 'lvl-err';
  if (/warn|注意|示教|timeout/i.test(line)) return 'lvl-warn';
  if (/success|done|completed|已保存|已更新|You can start planning now/i.test(line)) return 'lvl-ok';
  return '';
}

function createLogDom(entry) {
  const div = document.createElement('div');
  div.className = `log-line ${classifyLogLevel(entry)}`;
  const ts = fmtTimeShort(entry.ts);
  const src = entry.source ? `[${entry.source}] ` : '';
  div.innerHTML = `<span class="ts">${escapeHtml(ts)}</span>${escapeHtml(src + (entry.line || ''))}`;
  return div;
}

function renderSingleLogLine(entry) {
  const term = $('log-terminal');
  if (!term) return;
  term.appendChild(createLogDom(entry));
  while (term.childElementCount > MAX_LOG_LINES) {
    term.removeChild(term.firstElementChild);
  }
  if (state.logAutoScroll) {
    term.scrollTop = term.scrollHeight;
  }
}

function rerenderAllLogs() {
  const term = $('log-terminal');
  if (!term) return;
  term.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (const entry of state.logLines) {
    frag.appendChild(createLogDom(entry));
  }
  term.appendChild(frag);
  if (state.logAutoScroll) {
    term.scrollTop = term.scrollHeight;
  }
}

/* ==================== 中栏视觉数据与候选列表 ==================== */
function populateSelect(selectEl, items, currentVal, emptyLabel, labelFn) {
  selectEl.innerHTML = '';
  const opt0 = document.createElement('option');
  opt0.value = '';
  opt0.textContent = items.length ? emptyLabel : `（${emptyLabel}）`;
  selectEl.appendChild(opt0);

  for (const item of items) {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = labelFn(item);
    selectEl.appendChild(opt);
  }
  selectEl.value = items.some((x) => x.id === currentVal) ? currentVal : '';
}

async function refreshArtifactLists({ autoSelectLatest = false, preferIds = null } = {}) {
  try {
    const [snapsRes, recsRes, repsRes] = await Promise.all([
      apiGet('/api/vision/snapshots'),
      apiGet('/api/vision/recognitions'),
      apiGet('/api/reports'),
    ]);

    state.snapshots = snapsRes.items || [];
    state.recognitions = recsRes.items || [];
    state.reports = repsRes.items || [];

    const capturedOnlyNewSnap = Boolean(preferIds?.snapshot_id) && !preferIds?.recognition_id;

    if (preferIds?.snapshot_id && state.snapshots.some((s) => s.id === preferIds.snapshot_id)) {
      state.selectedSnapshotId = preferIds.snapshot_id;
    } else if (autoSelectLatest && !state.selectedSnapshotId && state.snapshots.length > 0) {
      state.selectedSnapshotId = state.snapshots[0].id;
    }

    if (preferIds?.recognition_id && state.recognitions.some((r) => r.id === preferIds.recognition_id)) {
      state.selectedRecognitionId = preferIds.recognition_id;
    } else if (capturedOnlyNewSnap) {
      // 新采图完成时，立刻清空旧识别结果（或仅匹配该新快照的识别），严防旧识别覆盖新快照或错位叠加！
      const matchedRec = state.recognitions.find((r) => r.linked_snapshot_id === state.selectedSnapshotId);
      state.selectedRecognitionId = matchedRec ? matchedRec.id : '';
    } else if (autoSelectLatest && !state.selectedRecognitionId && state.recognitions.length > 0) {
      const matchedRec = state.recognitions.find((r) => r.linked_snapshot_id === state.selectedSnapshotId);
      state.selectedRecognitionId = matchedRec ? matchedRec.id : state.recognitions[0].id;
    }

    if (preferIds?.report_id && state.reports.some((r) => r.id === preferIds.report_id)) {
      state.selectedReportId = preferIds.report_id;
    } else if (autoSelectLatest && !state.selectedReportId && state.reports.length > 0) {
      state.selectedReportId = state.reports[0].id;
    }

    populateSelect(
      $('sel-snapshot'),
      state.snapshots,
      state.selectedSnapshotId,
      '选择历史/当前快照',
      (s) => `${s.name}${s.has_depth ? '' : ' [无深度]'}`
    );
    populateSelect(
      $('sel-recognition'),
      state.recognitions,
      state.selectedRecognitionId,
      '选择识别结果目录',
      (r) => `${r.name} (${r.ready_count}/${r.candidate_count}就绪)`
    );
    populateSelect(
      $('sel-report'),
      state.reports,
      state.selectedReportId,
      '选择验收报告',
      (r) => `${r.name} [${r.status || '?'}]`
    );

    const shouldSyncSnapFromRec = Boolean(preferIds?.recognition_id);
    await loadSelectedSnapshot();
    await loadSelectedRecognition({ syncSnapshot: shouldSyncSnapFromRec });
    await loadSelectedReport();
  } catch (err) {
    showToast(`刷新视觉产物列表失败: ${err.message}`, 'err');
  }
}

async function loadSelectedSnapshot() {
  const sid = state.selectedSnapshotId;
  state.currentDepthMeta = null;
  state.depthQuery.lastResult = null;
  state.depthQuery.lastReqKey = '';

  if (!sid) {
    renderDepthLegend();
    syncViewerImages();
    renderWorkflowWarningsAndGates();
    return;
  }

  try {
    const meta = await apiGet(`/api/vision/snapshots/${encodeURIComponent(sid)}/depth-meta?colormap=turbo`);
    state.currentDepthMeta = meta;
  } catch {
    state.currentDepthMeta = null;
  }

  renderDepthLegend();
  syncViewerImages();
  renderWorkflowWarningsAndGates();
}

function renderDepthLegend() {
  const meta = state.currentDepthMeta;
  const bar = document.querySelector('.colorbar-gradient');
  if (!meta) {
    $('depth-min-mm').textContent = '— mm';
    $('depth-max-mm').textContent = '— mm';
    $('depth-range-text').textContent = '—';
    $('depth-hole-text').textContent = '—';
    $('depth-res-text').textContent = '—';
    return;
  }

  $('depth-min-mm').textContent = `${fmtNum(meta.display_min_mm ?? meta.min_mm, 0)} mm`;
  $('depth-max-mm').textContent = `${fmtNum(meta.display_max_mm ?? meta.max_mm, 0)} mm`;
  $('depth-range-text').textContent = `${fmtNum(meta.min_mm, 0)} ~ ${fmtNum(meta.max_mm, 0)} mm`;
  $('depth-hole-text').textContent =
    meta.hole_ratio != null ? `${(Number(meta.hole_ratio) * 100).toFixed(1)}%` : '—';
  $('depth-res-text').textContent =
    meta.width && meta.height ? `${meta.width}×${meta.height}` : '—';

  if (bar && Array.isArray(meta.colorbar_stops) && meta.colorbar_stops.length >= 2) {
    const stops = meta.colorbar_stops
      .map((s) => `${s.hex} ${Math.round(Number(s.ratio) * 100)}%`)
      .join(', ');
    bar.style.background = `linear-gradient(90deg, ${stops})`;
  }
}

async function loadSelectedRecognition({ syncSnapshot = false } = {}) {
  const rid = state.selectedRecognitionId;
  if (!rid) {
    state.currentRecognition = null;
    state.selectedCandidateId = '';
    $('rec-meta-info').textContent = '未加载识别结果（请点击【2. YOLO-Seg 识别定位】）';
    renderCandidatesTable();
    syncViewerImages();
    viewer?.setRecognitionData({ centerlines: [], candidates: [], selectedCandidateId: null });
    renderWorkflowWarningsAndGates();
    return;
  }

  try {
    const rec = await apiGet(`/api/vision/recognitions/${encodeURIComponent(rid)}`);
    state.currentRecognition = rec;

    // 仅在显式切换/刚完成识别（或尚未选快照）时才按识别的来源快照同步快照选择器，避免覆盖刚采集的新快照
    if (
      rec.linked_snapshot_id &&
      rec.linked_snapshot_id !== state.selectedSnapshotId &&
      (syncSnapshot || !state.selectedSnapshotId)
    ) {
      if (state.snapshots.some((s) => s.id === rec.linked_snapshot_id)) {
        state.selectedSnapshotId = rec.linked_snapshot_id;
        $('sel-snapshot').value = rec.linked_snapshot_id;
        await loadSelectedSnapshot();
      }
    }

    const cands = rec.candidates || [];
    const stillValid = cands.some((c) => c.candidate_id === state.selectedCandidateId);
    if (!stillValid) {
      state.selectedCandidateId =
        rec.best_candidate_id ||
        cands.find((c) => c.ready)?.candidate_id ||
        cands[0]?.candidate_id ||
        '';
    }

    const mismatch =
      Boolean(state.selectedSnapshotId) &&
      Boolean(rec.linked_snapshot_id) &&
      rec.linked_snapshot_id !== state.selectedSnapshotId;

    $('rec-meta-info').textContent = `${rec.method || '识别'} · 耗时 ${fmtNum(rec.elapsed_s, 2)}s · ${rec.image_width || '?'}×${rec.image_height || '?'}${rec.linked_snapshot_id ? ` · 来源 ${rec.linked_snapshot_id}` : ''}`;
    renderCandidatesTable();
    syncViewerImages();
    viewer?.setRecognitionData({
      centerlines: mismatch ? [] : rec.centerlines || [],
      candidates: mismatch ? [] : cands,
      selectedCandidateId: mismatch ? null : state.selectedCandidateId,
    });
    renderWorkflowWarningsAndGates();
  } catch (err) {
    showToast(`加载识别结果失败: ${err.message}`, 'err');
  }
}

async function loadSelectedReport() {
  const repId = state.selectedReportId;
  if (!repId) {
    state.currentReport = null;
    renderReportSummary();
    return;
  }
  try {
    state.currentReport = await apiGet(`/api/reports/${encodeURIComponent(repId)}`);
  } catch {
    state.currentReport = null;
  }
  renderReportSummary();
  renderWorkflowWarningsAndGates();
}

function syncViewerImages() {
  if (!viewer) return;
  const sid = state.selectedSnapshotId;
  const rec = state.currentRecognition;

  let rgbUrl = '';
  let depthUrl = '';
  let overlayUrl = '';

  if (sid) {
    rgbUrl = `/api/vision/snapshots/${encodeURIComponent(sid)}/rgb`;
    depthUrl = `/api/vision/snapshots/${encodeURIComponent(sid)}/depth-colormap?colormap=turbo`;
  }
  if (rec) {
    if (!rgbUrl && rec.has_color && rec.color_url) {
      rgbUrl = rec.color_url;
    }
    if (rec.has_overlay && rec.overlay_url) {
      overlayUrl = rec.overlay_url;
    }
  }

  viewer.setImages({ rgbUrl, depthUrl, overlayUrl });
}

function renderCandidatesTable() {
  const tbody = $('candidates-tbody');
  const rec = state.currentRecognition;
  const cands = rec?.candidates || [];

  $('badge-cand-count').textContent = `${cands.length} 个候选`;

  if (cands.length === 0) {
    tbody.innerHTML =
      '<tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:18px;">暂无抓取候选目标</td></tr>';
    return;
  }

  tbody.innerHTML = cands
    .map((c) => {
      const cid = c.candidate_id || '?';
      const isSelected = cid === state.selectedCandidateId;
      const blockers = Array.isArray(c.readiness_blockers) ? c.readiness_blockers : [];
      const statusBadge =
        c.status === 'base_frame_preview_ready' && blockers.length === 0
          ? `<span class="badge ok">${escapeHtml(c.status)}</span>`
          : `<span class="badge warn">${escapeHtml(c.status || 'unknown')}</span>`;

      const confText =
        c.confidence != null ? `${(Number(c.confidence) * 100).toFixed(1)}%` : c.yolo_stage || '—';

      const baseMm =
        Array.isArray(c.grasp_base_mm) && c.grasp_base_mm.length >= 3
          ? fmtVec3(c.grasp_base_mm, 1)
          : Array.isArray(c.grasp_base_m) && c.grasp_base_m.length >= 3
          ? fmtVec3(c.grasp_base_m.map((v) => Number(v) * 1000), 1)
          : '—';

      const closeVec = Array.isArray(c.closing_direction_base)
        ? fmtVec3(c.closing_direction_base, 2)
        : '—';
      const angleStr =
        c.closing_angle_deg != null
          ? `<span class="badge ${c.closing_angle_passed === false ? 'err' : 'ok'}">${fmtNum(c.closing_angle_deg, 1)}°</span>`
          : '';

      const blockerHtml =
        blockers.length > 0
          ? blockers.map((b) => `<span class="blocker-tag">${escapeHtml(b)}</span>`).join('')
          : '<span class="badge ok">无阻断</span>';

      return `
        <tr data-cid="${escapeHtml(cid)}" class="${isSelected ? 'selected' : ''}">
          <td class="mono" style="font-weight:700;">${escapeHtml(cid)}</td>
          <td>${statusBadge}</td>
          <td class="mono">${escapeHtml(confText)}</td>
          <td class="mono">${escapeHtml(baseMm)}</td>
          <td class="mono">${escapeHtml(closeVec)} ${angleStr}</td>
          <td>${blockerHtml}</td>
        </tr>`;
    })
    .join('');

  tbody.querySelectorAll('tr[data-cid]').forEach((tr) => {
    tr.addEventListener('click', () => {
      selectCandidate(tr.getAttribute('data-cid'));
    });
  });
}

function selectCandidate(cid) {
  state.selectedCandidateId = cid || '';
  viewer?.setSelectedCandidate(state.selectedCandidateId);
  renderCandidatesTable();
  renderWorkflowWarningsAndGates();
}

/* ==================== 深度像素实时悬停查询（节流防抖） ==================== */
function handlePointerImageMove(info) {
  const tooltip = $('pixel-tooltip');
  const uvEl = $('cursor-uv-readout');

  if (!info) {
    uvEl.textContent = 'u:— v:—';
    tooltip.style.display = 'none';
    state.depthQuery.pending = null;
    if (state.depthQuery.timerId) {
      window.clearTimeout(state.depthQuery.timerId);
      state.depthQuery.timerId = null;
    }
    return;
  }

  uvEl.textContent = `u:${info.u} v:${info.v}`;

  // 仅在深度视图或分屏深度区域且已选快照时弹出深度浮标并查询毫米深度
  const shouldQueryDepth =
    Boolean(state.selectedSnapshotId) &&
    (state.viewMode === 'depth' || state.viewMode === 'split');

  if (!shouldQueryDepth) {
    tooltip.style.display = 'none';
    return;
  }

  // 先定位浮标，避免闪烁
  const tipX = Math.min(info.clientX + 16, window.innerWidth - 230);
  const tipY = Math.min(info.clientY + 16, window.innerHeight - 70);
  tooltip.style.left = `${tipX}px`;
  tooltip.style.top = `${tipY}px`;
  tooltip.style.display = 'block';

  // 若上次结果就是同一点，直接复用
  const key = `${state.selectedSnapshotId}:${info.u}:${info.v}`;
  if (state.depthQuery.lastResult && state.depthQuery.lastReqKey === key) {
    renderDepthTooltip(info.u, info.v, state.depthQuery.lastResult);
    return;
  }

  // 显示坐标并保留上一次深度占位，防止文字跳动
  if (!tooltip.dataset.hasContent) {
    tooltip.innerHTML = `(${info.u}, ${info.v}) · 查询深度…`;
  }

  state.depthQuery.pending = { snapshotId: state.selectedSnapshotId, u: info.u, v: info.v, key };
  scheduleDepthQuery();
}

function scheduleDepthQuery() {
  const dq = state.depthQuery;
  if (dq.timerId) return;
  const elapsed = Date.now() - dq.lastSentAt;
  const wait = Math.max(0, DEPTH_QUERY_MIN_INTERVAL_MS - elapsed);
  dq.timerId = window.setTimeout(() => {
    dq.timerId = null;
    executeDepthQuery();
  }, wait);
}

async function executeDepthQuery() {
  const dq = state.depthQuery;
  const req = dq.pending;
  if (!req) return;
  dq.pending = null;
  dq.lastSentAt = Date.now();

  if (dq.abortCtrl) {
    dq.abortCtrl.abort();
  }
  dq.abortCtrl = new AbortController();

  try {
    const data = await apiGet(
      `/api/vision/snapshots/${encodeURIComponent(req.snapshotId)}/depth-query?u=${req.u}&v=${req.v}`,
      { signal: dq.abortCtrl.signal }
    );
    dq.lastResult = data;
    dq.lastReqKey = req.key;
    renderDepthTooltip(req.u, req.v, data);
  } catch (err) {
    if (err.name !== 'AbortError') {
      const tooltip = $('pixel-tooltip');
      tooltip.innerHTML = `(${req.u}, ${req.v}) · <span class="depth-invalid">无深度数据</span>`;
    }
  }
}

function renderDepthTooltip(u, v, data) {
  const tooltip = $('pixel-tooltip');
  tooltip.dataset.hasContent = '1';
  if (!data || !data.in_bounds) {
    tooltip.innerHTML = `(${u}, ${v}) · <span class="depth-invalid">超出边界</span>`;
    return;
  }
  if (data.valid && data.depth_mm != null) {
    const med =
      data.neighborhood_3x3_median_mm != null
        ? ` <span style="color:#94a3b8;">(3×3中值 ${fmtNum(data.neighborhood_3x3_median_mm, 1)}mm)</span>`
        : '';
    tooltip.innerHTML = `(${u}, ${v}) · <span class="depth-val">${fmtNum(data.depth_mm, 1)} mm</span>${med}`;
  } else {
    const med =
      data.neighborhood_3x3_median_mm != null
        ? ` · 邻域中值 ${fmtNum(data.neighborhood_3x3_median_mm, 1)} mm`
        : '';
    tooltip.innerHTML = `(${u}, ${v}) · <span class="depth-invalid">空洞 (0 mm)</span>${med}`;
  }
}

/* ==================== 控制与确认弹窗操作 ==================== */
function openCan0HelpModal() {
  const c = state.status?.can0 || {};
  const hint =
    c.setup_hint ||
    'sudo ip link set dev can0 type can bitrate 1000000 listen-only off\nsudo ip link set dev can0 up\nip -details -statistics link show can0';
  openModal({
    title: 'can0 总线只读检查与手动配置指引',
    bodyHtml: `
      <div class="alert ${c.exists && c.up ? 'info' : 'warn'}">
        当前状态：<strong>${escapeHtml(c.exists ? (c.up ? 'UP (已就绪)' : c.state || 'DOWN') : '未检测到 can0 接口')}</strong>
        ${c.bitrate ? ` · 波特率 <strong>${escapeHtml(c.bitrate)} bps</strong>` : ''}
      </div>
      <p style="margin:0; color:var(--text-secondary);">
        出于安全原则，上位机不会在后台执行 <code>sudo</code> 修改网络接口。若 <code>can0</code> 未就绪，请先确认旧官方驱动已退出，然后在终端手动运行：
      </p>
      <pre class="code-block">${escapeHtml(hint)}</pre>
      ${c.details ? `<details><summary style="cursor:pointer; color:var(--text-secondary);">查看 ip link 详情</summary><pre class="code-block" style="margin-top:6px;">${escapeHtml(c.details)}</pre></details>` : ''}
    `,
    buttons: [
      {
        label: '刷新状态',
        className: 'btn-primary',
        onClick: async () => {
          await fetchInitialStatus({ refreshCan: true });
        },
      },
      { label: '关闭', className: 'btn-ghost' },
    ],
  });
}

function buildSwitchChecklistHtml() {
  const sw = state.switches;
  const isFix = sw.use_assembly && state.assemblyMode === 'fixture';
  const fx = getSelectedFixture();
  const sl = getSelectedFixtureSlot();
  const asmText = !sw.use_assembly
    ? '关闭（仅抓取抬升）'
    : isFix
    ? `视觉归零工位 ${fx?.fixture_id || '—'}:${sl?.slot_id || '—'}（link6 -Y 30mm）`
    : '固定装配终点（base_link -Y 30mm）';
  const retractText = !sw.return_to_start
    ? '关闭'
    : isFix
    ? '开启（先 link6 -Z 退刀 40mm，再回开始位）'
    : '开启（先 base_link +Y 退刀 30mm，再回开始位）';
  const rows = [
    ['启用装配转移', asmText, sw.use_assembly ? 'ok' : ''],
    ['装配到位后自动松爪', sw.release_after_assembly ? '开启（装配稳定验收后打开夹爪）' : '关闭（保持夹持不松爪）', sw.release_after_assembly ? 'warn' : ''],
    ['装配完成后自动回开始位置', retractText, sw.return_to_start ? 'warn' : ''],
  ];
  const closedReturnAlert =
    sw.use_assembly && sw.return_to_start && !sw.release_after_assembly
      ? `<div class="alert warn"><strong>高注意警告：</strong>已启用“自动回开始位”但未开启“自动松爪”，机械臂将保持夹持状态直线退刀并返回开始位（仅用于空跑/验证）！</div>`
      : '';

  return `
    <div class="confirm-checklist">
      ${rows
        .map(
          ([k, v, cls]) =>
            `<div class="kv-line"><span class="k">${escapeHtml(k)}</span><span class="badge ${cls}">${escapeHtml(v)}</span></div>`
        )
        .join('')}
    </div>
    ${closedReturnAlert}
  `;
}

function openConfirmHomeFixtureModal() {
  const fx = getSelectedFixture();
  if (!fx || !fx.valid) return;
  const ids = fx.charuco?.marker_ids;
  const idRange = Array.isArray(ids) && ids.length ? `ID ${ids[0]}–${ids[ids.length - 1]}` : '—';
  openModal({
    title: `二次确认：一键重定位台面 [${fx.fixture_id}]`,
    bodyHtml: `
      <div class="alert warn">
        即将驱动机械臂飞至名义拍照位并运行 <strong>ChArUco 眼在手视觉归零闭环（--execute）</strong>。若标定片略偏出视野，将自动执行 3×3 平面微搜寻；未收敛时 Fail-Closed 中止，绝不覆盖旧配置。
      </div>
      <div class="confirm-checklist mono">
        <div class="kv-line"><span class="k">工位 ID</span><span class="v">${escapeHtml(fx.fixture_id)}</span></div>
        <div class="kv-line"><span class="k">配置文件</span><span class="v">${escapeHtml(fx.path)}</span></div>
        <div class="kv-line"><span class="k">ChArUco ID 段</span><span class="v">${escapeHtml(idRange)}（严格防串扰隔离）</span></div>
        <div class="kv-line"><span class="k">孔位数量</span><span class="v">${Array.isArray(fx.slots) ? fx.slots.length : 0} 个</span></div>
      </div>
      <div class="alert err">
        请确认：工作台标定片无遮挡、机械臂已使能且退出示教模式、运动空间无障碍物、<strong>实体急停按钮触手可及</strong>！
      </div>
    `,
    buttons: [
      { label: '取消', className: 'btn-ghost' },
      {
        label: '确认一键重定位台面',
        className: 'btn-primary',
        onClick: async () => {
          try {
            await apiPost('/api/tasks/home-fixture', {
              fixture_id: fx.fixture_id,
              execute: true,
              confirm: true,
            });
            showToast(`已启动台面视觉归零 [${fx.fixture_id}]（约 15–30 秒）`, 'info', 5000);
          } catch (err) {
            showToast(err.message, 'err');
          }
        },
      },
    ],
  });
}

function openConfirmWakeGripperModal() {
  openModal({
    title: '二次确认：唤醒夹爪（50mm 开口）',
    bodyHtml: `
      <div class="alert warn">
        该操作将按官方故障手册流程：短时开启 <code>/piper_x/control_enable</code> → 发送 <strong>50 mm 开口 / 1 N</strong> 唤醒指令 → 等待 1 秒 → 自动关闭控制门控。
      </div>
      <div class="alert err">
        <strong>注意：夹爪将产生真实张开运动！</strong>请确认夹爪周围清空无干涉、未夹持易损线材，且实体急停可触达。
      </div>
    `,
    buttons: [
      { label: '取消', className: 'btn-ghost' },
      {
        label: '确认唤醒夹爪',
        className: 'btn-warn',
        onClick: async () => {
          try {
            await apiPost('/api/robot/wake-gripper', { confirm: true });
            showToast('已启动夹爪唤醒（约 1.5 秒，完成后自动关闭控制门控）', 'warn');
          } catch (err) {
            showToast(err.message, 'err');
          }
        },
      },
    ],
  });
}

function openConfirmMoveToStartModal() {
  const sp = state.poses.start_pose;
  openModal({
    title: '二次确认：真机移动到开始位置',
    bodyHtml: `
      <div class="alert warn">
        即将向 MoveIt 发送 <strong>真机运动指令（--execute）</strong>，使机械臂关节规划回到记录的开始位置。
      </div>
      <div class="confirm-checklist mono">
        <div class="kv-line"><span class="k">目标文件</span><span class="v">configs/wire_start_pose.json</span></div>
        <div class="kv-line"><span class="k">六轴目标 (°)</span><span class="v">${escapeHtml(fmtJoints6(sp?.joint_positions_deg))}</span></div>
        <div class="kv-line"><span class="k">法兰 XYZ</span><span class="v">${escapeHtml(fmtVec3(sp?.flange_pose?.position_mm, 1, ' mm'))}</span></div>
      </div>
      <div class="alert err">
        请确认：工作区已清空、无碰撞障碍物、人员已远离运动范围、<strong>实体急停按钮触手可及</strong>！
      </div>
    `,
    buttons: [
      { label: '取消', className: 'btn-ghost' },
      {
        label: '确认真机移动到开始位',
        className: 'btn-danger',
        onClick: async () => {
          try {
            await apiPost('/api/tasks/move-to-start', { execute: true, confirm: true });
            showToast('已启动：真机移动到开始位置', 'warn');
          } catch (err) {
            showToast(err.message, 'err');
          }
        },
      },
    ],
  });
}

function openConfirmExecuteGraspModal() {
  const cand = getSelectedCandidate();
  if (!cand) return;
  const baseMm = Array.isArray(cand.grasp_base_mm)
    ? fmtVec3(cand.grasp_base_mm, 1, ' mm')
    : Array.isArray(cand.grasp_base_m)
    ? fmtVec3(cand.grasp_base_m.map((v) => v * 1000), 1, ' mm')
    : '—';

  openModal({
    title: '二次确认：执行真机抓取（--execute）',
    bodyHtml: `
      <div class="alert err">
        <strong>高风险真机动作确认：</strong>即将调用 MoveIt 与夹爪控制器驱动真机运动。请确保工作区清空、相机/桌面/线材无碰撞干涉，且<strong>实体急停优先可触达</strong>！
      </div>
      <div class="confirm-checklist mono">
        <div class="kv-line"><span class="k">识别目录</span><span class="v">${escapeHtml(state.selectedRecognitionId)}</span></div>
        <div class="kv-line"><span class="k">候选 ID</span><span class="v">${escapeHtml(cand.candidate_id)} (${escapeHtml(cand.status)})</span></div>
        <div class="kv-line"><span class="k">基座抓取点</span><span class="v">${escapeHtml(baseMm)}</span></div>
        <div class="kv-line"><span class="k">闭合夹角</span><span class="v">${cand.closing_angle_deg != null ? `${fmtNum(cand.closing_angle_deg, 1)}°` : '—'}</span></div>
      </div>
      ${buildSwitchChecklistHtml()}
      <label style="display:flex; align-items:center; gap:8px; cursor:pointer; font-weight:600;">
        <input type="checkbox" id="chk-confirm-exec-grasp" />
        <span>我已核对只规划报告、现场路径无干涉，并确认立即执行真机抓取</span>
      </label>
    `,
    buttons: [
      { label: '取消', className: 'btn-ghost' },
      {
        id: 'btn-modal-exec-grasp-go',
        label: '确认执行真机抓取',
        className: 'btn-danger',
        disabled: true,
        onClick: async () => {
          try {
            await apiPost('/api/tasks/moveit-grasp', {
              recognition_id: state.selectedRecognitionId,
              candidate_id: cand.candidate_id,
              execute: true,
              confirm: true,
              ...getAssemblyRequestPayload(),
              release_after_assembly: state.switches.release_after_assembly,
              return_to_start: state.switches.return_to_start,
              allow_nominal_urdf_tool: false,
            });
            showToast(`已启动真机抓取（候选 ${cand.candidate_id}）`, 'warn');
          } catch (err) {
            showToast(err.message, 'err');
          }
        },
      },
    ],
  });

  const chk = $('chk-confirm-exec-grasp');
  const goBtn = $('btn-modal-exec-grasp-go');
  chk?.addEventListener('change', () => {
    if (goBtn) goBtn.disabled = !chk.checked;
  });
}

function openAutoModeConfirmModal() {
  const hasSnap = Boolean(state.selectedSnapshotId);
  openModal({
    title: '一键自动模式 — 风险与执行范围确认',
    bodyHtml: `
      <div class="alert warn">
        一键模式将串联执行采图、YOLO-Seg 识别与 MoveIt 规划/执行。请明确选择本次是否允许移动真机：
      </div>
      <div class="confirm-checklist">
        <label style="display:flex; align-items:center; gap:8px; cursor:pointer;">
          <input type="radio" name="auto-exec-mode" value="plan" checked />
          <span><strong>仅规划验收（默认，不发送真机运动）</strong></span>
        </label>
        <label style="display:flex; align-items:center; gap:8px; cursor:pointer; color:#fecaca;">
          <input type="radio" name="auto-exec-mode" value="execute" />
          <span><strong>真机执行（--execute，发送实际运动与夹爪指令）</strong></span>
        </label>
        <label id="auto-enable-wrap" style="display:flex; align-items:center; gap:8px; margin-left:22px; opacity:0.5;">
          <input type="checkbox" id="chk-auto-enable" disabled />
          <span>执行前自动使能机械臂（--auto-enable，仅真机执行时可选）</span>
        </label>
      </div>
      <div class="confirm-checklist">
        <label style="display:flex; align-items:center; gap:8px; cursor:pointer;">
          <input type="checkbox" id="chk-auto-reuse-snap" ${hasSnap ? '' : 'disabled'} />
          <span>复用当前已选快照跳过采图 ${hasSnap ? `(${escapeHtml(state.selectedSnapshotId)})` : '（当前无选中快照）'}</span>
        </label>
      </div>
      ${buildSwitchChecklistHtml()}
      <label style="display:flex; align-items:center; gap:8px; cursor:pointer; font-weight:600;">
        <input type="checkbox" id="chk-auto-risk-ack" />
        <span>我已确认上述模式与开关清单，工作区安全且实体急停可触达</span>
      </label>
    `,
    buttons: [
      { label: '取消', className: 'btn-ghost' },
      {
        id: 'btn-modal-auto-go',
        label: '开始一键流程',
        className: 'btn-primary',
        disabled: true,
        onClick: async () => {
          const modeVal = document.querySelector('input[name="auto-exec-mode"]:checked')?.value || 'plan';
          const execute = modeVal === 'execute';
          const autoEnable = execute && Boolean($('chk-auto-enable')?.checked);
          const reuseSnap = Boolean($('chk-auto-reuse-snap')?.checked) && Boolean(state.selectedSnapshotId);
          try {
            await apiPost('/api/tasks/auto-grasp', {
              snapshot_id: reuseSnap ? state.selectedSnapshotId : null,
              candidate_id: null,
              execute,
              auto_enable: autoEnable,
              confirm: true,
              ...getAssemblyRequestPayload(),
              release_after_assembly: state.switches.release_after_assembly,
              return_to_start: state.switches.return_to_start,
            });
            showToast(execute ? '已启动：一键自动真机执行' : '已启动：一键自动仅规划验收', execute ? 'warn' : 'info');
          } catch (err) {
            showToast(err.message, 'err');
          }
        },
      },
    ],
  });

  const radios = document.querySelectorAll('input[name="auto-exec-mode"]');
  const autoEnChk = $('chk-auto-enable');
  const autoEnWrap = $('auto-enable-wrap');
  const ackChk = $('chk-auto-risk-ack');
  const goBtn = $('btn-modal-auto-go');

  const syncModalState = () => {
    const isExec = document.querySelector('input[name="auto-exec-mode"]:checked')?.value === 'execute';
    autoEnChk.disabled = !isExec;
    if (!isExec) autoEnChk.checked = false;
    autoEnWrap.style.opacity = isExec ? '1' : '0.5';
    goBtn.className = isExec ? 'btn btn-danger' : 'btn btn-primary';
    goBtn.textContent = isExec ? '确认一键真机执行' : '开始一键只规划';
    goBtn.disabled = !ackChk.checked;
  };
  radios.forEach((r) => r.addEventListener('change', syncModalState));
  ackChk?.addEventListener('change', syncModalState);
}

/* ==================== 状态应用与 SSE 连接 ==================== */
function applyFullStatus(data) {
  state.status = data;
  if (data.poses) {
    state.poses = data.poses;
  }
  renderTopbar();
  renderPoses();
  renderTelemetry();
  renderTask();
}

async function fetchInitialStatus({ refreshCan = false } = {}) {
  try {
    const statusUrl = refreshCan ? '/api/status?refresh_can=1' : '/api/status';
    const [statusData, posesData] = await Promise.all([
      apiGet(statusUrl),
      apiGet('/api/poses').catch(() => null),
    ]);
    if (posesData) {
      statusData.poses = posesData;
    }
    applyFullStatus(statusData);
  } catch (err) {
    showToast(`获取后端状态失败: ${err.message}`, 'err');
  }
}

function connectSSE() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }

  const es = new EventSource('/api/events');
  eventSource = es;

  es.onopen = () => {
    state.sseConnected = true;
    renderTopbar();
  };

  es.onerror = () => {
    state.sseConnected = false;
    renderTopbar();
  };

  es.addEventListener('status', (ev) => {
    try {
      const data = JSON.parse(ev.data);
      applyFullStatus(data);
    } catch {
      /* 忽略异常帧 */
    }
  });

  es.addEventListener('telemetry', (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      if (!state.status) state.status = {};
      if (payload.telemetry !== undefined) state.status.telemetry = payload.telemetry;
      if (payload.can0 !== undefined) state.status.can0 = payload.can0;
      if (payload.driver !== undefined) state.status.driver = payload.driver;
      if (telemetryRafId === null) {
        telemetryRafId = window.requestAnimationFrame(() => {
          telemetryRafId = null;
          renderTopbar();
          renderTelemetry();
          const t = state.status?.telemetry || {};
          const gSig = JSON.stringify([
            Boolean(t.online),
            t.enabled,
            Boolean(t.arm_status?.in_teach_mode),
            t.arm_status?.level,
            t.gripper?.enabled,
            t.gripper?.level,
            Boolean(t.controllers?.all_active),
            (t.motors || []).map((m) => [m.enabled, m.level, (m.faults || []).length]),
          ]);
          if (gSig !== lastGateSig) {
            lastGateSig = gSig;
            renderPoses();
          }
        });
      }
    } catch {
      /* 忽略 */
    }
  });

  es.addEventListener('task', (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      if (!state.status) state.status = {};
      state.status.task = payload.task;
      renderTopbar();
      renderTask();
      renderPoses();
    } catch {
      /* 忽略 */
    }
  });

  es.addEventListener('log_history', (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      state.logLines = [];
      for (const item of payload.lines || []) {
        appendLogEntry(item, true);
      }
      rerenderAllLogs();
    } catch {
      /* 忽略 */
    }
  });

  es.addEventListener('log', (ev) => {
    try {
      const entry = JSON.parse(ev.data);
      appendLogEntry(entry, false);
    } catch {
      /* 忽略 */
    }
  });

  es.addEventListener('artifacts', async (ev) => {
    try {
      const info = JSON.parse(ev.data);
      if (info.poses_changed) {
        const posesData = await apiGet('/api/poses').catch(() => null);
        if (posesData) {
          state.poses = posesData;
          if (state.status) state.status.poses = posesData;
          renderPoses();
        }
      }
      await refreshArtifactLists({
        autoSelectLatest: false,
        preferIds: {
          snapshot_id: info.snapshot_id || null,
          recognition_id: info.recognition_id || null,
          report_id: info.report_id || null,
        },
      });
    } catch {
      /* 忽略 */
    }
  });

  es.addEventListener('heartbeat', () => {
    if (!state.sseConnected) {
      state.sseConnected = true;
      renderTopbar();
    }
  });
}

/* ==================== 事件绑定 ==================== */
function bindUIEvents() {
  // 弹窗关闭
  $('modal-close-x').addEventListener('click', closeModal);
  $('modal-backdrop').addEventListener('click', (e) => {
    if (e.target === $('modal-backdrop')) closeModal();
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeModal();
  });

  // 顶部栏
  $('pill-can0').addEventListener('click', openCan0HelpModal);

  $('btn-driver-start').addEventListener('click', async () => {
    try {
      const useRviz = Boolean($('chk-rviz').checked);
      const res = await apiPost('/api/driver/start', { use_rviz: useRviz });
      showToast(res.message || '正在启动官方驱动与 MoveIt…', 'ok');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-driver-stop').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/driver/stop', {});
      showToast(res.message || '已向驱动进程组发送安全停止信号', 'warn');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-arm-enable').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/robot/enable', { enable: true });
      showToast(res.message || '机械臂已请求使能', 'ok');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-arm-disable').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/robot/enable', { enable: false });
      showToast(res.message || '机械臂已请求失能', 'warn');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-wake-gripper')?.addEventListener('click', openConfirmWakeGripperModal);

  $('btn-estop').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/robot/estop', {});
      showToast(res.message || '已发送软件急停并中断当前任务（实体急停优先）', 'err', 6000);
    } catch (err) {
      showToast(`软件急停返回异常：${err.message} — 请立刻拍下实体急停！`, 'err', 8000);
    }
  });

  // 点位示教与回位
  $('btn-record-start').addEventListener('click', async () => {
    try {
      await apiPost('/api/tasks/record-start-pose', {});
      showToast('开始被动双采样记录开始位置（约 6 秒，请保持机械臂静止）', 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-plan-start').addEventListener('click', async () => {
    try {
      await apiPost('/api/tasks/move-to-start', { execute: false, confirm: false });
      showToast('已启动：仅规划回开始位置（不动真机）', 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-exec-start').addEventListener('click', openConfirmMoveToStartModal);

  $('btn-record-assembly').addEventListener('click', async () => {
    if (state.switches.use_assembly && state.assemblyMode === 'fixture') {
      const ok = window.confirm(
        '注意：当前「装配来源」设置为【视觉归零工位】，记录【固定装配终点】不会更新当前运行的工位孔位！\n\n' +
        '• 如要更新视觉归零工位孔位，请点取消并点击上方【物理拖动更新当前孔位】。\n' +
        '• 如确实要记录独立的固定装配终点（稍后手动切换装配来源），请点确定继续。'
      );
      if (!ok) return;
    }
    try {
      await apiPost('/api/tasks/record-assembly-target', {});
      showToast('开始被动双采样记录固定装配终点（约 6 秒，请保持机械臂静止）', 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  async function saveFixtureFineOffset(dx, dy, dz) {
    const fx = getSelectedFixture();
    const slot = getSelectedFixtureSlot();
    if (!fx || !slot) return;
    if (![dx, dy, dz].every((v) => Number.isFinite(v))) {
      showToast('请输入有效的工具系微调数值（mm）', 'err');
      return;
    }
    if ([dx, dy, dz].some((v) => Math.abs(v) > 5.0 + 1e-9)) {
      showToast('工具系微调单轴必须在 [-5.0, +5.0] mm 安全范围内', 'err');
      return;
    }
    try {
      const resp = await apiPost(
        `/api/fixtures/${encodeURIComponent(fx.fixture_id)}/slots/${encodeURIComponent(slot.slot_id)}/fine-offset`,
        { fine_offset_mm: [dx, dy, dz] }
      );
      if (resp?.poses) {
        state.poses = resp.poses;
      }
      const box = $('fixture-fine-offset-box');
      if (box) box.dataset.sig = '';
      renderPoses();
      showToast(
        `已保存 ${fx.fixture_id}:${slot.slot_id} link6 精调 [${dx.toFixed(1)}, ${dy.toFixed(1)}, ${dz.toFixed(1)}] mm（下次规划/执行生效）`,
        'ok',
        4500
      );
    } catch (err) {
      showToast(err.message, 'err');
    }
  }

  $('btn-save-fixture-offset')?.addEventListener('click', async () => {
    const dx = parseFloat($('fx-fine-dx')?.value ?? '0');
    const dy = parseFloat($('fx-fine-dy')?.value ?? '0');
    const dz = parseFloat($('fx-fine-dz')?.value ?? '0');
    await saveFixtureFineOffset(dx, dy, dz);
  });

  $('btn-reset-fixture-offset')?.addEventListener('click', async () => {
    await saveFixtureFineOffset(0.0, 0.0, 0.0);
  });

  $('btn-teach-fixture-slot')?.addEventListener('click', async () => {
    const fx = getSelectedFixture();
    if (!fx) return;
    const slot = getSelectedFixtureSlot();
    const slotId = slot?.slot_id || 'row0_col0';
    const converged = Boolean(fx.latest_homing?.converged);
    const ok = window.confirm(
      `确认用当前机械臂位姿更新工位孔位 [${fx.fixture_id}:${slotId}]？\n\n` +
      `• 参考基准：${converged ? '最新已收敛归零拍照位（推荐，保存后立即对齐当前台面）' : '初始建档拍照位'}\n` +
      '• 过程为被动双采样 CAN（约 6 秒，绝不发送运动指令），请确保已拖动到位并完全停稳。\n' +
      '• 更新后工具系精调偏置将自动归零，并备份旧配置。'
    );
    if (!ok) return;
    try {
      await apiPost('/api/tasks/teach-fixture-slot', {
        fixture_id: fx.fixture_id,
        slot_id: slotId,
        from_latest_homing: converged,
      });
      showToast(`开始被动双采样更新工位孔位 [${fx.fixture_id}:${slotId}]（约 6 秒，请保持静止）`, 'info', 5000);
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  // 视觉归零工位控制
  $('sel-fixture')?.addEventListener('change', (e) => {
    state.selectedFixtureId = e.target.value;
    renderPoses();
  });

  $('sel-fixture-slot')?.addEventListener('change', (e) => {
    state.selectedSlotId = e.target.value;
    renderPoses();
  });

  $('sel-assembly-mode')?.addEventListener('change', (e) => {
    state.assemblyMode = e.target.value === 'fixture' ? 'fixture' : 'fixed';
    state.assemblyModeUserChosen = true;
    renderWorkflowWarningsAndGates();
  });

  $('btn-home-fixture-plan')?.addEventListener('click', async () => {
    const fx = getSelectedFixture();
    if (!fx) return;
    try {
      await apiPost('/api/tasks/home-fixture', {
        fixture_id: fx.fixture_id,
        execute: false,
        confirm: false,
      });
      showToast(`已启动：台面视觉归零仅规划 [${fx.fixture_id}]（不动真机）`, 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-home-fixture-exec')?.addEventListener('click', openConfirmHomeFixtureModal);

  // 模式与开关
  $('mode-btn-step').addEventListener('click', () => {
    state.mode = 'step';
    renderWorkflowWarningsAndGates();
  });
  $('mode-btn-auto').addEventListener('click', () => {
    state.mode = 'auto';
    renderWorkflowWarningsAndGates();
  });

  $('sw-assembly').addEventListener('change', (e) => {
    state.switches.use_assembly = e.target.checked;
    renderWorkflowWarningsAndGates();
  });
  $('sw-release').addEventListener('change', (e) => {
    state.switches.release_after_assembly = e.target.checked;
    renderWorkflowWarningsAndGates();
  });
  $('sw-return-start').addEventListener('change', (e) => {
    state.switches.return_to_start = e.target.checked;
    if (e.target.checked && !(state.poses.start_pose?.configured && state.poses.start_pose?.valid)) {
      showToast('尚未配置开始位置，请先拖动示教并点击“物理拖动后记录开始位”', 'warn', 5000);
    }
    renderWorkflowWarningsAndGates();
  });

  // 分步动作
  $('btn-step-capture').addEventListener('click', async () => {
    try {
      await apiPost('/api/tasks/capture', {});
      const fast = state.vision_daemons?.camera_daemon && state.vision_daemons?.can_feedback_daemon;
      showToast(fast ? '已启动快速停稳采图（约 0.5 秒，请保持静止）' : '已启动拍照采图（约 4 秒，请保持静止）', 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-step-recognize').addEventListener('click', async () => {
    if (!state.selectedSnapshotId) {
      showToast('请先选择或采集快照', 'warn');
      return;
    }
    try {
      await apiPost('/api/tasks/recognize', { snapshot_id: state.selectedSnapshotId });
      showToast(`已启动 YOLO-Seg 识别（${state.selectedSnapshotId}）`, 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-step-plan').addEventListener('click', async () => {
    const cand = getSelectedCandidate();
    if (!state.selectedRecognitionId || !cand) return;
    try {
      await apiPost('/api/tasks/moveit-grasp', {
        recognition_id: state.selectedRecognitionId,
        candidate_id: cand.candidate_id,
        execute: false,
        confirm: false,
        ...getAssemblyRequestPayload(),
        release_after_assembly: state.switches.release_after_assembly,
        return_to_start: state.switches.return_to_start,
        allow_nominal_urdf_tool: false,
      });
      showToast(`已启动只规划验收（候选 ${cand.candidate_id}，不动真机）`, 'info');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-step-execute').addEventListener('click', openConfirmExecuteGraspModal);
  $('btn-auto-run').addEventListener('click', openAutoModeConfirmModal);

  $('btn-sam2-fallback').addEventListener('click', async () => {
    if (!state.selectedSnapshotId) {
      showToast('请先选择一个快照再启动 SAM2 人工确认兜底', 'warn');
      return;
    }
    try {
      await apiPost('/api/tasks/sam2-preview', { snapshot_id: state.selectedSnapshotId });
      showToast('已启动 SAM2 人工交互确认窗口（请在桌面窗口操作，按 S 保存、Q 退出）', 'info', 6000);
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  // 中栏数据选择器与视图切换
  $('sel-snapshot').addEventListener('change', async (e) => {
    state.selectedSnapshotId = e.target.value;
    // 切换快照时自动匹配该快照对应的识别结果；若该快照尚未识别则清空旧识别，防止把旧图的抓取框叠加到新图上
    const curLinked = state.currentRecognition?.linked_snapshot_id;
    if (!state.selectedSnapshotId || curLinked !== state.selectedSnapshotId) {
      const matched = state.recognitions.find((r) => r.linked_snapshot_id === state.selectedSnapshotId);
      state.selectedRecognitionId = matched ? matched.id : '';
      $('sel-recognition').value = state.selectedRecognitionId;
    }
    await loadSelectedSnapshot();
    await loadSelectedRecognition({ syncSnapshot: false });
  });

  $('sel-recognition').addEventListener('change', async (e) => {
    state.selectedRecognitionId = e.target.value;
    await loadSelectedRecognition({ syncSnapshot: true });
  });

  $('sel-report').addEventListener('change', async (e) => {
    state.selectedReportId = e.target.value;
    await loadSelectedReport();
  });

  $('btn-refresh-data').addEventListener('click', () => {
    refreshArtifactLists({ autoSelectLatest: false });
    fetchInitialStatus();
    showToast('已刷新数据列表与状态', 'ok', 2000);
  });

  document.querySelectorAll('.view-tabs button[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.getAttribute('data-view');
      state.viewMode = mode;
      document.querySelectorAll('.view-tabs button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      viewer?.setMode(mode);
      if (mode !== 'depth' && mode !== 'split') {
        $('pixel-tooltip').style.display = 'none';
      }
    });
  });

  // 图层复选框
  const layerMap = [
    ['lyr-centerline', 'centerline'],
    ['lyr-boundary', 'boundary'],
    ['lyr-grasp', 'grasp'],
    ['lyr-directions', 'directions'],
    ['lyr-labels', 'labels'],
  ];
  for (const [elId, key] of layerMap) {
    $(elId).addEventListener('change', (e) => {
      viewer?.setLayerVisibility(key, e.target.checked);
    });
  }
  $('lyr-overlay-base').addEventListener('change', (e) => {
    viewer?.setUseOverlayBase(e.target.checked);
  });

  // 缩放按钮
  $('btn-zoom-in').addEventListener('click', () => viewer?.zoomBy(1.25));
  $('btn-zoom-out').addEventListener('click', () => viewer?.zoomBy(1 / 1.25));
  $('btn-zoom-reset').addEventListener('click', () => viewer?.resetView());

  // 右栏任务中断与日志控制
  $('btn-task-abort').addEventListener('click', async () => {
    try {
      await apiPost('/api/tasks/cancel', {});
      showToast('已请求安全中断当前任务', 'warn');
    } catch (err) {
      showToast(err.message, 'err');
    }
  });

  $('btn-log-autoscroll').addEventListener('click', (e) => {
    state.logAutoScroll = !state.logAutoScroll;
    e.target.textContent = state.logAutoScroll ? '自动滚动: 开' : '自动滚动: 暂停';
    if (state.logAutoScroll) {
      const term = $('log-terminal');
      term.scrollTop = term.scrollHeight;
    }
  });

  $('btn-log-clear').addEventListener('click', async () => {
    state.logLines = [];
    rerenderAllLogs();
    try {
      await apiPost('/api/logs/clear', {});
    } catch {
      /* 仅清前端也允许 */
    }
  });
}

/* ==================== 启动入口 ==================== */
async function bootstrap() {
  viewer = new VisionCanvasViewer($('vision-canvas'), {
    onSelectCandidate: (cid) => selectCandidate(cid),
    onPointerImageMove: handlePointerImageMove,
    onZoomChange: (pct) => {
      $('zoom-pct').textContent = `${pct}%`;
    },
  });

  bindUIEvents();
  await fetchInitialStatus();
  await refreshArtifactLists({ autoSelectLatest: true });
  connectSSE();
}

bootstrap();
