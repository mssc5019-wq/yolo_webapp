/* ══════════════════════════════════════════════════
   YOLOv5 Web App — app.js  (완전 재작성)
   TensorFlow.js COCO-SSD 기반 실시간 객체 탐지
══════════════════════════════════════════════════ */

'use strict';

/* ─── 색상 팔레트 ──────────────────────────────── */
const PALETTE = [
  '#00d4ff','#7c3aed','#10b981','#f59e0b','#ef4444',
  '#ec4899','#8b5cf6','#06b6d4','#84cc16','#f97316',
  '#14b8a6','#a855f7','#eab308','#3b82f6','#22c55e',
  '#e11d48','#0ea5e9','#d946ef','#fb923c','#4ade80',
];
const _colorCache = {};
function getColor(cls) {
  if (!_colorCache[cls]) {
    _colorCache[cls] = PALETTE[Object.keys(_colorCache).length % PALETTE.length];
  }
  return _colorCache[cls];
}

/* ─── DOM 참조 ─────────────────────────────────── */
const videoEl    = document.getElementById('webcam');
const canvasEl   = document.getElementById('overlay');
const ctx        = canvasEl.getContext('2d');

const placeholderEl  = document.getElementById('placeholder');
const loadingDotsEl  = document.getElementById('loading-dots');
const loadingMsgEl   = document.getElementById('loading-msg');
const statusDotEl    = document.getElementById('status-dot');
const statusTextEl   = document.getElementById('status-text');

const startBtn  = document.getElementById('start-btn');
const stopBtn   = document.getElementById('stop-btn');
const pauseBtn  = document.getElementById('pause-btn');
const resetBtn  = document.getElementById('reset-btn');
const saveBtnEl = document.getElementById('save-btn');
const clearLogBtn = document.getElementById('clear-log');

const confSlider = document.getElementById('conf-slider');
const confValEl  = document.getElementById('conf-val');
const skipSlider = document.getElementById('skip-slider');
const skipValEl  = document.getElementById('skip-val');

const toggleBoxEl   = document.getElementById('toggle-box');
const toggleLabelEl = document.getElementById('toggle-lbl');   // ← HTML ID 수정 반영

const totalFramesEl  = document.getElementById('total-frames');
const totalObjectsEl = document.getElementById('total-objects');
const fpsDisplayEl   = document.getElementById('fps-display');
const curObjectsEl   = document.getElementById('cur-objects');
const classListEl    = document.getElementById('class-list');
const logListEl      = document.getElementById('log-list');

/* ─── 앱 상태 ──────────────────────────────────── */
let detModel     = null;   // COCO-SSD 모델
let camStream    = null;   // 웹캠 MediaStream
let loopRunning  = false;  // 탐지 루프 실행 중 여부
let isPaused     = false;
let frameCount   = 0;
let totalDets    = 0;
let classCounts  = {};
const logQueue   = [];
const MAX_LOG    = 50;

let fpsCount  = 0;
let fpsTimer  = performance.now();

/* ─── 사용자 설정 ──────────────────────────────── */
let cfgConfidence = 0.40;   // 초기값 40% (탐지 잘 되도록 낮춤)
let cfgFrameSkip  = 1;
let cfgShowBox    = true;
let cfgShowLabel  = true;

/* ─── 슬라이더·토글 이벤트 ────────────────────── */
confSlider.addEventListener('input', () => {
  cfgConfidence = confSlider.value / 100;
  confValEl.textContent = confSlider.value + '%';
});

skipSlider.addEventListener('input', () => {
  cfgFrameSkip = parseInt(skipSlider.value, 10);
  skipValEl.textContent = cfgFrameSkip === 1
    ? '1 (모든 프레임)'
    : `${cfgFrameSkip} (${cfgFrameSkip}프레임마다)`;
});

if (toggleBoxEl) {
  toggleBoxEl.addEventListener('change', () => { cfgShowBox = toggleBoxEl.checked; });
}
if (toggleLabelEl) {
  toggleLabelEl.addEventListener('change', () => { cfgShowLabel = toggleLabelEl.checked; });
}

/* ─── 상태 표시 ────────────────────────────────── */
function setStatus(cls, msg) {
  statusDotEl.className = 'status-dot' + (cls ? ' ' + cls : '');
  statusTextEl.textContent = msg;
}

/* ─── 모델 로드 ────────────────────────────────── */
async function ensureModel() {
  if (detModel) return;

  setStatus('loading', '모델 로딩 중...');
  loadingDotsEl.style.display = 'flex';
  loadingMsgEl.style.display  = 'block';
  loadingMsgEl.textContent    = 'COCO-SSD 모델 다운로드 중... (첫 실행 시 수십 초 소요)';

  try {
    // mobilenet_v2 로 시도 (lite 보다 정확도 높음)
    detModel = await cocoSsd.load({ base: 'mobilenet_v2' });
    loadingMsgEl.textContent = '✅ 모델 로드 완료!';
  } catch (err) {
    console.error('Model load failed:', err);
    setStatus('', '❌ 모델 로드 실패 — 새로고침해 주세요');
    loadingMsgEl.textContent = '모델 로드 실패. 페이지를 새로고침해 주세요.';
    throw err;
  }
}

/* ─── 웹캠 시작 ────────────────────────────────── */
startBtn.addEventListener('click', async () => {
  startBtn.disabled = true;
  setStatus('loading', '초기화 중...');

  try {
    /* 1) 모델 로드 */
    await ensureModel();

    /* 2) 웹캠 스트림 요청 */
    loadingMsgEl.textContent = '카메라 권한 요청 중...';
    camStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width:  { ideal: 1280 },
        height: { ideal: 720  },
        facingMode: 'user'
      },
      audio: false
    });

    /* 3) video 엘리먼트에 연결 */
    videoEl.srcObject = camStream;
    videoEl.muted     = true;
    videoEl.playsInline = true;

    /* 4) 메타데이터 로드 및 재생 대기 */
    await new Promise((resolve, reject) => {
      videoEl.onloadedmetadata = () => {
        videoEl.play().then(resolve).catch(reject);
      };
      videoEl.onerror = reject;
      // 이미 데이터 있으면 즉시 resolve
      if (videoEl.readyState >= 2) {
        videoEl.play().then(resolve).catch(reject);
      }
    });

    /* 5) Canvas 크기를 video 실제 해상도에 맞춤 */
    syncCanvas();

    /* 6) UI 전환 */
    placeholderEl.style.display = 'none';
    stopBtn.disabled   = false;
    pauseBtn.disabled  = false;
    saveBtnEl.disabled = false;
    setStatus('active', '탐지 중...');
    isPaused = false;

    /* 7) 탐지 루프 시작 */
    loopRunning = true;
    requestAnimationFrame(detectionLoop);

  } catch (err) {
    startBtn.disabled = false;
    placeholderEl.style.display = 'flex';
    loadingDotsEl.style.display = 'none';

    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      loadingMsgEl.style.display  = 'block';
      loadingMsgEl.textContent    = '❌ 카메라 권한이 거부됐습니다. 브라우저 설정에서 허용해 주세요.';
      setStatus('', '카메라 권한 거부');
    } else if (err.name === 'NotFoundError') {
      loadingMsgEl.style.display  = 'block';
      loadingMsgEl.textContent    = '❌ 카메라를 찾을 수 없습니다. 연결 상태를 확인해 주세요.';
      setStatus('', '카메라 없음');
    } else {
      loadingMsgEl.style.display  = 'block';
      loadingMsgEl.textContent    = '❌ 오류: ' + err.message;
      setStatus('', '오류 발생');
      console.error(err);
    }
  }
});

/* ─── 정지 ─────────────────────────────────────── */
stopBtn.addEventListener('click', () => {
  stopAll();
  resetUI();
  setStatus('', '정지됨');
});

/* ─── 일시정지 / 재개 ──────────────────────────── */
pauseBtn.addEventListener('click', () => {
  isPaused = !isPaused;
  if (isPaused) {
    pauseBtn.innerHTML = '<i class="fa-solid fa-play"></i> 재개';
    setStatus('', '일시정지');
  } else {
    pauseBtn.innerHTML = '<i class="fa-solid fa-pause"></i> 일시정지';
    setStatus('active', '탐지 중...');
    if (loopRunning) requestAnimationFrame(detectionLoop);
  }
});

/* ─── 통계 초기화 ──────────────────────────────── */
resetBtn.addEventListener('click', resetStats);

/* ─── 로그 지우기 ──────────────────────────────── */
clearLogBtn.addEventListener('click', () => {
  logQueue.length = 0;
  logListEl.innerHTML = '<p class="empty-msg">탐지된 객체가 여기에 기록됩니다</p>';
});

/* ─── 프레임 저장 ──────────────────────────────── */
saveBtnEl.addEventListener('click', () => {
  const tmp    = document.createElement('canvas');
  tmp.width    = canvasEl.width;
  tmp.height   = canvasEl.height;
  const tCtx   = tmp.getContext('2d');

  // video는 CSS transform:scaleX(-1)이므로 그릴 때 다시 뒤집어서 정방향으로 저장
  tCtx.save();
  tCtx.translate(tmp.width, 0);
  tCtx.scale(-1, 1);
  tCtx.drawImage(videoEl, 0, 0, tmp.width, tmp.height);
  tCtx.restore();

  // 바운딩 박스 오버레이 합성
  tCtx.drawImage(canvasEl, 0, 0);

  const a = document.createElement('a');
  a.download = `detection_frame_${frameCount}.png`;
  a.href     = tmp.toDataURL('image/png');
  a.click();
});

/* ─── Canvas 크기 동기화 ───────────────────────── */
function syncCanvas() {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (vw > 0 && vh > 0) {
    canvasEl.width  = vw;
    canvasEl.height = vh;
  } else {
    // 폴백: 컨테이너 크기
    const wrap = document.getElementById('video-wrap');
    canvasEl.width  = wrap.clientWidth  || 640;
    canvasEl.height = wrap.clientHeight || 360;
  }
}

/* ─── 메인 탐지 루프 ───────────────────────────── */
let _loopBusy = false;   // 비동기 추론 중 중복 호출 방지

async function detectionLoop() {
  if (!loopRunning || isPaused) return;

  frameCount++;
  totalFramesEl.textContent = frameCount;

  // frame_skip
  if (frameCount % cfgFrameSkip !== 0) {
    requestAnimationFrame(detectionLoop);
    return;
  }

  // FPS 측정
  fpsCount++;
  const now = performance.now();
  if (now - fpsTimer >= 1000) {
    fpsDisplayEl.textContent = fpsCount;
    fpsCount = 0;
    fpsTimer = now;
  }

  // video 준비 확인
  if (videoEl.readyState < 2 || videoEl.videoWidth === 0) {
    requestAnimationFrame(detectionLoop);
    return;
  }

  // canvas 크기 틀어졌으면 재동기화
  if (canvasEl.width !== videoEl.videoWidth) syncCanvas();

  // 추론 중복 방지
  if (_loopBusy) {
    requestAnimationFrame(detectionLoop);
    return;
  }
  _loopBusy = true;

  try {
    /* ── 추론 ── */
    const predictions = await detModel.detect(videoEl, 20, cfgConfidence);

    /* ── 캔버스 클리어 ── */
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

    /* ── 시각화 ── */
    renderBoxes(predictions);

    /* ── 통계 갱신 ── */
    curObjectsEl.textContent  = predictions.length;
    totalDets += predictions.length;
    totalObjectsEl.textContent = totalDets;
    updateClassPanel(predictions);

    /* ── 로그 ── */
    predictions.forEach(p => appendLog(p.class, p.score));

  } catch (e) {
    console.warn('[detection]', e);
  }

  _loopBusy = false;
  if (loopRunning && !isPaused) requestAnimationFrame(detectionLoop);
}

/* ─── 바운딩 박스 렌더링 ─────────────────────────
   ※ video CSS에 transform:scaleX(-1) 적용 중
      → canvas 좌표도 좌우 반전해서 그려야 일치
─────────────────────────────────────────────── */
function renderBoxes(predictions) {
  const W = canvasEl.width;

  predictions.forEach(pred => {
    const [bx, by, bw, bh] = pred.bbox;
    const label = pred.class;
    const pct   = Math.round(pred.score * 100);
    const color = getColor(label);

    // 좌우 반전 (mirror)
    const rx = W - bx - bw;

    if (cfgShowBox) {
      /* 반투명 fill */
      ctx.fillStyle = hexToRgba(color, 0.08);
      ctx.fillRect(rx, by, bw, bh);

      /* 테두리 */
      ctx.shadowColor = color;
      ctx.shadowBlur  = 10;
      ctx.strokeStyle = color;
      ctx.lineWidth   = 2;
      ctx.strokeRect(rx, by, bw, bh);
      ctx.shadowBlur  = 0;

      /* 코너 장식 */
      drawCorners(rx, by, bw, bh, color);
    }

    if (cfgShowLabel) {
      const text = `${label}  ${pct}%`;
      const fontSize = Math.max(12, Math.min(16, bw * 0.13));
      ctx.font = `600 ${fontSize}px Inter, sans-serif`;
      const tw = ctx.measureText(text).width + 12;
      const ty = Math.max(0, by - 26);

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(rx, ty, tw, 24, 4);
      ctx.fill();

      ctx.fillStyle = '#000';
      ctx.fillText(text, rx + 6, ty + 17);
    }
  });
}

/* ─── 코너 장식 ─────────────────────────────────── */
function drawCorners(x, y, w, h, color) {
  const len = Math.min(w, h, 30) * 0.4;
  ctx.strokeStyle = color;
  ctx.lineWidth   = 3;
  ctx.shadowColor = color;
  ctx.shadowBlur  = 12;

  const segs = [
    [[x, y + len], [x, y], [x + len, y]],
    [[x + w - len, y], [x + w, y], [x + w, y + len]],
    [[x, y + h - len], [x, y + h], [x + len, y + h]],
    [[x + w - len, y + h], [x + w, y + h], [x + w, y + h - len]],
  ];
  segs.forEach(([a, b, c]) => {
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.lineTo(...c);
    ctx.stroke();
  });
  ctx.shadowBlur = 0;
}

/* ─── 클래스 패널 갱신 ──────────────────────────── */
function updateClassPanel(predictions) {
  predictions.forEach(p => {
    classCounts[p.class] = (classCounts[p.class] || 0) + 1;
  });

  const sorted = Object.entries(classCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10);

  if (!sorted.length) {
    classListEl.innerHTML = '<p class="empty-msg">탐지를 시작하면 여기에<br/>결과가 표시됩니다</p>';
    return;
  }
  classListEl.innerHTML = sorted.map(([lbl, cnt]) => {
    const c = getColor(lbl);
    return `<div class="class-item">
      <span style="color:${c};font-weight:600">${lbl}</span>
      <span class="class-count" style="background:${c}22;color:${c};border:1px solid ${c}44">${cnt}</span>
    </div>`;
  }).join('');
}

/* ─── 탐지 로그 ─────────────────────────────────── */
function appendLog(label, score) {
  // 너무 자주 같은 클래스면 스킵 (노이즈 감소)
  if (logQueue.length && logQueue[logQueue.length - 1].label === label) return;

  const emptyEl = logListEl.querySelector('.empty-msg');
  if (emptyEl) emptyEl.remove();

  const color = getColor(label);
  const div   = document.createElement('div');
  div.className = 'log-item';
  div.innerHTML = `
    <span style="color:${color};font-size:.7rem">●</span>
    <span>${label}</span>
    <span class="log-conf">${Math.round(score * 100)}%</span>`;
  logListEl.prepend(div);

  logQueue.push({ label, el: div });
  if (logQueue.length > MAX_LOG) {
    const old = logQueue.shift();
    old.el.remove();
  }
}

/* ─── 정지 & UI 리셋 헬퍼 ──────────────────────── */
function stopAll() {
  loopRunning = false;
  _loopBusy   = false;
  isPaused    = false;
  if (camStream) {
    camStream.getTracks().forEach(t => t.stop());
    camStream = null;
  }
  videoEl.srcObject = null;
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
}

function resetUI() {
  startBtn.disabled  = false;
  stopBtn.disabled   = true;
  pauseBtn.disabled  = true;
  saveBtnEl.disabled = true;
  pauseBtn.innerHTML = '<i class="fa-solid fa-pause"></i> 일시정지';
  placeholderEl.style.display = 'flex';
  loadingDotsEl.style.display = 'none';
  loadingMsgEl.style.display  = 'none';
  placeholderEl.querySelector('p').textContent = '웹캠 시작 버튼을 누르면\n실시간 탐지가 시작됩니다';
}

function resetStats() {
  frameCount = 0; totalDets = 0; classCounts = {};
  logQueue.length = 0;
  totalFramesEl.textContent  = '0';
  totalObjectsEl.textContent = '0';
  fpsDisplayEl.textContent   = '0';
  curObjectsEl.textContent   = '0';
  classListEl.innerHTML = '<p class="empty-msg">탐지를 시작하면 여기에<br/>결과가 표시됩니다</p>';
  logListEl.innerHTML   = '<p class="empty-msg">탐지된 객체가 여기에 기록됩니다</p>';
}

/* ─── 유틸 ─────────────────────────────────────── */
function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

/* ─── 코드 탭 토글 ──────────────────────────────── */
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.code-block').forEach(b => b.classList.add('hidden'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.remove('hidden');
  });
});

/* ─── 파티클 생성 ───────────────────────────────── */
(function () {
  const container = document.getElementById('particles');
  if (!container) return;
  for (let i = 0; i < 30; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    p.style.cssText = `
      left:${Math.random() * 100}%;
      top:${Math.random() * 100}%;
      --dur:${7 + Math.random() * 8}s;
      animation-delay:${Math.random() * 7}s;
      width:${1 + Math.random() * 2}px;
      height:${1 + Math.random() * 2}px;
      opacity:${0.2 + Math.random() * 0.4};
    `;
    container.appendChild(p);
  }
})();

/* ─── 스크롤 nav 효과 ───────────────────────────── */
window.addEventListener('scroll', () => {
  document.getElementById('navbar').style.background =
    window.scrollY > 50 ? 'rgba(5,10,20,.97)' : 'rgba(5,10,20,.82)';
}, { passive: true });

/* ─── 창 resize 시 canvas 재동기화 ─────────────── */
window.addEventListener('resize', () => {
  if (camStream) syncCanvas();
}, { passive: true });

/* ─── 페이지 떠날 때 스트림 정리 ───────────────── */
window.addEventListener('beforeunload', stopAll);
