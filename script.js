const VERSION = '0.10.14';
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const art = document.createElement('canvas'), actx = art.getContext('2d');
const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true });

// Fixed drawing resolution, so hearts never move once placed
const portrait = window.innerWidth < 700;
const W = canvas.width = art.width = portrait ? 720 : 1280;
const H = canvas.height = art.height = portrait ? 960 : 720;

let strokes = [], backup = null, popping = [], sparks = [];
let current = null, last = null, cursor = null;
let landmarker = null, stream = null, session = 0;
let lastVideoTime = -1, lastSeen = 0, errors = 0;
let stable = 'none', candidate = 'none', frames = 0, since = 0, fired = false;

/* ---------- Heart rendering ---------- */
const heartPath = new Path2D('M0 .45C-.2 .25-.55 .05-.5-.2C-.46-.45-.12-.48 0-.22C.12-.48.46-.45.5-.2C.55 .05.2 .25 0 .45Z');

function drawHeart(c, h, scale = 1) {
  c.save();
  c.translate(h.x, h.y);
  c.rotate(h.r);
  c.scale(h.s * scale, h.s * scale);
  c.fillStyle = h.c;
  c.fill(heartPath);
  c.restore();
}

function redraw() {
  popping = [];
  actx.clearRect(0, 0, W, H);
  strokes.flat().forEach(h => drawHeart(actx, h));
}

function addHeart(x, y, size) {
  const h = {
    x, y,
    s: size * (0.8 + Math.random() * 0.45),
    r: $('rotate').checked ? (Math.random() - 0.5) * 0.9 : 0,
    c: $('color').value
  };
  current.push(h);
  popping.push({ h, t: performance.now() });
  if ($('sparkle').checked && Math.random() < 0.2) {
    sparks.push({ x: x + (Math.random() - 0.5) * size * 2, y: y + (Math.random() - 0.5) * size * 2, t: performance.now() });
  }
}

// One main heart on the path, plus small ones along both edges
function place(x, y, nx, ny) {
  const size = +$('size').value;
  addHeart(x, y, size);
  if (!$('cluster').checked) return;
  for (const side of [-1, 1]) {
    const off = side * size * (0.6 + Math.random() * 0.3);
    addHeart(x + nx * off, y + ny * off, size * (0.35 + Math.random() * 0.25));
  }
}

function extendStroke(p) {
  if (!current) {
    current = [];
    strokes.push(current);
    backup = null;
    last = { x: p.x, y: p.y };
    place(p.x, p.y, 1, 0);
    return;
  }
  const gap = +$('spacing').value;
  let d = Math.hypot(p.x - last.x, p.y - last.y);
  while (d >= gap) {
    const ux = (p.x - last.x) / d, uy = (p.y - last.y) / d;
    last = { x: last.x + ux * gap, y: last.y + uy * gap };
    place(last.x, last.y, -uy, ux);
    d -= gap;
  }
}

const endStroke = () => { current = null; };

function undo() {
  endStroke();
  if (!strokes.length && backup) { strokes = backup; backup = null; }
  else strokes.pop();
  redraw();
}

function clearAll() {
  endStroke();
  if (strokes.length) backup = strokes;
  strokes = [];
  sparks = [];
  redraw();
}

/* ---------- Smoothing (One Euro filter) ---------- */
function oneEuro(minCutoff = 1.4, beta = 0.012) {
  let x = null, dx = 0, t = 0;
  const alpha = (cut, dt) => 1 / (1 + 1 / (2 * Math.PI * cut * dt));
  const f = (value, now) => {
    if (x === null) { x = value; t = now; return x; }
    const dt = Math.max((now - t) / 1000, 0.001);
    t = now;
    dx += alpha(1, dt) * ((value - x) / dt - dx);
    x += alpha(minCutoff + beta * Math.abs(dx), dt) * (value - x);
    return x;
  };
  f.reset = () => { x = null; dx = 0; };
  return f;
}
const fx = oneEuro(), fy = oneEuro();

/* ---------- Gestures ---------- */
function classify(lm) {
  const dist = (a, b) => Math.hypot((lm[a].x - lm[b].x) * video.videoWidth, (lm[a].y - lm[b].y) * video.videoHeight);
  const [index, middle, ring, pinky] = [[8, 6], [12, 10], [16, 14], [20, 18]]
    .map(([tip, pip]) => dist(tip, 0) > dist(pip, 0) * 1.15);
  if (index && middle && ring && pinky) return 'palm';
  if (index && middle && !ring && !pinky) return 'two';
  if (index && !middle && !ring && !pinky) return 'draw';
  if (!index && !middle && !ring && !pinky) return 'fist';
  return 'none';
}

const LABELS = { draw: '☝️ Drawing', palm: '✋ Paused', two: '✌️ Undo', fist: '✊ Hold to clear', none: 'Hand detected', lost: 'No hand' };

function setGesture(name) {
  const el = $('gesture');
  if (el.textContent !== LABELS[name]) el.textContent = LABELS[name];
  el.className = 'chip' + (name === 'draw' ? ' draw' : name === 'lost' ? '' : ' on');
}

function resetTracking() {
  endStroke();
  cursor = null;
  stable = candidate = 'none';
  frames = 0;
  fx.reset(); fy.reset();
  setGesture('lost');
}

// Maps video coordinates to the mirrored, cover-fitted canvas
function videoBox() {
  const s = Math.max(W / video.videoWidth, H / video.videoHeight);
  const w = video.videoWidth * s, h = video.videoHeight * s;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

function handleHand(lm, now) {
  lastSeen = now;
  const box = videoBox();
  cursor = { x: fx(W - (box.x + lm[8].x * box.w), now), y: fy(box.y + lm[8].y * box.h, now) };

  const raw = classify(lm);
  if (raw !== candidate) { candidate = raw; frames = 0; }
  frames++;
  if (frames === 4 && raw !== stable) {
    stable = raw;
    since = now;
    fired = false;
    if (stable !== 'draw') endStroke();
  }
  setGesture(stable);

  if (stable === 'draw' && raw === 'draw') extendStroke(cursor);
  if (!fired && stable === 'two' && now - since > 350) { undo(); fired = true; }
  if (!fired && stable === 'fist' && now - since >= 2000) { clearAll(); fired = true; }
}

function track(now) {
  if (!stream || !landmarker || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  try {
    const result = landmarker.detectForVideo(video, now);
    errors = 0;
    if (result.landmarks.length) handleHand(result.landmarks[0], now);
    else if (now - lastSeen > 250) resetTracking();
  } catch (err) {
    console.error(err);
    if (++errors > 10) stopCamera('Hand tracking stopped working. Reload the page and start the camera again.');
  }
}

/* ---------- Render loop ---------- */
function render(now) {
  track(now);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, W, H);
  if (stream && !$('white').checked && video.readyState >= 2) {
    const box = videoBox();
    ctx.save();
    ctx.translate(W, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, box.x, box.y, box.w, box.h);
    ctx.restore();
  }
  ctx.drawImage(art, 0, 0);

  popping = popping.filter(({ h, t }) => {
    const p = Math.min((now - t) / 260, 1);
    if (p >= 1) { drawHeart(actx, h); drawHeart(ctx, h); return false; }
    const k = Math.max(p, 0) - 1;
    drawHeart(ctx, h, 1 + 2.7 * k ** 3 + 1.7 * k ** 2); // ease-out-back pop
    return true;
  });

  sparks = sparks.filter(s => now - s.t < 500);
  ctx.strokeStyle = $('color').value;
  ctx.lineWidth = 2;
  for (const s of sparks) {
    const p = Math.max((now - s.t) / 500, 0);
    ctx.globalAlpha = 1 - p;
    for (let i = 0; i < 4; i++) {
      const a = i * Math.PI / 2;
      ctx.beginPath();
      ctx.moveTo(s.x + Math.cos(a) * 4 * p, s.y + Math.sin(a) * 4 * p);
      ctx.lineTo(s.x + Math.cos(a) * (6 + 12 * p), s.y + Math.sin(a) * (6 + 12 * p));
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  if (cursor) {
    ctx.fillStyle = '#ff1630';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(cursor.x, cursor.y, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (stable === 'fist' && !fired) {
      ctx.strokeStyle = '#000';
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.arc(cursor.x, cursor.y, 28, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min((now - since) / 2000, 1));
      ctx.stroke();
    }
  }
  requestAnimationFrame(render);
}

/* ---------- Camera ---------- */
function showMessage(text, busy = false) {
  $('overlay').hidden = false;
  $('message').textContent = text;
  $('overlayStart').hidden = busy;
}

function setStatus(text, live) {
  $('camStatus').textContent = text;
  $('camStatus').className = 'chip' + (live ? ' on' : '');
}

function setButtons(running) {
  $('start').disabled = $('overlayStart').disabled = running;
  $('stop').disabled = !running;
}

async function loadModel() {
  if (landmarker) return;
  const { FilesetResolver, HandLandmarker } = await import(`${CDN}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
  const create = delegate => HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO',
    numHands: 1,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6
  });
  landmarker = await create('GPU').catch(() => create('CPU'));
}

function stopCamera(message = 'Camera stopped. Your artwork is safe.') {
  session++;
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  resetTracking();
  setButtons(false);
  setStatus('Camera off', false);
  // Keep the artwork visible once something has been drawn
  if (strokes.length && message.startsWith('Camera stopped')) $('overlay').hidden = true;
  else showMessage(message);
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage('This page cannot use the camera. Open it with Live Server or over HTTPS.');
    return;
  }
  const mine = ++session;
  setButtons(true);
  setStatus('Loading…', false);
  showMessage('Allow camera access when your browser asks.', true);
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    if (mine !== session) { media.getTracks().forEach(t => t.stop()); return; }
    stream = media;
    media.getVideoTracks()[0].onended = () => stopCamera('The camera disconnected. Reconnect it and start again.');
    video.srcObject = media;
    await video.play();
    showMessage('Loading hand tracking. The first time can take a moment.', true);
    await loadModel();
    if (mine !== session) return;
    lastVideoTime = -1;
    errors = 0;
    $('overlay').hidden = true;
    setStatus('Camera live', true);
  } catch (err) {
    if (mine !== session) return;
    console.error(err);
    const messages = {
      NotAllowedError: 'Camera access is blocked. Allow it from the icon in the address bar, then try again.',
      NotFoundError: 'No camera found. Connect a webcam and try again.',
      NotReadableError: 'Another app is using the camera. Close it and try again.'
    };
    stopCamera(messages[err.name] || 'Hand tracking could not load. Check your internet connection and try again.');
  }
}

/* ---------- Controls ---------- */
function download() {
  const out = document.createElement('canvas');
  out.width = W; out.height = H;
  const c = out.getContext('2d');
  if (!$('transparent').checked) { c.fillStyle = '#fff'; c.fillRect(0, 0, W, H); }
  strokes.flat().forEach(h => drawHeart(c, h));
  out.toBlob(blob => {
    if (!blob) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'heart-air-writing.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
}

$('start').onclick = $('overlayStart').onclick = startCamera;
$('stop').onclick = () => stopCamera();
$('undo').onclick = undo;
$('clear').onclick = clearAll;
$('download').onclick = download;
for (const id of ['size', 'spacing']) $(id).oninput = e => { $(id + 'Out').textContent = e.target.value; };
addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
});
addEventListener('pagehide', () => stream?.getTracks().forEach(t => t.stop()));
requestAnimationFrame(render);
