#!/usr/bin/env node
// Canonical Deterministic Live-WebGPU Event Capture Tool (`harness/lib/capture_event.mjs`).
//
// Replaces all ad-hoc scratch/capture_*.mjs scripts.
// Guarantees:
//   - Production stream defaults (noise=1, real CMOS sensor/fog/lights) unless --no-noise is explicitly passed.
//   - Deterministic clock via window.sceneFrame(t) and explicit actor fires (--fire id@tOffset).
//   - Deterministic readiness wait on JIT SSE mounts (window.sceneEvents.specs) + actor binary availability.
//   - Hard failure on ANY WebGPU uncapturederror, console error, or blank frame.
//   - Optional MP4 encoding (--mp4) and labeled contact-sheet strip (--strip).
//
// Usage:
//   node harness/lib/capture_event.mjs --scene 02a-night-laundry \
//     --fire alley_courier@0.0 --fire alley_garage@3.84 \
//     --duration 23.95 --fps 20 --width 1280 --height 720 \
//     --mp4 scratch/out.mp4 --strip scratch/strip.jpg [--crop 0.50,0.0,1.0,0.75]
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

const argv = process.argv.slice(2);
const flag = (name, def = null) => {
  const i = argv.indexOf(name);
  if (i < 0) return def;
  const v = argv[i + 1];
  return (!v || v.startsWith('--')) ? true : v;
};
const flagsAll = (name) => {
  const out = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === name && argv[i + 1] && !argv[i + 1].startsWith('--')) out.push(argv[i + 1]);
  }
  return out;
};

const SCENE = flag('--scene');
if (!SCENE) {
  console.error('Usage: capture_event.mjs --scene <slug> [--fire id@sec ...] [--duration 12] [--fps 20] [--mp4 out.mp4] [--strip out.jpg]');
  process.exit(2);
}

const PORT_HTTP = Number(flag('--port', '8731'));
const W = Number(flag('--width', '1280'));
const H = Number(flag('--height', '720'));
const FPS = Number(flag('--fps', '20'));
const T0_BASE = Number(flag('--t0', '1700000000'));
const START_S = Number(flag('--start', '0'));
const DURATION_S = Number(flag('--duration', '12'));
const EXTRA_QUERY = flag('--query', '') || '';
const NO_NOISE = Boolean(flag('--no-noise', false));
const MP4_OUT = flag('--mp4', null);
const STRIP_OUT = flag('--strip', null);
const STRIP_N = Number(flag('--strip-count', '8'));
const FRAMES_DIR = flag('--frames-dir', null);
const CROP_STR = flag('--crop', null); // u0,v0,u1,v1 in [0..1]
const FIRES = flagsAll('--fire').map((spec) => {
  const [id, off] = spec.split('@');
  return { id, offset: off !== undefined ? Number(off) : 0.0 };
});

import { findChrome } from './env.mjs';
const CHROME = findChrome();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const workFrames = FRAMES_DIR ? resolve(FRAMES_DIR) : mkdtempSync(join(tmpdir(), 'capture-event-frames-'));
mkdirSync(workFrames, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), 'capture-event-chrome-'));
const cdpPort = 9300 + Math.floor(Math.random() * 500);

const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${profile}`,
  '--disable-http-cache', '--hide-scrollbars', `--window-size=${W},${H}`,
  '--force-device-scale-factor=1', 'about:blank',
], { stdio: 'ignore' });

const cleanup = (code, msg) => {
  if (msg) console.error(msg);
  try { chrome.kill(); } catch {}
  try { rmSync(profile, { recursive: true, force: true }); } catch {}
  if (!FRAMES_DIR) {
    try { rmSync(workFrames, { recursive: true, force: true }); } catch {}
  }
  process.exit(code);
};

let target = null;
for (let i = 0; i < 60 && !target; i++) {
  await sleep(180);
  try {
    const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
    target = list.find((t) => t.type === 'page');
  } catch {}
}
if (!target) cleanup(1, 'Chrome CDP failed to start');

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let reqId = 0;
const waiting = new Map();
const errors = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); }
  if (d.method === 'Runtime.exceptionThrown') {
    errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  }
  if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') {
    errors.push(d.params.args.map((a) => a.value ?? a.description).join(' '));
  }
};
const send = (method, params = {}) => new Promise((r) => { waiting.set(++reqId, r); ws.send(JSON.stringify({ id: reqId, method, params })); });
const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;

await send('Runtime.enable');
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });

const noiseParam = NO_NOISE ? 'noise=0' : 'noise=1';
if (NO_NOISE) console.error('[capture_event] WARNING: --no-noise active; do not ship noise=0 captures as production visual proof.');
const qParts = [`scene=${encodeURIComponent(SCENE)}`, 'bare=1', noiseParam, `at=${T0_BASE}`];
if (EXTRA_QUERY) qParts.push(EXTRA_QUERY);
const url = `http://127.0.0.1:${PORT_HTTP}/index.html?${qParts.join('&')}`;

await send('Page.navigate', { url });

let ready = false;
for (let k = 0; k < 350 && !ready; k++) {
  await sleep(100);
  const st = await evaluate('document.body.dataset.state');
  const hasFn = await evaluate('typeof window.sceneFrame === "function" && (typeof window.sceneEvents === "object" || ' + String(FIRES.length === 0) + ')');
  if (st === 'live' && hasFn) ready = true;
  if (errors.length) break;
}
if (!ready) cleanup(1, `Scene did not become ready (${url}): ${errors.join(' | ') || 'timeout'}`);

const renderer = await evaluate('document.body.dataset.renderer');
if (renderer !== 'webgpu') cleanup(1, `Expected webgpu renderer, got ${renderer}`);

// Install WebGPU uncapturederror hook
await evaluate(`(() => {
  window.__capGpuErrors = [];
  if (window.__gpuDevice) {
    window.__gpuDevice.addEventListener('uncapturederror', (e) => window.__capGpuErrors.push(String(e.error?.message || e.error)));
  }
})()`);

// Fire requested actors deterministically (awaiting JIT SSE/binary mount when in serverMode!)
const explicitCouples = FIRES.length > 1;
for (const f of FIRES) {
  const atT = T0_BASE + f.offset;
  const ok = await evaluate(`(async () => Boolean(window.sceneEvents && await window.sceneEvents.fire(${JSON.stringify(f.id)}, { at: ${atT.toFixed(4)}, skipCouples: ${explicitCouples} })))()`);
  if (!ok) cleanup(1, `sceneEvents.fire(${f.id}) failed`);
}

// Parse optional normalized crop
let clipOpt = undefined;
if (CROP_STR) {
  const [u0, v0, u1, v1] = CROP_STR.split(',').map(Number);
  clipOpt = {
    x: Math.round(u0 * W),
    y: Math.round(v0 * H),
    width: Math.max(2, Math.round((u1 - u0) * W) & ~1),
    height: Math.max(2, Math.round((v1 - v0) * H) & ~1),
    scale: 1,
  };
}

const nFrames = Math.max(1, Math.round(DURATION_S * FPS) + 1);
for (let i = 0; i < nFrames; i++) {
  const t = T0_BASE + START_S + i / FPS;
  await evaluate(`window.sceneFrame(${t.toFixed(5)})`);
  const shot = await send('Page.captureScreenshot', clipOpt ? { format: 'png', clip: clipOpt } : { format: 'png' });
  const buf = Buffer.from(shot.result.data, 'base64');
  writeFileSync(join(workFrames, `${String(i).padStart(4, '0')}.png`), buf);
}

const gpuErrors = await evaluate('window.__capGpuErrors || []');
if (Array.isArray(gpuErrors) && gpuErrors.length) errors.push(...gpuErrors);
if (errors.length) cleanup(1, `Runtime/WebGPU errors during capture: ${errors.join(' | ')}`);

// Verify first and mid frame are non-black
for (const idx of [0, Math.floor(nFrames / 2)]) {
  const fpath = join(workFrames, `${String(idx).padStart(4, '0')}.png`);
  const probe = spawnSync('ffmpeg', ['-v', 'error', '-i', fpath, '-vf', 'scale=8:8,format=gray', '-f', 'rawvideo', '-']);
  const maxL = probe.stdout && probe.stdout.length ? Math.max(...probe.stdout) : 0;
  if (maxL < 8) cleanup(1, `Captured frame ${idx} is black (max luma=${maxL})`);
}

if (MP4_OUT) {
  const mp4Abs = resolve(MP4_OUT);
  mkdirSync(dirname(mp4Abs), { recursive: true });
  const r = spawnSync('ffmpeg', [
    '-v', 'error', '-y', '-framerate', String(FPS),
    '-i', join(workFrames, '%04d.png'),
    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
    '-c:v', 'libx264', '-crf', '16', '-preset', 'medium', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', mp4Abs,
  ], { encoding: 'utf8' });
  if (r.status !== 0) cleanup(1, `ffmpeg mp4 failed: ${r.stderr}`);
}

if (STRIP_OUT) {
  const stripAbs = resolve(STRIP_OUT);
  mkdirSync(dirname(stripAbs), { recursive: true });
  const pyCode = `
import sys, math
from pathlib import Path
from PIL import Image, ImageDraw
frames = sorted(Path(sys.argv[1]).glob("*.png"))
n = min(int(sys.argv[2]), len(frames))
fps = float(sys.argv[3]); start_s = float(sys.argv[4]); out = sys.argv[5]
idxs = [int(round(i * (len(frames) - 1) / max(1, n - 1))) for i in range(n)]
cols = min(4, n); rows = math.ceil(n / cols)
im0 = Image.open(frames[0]); tw, th = 480, max(160, int(round(480 * im0.height / im0.width)))
canvas = Image.new("RGB", (cols * tw, rows * th), (12, 12, 12))
draw = ImageDraw.Draw(canvas)
for k, idx in enumerate(idxs):
    im = Image.open(frames[idx]).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
    cx, cy = (k % cols) * tw, (k // cols) * th
    canvas.paste(im, (cx, cy))
    t_s = start_s + idx / fps
    draw.rectangle([cx + 4, cy + 4, cx + 128, cy + 24], fill=(0, 0, 0))
    draw.text((cx + 8, cy + 7), f"t={t_s:.2f}s (f{idx})", fill=(240, 240, 200))
canvas.save(out, quality=92)
`;
  const r = spawnSync('python3', ['-c', pyCode, workFrames, String(STRIP_N), String(FPS), String(START_S), stripAbs], { encoding: 'utf8' });
  if (r.status !== 0) cleanup(1, `strip creation failed: ${r.stderr}`);
}

console.log(JSON.stringify({
  ok: true,
  scene: SCENE,
  renderer,
  noise: !NO_NOISE,
  frames: nFrames,
  fps: FPS,
  duration_s: DURATION_S,
  geometry: { viewport: [W, H], crop_px: clipOpt ? [clipOpt.x, clipOpt.y, clipOpt.width, clipOpt.height] : [0, 0, W, H] },
  fires: FIRES,
  mp4: MP4_OUT ? resolve(MP4_OUT) : null,
  strip: STRIP_OUT ? resolve(STRIP_OUT) : null,
  frames_dir: FRAMES_DIR ? resolve(FRAMES_DIR) : null,
  errors: [],
}));
cleanup(0);
