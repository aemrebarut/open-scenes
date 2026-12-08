#!/usr/bin/env node
/**
 * verify_live.mjs — Zero-dependency Node 24 headless Chrome Metal WebGPU verifier.
 *
 * Promotes the fast Scene 03 iteration loop into a single reusable harness command:
 *   ./harness/scene verify-live web/scene03_live.html?controls=1 \
 *     --fire drone_guided@500 --click 0.54,0.56@3200 --snap /tmp/out.png
 *
 * Features:
 *   - Ephemeral local HTTP server with full WebGPU/binary MIME types (.hmesh, .vgm, .glb, .bin)
 *   - Headless Chrome (--headless=new --enable-unsafe-webgpu --use-angle=metal) via native WebSocket CDP
 *   - Automatic readiness wait (#loading.done or body[data-state="live"])
 *   - Supports timed --fire <eventId>@<waitMs>, --click <u,v>@<waitMs>, --eval <js>, --snap <path>
 *   - Strict zero-error gate: exits 1 on ANY console.error, uncaught exception, or failed WebGPU load
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
import { findChrome } from './env.mjs';
const CHROME = findChrome();

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.bin': 'application/octet-stream',
  '.hmesh': 'application/octet-stream',
  '.vgm': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg',
  '.wav': 'audio/wav',
};

function parseArgs(argv) {
  const cfg = {
    url: 'web/scene03_live.html',
    width: 1280,
    height: 748,
    settleMs: 600,
    steps: [], // { kind: 'fire'|'click'|'wait'|'snap'|'eval', ... }
    finalSnap: null,
    finalEval: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--') && i === 0) {
      cfg.url = a;
    } else if (a === '--url') {
      cfg.url = argv[++i];
    } else if (a === '--size') {
      const [w, h] = argv[++i].split('x').map(Number);
      if (w > 0 && h > 0) { cfg.width = w; cfg.height = h; }
    } else if (a === '--wait') {
      cfg.steps.push({ kind: 'wait', ms: Number(argv[++i]) || 500 });
    } else if (a === '--fire') {
      const [id, msStr] = argv[++i].split('@');
      cfg.steps.push({ kind: 'fire', id, ms: Number(msStr) || 0 });
    } else if (a === '--click') {
      const [uv, msStr] = argv[++i].split('@');
      const [u, v] = uv.split(',').map(Number);
      cfg.steps.push({ kind: 'click', u, v, ms: Number(msStr) || 0 });
    } else if (a === '--snap') {
      cfg.steps.push({ kind: 'snap', out: argv[++i] });
    } else if (a === '--eval') {
      cfg.steps.push({ kind: 'eval', expr: argv[++i] });
    } else if (a === '--settle') {
      cfg.settleMs = Number(argv[++i]) || 600;
    }
  }
  return cfg;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startStaticServer() {
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
    const rel = urlPath.replace(/^\/+/, '') || 'web/index.html';
    const fp = path.join(ROOT, rel);
    if (!fp.startsWith(ROOT) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const ext = path.extname(fp).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(fp).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const server = await startStaticServer();
  const port = server.address().port;
  const userDir = `/tmp/chrome_verify_live_${Date.now()}_${process.pid}`;

  const chrome = spawn(CHROME, [
    '--headless=new',
    '--remote-debugging-port=0',
    '--no-sandbox',
    '--enable-unsafe-webgpu',
    '--use-angle=metal',
    '--autoplay-policy=no-user-gesture-required',
    `--window-size=${cfg.width},${cfg.height}`,
    `--user-data-dir=${userDir}`,
    'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  let wsUrl = null;
  chrome.stderr.on('data', (d) => {
    const m = d.toString().match(/ws:\/\/[^\s]+/);
    if (m && !wsUrl) wsUrl = m[0];
  });

  for (let i = 0; i < 80 && !wsUrl; i++) await sleep(100);
  if (!wsUrl) throw new Error('Timed out waiting for Chrome DevTools WebSocket URL');

  const cdpPort = Number(wsUrl.match(/:(\d+)\//)[1]);
  const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
  const pageTarget = targets.find((t) => t.type === 'page');
  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r, { once: true }));

  let msgId = 1;
  const pending = new Map();
  const errors = [];
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) reject(new Error(m.error.message));
      else resolve(m.result);
    } else if (m.method === 'Runtime.exceptionThrown') {
      errors.push('EXCEPTION: ' + (m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text));
    } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
      errors.push('CONSOLE.ERROR: ' + m.params.args.map((a) => a.value || a.description).join(' '));
    }
  });

  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = msgId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });

  const evalJs = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    }
    return r.result.value;
  };

  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', {
    width: cfg.width,
    height: cfg.height,
    deviceScaleFactor: 1,
    mobile: false,
  });

  const relUrl = cfg.url.startsWith('/') ? cfg.url : `/${cfg.url}`;
  const fullUrl = `http://127.0.0.1:${port}${relUrl}`;
  const tStart = Date.now();
  await send('Page.navigate', { url: fullUrl });

  let ready = false;
  for (let i = 0; i < 180; i++) {
    ready = await evalJs(`(() => {
      const ld = document.getElementById('loading');
      if (ld && ld.classList.contains('done')) return true;
      if (document.body?.dataset?.state === 'live') return true;
      return false;
    })()`);
    if (ready) break;
    if (errors.length > 0) break;
    await sleep(200);
  }
  const loadMs = Date.now() - tStart;
  if (!ready && errors.length === 0) errors.push('TIMEOUT: Page did not reach ready state within 36s');
  if (cfg.settleMs > 0) await sleep(cfg.settleMs);

  const outputs = [];
  for (const st of cfg.steps) {
    if (st.kind === 'wait') {
      await sleep(st.ms);
    } else if (st.kind === 'fire') {
      const res = await evalJs(`(() => {
        if (window.__scene03Director?.fireEvent) return window.__scene03Director.fireEvent(${JSON.stringify(st.id)});
        if (window.sceneEvents?.fire) return window.sceneEvents.fire(${JSON.stringify(st.id)});
        const btn = document.querySelector('[data-ev=' + JSON.stringify(${JSON.stringify(st.id)}) + ']');
        if (btn) { btn.click(); return true; }
        return false;
      })()`);
      outputs.push({ step: 'fire', id: st.id, ok: res });
      if (st.ms > 0) await sleep(st.ms);
    } else if (st.kind === 'click') {
      const res = await evalJs(`(() => {
        const c = document.getElementById('gpu') || document.getElementById('stream') || document.querySelector('canvas');
        if (!c) return { ok: false };
        const r = c.getBoundingClientRect();
        const cx = r.left + r.width * ${st.u}, cy = r.top + r.height * ${st.v};
        c.dispatchEvent(new PointerEvent('pointerdown', { clientX: cx, clientY: cy, button: 0, pointerId: 1, bubbles: true }));
        c.dispatchEvent(new PointerEvent('pointerup',   { clientX: cx, clientY: cy, button: 0, pointerId: 1, bubbles: true }));
        return { ok: true, u: ${st.u}, v: ${st.v} };
      })()`);
      outputs.push({ step: 'click', ...res });
      if (st.ms > 0) await sleep(st.ms);
    } else if (st.kind === 'eval') {
      const val = await evalJs(st.expr);
      outputs.push({ step: 'eval', value: val });
    } else if (st.kind === 'snap') {
      const outPath = path.resolve(st.out);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
      outputs.push({ step: 'snap', path: outPath });
    }
  }

  console.log(JSON.stringify({ url: cfg.url, ready, loadMs, errors, outputs }, null, 2));

  ws.close();
  chrome.kill();
  server.close();
  try { fs.rmSync(userDir, { recursive: true, force: true }); } catch {}

  if (!ready || errors.length > 0) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
