// Frame-time bench of web/botany_probe.html for one or more experiments (headless Chrome, this machine's GPU).
//   node harness/lib/botany_bench.mjs <out.json> <light> [exp_id ...]       (no exp id: the shipped bundle)
// Writes { "<exp_id|bundle>": { frame_ms, p95_ms, note } }; harness/judges/botany.py --bench reads it.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

const [out, light = 'headlight', ...ids] = process.argv.slice(2);
if (!out || out.startsWith('-') || !out.endsWith('.json') || resolve(dirname(out)) === resolve('.')) {
  console.error('Usage: node harness/lib/botany_bench.mjs <subdir/out.json> [light=headlight] [exp_id ...]');
  process.exit(2);
}
const HOST = process.env.DIRECTOR ?? 'http://localhost:8731';
import { findChrome } from './env.mjs';
const CHROME = findChrome();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const res = existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) : {};
for (const id of ids.length ? ids : ['bundle']) {
  const profile = mkdtempSync(join(tmpdir(), 'botany-bench-'));
  const port = 9300 + Math.floor(Math.random() * 500);
  const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--window-size=1920,1080', 'about:blank'], { stdio: 'ignore' });
  try {
    let target;
    for (let i = 0; i < 50 && !target; i++) { await sleep(200); try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page'); } catch {} }
    const ws = new WebSocket(target.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
    let n = 0; const wait = new Map();
    ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && wait.has(d.id)) { wait.get(d.id)(d); wait.delete(d.id); } };
    const send = (method, params = {}) => new Promise((r) => { wait.set(++n, r); ws.send(JSON.stringify({ id: n, method, params })); });
    const ev = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;
    await send('Runtime.enable'); await send('Page.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
    const q = `light=${light}&hud=0&t=0` + (id === 'bundle' ? '' : `&exp=${id}`);
    await send('Page.navigate', { url: `${HOST}/botany_probe.html?${q}` });
    let state = '';
    for (let i = 0; i < 300 && !['live', 'error'].includes(state); i++) { await sleep(200); state = await ev('document.body.dataset.state || ""'); }
    if (state !== 'live') { res[id] = { error: await ev('document.getElementById("hud").textContent') }; }
    else {
      const b = await ev('botanyBench(240)'); const st = await ev('JSON.stringify(window.botanyStats ? botanyStats() : {})');
      res[id] = { frame_ms: b.median_ms, p95_ms: b.p95_ms, light, stats: JSON.parse(st || '{}'), note: `botany_probe 1920x1080 MSAA4, ${b.note}` };
    }
    console.log(id, JSON.stringify(res[id]).slice(0, 200));
    ws.close();
  } finally { chrome.kill(); await sleep(300); try { rmSync(profile, { recursive: true, force: true }); } catch {} }
}
writeFileSync(out, JSON.stringify(res, null, 1));
