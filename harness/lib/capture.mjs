// Capture frames of the stream at fixed times through the Chrome DevTools protocol: one browser, one page load,
// then for each time: set the clock, wait for the page to say it drew that time, screenshot.
//   node harness/lib/capture.mjs <url without at=> <out_dir> <t0> <n> <dt> [width=1920] [height=1080]
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { findChrome } from './env.mjs';

const [url, out, t0, n, dt, W = '1920', H = '1080'] = process.argv.slice(2);
const CHROME = findChrome();
const profile = mkdtempSync(join(tmpdir(), 'scene-chrome-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--disable-http-cache', '--hide-scrollbars',
  `--window-size=${W},${H}`, '--force-device-scale-factor=1', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = (code, msg) => { if (msg) console.error(msg); chrome.kill(); try { rmSync(profile, { recursive: true, force: true }); } catch {} process.exit(code); };

let target;
for (let i = 0; i < 50 && !target; i++) { await sleep(200); try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page'); } catch {} }
if (!target) done(1, 'chrome did not start');
const ws = new WebSocket(target.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const waiting = new Map(); const errors = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); }
  if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map((a) => a.value ?? a.description).join(' ')); };
const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;

await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: +W, height: +H, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: `${url}${url.includes('?') ? '&' : '?'}at=${t0}` });
let ready = false;
for (let i = 0; i < 300 && !ready; i++) { await sleep(100); ready = (await evaluate('document.body.dataset.state')) === 'live' && (await evaluate('typeof window.sceneFrame')) === 'function'; if (errors.length) break; }
if (!ready) done(1, `the page did not come up: ${errors.join(' | ') || 'no error reported'}`);
console.log(`renderer: ${await evaluate('document.body.dataset.renderer')}`);
if (process.env.PERF) {   // how long a frame takes to draw: the live loop's frames a second, measured over 4 s (display rate caps it)
  await evaluate('window.sceneFrame(null)'); await sleep(1000);
  console.log('fps: ' + await evaluate('new Promise((r) => { let n = 0; const t0 = performance.now(); const f = () => { n++; performance.now() - t0 < 4000 ? requestAnimationFrame(f) : r((n / 4).toFixed(1)); }; requestAnimationFrame(f); })'));
  done(0);
}
mkdirSync(out, { recursive: true });
for (let i = 0; i < +n; i++) {
  const t = +t0 + i * +dt;
  await evaluate(`window.sceneFrame(${t})`);                      // resolves once that time has been drawn and presented
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(out, `${String(i).padStart(4, '0')}.png`), Buffer.from(shot.result.data, 'base64'));
}
done(errors.length ? 1 : 0, errors.join(' | '));
