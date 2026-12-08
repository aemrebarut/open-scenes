#!/usr/bin/env node
// Reusable Live WebGPU Smoke, Lighting-Stress, and Multi-u Actor Audit CLI (`harness/lib/audit_actor.mjs`).
//
// Modes:
//   1. Multi-scene WebGPU zero-error smoke test:
//        node harness/lib/audit_actor.mjs --smoke [01c-dusk-corner,02a-night-laundry]
//   2. Multi-u actor strip capture (hold or fire):
//        node harness/lib/audit_actor.mjs --scene 01c-dusk-corner --actor aunt_walker --us 0.14,0.17,0.20 --out scratch/audit
//   3. Lighting stress matrix (default, wall=0, far=0, blackout, headlights):
//        node harness/lib/audit_actor.mjs --scene 02a-night-laundry --stress --out scratch/stress_02a
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const args = process.argv.slice(2);
const flag = (name, def = null) => {
  const i = args.indexOf(name);
  if (i < 0) return def;
  const v = args[i + 1];
  return (!v || v.startsWith('--')) ? true : v;
};

const PORT_HTTP = Number(flag('--port', '8731'));
const W = Number(flag('--width', '1920'));
const H = Number(flag('--height', '1080'));
import { findChrome } from './env.mjs';
const ROOT = resolve(new URL('../..', import.meta.url).pathname);
const CHROME = findChrome();

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function withChrome(fn) {
  const profile = mkdtempSync(join(tmpdir(), 'scene-audit-'));
  const cdpPort = 9300 + Math.floor(Math.random() * 500);
  const chrome = spawn(CHROME, [
    '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${profile}`,
    '--disable-http-cache', '--hide-scrollbars', `--window-size=${W},${H}`,
    '--force-device-scale-factor=1', 'about:blank',
  ], { stdio: 'ignore' });

  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(160);
    try {
      const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
      target = list.find((t) => t.type === 'page');
    } catch {}
  }
  if (!target) { chrome.kill(); throw new Error('Chrome CDP failed to start'); }

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0;
  const waiting = new Map();
  let errors = [];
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
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });

  const openScene = async (scene, extraQuery = '') => {
    errors = [];
    const q = extraQuery ? `&${extraQuery}` : '';
    const url = `http://127.0.0.1:${PORT_HTTP}/?scene=${scene}&at=1700000000${q}`;
    await send('Page.navigate', { url });
    let ready = false;
    for (let k = 0; k < 260 && !ready; k++) {
      await sleep(80);
      ready = (await evaluate('document.body.dataset.state')) === 'live'
        && (await evaluate('typeof window.sceneFrame')) === 'function';
      if (errors.length) break;
    }
    const renderer = await evaluate('document.body.dataset.renderer');
    return { ready, renderer, errors: errors.slice() };
  };

  try {
    return await fn({ send, evaluate, openScene, getErrors: () => errors.slice() });
  } finally {
    chrome.kill();
    try { rmSync(profile, { recursive: true, force: true }); } catch {}
  }
}

const smokeArg = flag('--smoke', false);
if (smokeArg) {
  const scenes = typeof smokeArg === 'string'
    ? smokeArg.split(',').map((s) => s.trim()).filter(Boolean)
    : readdirSync(join(ROOT, 'scenes')).filter((d) => existsSync(join(ROOT, 'scenes', d, 'bundle/bundle.json'))).sort();

  const results = await withChrome(async ({ evaluate, openScene }) => {
    const out = [];
    for (const sc of scenes) {
      const r = await openScene(sc);
      if (r.ready) await evaluate('window.sceneFrame(1700000000)');
      out.push({ scene: sc, ok: r.ready && r.renderer === 'webgpu' && r.errors.length === 0, renderer: r.renderer, errors: r.errors });
    }
    return out;
  });
  console.log(JSON.stringify({ smoke: results, pass: results.every((r) => r.ok) }, null, 2));
  process.exit(results.every((r) => r.ok) ? 0 : 1);
}

const scene = flag('--scene');
const outDir = flag('--out', 'scratch/audit_out');
if (!scene) {
  console.error('Usage: audit_actor.mjs --smoke [scenes] | --scene <slug> [--actor <id> --us 0.1,0.5 | --stress] --out <dir>');
  process.exit(1);
}
mkdirSync(outDir, { recursive: true });

if (flag('--stress', false)) {
  const cases = [
    ['default', ''],
    ['wall_off', 'wall=0'],
    ['far_off', 'far=0'],
    ['blackout', 'wall=0&far=0&alley=0'],
    ['car45', 'car=0.45'],
  ];
  const res = await withChrome(async ({ send, evaluate, openScene }) => {
    const log = [];
    for (const [name, q] of cases) {
      const r = await openScene(scene, q);
      await evaluate('window.sceneFrame(1700000000)');
      const shot = await send('Page.captureScreenshot', { format: 'png' });
      const fp = join(outDir, `${name}.png`);
      writeFileSync(fp, Buffer.from(shot.result.data, 'base64'));
      log.push({ name, renderer: r.renderer, errors: r.errors.length, file: fp });
    }
    return log;
  });
  console.log(JSON.stringify({ scene, stress: res }, null, 2));
  process.exit(0);
}

const actor = flag('--actor');
const us = String(flag('--us', '0.15,0.35,0.55,0.75')).split(',').map(Number);
const extraQ = String(flag('--query', 'noise=0&snow=0'));
const modeFire = !!flag('--fire', false);

const res = await withChrome(async ({ send, evaluate, openScene, getErrors }) => {
  const r = await openScene(scene, extraQ);
  if (!r.ready) throw new Error(`Scene ${scene} did not boot: ${r.errors.join(' | ')}`);
  let dur = 10.0;
  if (modeFire && actor) {
    dur = (await evaluate(`window.sceneEvents?.get('${actor}')?.duration_s`)) || 10.0;
    await evaluate(`window.sceneEvents.fire('${actor}', { at: 1700000000 })`);
  }
  const files = [];
  for (let i = 0; i < us.length; i++) {
    const u = us[i];
    if (actor) {
      if (modeFire) {
        const t = 1700000000 + u * dur;
        await evaluate(`window.sceneFrame(${t.toFixed(4)})`);
      } else {
        await evaluate(`window.sceneEvents.hold('${actor}', ${u})`);
        await evaluate('window.sceneFrame(1700000000)');
      }
    } else {
      await evaluate(`window.sceneFrame(${(1700000000 + u).toFixed(4)})`);
    }
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    const fp = join(outDir, `${String(i).padStart(3, '0')}_u${u.toFixed(3)}.png`);
    writeFileSync(fp, Buffer.from(shot.result.data, 'base64'));
    files.push(fp);
  }
  return { scene, actor, renderer: r.renderer, errors: getErrors(), files };
});
console.log(JSON.stringify(res, null, 2));
process.exit(res.errors.length ? 1 : 0);
