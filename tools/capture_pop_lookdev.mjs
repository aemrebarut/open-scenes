#!/usr/bin/env node
// tools/capture_pop_lookdev.mjs — deterministic lookdev shot list for web/games/pop/pop_live.html.
//
//   node tools/capture_pop_lookdev.mjs <prefix> [--size 1920x1080] [--only name,name] [--query plates=0]
//
// Writes <prefix><shot>.png for every shot (all 3 rooms in 2D and ±25° tilt, gameplay beats, Prince
// close-ups) through the real headless-Chrome WebGPU verifier (harness/lib/verify_live.mjs), which
// exits non-zero on any console / WebGPU error. The sim is paused and driven tick by tick, so
// before/after captures are frame-identical apart from the renderer change under test.
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const prefix = args[0];
if (!prefix || prefix.startsWith('--')) { console.error('usage: capture_pop_lookdev.mjs <prefix> [--size WxH] [--only a,b] [--query k=v]'); process.exit(2); }
const opt = (k, d) => { const i = args.indexOf(k); return i > 0 ? args[i + 1] : d; };
const size = opt('--size', '1920x1080');
const only = opt('--only', null)?.split(',');
const query = opt('--query', '');   // e.g. plates=0

// Installed once in the page: placement, camera and stepping helpers on top of window.__popDebug.
const PRELUDE = `(async () => {
  const D = window.__popDebug;
  for (const el of document.querySelectorAll('.hud')) el.style.display = 'none';
  D.loop.setPaused(true);
  const R = await import('/web/engine/camera_rig.js');
  const rig = D.cameraRig, baseGetState = rig.getState;
  const close = { on: false, s: { mode: 'free_orbit', projection2d: 'perspective', cutawayFrontWall: true, roomId: '',
    eye: [0, 0, 0], target: [0, 0, 0], view: new Float32Array(16), proj: new Float32Array(16), viewProj: new Float32Array(16), tiltYaw: 0, tiltPitch: 0 } };
  rig.getState = () => (close.on ? close.s : baseGetState());
  const release = () => { for (const a of ['left', 'right', 'up', 'down', 'careful', 'jump']) D.setAction(a, false); };
  window.__v2a = {
    place(x, z = 0, facing = 1) {
      release(); close.on = false; D.roomSim.reset(); D.playerSim.reset({ x, z, facing });
      D.stepTicks(2);
    },
    cam(mode, yawDeg = 0, pitchDeg = 0) {
      close.on = false;
      rig.resetToRoom(D.getState().pose.roomId, mode === 'tilt_3d' ? 'tilt_3d' : 'room_2d');
      if (mode === 'tilt_3d') rig.setTilt(yawDeg * Math.PI / 180, pitchDeg * Math.PI / 180);
      D.stepTicks(1);
    },
    // Close-up: camera dist m in front of the Prince (on -Y), aimed at height h, optional yaw (deg).
    close(dist = 3.6, h = 0.95, yawDeg = 0, fovDeg = 30) {
      const p = D.playerSim.getPose(), s = close.s, a = yawDeg * Math.PI / 180;
      s.target[0] = p.x; s.target[1] = 0; s.target[2] = p.z + h;
      s.eye[0] = p.x + dist * Math.sin(a); s.eye[1] = -dist * Math.cos(a); s.eye[2] = p.z + h + 0.25;
      s.roomId = p.roomId;
      R.mat4LookAt(s.eye, s.target, [0, 0, 1], s.view);
      const c = document.getElementById('view');
      R.mat4PerspectiveZO(fovDeg * Math.PI / 180, c.width / c.height, 0.05, 200, s.proj);
      R.mat4Mul(s.proj, s.view, s.viewProj);
      close.on = true;
      D.stepTicks(1);
    },
    hold(action, ticks) { D.setAction(action, true); D.stepTicks(ticks); },
    until(pred, max = 600) { for (let i = 0; i < max; i++) { const st = D.stepTicks(1); if (pred(st.pose, st)) return st; } return null; },
    release,
    state: () => D.getState(),
  };
  return 'ok';
})()`;

// [name, setup JS using V = window.__v2a]. Each shot ends with a short settle so flames/dust animate.
const SHOTS = [
  ['r0_2d', `V.place(3.2); V.cam('room_2d');`],
  ['r0_tilt_l', `V.place(3.2); V.cam('tilt_3d', -25, 0);`],
  ['r0_tilt_r', `V.place(3.2); V.cam('tilt_3d', 25, 0);`],
  ['r0_tilt_up', `V.place(3.2); V.cam('tilt_3d', 12, 15);`],
  ['r0_climb', `V.place(5.45, 0, 1); V.cam('room_2d'); V.hold('up', 1);
     V.until((p) => p.state === 'LEDGE_CLIMB_UP', 400); V.until(() => false, 22);`],
  ['r1_2d_gate_closed', `V.place(13.0); V.cam('room_2d');`],
  ['r1_plate_gate_opening', `V.place(15.2); V.cam('room_2d'); V.until(() => false, 55);`],
  ['r1_tilt_l', `V.place(15.2); V.cam('tilt_3d', -25, 0); V.until(() => false, 55);`],
  ['r1_tilt_r', `V.place(13.0); V.cam('tilt_3d', 25, 0);`],
  ['r1_crouch_lintel', `V.place(18.2); V.cam('room_2d'); V.hold('down', 40);`],
  ['r2_2d', `V.place(25.9); V.cam('room_2d');`],
  ['r2_tilt_l', `V.place(25.9); V.cam('tilt_3d', -25, 0);`],
  ['r2_tilt_r', `V.place(25.9); V.cam('tilt_3d', 25, 0);`],
  ['r2_exit', `V.place(33.0); V.cam('room_2d');`],
  ['prince_idle_close', `V.place(3.2); V.close(3.4, 0.95, 0);`],
  ['prince_idle_close_3q', `V.place(3.2); V.close(3.4, 0.95, -30);`],
  ['prince_run_close', `V.place(1.5); V.hold('right', 70); V.close(4.0, 0.95, 0);`],
  ['prince_crouch_close', `V.place(18.2); V.hold('down', 40); V.close(3.0, 0.6, 0);`],
  ['prince_r2_close', `V.place(25.9, 0, 1); V.close(3.4, 0.95, 0);`],
];

const steps = ['--size', size, '--eval', PRELUDE];
for (const [name, js] of SHOTS) {
  if (only && !only.includes(name)) continue;
  steps.push('--eval', `(() => { const V = window.__v2a; ${js} V.until(() => false, 6); return V.state().pose.state + ' @' + V.state().pose.x.toFixed(2) + ' gpuErr=' + V.state().gpuErrors; })()`);
  steps.push('--snap', `${prefix}${name}.png`);
}
const r = spawnSync('node', [path.join(ROOT, 'harness/lib/verify_live.mjs'), `web/games/pop/pop_live.html${query ? `?${query}` : ''}`, ...steps], { cwd: ROOT, encoding: 'utf8' });
process.stdout.write(r.stdout);
process.stderr.write(r.stderr);
process.exit(r.status ?? 1);
