// tests/pop/audio.test.mjs — node --test tests/pop/audio.test.mjs
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createWorldPriors } from '../../web/engine/priors.js';
import {
  createPopAudio, isLoopRecipe, listenerFromCamera, synthesize, validateSoundscape,
} from '../../web/games/pop/pop_audio.js';

const readJson = (rel) => JSON.parse(readFileSync(fileURLToPath(new URL(rel, import.meta.url)), 'utf8'));
const priors = createWorldPriors(readJson('../../scenes/04-pop-dungeon/scene_priors.json'));
const soundscape = readJson('../../scenes/04-pop-dungeon/soundscape.json');
const clone = () => structuredClone(soundscape);

const EVENTS = [
  'footstep', 'jump', 'land_soft', 'land_hard', 'ledge_grab', 'ledge_climb', 'plate_press',
  'gate_open', 'gate_close', 'gate_slam', 'tile_rattle', 'tile_fall', 'tile_break',
  'player_died', 'level_complete',
];
const SR = 24000;

const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `expected ${a} ≈ ${b}`);
const closeVec = (a, b, eps = 1e-6) => b.forEach((v, i) => close(a[i], v, eps));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cam2d = (roomId) => { const c = priors.getRoomById(roomId).camera2d; return { eye: c.pos, target: c.target }; };
const pose = (x, events = [], z = 0) => ({ x, y: 0, z, events });

// ── Minimal recording WebAudio fake (just what pop_audio touches) ──
class Param {
  constructor(v) { this.value = v; }
  setTargetAtTime(v) { this.value = v; }
}
class FakeNode {
  constructor(ctx, kind) { this.kind = kind; this.outputs = []; ctx.nodes.push(this); }
  connect(n) { this.outputs.push(n); return n; }
  disconnect() { this.outputs = []; }
}
class FakeAudioContext {
  constructor() {
    this.sampleRate = SR; this.currentTime = 0; this.state = 'suspended'; this.nodes = []; this.resumes = 0;
    this.destination = { kind: 'destination' };
    this.listener = {};
    for (const k of ['position', 'forward', 'up']) for (const a of 'XYZ') this.listener[k + a] = new Param(0);
  }
  createGain() { const n = new FakeNode(this, 'gain'); n.gain = new Param(1); return n; }
  createDynamicsCompressor() {
    const n = new FakeNode(this, 'compressor');
    for (const k of ['threshold', 'knee', 'ratio', 'attack', 'release']) n[k] = new Param(0);
    return n;
  }
  createConvolver() { const n = new FakeNode(this, 'convolver'); n.buffer = null; return n; }
  createPanner() {
    const n = new FakeNode(this, 'panner');
    for (const a of 'XYZ') n[`position${a}`] = new Param(0);
    return n;
  }
  createBufferSource() {
    const n = new FakeNode(this, 'source');
    Object.assign(n, { buffer: null, loop: false, playbackRate: new Param(1), started: false, stopped: false });
    n.start = (when, offset) => { n.started = true; n.offset = offset; };
    n.stop = () => { n.stopped = true; };
    return n;
  }
  createBuffer(channels, length, sampleRate) {
    const data = Array.from({ length: channels }, () => new Float32Array(length));
    return { numberOfChannels: channels, length, sampleRate, duration: length / sampleRate, getChannelData: (i) => data[i] };
  }
  async decodeAudioData(ab) { return { decoded: new Uint8Array(ab)[0], duration: 1 }; }
  resume() { this.resumes++; this.state = 'running'; return Promise.resolve(); }
  close() { this.state = 'closed'; return Promise.resolve(); }
  sources() { return this.nodes.filter((n) => n.kind === 'source' && n.started); }
}
const pannerOf = (src) => src.outputs[0].outputs.find((n) => n.kind === 'panner') ?? null;
const limiterOf = (ctx) => ctx.nodes.find((n) => n.kind === 'compressor' && n.outputs.includes(ctx.destination));
const masterOf = (ctx) => ctx.nodes.find((n) => n.kind === 'gain' && n.outputs.includes(limiterOf(ctx)));

describe('1. soundscape.json', () => {
  test('validates and declares every gameplay event as a one-shot', () => {
    assert.equal(validateSoundscape(clone()).scene, '04-pop-dungeon');
    const byId = new Map(soundscape.stems.map((s) => [s.id, s]));
    for (const id of EVENTS) {
      assert.ok(byId.has(id), `missing event stem "${id}"`);
      assert.ok(['event', 'stinger'].includes(byId.get(id).acoustics.kind), `${id} must be event|stinger`);
    }
  });

  test('has a cavern ambient bed and a torch-crackle emitter loop', () => {
    const kinds = soundscape.stems.map((s) => s.acoustics.kind);
    assert.ok(kinds.includes('ambient_bed'));
    assert.ok(kinds.includes('torch_emitter'));
  });

  test('rejects malformed manifests with descriptive errors', () => {
    const bad = (mutate, re) => { const s = clone(); mutate(s); assert.throws(() => validateSoundscape(s), re); };
    bad((s) => { s.stems[0].synth = 'nope'; }, /unknown synth/);
    bad((s) => { s.stems[1].id = s.stems[0].id; }, /duplicate stem id/);
    bad((s) => { delete s.stems.find((x) => x.id === 'footstep').acoustics.d_ref_m; }, /d_ref_m/);
    bad((s) => { s.stems.find((x) => x.id === 'footstep').synth = 'cavern_air'; }, /loop-ness/);
    bad((s) => { s.stems[0].file = '../secret.mp3'; }, /bare file name/);
    bad((s) => { s.stems[0].acoustics.kind = 'music'; }, /unknown acoustics.kind/);
    bad((s) => { s.master_gain = 0; }, /master_gain/);
  });
});

describe('2. procedural synthesis', () => {
  const recipes = [...new Set([...soundscape.stems.map((s) => s.synth), soundscape.reverb.synth])];

  test('every recipe renders finite, non-silent, peak-normalized audio', () => {
    for (const name of recipes) {
      const x = synthesize(name, SR);
      assert.ok(x instanceof Float32Array && x.length > 0, name);
      let peak = 0, sq = 0;
      for (const v of x) { assert.ok(Number.isFinite(v), `${name}: non-finite sample`); peak = Math.max(peak, Math.abs(v)); sq += v * v; }
      close(peak, 0.89, 1e-4);
      assert.ok(Math.sqrt(sq / x.length) > 0.01, `${name}: too quiet`);
    }
  });

  test('is deterministic', () => {
    assert.deepEqual(synthesize('stone_step', SR), synthesize('stone_step', SR));
  });

  test('one-shots end in silence (no tail click); loops wrap seamlessly', () => {
    for (const name of recipes) {
      const x = synthesize(name, SR);
      if (!isLoopRecipe(name)) { assert.ok(x[x.length - 1] === 0, `${name}: tail not faded`); continue; }
      let meanDelta = 0;
      for (let i = 1; i < x.length; i++) meanDelta += Math.abs(x[i] - x[i - 1]);
      meanDelta /= x.length - 1;
      assert.ok(Math.abs(x[0] - x[x.length - 1]) < 6 * meanDelta, `${name}: loop seam discontinuity`);
    }
  });

  test('unknown recipe throws', () => {
    assert.throws(() => synthesize('kazoo', SR), /unknown synth recipe/);
  });
});

describe('3. listener coordinate mapping', () => {
  test('default 2D camera: forward +Y, up +Z, right +X (world frame passes through)', () => {
    const L = listenerFromCamera(cam2d('room_01_entry'));
    closeVec(L.position, [6.0, -12.6, 2.5]);
    closeVec(L.forward, [0, 1, 0]);
    closeVec(L.up, [0, 0, 1]);
    closeVec(L.right, [1, 0, 0]);
  });

  test('orbiting to the back side flips which side a torch pans to', () => {
    const torch = priors.torches.find((t) => t.id === 'torch_r0_1').pos; // x = 3, left of room center
    const front = listenerFromCamera(cam2d('room_01_entry'));
    assert.ok(dot(sub(torch, front.position), front.right) < 0, 'torch should be on the left from the front');
    const back = listenerFromCamera({ eye: [6, 14, 2.5], target: [6, 0, 2.5] });
    assert.ok(dot(sub(torch, back.position), back.right) > 0, 'torch should be on the right from behind');
  });

  test('pitched and degenerate cameras still give an orthonormal basis', () => {
    for (const c of [
      { eye: [10, -8, 9], target: [12, 0, 1] },
      { eye: [5, 0, 20], target: [5, 0, 0] },      // straight down
      { eye: [1, 1, 1], target: [1, 1, 1] },       // eye == target
    ]) {
      const L = listenerFromCamera(c);
      for (const v of [L.forward, L.up, L.right]) close(Math.hypot(...v), 1, 1e-9);
      close(dot(L.forward, L.up), 0, 1e-9);
      close(dot(L.forward, L.right), 0, 1e-9);
      close(dot(L.up, L.right), 0, 1e-9);
      assert.ok(L.up[2] >= 0, 'up must never point below the horizon');
    }
  });
});

describe('4. headless (no AudioContext)', () => {
  test('unlock resolves false and every method is a safe no-op', async () => {
    assert.equal(globalThis.AudioContext, undefined);
    const audio = createPopAudio({ priors, soundscape });
    assert.equal(await audio.unlock(), false);
    audio.setMuted(true);
    assert.equal(audio.isMuted(), true);
    audio.setMuted(false);
    assert.equal(audio.isMuted(), false);
    audio.destroy();
    audio.destroy();
    assert.deepEqual(audio.update(cam2d('room_01_entry'), pose(2, ['footstep'])), []);
  });

  test('dispatches player events at the feet and room events at their interactable', () => {
    const audio = createPopAudio({ priors, soundscape });
    const cues = audio.update(cam2d('room_02_gate'), pose(15.2, ['footstep', 'not_a_sound', 'ledge_grab']), [
      { type: 'plate_press', id: 'plate_01' },
      { type: 'gate_open', id: 'gate_01' },
      { type: 'tile_rattle', id: 'loose_tile_02' },
      { type: 'gate_slam', id: 'unknown_id' },
      'level_complete',
      { type: 'torch_crackle' },   // loops are never one-shot cues
    ]);
    assert.deepEqual(cues.map((c) => c.id), ['footstep', 'ledge_grab', 'plate_press', 'gate_open', 'tile_rattle', 'gate_slam', 'level_complete']);
    closeVec(cues[0].pos, [15.2, 0, 0]);
    closeVec(cues[2].pos, [15.2, 0, 0.025]);      // r1_plate_slab center
    closeVec(cues[3].pos, [21.5, 0, 1.25]);       // r1_gate_door center
    closeVec(cues[4].pos, [28.8, 0, -0.175]);     // r2_loose_tile_2 center
    closeVec(cues[5].pos, [15.2, 0, 0]);          // unknown id → player position
    assert.equal(cues[6].pos, null);              // stingers are non-spatial
    assert.deepEqual(audio.update(null, pose(15.2), null), []);
  });

  test('requires priors and a valid soundscape', () => {
    assert.throws(() => createPopAudio({ soundscape }), /priors is required/);
    assert.throws(() => createPopAudio({ priors, soundscape: { scene: 'x' } }), /soundscape:/);
  });
});

describe('5. WebAudio graph (injected context)', () => {
  const realFetch = globalThis.fetch;
  afterEach(() => { globalThis.fetch = realFetch; });

  test('unlock resumes once, starts the bed + one crackle loop per torch at torch positions', async () => {
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx });
    const [a, b] = await Promise.all([audio.unlock(), audio.unlock()]);
    assert.ok(a && b);
    assert.equal(ctx.state, 'running');
    assert.equal(ctx.resumes, 1);

    const loops = ctx.sources();
    assert.equal(loops.length, 1 + priors.torches.length);
    assert.ok(loops.every((s) => s.loop && s.buffer.length > 0));
    assert.equal(pannerOf(loops[0]), null, 'ambient bed is non-spatial');
    const torchPanners = loops.slice(1).map(pannerOf);
    torchPanners.forEach((p, i) => {
      closeVec([p.positionX.value, p.positionY.value, p.positionZ.value], priors.torches[i].pos);
      assert.equal(p.panningModel, 'HRTF');
      assert.equal(p.refDistance, 3.0);
    });
    assert.equal(masterOf(ctx).gain.value, soundscape.master_gain);
    assert.ok(ctx.nodes.some((n) => n.kind === 'convolver' && n.buffer), 'stone reverb wired');
    assert.ok(limiterOf(ctx).ratio.value >= 20, 'master safety limiter before destination');
  });

  test('update maps listener from camera and spawns positioned one-shots', async () => {
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx });
    await audio.unlock();
    const before = ctx.sources().length;
    audio.update({ eye: [18, -12.6, 2.5], target: [18, 0, 2.5] }, pose(15.2), [{ type: 'gate_open', id: 'gate_01' }, 'player_died']);

    const L = ctx.listener;
    closeVec([L.positionX.value, L.positionY.value, L.positionZ.value], [18, -12.6, 2.5]);
    closeVec([L.forwardX.value, L.forwardY.value, L.forwardZ.value], [0, 1, 0]);
    closeVec([L.upX.value, L.upY.value, L.upZ.value], [0, 0, 1]);

    const [gate, sting] = ctx.sources().slice(before);
    assert.equal(gate.loop, false);
    const p = pannerOf(gate);
    closeVec([p.positionX.value, p.positionY.value, p.positionZ.value], [21.5, 0, 1.25]);
    assert.equal(pannerOf(sting), null);
  });

  test('gate_close reuses the gate recipe buffer at its slower rate', async () => {
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx });
    await audio.unlock();
    const before = ctx.sources().length;
    audio.update(null, pose(20), ['gate_open', 'gate_close']);
    const [open, shut] = ctx.sources().slice(before);
    assert.equal(open.buffer, shut.buffer);
    close(open.playbackRate.value, 1);
    close(shut.playbackRate.value, 0.86);
  });

  test('mute fades master to 0 and suppresses one-shots; unmute restores', async () => {
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx });
    audio.setMuted(true);                       // before unlock: honored when graph is built
    await audio.unlock();
    assert.equal(masterOf(ctx).gain.value, 0);
    const before = ctx.sources().length;
    const cues = audio.update(null, pose(2, ['footstep']), null);
    assert.equal(cues.length, 1, 'cues still resolve while muted');
    assert.equal(ctx.sources().length, before, 'no voices spawned while muted');
    audio.setMuted(false);
    assert.equal(masterOf(ctx).gain.value, soundscape.master_gain);
    audio.update(null, pose(2, ['footstep']), null);
    assert.equal(ctx.sources().length, before + 1);
  });

  test('destroy stops loops and leaves an injected context open', async () => {
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx });
    await audio.unlock();
    const loops = ctx.sources();
    audio.destroy();
    assert.ok(loops.every((s) => s.stopped));
    assert.equal(ctx.state, 'running');
    assert.equal(await audio.unlock(), false);
  });

  test('owned context is created on unlock and closed on destroy', async () => {
    let made = null;
    globalThis.AudioContext = class extends FakeAudioContext { constructor() { super(); made = this; } };
    try {
      const audio = createPopAudio({ priors, soundscape });
      assert.equal(await audio.unlock(), true);
      audio.destroy();
      assert.equal(made.state, 'closed');
    } finally {
      delete globalThis.AudioContext;
    }
  });

  test('bundleUrl: real stems replace synth buffers; missing ones fall back silently', async () => {
    const requested = [];
    globalThis.fetch = async (url) => {
      requested.push(String(url));
      if (String(url).endsWith('/sfx_footstep.mp3')) return { ok: true, arrayBuffer: async () => new Uint8Array([42]).buffer };
      if (String(url).endsWith('/sfx_jump.mp3')) throw new Error('network down');
      return { ok: false };
    };
    const ctx = new FakeAudioContext();
    const audio = createPopAudio({ priors, soundscape, audioContext: ctx, bundleUrl: 'https://example.test/scenes/04-pop-dungeon/bundle/' });
    assert.equal(await audio.unlock(), true);
    assert.equal(requested.length, soundscape.stems.length);
    assert.ok(requested.includes('https://example.test/scenes/04-pop-dungeon/bundle/sfx_cavern_air.mp3'));

    const before = ctx.sources().length;
    audio.update(null, pose(2, ['footstep', 'jump']), null);
    const [step, jump] = ctx.sources().slice(before);
    assert.equal(step.buffer.decoded, 42);
    assert.ok(jump.buffer.length > 0 && jump.buffer.decoded === undefined, 'jump keeps its synth buffer');
  });

  test('no bundleUrl → no network requests', async () => {
    let calls = 0;
    globalThis.fetch = async () => { calls++; return { ok: false }; };
    const audio = createPopAudio({ priors, soundscape, audioContext: new FakeAudioContext() });
    await audio.unlock();
    assert.equal(calls, 0);
  });
});
