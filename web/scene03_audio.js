// =============================================================================
// Scene 03 — Highland Physical 3D Soundscape Engine (web/scene03_audio.js)
// =============================================================================
// Built on the shared IP-camera electret mic + RTSP bus (web/audio_bus.js) so
// Scene 03 shares the exact acoustic signature & AUDIO ON/READY/OFF lifecycle
// of Scenes 01c & 02a, while driving every stem from live 3D physics:
//   - Foreground wet fern/foliage rain (~3.2 m) + distant mossy tin-roof patter (~16 m)
//   - Sitka pine canopy wind rushing live with evalHighlandGustJs & squall bursts
//   - Coaxial Highland Drone: live 3D pos/vel Doppler, RPM/thrust pitch, stone-cottage
//     SDF ray-marched acoustic occlusion, and low-AGL rotor downwash fern rustle
//   - 2046 Micro-Jeep: live 3D mud/gravel tire squelch + electric hub-motor torque
//     coupled to live wheel speed, reverse/K-turn braking, distance, and ridge occlusion

import { createIpCameraBus, create3DVoice, makeNoiseBuffer, clamp, smoothstep } from './audio_bus.js?v=20261205c';

// Exact Scene 03 cottage/workshop/chimney SDF (matches cotSdf3D in scene03_drone_sim.js)
const COT_O = [1.6984, 14.3507];
function worldToCotST(x, y) {
  const dx = x - COT_O[0], dy = y - COT_O[1];
  return [
    (0.66154 * dx + 0.74991 * dy) * 1.11038,
    (-0.38781 * dx + 0.92174 * dy) * 1.11038,
  ];
}
function cotSdf3D(x, y, z) {
  const [s, t] = worldToCotST(x, y);
  const zEaveM = -3.235 + 0.0884 * s + 0.0880 * t;
  const zRoofM = zEaveM + 2.052 * Math.max(1.0 - Math.abs(t - 2.076) / 2.076, 0.0) + 0.18;
  const dMain = Math.max(Math.max(-0.22 - s, s - 7.30), Math.max(-0.22 - t, t - 4.40), Math.max(-5.4 - z, z - zRoofM));
  const zRoofW = -3.399 + 0.0901 * (s - 2.093) + 0.2580 * (t + 2.245) + 0.18;
  const dWs = Math.max(Math.max(1.88 - s, s - 7.30), Math.max(-2.50 - t, t - 0.35), Math.max(-5.4 - z, z - zRoofW));
  const dChim = Math.max(Math.max(-0.25 - s, s - 0.80), Math.abs(t - 1.88) - 0.58, -2.02 - z, z - 0.10);
  return Math.min(dMain, dWs, dChim);
}

// Fast 14-tap ray-march from camera to sound emitter to compute stone-cottage acoustic occlusion [0..1]
function computeCottageOcclusion(camPos, srcPos) {
  if (!srcPos) return 0.0;
  let minD = 9.0;
  for (let i = 2; i <= 13; i++) {
    const u = i / 14;
    const x = camPos[0] + (srcPos[0] - camPos[0]) * u;
    const y = camPos[1] + (srcPos[1] - camPos[1]) * u;
    const z = camPos[2] + (srcPos[2] - camPos[2]) * u;
    const d = cotSdf3D(x, y, z);
    if (d < minD) minD = d;
    if (minD < -0.15) return 1.0;
  }
  return smoothstep(0.65, -0.05, minD);
}

export function createScene03AudioEngine({
  bundleDir = '../scenes/03-forest-house/bundle/',
  onStateChange = () => {},
} = {}) {
  let ac = null;
  let bus = null;
  let voices = null;
  let armed = false;
  let running = false;
  let userMuted = false;
  let destroyed = false;
  let loading = false;
  const buffers = {};
  let noiseShortBuf = null;
  let prevJeepPos = null;
  let prevJeepT = 0;
  let prevBrakeOn = 0;
  let prevRevOn = 0;
  let prevRackDy = 0;
  let prevJeepStage = 'idle';
  let prevJeepStageT = 0;
  const wheelBumpCd = [0, 0, 0, 0]; // per-wheel bump cooldown timestamps (s)
  let bumpCount = 0;
  let startupCount = 0;
  let shutdownCount = 0;
  let lastJeepElecLevel = 0;
  let lastJeepMudLevel = 0;
  let lastJeepStage = 'idle';

  const STEM_FILES = {
    rain_foliage:  'sfx_rain_foliage.mp3',
    rain_tin_roof: 'sfx_rain_tin_roof.mp3',
    wind_pines:    'sfx_wind_pines.mp3',
    drone_coaxial: 'sfx_drone_coaxial.mp3',
    jeep_mud:      'sfx_jeep_mud_drive.mp3',
    jeep_electric: 'sfx_jeep_electric.mp3',
  };

  function stateLabel() {
    if (userMuted) return 'off';
    if (running) return 'on';
    if (armed) return 'ready';
    return 'off';
  }
  function notify() {
    try { onStateChange(stateLabel()); } catch {}
  }

  async function loadAllStems(ctx) {
    if (loading || destroyed) return;
    loading = true;
    await Promise.all(Object.entries(STEM_FILES).map(async ([key, fname]) => {
      if (buffers[key]) return;
      try {
        const res = await fetch(`${bundleDir}${fname}?v=20261205a`, { cache: 'default' });
        if (!res.ok) return;
        const ab = await res.arrayBuffer();
        if (destroyed) return;
        buffers[key] = await ctx.decodeAudioData(ab);
      } catch (err) {
        console.warn(`[scene03_audio] failed to load ${fname}:`, err);
      }
    }));
    loading = false;
    if (!destroyed && ac && bus && !voices) buildVoices(ac, bus);
  }

  function buildVoices(ctx, b) {
    const v = {};
    // Ambient beds trimmed cleanly (~-39.5 dBFS combined floor) so actors cut through with +11..+14 dB SNR!
    if (buffers.rain_foliage) {
      v.rainFoliage = create3DVoice(ctx, b.dryBus, buffers.rain_foliage, { baseGain: 0.185, dRef: 4.5, rolloff: 1.0, maxPan: 0.14 });
    }
    if (buffers.rain_tin_roof) {
      v.rainTinRoof = create3DVoice(ctx, b.dryBus, buffers.rain_tin_roof, { baseGain: 0.36, dRef: 13.0, rolloff: 1.05, maxPan: 0.28 });
    }
    if (buffers.wind_pines) {
      v.windPines = create3DVoice(ctx, b.dryBus, buffers.wind_pines, { baseGain: 0.26, dRef: 11.0, rolloff: 1.0, maxPan: 0.22 });
      // Close-range drone rotor downwash rustling wet ferns beneath it
      v.downwashFerns = create3DVoice(ctx, b.dryBus, buffers.wind_pines, { baseGain: 0.95, dRef: 10.0, rolloff: 1.25, maxPan: 0.34, baseRate: 1.18 });
    }
    // Dynamic 3D actors calibrated to real Scene 03 camera distances (Drone 9-21m, Jeep 14-26m)!
    if (buffers.drone_coaxial) {
      v.drone = create3DVoice(ctx, b.dryBus, buffers.drone_coaxial, { baseGain: 1.55, dRef: 13.5, rolloff: 1.18, maxPan: 0.38, occAtten: 0.56, occLpHz: 1450 });
      // Secondary Blade-Vortex Interaction (BVI) banking/flare chop + low-AGL ground-effect resonance voice
      v.droneBvi = create3DVoice(ctx, b.dryBus, buffers.drone_coaxial, { baseGain: 1.15, dRef: 13.5, rolloff: 1.22, maxPan: 0.38, baseRate: 0.78, occAtten: 0.56, occLpHz: 1250 });
    }
    if (buffers.jeep_mud) {
      v.jeepMud = create3DVoice(ctx, b.dryBus, buffers.jeep_mud, { baseGain: 2.15, dRef: 18.0, rolloff: 1.12, maxPan: 0.36, occAtten: 0.54, occLpHz: 1480 });
    }
    if (buffers.jeep_electric) {
      v.jeepElec = create3DVoice(ctx, b.dryBus, buffers.jeep_electric, { baseGain: 1.50, dRef: 18.0, rolloff: 1.14, maxPan: 0.36, occAtten: 0.54, occLpHz: 1380 });
    }
    noiseShortBuf = makeNoiseBuffer(ctx, 1.5, 'pink');
    voices = v;
  }

  // Physically spatialized dry one-shot emitter (inverse-square distance + ISO air LPF + stone-cottage occlusion + pan)
  function createSpatialOneShotBus(posW, camPos, camRight, occlusion, dRef = 16.5) {
    if (!ac || !bus || !posW) return null;
    const rx = posW[0] - camPos[0], ry = posW[1] - camPos[1], rz = posW[2] - camPos[2];
    const d = Math.hypot(rx, ry, rz) || 0.1;
    const distG = 1.0 / (1.0 + Math.pow(d / dRef, 1.12));
    const occ = clamp(occlusion, 0, 1);
    const occG = 1.0 - 0.54 * occ;
    const lpHz = clamp(6400 * Math.exp(-0.032 * Math.max(0, d - 3.0)), 1650, 6400);
    const finalLp = lpHz * (1 - occ) + Math.min(lpHz, 1380) * occ;

    const lpf = ac.createBiquadFilter();
    lpf.type = 'lowpass';
    lpf.frequency.value = finalLp;
    const g = ac.createGain();
    g.gain.value = clamp(distG * occG * 1.65, 0, 2.2);
    if (typeof ac.createStereoPanner === 'function') {
      const pan = ac.createStereoPanner();
      const rd = (rx * camRight[0] + ry * camRight[1] + rz * camRight[2]) / d;
      pan.pan.value = clamp(rd * 0.45, -0.36, 0.36);
      lpf.connect(g).connect(pan).connect(bus.dryBus);
    } else {
      lpf.connect(g).connect(bus.dryBus);
    }
    return lpf;
  }

  // Dry damped VPP suspension bump thud + rubber/chassis impulse + wet mud splash (zero cartoon synth!)
  function fxJeepSuspensionBump(intensity, posW, camPos, camRight, occlusion, mudWetness, isHardStop) {
    if (!ac || !noiseShortBuf) return;
    const dest = createSpatialOneShotBus(posW, camPos, camRight, occlusion, 16.5);
    if (!dest) return;
    const t0 = ac.currentTime;
    const amt = clamp(intensity, 0.18, 1.0);
    bumpCount++;

    // 1. Damped low rubber-tire & sprung-mass chassis thump (short pitch drop 96 -> 48 Hz, dead-damped in 75ms)
    const osc = ac.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(92 + amt * 28 + (isHardStop ? 20 : 0), t0);
    osc.frequency.exponentialRampToValueAtTime(48, t0 + 0.068);
    const og = ac.createGain();
    og.gain.setValueAtTime(0.0001, t0);
    og.gain.linearRampToValueAtTime(0.55 * amt, t0 + 0.007);
    og.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.085);
    osc.connect(og).connect(dest);
    osc.start(t0);
    osc.stop(t0 + 0.095);

    // 2. Dry broadband damper/chassis knock (band-passed pink noise 140-360 Hz, 85ms)
    const nSrc = ac.createBufferSource();
    nSrc.buffer = noiseShortBuf;
    const nF = ac.createBiquadFilter();
    nF.type = 'bandpass';
    nF.frequency.value = isHardStop ? 260 : 185;
    nF.Q.value = 1.3;
    const nG = ac.createGain();
    nG.gain.setValueAtTime(0.0001, t0);
    nG.gain.linearRampToValueAtTime(0.62 * amt, t0 + 0.006);
    nG.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.090);
    nSrc.connect(nF).connect(nG).connect(dest);
    nSrc.start(t0, Math.random() * 1.1, 0.105);

    // 3. Wet mud / puddle tire splash burst when track is wet
    if (mudWetness > 0.15) {
      const sSrc = ac.createBufferSource();
      sSrc.buffer = noiseShortBuf;
      const sF = ac.createBiquadFilter();
      sF.type = 'bandpass';
      sF.frequency.setValueAtTime(1550 + Math.random() * 550, t0);
      sF.frequency.exponentialRampToValueAtTime(720, t0 + 0.12);
      sF.Q.value = 1.05;
      const sG = ac.createGain();
      sG.gain.setValueAtTime(0.0001, t0);
      sG.gain.linearRampToValueAtTime(0.48 * amt * clamp(mudWetness, 0, 1.25), t0 + 0.014);
      sG.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.135);
      sSrc.connect(sF).connect(sG).connect(dest);
      sSrc.start(t0, Math.random() * 1.0, 0.15);
    }
  }

  // Dry hydraulic wet-brake caliper grab + subtle front-suspension pitch load
  function fxJeepBrakeGrab(speed, posW, camPos, camRight, occlusion) {
    if (!ac || !noiseShortBuf) return;
    const dest = createSpatialOneShotBus(posW, camPos, camRight, occlusion, 16.5);
    if (!dest) return;
    const t0 = ac.currentTime;
    const amt = clamp(speed / 2.2, 0.3, 0.95);
    const src = ac.createBufferSource();
    src.buffer = noiseShortBuf;
    const bp = ac.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(440, t0);
    bp.frequency.exponentialRampToValueAtTime(220, t0 + 0.15);
    bp.Q.value = 1.6;
    const g = ac.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(0.36 * amt, t0 + 0.018);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.17);
    src.connect(bp).connect(g).connect(dest);
    src.start(t0, Math.random() * 1.0, 0.19);
  }

  // Short dead-damped drive/reverse EV contactor clunk during K-turn shifts
  function fxJeepShiftClick(posW, camPos, camRight, occlusion) {
    if (!ac || !noiseShortBuf) return;
    const dest = createSpatialOneShotBus(posW, camPos, camRight, occlusion, 16.0);
    if (!dest) return;
    const t0 = ac.currentTime;
    const src = ac.createBufferSource();
    src.buffer = noiseShortBuf;
    const bp = ac.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 640;
    bp.Q.value = 2.0;
    const g = ac.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(0.34, t0 + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.036);
    src.connect(bp).connect(g).connect(dest);
    src.start(t0, Math.random() * 1.1, 0.045);
  }

  // Departure ignition startup (behind cottage): HV main contactor clunk + hydraulic brake/pump release + real electric stem spin-up surge
  function fxJeepStartup(posW, camPos, camRight, occlusion) {
    if (!ac || !noiseShortBuf) return;
    const dest = createSpatialOneShotBus(posW, camPos, camRight, occlusion, 18.0);
    if (!dest) return;
    const t0 = ac.currentTime;
    startupCount++;

    // 1. Heavy HV battery main contactor clunk (t = +0.03s) + parking-brake actuator release (t = +0.20s)
    for (const [delay, freq, q, peak, dur] of [
      [0.03, 420, 2.2, 0.56, 0.055],
      [0.20, 720, 1.9, 0.38, 0.048],
    ]) {
      const cSrc = ac.createBufferSource();
      cSrc.buffer = noiseShortBuf;
      const cBp = ac.createBiquadFilter();
      cBp.type = 'bandpass';
      cBp.frequency.value = freq;
      cBp.Q.value = q;
      const cG = ac.createGain();
      cG.gain.setValueAtTime(0.0001, t0 + delay);
      cG.gain.linearRampToValueAtTime(peak, t0 + delay + 0.005);
      cG.gain.exponentialRampToValueAtTime(0.0001, t0 + delay + dur);
      cSrc.connect(cBp).connect(cG).connect(dest);
      cSrc.start(t0 + delay, Math.random() * 0.9, dur + 0.02);
    }

    // 2. Low mechanical starter/hydraulic-pump wake-up thrum (110 -> 195 Hz warm filtered noise swell)
    const pSrc = ac.createBufferSource();
    pSrc.buffer = noiseShortBuf;
    const pBp = ac.createBiquadFilter();
    pBp.type = 'bandpass';
    pBp.frequency.setValueAtTime(110, t0 + 0.06);
    pBp.frequency.exponentialRampToValueAtTime(210, t0 + 0.42);
    pBp.frequency.exponentialRampToValueAtTime(155, t0 + 0.85);
    pBp.Q.value = 2.6;
    const pG = ac.createGain();
    pG.gain.setValueAtTime(0.0001, t0 + 0.06);
    pG.gain.linearRampToValueAtTime(0.58, t0 + 0.24);
    pG.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.92);
    pSrc.connect(pBp).connect(pG).connect(dest);
    pSrc.start(t0 + 0.06, Math.random() * 0.4, 0.92);

    // 3. Real recorded electric drivetrain spin-up surge (0.44x -> 1.12x -> 0.86x) handing off smoothly to live idle!
    if (buffers.jeep_electric) {
      const eSrc = ac.createBufferSource();
      eSrc.buffer = buffers.jeep_electric;
      eSrc.loop = true;
      eSrc.playbackRate.setValueAtTime(0.44, t0 + 0.08);
      eSrc.playbackRate.exponentialRampToValueAtTime(1.12, t0 + 0.48);
      eSrc.playbackRate.exponentialRampToValueAtTime(0.86, t0 + 0.92);
      const eG = ac.createGain();
      eG.gain.setValueAtTime(0.0001, t0 + 0.08);
      eG.gain.linearRampToValueAtTime(1.45, t0 + 0.34);
      eG.gain.linearRampToValueAtTime(0.85, t0 + 0.72);
      eG.gain.exponentialRampToValueAtTime(0.0001, t0 + 1.05);
      eSrc.connect(eG).connect(dest);
      eSrc.start(t0 + 0.08, Math.random() * Math.max(0.1, buffers.jeep_electric.duration - 1.2));
      eSrc.stop(t0 + 1.10);
    }
  }

  // Arrival power-down (behind cottage): park-pawl latch + real electric drivetrain spin-down tail + contactor drop-out
  function fxJeepPowerDown(posW, camPos, camRight, occlusion) {
    if (!ac || !noiseShortBuf) return;
    const dest = createSpatialOneShotBus(posW, camPos, camRight, occlusion, 18.0);
    if (!dest) return;
    const t0 = ac.currentTime;
    shutdownCount++;

    // 1. Park pawl engagement click (t = +0.02s) + HV contactor drop-out (t = +0.46s)
    for (const [delay, freq, q, peak, dur] of [
      [0.02, 560, 2.2, 0.42, 0.042],
      [0.46, 360, 2.1, 0.46, 0.052],
    ]) {
      const cSrc = ac.createBufferSource();
      cSrc.buffer = noiseShortBuf;
      const cBp = ac.createBiquadFilter();
      cBp.type = 'bandpass';
      cBp.frequency.value = freq;
      cBp.Q.value = q;
      const cG = ac.createGain();
      cG.gain.setValueAtTime(0.0001, t0 + delay);
      cG.gain.linearRampToValueAtTime(peak, t0 + delay + 0.004);
      cG.gain.exponentialRampToValueAtTime(0.0001, t0 + delay + dur);
      cSrc.connect(cBp).connect(cG).connect(dest);
      cSrc.start(t0 + delay, Math.random() * 0.9, dur + 0.02);
    }

    // 2. Real electric drivetrain spin-down tail (0.84x -> 0.34x) decaying cleanly to silence
    if (buffers.jeep_electric) {
      const eSrc = ac.createBufferSource();
      eSrc.buffer = buffers.jeep_electric;
      eSrc.loop = true;
      eSrc.playbackRate.setValueAtTime(0.84, t0);
      eSrc.playbackRate.exponentialRampToValueAtTime(0.34, t0 + 0.54);
      const eG = ac.createGain();
      eG.gain.setValueAtTime(0.75, t0);
      eG.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.56);
      eSrc.connect(eG).connect(dest);
      eSrc.start(t0, Math.random() * Math.max(0.1, buffers.jeep_electric.duration - 0.8));
      eSrc.stop(t0 + 0.60);
    }
  }

  function enablePlaybackSession() {
    try {
      if (typeof navigator !== 'undefined' && navigator.audioSession && navigator.audioSession.type !== 'playback') {
        navigator.audioSession.type = 'playback';
      }
    } catch {}
  }

  function kickSilentBuffer(ctx) {
    try {
      const sb = ctx.createBuffer(1, 1, 22050);
      const src = ctx.createBufferSource();
      src.buffer = sb;
      src.connect(ctx.destination);
      src.start(0);
    } catch {}
  }

  function ensureContext() {
    if (destroyed) return null;
    enablePlaybackSession();
    if (!ac) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      ac = new Ctx();
      ac.addEventListener('statechange', () => {
        if (destroyed || !ac) return;
        running = ac.state === 'running' && !userMuted;
        if (running && bus) bus.setMuted(false, ac.currentTime);
        notify();
      });
      bus = createIpCameraBus(ac, {
        hpHz: 82,
        presenceHz: 2150,
        presenceDb: 2.4,
        rtspLpHz: 6100,
        wetMix: 0.06,
        masterGain: 0.85,
      });
      loadAllStems(ac);
    }
    return ac;
  }

  function tryResume() {
    if (destroyed || userMuted) return Promise.resolve(false);
    const ctx = ensureContext();
    if (!ctx) return Promise.resolve(false);
    kickSilentBuffer(ctx);
    const finish = () => {
      if (destroyed || !ac) return false;
      running = ac.state === 'running' && !userMuted;
      if (running && bus) bus.setMuted(false, ac.currentTime);
      notify();
      return running;
    };
    if (ctx.state === 'suspended' || ctx.state === 'interrupted') {
      try {
        return ctx.resume().then(finish).catch(() => finish());
      } catch {
        return Promise.resolve(finish());
      }
    }
    return Promise.resolve(finish());
  }

  function arm() {
    if (destroyed || armed) return;
    armed = true;
    userMuted = false;
    tryResume();
    const evs = ['touchend', 'touchstart', 'click', 'pointerdown', 'keydown'];
    const unlock = () => {
      if (destroyed || userMuted) return;
      tryResume().then((ok) => {
        if (ok) {
          for (const ev of evs) removeEventListener(ev, unlock, true);
        }
      });
    };
    for (const ev of evs) addEventListener(ev, unlock, true);
    notify();
  }

  function toggle() {
    if (destroyed) return;
    if (running && !userMuted) {
      userMuted = true;
      running = false;
      if (bus && ac) bus.setMuted(true, ac.currentTime);
      notify();
    } else {
      userMuted = false;
      armed = true;
      tryResume();
    }
  }

  function update({
    tSec = 0,
    camPos = [0, 0, 0],
    camRight = [1, 0, 0],
    rainMmH = 6.0,
    windMs = 3.4,
    gustCam = 0.5,
    gustCanopy = 0.5,
    drone = null, // { active, activeFactor, pos, vel, agl, rpmTop, thrustNorm }
    jeep = null,  // { present, pos, mode, brake, reverse }
  }) {
    if (destroyed || !ac || !bus || !running || userMuted) return;
    const tNow = ac.currentTime;

    // 1. Outdoor IP-camera windscreen gust buffeting + distant overhead wire aeolian whisper + rare PLC dip
    bus.setWindBuffet(windMs, gustCam, tSec, tNow);
    bus.maybePlcDip(tSec, tNow);

    if (!voices) return;

    // 2. Multi-distance Rainfall: close foreground ferns (~3.2m) + distant mossy tin cottage roof (~16m)
    const rainFrac = rainMmH <= 0.05 ? 0.0 : clamp(Math.pow(rainMmH / 8.5, 0.56), 0.14, 1.55);
    const rainPitch = 0.92 + 0.14 * clamp(rainMmH / 32.0, 0, 1);
    if (voices.rainFoliage) {
      voices.rainFoliage.update3D({
        level: rainFrac * (0.88 + 0.14 * gustCam),
        posW: [camPos[0] + 0.5, camPos[1] + 3.4, camPos[2] - 1.2],
        camPos, camRight,
        pitchMul: rainPitch,
        doppler: false,
        tau: 0.18, tNow,
      });
    }
    if (voices.rainTinRoof) {
      voices.rainTinRoof.update3D({
        level: rainFrac * 0.92,
        posW: [4.6, 15.8, -1.6], // exact mossy corrugated tin cottage roof position!
        camPos, camRight,
        pitchMul: 0.94 + 0.10 * clamp(rainMmH / 35.0, 0, 1),
        doppler: false,
        tau: 0.22, tNow,
      });
    }

    // 3. Highland Wind sweeping through Sitka spruce canopy (live coupled to travelling gust packets!)
    const windBase = clamp(Math.pow(windMs / 4.2, 0.95), 0.12, 1.65);
    const gustSwell = 0.55 + 0.72 * clamp(gustCanopy, 0, 1.55);
    if (voices.windPines) {
      voices.windPines.update3D({
        level: windBase * gustSwell,
        posW: [-1.5, 11.5, 2.2],
        camPos, camRight,
        pitchMul: 0.86 + 0.24 * clamp((windMs * gustSwell) / 10.0, 0, 1.2),
        doppler: false,
        tau: 0.24, tNow,
      });
    }

    // 4. Coaxial Highland Orb-Recon Drone:
    //    3D distance, ISO air LPF, stone-cottage SDF occlusion, radial Doppler, RPM,
    //    Blade-Vortex Interaction (BVI) banking/flare chop, ground-effect cushion & fern downwash!
    const dActive = drone && drone.active && (drone.activeFactor ?? 0) > 0.005;
    const dOcc = dActive ? computeCottageOcclusion(camPos, drone.pos) : 0.0;
    const dThrust = dActive ? clamp(drone.thrustNorm ?? 1.0, 0.65, 1.85) : 1.0;
    const dRpmMul = dActive ? clamp((drone.rpmTop ?? 52.0) / 52.0, 0.80, 1.38) : 1.0;
    const dTilt = dActive ? Math.hypot(drone.pitch ?? 0, drone.roll ?? 0) : 0.0;
    const dManeuver = dActive ? clamp(dTilt / 0.28 + Math.max(0, dThrust - 1.04) * 1.45, 0, 1.5) : 0.0;
    const dGroundEffect = (dActive && Number.isFinite(drone.agl)) ? smoothstep(1.9, 0.75, drone.agl) : 0.0;

    if (voices.drone) {
      if (dActive) {
        const spd = drone.vel ? Math.hypot(drone.vel[0], drone.vel[1], drone.vel[2]) : 0.0;
        const level = drone.activeFactor * (0.76 + 0.34 * dThrust + 0.05 * spd + 0.14 * dManeuver);
        voices.drone.update3D({
          level,
          posW: drone.pos,
          velW: drone.vel,
          camPos, camRight,
          occlusion: dOcc,
          pitchMul: 0.90 * dRpmMul + 0.10 * dThrust,
          lpBoostHz: 820 * dManeuver, // crisp EDF air-bite when leaning into gusts or flaring to brake!
          doppler: true,
          tau: 0.05, tNow,
        });
      } else {
        voices.drone.update3D({ level: 0.0, tau: 0.14, tNow });
      }
    }
    if (voices.droneBvi) {
      if (dActive && (dManeuver > 0.12 || dGroundEffect > 0.08)) {
        // Rhythmic coaxial blade-vortex wake chop during hard banking/flare + low-AGL ground-effect resonance
        const chopFreq = 15.0 + 7.5 * dRpmMul;
        const chopWave = 0.78 + 0.22 * Math.sin(tSec * Math.PI * 2 * chopFreq);
        const bviLvl = drone.activeFactor * clamp(dManeuver * 0.65 + dGroundEffect * 0.55, 0, 1.15) * chopWave;
        voices.droneBvi.update3D({
          level: bviLvl,
          posW: drone.pos,
          velW: drone.vel,
          camPos, camRight,
          occlusion: dOcc,
          pitchMul: clamp(0.84 * dRpmMul + 0.12 * dManeuver - 0.08 * dGroundEffect, 0.65, 1.35),
          lpBoostHz: -1600, // keep BVI/ground-effect warm in the low-mid aerodynamic band
          doppler: true,
          tau: 0.045, tNow,
        });
      } else {
        voices.droneBvi.update3D({ level: 0.0, tau: 0.12, tNow });
      }
    }
    if (voices.downwashFerns) {
      if (dActive && Number.isFinite(drone.agl) && drone.agl < 2.6) {
        const groundProx = smoothstep(2.6, 0.85, drone.agl);
        voices.downwashFerns.update3D({
          level: drone.activeFactor * groundProx * clamp(dThrust, 0.7, 1.6),
          posW: [drone.pos[0], drone.pos[1], drone.pos[2] - drone.agl],
          camPos, camRight,
          occlusion: dOcc,
          pitchMul: 1.02 + 0.16 * groundProx,
          doppler: false,
          tau: 0.09, tNow,
        });
      } else {
        voices.downwashFerns.update3D({ level: 0.0, tau: 0.16, tNow });
      }
    }

    // 5. 2046 Micro-Jeep:
    //    exact comVel Doppler, VPP 4-wheel suspension bump thuds + wet mud splashes,
    //    wet brake grab, K-turn EV shift contactor click, mud tires + electric hub-motor!
    const jPresent = jeep && jeep.present && jeep.pos;
    let jVel = [0, 0, 0];
    let jSpd = 0.0;
    if (jPresent) {
      if (Array.isArray(jeep.comVel) && Number.isFinite(jeep.comVel[0])) {
        jVel = jeep.comVel;
        jSpd = Math.hypot(jVel[0], jVel[1], jVel[2]);
      } else {
        const dtJ = tSec - prevJeepT;
        if (prevJeepPos && dtJ > 0.002 && dtJ < 0.25) {
          jVel = [
            (jeep.pos[0] - prevJeepPos[0]) / dtJ,
            (jeep.pos[1] - prevJeepPos[1]) / dtJ,
            (jeep.pos[2] - prevJeepPos[2]) / dtJ,
          ];
          jSpd = Math.hypot(jVel[0], jVel[1], jVel[2]);
        }
      }
      prevJeepPos = [jeep.pos[0], jeep.pos[1], jeep.pos[2]];
      prevJeepT = tSec;
    } else {
      prevJeepPos = null;
    }

    const jMoving = jPresent && jSpd > 0.08;
    const jOcc = jPresent ? computeCottageOcclusion(camPos, jeep.pos) : 0.0;
    // Extra woodland occlusion when Jeep is deep off-screen left behind dense Sitka trunks (x < -10m)
    const woodsOcc = jPresent ? smoothstep(-8.5, -22.0, jeep.pos[0]) * 0.62 : 0.0;
    const totalJeepOcc = clamp(Math.max(jOcc, woodsOcc), 0, 1);

    // Trigger real VPP 4-wheel suspension bump thuds & wet mud splashes directly from live vjW[0..3] / jW[0..3]!
    if (jPresent && Array.isArray(jeep.vjW)) {
      const mudWet = clamp(rainMmH / 8.0, 0.20, 1.25) * (jMoving ? 1.0 : 0.25);
      for (let wi = 0; wi < 4; wi++) {
        const vj = jeep.vjW[wi] || 0;
        const jDisp = jeep.jW ? (jeep.jW[wi] || 0) : 0;
        const hardStop = jDisp > 0.078 || jDisp < -0.084;
        if ((vj > 0.14 || (hardStop && Math.abs(vj) > 0.09)) && (tSec - wheelBumpCd[wi]) > 0.13) {
          wheelBumpCd[wi] = tSec;
          const imp = clamp((Math.abs(vj) - 0.12) / 0.72 + (hardStop ? 0.35 : 0.0), 0.22, 1.0);
          fxJeepSuspensionBump(imp, jeep.pos, camPos, camRight, totalJeepOcc, mudWet, hardStop);
        }
      }
    }
    // Stage-driven engine startup (departure ignition behind cottage) & arrival shutdown (behind house)
    const jStage = jPresent ? (jeep.stage || 'idle') : 'away';
    const jStageT = (jPresent && Number.isFinite(jeep.stageT)) ? jeep.stageT : 0;
    const jEventDone = !!(jeep && jeep.eventDone);
    if (jPresent && jeep.mode === 'depart' && jStage === 'ignition' && (prevJeepStage !== 'ignition' || jStageT < prevJeepStageT - 0.1)) {
      fxJeepStartup(jeep.pos, camPos, camRight, totalJeepOcc);
    }
    if (jPresent && jeep.mode === 'arrive' && jStage === 'shutdown' && (prevJeepStage !== 'shutdown' || jStageT < prevJeepStageT - 0.1)) {
      fxJeepPowerDown(jeep.pos, camPos, camRight, totalJeepOcc);
    }
    prevJeepStage = jStage;
    prevJeepStageT = jStageT;
    lastJeepStage = jStage;

    // Wet hydraulic brake grab on brake engagement while moving + EV drive/reverse contactor shift click
    const curBrake = (jPresent && (jeep.brake || 0) > 0.5) ? 1 : 0;
    const curRev   = (jPresent && (jeep.reverse || 0) > 0.5) ? 1 : 0;
    if (jPresent && curBrake && !prevBrakeOn && jSpd > 0.25) {
      fxJeepBrakeGrab(jSpd, jeep.pos, camPos, camRight, totalJeepOcc);
    }
    if (jPresent && curRev !== prevRevOn && !jEventDone && (jeep.mode === 'depart' || jeep.mode === 'arrive')) {
      fxJeepShiftClick(jeep.pos, camPos, camRight, totalJeepOcc);
    }
    prevBrakeOn = curBrake;
    prevRevOn = curRev;
    const steerRate = (jPresent && Number.isFinite(jeep.rackDy)) ? Math.abs(jeep.rackDy - prevRackDy) : 0;
    prevRackDy = (jPresent && Number.isFinite(jeep.rackDy)) ? jeep.rackDy : 0;

    const jEngineRunning = jPresent && !jEventDone && (
      jStage === 'track_in' ||
      jStage === 'braking' ||
      jStage === 'ignition' ||
      jStage === 'kturn_fwd' ||
      jStage === 'kturn_rev' ||
      jStage === 'kturn_shift' ||
      jStage === 'track_out' ||
      jStage === 'depart_fade'
    );
    const jDepartFade = jStage === 'depart_fade' ? clamp(1.0 - jStageT / 0.50, 0.0, 1.0) : 1.0;

    if (voices.jeepMud) {
      if (jMoving && jEngineRunning && jStage !== 'ignition') {
        const mudLvl = clamp(0.35 + jSpd / 1.45, 0.0, 1.65) * (0.78 + 0.32 * clamp(rainMmH / 12.0, 0, 1)) * jDepartFade;
        lastJeepMudLevel = mudLvl;
        voices.jeepMud.update3D({
          level: mudLvl,
          posW: jeep.pos,
          velW: jVel,
          camPos, camRight,
          occlusion: totalJeepOcc,
          pitchMul: clamp(0.78 + 0.16 * jSpd, 0.74, 1.32),
          doppler: true,
          tau: 0.08, tNow,
        });
      } else {
        lastJeepMudLevel = 0.0;
        voices.jeepMud.update3D({ level: 0.0, tau: 0.16, tNow });
      }
    }
    if (voices.jeepElec) {
      if (jEngineRunning) {
        let elecLvl = 0.0;
        let elecPitch = 0.84;
        const steerLoad = clamp(steerRate * 22.0, 0, 0.35);
        if (jStage === 'ignition') {
          // Smooth hand-off from fxJeepStartup spin-up surge into ready-to-drive idle
          const ignRamp = smoothstep(0.28, 0.95, jStageT);
          elecLvl = (0.28 * ignRamp + steerLoad * 0.55) * jDepartFade;
          elecPitch = 0.66 + 0.20 * ignRamp + steerLoad * 0.12;
        } else {
          const idleHum = 0.22;
          const driveHum = jSpd > 0.04 ? clamp(0.28 + jSpd / 1.65, 0, 1.50) : idleHum;
          const revBoost = curRev ? 1.14 : 1.0;
          elecLvl = Math.max(idleHum, driveHum + steerLoad) * revBoost * jDepartFade;
          elecPitch = clamp(0.84 + 0.22 * jSpd + (curRev ? 0.10 : 0.0) + steerLoad * 0.2, 0.80, 1.48);
        }
        lastJeepElecLevel = elecLvl;
        voices.jeepElec.update3D({
          level: elecLvl,
          posW: jeep.pos,
          velW: jVel,
          camPos, camRight,
          occlusion: totalJeepOcc,
          pitchMul: elecPitch,
          doppler: true,
          tau: 0.07, tNow,
        });
      } else {
        // Completely silent when parked behind house (shutdown/done), apron parked, or away!
        lastJeepElecLevel = 0.0;
        voices.jeepElec.update3D({ level: 0.0, tau: 0.14, tNow });
      }
    }
  }

  function destroy() {
    destroyed = true;
    running = false;
    if (voices) {
      for (const v of Object.values(voices)) v?.stop?.();
      voices = null;
    }
    if (ac) {
      try { ac.close(); } catch {}
      ac = null;
    }
    bus = null;
  }

  return {
    arm,
    toggle,
    update,
    destroy,
    getState: stateLabel,
    isLoaded: () => Object.keys(buffers).length,
    getStemKeys: () => Object.keys(buffers),
    getBumpCount: () => bumpCount,
    getJeepAudioDebug: () => ({
      stage: lastJeepStage,
      elecLevel: Number(lastJeepElecLevel.toFixed(4)),
      mudLevel: Number(lastJeepMudLevel.toFixed(4)),
      startupCount,
      shutdownCount,
    }),
  };
}
