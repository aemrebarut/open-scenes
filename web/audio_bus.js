// =============================================================================
// Shared Outdoor IP-Camera Electret Mic + RTSP Codec + 3D Physical Acoustics Bus
// =============================================================================
// Consistent across Open Scenes (Scenes 01c, 02a, 03h, and Scene 04+):
//   - Outdoor electret mic chain: 82 Hz HPF, 2.15 kHz capsule presence, 6.1 kHz
//     RTSP wideband ceiling, subtle preamp micro-saturation, slow broadcast AGC,
//     rare 18 ms PLC micro-dips, and Gore-Tex windscreen gust buffeting.
//   - Live 3D Physical Propagation per emitter:
//       * Inverse-square distance attenuation
//       * ISO 9613-1 atmospheric high-frequency air absorption LPF
//       * 3D SDF obstacle acoustic occlusion (e.g. behind stone cottage/ridge)
//       * True radial Doppler shift c / (c + v_radial)
//       * Subtle near-mono stereo pan (±0.34) matching a weatherproof IP camera.

export const clamp = (x, a, b) => (x < a ? a : (x > b ? b : x));
export const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / Math.max(1e-5, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

export function makeNoiseBuffer(ctx, seconds = 9, color = 'pink') {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  if (color === 'pink') {
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      d[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11;
      b6 = w * 0.115926;
    }
  } else if (color === 'brown') {
    let last = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      last = (last + 0.025 * w) / 1.025;
      d[i] = clamp(last * 3.4, -1, 1);
    }
  } else {
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
  }
  return buf;
}

function makeCodecCurve() {
  const n = 2048;
  const curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / (n - 1) - 1;
    const sat = Math.tanh(x * 1.32) / Math.tanh(1.32);
    const q = Math.round(sat * 1400) / 1400;
    curve[i] = sat * 0.84 + q * 0.16;
  }
  return curve;
}

function makeOutdoorImpulse(ctx, decaySec = 0.38, damping = 0.65) {
  const len = Math.floor(ctx.sampleRate * decaySec);
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let ch = 0; ch < 2; ch++) {
    const d = buf.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / len;
      const env = Math.pow(1 - t, 2.8) * (0.35 + 0.65 * Math.exp(-t * 6.5));
      const w = (Math.random() * 2 - 1) * env;
      lp += (1 - damping) * (w - lp);
      d[i] = lp * 0.45;
    }
  }
  return buf;
}

export function createIpCameraBus(ctx, {
  hpHz = 82,
  presenceHz = 2150,
  presenceDb = 2.4,
  rtspLpHz = 6100,
  wetMix = 0.065,
  masterGain = 0.82,
} = {}) {
  const dryBus = ctx.createGain();
  dryBus.gain.value = 1.0;

  const wetSend = ctx.createGain();
  wetSend.gain.value = clamp(wetMix, 0.0, 0.10);
  const conv = ctx.createConvolver();
  conv.buffer = makeOutdoorImpulse(ctx, 0.42, 0.72);
  dryBus.connect(wetSend).connect(conv);

  const sumBus = ctx.createGain();
  dryBus.connect(sumBus);
  conv.connect(sumBus);

  // Outdoor weatherproof electret mic + RTSP AAC/Opus bandwidth shaping
  const hpf = ctx.createBiquadFilter();
  hpf.type = 'highpass';
  hpf.frequency.value = hpHz;
  hpf.Q.value = 0.707;

  const presence = ctx.createBiquadFilter();
  presence.type = 'peaking';
  presence.frequency.value = presenceHz;
  presence.Q.value = 1.1;
  presence.gain.value = presenceDb;

  const lpf = ctx.createBiquadFilter();
  lpf.type = 'lowpass';
  lpf.frequency.value = rtspLpHz;
  lpf.Q.value = 0.82;

  const shaper = ctx.createWaveShaper();
  shaper.curve = makeCodecCurve();
  shaper.oversample = 'none';

  // Slow broadcast surveillance AGC
  const agc = ctx.createDynamicsCompressor();
  agc.threshold.value = -16.5;
  agc.knee.value = 14.0;
  agc.ratio.value = 3.2;
  agc.attack.value = 0.045;
  agc.release.value = 0.42;

  const plcGain = ctx.createGain();
  plcGain.gain.value = 1.0;

  const outGain = ctx.createGain();
  outGain.gain.value = 0.0; // smoothly faded in on start()

  sumBus
    .connect(hpf)
    .connect(presence)
    .connect(lpf)
    .connect(shaper)
    .connect(agc)
    .connect(plcGain)
    .connect(outGain)
    .connect(ctx.destination);

  // Camera-mount Gore-Tex windscreen gust buffeting + distant overhead wire aeolian whisper
  const brownBuf = makeNoiseBuffer(ctx, 8, 'brown');
  const pinkBuf = makeNoiseBuffer(ctx, 9, 'pink');

  const buffSrc = ctx.createBufferSource();
  buffSrc.buffer = brownBuf;
  buffSrc.loop = true;
  const buffF = ctx.createBiquadFilter();
  buffF.type = 'bandpass';
  buffF.frequency.value = 115;
  buffF.Q.value = 1.3;
  const buffG = ctx.createGain();
  buffG.gain.value = 0.0;
  buffSrc.connect(buffF).connect(buffG).connect(sumBus);
  buffSrc.start(0, Math.random() * 5.0);

  const wireSrc = ctx.createBufferSource();
  wireSrc.buffer = pinkBuf;
  wireSrc.loop = true;
  const wireF1 = ctx.createBiquadFilter();
  wireF1.type = 'bandpass';
  wireF1.frequency.value = 510;
  wireF1.Q.value = 9.0;
  const wireG = ctx.createGain();
  wireG.gain.value = 0.0;
  wireSrc.connect(wireF1).connect(wireG).connect(dryBus);
  wireSrc.start(0, Math.random() * 6.0);

  let lastPlcT = 0;

  return {
    dryBus,
    sumBus,
    outGain,
    masterGain,
    setWindBuffet(windMs, gustFactor, tSec, tNow) {
      const wNorm = clamp(windMs / 9.5, 0, 1.6);
      const gustAmt = Math.max(0, wNorm * (0.55 + 0.65 * gustFactor) - 0.28);
      const turb = 0.65 + 0.35 * Math.sin(tSec * 2.9) * Math.cos(tSec * 1.37);
      buffG.gain.setTargetAtTime(clamp(gustAmt * gustAmt * 0.16 * turb, 0, 0.24), tNow, 0.16);
      buffF.frequency.setTargetAtTime(94 + wNorm * 62 + Math.sin(tSec * 1.9) * 16, tNow, 0.22);

      const wireEnv = Math.max(0, wNorm - 0.45) * 1.5;
      wireG.gain.setTargetAtTime(clamp(0.0042 * wireEnv * wireEnv, 0, 0.018), tNow, 0.45);
      wireF1.frequency.setTargetAtTime(450 + 190 * wNorm, tNow, 0.65);
    },
    maybePlcDip(tSec, tNow) {
      if (tSec - lastPlcT > 55 && Math.random() < 0.0025) {
        lastPlcT = tSec;
        plcGain.gain.cancelScheduledValues(tNow);
        plcGain.gain.setValueAtTime(1.0, tNow);
        plcGain.gain.linearRampToValueAtTime(0.32, tNow + 0.006);
        plcGain.gain.linearRampToValueAtTime(1.0, tNow + 0.024);
      }
    },
    setMuted(muted, tNow) {
      outGain.gain.setTargetAtTime(muted ? 0.0 : masterGain, tNow, 0.08);
    },
  };
}

/**
 * Reusable 3D physical acoustic voice (seamless AudioBuffer loop -> distance LPF -> occlusion -> pan -> gain).
 */
export function create3DVoice(ctx, dryBus, buffer, {
  baseGain = 1.0,
  dRef = 6.0,
  rolloff = 1.35,
  maxPan = 0.34,
  baseRate = 1.0,
  occAtten = 0.56,
  occLpHz = 1380.0,
} = {}) {
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.loop = true;
  src.playbackRate.value = baseRate;

  const lpf = ctx.createBiquadFilter();
  lpf.type = 'lowpass';
  lpf.frequency.value = 6000;
  lpf.Q.value = 0.68;

  const gain = ctx.createGain();
  gain.gain.value = 0.0;

  let panner = null;
  if (typeof ctx.createStereoPanner === 'function') {
    panner = ctx.createStereoPanner();
    panner.pan.value = 0.0;
    src.connect(lpf).connect(gain).connect(panner).connect(dryBus);
  } else {
    src.connect(lpf).connect(gain).connect(dryBus);
  }

  src.start(0, Math.random() * Math.max(0.2, buffer.duration - 0.25));
  let lastDiag = { gain: 0, lpHz: 6000, d: 0, occ: 0 };

  return {
    src,
    lpf,
    gain,
    panner,
    getDiag: () => lastDiag,
    update3D({
      level = 1.0,
      posW = null,
      velW = null,
      camPos = [0, 0, 0],
      camRight = [1, 0, 0],
      occlusion = 0.0, // [0..1] (1 = fully behind solid stone wall / ridge)
      pitchMul = 1.0,
      doppler = true,
      lpBoostHz = 0.0,
      tau = 0.06,
      tNow = ctx.currentTime,
    }) {
      let distGain = 1.0;
      let distLpHz = 6200.0;
      let dopplerMul = 1.0;
      let panVal = 0.0;
      let dVal = 0.0;

      if (posW) {
        const rx = posW[0] - camPos[0];
        const ry = posW[1] - camPos[1];
        const rz = posW[2] - camPos[2];
        const d = Math.hypot(rx, ry, rz) || 0.1;
        dVal = d;

        // Smooth physical inverse-distance rolloff
        distGain = 1.0 / (1.0 + Math.pow(d / Math.max(dRef, 0.5), rolloff));

        // ISO 9613-1 wet-air high-frequency absorption vs distance (preserves 600-3500 Hz actor body!)
        distLpHz = clamp(6400.0 * Math.exp(-0.032 * Math.max(0.0, d - 3.0)) + lpBoostHz, 1650.0, 6500.0);

        // True radial Doppler shift (speed of sound in cool damp Scottish air ~338 m/s)
        if (doppler && velW) {
          const vRad = (velW[0] * rx + velW[1] * ry + velW[2] * rz) / d;
          dopplerMul = clamp(338.0 / (338.0 + vRad), 0.86, 1.16);
        }

        // Restrained near-mono stereo pan matching outdoor IP-camera mic placement
        if (panner) {
          const rightDot = (rx * camRight[0] + ry * camRight[1] + rz * camRight[2]) / d;
          panVal = clamp(rightDot * maxPan * 1.4, -maxPan, maxPan);
        }
      }

      const occ = clamp(occlusion, 0.0, 1.0);
      const occGain = 1.0 - occAtten * occ; // ~ -7.1 dB behind stone cottage walls
      const finalLpHz = distLpHz * (1.0 - occ) + Math.min(distLpHz, occLpHz) * occ;
      const finalGain = clamp(baseGain * level * distGain * occGain, 0.0, 3.2);
      const finalRate = clamp(baseRate * pitchMul * dopplerMul, 0.55, 1.85);
      lastDiag = { gain: +finalGain.toFixed(3), lpHz: Math.round(finalLpHz), d: +dVal.toFixed(1), occ: +occ.toFixed(2) };

      gain.gain.setTargetAtTime(finalGain, tNow, tau);
      lpf.frequency.setTargetAtTime(finalLpHz, tNow, tau * 1.25);
      src.playbackRate.setTargetAtTime(finalRate, tNow, tau * 0.85);
      if (panner) panner.pan.setTargetAtTime(panVal, tNow, tau * 1.4);
    },
    stop() {
      try { src.stop(); } catch {}
    },
  };
}
