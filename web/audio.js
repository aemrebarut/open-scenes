// Physically-grounded Surveillance Mic & Intercepted Stream Audio Engine (web/audio.js).
//
// Models the real acoustic signal path of an outdoor weatherproof electret IP camera mounted at a winter Spanish street
// corner (~3.5 m high, behind a hydrophobic Gore-Tex membrane, 32-48 kbps wideband H.265/AAC-LC RTSP tap):
//   1. 3D street-canyon acoustics: snow-damped HF absorption + subtle parallel stucco wall slapback (19 / 33 / 51 ms).
//   2. Physical sources strictly synchronized to live scene events & baked kinematics (no aunt footsteps):
//      - Snow-hushed winter air bed, Gore-Tex mic membrane wind buffeting, overhead cable aeolian singing, occasional
//        micro sleet/wet-snow pings on the camera's aluminum rain visor.
//      - 50 Hz European sodium/metal-halide streetlamp magnetic ballast hum (100/200/300/500 Hz) + thermal relay dropout
//        click & high-voltage ignitor arc re-strike crackle.
//      - Passing 4-cylinder winter car behind camera (firing harmonics + exact arc Doppler shift + slush tire hiss).
//      - Steel `wall_hangar` cabinet (solenoid latch clack, spring plunger thud, cold hinge friction, stay-arm end-stop
//        sheet-steel clank at t=1.00 s, single rebound creak, 24V geared cable winch whirr at t=8.10 s, EPDM gasket
//        thump + cam-lock re-latch at t=11.25 s).
//      - Flying `louver_interceptor` (rail release snick, 0.26 s servo wing snap-unfold + titanium lock snap, silent
//        Coanda internal air-jet catch surge -> poised whisper hover -> Doppler climb -> roof-ridge acoustic occlusion).
//   3. Authentic IP-camera capture & RTSP codec chain:
//      - 85 Hz electret sub-cut, 2.2 kHz capsule presence, 6.2 kHz wideband codec ceiling, subtle 50 Hz PoE mains floor,
//        preamp micro-grit soft saturation, real surveillance AGC breathing compressor, and ultra-rare 18 ms PLC jitter.

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / Math.max(1e-5, b - a), 0, 1); return t * t * (3 - 2 * t); };

export function createAudioEngine({ bundleDir = '', profile = 'default', serverMode = false, onStateChange = () => {} } = {}) {
  const isLaundry = profile === 'night_laundry';
  const isForest = profile === 'scottish_forest';
  const mainsHz = isLaundry ? 60 : 50;
  let ac = null;
  let userMuted = false;
  let running = false;
  let armed = false;
  let nodes = null;
  let carBuffer = null;
  let carLoading = false;
  let carSampleUrl = serverMode ? '' : (bundleDir ? `${bundleDir}sfx_car_pass.mp3` : '');
  let activeCar = null; // { src, gain, passId }

  // Per-event stateful trigger trackers (so one-shot mechanical transients fire cleanly once per pass & reset on re-fire!)
  const trig = {
    hangarPass: null,
    hangarLastT: -1,
    intPass: null,
    intLastT: -1,
    carPassId: null,
    wallPrev: 1,
    farPrev: 1,
    alleyPrev: 1,
    lastSleetT: 0,
    lastPlcT: 0,
    lastArcT: 0,
    carPrevSteerF: 0,
    carPrevSteerR: 0,
    carPrevWheelZ: [0, 0, 0, 0],
    carLastThumpT: 0,
    carLastSplashBorn: -1,
    carLastSplashT: 0,
  };

  function loadCarSample(ctx) {
    if (!carSampleUrl || carBuffer || carLoading) return;
    carLoading = true;
    const isLocal = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
    fetch(carSampleUrl, { cache: isLocal ? 'no-store' : 'default' })
      .then((r) => (r.ok ? r.arrayBuffer() : null))
      .then((ab) => (ab ? ctx.decodeAudioData(ab) : null))
      .then((buf) => { if (buf) carBuffer = buf; })
      .catch(() => {})
      .finally(() => { carLoading = false; });
  }
  function setCarSampleUrl(url) {
    if (!url || carBuffer) return;
    carSampleUrl = url;
    if (ac) loadCarSample(ac);
  }

  function makeNoiseBuffer(ctx, seconds = 9, color = 'white') {
    const len = Math.floor(ctx.sampleRate * seconds);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    if (color === 'pink') {
      // Paul Kellet pink-noise filter (smooth 1/f winter air spectrum)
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
    // Subtle electret preamp warmth + tiny 12-bit/G.722 micro-quantization grit (transparent at low levels!)
    const n = 2048, curve = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = (i * 2) / (n - 1) - 1;
      const sat = Math.tanh(x * 1.35) / Math.tanh(1.35);
      // Very subtle quantization step near zero-crossings like a real low-bitrate speech/CCTV codec
      const q = Math.round(sat * 1400) / 1400;
      curve[i] = sat * 0.82 + q * 0.18;
    }
    return curve;
  }

  function makeLoopNoise(ctx, buf, rate = 1) {
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    src.playbackRate.value = rate;
    src.start(0, Math.random() * Math.max(0.5, buf.duration - 0.5));
    return src;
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

  function buildGraph() {
    enablePlaybackSession();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const whiteBuf = makeNoiseBuffer(ctx, 8, 'white');
    const pinkBuf = makeNoiseBuffer(ctx, 11, 'pink');
    const brownBuf = makeNoiseBuffer(ctx, 11, 'brown');

    // =========================================================================
    // 1. MASTER CAMERA MIC + PREAMP + AGC + RTSP CODEC CHAIN
    // =========================================================================
    const dryBus = ctx.createGain();
    const canyonBus = ctx.createGain(); // feeds masonry street-canyon early reflections

    // Street-canyon stucco early reflections (7 m narrow corner, snow-damped HF!)
    const canyonIn = ctx.createBiquadFilter();
    canyonIn.type = 'bandpass';
    canyonIn.frequency.value = 680;
    canyonIn.Q.value = 0.55;
    canyonBus.connect(canyonIn);

    const canyonSum = ctx.createGain();
    canyonSum.gain.value = 0.24;
    for (const [ms, g, lp] of [[19, 0.42, 2200], [34, 0.28, 1600], [53, 0.17, 1150], [82, 0.09, 820]]) {
      const dl = ctx.createDelay(0.2);
      dl.delayTime.value = ms / 1000;
      const f = ctx.createBiquadFilter();
      f.type = 'lowpass';
      f.frequency.value = lp;
      const gn = ctx.createGain();
      gn.gain.value = g;
      canyonIn.connect(dl).connect(f).connect(gn).connect(canyonSum);
    }

    // Mic capsule front-end: 82 Hz electret sub-cut -> 2.15 kHz capsule presence -> 6.1 kHz H.265/AAC-LC ceiling
    const micSum = ctx.createGain();
    dryBus.connect(micSum);
    canyonSum.connect(micSum);

    const micHpf = ctx.createBiquadFilter();
    micHpf.type = 'highpass';
    micHpf.frequency.value = 82;
    micHpf.Q.value = 0.72;

    const micPres = ctx.createBiquadFilter();
    micPres.type = 'peaking';
    micPres.frequency.value = 2150;
    micPres.Q.value = 1.1;
    micPres.gain.value = 2.4;

    const codecLpf = ctx.createBiquadFilter();
    codecLpf.type = 'lowpass';
    codecLpf.frequency.value = 6100;
    codecLpf.Q.value = 0.65;

    const codecLpf2 = ctx.createBiquadFilter();
    codecLpf2.type = 'lowpass';
    codecLpf2.frequency.value = 6400;
    codecLpf2.Q.value = 0.55;

    const codecShape = ctx.createWaveShaper();
    codecShape.curve = makeCodecCurve();
    codecShape.oversample = 'none';

    // Real outdoor IP camera AGC (slowly lifts quiet snow-hush floor, ducks gently on transients, breathes back up!)
    const agc = ctx.createDynamicsCompressor();
    agc.threshold.value = -26;
    agc.knee.value = 14;
    agc.ratio.value = 3.2;
    agc.attack.value = 0.018;
    agc.release.value = 0.85;

    // Packet-Loss Concealment (PLC) micro-gate (1.0 normally, ultra-rare 18 ms subtle dip)
    const plcGate = ctx.createGain();
    plcGate.gain.value = 1.0;

    // Master output fade
    const masterOut = ctx.createGain();
    masterOut.gain.value = 0.0;

    micSum.connect(micHpf).connect(micPres).connect(codecLpf).connect(codecLpf2).connect(codecShape).connect(agc).connect(plcGate).connect(masterOut).connect(ctx.destination);

    // Subtle electret preamp self-noise + 50 Hz European PoE mains induction (injected pre-AGC so AGC breathes it!)
    const selfNoiseF = ctx.createBiquadFilter();
    selfNoiseF.type = 'bandpass';
    selfNoiseF.frequency.value = 1900;
    selfNoiseF.Q.value = 0.45;
    const selfNoiseG = ctx.createGain();
    selfNoiseG.gain.value = 0.0055;
    makeLoopNoise(ctx, whiteBuf, 1.0).connect(selfNoiseF).connect(selfNoiseG).connect(micSum);

    const mainsG = ctx.createGain();
    mainsG.gain.value = 0.0016;
    for (const [mult, amp] of [[1, 0.7], [2, 0.45], [3, 0.16]]) {
      const o = ctx.createOscillator();
      o.frequency.value = mainsHz * mult;
      const g = ctx.createGain();
      g.gain.value = amp;
      o.connect(g).connect(mainsG);
      o.start();
    }
    mainsG.connect(micSum);

    // =========================================================================
    // 2. WINTER STREET AMBIENCE (Snow-Hushed Air, Mic Wind Buffeting, Cables)
    // =========================================================================
    // Velvety snow-absorbed low-mid outdoor air bed
    const airF = ctx.createBiquadFilter();
    airF.type = 'lowpass';
    airF.frequency.value = 310;
    airF.Q.value = 0.45;
    const airG = ctx.createGain();
    airG.gain.value = 0.055;
    makeLoopNoise(ctx, pinkBuf, 0.92).connect(airF).connect(airG).connect(dryBus);

    // Gore-Tex mic-membrane wind buffeting (bypasses sub-cut slightly -> authentic low pressure rumble on gusts!)
    const buffF = ctx.createBiquadFilter();
    buffF.type = 'bandpass';
    buffF.frequency.value = 115;
    buffF.Q.value = 1.1;
    const buffG = ctx.createGain();
    buffG.gain.value = 0.0;
    makeLoopNoise(ctx, brownBuf, 0.78).connect(buffF).connect(buffG).connect(dryBus);

    // Street-corner wind shear past stone eaves
    const shearF = ctx.createBiquadFilter();
    shearF.type = 'bandpass';
    shearF.frequency.value = 390;
    shearF.Q.value = 0.85;
    const shearG = ctx.createGain();
    shearG.gain.value = 0.0;
    makeLoopNoise(ctx, pinkBuf, 1.07).connect(shearF).connect(shearG);
    shearG.connect(dryBus);
    shearG.connect(canyonBus);

    // Overhead power cables aeolian vortex-shedding whistle (narrow-Q harmonic singing on stiff gusts)
    const wireF1 = ctx.createBiquadFilter();
    wireF1.type = 'bandpass';
    wireF1.frequency.value = 540;
    wireF1.Q.value = 14.0;
    const wireF2 = ctx.createBiquadFilter();
    wireF2.type = 'bandpass';
    wireF2.frequency.value = 1320;
    wireF2.Q.value = 18.0;
    const wireG = ctx.createGain();
    wireG.gain.value = 0.0;
    const wireSrc = makeLoopNoise(ctx, whiteBuf, 1.13);
    wireSrc.connect(wireF1).connect(wireG);
    const wireG2 = ctx.createGain();
    wireG2.gain.value = 0.35;
    wireSrc.connect(wireF2).connect(wireG2).connect(wireG);
    wireG.connect(dryBus);
    wireG.connect(canyonBus);

    // =========================================================================
    // 3. LIGHT BALLAST / NEON TRANSFORMER HUM (2x/4x/6x/10x mains frequency)
    // =========================================================================
    const humBus = ctx.createGain();
    humBus.gain.value = 0.0;
    const humLp = ctx.createBiquadFilter();
    humLp.type = 'lowpass';
    humLp.frequency.value = isLaundry ? 2100 : 1600;
    const bh = mainsHz * 2;
    for (const [f, g, type] of [[bh, 1.0, 'sine'], [bh * 2, 0.42, 'sine'], [bh * 3, 0.22, 'triangle'], [bh * 5, 0.09, 'sawtooth']]) {
      const o = ctx.createOscillator();
      o.type = type;
      o.frequency.value = f;
      const gn = ctx.createGain();
      gn.gain.value = g;
      o.connect(gn).connect(humLp);
      o.start();
    }
    humLp.connect(humBus);
    humBus.connect(dryBus);
    humBus.connect(canyonBus);

    // Secondary exterior sign / neon transformer buzz (used by night_laundry `far` channel: 24H box + OPEN neon)
    const signHumBus = ctx.createGain();
    signHumBus.gain.value = 0.0;
    if (isLaundry) {
      const signBp = ctx.createBiquadFilter();
      signBp.type = 'bandpass';
      signBp.frequency.value = 620;
      signBp.Q.value = 0.7;
      for (const [f, g, type] of [[120, 0.55, 'sawtooth'], [240, 0.48, 'triangle'], [360, 0.36, 'sawtooth'], [600, 0.22, 'sine'], [840, 0.10, 'sine']]) {
        const o = ctx.createOscillator();
        o.type = type;
        o.frequency.value = f;
        const gn = ctx.createGain();
        gn.gain.value = g;
        o.connect(gn).connect(signBp);
        o.start();
      }
      signBp.connect(signHumBus);
      signHumBus.connect(dryBus);
      signHumBus.connect(canyonBus);

      // Subtle distant late-night laundromat exhaust / commercial dryer low-mid rumble (warm nocturnal bed)
      const hvacF = ctx.createBiquadFilter();
      hvacF.type = 'bandpass';
      hvacF.frequency.value = 175;
      hvacF.Q.value = 1.6;
      const hvacG = ctx.createGain();
      hvacG.gain.value = 0.022;
      makeLoopNoise(ctx, brownBuf, 0.85).connect(hvacF).connect(hvacG).connect(dryBus);
    }

    // =========================================================================
    // 3B. NORTHERN BRITAIN / SCOTTISH FOREST RAIN & CANOPY AMBIENCE (`scottish_forest`)
    // =========================================================================
    const forestRainF = ctx.createBiquadFilter();
    forestRainF.type = 'bandpass';
    forestRainF.frequency.value = 1350;
    forestRainF.Q.value = 0.52;
    const forestRainG = ctx.createGain();
    forestRainG.gain.value = 0.0;

    const tinPatterF = ctx.createBiquadFilter();
    tinPatterF.type = 'bandpass';
    tinPatterF.frequency.value = 2850;
    tinPatterF.Q.value = 0.85;
    const tinPatterG = ctx.createGain();
    tinPatterG.gain.value = 0.0;

    const canopyWindF = ctx.createBiquadFilter();
    canopyWindF.type = 'bandpass';
    canopyWindF.frequency.value = 340;
    canopyWindF.Q.value = 0.72;
    const canopyWindG = ctx.createGain();
    canopyWindG.gain.value = 0.0;

    if (isForest) {
      // Diffuse conifer-needle rain curtain + soft distant mossy corrugated-tin patter + wet Sitka crown wind sigh
      makeLoopNoise(ctx, pinkBuf, 1.03).connect(forestRainF).connect(forestRainG).connect(dryBus);
      makeLoopNoise(ctx, whiteBuf, 0.94).connect(tinPatterF).connect(tinPatterG).connect(dryBus);
      makeLoopNoise(ctx, pinkBuf, 0.79).connect(canopyWindF).connect(canopyWindG).connect(dryBus);
    }

    // =========================================================================
    // 4. PASSING CAR (`headlights`): REAL 1.0x UN-STRETCHED CAR RECORDING -> MIC CHAIN
    // =========================================================================
    // Kept almost completely dry (outdoor acoustics are already natural in the recording — high wet delay causes comb-filtering!)
    const carSampleBus = ctx.createGain();
    carSampleBus.gain.value = 0.48;
    carSampleBus.connect(dryBus);
    const carWetSend = ctx.createGain();
    carWetSend.gain.value = 0.08;
    carSampleBus.connect(carWetSend).connect(canyonBus);
    loadCarSample(ctx);

    // =========================================================================
    // 5. WALL HANGAR CLOSING CABLE: SUBTLE NON-TONAL MECHANICAL FRICTION (t = 8.1..11.2 s)
    // =========================================================================
    // Strictly non-tonal damped cable-and-pulley whisper (NO sine hum that could be mistaken for the drone above the roof!)
    const winchBus = ctx.createGain();
    winchBus.gain.value = 0.0;
    const winchBp = ctx.createBiquadFilter();
    winchBp.type = 'bandpass';
    winchBp.frequency.value = 520;
    winchBp.Q.value = 0.9;
    makeLoopNoise(ctx, brownBuf, 0.88).connect(winchBp).connect(winchBus);
    winchBus.connect(dryBus);
    winchBus.connect(canyonBus);

    // =========================================================================
    // 6. LOUVER INTERCEPTOR: COHESIVE COANDA LAMINAR AIRFLOW (AUDIBLE FROM CATCH -> FADES OVER ROOF!)
    // =========================================================================
    // Single unified broadband pressurized-air voice (no sine oscillators, no high-Q whistling!)
    // Calibrated against pinkBuf (~0.05 RMS) & brownBuf (~0.18 RMS) so it is unmistakably audible the instant
    // thrust catches below the hangar (t = 1.38 s), poised & subtle in hover, and smoothly recedes over the roof.
    const droneDistLp = ctx.createBiquadFilter();
    droneDistLp.type = 'lowpass';
    droneDistLp.frequency.value = 2600;
    droneDistLp.Q.value = 0.55;
    const droneDryG = ctx.createGain();
    droneDryG.gain.value = 0.0;
    const droneWetG = ctx.createGain();
    droneWetG.gain.value = 0.0;
    droneDistLp.connect(droneDryG).connect(dryBus);
    droneDistLp.connect(droneWetG).connect(canyonBus);

    // (a) Core mid-band laminar Coanda slot airflow (velvety broadband air rush, zero spray-can hiss)
    const jetF1 = ctx.createBiquadFilter();
    jetF1.type = 'bandpass';
    jetF1.frequency.value = 560;
    jetF1.Q.value = 0.65;
    const jetG1 = ctx.createGain();
    jetG1.gain.value = 1.15;
    makeLoopNoise(ctx, pinkBuf, 1.18).connect(jetF1).connect(jetG1).connect(droneDistLp);

    // (b) Subtle upper-mid air-edge definition (gives crisp presence at 11 m, naturally rolls off with distance)
    const jetF2 = ctx.createBiquadFilter();
    jetF2.type = 'bandpass';
    jetF2.frequency.value = 1350;
    jetF2.Q.value = 0.85;
    const jetG2 = ctx.createGain();
    jetG2.gain.value = 0.28;
    makeLoopNoise(ctx, pinkBuf, 1.43).connect(jetF2).connect(jetG2).connect(droneDistLp);

    // (c) Light low-mid pressurized duct air body (trimmed bass so the 920g carbon dart sounds sleek, never rumbly!)
    const plenF = ctx.createBiquadFilter();
    plenF.type = 'bandpass';
    plenF.frequency.value = 225;
    plenF.Q.value = 0.95;
    const plenG = ctx.createGain();
    plenG.gain.value = 0.16;
    makeLoopNoise(ctx, brownBuf, 0.96).connect(plenF).connect(plenG).connect(droneDistLp);

    // =========================================================================
    // 7. 02A AUTONOMOUS CARRIER (4-Wheel Brushless Hub Motors, 4WS Servos,
    //    Rubber Tire Roll & Dynamic Wet-Puddle Shear Hiss)
    // =========================================================================
    let carrierNodes = null;
    if (isLaundry) {
      const carDistLp = ctx.createBiquadFilter();
      carDistLp.type = 'lowpass';
      carDistLp.frequency.value = 2600;
      const carPanner = typeof ctx.createStereoPanner === 'function' ? ctx.createStereoPanner() : null;
      const carDryG = ctx.createGain();
      carDryG.gain.value = 0.0;
      const carWetG = ctx.createGain();
      carWetG.gain.value = 0.0;
      if (carPanner) {
        carDistLp.connect(carPanner);
        carPanner.connect(carDryG).connect(dryBus);
        carPanner.connect(carWetG).connect(canyonBus);
      } else {
        carDistLp.connect(carDryG).connect(dryBus);
        carDistLp.connect(carWetG).connect(canyonBus);
      }

      // (a) Brushless 4-wheel hub motor + refined EV inverter harmonic stack
      const carMotLp = ctx.createBiquadFilter();
      carMotLp.type = 'lowpass';
      carMotLp.frequency.value = 620;
      carMotLp.Q.value = 1.4;
      const carMotG = ctx.createGain();
      carMotG.gain.value = 0.0;
      carMotLp.connect(carMotG).connect(carDistLp);

      const carMot1 = ctx.createOscillator();
      carMot1.type = 'triangle';
      carMot1.frequency.value = 108;
      const carMot1G = ctx.createGain();
      carMot1G.gain.value = 0.58;
      carMot1.connect(carMot1G).connect(carMotLp);
      carMot1.start();

      const carMot2 = ctx.createOscillator();
      carMot2.type = 'sine';
      carMot2.frequency.value = 324;
      const carMot2G = ctx.createGain();
      carMot2G.gain.value = 0.24;
      carMot2.connect(carMot2G).connect(carMotLp);
      carMot2.start();

      const carInv = ctx.createOscillator();
      carInv.type = 'sine';
      carInv.frequency.value = 820;
      const carInvG = ctx.createGain();
      carInvG.gain.value = 0.075;
      carInv.connect(carInvG).connect(carMotG);
      carInv.start();

      // (b) 4WS Dual-axle steering actuator micro-servo whirr
      const carSrvBp = ctx.createBiquadFilter();
      carSrvBp.type = 'bandpass';
      carSrvBp.frequency.value = 860;
      carSrvBp.Q.value = 2.0;
      const carSrvG = ctx.createGain();
      carSrvG.gain.value = 0.0;
      carSrvBp.connect(carSrvG).connect(carDistLp);

      const carSrv1 = ctx.createOscillator();
      carSrv1.type = 'triangle';
      carSrv1.frequency.value = 510;
      const carSrv1G = ctx.createGain();
      carSrv1G.gain.value = 0.55;
      carSrv1.connect(carSrv1G).connect(carSrvBp);
      carSrv1.start();

      const carSrv2 = ctx.createOscillator();
      carSrv2.type = 'sine';
      carSrv2.frequency.value = 1520;
      const carSrv2G = ctx.createGain();
      carSrv2G.gain.value = 0.22;
      carSrv2.connect(carSrv2G).connect(carSrvBp);
      carSrv2.start();

      // (c) Vulcanized rubber tire roll texture on concrete/asphalt
      const carRollF = ctx.createBiquadFilter();
      carRollF.type = 'bandpass';
      carRollF.frequency.value = 310;
      carRollF.Q.value = 0.85;
      const carRollG = ctx.createGain();
      carRollG.gain.value = 0.0;
      makeLoopNoise(ctx, brownBuf, 1.03).connect(carRollF).connect(carRollG).connect(carDistLp);

      // (d) Wet-tread water-shear hiss (coupled directly to car.wheelWet * speed!)
      const carWetF = ctx.createBiquadFilter();
      carWetF.type = 'bandpass';
      carWetF.frequency.value = 2150;
      carWetF.Q.value = 0.72;
      const carWetHissG = ctx.createGain();
      carWetHissG.gain.value = 0.0;
      makeLoopNoise(ctx, pinkBuf, 1.29).connect(carWetF).connect(carWetHissG).connect(carDistLp);

      carrierNodes = {
        carDistLp, carPanner, carDryG, carWetG,
        carMotLp, carMotG, carMot1, carMot2, carInv,
        carSrvBp, carSrvG, carSrv1, carSrv2,
        carRollF, carRollG, carWetF, carWetHissG,
      };
    }

    return {
      ctx, whiteBuf, pinkBuf, brownBuf,
      dryBus, canyonBus, masterOut, plcGate,
      airG, buffF, buffG, shearF, shearG, wireF1, wireF2, wireG,
      forestRainF, forestRainG, tinPatterF, tinPatterG, canopyWindF, canopyWindG,
      humBus, signHumBus,
      carSampleBus,
      winchBus, winchBp,
      droneDistLp, droneDryG, droneWetG, jetF1, jetF2, plenF,
      carrierNodes,
    };
  }

  // ===========================================================================
  // PRECISION PHYSICAL ONE-SHOT SYNTHESIS (ZERO SAMPLES, ZERO GIMMICKS!)
  // ===========================================================================
  function playMetalModes(modes, level, delayS = 0, wetSend = 0.55) {
    if (!nodes) return;
    const { ctx, dryBus, canyonBus } = nodes;
    const t0 = ctx.currentTime + delayS;
    for (const [freq, amp, decay] of modes) {
      const o = ctx.createOscillator();
      o.type = 'sine';
      o.frequency.setValueAtTime(freq, t0);
      o.frequency.exponentialRampToValueAtTime(freq * 0.985, t0 + decay);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(amp * level, t0 + 0.0025);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + decay);
      o.connect(g);
      g.connect(dryBus);
      if (wetSend > 0) {
        const wg = ctx.createGain();
        wg.gain.value = wetSend;
        g.connect(wg).connect(canyonBus);
      }
      o.start(t0);
      o.stop(t0 + decay + 0.02);
    }
  }

  function playNoiseBurst(buf, freq, q, level, attack, decay, delayS = 0, wetSend = 0.45, type = 'bandpass') {
    if (!nodes) return;
    const { ctx, dryBus, canyonBus } = nodes;
    const t0 = ctx.currentTime + delayS;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.start(t0, Math.random() * Math.max(0.5, buf.duration - 0.5), attack + decay + 0.05);
    const f = ctx.createBiquadFilter();
    f.type = type;
    f.frequency.setValueAtTime(freq, t0);
    f.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(level, t0 + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + decay);
    src.connect(f).connect(g);
    g.connect(dryBus);
    if (wetSend > 0) {
      const wg = ctx.createGain();
      wg.gain.value = wetSend;
      g.connect(wg).connect(canyonBus);
    }
  }

  // Dry, realistic mechanical transients at 11.3 m in snow (short filtered impulses only — ZERO cartoon sine bells or creaks!)
  // Solenoid cam-lock unlatch / re-latch: tight, quiet 10 ms mechanical latch click
  function fxSolenoidClack(level = 0.055) {
    playNoiseBurst(nodes.whiteBuf, 1850, 1.5, level, 0.0012, 0.012, 0, 0.45);
    playNoiseBurst(nodes.brownBuf, 290, 1.1, level * 0.75, 0.0015, 0.022, 0, 0.40);
  }

  // Spring plunger release pop: dry, dull cold-metal unseating tock (zero cartoon creak!)
  function fxHingePop() {
    playNoiseBurst(nodes.brownBuf, 195, 1.0, 0.065, 0.002, 0.032, 0, 0.45);
    playNoiseBurst(nodes.pinkBuf, 820, 1.3, 0.032, 0.002, 0.020, 0.004, 0.40);
  }

  // Stay-arm mechanical stop at 104.5°: short, deadened painted-steel enclosure clunk (zero ringing xylophone sines!)
  function fxStayArmClank() {
    playNoiseBurst(nodes.brownBuf, 175, 1.2, 0.085, 0.0015, 0.042, 0, 0.65);
    playNoiseBurst(nodes.pinkBuf, 640, 1.8, 0.048, 0.0012, 0.026, 0.002, 0.60);
    playNoiseBurst(nodes.whiteBuf, 1520, 2.0, 0.028, 0.0010, 0.016, 0.003, 0.50);
  }

  // EPDM-gasket cushioned steel door seat thump (t = 11.24 s): muted hollow steel box thud
  function fxDoorCloseThump() {
    playNoiseBurst(nodes.brownBuf, 138, 1.0, 0.105, 0.002, 0.048, 0, 0.55);
    playNoiseBurst(nodes.pinkBuf, 410, 1.4, 0.042, 0.0015, 0.024, 0.002, 0.50);
  }

  // Interceptor electromagnetic bay rail release: subtle dry mechanical detent tick
  function fxRailRelease() {
    playNoiseBurst(nodes.whiteBuf, 2150, 1.8, 0.065, 0.0012, 0.014, 0, 0.45);
    playNoiseBurst(nodes.brownBuf, 240, 1.1, 0.060, 0.002, 0.024, 0, 0.40);
  }

  // Interceptor mid-air wing snap-unfold: dry carbon-on-titanium mechanical detent click (zero sci-fi synth sweep!)
  function fxWingUnfold() {
    // Brief aerodynamic air-flick as wings swing out, followed by a crisp dry lock snap at +0.20 s
    playNoiseBurst(nodes.pinkBuf, 640, 0.85, 0.085, 0.025, 0.16, 0.0, 0.40);
    playNoiseBurst(nodes.whiteBuf, 2350, 1.8, 0.070, 0.0010, 0.014, 0.20, 0.50);
    playNoiseBurst(nodes.pinkBuf, 920, 1.4, 0.065, 0.0012, 0.020, 0.20, 0.50);
  }

  // High-voltage sodium lamp ignitor arc tick
  function fxIgnitorTick(level = 0.055) {
    playNoiseBurst(nodes.whiteBuf, 3600 + Math.random() * 1400, 3.2, level, 0.0008, 0.011, 0, 0.35);
  }

  // Occasional micro sleet/wet-snow pellet ping right on the camera's own aluminum weather hood
  function fxVisorSleetPing() {
    playNoiseBurst(nodes.whiteBuf, 3200 + Math.random() * 1800, 4.5, 0.014 + Math.random() * 0.010, 0.0007, 0.0085, 0, 0.0);
  }

  // ===========================================================================
  // STATE & AUTO-ON LIFECYCLE
  // ===========================================================================
  function getState() {
    if (userMuted) return 'off';
    if (ac && ac.state === 'running') return 'on';
    if (armed) return 'armed';
    return 'off';
  }

  function notify() {
    onStateChange(getState());
  }

  function fadeIn() {
    if (!nodes || !ac) return;
    const now = ac.currentTime;
    nodes.masterOut.gain.cancelScheduledValues(now);
    nodes.masterOut.gain.setValueAtTime(nodes.masterOut.gain.value, now);
    nodes.masterOut.gain.linearRampToValueAtTime(0.95, now + 0.9);
  }

  function ensureGraph() {
    if (!ac) {
      nodes = buildGraph();
      ac = nodes.ctx;
      ac.addEventListener('statechange', () => {
        running = ac.state === 'running';
        if (running && !userMuted) fadeIn();
        notify();
      });
    }
  }

  function attachGestureUnlock() {
    const evs = ['touchend', 'touchstart', 'click', 'pointerdown', 'keydown'];
    const unlock = () => {
      if (userMuted) return;
      enablePlaybackSession();
      ensureGraph();
      kickSilentBuffer(ac);
      if (ac.state === 'suspended' || ac.state === 'interrupted') {
        ac.resume().then(() => {
          if (!userMuted && ac.state === 'running') {
            fadeIn();
            for (const ev of evs) window.removeEventListener(ev, unlock, true);
          }
          notify();
        }).catch(() => {});
      }
      if (ac.state === 'running') {
        for (const ev of evs) window.removeEventListener(ev, unlock, true);
      }
    };
    for (const ev of evs) window.addEventListener(ev, unlock, true);
  }

  function arm() {
    userMuted = false;
    armed = true;
    try {
      enablePlaybackSession();
      ensureGraph();
      ac.resume().then(() => {
        if (!userMuted && ac.state === 'running') fadeIn();
        notify();
      }).catch(() => { notify(); });
    } catch {
      // Browser requires user gesture before constructing/resuming AudioContext
    }
    attachGestureUnlock();
    notify();
  }

  function ensureOn() {
    userMuted = false;
    armed = true;
    enablePlaybackSession();
    ensureGraph();
    kickSilentBuffer(ac);
    ac.resume().then(() => {
      if (!userMuted) fadeIn();
      notify();
    }).catch(() => {});
    notify();
  }

  function toggle() {
    if (getState() === 'on') {
      userMuted = true;
      armed = false;
      if (ac && nodes) {
        const now = ac.currentTime;
        nodes.masterOut.gain.cancelScheduledValues(now);
        nodes.masterOut.gain.setValueAtTime(nodes.masterOut.gain.value, now);
        nodes.masterOut.gain.linearRampToValueAtTime(0.0, now + 0.14);
        setTimeout(() => { if (userMuted && ac && ac.state === 'running') ac.suspend(); notify(); }, 160);
      }
      notify();
    } else {
      ensureOn();
    }
  }

  // ===========================================================================
  // PER-FRAME REAL-TIME ACOUSTIC DRIVE (called from web/stream.js loop)
  // ===========================================================================
  function update(s, view, tSec) {
    if (!nodes || !ac || ac.state !== 'running' || userMuted) return;
    const now = ac.currentTime;
    const to = (p, val, tc) => p.setTargetAtTime(val, now, tc);

    // 1. Outdoor air bed + Gore-Tex mic wind buffeting + canopy/corner shear + cable aeolian whistle
    const w = clamp(s.wind ?? 0.3, 0, 1.3);
    const snowLvl = clamp((view.snow ?? 0.4) / 0.4, 0, 2.0);
    if (isForest) {
      // Scottish Highland drizzle/rain curtain + distant corrugated-tin patter + wet Sitka spruce crown sigh
      const rainLvl = clamp(view.rain ?? 0.55, 0, 1.8);
      const squall = 0.82 + 0.18 * Math.sin(tSec * 0.23) * Math.cos(tSec * 0.11);
      to(nodes.airG.gain, 0.026 + 0.014 * w, 0.5);
      to(nodes.forestRainG.gain, (0.042 + 0.068 * rainLvl) * squall, 0.4);
      to(nodes.forestRainF.frequency, 1150 + 520 * rainLvl + 240 * w, 0.5);
      to(nodes.tinPatterG.gain, (0.011 + 0.020 * rainLvl) * squall, 0.4);
      to(nodes.canopyWindG.gain, 0.018 + 0.075 * w * w, 0.45);
      to(nodes.canopyWindF.frequency, 240 + 380 * w, 0.55);
      // Occasional real rainwater eave/fern-tip drip plinks into damp puddle/litter
      if (tSec - trig.lastSleetT > (0.65 / Math.max(0.25, rainLvl))) {
        if (Math.random() < 0.08 * (0.4 + rainLvl)) {
          const t0 = now;
          const o = ac.createOscillator();
          const f0 = 780 + Math.random() * 920;
          o.type = 'sine';
          o.frequency.setValueAtTime(f0, t0);
          o.frequency.exponentialRampToValueAtTime(f0 * 1.48, t0 + 0.028);
          const g = ac.createGain();
          g.gain.setValueAtTime(0.0001, t0);
          g.gain.linearRampToValueAtTime(0.009 + Math.random() * 0.008, t0 + 0.004);
          g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.042);
          o.connect(g).connect(nodes.dryBus);
          o.start(t0); o.stop(t0 + 0.05);
          trig.lastSleetT = tSec;
        }
      }
    } else {
      // Snow dampens open-air ambient slightly while lifting high-freq mic hush marginally
      to(nodes.airG.gain, 0.048 * (1.0 - 0.12 * clamp(snowLvl, 0, 1.2)) + 0.015 * w, 0.5);
    }

    // Asymmetric gust pressure buffeting on the camera's weatherproof mic membrane
    const gustAmt = Math.max(0, w - 0.32);
    const turb = 0.65 + 0.35 * Math.sin(tSec * 2.9) * Math.cos(tSec * 1.37);
    to(nodes.buffG.gain, gustAmt * gustAmt * (isForest ? 0.14 : 0.22) * turb, 0.18);
    to(nodes.buffF.frequency, 92 + w * 65 + Math.sin(tSec * 1.9) * 18, 0.25);

    to(nodes.shearG.gain, isForest ? 0.0 : (0.012 + 0.095 * w * w), 0.45);
    to(nodes.shearF.frequency, 280 + 360 * w, 0.6);

    // Overhead power cable singing (only emerges on brisk gusts w > 0.48; disabled for cable-free scenes)
    const wireEnv = isLaundry ? 0 : Math.max(0, w - 0.48) * 1.9;
    to(nodes.wireG.gain, (isForest ? 0.0045 : 0.0085) * wireEnv * wireEnv, 0.55);
    to(nodes.wireF1.frequency, 460 + 210 * w, 0.8);
    to(nodes.wireF2.frequency, 1180 + 480 * w, 0.8);

    // Occasional micro sleet/snow ping on the camera's own metal weather visor
    if (!isLaundry && !isForest && snowLvl > 0.15 && tSec - trig.lastSleetT > (2.8 / Math.max(0.3, snowLvl))) {
      if (Math.random() < 0.045 * (0.6 + w)) {
        fxVisorSleetPing();
        trig.lastSleetT = tSec;
      }
    }

    // Ultra-rare authentic 18 ms RTSP packet-loss concealment (PLC) micro-dip (every ~32-55 s)
    if (tSec - trig.lastPlcT > 34) {
      if (Math.random() < 0.0025) {
        trig.lastPlcT = tSec;
        nodes.plcGate.gain.setValueAtTime(1.0, now);
        nodes.plcGate.gain.linearRampToValueAtTime(0.38, now + 0.006);
        nodes.plcGate.gain.linearRampToValueAtTime(1.0, now + 0.022);
      }
    }

    // 2. Primary + secondary light ballast/neon hum + thermal relay dropout click + ignitor arc ticks
    const wallI = clamp(s.wall ?? 1, 0, 1.3);
    const farI = clamp(s.far ?? 1, 0, 1.3);
    const alleyI = clamp(s.alley ?? 1, 0, 1.3);
    to(nodes.humBus.gain, isForest ? 0.0 : ((isLaundry ? 0.0052 : 0.0068) * Math.min(1, wallI)), 0.025);
    if (isLaundry) {
      to(nodes.signHumBus.gain, 0.0064 * Math.min(1, farI) + 0.0022 * Math.min(1, alleyI), 0.020);
      if (trig.farPrev > 0.35 && farI < 0.08) fxIgnitorTick(0.036);
      if (trig.alleyPrev > 0.35 && alleyI < 0.08) fxIgnitorTick(0.030);
      trig.farPrev = farI;
      trig.alleyPrev = alleyI;
    }
    if (trig.wallPrev > 0.35 && wallI < 0.08) {
      // Crisp relay drop click when lamp cuts out
      fxIgnitorTick(0.032);
    }
    trig.wallPrev = wallI;
    if ((s.crackle ?? 0) > 0.08 && tSec - trig.lastArcT > 0.045) {
      if (Math.random() < 0.28 * s.crackle) {
        fxIgnitorTick(0.022 + 0.032 * s.crackle);
        trig.lastArcT = tSec;
      }
    }

    // 3. Passing car (`headlights`): real snow-adapted car pass-by recording (`sfx_car_pass.mp3`), frame-locked to pass!
    const cp = s.carPass ?? null;
    if (cp && carBuffer) {
      if (trig.carPassId !== cp.id && cp.elapsed_s < carBuffer.duration - 0.25) {
        // Crossfade out any previous interrupted pass cleanly
        if (activeCar) {
          try {
            activeCar.gain.gain.cancelScheduledValues(now);
            activeCar.gain.gain.setValueAtTime(activeCar.gain.gain.value, now);
            activeCar.gain.gain.linearRampToValueAtTime(0.0, now + 0.09);
            activeCar.src.stop(now + 0.11);
          } catch {}
          activeCar = null;
        }
        const src = ac.createBufferSource();
        src.buffer = carBuffer;
        src.playbackRate.value = 1.0;
        const gn = ac.createGain();
        gn.gain.setValueAtTime(0.0001, now);
        gn.gain.linearRampToValueAtTime(1.0, now + 0.12);
        src.connect(gn).connect(nodes.carSampleBus);
        src.start(now, Math.max(0, cp.elapsed_s));
        src.onended = () => { if (activeCar?.src === src) activeCar = null; };
        activeCar = { src, gain: gn, passId: cp.id };
        trig.carPassId = cp.id;
      }
    } else if (!cp && trig.carPassId !== null) {
      trig.carPassId = null;
    }

    // 4. Steel `wall_hangar` cabinet (synced to exact 12.0 s `spring_inertial_once` keyframes!)
    const wh = s.actors?.find((a) => a.id === 'wall_hangar' && !a.idle && !a.held);
    if (wh) {
      const tw = wh.u * (wh.duration || 12.0);
      const pKey = `${wh.passId}:${wh.start.toFixed(2)}`;
      if (trig.hangarPass !== pKey || tw < trig.hangarLastT - 0.5) {
        trig.hangarPass = pKey;
        trig.hangarLastT = -1;
      }
      const crossed = (tMark) => trig.hangarLastT < tMark && tw >= tMark;
      if (crossed(0.05)) fxSolenoidClack(0.052);         // solenoid unlatch click
      if (crossed(0.24)) fxHingePop();                   // spring plunger unseat tock
      if (crossed(0.99)) fxStayArmClank();               // stay-arm 104.5° damped steel stop clunk
      if (crossed(11.24)) fxDoorCloseThump();            // EPDM gasket cushioned seat thump
      if (crossed(11.36)) fxSolenoidClack(0.048);        // solenoid cam-lock re-engage click
      trig.hangarLastT = tw;

      // Barely-audible damped cable-draw friction during closing (t = 8.10..11.22 s, ZERO tonal hum!)
      const winchOn = smooth(8.10, 8.35, tw) * (1 - smooth(11.08, 11.24, tw));
      to(nodes.winchBus.gain, 0.010 * winchOn, 0.10);
      to(nodes.winchBp.frequency, 480 + 90 * smooth(8.10, 10.0, tw), 0.16);
    } else {
      to(nodes.winchBus.gain, 0.0, 0.08);
      trig.hangarPass = null;
      trig.hangarLastT = -1;
    }

    // 5. Flying `louver_interceptor` (both scripted 13.0 s launch AND live 6-DOF guided flight + Doppler + banking!)
    const li = s.actors?.find((a) => a.id === 'louver_interceptor' && !a.held);
    if (li && li.guidedPose) {
      const gp = li.guidedPose;
      if (gp.mode === 'docking') {
        if (gp.dockStage === 'fold' && trig.intPass !== 'dock_fold') {
          trig.intPass = 'dock_fold';
          fxWingUnfold();
        } else if (gp.dockStage === 'latch' && trig.intPass !== 'dock_latch') {
          trig.intPass = 'dock_latch';
          fxRailRelease();
        }
      } else {
        trig.intPass = 'guided';
      }
      const p = gp.pos || [-1.95, -0.33, 11.76];
      const v = gp.vel || [0, 0, 0];
      const dist3 = Math.max(7.5, Math.hypot(p[0], p[1], p[2]));
      const distAtt = Math.pow(11.6 / dist3, 1.22);
      const thrust = clamp(gp.thrust01 ?? 0.62, 0.0, 1.38);
      const vRad = (p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / dist3;
      const doppler = clamp(1.0 - (vRad / 340.0) * 2.2, 0.92, 1.09);
      const roofOcc = gp.mode === 'exiting' ? (1.0 - 0.88 * smooth(24.0, 36.0, p[2])) : 1.0;
      const envG = clamp(gp.env ?? 1.0, 0, 1);

      const airLp = (2750 * Math.pow(11.6 / Math.max(11.6, dist3), 0.72)) * (0.38 + 0.62 * roofOcc);
      to(nodes.droneDistLp.frequency, clamp(airLp, 620, 3100), 0.08);
      const baseGain = thrust * distAtt * roofOcc * envG * 0.165;
      to(nodes.droneDryG.gain, baseGain, 0.05);
      to(nodes.droneWetG.gain, baseGain * (0.32 + 0.48 * clamp(1 - distAtt * 0.8, 0, 1)), 0.08);
      to(nodes.jetF1.frequency, (540 + 225 * thrust) * doppler, 0.06);
      to(nodes.jetF2.frequency, (1320 + 380 * thrust) * doppler, 0.06);
      to(nodes.plenF.frequency, (220 + 52 * thrust) * doppler, 0.06);
      trig.intLastT = 99;
    } else if (li) {
      const ti = li.u * (li.duration || 13.0);
      const pKey = `${li.passId}:${li.start.toFixed(2)}`;
      if (trig.intPass !== pKey || ti < trig.intLastT - 0.5) {
        trig.intPass = pKey;
        trig.intLastT = -1;
      }
      const crossed = (tMark) => trig.intLastT < tMark && ti >= tMark;
      if (crossed(0.96)) fxRailRelease();                // electromagnetic rail kick-out
      if (crossed(1.10)) fxWingUnfold();                 // 0.26 s mid-air spherical-shoulder unfold + lock snap
      trig.intLastT = ti;

      // Analytical kinematics matching baked `event_interceptor_mount.py`:
      //   - t < 1.38 s: free-fall & unfold (silent!)
      //   - 1.38..1.90 s: 3.9g Coanda catch surge!
      //   - 1.90..5.76 s: glide -> calm rock-steady hover (Z ≈ 11.8 m) -> in-place yaw pivot
      //   - 5.76..13.0 s: accelerating climb over roof (Z: 11.8 -> 45 m, dips behind terracotta ridge at t ≈ 11.1 s!)
      // Immediate, unmistakable Coanda airflow onset right as thrust catches below the hangar (t = 1.38 s),
      // settling into a poised subtle hover whisper, then smoothly fading away as it climbs over & behind the roof!
      const engOn = smooth(1.32, 1.46, ti);
      const catchSurge = Math.exp(-Math.pow((ti - 1.54) / 0.28, 2)) * 0.72;
      const climbPush = smooth(5.75, 6.75, ti) * 0.22;
      const thrust = engOn * (0.58 + catchSurge + climbPush);

      // Exact physical distance Z(t) in metres & roof-ridge diffraction occlusion (t >= 10.8 s)
      const zDist = ti < 5.76 ? 11.6 : 11.6 + Math.pow((ti - 5.76) / 7.24, 1.55) * 33.4;
      const distAtt = Math.pow(11.6 / Math.max(11.6, zDist), 1.25);
      const roofOcc = 1.0 - 0.92 * smooth(10.75, 11.75, ti);
      const exitFade = 1.0 - smooth(12.0, 12.90, ti);

      // Gentle air HF absorption + roof diffraction cutoff (consistent timbre, softly receding into distance!)
      const airLp = (2650 * Math.pow(11.6 / Math.max(11.6, zDist), 0.75)) * (0.35 + 0.65 * roofOcc);
      to(nodes.droneDistLp.frequency, clamp(airLp, 620, 2900), 0.10);

      // Calibrated level: clearly present right from launch catch (t = 1.38 s), subtle & poised in hover,
      // monotonically fading out as it climbs over the roof!
      const baseGain = thrust * distAtt * roofOcc * exitFade * 0.155;
      to(nodes.droneDryG.gain, baseGain, 0.05);
      to(nodes.droneWetG.gain, baseGain * (0.35 + 0.45 * (1 - distAtt)), 0.08);

      // Subtle thrust-linked airflow coloration & gentle receding Doppler (-2.2%)
      const dopplerDrone = 1.0 - 0.022 * smooth(5.8, 10.5, ti);
      to(nodes.jetF1.frequency, (540 + 210 * thrust) * dopplerDrone, 0.08);
      to(nodes.jetF2.frequency, (1320 + 360 * thrust) * dopplerDrone, 0.08);
      to(nodes.plenF.frequency, (220 + 48 * thrust) * dopplerDrone, 0.08);
    } else {
      to(nodes.droneDryG.gain, 0.0, 0.12);
      to(nodes.droneWetG.gain, 0.0, 0.12);
      trig.intPass = null;
      trig.intLastT = -1;
    }
  }

  function fxCarrierCurbThump(intensity = 0.7, distM = 12, pan = 0) {
    if (!nodes || !running || userMuted) return;
    const { ctx, dryBus, canyonBus, brownBuf } = nodes;
    const now = ctx.currentTime;
    const att = clamp(10.5 / Math.max(8.0, distM), 0.18, 1.0) * clamp(intensity, 0.25, 1.25);
    const outG = ctx.createGain();
    outG.gain.value = 1.0;
    if (typeof ctx.createStereoPanner === 'function') {
      const sp = ctx.createStereoPanner();
      sp.pan.value = clamp(pan, -0.65, 0.65);
      outG.connect(sp);
      sp.connect(dryBus);
      sp.connect(canyonBus);
    } else {
      outG.connect(dryBus);
      outG.connect(canyonBus);
    }
    // Weighty vulcanized tire-on-concrete curb thump (78 -> 42 Hz pitch drop)
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(78 + 14 * intensity, now);
    osc.frequency.exponentialRampToValueAtTime(41, now + 0.115);
    const g1 = ctx.createGain();
    g1.gain.setValueAtTime(0.0001, now);
    g1.gain.linearRampToValueAtTime(0.24 * att, now + 0.006);
    g1.gain.exponentialRampToValueAtTime(0.0001, now + 0.165);
    osc.connect(g1).connect(outG);
    osc.start(now);
    osc.stop(now + 0.18);

    // Muffled hollow rubber knock + damped hydraulic coil-over exhale
    const src = ctx.createBufferSource();
    src.buffer = brownBuf;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(240, now);
    bp.frequency.exponentialRampToValueAtTime(145, now + 0.14);
    bp.Q.value = 1.3;
    const g2 = ctx.createGain();
    g2.gain.setValueAtTime(0.0001, now);
    g2.gain.linearRampToValueAtTime(0.16 * att, now + 0.008);
    g2.gain.exponentialRampToValueAtTime(0.0001, now + 0.17);
    src.connect(bp).connect(g2).connect(outG);
    src.start(now, Math.random() * 2.0, 0.20);
  }

  function fxCarrierPuddleSplash(intensity = 0.7, distM = 12, pan = 0) {
    if (!nodes || !running || userMuted) return;
    const { ctx, dryBus, canyonBus, pinkBuf } = nodes;
    const now = ctx.currentTime;
    const att = clamp(10.5 / Math.max(8.0, distM), 0.18, 1.0) * clamp(intensity, 0.25, 1.25);
    const outG = ctx.createGain();
    outG.gain.value = 1.0;
    if (typeof ctx.createStereoPanner === 'function') {
      const sp = ctx.createStereoPanner();
      sp.pan.value = clamp(pan, -0.65, 0.65);
      outG.connect(sp);
      sp.connect(dryBus);
      sp.connect(canyonBus);
    } else {
      outG.connect(dryBus);
      outG.connect(canyonBus);
    }
    const src = ctx.createBufferSource();
    src.buffer = pinkBuf;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1950 + 450 * intensity, now);
    bp.frequency.exponentialRampToValueAtTime(920, now + 0.26);
    bp.Q.value = 0.65;
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(0.18 * att, now + 0.018);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 0.30);
    src.connect(bp).connect(env).connect(outG);
    src.start(now, Math.random() * 3.0, 0.34);
  }

  function updateCarrier(car, dt = 0.016) {
    if (!nodes || !nodes.carrierNodes || !running || userMuted) return;
    const cn = nodes.carrierNodes;
    const now = nodes.ctx.currentTime;
    const to = (param, val, tau = 0.06) => param.setTargetAtTime(val, now, tau);
    if (!car || !car.active) {
      to(cn.carDryG.gain, 0.0, 0.10);
      to(cn.carWetG.gain, 0.0, 0.10);
      to(cn.carMotG.gain, 0.0, 0.08);
      to(cn.carSrvG.gain, 0.0, 0.08);
      to(cn.carRollG.gain, 0.0, 0.08);
      to(cn.carWetHissG.gain, 0.0, 0.08);
      return;
    }

    const dtCl = clamp(dt || 0.016, 0.004, 0.08);
    const spd = Math.abs(car.speed || 0);
    const acc = Math.abs(car.accel || 0);
    const spd01 = clamp(spd / 1.45, 0, 1.35);
    const acc01 = clamp(acc / 1.8, 0, 1.2);
    const distM = car.centerCam ? Math.hypot(car.centerCam[0], car.centerCam[1], car.centerCam[2]) : 11.5;
    const distAtt = clamp(Math.pow(10.5 / Math.max(8.5, distM), 1.15), 0.16, 1.0);
    const pan = car.centerUV ? clamp((car.centerUV[0] - 0.5) * 1.35, -0.65, 0.65) : 0;

    if (cn.carPanner) to(cn.carPanner.pan, pan, 0.07);
    const airLp = clamp(3600 * Math.pow(10.5 / Math.max(9.0, distM), 0.72), 1150, 3800);
    to(cn.carDistLp.frequency, airLp, 0.08);
    to(cn.carDryG.gain, distAtt, 0.06);
    to(cn.carWetG.gain, distAtt * (0.28 + 0.36 * (1 - distAtt)), 0.08);

    // 1. Brushless hub motor + inverter harmonics
    const fBase = 98 + spd01 * 142 + acc01 * 24;
    to(cn.carMot1.frequency, fBase, 0.05);
    to(cn.carMot2.frequency, fBase * 3.0, 0.05);
    to(cn.carInv.frequency, 740 + spd01 * 980 + acc01 * 180, 0.05);
    to(cn.carMotLp.frequency, 360 + spd01 * 920 + acc01 * 340, 0.06);
    const motEnv = smooth(0.025, 0.18, spd) * (0.048 + 0.042 * spd01 + 0.028 * acc01);
    to(cn.carMotG.gain, motEnv, 0.05);

    // 2. 4WS steering actuator servo whirr
    const sF = car.steerFront || 0;
    const sR = car.steerRear || 0;
    const steerRate = (Math.abs(sF - trig.carPrevSteerF) + Math.abs(sR - trig.carPrevSteerR)) / dtCl;
    trig.carPrevSteerF = sF;
    trig.carPrevSteerR = sR;
    const srv01 = clamp((steerRate - 0.12) / 1.85, 0, 1);
    to(cn.carSrv1.frequency, 460 + srv01 * 210, 0.04);
    to(cn.carSrv2.frequency, 1380 + srv01 * 560, 0.04);
    to(cn.carSrvBp.frequency, 780 + srv01 * 480, 0.04);
    to(cn.carSrvG.gain, srv01 * 0.052, 0.04);

    // 3. Vulcanized rubber tire roll & wet-tread water shear hiss
    const maxWet = car.wheelWet ? Math.max(0, car.wheelWet[0] || 0, car.wheelWet[1] || 0, car.wheelWet[2] || 0, car.wheelWet[3] || 0) : 0;
    to(cn.carRollF.frequency, 220 + spd01 * 230, 0.06);
    to(cn.carRollG.gain, smooth(0.03, 0.22, spd) * (0.045 + 0.055 * spd01), 0.06);
    to(cn.carWetF.frequency, 1550 + spd01 * 1450, 0.06);
    to(cn.carWetHissG.gain, smooth(0.04, 0.25, spd) * maxWet * (0.055 + 0.065 * spd01), 0.06);

    // 4. Curb-climb / drop-off per-wheel suspension thump detector
    const wz = car.wheelZ || [0, 0, 0, 0];
    let maxDz = 0;
    for (let i = 0; i < 4; i++) {
      const dz = Math.abs((wz[i] || 0) - (trig.carPrevWheelZ[i] || 0));
      if (dz > maxDz) maxDz = dz;
      trig.carPrevWheelZ[i] = wz[i] || 0;
    }
    if (maxDz > 0.036 && (now - trig.carLastThumpT) > 0.19 && spd > 0.08) {
      trig.carLastThumpT = now;
      fxCarrierCurbThump(clamp(maxDz / 0.075, 0.35, 1.15), distM, pan);
    }

    // 5. Puddle splash transient detector (fires cleanly when new wheel-splash ripples spawn!)
    const rips = car.puddleRipples;
    if (rips && rips.length > 0) {
      const newest = rips[rips.length - 1];
      if (newest && newest.bornT > trig.carLastSplashBorn + 0.001 && (now - trig.carLastSplashT) > 0.22) {
        trig.carLastSplashBorn = newest.bornT;
        trig.carLastSplashT = now;
        fxCarrierPuddleSplash(clamp(0.45 + spd01 * 0.65, 0.35, 1.1), distM, pan);
      }
    }
  }

  function playCarrierHonk(distM = 12) {
    if (!ac || !running || userMuted) return;
    const now = ac.currentTime;
    const att = clamp(10.0 / Math.max(8.0, distM), 0.16, 1.0);
    const lpHz = clamp(3200 * Math.pow(10.0 / Math.max(10.0, distM), 0.55), 1100, 3200);
    // Friendly futuristic urban AGV dual-tone double-chirp (C5 + E5 warm harmonic)
    const pulses = [
      { t0: now + 0.005, dur: 0.095, gain: 0.18 * att },
      { t0: now + 0.155, dur: 0.145, gain: 0.21 * att },
    ];
    for (const p of pulses) {
      const filt = ac.createBiquadFilter();
      filt.type = 'lowpass';
      filt.frequency.setValueAtTime(lpHz, p.t0);
      const env = ac.createGain();
      env.gain.setValueAtTime(0.0001, p.t0);
      env.gain.exponentialRampToValueAtTime(p.gain, p.t0 + 0.012);
      env.gain.setValueAtTime(p.gain * 0.92, p.t0 + p.dur - 0.025);
      env.gain.exponentialRampToValueAtTime(0.0001, p.t0 + p.dur + 0.03);
      filt.connect(env);
      env.connect(nodes?.master || ac.destination);
      for (const [freq, type, w] of [[523.25, 'triangle', 0.62], [659.25, 'sine', 0.45], [1046.5, 'sine', 0.14]]) {
        const osc = ac.createOscillator();
        const og = ac.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, p.t0);
        og.gain.value = w;
        osc.connect(og);
        og.connect(filt);
        osc.start(p.t0);
        osc.stop(p.t0 + p.dur + 0.04);
      }
    }
  }

  return { arm, ensureOn, toggle, update, updateCarrier, setCarSampleUrl, playCarrierHonk, state: getState };
}
