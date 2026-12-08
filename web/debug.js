// The debug panel (?debug=1, or the d key), shared by every scene. It reflects the events declared in bundle.json["events"],
// offers paired sequences where a scene has them, and keeps each group of controls in a section that folds.
// Style: one flat sheet, sans for words and mono for numbers, hairline rules, no boxes; red marks what is running or held.
const CSS = `
.dbg { --ink: rgba(255, 255, 255, .92); --ink2: rgba(255, 255, 255, .58); --ink3: rgba(255, 255, 255, .34); --rule: rgba(255, 255, 255, .09); --hot: #e5484d;
  --sans: "Funktional Grotesk", -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif; --mono: "Geist Mono", ui-monospace, "SF Mono", Menlo, monospace;
  position: fixed; top: 18px; right: 14px; width: 312px; max-width: calc(100vw - 28px); max-height: calc(100vh - 64px); overflow: hidden auto; scrollbar-width: none;
  box-sizing: border-box; padding: 2px 16px 10px; background: rgba(13, 14, 18, .8); box-shadow: 0 0 0 1px rgba(255, 255, 255, .06);
  backdrop-filter: blur(18px) saturate(1.3); -webkit-backdrop-filter: blur(18px) saturate(1.3);
  color: var(--ink2); font: 400 12px/18px var(--sans); -webkit-font-smoothing: antialiased; z-index: 4; }
.dbg::-webkit-scrollbar { display: none; }
.dbg details + details, .dbg .hint { border-top: 1px solid var(--rule); }
.dbg summary { list-style: none; display: flex; align-items: center; justify-content: space-between; padding: 10px 0; font-weight: 500; color: var(--ink2); cursor: pointer; user-select: none; }
.dbg summary::-webkit-details-marker { display: none; }
.dbg summary:hover, .dbg details[open] > summary { color: var(--ink); }
.dbg summary::after { content: ""; width: 4px; height: 4px; margin-right: 2px; border-right: 1px solid currentColor; border-bottom: 1px solid currentColor; transform: rotate(-45deg); opacity: .5; }
.dbg details[open] > summary::after { transform: rotate(45deg); margin-top: -3px; }
.dbg details[open] > summary { padding-bottom: 6px; }
.dbg-sec { padding-bottom: 12px; }
.dbg kbd, .dbg output, .dbg dd, .dbg [data-fps] { font: 400 11px/18px var(--mono); font-variant-numeric: tabular-nums; }
.dbg kbd { color: var(--ink3); }
.dbg button { all: unset; box-sizing: border-box; cursor: pointer; }
.dbg button:focus-visible, .dbg input:focus-visible { outline: 1px solid var(--ink); outline-offset: 2px; }

.dbg .ev-sub { margin-top: 8px; color: var(--ink3); }
.dbg .ev-sub:first-child { margin-top: 0; }
.dbg .ev-btn { position: relative; display: flex; align-items: baseline; gap: 8px; width: 100%; padding: 3px 0 4px; font-weight: 500; color: var(--ink2); }
.dbg .ev-btn:hover, .dbg .ev-btn.run { color: var(--ink); }
.dbg .ev-btn .lbl { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbg .ev-btn small { font: inherit; font-weight: 400; color: var(--ink3); }
.dbg .ev-btn.blocked { color: var(--ink3); }
.dbg .ev-btn.blocked small { color: var(--hot); opacity: .9; }
.dbg .aunt-note { margin: 2px 0 4px; font: 400 11px/15px var(--sans); color: rgba(255, 172, 176, .88); }
.dbg .ev-btn i.bar { position: absolute; left: 0; bottom: 0; height: 1px; background: var(--hot); width: 0; }

.dbg .opts { display: flex; gap: 20px; margin-top: 8px; }
.dbg label { display: flex; align-items: center; gap: 8px; white-space: nowrap; cursor: pointer; }
.dbg label:hover { color: var(--ink); }
.dbg label kbd { margin-left: auto; }
.dbg input[type=checkbox] { appearance: none; -webkit-appearance: none; flex: none; width: 10px; height: 10px; margin: 0; border-radius: 50%; box-shadow: inset 0 0 0 1px var(--ink3); cursor: pointer; }
.dbg input[type=checkbox]:checked { background: var(--ink); box-shadow: none; }

.dbg .row { display: grid; grid-template-columns: 96px minmax(0, 1fr) 34px 30px; gap: 10px; align-items: center; height: 24px; }
.dbg .row span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbg .row output { text-align: right; color: var(--ink); }
.dbg .row.idle output { color: var(--ink3); }
.dbg .row button { text-align: right; font-weight: 500; color: var(--ink); }
.dbg .row button.on { color: var(--ink3); cursor: default; }
.dbg .row.held span { color: var(--ink); }
.dbg input[type=range] { appearance: none; -webkit-appearance: none; width: 100%; height: 14px; margin: 0; background: transparent; cursor: pointer; --p: 0%; --fill: var(--ink2); }
.dbg .row.held input[type=range] { --fill: var(--hot); }
.dbg input[type=range]::-webkit-slider-runnable-track { height: 2px; border-radius: 1px; background: linear-gradient(to right, var(--fill) var(--p), rgba(255, 255, 255, .14) var(--p)); }
.dbg input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 10px; height: 10px; margin-top: -4px; border-radius: 50%; background: #fff; }
.dbg input[type=range]::-moz-range-track { height: 2px; border-radius: 1px; background: linear-gradient(to right, var(--fill) var(--p), rgba(255, 255, 255, .14) var(--p)); }
.dbg input[type=range]::-moz-range-thumb { width: 10px; height: 10px; border: 0; border-radius: 50%; background: #fff; }

.dbg .tg { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 20px; }
.dbg dl { display: grid; grid-template-columns: 96px minmax(0, 1fr); gap: 2px 10px; margin: 10px 0 0; }
.dbg dt { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbg dd { margin: 0; color: var(--ink); overflow-wrap: anywhere; }
.dbg dd small { font: inherit; color: var(--ink3); }

.dbg .rt-pills { display: flex; flex-wrap: wrap; gap: 2px 14px; margin: 6px 0; }
.dbg .rt-pills button { font-weight: 500; color: var(--ink3); padding: 1px 0; }
.dbg .rt-pills button:hover { color: var(--ink2); }
.dbg .rt-pills button.on { color: var(--ink); border-bottom: 1px solid var(--hot); }
.dbg .rt-swatches { display: flex; align-items: center; gap: 10px; margin: 8px 0; }
.dbg .rt-sw { width: 10px; height: 10px; border-radius: 50%; }
.dbg input[type=color] { appearance: none; -webkit-appearance: none; width: 22px; height: 10px; padding: 0; border: 0; background: transparent; cursor: pointer; margin-left: auto; }
.dbg input[type=color]::-webkit-color-swatch-wrapper { padding: 0; }
.dbg input[type=color]::-webkit-color-swatch { border: 0; }
.dbg .rt-tip { margin-top: 6px; color: var(--ink3); }
.dbg .hint { display: flex; justify-content: space-between; padding-top: 10px; color: var(--ink3); }
.dbg .hint kbd { color: var(--ink2); }
.dbg:not(.admin) [data-admin] { display: none !important; }
body.bare .dbg { display: none; }`;

export function create({ view, events, shown, sound, renderer, hasAlley = false, hasNeon = false, rtLight = null, defaults, debugApi = null, isAdmin = false, guidedInterceptor = null, guidedCarrier = null }) {
  const style = document.createElement('style'); style.textContent = CSS; document.head.append(style);
  const el = document.createElement('div'); el.className = 'dbg' + (isAdmin ? ' admin' : ''); document.body.append(el);

  const specs = debugApi?.specs?.length ? debugApi.specs : events.list();
  const nonLoop = specs.filter((s) => !s.loop);
  const scrubEvents = specs.filter((s) => s.kind === 'light_atlas' || (s.kind === 'actor' && !s.loop));
  const hotkeys = Object.fromEntries(specs.filter((s) => s.hotkey).map((s) => [String(s.hotkey), s.id]));

  // Alt paired sequence (admin-only): alley_courier already couples alley_garage_parka@3.84s natively,
  // so we only expose the Comic 4 alternate opener as an admin sequence (eliminates duplicate UI!)
  const hasCourier = specs.some((s) => s.id === 'alley_courier');
  const hasGarageParka = specs.some((s) => s.id === 'alley_garage_parka');
  const hasGarageComic = specs.some((s) => s.id === 'alley_garage');
  const pairedSequences = [];
  if (hasCourier && hasGarageComic) {
    pairedSequences.push({
      seqId: 'seq_delivery_comic4',
      label: 'Delivery & alternate garage sequence',
      tag: 'ALT',
      isAlt: true,
      steps: [{ id: 'alley_courier', offset: 0.0 }, { id: 'alley_garage', offset: 3.84 }],
    });
  }

  // Group single-shot events cleanly: Actors & Lights vs Electrical / Ambient
  // Omit directional entity clips (`s.entity === 'aunt'`) and internal reactive cross-fade clips (`reactive` tag)
  // from generic action buttons so there is strictly ONE unambiguous world-state crossing button!
  const hasAuntWorldState = specs.some((s) => s.entity === 'aunt');
  const primaryEvs = nonLoop.filter((s) =>
    (s.kind === 'actor' || s.kind === 'light_atlas')
    && !(hasAuntWorldState && s.entity === 'aunt')
    && !s.tags?.includes('reactive'),
  );
  const envEvs = nonLoop.filter((s) => s.kind !== 'actor' && s.kind !== 'light_atlas');

  const shortTag = (s) => {
    if (s.tags?.includes('alt')) return 'ALT';
    if (s.kind === 'actor') return '3D';
    if (s.kind === 'light_atlas') return 'LIGHT';
    return 'FX';
  };
  const cleanLabel = (s) => {
        return s.label;
  };

  const baseHolds = [
    { key: 'wall', label: hasAlley ? 'Interior' : 'Lantern', lo: 0, hi: 1.2, step: 0.005, isEvent: false },
    { key: 'far', label: hasAlley ? 'Sign' : 'Far lamps', lo: 0, hi: 1.2, step: 0.005, isEvent: false },
    ...(hasAlley ? [{ key: 'alley', label: 'Alley bulb', lo: 0, hi: 1.2, step: 0.005, isEvent: false }] : []),
    { key: 'wind', label: 'Wind', lo: 0, hi: 1, step: 0.005, isEvent: false },
    { key: 'fog', label: 'Fog / haze', lo: 0, hi: 2.0, step: 0.02, isEvent: false },
    ...scrubEvents.map((s) => ({ key: s.id, label: cleanLabel(s), lo: 0, hi: 1, step: 0.005, isEvent: true })),
    ...(defaults.snow > 0 ? [{ key: 'snow', label: 'Snowfall', lo: 0, hi: 0.8, step: 0.005, isEvent: false }] : []),
  ];

  const camDials = [
    { key: 'mtfBlur', label: 'Optical MTF', lo: 0, hi: 1.5, step: 0.02, digits: 2 },
    { key: 'glare', label: 'Veiling glare', lo: 0, hi: 2.0, step: 0.05, digits: 2 },
    { key: 'tempNoise', label: 'Temporal NR', lo: 0, hi: 0.80, step: 0.02, digits: 2 },
    { key: 'autoExp', label: 'Auto-exposure', lo: 0, hi: 1.0, step: 0.05, digits: 2 },
    { key: 'mountShake', label: 'Mount shudder', lo: 0, hi: 1.5, step: 0.05, digits: 2 },
    { key: 'camfps', label: 'Capture fps', lo: 0, hi: 30, step: 1, digits: 0 },
    { key: 'iso', label: 'ISO', lo: 0, hi: 4.0, step: 0.05, digits: 2 },
    { key: 'chroma', label: 'Shadow chroma', lo: 0, hi: 2.5, step: 0.05, digits: 2 },
    { key: 'rowNoise', label: 'Row banding', lo: 0, hi: 2.5, step: 0.05, digits: 2 },
    { key: 'pedestal', label: 'Black lift', lo: 0, hi: 3.0, step: 0.05, digits: 2 },
    { key: 'sharp', label: 'Sharpening', lo: 0, hi: 1.5, step: 0.05, digits: 2 },
    { key: 'sat', label: 'Saturation', lo: 0.4, hi: 1.3, step: 0.02, digits: 2 },
    { key: 'comp', label: 'Compression', lo: 0, hi: 1.0, step: 0.02, digits: 2 },
  ];

  const rtDials = [
    { key: 'intensity', label: 'Intensity', lo: 0, hi: 90, step: 1, digits: 0 },
    { key: 'giGain', label: 'Bounce light', lo: 0, hi: 3.0, step: 0.05, digits: 2 },
    { key: 'radius', label: 'Softness', lo: 0.04, hi: 0.55, step: 0.01, digits: 2 },
    { key: 'standoff', label: 'Distance, m', lo: 0.25, hi: 4.5, step: 0.05, digits: 2 },
    { key: 'coneDeg', label: 'Spot cone', lo: 12, hi: 78, step: 1, digits: 0 },
    { key: 'haze', label: 'Light in haze', lo: 0, hi: 2.0, step: 0.05, digits: 2 },
  ];
  const rtSwatches = [
    { name: 'Tungsten 2800K', hex: '#ffb86c', rgb: [1.0, 0.72, 0.42] },
    { name: 'Sodium 2100K', hex: '#ff9e3d', rgb: [1.0, 0.62, 0.24] },
    { name: 'Cool LED 6200K', hex: '#c7e5ff', rgb: [0.78, 0.90, 1.0] },
    { name: 'Crimson Neon', hex: '#ff1f3d', rgb: [1.0, 0.12, 0.24] },
    { name: 'Cyan Rim', hex: '#6bdcff', rgb: [0.42, 0.86, 1.0] },
    { name: 'Emerald', hex: '#38f582', rgb: [0.22, 0.96, 0.51] },
  ];

  const renderEvBtn = (s) => {
    const isAlt = s.tags?.includes('alt') || s.tags?.includes('baseline');
    const isAdminOnly = isAlt;
    const subTag = isAlt
      ? '<small>alternative</small>'
      : (s.id === 'alley_courier' ? '<small>+ door</small>' : '');
    return `<button type="button" class="ev-btn${isAlt ? ' alt' : ''}" data-ev="${s.id}"${isAdminOnly ? ' data-admin' : ''}>
      <span class="lbl">${cleanLabel(s)}</span>${subTag}${s.hotkey ? `<kbd>${s.hotkey}</kbd>` : ''}
      <i class="bar"></i>
    </button>`;
  };

  const allSeqAdmin = pairedSequences.every((sq) => sq.isAlt);
  const seqHtml = pairedSequences.length ? `
    <div class="ev-sub"${allSeqAdmin ? ' data-admin' : ''}>Sequences</div>
    <div class="ev-list"${allSeqAdmin ? ' data-admin' : ''}>${pairedSequences.map((sq) => `
      <button type="button" class="ev-btn${sq.isAlt ? ' alt' : ''}" data-seq="${sq.seqId}"${sq.isAlt ? ' data-admin' : ''}>
        <span class="lbl">${sq.label}</span>${sq.isAlt ? '<small>alternative</small>' : ''}
        <i class="bar"></i>
      </button>`).join('')}
    </div>` : '';

  const rtHtml = rtLight ? `
    <details>
      <summary>Ray-traced light</summary>
      <div class="dbg-sec">
        <div class="opts" style="margin-top:0">
          <label><input type="checkbox" data-rt="enabled"> Active</label>
          <label><input type="checkbox" data-rt="showGizmo"> Orb</label>
          <label><input type="checkbox" data-rt="orbit"> Orbit</label>
        </div>
        <div class="rt-pills">
          <button type="button" data-rtpreset="torch">Torch</button>
          <button type="button" data-rtpreset="alley">Alley</button>
          <button type="button" data-rtpreset="awning">Awning</button>
          <button type="button" data-rtpreset="crimson">Crimson</button>
          <button type="button" data-rtpreset="puddle">Puddle</button>
          <button type="button" data-rtact="blackout">Blackout</button>
        </div>
        <div class="rt-pills">
          <button type="button" data-rttype="0">Point</button>
          <button type="button" data-rttype="1">Spot</button>
          <button type="button" data-rtmode="0">Full RT</button>
          <button type="button" data-rtmode="1">Direct</button>
          <button type="button" data-rtmode="2">GI only</button>
        </div>
        <div class="rt-swatches">
          ${rtSwatches.map((sw, i) => `<button type="button" class="rt-sw" data-rtsw="${i}" style="background:${sw.hex}" aria-label="${sw.name}"></button>`).join('')}
          <input type="color" data-rtcol value="#ffb86c" aria-label="Custom light color">
        </div>
        ${rtDials.map((d) =>
          `<div class="row" data-rtrow="${d.key}"><span>${d.label}</span><input type="range" data-rtdial="${d.key}" min="${d.lo}" max="${d.hi}" step="${d.step}" aria-label="${d.label}"><output data-rtout="${d.key}"></output><span>${d.key === 'coneDeg' ? '°' : ''}</span></div>`).join('')}
        <div class="rt-tip">Drag orb · Shift/Right-drag to aim · Scroll depth</div>
      </div>
    </details>` : '';

  const neonEventsHtml = hasNeon ? `
    <div class="ev-sub">Neon sign</div>
    <div class="rt-pills" style="margin:3px 0 6px">
      <button type="button" data-neon="auto">Auto</button>
      <button type="button" data-neon="on">On</button>
      <button type="button" data-neon="flicker">Flicker</button>
      <button type="button" data-neon="buzz">Buzz</button>
      <button type="button" data-neon="off">Off</button>
    </div>` : '';

  const auntStateHtml = hasAuntWorldState ? `
    <div class="ev-sub">Street crossing</div>
    <div class="ev-list">
      <button type="button" class="ev-btn" data-entity-next="aunt">
        <span class="lbl" data-aunt-lbl>Pedestrian crossing</span>
        <small data-aunt-loc>WEST BLOCK</small>
        <i class="bar"></i>
      </button>
      <div class="aunt-note" data-aunt-note hidden></div>
    </div>` : '';

  const guidedCarrierHtml = guidedCarrier ? `
    <button type="button" class="ev-btn" data-guided-car>
      <span class="lbl">Guided carrier</span>
      <small data-gcar-st>click</small>
      <i class="bar"></i>
    </button>
    <button type="button" class="ev-btn" data-honk-car>
      <span class="lbl">Carrier honk</span>
      <small data-hcar-st>H</small>
      <i class="bar"></i>
    </button>` : '';

  const guidedHtml = (guidedInterceptor ? `
    <button type="button" class="ev-btn" data-guided-int>
      <span class="lbl">Guided interceptor</span>
      <small data-guided-st>click</small>
      <i class="bar"></i>
    </button>
    <button type="button" class="ev-btn" data-rtb-int>
      <span class="lbl">Return to hangar</span>
      <small data-rtb-st>docked</small>
      <i class="bar"></i>
    </button>` : '') + guidedCarrierHtml;

  el.innerHTML = `
      <details open>
        <summary>Events</summary>
        <div class="dbg-sec">
          ${auntStateHtml}
          ${seqHtml}
          ${(primaryEvs.length || guidedHtml) ? `<div class="ev-sub">Actions &amp; vehicles</div><div class="ev-list">${guidedHtml}${primaryEvs.map(renderEvBtn).join('')}</div>` : ''}
          ${neonEventsHtml}
          ${envEvs.length ? `<div class="ev-sub">Electrical and ambient</div><div class="ev-list">${envEvs.map(renderEvBtn).join('')}</div>` : ''}
          <div class="opts" data-admin>
            <label><input type="checkbox" data-opt="quiet"> Only what I fire</label>
            <label><input type="checkbox" data-opt="loop"> Repeat last</label>
          </div>
        </div>
      </details>

      <details>
        <summary>Levels</summary>
        <div class="dbg-sec">
          ${baseHolds.map((h) =>
            `<div class="row" data-row="${h.key}"${h.isEvent ? ' data-admin' : ''}><span>${h.label}</span><input type="range" data-hold="${h.key}" data-isev="${h.isEvent ? '1' : '0'}" min="${h.lo}" max="${h.hi}" step="${h.step ?? 0.005}" aria-label="${h.label}"><output data-out="${h.key}"></output><button type="button" data-auto="${h.key}" data-isev="${h.isEvent ? '1' : '0'}">auto</button></div>`).join('')}
        </div>
      </details>

      <details>
        <summary>Camera &amp; sensor</summary>
        <div class="dbg-sec">
          <div class="rt-pills" style="margin-top:0">
            <button type="button" data-ipmode="1">IP Camera (CAM)</button>
            <button type="button" data-ipmode="0">Clean 60 fps (HD)</button>
          </div>
          ${camDials.map((d) =>
            `<div class="row" data-row="${d.key}"${(d.key === 'mtfBlur' || d.key === 'tempNoise') ? ' data-admin' : ''}><span>${d.label}</span><input type="range" data-cam="${d.key}" min="${d.lo}" max="${d.hi}" step="${d.step}" aria-label="${d.label}"><output data-out="${d.key}"></output><button type="button" data-camrst="${d.key}">auto</button></div>`).join('')}
        </div>
      </details>

      ${rtHtml}

      <details data-admin>
        <summary>Layers &amp; status</summary>
        <div class="dbg-sec">
          <div class="tg">
            <label><input type="checkbox" data-layer="fog"> Fog <kbd>f</kbd></label>
            <label><input type="checkbox" data-layer="snow"> Snow <kbd>s</kbd></label>
            <label><input type="checkbox" data-layer="noise"> Sensor noise <kbd>n</kbd></label>
            <label><input type="checkbox" data-layer="split"> Split plate <kbd>c</kbd></label>
            <label><input type="checkbox" data-layer="freeze"> Freeze</label>
          </div>
          <dl data-now></dl>
        </div>
      </details>

      <div class="hint"><span><kbd>d</kbd> controls · <kbd>h</kbd> HUD · <kbd>[</kbd><kbd>]</kbd> worlds</span><span data-fps></span></div>`;

  const q = (sel) => el.querySelector(sel), all = (sel) => [...el.querySelectorAll(sel)];
  let loop = false, last = null, nowHtml = '';
  const now = () => Date.now() / 1000;

  q('[data-opt=quiet]').checked = events.isQuiet();
  q('[data-close]')?.addEventListener('click', () => { el.hidden = true; });

  const fire = (id, opts = {}) => {
    const spec = specs.find((s) => s.id === id) || events.get(id);
    if (!spec) return;
    view.freeze = 0; view.at = null;
    if (spec.kind === 'channel') {
      if (spec.channel === 'wall') view.wall = null;
      else if (spec.channel === 'far') view.far = null;
      else if (spec.channel === 'alley') view.alley = null;
      else if (spec.channel === 'wind') view.wind = null;
    } else {
      events.hold(id, null);
    }
    if (debugApi?.fire) debugApi.fire(id, opts);
    else events.fire(id, { at: opts.at ?? now(), source: 'debug' });
    if (!opts.isSubstep) last = id;
    if (spec.audio === 'car_engine') sound();
  };

  const fireSeq = (seqId) => {
    const sq = pairedSequences.find((x) => x.seqId === seqId);
    if (!sq) return;
    const t0 = now();
    // Clear any competing garage door hold before launching the paired sequence
    if (hasGarageComic) events.hold('alley_garage', null);
    if (hasGarageParka) events.hold('alley_garage_parka', null);
    for (const st of sq.steps) {
      fire(st.id, { at: t0 + st.offset, isSubstep: st.offset > 0, skipCouples: true });
    }
    last = sq.steps[0].id;
  };

  all('[data-ev]').forEach((b) => b.addEventListener('click', () => fire(b.dataset.ev)));
  all('[data-seq]').forEach((b) => b.addEventListener('click', () => fireSeq(b.dataset.seq)));
  const guidedBtn = q('[data-guided-int]');
  if (guidedBtn && guidedInterceptor) {
    guidedBtn.addEventListener('click', () => {
      view.freeze = 0; view.at = null;
      guidedInterceptor.toggle();
    });
  }
  const rtbBtn = q('[data-rtb-int]');
  if (rtbBtn && guidedInterceptor) {
    rtbBtn.addEventListener('click', () => {
      view.freeze = 0; view.at = null;
      guidedInterceptor.returnToHangar?.();
    });
  }
  const gCarBtn = q('[data-guided-car]');
  if (gCarBtn && guidedCarrier) {
    gCarBtn.addEventListener('click', () => {
      view.freeze = 0; view.at = null;
      sound();
      guidedCarrier.toggle();
    });
  }
  const hCarBtn = q('[data-honk-car]');
  if (hCarBtn && guidedCarrier) {
    hCarBtn.addEventListener('click', () => {
      sound();
      guidedCarrier.honk();
    });
  }
  all('[data-entity-next]').forEach((b) => b.addEventListener('click', () => {
    const entId = b.dataset.entityNext;
    if (entId === 'aunt' && shown.auntPathBlock?.blocked) {
      const note = q('[data-aunt-note]');
      if (note) {
        note.hidden = false;
        note.textContent = `Staying indoors — ${shown.auntPathBlock.reason}. Fly it clear to let her cross.`;
      }
      return;
    }
    view.freeze = 0; view.at = null;
    if (debugApi?.fire) {
      debugApi.fire(`${entId}_next`, { entity: entId });
    } else {
      events.fireEntityNext?.(entId, { at: now(), source: 'debug' });
    }
  }));
  const reviewId = new URLSearchParams(location.search).get('review_event');
  if (reviewId && specs.some((s) => s.id === reviewId && s.kind === 'actor')) fire(reviewId);

  q('[data-opt=quiet]').addEventListener('change', (e) => {
    events.setQuiet(e.target.checked);
    debugApi?.setQuiet?.(e.target.checked);
  });
  q('[data-opt=loop]').addEventListener('change', (e) => { loop = e.target.checked; });
  all('[data-hold]').forEach((r) => r.addEventListener('input', () => {
    const k = r.dataset.hold, v = parseFloat(r.value);
    if (r.dataset.isev === '1') {
      if (debugApi?.hold) debugApi.hold(k, v);
      else events.hold(k, v);
    } else view[k] = v;
  }));
  all('[data-auto]').forEach((b) => b.addEventListener('click', () => {
    const k = b.dataset.auto;
    if (b.dataset.isev === '1') {
      if (debugApi?.hold) debugApi.hold(k, null);
      else events.hold(k, null);
    } else view[k] = (k === 'snow' || k === 'fog') ? defaults[k] : null;
  }));
  all('[data-ipmode]').forEach((b) => b.addEventListener('click', () => {
    const on = b.dataset.ipmode === '1';
    if (view.setIpStream) view.setIpStream(on);
    else view.ipStream = on;
  }));
  all('[data-cam]').forEach((r) => r.addEventListener('input', () => {
    view[r.dataset.cam] = parseFloat(r.value);
  }));
  all('[data-camrst]').forEach((b) => b.addEventListener('click', () => {
    const k = b.dataset.camrst;
    view[k] = view.ipStream ? defaults[k] : (k === 'mtfBlur' || k === 'glare' || k === 'tempNoise' || k === 'camfps' || k === 'autoExp' || k === 'mountShake' ? 0 : defaults[k]);
  }));
  all('[data-layer]').forEach((c) => c.addEventListener('change', () => {
    const k = c.dataset.layer;
    view[k] = k === 'split' ? (c.checked ? 0.5 : 0) : k === 'snow' ? (c.checked ? (view.snow || defaults.snow || 0.4) : 0) : k === 'fog' ? (c.checked ? (view.fog || defaults.fog || 1) : 0) : c.checked ? 1 : 0;
  }));
  if (rtLight) {
    const rgbToHex = (c) => '#' + c.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0')).join('');
    const hexToRgb = (h) => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];
    all('[data-rt]').forEach((c) => c.addEventListener('change', () => {
      rtLight[c.dataset.rt] = c.checked;
      if (c.dataset.rt === 'enabled' && c.checked) {
        if ((rtLight.intensity ?? 0) < 50) rtLight.intensity = 55;
        rtLight.showGizmo = true;
      }
    }));
    all('[data-rtpreset]').forEach((b) => b.addEventListener('click', () => { rtLight.applyPreset(b.dataset.rtpreset); }));
    all('[data-rttype]').forEach((b) => b.addEventListener('click', () => { rtLight.isSpot = b.dataset.rttype === '1'; rtLight.enabled = true; }));
    all('[data-rtmode]').forEach((b) => b.addEventListener('click', () => { rtLight.mode = parseInt(b.dataset.rtmode, 10); rtLight.enabled = true; }));
    all('[data-rtsw]').forEach((b) => b.addEventListener('click', () => { rtLight.color = [...rtSwatches[+b.dataset.rtsw].rgb]; rtLight.enabled = true; }));
    q('[data-rtcol]')?.addEventListener('input', (e) => { rtLight.color = hexToRgb(e.target.value); rtLight.enabled = true; });
    all('[data-rtdial]').forEach((r) => r.addEventListener('input', () => {
      const k = r.dataset.rtdial, v = parseFloat(r.value);
      if (k === 'standoff') {
        const delta = v - rtLight.standoff;
        const l = Math.hypot(rtLight.pos[0], rtLight.pos[1], rtLight.pos[2]) || 1;
        rtLight.pos[0] -= (rtLight.pos[0] / l) * delta;
        rtLight.pos[1] -= (rtLight.pos[1] / l) * delta;
        rtLight.pos[2] = Math.max(5.4, Math.min(22.0, rtLight.pos[2] - (rtLight.pos[2] / l) * delta));
        rtLight.syncDir();
      }
      rtLight[k] = v;
      rtLight.enabled = true;
    }));
    q('[data-rtact=blackout]')?.addEventListener('click', () => {
      const isDark = view.wall === 0 && view.far === 0 && (!hasAlley || view.alley === 0);
      if (isDark) { view.wall = null; view.far = null; if (hasAlley) view.alley = null; }
      else { view.wall = 0; view.far = 0; if (hasAlley) view.alley = 0; rtLight.enabled = true; }
    });
    rtLight._rgbToHex = rgbToHex;
  }
  if (hasNeon) {
    all('[data-neon]').forEach((b) => b.addEventListener('click', () => { view.neon = b.dataset.neon; }));
  }
  addEventListener('keydown', (e) => {
    if (el.hidden || e.target.tagName === 'INPUT') return;
    const id = hotkeys[e.key];
    if (id) fire(id);
  });

  const fmt = (v, n = 2) => (v == null ? '-' : v.toFixed(n));
  const inSec = (v) => (v == null ? '-' : `${Math.max(0, Math.round(v - shown.t))} s`);

  const tick = () => {
    if (!el.hidden && shown.s) {
      const s = shown.s, t = now();
      const fpsEl = q('[data-fps]');
      if (fpsEl) fpsEl.textContent = `${renderer} ${Math.round(shown.fps || 0)} fps`;
      const auntBtn = q('[data-entity-next=aunt]');
      if (auntBtn) {
        const ent = s.entities?.aunt || events.getEntities?.()?.aunt;
        const lbl = auntBtn.querySelector('[data-aunt-lbl]');
        const loc = auntBtn.querySelector('[data-aunt-loc]');
        const bar = auntBtn.querySelector('i.bar');
        const note = q('[data-aunt-note]');
        const activeAunt = s.active.find((a) => {
          const sp = specs.find((x) => x.id === a.id) || events.get(a.id);
          return sp?.entity === 'aunt';
        });
        const blkInfo = shown.auntPathBlock;
        if (activeAunt) {
          const dest = (ent?.transit_to || (activeAunt.id.includes('return') ? 'west' : 'east')).toUpperCase();
          const reactSt = shown.auntReaction;
          const isHasty = !!(reactSt && reactSt.active && reactSt.w > 0.05);
          if (lbl) lbl.textContent = isHasty ? `Aunt hurrying → ${dest} block` : `Aunt walking → ${dest} block`;
          if (loc) loc.textContent = isHasty ? 'HASTY DASH' : 'IN TRANSIT';
          const prog = isHasty ? Math.max(activeAunt.u, reactSt.uB ?? activeAunt.u) : activeAunt.u;
          if (bar) { bar.style.width = `${Math.min(1, prog) * 100}%`; bar.style.opacity = '1'; }
          auntBtn.classList.add('run');
          auntBtn.classList.remove('blocked');
          if (note) note.hidden = true;
        } else if (blkInfo?.blocked) {
          const blk = (ent?.block || 'west').toUpperCase();
          if (lbl) lbl.textContent = `Holding indoors (${blk} block)`;
          if (loc) loc.textContent = 'PATH BLOCKED';
          if (bar) { bar.style.width = '0'; bar.style.opacity = '0'; }
          auntBtn.classList.remove('run');
          auntBtn.classList.add('blocked');
          if (note) {
            note.hidden = false;
            note.textContent = `Staying indoors — ${blkInfo.reason}. Fly interceptor clear to let her cross.`;
          }
        } else {
          const blk = (ent?.block || 'west').toUpperCase();
          const nextDest = blk === 'WEST' ? 'East' : 'West';
          const trips = ent?.trips || 0;
          if (lbl) lbl.textContent = `Cross street → ${nextDest} block`;
          if (loc) loc.textContent = `${blk} BLOCK${trips ? ` · ${trips}x` : ''}`;
          if (bar) { bar.style.width = '0'; bar.style.opacity = '0'; }
          auntBtn.classList.remove('run', 'blocked');
          if (note) note.hidden = true;
        }
      }
      if (guidedBtn && guidedInterceptor) {
        const gs = guidedInterceptor.getState();
        const stEl = guidedBtn.querySelector('[data-guided-st]');
        const barG = guidedBtn.querySelector('i.bar');
        const on = !!(gs && gs.active && gs.mode !== 'docking');
        guidedBtn.classList.toggle('run', on);
        if (stEl) {
          stEl.textContent = !gs?.active ? 'click'
            : gs.mode === 'launching' ? 'launching'
            : gs.mode === 'docking' ? 'docking'
            : gs.mode === 'exiting' ? 'departing'
            : gs.inTransit ? 'flying' : 'hovering';
        }
        if (barG) {
          barG.style.width = on ? (gs.inTransit ? `${Math.round((gs.progress || 0) * 100)}%` : '100%') : '0';
          barG.style.opacity = on ? '1' : '0';
        }
        if (rtbBtn) {
          const rtbSt = rtbBtn.querySelector('[data-rtb-st]');
          const barR = rtbBtn.querySelector('i.bar');
          const isDock = gs?.mode === 'docking';
          const airborne = !!guidedInterceptor.isAirborne?.();
          rtbBtn.classList.toggle('run', isDock);
          rtbBtn.classList.toggle('blocked', !isDock && !airborne);
          if (rtbSt) {
            if (isDock) {
              rtbSt.textContent = gs.dockStage === 'approach' ? 'approaching'
                : (gs.dockStage === 'door_close' ? 'sealing' : 'stowing');
            } else {
              rtbSt.textContent = airborne ? 'recall' : 'docked';
            }
          }
          if (barR) {
            const dp = shown.dockProgress ?? 0;
            barR.style.width = isDock ? `${Math.round(dp * 100)}%` : '0';
            barR.style.opacity = isDock ? '1' : '0';
          }
        }
      }
      if (gCarBtn && guidedCarrier) {
        const ws = guidedCarrier.getWorldState();
        const stEl = gCarBtn.querySelector('[data-gcar-st]');
        const barC = gCarBtn.querySelector('i.bar');
        const on = ws.mode === 'guided';
        gCarBtn.classList.toggle('run', on);
        if (stEl) {
          stEl.textContent = !on ? 'click'
            : ws.deliverPhase !== 'none' ? 'delivering'
            : ws.nearGarage ? 'at garage'
            : Math.abs(ws.speed || 0) > 0.08 ? 'driving' : 'ready';
        }
        if (barC) {
          barC.style.width = on ? '100%' : '0';
          barC.style.opacity = on ? '1' : '0';
        }
        if (hCarBtn) {
          const hSt = hCarBtn.querySelector('[data-hcar-st]');
          hCarBtn.classList.toggle('blocked', !on);
          hCarBtn.classList.toggle('run', on && ws.honkFlash > 0.05);
          if (hSt) {
            hSt.textContent = !on ? 'H'
              : (ws.nearGarage && ws.garageState === 'closed' ? 'open door' : 'honk');
          }
        }
      }
      for (const b of all('[data-ev]')) {
        const u = events.cueProgress(b.dataset.ev, t);
        const live = u > 0.001 && u <= 1;
        const bar = b.querySelector('i.bar');
        bar.style.width = live ? `${u * 100}%` : '0';
        bar.style.opacity = live ? '1' : '0';
        b.classList.toggle('run', live);
      }
      for (const b of all('[data-seq]')) {
        const sq = pairedSequences.find((x) => x.seqId === b.dataset.seq);
        if (!sq) continue;
        const u0 = events.cueProgress(sq.steps[0].id, t);
        const u1 = events.cueProgress(sq.steps[1].id, t);
        const live = (u0 > 0.001 && u0 <= 1) && (u1 >= -0.25 && u1 <= 1);
        const bar = b.querySelector('i.bar');
        bar.style.width = live ? `${Math.max(0, u0) * 100}%` : '0';
        bar.style.opacity = live ? '1' : '0';
        b.classList.toggle('run', live);
      }
      if (loop && last && events.cueFinished(last, t, 1.5)) fire(last);

      const evLive = Object.fromEntries(s.active.map((a) => [a.id, a.u]));
      const liveBase = { wall: s.wall, far: s.far, alley: s.alley ?? 1, wind: s.wind, fog: view.fog, snow: view.snow };
      for (const r of all('[data-hold]')) {
        const k = r.dataset.hold, isEv = r.dataset.isev === '1';
        const held = isEv ? events.getHold(k) !== null : ((k === 'snow' || k === 'fog') ? Math.abs(view[k] - defaults[k]) > 1e-4 : view[k] !== null);
        const val = isEv ? (evLive[k] ?? 0) : liveBase[k];
        if (document.activeElement !== r) r.value = val;
        const idle = isEv && evLive[k] == null, row = r.parentElement;
        r.style.setProperty('--p', `${((+r.value - +r.min) / (+r.max - +r.min)) * 100}%`);
        q(`[data-out=${k}]`).textContent = idle ? 'off' : fmt(val);
        q(`[data-auto=${k}]`).classList.toggle('on', !held);
        row.classList.toggle('held', held); row.classList.toggle('idle', idle);
      }
      for (const b of all('[data-ipmode]')) b.classList.toggle('on', (b.dataset.ipmode === '1') === !!view.ipStream);
      for (const d of camDials) {
        const r = q(`[data-cam=${d.key}]`);
        const baseDef = view.ipStream ? defaults[d.key] : (d.key === 'mtfBlur' || d.key === 'glare' || d.key === 'tempNoise' || d.key === 'camfps' || d.key === 'autoExp' || d.key === 'mountShake' ? 0 : defaults[d.key]);
        const val = view[d.key] ?? baseDef;
        const held = Math.abs(val - baseDef) > 1e-4;
        if (document.activeElement !== r) r.value = val;
        r.style.setProperty('--p', `${((+r.value - +r.min) / (+r.max - +r.min)) * 100}%`);
        q(`[data-out=${d.key}]`).textContent = d.key === 'camfps' ? (val <= 0 ? '60' : `${Math.round(val)}`) : fmt(val, d.digits);
        q(`[data-camrst=${d.key}]`).classList.toggle('on', !held);
        r.parentElement.classList.toggle('held', held);
      }
      for (const c of all('[data-layer]')) c.checked = !!view[c.dataset.layer];
      if (rtLight) {
        for (const c of all('[data-rt]')) c.checked = !!rtLight[c.dataset.rt];
        for (const b of all('[data-rtpreset]')) b.classList.toggle('on', rtLight.enabled && !rtLight.orbit && rtLight.preset === b.dataset.rtpreset);
        for (const b of all('[data-rttype]')) b.classList.toggle('on', rtLight.enabled && (b.dataset.rttype === '1') === !!rtLight.isSpot);
        for (const b of all('[data-rtmode]')) b.classList.toggle('on', rtLight.enabled && parseInt(b.dataset.rtmode, 10) === rtLight.mode);
        const isDark = view.wall === 0 && view.far === 0 && (!hasAlley || view.alley === 0);
        q('[data-rtact=blackout]')?.classList.toggle('on', isDark);
        const colIn = q('[data-rtcol]');
        if (colIn && document.activeElement !== colIn && rtLight._rgbToHex) colIn.value = rtLight._rgbToHex(rtLight.color);
        for (const d of rtDials) {
          const r = q(`[data-rtdial=${d.key}]`);
          if (!r) continue;
          const val = rtLight[d.key];
          if (document.activeElement !== r) r.value = val;
          r.style.setProperty('--p', `${((+r.value - +r.min) / (+r.max - +r.min)) * 100}%`);
          q(`[data-rtout=${d.key}]`).textContent = fmt(val, d.digits);
          r.parentElement.classList.toggle('held', rtLight.enabled);
        }
      }
      if (hasNeon) {
        for (const b of all('[data-neon]')) b.classList.toggle('on', (view.neon ?? 'auto') === b.dataset.neon);
      }

      const name = (id) => {
        const sp = specs.find((x) => x.id === id) || events.get(id);
        return sp ? cleanLabel(sp) : id;
      };
      const auntStatusRow = (() => {
        if (!hasAuntWorldState) return [];
        const ent = s.entities?.aunt || events.getEntities?.()?.aunt;
        const activeAunt = s.active.find((a) => (specs.find((x) => x.id === a.id) || events.get(a.id))?.entity === 'aunt');
        if (activeAunt) {
          const dest = (ent?.transit_to || (activeAunt.id.includes('return') ? 'west' : 'east')).toUpperCase();
          if (shown.auntReaction?.active) {
            return [['Aunt', `Hasty dash → ${dest} <small>spooked · blend ${(shown.auntReaction.w * 100).toFixed(0)}%</small>`]];
          }
          return [['Aunt', `Walking → ${dest} <small>${(activeAunt.u * 100).toFixed(0)}%</small>`]];
        }
        if (shown.auntPathBlock?.blocked) {
          return [['Aunt', `Holding indoors <small>${shown.auntPathBlock.reason}</small>`]];
        }
        return [['Aunt', `Indoors (${(ent?.block || 'west').toUpperCase()} block) <small>path clear</small>`]];
      })();
      const rows = [
        ['Time', `${new Date(shown.t * 1000).toISOString().slice(11, 19)} UTC${view.freeze ? ' <small>frozen</small>' : ''}`],
        ['Wind', `${fmt(0.25 + 2 * s.wind, 1)} m/s`],
        ...auntStatusRow,
        ['Running', s.active.length ? s.active.map((a) => `${name(a.id)} <small>${a.u.toFixed(2)}</small>`).join('<br>') : '<small>idle</small>'],
        ...specs.filter((sp) => sp.schedule?.mode === 'ambient' && sp.schedule.period_s >= 60)
          .map((sp) => [cleanLabel(sp), events.isQuiet() ? '<small>quiet</small>' : `<small>in</small> ${inSec(s.next[sp.id])}`]),
      ];
      const html = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
      if (html !== nowHtml) q('[data-now]').innerHTML = nowHtml = html;
    }
    requestAnimationFrame(tick);
  };
  tick();
  return {
    toggle() { el.hidden = !el.hidden; return !el.hidden; },
    isOpen() { return !el.hidden; },
    setAdmin(on) { el.classList.toggle('admin', !!on); },
  };
}
