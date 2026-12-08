// Shared thin-bar multi-channel switcher for Open Scenes (zero extra bar height, stays 28px).
// Used identically by web/index.html (Scenes 01c & 02a) and web/scene03_live.html (Scene 03).

export const CHANNELS = [
  { id: '01c-dusk-corner',   code: '01C', label: 'DUSK',     href: 'index.html?scene=01c-dusk-corner' },
  { id: '02a-night-laundry', code: '02A', label: 'LAUNDRY',  href: 'index.html?scene=02a-night-laundry' },
  { id: '03-forest-house',   code: '03H', label: 'HIGHLAND', href: 'index.html?scene=03-forest-house' },
];

const STYLE_ID = 'is-ch-switcher-css';
const CH_CSS = `
.bar .ch-nav { display: inline-flex; align-items: center; gap: 4px; flex: none; }
.bar .ch-btn { all: unset; box-sizing: border-box; cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
  height: 18px; padding: 0 7px; border: 1px solid rgba(255, 255, 255, .10); border-radius: 2px;
  font: 500 10px/1 "SF Mono", "Geist Mono", ui-monospace, Menlo, monospace; letter-spacing: .07em;
  color: rgba(208, 215, 228, .48); transition: border-color .15s, color .15s, background .15s; white-space: nowrap; }
.bar .ch-btn:hover { color: rgba(246, 248, 252, .92); border-color: rgba(255, 255, 255, .28); background: rgba(255, 255, 255, .04); }
.bar .ch-btn.active { color: rgba(246, 248, 252, .96); border-color: rgba(217, 56, 58, .55); background: rgba(217, 56, 58, .12); cursor: default; }
.bar .ch-btn .ch-dot { width: 5px; height: 5px; border-radius: 50%; background: #d9383a; box-shadow: 0 0 6px rgba(217, 56, 58, .65); flex: none; }
.bar .ch-btn .ch-lbl { opacity: .72; font-weight: 400; }
.bar .ch-btn.active .ch-lbl { opacity: .90; }
@media (max-width: 960px) { .bar .ch-btn .ch-lbl { display: none; } }
`;

export function mountChannelBar({ container, activeId, isDebugOpen = () => false, onBeforeSwitch = null }) {
  if (!container) return;
  if (!document.getElementById(STYLE_ID)) {
    const st = document.createElement('style');
    st.id = STYLE_ID;
    st.textContent = CH_CSS;
    document.head.appendChild(st);
  }

  let tornDown = false;
  const cleanup = () => {
    if (tornDown) return;
    tornDown = true;
    try { onBeforeSwitch?.(); } catch {}
  };
  // Synchronously release WebGPU GPUDevice & Metal VRAM on navigation/reload so switching channels never stacks VRAM!
  window.addEventListener('pagehide', cleanup);
  window.addEventListener('beforeunload', cleanup);

  const nav = document.createElement('nav');
  nav.className = 'ch-nav';
  nav.setAttribute('aria-label', 'Stream channels');

  const buildUrl = (ch) => {
    const url = new URL(ch.href, location.href);
    const curQ = new URLSearchParams(location.search);
    if (isDebugOpen()) url.searchParams.set('debug', '1');
    else url.searchParams.delete('debug');
    if (curQ.get('admin') === '1' || document.body.classList.contains('is-admin')) url.searchParams.set('admin', '1');
    else url.searchParams.delete('admin');
    if (curQ.has('bare')) url.searchParams.set('bare', '1');
    return url.pathname + url.search;
  };

  const go = (ch) => {
    const nextUrl = buildUrl(ch);
    cleanup();
    location.href = nextUrl;
  };

  for (const ch of CHANNELS) {
    const isAct = ch.id === activeId;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'ch-btn' + (isAct ? ' active' : '');
    btn.dataset.ch = ch.id;
    btn.title = `Switch to TAP ${ch.code} — ${ch.label} ( [ / ] )`;
    btn.innerHTML = `${isAct ? '<i class="ch-dot"></i>' : ''}<span>${ch.code}</span><span class="ch-lbl">${ch.label}</span>`;
    if (!isAct) {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        go(ch);
      });
    }
    nav.appendChild(btn);
  }

  container.replaceWith(nav);

  // Clean [ / ] channel cycling without conflicting with 1..9 event hotkeys
  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key !== '[' && e.key !== ']') return;
    const idx = CHANNELS.findIndex((c) => c.id === activeId);
    if (idx < 0) return;
    const nextIdx = (idx + (e.key === ']' ? 1 : CHANNELS.length - 1)) % CHANNELS.length;
    go(CHANNELS[nextIdx]);
  });
}
