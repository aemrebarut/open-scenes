// WebGPU KTX2 Compressed Texture Loader (BC7 Desktop / ASTC 4x4 Mobile / ETC2 Fallback)
// Uses a 4-worker Basis Universal WASM pool for parallel off-thread transcoding with zero main-thread stutter.

export function selectKtx2Format(features) {
  if (!features) return null;
  // Prefer BC7 on Desktop (macOS/Windows/Linux), ASTC 4x4 on Mobile (iOS/Android), ETC2 fallback
  if (features.has('texture-compression-bc')) {
    return { gpuFormat: 'bc7-rgba-unorm', basisFmt: 6, blockW: 4, blockH: 4, bytesPerBlock: 16 };
  }
  if (features.has('texture-compression-astc')) {
    return { gpuFormat: 'astc-4x4-unorm', basisFmt: 10, blockW: 4, blockH: 4, bytesPerBlock: 16 };
  }
  if (features.has('texture-compression-etc2')) {
    return { gpuFormat: 'etc2-rgba8unorm', basisFmt: 1, blockW: 4, blockH: 4, bytesPerBlock: 16 };
  }
  return null;
}

export async function createKtx2Loader(device, {
  manifestUrl = '../scenes/03-forest-house/ktx2/manifest.json',
  tier = 'd', // 'd' (desktop full-res) or 'm' (mobile 512-1024px)
  workerCount = 4,
  basePrefix = '../',
} = {}) {
  const fmt = selectKtx2Format(device?.features);
  if (!fmt) return null;

  let manifest = null;
  try {
    const r = await fetch(manifestUrl);
    if (!r.ok) return null;
    manifest = await r.json();
  } catch {
    return null;
  }
  const fileMap = manifest?.files;
  if (!fileMap || typeof fileMap !== 'object') return null;

  const workers = [];
  const pending = new Map();
  let nextJobId = 1;
  let rr = 0;
  let terminated = false;

  const workerUrl = new URL('./ktx2_worker.js?v=20261208c', import.meta.url);
  for (let i = 0; i < Math.max(1, workerCount); i++) {
    const w = new Worker(workerUrl);
    w.onmessage = (ev) => {
      const msg = ev.data;
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      if (msg.ok) p.resolve(msg);
      else p.reject(new Error(msg.error || 'KTX2 worker error'));
    };
    w.onerror = (err) => {
      for (const [jid, p] of pending.entries()) {
        if (p.worker === w) {
          pending.delete(jid);
          p.reject(new Error(err.message || 'KTX2 worker crashed'));
        }
      }
    };
    workers.push(w);
  }

  function normalizeRel(url) {
    const clean = String(url).split('?')[0].split('#')[0];
    const idx = clean.indexOf('scenes/');
    return idx >= 0 ? clean.slice(idx) : clean.replace(/^\.\.\//, '');
  }

  function resolveKtx2Url(origUrl) {
    const rel = normalizeRel(origUrl);
    const entry = fileMap[rel];
    if (!entry) return null;
    const kRel = entry[tier] || entry.d;
    return kRel ? (basePrefix + kRel) : null;
  }

  async function fetchAndTranscode(ktxUrl, withMips) {
    if (terminated) throw new Error('KTX2 loader terminated');
    const res = await fetch(ktxUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${ktxUrl}`);
    const buffer = await res.arrayBuffer();
    const id = nextJobId++;
    const w = workers[(rr++) % workers.length];
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject, worker: w });
      w.postMessage({ id, buffer, basisFmt: fmt.basisFmt, withMips }, [buffer]);
    });
  }

  function uploadLevelsToLayer(tex, levels, layerIdx = 0) {
    for (const lv of levels) {
      const copyW = Math.max(fmt.blockW, lv.numBlocksX * fmt.blockW);
      const copyH = Math.max(fmt.blockH, lv.numBlocksY * fmt.blockH);
      const bytesPerRow = lv.numBlocksX * fmt.bytesPerBlock;
      device.queue.writeTexture(
        { texture: tex, mipLevel: lv.level, origin: [0, 0, layerIdx] },
        new Uint8Array(lv.data),
        { bytesPerRow, rowsPerImage: lv.numBlocksY },
        [copyW, copyH, 1],
      );
    }
  }

  async function tryLoadTex2D(origUrl, withMips = true) {
    const ktxUrl = resolveKtx2Url(origUrl);
    if (!ktxUrl || terminated) return null;
    try {
      const decoded = await fetchAndTranscode(ktxUrl, withMips);
      const tex = device.createTexture({
        size: [decoded.width, decoded.height, 1],
        mipLevelCount: decoded.levels.length,
        format: fmt.gpuFormat,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      uploadLevelsToLayer(tex, decoded.levels, 0);
      return tex;
    } catch (e) {
      console.warn('KTX2 fallback to bitmap for', origUrl, e.message);
      return null;
    }
  }

  async function tryLoadTexArray(origUrls) {
    if (terminated || !origUrls?.length) return null;
    const ktxUrls = origUrls.map(resolveKtx2Url);
    if (ktxUrls.some((u) => !u)) return null;
    try {
      const layers = await Promise.all(ktxUrls.map((u) => fetchAndTranscode(u, true)));
      const w = layers[0].width;
      const h = layers[0].height;
      const mips = layers[0].levels.length;
      if (layers.some((l) => l.width !== w || l.height !== h || l.levels.length !== mips)) {
        return null;
      }
      const tex = device.createTexture({
        size: [w, h, layers.length],
        mipLevelCount: mips,
        format: fmt.gpuFormat,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      layers.forEach((dec, idx) => uploadLevelsToLayer(tex, dec.levels, idx));
      return tex;
    } catch (e) {
      console.warn('KTX2 array fallback to bitmap:', e.message);
      return null;
    }
  }

  function terminate() {
    if (terminated) return;
    terminated = true;
    for (const w of workers) { try { w.terminate(); } catch {} }
    workers.length = 0;
    pending.clear();
  }

  return {
    format: fmt.gpuFormat,
    tier,
    tryLoadTex2D,
    tryLoadTexArray,
    terminate,
  };
}
