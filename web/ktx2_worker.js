// Classic Web Worker for parallel off-thread KTX2 (UASTC/ETC1S -> BC7 / ASTC 4x4 / ETC2) transcoding.
/* global importScripts, BASIS */
importScripts('./lib/basis/basis_transcoder.js');

let basisReady = null;
function getBasis() {
  if (!basisReady) {
    basisReady = fetch('./lib/basis/basis_transcoder.wasm')
      .then((r) => r.arrayBuffer())
      .then((wasmBinary) => BASIS({ wasmBinary }))
      .then((M) => {
        M.initializeBasis();
        return M;
      });
  }
  return basisReady;
}

self.onmessage = async (ev) => {
  const { id, buffer, basisFmt, withMips = true } = ev.data;
  try {
    const M = await getBasis();
    const file = new M.KTX2File(new Uint8Array(buffer));
    if (!file.isValid()) {
      file.close(); file.delete();
      throw new Error('Invalid KTX2 file');
    }
    const width = file.getWidth();
    const height = file.getHeight();
    const totalLevels = Math.max(1, file.getLevels());
    const numLevels = withMips ? totalLevels : 1;
    if (!file.startTranscoding()) {
      file.close(); file.delete();
      throw new Error('KTX2 startTranscoding failed');
    }

    const levels = [];
    const transfers = [];
    for (let lvl = 0; lvl < numLevels; lvl++) {
      const info = file.getImageLevelInfo(lvl, 0, 0);
      const sz = file.getImageTranscodedSizeInBytes(lvl, 0, 0, basisFmt);
      const dst = new Uint8Array(sz);
      const ok = file.transcodeImage(dst, lvl, 0, 0, basisFmt, 0, -1, -1);
      if (!ok) {
        file.close(); file.delete();
        throw new Error(`KTX2 transcodeImage failed at level ${lvl}`);
      }
      levels.push({
        level: lvl,
        width: info.origWidth,
        height: info.origHeight,
        numBlocksX: info.numBlocksX,
        numBlocksY: info.numBlocksY,
        data: dst.buffer,
      });
      transfers.push(dst.buffer);
    }
    file.close();
    file.delete();
    self.postMessage({ id, ok: true, width, height, levels }, transfers);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
