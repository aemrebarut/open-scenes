// Parallel incremental R2 uploader for Open Scenes (uses Wrangler OAuth credentials).
// Reads CLOUDFLARE_ACCOUNT_ID and R2_BUCKET from environment / `.env`.
// Usage: node deploy/upload_r2.mjs [--only-web] [--force] [--bucket=NAME] [--concurrency=8]
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { loadDotenv } from '../harness/lib/env.mjs';

loadDotenv();

const args = process.argv.slice(2);
const onlyWeb = args.includes('--only-web');
const force = args.includes('--force');
const concArg = args.find((a) => a.startsWith('--concurrency='));
const bucketArg = args.find((a) => a.startsWith('--bucket='));
const CONCURRENCY = concArg ? Math.max(1, parseInt(concArg.split('=')[1], 10)) : 8;

const ACCOUNT_ID = (process.env.CLOUDFLARE_ACCOUNT_ID || '').trim();
const BUCKET = (bucketArg ? bucketArg.split('=')[1] : process.env.R2_BUCKET || 'open-scenes-assets').trim();
const ROOT = path.resolve(import.meta.dirname, '..');
const MANIFEST_PATH = path.join(ROOT, 'deploy/asset_manifest.json');
const CACHE_PATH = path.join(ROOT, 'deploy/.r2_uploaded_cache.json');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.bin': 'application/octet-stream',
  '.hmesh': 'application/octet-stream',
  '.hcloud': 'application/octet-stream',
  '.hskin': 'application/octet-stream',
  '.vgm': 'application/octet-stream',
  '.qrig': 'application/octet-stream',
  '.smesh': 'application/octet-stream',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.wasm': 'application/wasm',
  '.ktx2': 'image/ktx2',
};

const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
let cache = {};
if (!force && fs.existsSync(CACHE_PATH)) {
  try { cache = JSON.parse(fs.readFileSync(CACHE_PATH, 'utf8')); } catch {}
}

function contentType(rel) {
  return MIME[path.extname(rel).toLowerCase()] || 'application/octet-stream';
}

const todo = [];
let skipCount = 0;
let totalBytes = 0;
for (const rel of manifest) {
  if (onlyWeb && !rel.startsWith('web/')) continue;
  const full = path.join(ROOT, rel);
  if (!fs.existsSync(full)) {
    console.warn('Missing file in manifest, skipping:', rel);
    continue;
  }
  const st = fs.statSync(full);
  const sig = `${st.size}:${Math.floor(st.mtimeMs)}`;
  if (!force && cache[rel] === sig) {
    skipCount++;
    continue;
  }
  todo.push({ rel, full, size: st.size, sig });
  totalBytes += st.size;
}

// Upload smaller web/scene core files first, huge .bin files in parallel right after
todo.sort((a, b) => a.size - b.size);

console.log(`R2 Upload -> bucket=${BUCKET} | queued=${todo.length} (${(totalBytes / 1048576).toFixed(1)} MB) | skipped=${skipCount} | concurrency=${CONCURRENCY}`);

let done = 0;
let uploadedBytes = 0;
const failures = [];
const tStart = Date.now();

function saveCache() {
  fs.writeFileSync(CACHE_PATH, JSON.stringify(cache, null, 2));
}

function uploadOne(item) {
  return new Promise((resolve) => {
    const childEnv = { ...process.env };
    if (ACCOUNT_ID) childEnv.CLOUDFLARE_ACCOUNT_ID = ACCOUNT_ID;
    const child = spawn(
      'npx',
      [
        'wrangler', 'r2', 'object', 'put',
        `${BUCKET}/${item.rel}`,
        '--file', item.full,
        '--content-type', contentType(item.rel),
        '--remote',
      ],
      {
        cwd: ROOT,
        env: childEnv,
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );
    let errBuf = '';
    child.stderr.on('data', (d) => { errBuf += d.toString(); });
    child.on('close', (code) => {
      if (code === 0) {
        cache[item.rel] = item.sig;
        done++;
        uploadedBytes += item.size;
        if (done % 10 === 0 || item.size > 10 * 1048576 || done === todo.length) {
          saveCache();
          const elapsed = ((Date.now() - tStart) / 1000).toFixed(1);
          const pct = ((uploadedBytes / Math.max(1, totalBytes)) * 100).toFixed(1);
          console.log(`[${done}/${todo.length}] ${pct}% (${(uploadedBytes / 1048576).toFixed(1)} MB in ${elapsed}s) last: ${item.rel}`);
        }
        resolve(true);
      } else {
        console.error(`FAIL ${item.rel} (code ${code}): ${errBuf.trim().slice(-240)}`);
        failures.push(item);
        resolve(false);
      }
    });
  });
}

let idx = 0;
async function worker() {
  while (idx < todo.length) {
    const item = todo[idx++];
    let ok = await uploadOne(item);
    if (!ok) {
      await new Promise((r) => setTimeout(r, 1500));
      ok = await uploadOne(item);
      if (ok) failures.pop();
    }
  }
}

await Promise.all(Array.from({ length: Math.min(CONCURRENCY, Math.max(1, todo.length)) }, () => worker()));
saveCache();

console.log(`Done: ${done}/${todo.length} uploaded (${(uploadedBytes / 1048576).toFixed(1)} MB) in ${((Date.now() - tStart) / 1000).toFixed(1)}s | failures=${failures.length}`);
if (failures.length > 0) {
  console.error('Failed files:', failures.map((f) => f.rel));
  process.exit(1);
}
