#!/usr/bin/env node
// Download pre-built Open Scenes binary assets from Cloudflare R2 (or any custom ASSETS_BASE_URL).
// Zero npm dependencies — uses built-in Node 20+ fetch + streams.
//
// Usage:
//   node scripts/fetch_assets.mjs [01c|02a|03h|all] [--base-url=URL] [--concurrency=8] [--force] [--dry-run]
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { getAssetsBaseUrl, loadDotenv } from '../harness/lib/env.mjs';

loadDotenv();

const ROOT = path.resolve(import.meta.dirname, '..');
const MANIFEST_PATH = path.join(ROOT, 'deploy/asset_manifest.json');

const SCENE_ALIASES = {
  '01c': 'scenes/01c-dusk-corner/',
  '01c-dusk-corner': 'scenes/01c-dusk-corner/',
  '02a': 'scenes/02a-night-laundry/',
  '02a-night-laundry': 'scenes/02a-night-laundry/',
  '03h': 'scenes/03-forest-house/',
  '03': 'scenes/03-forest-house/',
  '03-forest-house': 'scenes/03-forest-house/',
};

const rawArgs = process.argv.slice(2);
if (rawArgs.includes('-h') || rawArgs.includes('--help')) {
  console.log(`Usage: node scripts/fetch_assets.mjs [01c|02a|03h|all] [options]

Options:
  --base-url=URL     Override asset CDN URL (default: ASSETS_BASE_URL or Cloudflare R2 demo origin)
  --concurrency=N    Parallel downloads (default: 8)
  --skip-actors      Skip large optional scripted .bin clips (>15 MB) for a fast ~440 MB quickstart
  --force            Re-download files even if they already exist locally
  --dry-run          Print what would be downloaded without writing files
`);
  process.exit(0);
}

const force = rawArgs.includes('--force');
const dryRun = rawArgs.includes('--dry-run');
const skipActors = rawArgs.includes('--skip-actors');
const baseArg = rawArgs.find((a) => a.startsWith('--base-url='));
const concArg = rawArgs.find((a) => a.startsWith('--concurrency='));
const CONCURRENCY = concArg ? Math.max(1, parseInt(concArg.split('=')[1], 10)) : 8;
const BASE_URL = (baseArg ? baseArg.slice('--base-url='.length) : getAssetsBaseUrl()).replace(/\/+$/, '');

const posArgs = rawArgs.filter((a) => !a.startsWith('-'));
const targets = posArgs.length ? posArgs : ['all'];

let prefixes = null;
if (!targets.includes('all')) {
  prefixes = [];
  for (const t of targets) {
    const p = SCENE_ALIASES[t.toLowerCase()];
    if (!p) {
      console.error(`Unknown scene "${t}". Choose from: 01c, 02a, 03h, all`);
      process.exit(1);
    }
    prefixes.push(p);
  }
}

const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
const sceneAssets = manifest.filter((rel) => {
  if (!rel.startsWith('scenes/')) return false;
  if (prefixes && !prefixes.some((p) => rel.startsWith(p))) return false;
  if (skipActors && /\/actor_.*\.bin$/i.test(rel) && !/\/actor_(open_neon|potted_palm|awning_canopy)\.bin$/i.test(rel)) return false;
  return true;
});

const todo = [];
let skipped = 0;
for (const rel of sceneAssets) {
  const dest = path.join(ROOT, rel);
  if (!force && fs.existsSync(dest) && fs.statSync(dest).size > 0) {
    skipped++;
    continue;
  }
  todo.push({ rel, dest });
}

console.log(`Open Scenes asset fetch -> ${BASE_URL}`);
console.log(`  scenes=${targets.join(',')} | to download=${todo.length} | already present=${skipped}${skipActors ? ' | skip-actors=on' : ''}`);

if (dryRun || todo.length === 0) {
  if (dryRun && todo.length > 0) {
    for (const item of todo.slice(0, 20)) console.log('  GET', item.rel);
    if (todo.length > 20) console.log(`  ... and ${todo.length - 20} more`);
  }
  process.exit(0);
}

let done = 0;
let bytes = 0;
const failed = [];
const t0 = Date.now();

async function downloadOne(item) {
  const url = `${BASE_URL}/${item.rel.split('/').map(encodeURIComponent).join('/')}`;
  const res = await fetch(url);
  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status} for ${url}`);
  }
  fs.mkdirSync(path.dirname(item.dest), { recursive: true });
  const tmp = `${item.dest}.part`;
  try {
    await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmp));
    fs.renameSync(tmp, item.dest);
    const sz = fs.statSync(item.dest).size;
    bytes += sz;
    done++;
    if (done % 10 === 0 || sz > 10 * 1048576 || done === todo.length) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      console.log(`[${done}/${todo.length}] ${(bytes / 1048576).toFixed(1)} MB in ${elapsed}s — ${item.rel}`);
    }
  } catch (err) {
    try { fs.unlinkSync(tmp); } catch {}
    throw err;
  }
}

let idx = 0;
async function worker() {
  while (idx < todo.length) {
    const item = todo[idx++];
    let ok = false;
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        await downloadOne(item);
        ok = true;
        break;
      } catch (err) {
        if (attempt === 2) {
          console.error(`FAIL ${item.rel}: ${err.message}`);
          failed.push(item.rel);
        } else {
          await new Promise((r) => setTimeout(r, 1000));
        }
      }
    }
  }
}

await Promise.all(Array.from({ length: Math.min(CONCURRENCY, todo.length) }, () => worker()));

console.log(`Done: ${done}/${todo.length} files (${(bytes / 1048576).toFixed(1)} MB) in ${((Date.now() - t0) / 1000).toFixed(1)}s | failures=${failed.length}`);
if (failed.length > 0) process.exit(1);
