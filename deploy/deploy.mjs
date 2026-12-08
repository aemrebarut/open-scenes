// Thin wrapper around `wrangler deploy` that auto-loads `.env` (e.g., CLOUDFLARE_ACCOUNT_ID, R2_BUCKET).
// Usage: node deploy/deploy.mjs [--dry-run] [...extra wrangler args]
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { loadDotenv } from '../harness/lib/env.mjs';

loadDotenv();
const ROOT = path.resolve(import.meta.dirname, '..');
const extra = process.argv.slice(2);
const baseToml = path.join(ROOT, 'deploy/wrangler.toml');
const envBucket = (process.env.R2_BUCKET || '').trim();
let cfgRel = 'deploy/wrangler.toml';
let tempCfg = null;

if (envBucket) {
  const src = fs.readFileSync(baseToml, 'utf8');
  const next = src.replace(/^bucket_name\s*=\s*"[^"]*"/m, `bucket_name = "${envBucket}"`);
  if (next !== src) {
    tempCfg = path.join(ROOT, 'deploy/.wrangler.local.toml');
    fs.writeFileSync(tempCfg, next, 'utf8');
    cfgRel = 'deploy/.wrangler.local.toml';
  }
}

try {
  const res = spawnSync('npx', ['wrangler', 'deploy', '-c', cfgRel, ...extra], {
    cwd: ROOT,
    env: process.env,
    stdio: 'inherit',
  });
  process.exit(res.status ?? 1);
} finally {
  if (tempCfg) {
    try { fs.unlinkSync(tempCfg); } catch {}
  }
}
