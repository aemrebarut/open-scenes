// Cross-platform environment & tool discovery for Open Scenes (Node ESM).
// Loads `.env` from repository root (without overriding explicit shell env vars)
// and resolves Chrome/Chromium, Blender, and remote asset URLs across macOS/Linux/Windows.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const ROOT = path.resolve(__dirname, '../..');

let envLoaded = false;

export function loadDotenv(envPath = path.join(ROOT, '.env')) {
  if (fs.existsSync(envPath)) {
    const text = fs.readFileSync(envPath, 'utf8');
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line.startsWith('#') || !line.includes('=')) continue;
      const idx = line.indexOf('=');
      const k = line.slice(0, idx).trim();
      let v = line.slice(idx + 1).trim();
      if (v.length >= 2 && v[0] === v[v.length - 1] && (v[0] === '"' || v[0] === "'")) {
        v = v.slice(1, -1);
      }
      if (k && !(k in process.env)) process.env[k] = v;
    }
  }
  envLoaded = true;
}

function ensureEnv() {
  if (!envLoaded) loadDotenv();
}

function whichBin(name) {
  try {
    const cmd = process.platform === 'win32' ? 'where' : 'which';
    const out = execFileSync(cmd, [name], { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' });
    const first = out.split(/\r?\n/).map((s) => s.trim()).find(Boolean);
    return first && fs.existsSync(first) ? first : null;
  } catch {
    return null;
  }
}

export function findChrome() {
  ensureEnv();
  const fromEnv = (process.env.CHROME || process.env.CHROME_BIN || '').trim();
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;

  const candidates = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    whichBin('google-chrome'),
    whichBin('google-chrome-stable'),
    whichBin('chromium'),
    whichBin('chromium-browser'),
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error('Chrome/Chromium not found. Install Chrome or set CHROME=/path/to/chrome in .env.');
}

export function getAssetsBaseUrl() {
  ensureEnv();
  return (process.env.ASSETS_BASE_URL || 'https://open-scenes.ege-017.workers.dev').replace(/\/+$/, '');
}
