#!/usr/bin/env node
// Host Open Scenes / Prince of Persia over your local Tailscale tailnet via HTTPS.
//
// Why HTTPS (`tailscale serve --https=<port>`)?
//   Browsers require a Secure Context (`https://` or `localhost`) to expose `navigator.gpu` (WebGPU).
//   Plain `http://<tailscale-ip>:<port>` disables WebGPU on remote devices (iPad, phone, other Macs).
//   `tailscale serve` automatically provisions a tailnet TLS cert and proxies HTTPS -> 127.0.0.1:<port>
//   without exposing the server to your LAN or touching other `tailscale serve` ports.
//
// Usage:
//   npm run serve:tailscale                 # default HTTPS port 8731 -> http://127.0.0.1:8731
//   PORT=8731 TS_PORT=8731 node scripts/serve_tailscale.mjs
//   node scripts/serve_tailscale.mjs --http # fallback: bind directly to local Tailscale IP (no HTTPS)
import { execFileSync, spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const PORT = Number(process.env.PORT || 8731);
const TS_PORT = Number(process.env.TS_PORT || PORT);
const HTTP_ONLY = process.argv.includes('--http');

function getTailscaleSelf() {
  let out;
  try {
    out = execFileSync('tailscale', ['status', '--json'], { encoding: 'utf8' });
  } catch (err) {
    console.error('Failed to query `tailscale status --json`. Is Tailscale running?');
    console.error(err.message);
    process.exit(1);
  }
  const status = JSON.parse(out);
  const self = status.Self || {};
  if (!self.Online) {
    console.error('Tailscale is not online. Run `tailscale up` first.');
    process.exit(1);
  }
  const dnsName = String(self.DNSName || '').replace(/\.$/, '');
  const ipv4 = (self.TailscaleIPs || []).find((ip) => !ip.includes(':')) || '';
  if (!dnsName && !ipv4) {
    console.error('Could not determine local Tailscale DNS name or IPv4 address.');
    process.exit(1);
  }
  return { dnsName, ipv4 };
}

const { dnsName, ipv4 } = getTailscaleSelf();
const bindHost = HTTP_ONLY ? (ipv4 || '0.0.0.0') : '127.0.0.1';

const child = spawn(process.execPath, [resolve(ROOT, 'server/director.mjs')], {
  cwd: ROOT,
  env: { ...process.env, HOST: bindHost, PORT: String(PORT) },
  stdio: 'inherit',
});

let serveConfigured = false;
let shuttingDown = false;

function cleanup(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  if (serveConfigured) {
    try {
      execFileSync('tailscale', ['serve', `--https=${TS_PORT}`, 'off'], { stdio: 'ignore' });
      console.log(`\nStopped tailscale serve on HTTPS port ${TS_PORT}.`);
    } catch {}
  }
  if (!child.killed) child.kill('SIGTERM');
  process.exit(code);
}

process.on('SIGINT', () => cleanup(0));
process.on('SIGTERM', () => cleanup(0));
child.on('exit', (code) => cleanup(code ?? 0));

if (HTTP_ONLY) {
  const host = dnsName || ipv4;
  console.log(`\nTailscale HTTP URL (tailnet-only on ${ipv4}:${PORT}):`);
  console.log(`  PoP Live:    http://${ipv4}:${PORT}/games/pop/pop_live.html`);
  if (dnsName) console.log(`  MagicDNS:    http://${host}:${PORT}/games/pop/pop_live.html`);
  console.log(`\nNote: WebGPU requires HTTPS on remote devices. Enable Tailscale HTTPS Serve and run \`npm run serve:tailscale\` for automatic HTTPS.\n`);
} else {
  try {
    execFileSync('tailscale', ['serve', '--bg', `--https=${TS_PORT}`, `http://127.0.0.1:${PORT}`], {
      stdio: 'inherit',
      timeout: 8000,
    });
    serveConfigured = true;
  } catch (err) {
    console.error(`\nCould not enable \`tailscale serve --bg --https=${TS_PORT}\` (HTTPS Serve may need to be enabled on your tailnet first).`);
    console.error(`Run \`npm run serve:tailscale:http\` for direct Tailscale HTTP on ${ipv4}:${PORT}, or enable Serve above and re-run.`);
    cleanup(1);
  }
  const host = dnsName || ipv4;
  const portSuffix = TS_PORT === 443 ? '' : `:${TS_PORT}`;
  console.log(`\nTailscale HTTPS (WebGPU Secure Context) ready on your tailnet:`);
  console.log(`  PoP Live:    https://${host}${portSuffix}/games/pop/pop_live.html`);
  console.log(`  Open Scenes: https://${host}${portSuffix}/`);
  console.log(`  Local:       http://127.0.0.1:${PORT}/games/pop/pop_live.html`);
  console.log(`\nPress Ctrl+C to stop both the server and the Tailscale HTTPS route.\n`);
}
