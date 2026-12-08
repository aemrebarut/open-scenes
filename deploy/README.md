# Deploying Open Scenes to Cloudflare Workers + R2

Open Scenes uses a single-origin **Cloudflare Worker + R2** architecture:
- **$0 egress fees** even under viral traffic (unlike Git LFS or S3).
- **No 25 MiB Pages file limit** (handles 50–140 MB `.bin` actor files cleanly).
- **Global edge caching** via Cloudflare Cache API (`caches.default`) + full HTTP `Range` (`206 Partial Content`) support.
- **100% per-client isolated world state** (every browser runs its own local simulation — zero shared server state).

---

## Setup (3 Commands)

### 1. Authenticate Wrangler & Create Your R2 Bucket
```bash
npx wrangler login
npx wrangler r2 bucket create open-scenes-assets
```
*(If your Cloudflare login belongs to multiple accounts, set `CLOUDFLARE_ACCOUNT_ID=<your-account-id>` in `.env`. If you pick a custom bucket or worker name, update `deploy/wrangler.toml` and `R2_BUCKET=` in `.env`.)*

### 2. Deploy the Worker
```bash
npm run deploy
```
This deploys [`deploy/worker.js`](worker.js) bound to your R2 bucket and prints your live `https://<worker>.<subdomain>.workers.dev` URL.

### 3. Upload Assets to R2
```bash
# First deploy (uploads all traced runtime assets in parallel, ~1.5 GB):
npm run deploy:assets

# Subsequent code-only updates to web/ (takes ~1–2 seconds!):
npm run deploy:web
```
Uploads are incremental — unchanged files are automatically skipped using local size/mtime tracking (`deploy/.r2_uploaded_cache.json`, gitignored). Pass `--force` to re-upload everything:
```bash
node deploy/upload_r2.mjs --force
```

---

## Updating `asset_manifest.json` After Adding a New Scene

[`deploy/asset_manifest.json`](asset_manifest.json) lists the exact runtime files uploaded to R2 (excluding backup `*_bak.bin` files and offline Blender intermediates). When you add a new scene, append its `scenes/<slug>/bundle/*` runtime paths to `deploy/asset_manifest.json` and run `npm run deploy:assets`.
