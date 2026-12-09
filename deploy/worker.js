// Open Scenes — Cloudflare Worker + R2 Edge Asset Server
// Serves single-origin static WebGPU worlds with global Cloudflare Edge Cache, HTTP Range support,
// $0 R2 egress, and 100% per-client isolated world state (zero shared server state).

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

const FAVICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#06070a"/><circle cx="16" cy="16" r="6" fill="#d9383a"/></svg>`;

function contentTypeFor(key) {
  const dot = key.lastIndexOf('.');
  const ext = dot >= 0 ? key.slice(dot).toLowerCase() : '';
  return MIME[ext] || 'application/octet-stream';
}

function cacheControlFor(key) {
  if (key.endsWith('.html')) return 'public, max-age=60, stale-while-revalidate=600';
  if (key.endsWith('.js') || key.endsWith('.mjs') || key.endsWith('.css')) {
    return 'public, max-age=300, stale-while-revalidate=86400';
  }
  if (key.startsWith('scenes/')) {
    return 'public, max-age=86400, stale-while-revalidate=604800';
  }
  return 'public, max-age=3600, stale-while-revalidate=86400';
}

function resolveR2Key(pathname) {
  let p;
  try {
    p = decodeURIComponent(pathname || '/');
  } catch {
    return null;
  }
  // Prevent path traversal
  if (p.includes('..') || p.includes('\0')) return null;
  let rel = p.replace(/^\/+/, '');
  if (!rel || rel === 'index.html') return 'web/index.html';
  if (rel.startsWith('web/scenes/')) return rel.slice(4);
  if (rel.startsWith('scenes/')) return rel;
  if (rel.startsWith('web/')) return rel;
  return 'web/' + rel;
}

export default {
  async fetch(request, env, ctx) {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method Not Allowed', { status: 405, headers: { Allow: 'GET, HEAD' } });
    }

    const url = new URL(request.url);
    if (url.pathname === '/favicon.ico') {
      return new Response(FAVICON_SVG, {
        status: 200,
        headers: {
          'Content-Type': 'image/svg+xml',
          'Cache-Control': 'public, max-age=86400',
        },
      });
    }

    // Explicitly reject any legacy shared-server API probe cleanly (world state is 100% per-client isolated)
    if (url.pathname.startsWith('/api/')) {
      return new Response('Not Found', { status: 404, headers: { 'Cache-Control': 'no-store' } });
    }

    const key = resolveR2Key(url.pathname);
    if (!key) {
      return new Response('Bad Request', { status: 400 });
    }

    const hasRange = request.headers.has('range');
    const cache = caches.default;
    // Normalize cache key by resolved R2 object key + query version (ignore arbitrary scene query params on HTML? No, keep key clean!)
    const ver = key.startsWith('web/') ? (url.searchParams.get('v') || '') : '';
    const cacheUrl = new URL(`https://cache-v8.open-scenes.internal/${encodeURI(key)}${ver ? `?v=${encodeURIComponent(ver)}` : ''}`);
    const cacheReq = new Request(cacheUrl.toString(), { method: 'GET' });

    if (!hasRange && request.method === 'GET') {
      const hit = await cache.match(cacheReq);
      if (hit) return hit;
    }

    const r2Opts = hasRange
      ? { range: request.headers, onlyIf: request.headers }
      : { onlyIf: request.headers };

    const obj = request.method === 'HEAD'
      ? await env.ASSETS.head(key)
      : await env.ASSETS.get(key, r2Opts);

    if (!obj) {
      return new Response('Not Found', { status: 404, headers: { 'Cache-Control': 'no-store' } });
    }

    const headers = new Headers();
    obj.writeHttpMetadata(headers);
    if (!headers.has('Content-Type')) headers.set('Content-Type', contentTypeFor(key));
    headers.set('ETag', obj.httpEtag);
    headers.set('Accept-Ranges', 'bytes');
    headers.set('Cache-Control', cacheControlFor(key));
    headers.set('X-Content-Type-Options', 'nosniff');
    headers.set('Access-Control-Allow-Origin', '*');

    if (request.method === 'HEAD') {
      headers.set('Content-Length', String(obj.size));
      return new Response(null, { status: 200, headers });
    }

    // Handle conditional 304 Not Modified when R2 returned metadata without body
    if (!('body' in obj) || obj.body === null) {
      return new Response(null, { status: 304, headers });
    }

    let status = 200;
    if (hasRange && obj.range) {
      const r = obj.range;
      const offset = r.offset ?? 0;
      const length = r.length ?? (obj.size - offset);
      const end = offset + length - 1;
      headers.set('Content-Range', `bytes ${offset}-${end}/${obj.size}`);
      headers.set('Content-Length', String(length));
      status = 206;
    } else {
      headers.set('Content-Length', String(obj.size));
    }

    const resp = new Response(obj.body, { status, headers });

    // Populate Cloudflare edge cache for full 200 GET responses (Cloudflare Cache API supports up to 512 MiB)
    if (!hasRange && status === 200 && obj.size <= 500 * 1024 * 1024) {
      ctx.waitUntil(cache.put(cacheReq, resp.clone()));
    }

    return resp;
  },
};
