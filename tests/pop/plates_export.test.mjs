// tests/pop/plates_export.test.mjs — node --test tests/pop/plates_export.test.mjs
//
// Validates the Nano Banana 3 room plates written by tools/build_pop_nb3_plates.py: the tracked
// plates_manifest.json always (schema, freshness hashes, camera2d pixel lock recomputed with camera_rig.js,
// HDR split, frame-lock and sconce-anchor stats, textureless semantic guide mode, anchor-room style chain), and when
// present the static art inputs (fingerprint), the gitignored plate JPEGs (content-hashed names, sha256 match, no
// unreferenced leftovers) and the NB3 cache. Binary suites skip only when NO such file is on disk (fresh checkout);
// if any exists, the full set must exist.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, readdirSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { mat4LookAt, mat4PerspectiveZO, mat4Mul } from '../../web/engine/camera_rig.js';

const ROOT = new URL('../../', import.meta.url);
const SCENE = new URL('scenes/04-pop-dungeon/', ROOT);
const BUNDLE = new URL('bundle/', SCENE);
const CACHE = new URL('assets/nb3_cache/', SCENE);
const TOOL = new URL('tools/build_pop_nb3_plates.py', ROOT);
const PRIORS_RAW = readFileSync(new URL('scene_priors.json', SCENE));
const ART_RAW = readFileSync(new URL('art_manifest.json', BUNDLE));
const MANIFEST_RAW = readFileSync(new URL('plates_manifest.json', BUNDLE), 'utf8');
const priors = JSON.parse(PRIORS_RAW);
const manifest = JSON.parse(MANIFEST_RAW);
const rooms = Object.values(manifest.rooms);

const DEG = Math.PI / 180;
const KINDS = ['base', 'torch', 'nrm'];
const PASSES = ['lit', 'base', 'nrm'];
const GUIDE_MODE = 'semantic-depth-edge-v1';   // tools/build_pop_nb3_plates.py GUIDE['mode']
const GUIDE_RENDERS = [['guide', 'png'], ['sem', 'png'], ['depth', 'exr'], ['macro_nrm', 'exr'], ['sconce_mask', 'png']];
const LOCK_MAX_SHIFT_PX = 3;   // tools/build_pop_nb3_plates.py LOCK_MAX_SHIFT_PX / VOID_LEAK_MAX / ANCHOR_MIN_SCORE
const VOID_LEAK_MAX = 0.01;
const ANCHOR_MIN_SCORE = 0.65;
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const HEX64 = /^[0-9a-f]{64}$/;
const art = JSON.parse(ART_RAW);
const roomById = new Map(priors.rooms.map((r) => [r.id, r]));
const ANCHOR = priors.rooms[0].id;   // style anchor: every other room's lit pass matches its approved lit output
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const maxAbsDiff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

function project(vp, p) {   // column-major viewProj · [p, 1] → NDC
  const c = [0, 1, 2, 3].map((r) => vp[r] * p[0] + vp[4 + r] * p[1] + vp[8 + r] * p[2] + vp[12 + r]);
  return [c[0] / c[3], c[1] / c[3], c[2] / c[3]];
}

function jpegSize(buf) {
  assert.equal(buf.readUInt16BE(0), 0xffd8, 'JPEG SOI marker');
  let o = 2;
  while (o + 9 < buf.length) {
    const marker = buf.readUInt16BE(o);
    if (marker >= 0xffc0 && marker <= 0xffcf && ![0xffc4, 0xffc8, 0xffcc].includes(marker)) {
      return { h: buf.readUInt16BE(o + 5), w: buf.readUInt16BE(o + 7) };
    }
    o += 2 + buf.readUInt16BE(o + 2);
  }
  throw new Error('no SOF marker');
}

// Every bundle file the guide renders read (mirrors static_meshes / static_inputs_sha in the tool).
const statics = art.meshes.filter((m) => !m.dynamic && !m.cutaway);
const STATIC_FILES = [...new Set(statics.flatMap((m) => [m.file, ...['alb', 'orm', 'nrm'].map((k) => art.materials[m.material][k])]))].sort();
const STATIC_PRESENT = STATIC_FILES.filter((f) => existsSync(new URL(f, BUNDLE)));
const SKIP_STATIC = STATIC_PRESENT.length === 0 ? 'no static .hmesh / PBR maps on disk — node scripts/fetch_assets.mjs' : false;

// Gitignored outputs the manifest references. None present → skip; any present → all must be.
const PLATES = rooms.flatMap((r) => KINDS.map((k) => r[k]));
const PLATES_PRESENT = PLATES.filter((f) => existsSync(new URL(f, BUNDLE)));
const SKIP_PLATES = PLATES_PRESENT.length === 0 ? 'no plate JPEGs on disk — run tools/build_pop_nb3_plates.py first' : false;
const cacheFiles = existsSync(CACHE) ? readdirSync(CACHE) : [];
const SKIP_CACHE = cacheFiles.length === 0 ? 'no NB3 cache on disk (fresh checkout)' : false;

// ───────────────────────────── manifest (always) ─────────────────────────────

describe('plates_manifest.json', () => {
  test('schema, generator, model and freshness hashes (plates are not stale)', () => {
    assert.equal(manifest.schemaVersion, 1);
    assert.equal(manifest.sceneId, priors.id);
    assert.equal(manifest.generator, 'tools/build_pop_nb3_plates.py');
    assert.equal(manifest.model, 'gemini-nano-banana-3');
    assert.equal(manifest.priors, 'scene_priors.json');
    assert.match(manifest.blender, /^\d+\.\d+\.\d+$/);
    assert.equal(manifest.priorsSha256, sha256(PRIORS_RAW),
      'scene_priors.json changed since the plates were built — rerun tools/build_pop_nb3_plates.py');
    assert.equal(manifest.artManifestSha256, sha256(ART_RAW),
      'art_manifest.json changed since the plates were built — rerun tools/build_pop_nb3_plates.py');
    assert.match(manifest.staticInputsSha256 ?? '', HEX64, 'staticInputsSha256');
    for (const k of ['base', 'torch', 'nrm', 'projection', 'transfer']) {
      assert.equal(typeof manifest.format[k], 'string', `format.${k}`);
      assert.ok(manifest.format[k].length > 0, `format.${k} non-empty`);
    }
    assert.equal(manifest.format.transfer, 'iec-srgb');
    assert.equal(manifest.format.guideMode, GUIDE_MODE, 'plates were built from the textureless semantic guide');
  });

  test('staticInputsSha256 fingerprints the static meshes and PBR maps on disk (geometry edits invalidate plates)',
    { skip: SKIP_STATIC }, () => {
      const missing = STATIC_FILES.filter((f) => !existsSync(new URL(f, BUNDLE)));
      assert.deepEqual(missing, [], `incomplete static art (${STATIC_PRESENT.length}/${STATIC_FILES.length})`);
      const lines = STATIC_FILES.map((f) => `${f}\0${sha256(readFileSync(new URL(f, BUNDLE)))}\n`).join('');
      assert.equal(manifest.staticInputsSha256, sha256(Buffer.from(lines, 'utf8')),
        'a static mesh or PBR map changed since the plates were built — rerun tools/build_pop_nb3_plates.py');
    });

  test('one plate set per scene_priors room, keyed by room id', () => {
    assert.deepEqual(Object.keys(manifest.rooms).sort(), priors.rooms.map((r) => r.id).sort());
    for (const [id, r] of Object.entries(manifest.rooms)) assert.equal(r.roomId, id);
  });

  test('plate paths, 16:9 >= 1080p size and torchGain range', () => {
    for (const r of rooms) {
      for (const k of KINDS) {
        assert.match(r.sha256?.[k] ?? '', HEX64, `${r.roomId} sha256.${k}`);
        // content-hashed: a published path can never be reused for other bytes by a later plate generation
        assert.equal(r[k], `plates/${r.roomId}_${k}_${r.sha256[k].slice(0, 16)}.jpg`, `${r.roomId}.${k}`);
      }
      assert.ok(Number.isInteger(r.width) && Number.isInteger(r.height), `${r.roomId} integer size`);
      assert.ok(r.width >= 1920 && r.height >= 1080, `${r.roomId} ${r.width}x${r.height}`);
      assert.ok(Math.abs(r.width / r.height - 16 / 9) < 1e-6, `${r.roomId} 16:9`);
      assert.ok(r.torchGain > 0.01 && r.torchGain <= 1.01, `${r.roomId} torchGain ${r.torchGain}`);
    }
  });
});

// ───────────────────────────── camera pixel lock (always) ─────────────────────────────

describe('camera2d pixel lock', () => {
  test('eye / target / fovDeg come verbatim from scene_priors.json; camera_rig.js near/far and plate aspect', () => {
    for (const r of rooms) {
      const c = r.camera2d, src = roomById.get(r.roomId).camera2d;
      assert.ok(maxAbsDiff(c.eye, src.pos) < 1e-6, `${r.roomId} eye`);
      assert.ok(maxAbsDiff(c.target, src.target) < 1e-6, `${r.roomId} target`);
      assert.ok(Math.abs(c.fovDeg - src.fovDeg) < 1e-6, `${r.roomId} fovDeg`);
      assert.deepEqual(c.up, [0, 0, 1]);
      assert.ok(Math.abs(c.aspect - r.width / r.height) < 1e-6, `${r.roomId} aspect`);
      assert.equal(c.near, 0.1);
      assert.equal(c.far, 120.0);
    }
  });

  test('camRight / camUp / camBack: orthonormal, right-handed, equal to the mat4LookAt view rows', () => {
    for (const r of rooms) {
      const { camRight: s, camUp: u, camBack: b, eye, target, up } = r.camera2d;
      for (const [name, v] of [['camRight', s], ['camUp', u], ['camBack', b]]) {
        assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-6, `${r.roomId} |${name}|`);
      }
      assert.ok(Math.abs(dot(s, u)) < 1e-6 && Math.abs(dot(s, b)) < 1e-6 && Math.abs(dot(u, b)) < 1e-6, `${r.roomId} orthogonal`);
      assert.ok(maxAbsDiff(cross(s, u), b) < 1e-6, `${r.roomId} right-handed`);
      const view = mat4LookAt(eye, target, up);
      assert.ok(maxAbsDiff(s, [view[0], view[4], view[8]]) < 1e-6, `${r.roomId} camRight = view row 0`);
      assert.ok(maxAbsDiff(u, [view[1], view[5], view[9]]) < 1e-6, `${r.roomId} camUp = view row 1`);
      assert.ok(maxAbsDiff(b, [view[2], view[6], view[10]]) < 1e-6, `${r.roomId} camBack = view row 2`);
    }
  });

  test('viewProj equals camera_rig.js mat4Mul(mat4PerspectiveZO, mat4LookAt)', () => {
    for (const r of rooms) {
      const c = r.camera2d;
      assert.equal(c.viewProj.length, 16);
      const expected = mat4Mul(mat4PerspectiveZO(c.fovDeg * DEG, c.aspect, c.near, c.far), mat4LookAt(c.eye, c.target, c.up));
      assert.ok(maxAbsDiff(c.viewProj, Array.from(expected)) < 1e-5, `${r.roomId} viewProj`);
    }
  });

  test('room centre projects near the plate centre, inside the depth range', () => {
    for (const r of rooms) {
      const { min, max } = roomById.get(r.roomId).bounds;
      const [x, y, z] = project(r.camera2d.viewProj, [0, 1, 2].map((k) => 0.5 * (min[k] + max[k])));
      assert.ok(x > -0.1 && x < 0.1, `${r.roomId} ndc.x ${x}`);
      assert.ok(y > -0.25 && y < 0.25, `${r.roomId} ndc.y ${y}`);
      assert.ok(z > 0 && z < 1, `${r.roomId} ndc.z ${z}`);
    }
  });
});

// ───────────────────────────── HDR split + NB3 lock stats (always) ─────────────────────────────

describe('build stats', () => {
  test('linear-HDR split reconstructs the lit plate and the torch layer is non-trivial', () => {
    for (const r of rooms) {
      const s = r.stats;
      assert.ok(s.reconstructRmseLinear >= 0 && s.reconstructRmseLinear < 0.01, `${r.roomId} RMSE ${s.reconstructRmseLinear}`);
      assert.ok(s.torchMeanLinear > 0.002, `${r.roomId} torch mean ${s.torchMeanLinear}`);
      assert.ok(Math.abs(s.torchMaxLinear - r.torchGain) < 1e-4, `${r.roomId} torchMax ${s.torchMaxLinear} vs torchGain ${r.torchGain}`);
    }
  });

  test(`every NB3 pass stays pixel-locked to its input (<= ${LOCK_MAX_SHIFT_PX} px, <= 1% geometry painted void)`, () => {
    for (const r of rooms) {
      for (const p of PASSES) {
        const shift = r.stats.lockShiftPx?.[p];
        assert.ok(Number.isInteger(shift) && shift >= 0 && shift <= LOCK_MAX_SHIFT_PX, `${r.roomId} ${p} shift ${shift}`);
        const leak = r.stats.voidLeak?.[p];
        assert.ok(Number.isFinite(leak) && leak >= 0 && leak <= VOID_LEAK_MAX, `${r.roomId} ${p} void leak ${leak}`);
      }
    }
  });

  test(`every sconce stays on its projected torch anchor in every pass (score >= ${ANCHOR_MIN_SCORE})`, () => {
    for (const r of rooms) {
      const torches = priors.torches.filter((t) => t.roomId === r.roomId).map((t) => t.id).sort();
      assert.ok(torches.length > 0, `${r.roomId} has torches`);
      for (const p of PASSES) {
        const scores = r.stats.sconceAnchorScore?.[p] ?? {};
        assert.deepEqual(Object.keys(scores).sort(), torches, `${r.roomId} ${p} scores every torch`);
        for (const [t, v] of Object.entries(scores)) {
          assert.ok(v >= ANCHOR_MIN_SCORE && v <= 1, `${r.roomId} ${p} ${t} sconce anchor score ${v}`);
        }
      }
    }
  });

  test('provenance: guide and NB3 cache keys are 16-hex content hashes', () => {
    for (const r of rooms) {
      for (const k of ['guide', ...PASSES]) assert.match(r.sources?.[k] ?? '', /^[0-9a-f]{16}$/, `${r.roomId} sources.${k}`);
    }
  });

  test(`style chain: every other room's lit pass matches ${ANCHOR}'s lit output (or a pinned file)`, () => {
    for (const r of rooms) {
      const ref = r.sources?.styleRef;
      if (/^file:[0-9a-f]{16}$/.test(ref ?? '')) continue;   // --style-ref / --anchor-ref: a pinned approved still
      if (r.roomId === ANCHOR) assert.equal(ref, undefined, `${ANCHOR}: guide alone or a pinned still`);
      else assert.equal(ref, manifest.rooms[ANCHOR]?.sources?.lit, `${r.roomId} sources.styleRef = ${ANCHOR} sources.lit`);
    }
  });
});

// ───────────────────────────── generated binaries ─────────────────────────────

describe('plate JPEGs', { skip: SKIP_PLATES }, () => {
  test('every manifest plate exists once any does', () => {
    const missing = PLATES.filter((f) => !existsSync(new URL(f, BUNDLE)));
    assert.deepEqual(missing, [], `incomplete plates (${PLATES_PRESENT.length}/${PLATES.length}) — missing: ${missing.join(', ')}`);
  });

  test('valid JPEGs at exactly the manifest size, > 30 KB', () => {
    for (const r of rooms) {
      for (const k of KINDS) {
        const url = new URL(r[k], BUNDLE);
        assert.ok(statSync(url).size > 30 * 1024, `${r[k]} size`);
        const { w, h } = jpegSize(readFileSync(url));
        assert.equal(w, r.width, `${r[k]} width`);
        assert.equal(h, r.height, `${r[k]} height`);
      }
    }
  });

  test('each JPEG is the exact file its manifest entry describes (no stale gain / matrix pairing)', () => {
    for (const r of rooms) {
      for (const k of KINDS) {
        assert.equal(sha256(readFileSync(new URL(r[k], BUNDLE))), r.sha256[k], `${r[k]} differs from its manifest entry`);
      }
    }
  });

  test('older plate generations were pruned after the manifest switch (no unreferenced or partial JPEGs)', () => {
    const live = new Set(PLATES.map((f) => f.split('/').pop()));
    const leftovers = readdirSync(new URL('plates/', BUNDLE)).filter((f) => /\.jpg(\.part)?$/.test(f) && !live.has(f));
    assert.deepEqual(leftovers, [], 'plate JPEGs no manifest entry references');
  });
});

describe('NB3 cache', { skip: SKIP_CACHE }, () => {
  test('each manifest source key has its raw output + metadata sidecar (reruns are $0 cache hits)', () => {
    for (const r of rooms) {
      for (const p of PASSES) {
        const stem = `${r.roomId}_${p}_${r.sources[p]}`;
        assert.ok(cacheFiles.some((f) => f === `${stem}.png` || f === `${stem}.jpg`), `${stem} raw output`);
        const meta = JSON.parse(readFileSync(new URL(`${stem}.meta.json`, CACHE), 'utf8'));
        assert.equal(meta.roomId, r.roomId);
        assert.equal(meta.pass, p);
        assert.equal(meta.model, manifest.model);
        assert.match(meta.inputSha256, /^[0-9a-f]{64}$/);
        assert.match(meta.promptSha256, /^[0-9a-f]{64}$/);
      }
      const guides = existsSync(new URL('guides/', CACHE)) ? readdirSync(new URL('guides/', CACHE)) : [];
      for (const [kind, ext] of GUIDE_RENDERS) {
        const f = `${r.roomId}_${kind}_${r.sources.guide}.${ext}`;
        assert.ok(guides.includes(f), `${f} cached`);
      }
    }
  });

  test('style-referenced lit passes record the sha256 of the exact reference image they were sent', () => {
    for (const r of rooms.filter((x) => x.sources.styleRef)) {
      const meta = JSON.parse(readFileSync(new URL(`${r.roomId}_lit_${r.sources.lit}.meta.json`, CACHE), 'utf8'));
      assert.match(meta.styleRefSha256 ?? '', HEX64, `${r.roomId} lit styleRefSha256`);
      if (r.sources.styleRef?.startsWith('file:')) {
        assert.equal(meta.styleRefSha256.slice(0, 16), r.sources.styleRef.slice(5), `${r.roomId} pinned style file`);
        continue;
      }
      const stem = `${ANCHOR}_lit_${r.sources.styleRef}`;
      const raw = cacheFiles.find((f) => f === `${stem}.png` || f === `${stem}.jpg`);
      assert.ok(raw, `${stem} raw output cached`);
      assert.equal(meta.styleRefSha256, sha256(readFileSync(new URL(raw, CACHE))), `${r.roomId} style = ${stem}`);
    }
  });
});

// ───────────────────────────── security / hygiene (always) ─────────────────────────────

describe('security and hygiene', () => {
  const API_KEY = /AIza[0-9A-Za-z_-]{20,}/;
  const ABS_PATH = /\/Users\/|\/home\/|[A-Za-z]:\\Users\\/;
  const texts = [
    ['plates_manifest.json', MANIFEST_RAW],
    ['tools/build_pop_nb3_plates.py', readFileSync(TOOL, 'utf8')],
    ...cacheFiles.filter((f) => f.endsWith('.meta.json')).map((f) => [`nb3_cache/${f}`, readFileSync(new URL(f, CACHE), 'utf8')]),
  ];

  test('no API keys or absolute user paths in the manifest, the tool or cache metadata', () => {
    for (const [name, txt] of texts) {
      assert.ok(!API_KEY.test(txt), `${name} contains an API-key-like string`);
      assert.ok(!ABS_PATH.test(txt), `${name} contains an absolute user path`);
    }
  });

  test('cache metadata never stores the key, and the tool refuses redirects on authenticated requests', () => {
    for (const [name, txt] of texts.filter(([n]) => n.endsWith('.meta.json'))) {
      assert.ok(!/key/i.test(Object.keys(JSON.parse(txt)).join(' ')), `${name} has a key-like field`);
    }
    const src = readFileSync(TOOL, 'utf8');
    assert.match(src, /class NoRedirect\(urllib\.request\.HTTPRedirectHandler\)[\s\S]*?raise RuntimeError/);
    assert.match(src, /build_opener\(NoRedirect\(\)\)/);
  });

  test('guides are textureless renders, and concurrent builds are serialised by an advisory publish lock', () => {
    const src = readFileSync(TOOL, 'utf8');
    assert.match(src, new RegExp(`mode='${GUIDE_MODE}'`));
    assert.doesNotMatch(src, /def (pbr_material|load_texture)\b/, 'no PBR-textured guide materials');
    assert.match(src, /fcntl\.flock\([^)]*LOCK_EX/);
  });

  test('generated plates and the NB3 cache are gitignored', () => {
    const ignore = readFileSync(new URL('.gitignore', ROOT), 'utf8').split('\n');
    assert.ok(ignore.includes('scenes/**/bundle/plates/'), 'plates dir ignored');
    assert.ok(ignore.includes('scenes/**/assets/nb3_cache/'), 'nb3 cache ignored');
  });
});
