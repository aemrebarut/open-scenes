// Scene-Independent Cluster-Only 4x MSAA Virtualized Geometry Engine (WebGPU 1.0 Core)
// Uses Apache-2.0 VGM3 / VMZ8 cluster DAG format from webgpu-virtual-mesh,
// omitting the 1-spp VisBuffer & pixel-center triangle compactor so assets render
// natively inside any scene's 4x MSAA forward pipeline with full double-sided & MRT support.

import { decodeVmz8SinglePage } from './vgm_meshlet_decoder.js';

const VGM_MAGIC = 0x334d4756; // "VGM3"
const VGM_FLAG_HAS_UVS = 8;
const INVALID_GROUP = 0xffffffff;
const PAGE_NOT_RESIDENT = 0xffffffff;
const CLUSTER_META_BYTES = 80;
const UNIFORM_BYTES = 256; // 64 floats (16-byte aligned)

function extractFrustumPlanesWebGPU(vp, out24) {
  // Column-major mat4x4: row r = [vp[r], vp[4+r], vp[8+r], vp[12+r]]
  const r0x = vp[0], r0y = vp[4], r0z = vp[8],  r0w = vp[12];
  const r1x = vp[1], r1y = vp[5], r1z = vp[9],  r1w = vp[13];
  const r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
  const r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];
  const planes = [
    [r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w], // left
    [r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w], // right
    [r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w], // bottom
    [r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w], // top
    [r2x,       r2y,       r2z,       r2w      ], // near (WebGPU NDC z >= 0)
    [r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w], // far  (WebGPU NDC z <= w)
  ];
  for (let i = 0; i < 6; i++) {
    const p = planes[i];
    const inv = 1.0 / Math.max(Math.hypot(p[0], p[1], p[2]), 1e-8);
    out24[i * 4 + 0] = p[0] * inv;
    out24[i * 4 + 1] = p[1] * inv;
    out24[i * 4 + 2] = p[2] * inv;
    out24[i * 4 + 3] = p[3] * inv;
  }
}

export function buildInstanceTRS(pos, rotZ, scale) {
  // Z-up rotation around Z (yaw) + uniform scale + translation, column-major
  const c = Math.cos(rotZ), s = Math.sin(rotZ);
  const sx = Array.isArray(scale) ? scale[0] : scale;
  const sy = Array.isArray(scale) ? scale[1] : scale;
  const sz = Array.isArray(scale) ? scale[2] : scale;
  const model = new Float32Array([
     c * sx, s * sx, 0,  0,
    -s * sy, c * sy, 0,  0,
     0,      0,      sz, 0,
     pos[0], pos[1], pos[2], 1,
  ]);
  const normalMat = new Float32Array([
     c / sx, s / sx, 0, 0,
    -s / sy, c / sy, 0, 0,
     0,      0,  1 / sz, 0,
     0,      0,      0, 1,
  ]);
  return { model, normalMat, maxScale: Math.max(sx, sy, sz) };
}

function parseVgmHeader(dv) {
  const magic = dv.getUint32(0, true);
  if (magic !== VGM_MAGIC) throw new Error(`Invalid VGM3 magic: 0x${magic.toString(16)}`);
  const aabbMin = [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)];
  const aabbMax = [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)];
  return {
    version: dv.getUint32(4, true),
    flags: dv.getUint32(8, true),
    totalClusters: dv.getUint32(12, true),
    totalPages: dv.getUint32(16, true),
    rootPageCount: dv.getUint32(20, true),
    maxLodLevel: dv.getUint32(24, true),
    sourceTriangleCount: dv.getUint32(28, true),
    sourceVertexCount: dv.getUint32(32, true),
    totalDagTriangles: dv.getUint32(36, true),
    maxPageBytes: dv.getUint32(40, true),
    totalGroups: dv.getUint32(44, true),
    aabbMin,
    aabbMax,
    aabbExtent: [
      Math.max(aabbMax[0] - aabbMin[0], 1e-5),
      Math.max(aabbMax[1] - aabbMin[1], 1e-5),
      Math.max(aabbMax[2] - aabbMin[2], 1e-5),
    ],
    clusterMetaOffset: Number(dv.getBigUint64(80, true)),
    pageTableOffset: Number(dv.getBigUint64(88, true)),
    groupDirOffset: Number(dv.getBigUint64(96, true)),
    groupDepsOffset: Number(dv.getBigUint64(104, true)),
    pageDataOffset: Number(dv.getBigUint64(112, true)),
    totalGroupDeps: dv.getUint32(120, true),
    rootGroupId: dv.getUint32(124, true),
  };
}

function parseVgmMeta(buf) {
  const dv = new DataView(buf);
  const header = parseVgmHeader(dv);
  const clusterMetaBytes = new Uint8Array(buf, header.clusterMetaOffset, header.totalClusters * CLUSTER_META_BYTES).slice();

  const pages = new Array(header.totalPages);
  for (let p = 0; p < header.totalPages; p++) {
    const o = header.pageTableOffset + p * 32;
    pages[p] = {
      pageId: p,
      byteOffset: Number(dv.getBigUint64(o + 0, true)),
      byteSize: dv.getUint32(o + 8, true),
      decodedByteSize: dv.getUint32(o + 12, true),
      clusterStart: dv.getUint32(o + 16, true),
      clusterCount: dv.getUint32(o + 20, true),
      groupCount: dv.getUint32(o + 24, true),
      lodLevel: dv.getUint32(o + 28, true),
    };
  }

  const flatDeps = new Uint32Array(buf, header.groupDepsOffset, header.totalGroupDeps);
  const groups = new Array(header.totalGroups);
  for (let g = 0; g < header.totalGroups; g++) {
    const o = header.groupDirOffset + g * 16;
    const pageId = dv.getUint32(o + 0, true);
    const depOff = dv.getUint32(o + 4, true);
    const depCnt = dv.getUint32(o + 8, true);
    const lodLevel = dv.getUint32(o + 12, true);
    const parentGroups = [];
    for (let k = 0; k < depCnt; k++) parentGroups.push(flatDeps[depOff + k]);
    groups[g] = { groupId: g, pageId, parentGroups, lodLevel };
  }

  // Topological sort order (parents before children) for O(V+E) group readiness propagation
  const indeg = new Uint32Array(header.totalGroups);
  const children = Array.from({ length: header.totalGroups }, () => []);
  for (let g = 0; g < header.totalGroups; g++) {
    indeg[g] = groups[g].parentGroups.length;
    for (const pg of groups[g].parentGroups) children[pg].push(g);
  }
  const topo = new Uint32Array(header.totalGroups);
  let qHead = 0, qTail = 0;
  for (let g = 0; g < header.totalGroups; g++) {
    if (indeg[g] === 0) topo[qTail++] = g;
  }
  while (qHead < qTail) {
    const u = topo[qHead++];
    for (const v of children[u]) {
      if (--indeg[v] === 0) topo[qTail++] = v;
    }
  }
  // Fallback if cyclic (should never happen in a valid DAG)
  if (qTail < header.totalGroups) {
    for (let g = 0; g < header.totalGroups; g++) topo[g] = g;
  }

  return { header, clusterMetaBytes, pages, groups, topo };
}

// =========================================================================
// ISOLATED COMPUTE SHADER: Cluster-Only DAG Cut + Frustum Cull (WebGPU 1.0 Core)
//   - 7 storage buffers (<= 8 universal core limit)
//   - No triangle compactor, no pixel-center rejection, no backface rejection
//   - 4 drawIndirect buckets encoded in firstVertex (0/512/1024/1536), firstInstance=0
// =========================================================================
const VGM_CULL_WGSL = /* wgsl */ `
const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;

struct VgmCullUniforms {
  frustumPlanes: array<vec4<f32>, 6>, // 96B
  camPosAndProjScale: vec4<f32>,      // 112B: xyz = camPos, w = projScale
  threshAndFlags: vec4<f32>,          // 128B: x = errorThresholdPx, y = streamingOn, z = enableFrustum, w = pad
  aabbMinAndMeta: vec4<f32>,          // 144B: xyz = aabbMin, w = invPosMax
  aabbExtentAndPad: vec4<f32>,        // 160B: xyz = aabbExtent, w = 0
  counts: vec4<u32>,                  // 176B: x = totalClusters, y = instanceCount, z = maxVisible, w = groupBitsWordOffset
  flagsU: vec4<u32>,                  // 192B: x = hasUvs (0/1), y = totalGroups, z = totalPages, w = frameIndex
  pad0: vec4<u32>,                    // 208B
  pad1: vec4<u32>,                    // 224B
  pad2: vec4<u32>,                    // 240B
  pad3: vec4<u32>,                    // 256B
};

struct ClusterMeta {
  cullSphere: vec4<f32>,
  ownSphere: vec4<f32>,
  parentSphere: vec4<f32>,
  ownError: f32,
  parentError: f32,
  normalConePacked: u32,
  pageAndChildPage: u32,
  childGroupId: u32,
  clusterDataOff: u32,
  vertCountTriCnt: u32,
  lodAndGroup: u32,
};

struct VgmInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  info: vec4<f32>,        // x = maxScale, y = ageT, z = wetScale, w = instId
  worldSphere: vec4<f32>, // xyz = center, w = radius
};

struct VisibleCluster {
  clusterId: u32,
  instAndMeta: u32, // (bu & 31u) << 23 | (lod & 15u) << 19 | (triCnt & 0xFFu) << 11 | (instIdx & 0x7FFu)
  bvAndFlags: u32,  // (bv & 31u) << 25 | (hasUvs & 1u) << 24 | (vertCnt & 0xFFFFu)
  dataBaseWord: u32,
  h0: u32,
  h1: u32,
  h2Packed: u32,
  uvMin: u32,
};

struct CullControl {
  // 4 DrawIndirectArgs (64B)
  b0VertexCount: u32, b0InstanceCount: atomic<u32>, b0FirstVertex: u32, b0FirstInstance: u32,
  b1VertexCount: u32, b1InstanceCount: atomic<u32>, b1FirstVertex: u32, b1FirstInstance: u32,
  b2VertexCount: u32, b2InstanceCount: atomic<u32>, b2FirstVertex: u32, b2FirstInstance: u32,
  b3VertexCount: u32, b3InstanceCount: atomic<u32>, b3FirstVertex: u32, b3FirstInstance: u32,
  // Stats (32B at byte offset 64)
  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedGroups: atomic<u32>,
  overflowDropped: atomic<u32>,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u: VgmCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> pageTable: array<u32>; // [0..totalPages): wordOffset or PAGE_NOT_RESIDENT; [groupBitsOff..): 1-bit groupReady
@group(0) @binding(3) var<storage, read> instances: array<VgmInstance>;
@group(0) @binding(4) var<storage, read_write> visibleList: array<VisibleCluster>;
@group(0) @binding(5) var<storage, read_write> ctrl: CullControl;
@group(0) @binding(6) var<storage, read_write> groupRequests: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> pagePool: array<u32>;

fn isGroupReady(gid: u32) -> bool {
  let base = u.counts.w;
  let w = pageTable[base + (gid >> 5u)];
  return ((w >> (gid & 31u)) & 1u) != 0u;
}

fn transformSphere(sp: vec4<f32>, model: mat4x4<f32>, sc: f32) -> vec4<f32> {
  return vec4<f32>((model * vec4<f32>(sp.xyz, 1.0)).xyz, sp.w * sc);
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  if (worldErr < 0.0) { return 0.0; }
  if (worldErr > 1e20) { return 1e20; }
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.05);
  return (worldErr * projScale) / dist;
}

fn sphereInFrustum(sphere: vec4<f32>) -> bool {
  let r = sphere.w;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let p = u.frustumPlanes[i];
    if (dot(p.xyz, sphere.xyz) + p.w < -r) { return false; }
  }
  return true;
}

@compute @workgroup_size(64)
fn reset_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x == 0u) {
    ctrl.b0VertexCount = 144u; atomicStore(&ctrl.b0InstanceCount, 0u); ctrl.b0FirstVertex = 0u;    ctrl.b0FirstInstance = 0u;
    ctrl.b1VertexCount = 252u; atomicStore(&ctrl.b1InstanceCount, 0u); ctrl.b1FirstVertex = 512u;  ctrl.b1FirstInstance = 0u;
    ctrl.b2VertexCount = 336u; atomicStore(&ctrl.b2InstanceCount, 0u); ctrl.b2FirstVertex = 1024u; ctrl.b2FirstInstance = 0u;
    ctrl.b3VertexCount = 384u; atomicStore(&ctrl.b3InstanceCount, 0u); ctrl.b3FirstVertex = 1536u; ctrl.b3FirstInstance = 0u;
    atomicStore(&ctrl.visibleClusters, 0u);
    atomicStore(&ctrl.visibleTriangles, 0u);
    atomicStore(&ctrl.frustumCulled, 0u);
    atomicStore(&ctrl.fallbackClusters, 0u);
    atomicStore(&ctrl.requestedGroups, 0u);
    atomicStore(&ctrl.overflowDropped, 0u);
  }
  if (gid.x < u.flagsU.y) {
    atomicStore(&groupRequests[gid.x], 0u);
  }
}

@compute @workgroup_size(64)
fn cull_cluster_dag(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cid = gid.x;
  let instIdx = gid.y;
  if (cid >= u.counts.x || instIdx >= u.counts.y) { return; }

  let inst = instances[instIdx];
  let doFrust = u.threshAndFlags.z > 0.5;
  if (doFrust && !sphereInFrustum(inst.worldSphere)) { return; }

  let cl = clusters[cid];
  let sc = inst.info.x;
  let camPos = u.camPosAndProjScale.xyz;
  let projScale = u.camPosAndProjScale.w;
  let errThresh = u.threshAndFlags.x;

  let wParentSphere = transformSphere(cl.parentSphere, inst.model, sc);
  let parentErrPx = projectError(cl.parentError * sc, wParentSphere, camPos, projScale);
  if (parentErrPx <= errThresh) { return; }

  let ownGroupId = (cl.lodAndGroup >> 8u) & 0xFFFFFFu;
  let ownLod = cl.lodAndGroup & 0xFFu;
  let pageId = cl.pageAndChildPage & 0xFFFFu;
  let pageWordOff = pageTable[pageId];
  let isReady = (pageWordOff != PAGE_NOT_RESIDENT) && isGroupReady(ownGroupId);

  let childGroupId = cl.childGroupId;
  let wOwnSphere = transformSphere(cl.ownSphere, inst.model, sc);
  let ownErrPx = projectError(cl.ownError * sc, wOwnSphere, camPos, projScale);
  let wantsFiner = (childGroupId != INVALID_GROUP) && (ownErrPx > errThresh);

  var isFallback = false;
  if (isReady) {
    if (wantsFiner) {
      if (isGroupReady(childGroupId)) { return; }
      isFallback = true;
    }
  } else {
    if (wantsFiner) { return; }
  }

  let wCullSphere = transformSphere(cl.cullSphere, inst.model, sc);
  if (doFrust && !sphereInFrustum(wCullSphere)) {
    if (isReady) { atomicAdd(&ctrl.frustumCulled, 1u); }
    return;
  }

  let streamingOn = u.threshAndFlags.y > 0.5;
  if (!isReady) {
    if (streamingOn) {
      let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
      let prev = atomicMax(&groupRequests[ownGroupId], prio);
      if (prev == 0u) { atomicAdd(&ctrl.requestedGroups, 1u); }
    }
    return;
  }

  if (streamingOn && isFallback && childGroupId != INVALID_GROUP) {
    let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&groupRequests[childGroupId], prio);
    if (prev == 0u) { atomicAdd(&ctrl.requestedGroups, 1u); }
  }

  let vertCnt = cl.vertCountTriCnt & 0xFFFFu;
  let triCnt = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = u.counts.z;
  let b0Cap = maxVis >> 4u;
  let b1Base = b0Cap;
  let b1Cap = (maxVis * 3u) >> 4u;
  let b2Base = maxVis >> 2u;
  let b2Cap = (maxVis * 5u) >> 4u;
  let b3Base = b2Base + b2Cap;
  let b3Cap = maxVis - b3Base;

  var visIdx = maxVis;
  if (triCnt <= 48u) {
    let li = atomicAdd(&ctrl.b0InstanceCount, 1u);
    if (li < b0Cap) { visIdx = li; }
  } else if (triCnt <= 84u) {
    let li = atomicAdd(&ctrl.b1InstanceCount, 1u);
    if (li < b1Cap) { visIdx = b1Base + li; }
  } else if (triCnt <= 112u) {
    let li = atomicAdd(&ctrl.b2InstanceCount, 1u);
    if (li < b2Cap) { visIdx = b2Base + li; }
  } else {
    let li = atomicAdd(&ctrl.b3InstanceCount, 1u);
    if (li < b3Cap) { visIdx = b3Base + li; }
  }

  if (visIdx >= maxVis) {
    atomicAdd(&ctrl.overflowDropped, 1u);
    return;
  }

  let clusterBaseWord = pageWordOff + cl.clusterDataOff;
  let hasUvs = u.flagsU.x != 0u;
  let h0 = pagePool[clusterBaseWord + 0u];
  let h1 = pagePool[clusterBaseWord + 1u];
  let h2 = pagePool[clusterBaseWord + 2u];
  var uvMin = 0u;
  var bu = 0u;
  var bv = 0u;
  if (hasUvs) {
    uvMin = pagePool[clusterBaseWord + 3u];
    let h4 = pagePool[clusterBaseWord + 4u];
    bu = h4 & 31u;
    bv = (h4 >> 5u) & 31u;
  }
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;
  let vertBits = bx + by + bz + select(22u, 16u, hasUvs) + bu + bv;
  let h2Packed = (h2 & 0xFFFF00FFu) | ((vertBits & 0xFFu) << 8u);
  let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);

  visibleList[visIdx] = VisibleCluster(
    cid,
    ((bu & 31u) << 23u) | ((ownLod & 15u) << 19u) | ((triCnt & 0xFFu) << 11u) | (instIdx & 0x7FFu),
    ((bv & 31u) << 25u) | (select(0u, 1u, hasUvs) << 24u) | (vertCnt & 0xFFFFu),
    dataBaseWord,
    h0,
    h1,
    h2Packed,
    uvMin
  );
  atomicAdd(&ctrl.visibleClusters, 1u);
  atomicAdd(&ctrl.visibleTriangles, triCnt);
  if (isFallback) { atomicAdd(&ctrl.fallbackClusters, 1u); }
}
`;

// =========================================================================
// REUSABLE NATIVE 4x MSAA VERTEX-PULLING WGSL SNIPPET
// Host scene binds @group(1) bindings 0..3 (uniform, rVisible, rPagePool, rInstances)
// alongside its own @group(1) PBR textures/samplers (bindings 4..7) and @group(0) sceneBG!
// =========================================================================
export const VGM_VERTEX_PULL_WGSL = /* wgsl */ `
struct VgmDrawUniforms {
  aabbMinAndInvPosMax: vec4<f32>, // xyz = aabbMin, w = invPosMax
  aabbExtentAndMaxVis: vec4<f32>, // xyz = aabbExtent, w = bitcast<f32>(maxVisible)
};

struct VgmVisibleCluster {
  clusterId: u32,
  instAndMeta: u32,
  bvAndFlags: u32,
  dataBaseWord: u32,
  h0: u32,
  h1: u32,
  h2Packed: u32,
  uvMin: u32,
};

struct VgmInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  info: vec4<f32>,
  worldSphere: vec4<f32>,
};

struct VgmPulledVert {
  valid: bool,
  localPos: vec3<f32>,
  localNrm: vec3<f32>,
  uv: vec2<f32>,
  instIdx: u32,
  clusterId: u32,
  lod: u32,
};

@group(1) @binding(0) var<uniform> vgmU: VgmDrawUniforms;
@group(1) @binding(1) var<storage, read> vgmVisible: array<VgmVisibleCluster>;
@group(1) @binding(2) var<storage, read> vgmPagePool: array<u32>;
@group(1) @binding(3) var<storage, read> vgmInstances: array<VgmInstance>;

fn vgm_decode_oct(ox: f32, oy: f32) -> vec3<f32> {
  var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn vgm_read_u32(baseWord: u32, bitPos: u32) -> u32 {
  let wIdx = baseWord + (bitPos >> 5u);
  let bitOff = bitPos & 31u;
  let w0 = vgmPagePool[wIdx];
  let w1 = vgmPagePool[wIdx + 1u];
  return (w0 >> bitOff) | select(0u, w1 << ((32u - bitOff) & 31u), bitOff != 0u);
}

fn vgm_pull_vertex(vertexIndex: u32, instanceIndex: u32) -> VgmPulledVert {
  var out: VgmPulledVert;
  out.valid = false;
  let bucket = vertexIndex >> 9u;
  let localV = vertexIndex & 511u;
  let mv = bitcast<u32>(vgmU.aabbExtentAndMaxVis.w);
  let b1Base = mv >> 4u;
  let b2Base = mv >> 2u;
  let b3Base = b2Base + ((mv * 5u) >> 4u);
  let bucketBase = select(select(0u, b1Base, bucket == 1u), select(b2Base, b3Base, bucket == 3u), bucket >= 2u);
  let visIdx = bucketBase + instanceIndex;
  let vis = vgmVisible[visIdx];

  let triCnt = (vis.instAndMeta >> 11u) & 0xFFu;
  let triIdx = (localV * 0xAAABu) >> 17u;
  if (triIdx >= triCnt) { return out; }
  let corner = localV - triIdx * 3u;

  let dataBaseWord = vis.dataBaseWord;
  let h0 = vis.h0;
  let h1 = vis.h1;
  let h2p = vis.h2Packed;

  let minX = h0 & 0xFFFFu;
  let minY = h0 >> 16u;
  let minZ = h1 & 0xFFFFu;
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;
  let idxBits = h2p & 15u;
  let triDeltaBits = (h2p >> 4u) & 15u;
  let vertBits = (h2p >> 8u) & 255u;
  let triBitOff = h2p >> 16u;

  let triBits = idxBits + 2u * triDeltaBits;
  let tRaw = vgm_read_u32(dataBaseWord, triBitOff + triIdx * triBits);
  let v0 = tRaw & ((1u << idxBits) - 1u);
  let dShift = select(idxBits, idxBits + triDeltaBits, corner == 2u);
  let dMask = (1u << triDeltaBits) - 1u;
  let localVert = v0 + select(0u, (tRaw >> dShift) & dMask, corner != 0u);

  let vBitPos = localVert * vertBits;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let w0 = vgmPagePool[pWIdx];
  let w1 = vgmPagePool[pWIdx + 1u];
  let w2 = vgmPagePool[pWIdx + 2u];
  var w3 = 0u;
  if (pBitOff + vertBits > 96u) { w3 = vgmPagePool[pWIdx + 3u]; }
  let rShift = (32u - pBitOff) & 31u;
  let nzOff = pBitOff != 0u;
  let q0 = (w0 >> pBitOff) | select(0u, w1 << rShift, nzOff);
  let q1 = (w1 >> pBitOff) | select(0u, w2 << rShift, nzOff);
  let q2 = (w2 >> pBitOff) | select(0u, w3 << rShift, nzOff);

  let bxy = bx + by;
  let posBits = bxy + bz;
  let gx = minX + (q0 & ((1u << bx) - 1u));
  let gy = minY + ((q0 >> bx) & ((1u << by) - 1u));
  var gzRaw = q0 >> bxy;
  if (posBits > 32u) { gzRaw = gzRaw | (q1 << (32u - bxy)); }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));

  var ncRaw: u32;
  if (posBits < 32u) {
    ncRaw = (q0 >> posBits) | select(0u, q1 << ((32u - posBits) & 31u), posBits != 0u);
  } else {
    let ps = posBits - 32u;
    ncRaw = (q1 >> ps) | select(0u, q2 << ((32u - ps) & 31u), ps != 0u);
  }
  let nxQ = ncRaw & 0xFFu;
  let nyQ = (ncRaw >> 8u) & 0xFFu;
  let localN = vgm_decode_oct(
    f32(nxQ) * (1.0 / 127.0) - (128.0 / 127.0),
    f32(nyQ) * (1.0 / 127.0) - (128.0 / 127.0)
  );

  var uv = vec2<f32>(0.0);
  let hasUvs = ((vis.bvAndFlags >> 24u) & 1u) != 0u;
  if (hasUvs) {
    let bu = (vis.instAndMeta >> 23u) & 31u;
    let bv = (vis.bvAndFlags >> 25u) & 31u;
    let minU = vis.uvMin & 0xFFFFu;
    let minV = vis.uvMin >> 16u;
    let uvOff = posBits + 16u;
    var uvRaw: u32;
    if (uvOff < 32u) {
      uvRaw = (q0 >> uvOff) | (q1 << (32u - uvOff));
    } else {
      let us = uvOff - 32u;
      uvRaw = (q1 >> us) | select(0u, q2 << ((32u - us) & 31u), us != 0u);
    }
    let uQ = i32(minU + (uvRaw & ((1u << bu) - 1u))) - 32768;
    let vQ = i32(minV + ((uvRaw >> bu) & ((1u << bv) - 1u))) - 32768;
    uv = vec2<f32>(f32(uQ), f32(vQ)) * (1.0 / 2048.0);
  }

  let invPosMax = vgmU.aabbMinAndInvPosMax.w;
  let aExtQ = vgmU.aabbExtentAndMaxVis.xyz * invPosMax;
  out.valid = true;
  out.localPos = vgmU.aabbMinAndInvPosMax.xyz + vec3<f32>(f32(gx), f32(gy), f32(gz)) * aExtQ;
  out.localNrm = localN;
  out.uv = uv;
  out.instIdx = vis.instAndMeta & 0x7FFu;
  out.clusterId = vis.clusterId;
  out.lod = (vis.instAndMeta >> 19u) & 15u;
  return out;
}
`;

export class VgmClusterAsset {
  constructor(device, url, instancesSpec, options = {}) {
    this.device = device;
    this.url = url;
    this.instancesSpec = instancesSpec;
    this.streaming = !!options.streaming;
    this.errorThresholdPx = options.errorThresholdPx ?? 1.5;
    this.enableFrustum = options.enableFrustum !== false;
    this.maxVisible = options.maxVisible ?? 32768;

    this.meta = null;
    this.loaded = false;
    this.frameIndex = 0;

    // Telemetry
    this.wireBytes = 0;
    this.bootBytes = 0;
    this.gpuPoolBytes = 0;
    this.gpuTotalBufferBytes = 0;
    this.residentPages = 0;
    this.inFlightPages = new Set();
    this.pageResident = null;
    this.pageWordOffset = null;
    this.groupReadyBits = null;
    this.nextPoolWord = 0;
    this.poolCapacityWords = 0;
    this.bootT0 = 0;
    this.timeToCoarseMs = 0;
    this.cutStartMs = 0;
    this.timeToFullMs = 0;
    this.converged = false;
    this.lastStats = {
      visibleClusters: 0,
      visibleTriangles: 0,
      frustumCulled: 0,
      fallbackClusters: 0,
      requestedGroups: 0,
      overflowDropped: 0,
    };

    // Reusable scratch
    this._frust = new Float32Array(24);
    this._uBufData = new ArrayBuffer(UNIFORM_BYTES);
    this._uF32 = new Float32Array(this._uBufData);
    this._uU32 = new Uint32Array(this._uBufData);
    this._readSlots = [];
    this._nextSlot = 0;
  }

  async load() {
    this.bootT0 = performance.now();
    const device = this.device;

    if (!this.streaming) {
      // Full resident boot: fetch entire .vgm once, decode all pages into tight bit-packed GPU pool
      const resp = await fetch(this.url);
      if (!resp.ok) throw new Error(`VGM fetch failed ${resp.status}: ${this.url}`);
      const ab = await resp.arrayBuffer();
      this.wireBytes = ab.byteLength;
      this.bootBytes = ab.byteLength;
      this.meta = parseVgmMeta(ab);
      this._initGpuBuffersResident(ab);
      this.timeToCoarseMs = performance.now() - this.bootT0;
      this.timeToFullMs = this.timeToCoarseMs;
      this.converged = true;
    } else {
      // Zero-server HTTP Range 206 streaming boot: fetch ONLY header+meta+pinned root page!
      const hResp = await fetch(this.url, { headers: { Range: 'bytes=0-127' } });
      if (!hResp.ok && hResp.status !== 206) throw new Error(`VGM header range failed: ${hResp.status}`);
      const hAb = await hResp.arrayBuffer();
      const hdr = parseVgmHeader(new DataView(hAb));
      // Fetch meta prefix + first root page in a single Range request
      // First get pageDir[0] range: pageTableOffset + 32 bytes is inside [0 .. pageDataOffset)
      const metaResp = await fetch(this.url, {
        headers: { Range: `bytes=0-${hdr.pageDataOffset + hdr.maxPageBytes - 1}` },
      });
      if (!metaResp.ok && metaResp.status !== 206) throw new Error(`VGM meta range failed: ${metaResp.status}`);
      const metaAb = await metaResp.arrayBuffer();
      this.wireBytes = hAb.byteLength + metaAb.byteLength;
      this.bootBytes = this.wireBytes;
      this.meta = parseVgmMeta(metaAb);
      this._initGpuBuffersStreaming(metaAb);
      this.timeToCoarseMs = performance.now() - this.bootT0;
      this.cutStartMs = performance.now();
      this.converged = false;
    }

    this._initPipelines();
    this.loaded = true;
    return this;
  }

  _buildInstanceBuffer() {
    const device = this.device;
    const h = this.meta.header;
    const cLoc = [
      0.5 * (h.aabbMin[0] + h.aabbMax[0]),
      0.5 * (h.aabbMin[1] + h.aabbMax[1]),
      0.5 * (h.aabbMin[2] + h.aabbMax[2]),
    ];
    const rLoc = 0.5 * Math.hypot(h.aabbExtent[0], h.aabbExtent[1], h.aabbExtent[2]);

    const n = this.instancesSpec.length;
    const instData = new Float32Array(n * 40); // 160 bytes per VgmInstance
    for (let i = 0; i < n; i++) {
      const sp = this.instancesSpec[i];
      const { model, normalMat, maxScale } = buildInstanceTRS(sp.pos, sp.rotZ || 0, sp.scale ?? 1.0);
      const base = i * 40;
      instData.set(model, base + 0);
      instData.set(normalMat, base + 16);
      instData[base + 32] = maxScale;
      instData[base + 33] = sp.ageT ?? 0.5;
      instData[base + 34] = sp.wetScale ?? 0.85;
      instData[base + 35] = i;
      // World bounding sphere
      const wx = model[0] * cLoc[0] + model[4] * cLoc[1] + model[8] * cLoc[2] + model[12];
      const wy = model[1] * cLoc[0] + model[5] * cLoc[1] + model[9] * cLoc[2] + model[13];
      const wz = model[2] * cLoc[0] + model[6] * cLoc[1] + model[10] * cLoc[2] + model[14];
      instData[base + 36] = wx;
      instData[base + 37] = wy;
      instData[base + 38] = wz;
      instData[base + 39] = rLoc * maxScale;
    }
    this.instancesBuf = device.createBuffer({
      label: 'vgm-instances',
      size: Math.max(160, instData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.instancesBuf, 0, instData);
  }

  _initCommonBuffers(poolBytes) {
    const device = this.device;
    const h = this.meta.header;
    this.groupBitsWordOffset = h.totalPages;
    const groupWords = (h.totalGroups + 31) >>> 5;
    this.pageTableU32 = new Uint32Array(h.totalPages + groupWords);
    this.pageTableU32.fill(PAGE_NOT_RESIDENT, 0, h.totalPages);
    this.pageResident = new Uint8Array(h.totalPages);
    this.pageWordOffset = new Uint32Array(h.totalPages).fill(PAGE_NOT_RESIDENT);

    this.cullUniformBuf = device.createBuffer({
      label: 'vgm-cull-u',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.drawUniformBuf = device.createBuffer({
      label: 'vgm-draw-u',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const du = new ArrayBuffer(32);
    const duF = new Float32Array(du);
    const duU = new Uint32Array(du);
    const isPos15 = ((h.flags >>> 8) & 0x1f) === 15;
    this.invPosMax = isPos15 ? 1.0 / 32767.0 : 1.0 / 16383.0;
    duF[0] = h.aabbMin[0]; duF[1] = h.aabbMin[1]; duF[2] = h.aabbMin[2]; duF[3] = this.invPosMax;
    duF[4] = h.aabbExtent[0]; duF[5] = h.aabbExtent[1]; duF[6] = h.aabbExtent[2]; duU[7] = this.maxVisible;
    device.queue.writeBuffer(this.drawUniformBuf, 0, du);

    this.clusterMetaBuf = device.createBuffer({
      label: 'vgm-cluster-meta',
      size: this.meta.clusterMetaBytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.clusterMetaBuf, 0, this.meta.clusterMetaBytes);

    this.pageTableBuf = device.createBuffer({
      label: 'vgm-page-table',
      size: this.pageTableU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.pagePoolBuf = device.createBuffer({
      label: 'vgm-page-pool',
      size: poolBytes + 16, // +16B tail guard for unconditional 4-word reads
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.gpuPoolBytes = poolBytes + 16;
    this.poolCapacityWords = poolBytes >>> 2;

    this.visibleBuf = device.createBuffer({
      label: 'vgm-visible-clusters',
      size: this.maxVisible * 32,
      usage: GPUBufferUsage.STORAGE,
    });

    this.ctrlBuf = device.createBuffer({
      label: 'vgm-cull-ctrl',
      size: 96,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    });

    const reqBytes = Math.max(4, h.totalGroups * 4);
    this.groupReqBuf = device.createBuffer({
      label: 'vgm-group-reqs',
      size: reqBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this._buildInstanceBuffer();

    // 2-slot async readback ring (stats: 32B + groupRequests when streaming)
    const rbBytes = 32 + (this.streaming ? reqBytes : 0);
    this._readSlots = [0, 1].map((i) => ({
      buf: device.createBuffer({
        label: `vgm-rb-${i}`,
        size: rbBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
      busy: false,
      reqBytes: this.streaming ? reqBytes : 0,
    }));

    this.gpuTotalBufferBytes =
      this.clusterMetaBuf.size +
      this.pageTableBuf.size +
      this.pagePoolBuf.size +
      this.visibleBuf.size +
      this.ctrlBuf.size +
      this.groupReqBuf.size +
      this.instancesBuf.size;
  }

  _initGpuBuffersResident(fullAb) {
    const { header, pages } = this.meta;
    let totalDecBytes = 0;
    for (const p of pages) totalDecBytes += (p.decodedByteSize + 3) & ~3;
    this._initCommonBuffers(totalDecBytes);

    const poolAll = new Uint8Array(totalDecBytes + 16);
    let byteCursor = 0;
    for (const p of pages) {
      const slice = new Uint8Array(fullAb, p.byteOffset, p.byteSize);
      const dec = decodeVmz8SinglePage(slice, header.aabbExtent);
      poolAll.set(dec, byteCursor);
      this.pageWordOffset[p.pageId] = byteCursor >>> 2;
      this.pageTableU32[p.pageId] = byteCursor >>> 2;
      this.pageResident[p.pageId] = 1;
      byteCursor += (dec.byteLength + 3) & ~3;
    }
    this.residentPages = pages.length;
    this.nextPoolWord = byteCursor >>> 2;
    this.device.queue.writeBuffer(this.pagePoolBuf, 0, poolAll);
    this._recomputeAndUploadGroupReady();
  }

  _initGpuBuffersStreaming(metaAb) {
    const { header, pages } = this.meta;
    let totalDecBytes = 0;
    for (const p of pages) totalDecBytes += (p.decodedByteSize + 3) & ~3;
    // Bounded arena sized cleanly to the asset's decoded pool (or cap if huge)
    this._initCommonBuffers(totalDecBytes);

    // Install pinned root page(s) directly from boot prefix
    for (let r = 0; r < header.rootPageCount; r++) {
      const p = pages[r];
      if (p.byteOffset + p.byteSize <= metaAb.byteLength) {
        const slice = new Uint8Array(metaAb, p.byteOffset, p.byteSize);
        this._installDecodedPage(p.pageId, decodeVmz8SinglePage(slice, header.aabbExtent));
      }
    }
    this._recomputeAndUploadGroupReady();
  }

  _installDecodedPage(pageId, decBytes) {
    if (this.pageResident[pageId]) return;
    const words = (decBytes.byteLength + 3) >>> 2;
    if (this.nextPoolWord + words > this.poolCapacityWords) return;
    const wordOff = this.nextPoolWord;
    this.nextPoolWord += words;
    const aligned = (decBytes.byteLength & 3) === 0 ? decBytes : (() => {
      const tmp = new Uint8Array(words * 4);
      tmp.set(decBytes);
      return tmp;
    })();
    this.device.queue.writeBuffer(this.pagePoolBuf, wordOff * 4, aligned);
    this.pageWordOffset[pageId] = wordOff;
    this.pageTableU32[pageId] = wordOff;
    this.pageResident[pageId] = 1;
    this.residentPages++;
  }

  _recomputeAndUploadGroupReady() {
    const { header, groups, topo } = this.meta;
    const ready = new Uint8Array(header.totalGroups);
    for (let i = 0; i < topo.length; i++) {
      const gId = topo[i];
      const g = groups[gId];
      if (!this.pageResident[g.pageId]) continue;
      let ok = true;
      for (let k = 0; k < g.parentGroups.length; k++) {
        if (!ready[g.parentGroups[k]]) { ok = false; break; }
      }
      if (ok) ready[gId] = 1;
    }
    const base = this.groupBitsWordOffset;
    const nWords = (header.totalGroups + 31) >>> 5;
    for (let w = 0; w < nWords; w++) this.pageTableU32[base + w] = 0;
    for (let g = 0; g < header.totalGroups; g++) {
      if (ready[g]) this.pageTableU32[base + (g >>> 5)] |= (1 << (g & 31)) >>> 0;
    }
    this.device.queue.writeBuffer(this.pageTableBuf, 0, this.pageTableU32);
  }

  _initPipelines() {
    const device = this.device;
    const mod = device.createShaderModule({ label: 'vgm-cull-mod', code: VGM_CULL_WGSL });
    this.cullBGL = device.createBindGroupLayout({
      label: 'vgm-cull-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.cullBGL] });
    this.resetPipe = device.createComputePipeline({
      label: 'vgm-reset-cull',
      layout,
      compute: { module: mod, entryPoint: 'reset_cull' },
    });
    this.cullPipe = device.createComputePipeline({
      label: 'vgm-cull-dag',
      layout,
      compute: { module: mod, entryPoint: 'cull_cluster_dag' },
    });
    this.cullBG = device.createBindGroup({
      label: 'vgm-cull-bg',
      layout: this.cullBGL,
      entries: [
        { binding: 0, resource: { buffer: this.cullUniformBuf } },
        { binding: 1, resource: { buffer: this.clusterMetaBuf } },
        { binding: 2, resource: { buffer: this.pageTableBuf } },
        { binding: 3, resource: { buffer: this.instancesBuf } },
        { binding: 4, resource: { buffer: this.visibleBuf } },
        { binding: 5, resource: { buffer: this.ctrlBuf } },
        { binding: 6, resource: { buffer: this.groupReqBuf } },
        { binding: 7, resource: { buffer: this.pagePoolBuf } },
      ],
    });
  }

  /** Reset cold residency for a streaming cut benchmark (keeps only pinned root page 0!). */
  resetColdResidency() {
    if (!this.streaming || !this.loaded) return;
    const h = this.meta.header;
    this.inFlightPages.clear();
    for (let p = h.rootPageCount; p < h.totalPages; p++) {
      this.pageResident[p] = 0;
      this.pageWordOffset[p] = PAGE_NOT_RESIDENT;
      this.pageTableU32[p] = PAGE_NOT_RESIDENT;
    }
    this.residentPages = h.rootPageCount;
    let wCursor = 0;
    for (let r = 0; r < h.rootPageCount; r++) {
      wCursor += (this.meta.pages[r].decodedByteSize + 3) >>> 2;
    }
    this.nextPoolWord = wCursor;
    this.wireBytes = this.bootBytes;
    this.cutStartMs = performance.now();
    this.timeToFullMs = 0;
    this.converged = false;
    this._recomputeAndUploadGroupReady();
  }

  /** Build @group(1) bind group entries (bindings 0..3) for the host 4x MSAA forward pipeline. */
  getDrawBindGroupEntries() {
    return [
      { binding: 0, resource: { buffer: this.drawUniformBuf } },
      { binding: 1, resource: { buffer: this.visibleBuf } },
      { binding: 2, resource: { buffer: this.pagePoolBuf } },
      { binding: 3, resource: { buffer: this.instancesBuf } },
    ];
  }

  /** Encode cluster-only DAG cut + frustum cull compute pass. */
  encodeCull(enc, { viewProj, camPos, viewportH, fy }) {
    if (!this.loaded) return;
    const h = this.meta.header;
    extractFrustumPlanesWebGPU(viewProj, this._frust);
    const f32 = this._uF32;
    const u32 = this._uU32;
    f32.set(this._frust, 0); // 0..23
    f32[24] = camPos[0]; f32[25] = camPos[1]; f32[26] = camPos[2];
    f32[27] = viewportH * fy; // exact Scene 03 projScale = H * fy (since P[1][1] = 2 * fy!)
    f32[28] = this.errorThresholdPx;
    f32[29] = this.streaming ? 1.0 : 0.0;
    f32[30] = this.enableFrustum ? 1.0 : 0.0;
    f32[31] = 0.0;
    f32[32] = h.aabbMin[0]; f32[33] = h.aabbMin[1]; f32[34] = h.aabbMin[2]; f32[35] = this.invPosMax;
    f32[36] = h.aabbExtent[0]; f32[37] = h.aabbExtent[1]; f32[38] = h.aabbExtent[2]; f32[39] = 0.0;
    u32[40] = h.totalClusters;
    u32[41] = this.instancesSpec.length;
    u32[42] = this.maxVisible;
    u32[43] = this.groupBitsWordOffset;
    u32[44] = (h.flags & VGM_FLAG_HAS_UVS) !== 0 ? 1 : 0;
    u32[45] = h.totalGroups;
    u32[46] = h.totalPages;
    u32[47] = this.frameIndex++;
    this.device.queue.writeBuffer(this.cullUniformBuf, 0, this._uBufData);

    const cp = enc.beginComputePass({ label: 'vgm-cull-pass' });
    cp.setPipeline(this.resetPipe);
    cp.setBindGroup(0, this.cullBG);
    cp.dispatchWorkgroups(Math.max(1, Math.ceil(h.totalGroups / 64)));
    cp.setPipeline(this.cullPipe);
    cp.setBindGroup(0, this.cullBG);
    cp.dispatchWorkgroups(Math.ceil(h.totalClusters / 64), this.instancesSpec.length);
    cp.end();

    // Queue async readback into a free staging slot
    const slot = this._readSlots[this._nextSlot];
    if (!slot.busy) {
      enc.copyBufferToBuffer(this.ctrlBuf, 64, slot.buf, 0, 32);
      if (this.streaming && slot.reqBytes > 0) {
        enc.copyBufferToBuffer(this.groupReqBuf, 0, slot.buf, 32, slot.reqBytes);
      }
      this._pendingSlot = slot;
      this._nextSlot = (this._nextSlot + 1) % this._readSlots.length;
    } else {
      this._pendingSlot = null;
    }
  }

  /** Call right after device.queue.submit() to kick async stats/streaming feedback. */
  afterSubmit() {
    const slot = this._pendingSlot;
    this._pendingSlot = null;
    if (!slot || slot.busy) return;
    slot.busy = true;
    slot.buf.mapAsync(GPUMapMode.READ).then(() => {
      try {
        const ab = slot.buf.getMappedRange();
        const st = new Uint32Array(ab, 0, 8);
        this.lastStats = {
          visibleClusters: st[0],
          visibleTriangles: st[1],
          frustumCulled: st[2],
          fallbackClusters: st[3],
          requestedGroups: st[4],
          overflowDropped: st[5],
        };
        if (this.streaming) {
          const reqs = new Uint32Array(ab, 32, this.meta.header.totalGroups).slice();
          this._processStreamingRequests(reqs);
        }
      } finally {
        slot.buf.unmap();
        slot.busy = false;
      }
    }).catch(() => { slot.busy = false; });
  }

  _processStreamingRequests(reqs) {
    const { groups, pages } = this.meta;
    const neededPages = new Map(); // pageId -> max prio
    const visited = new Uint8Array(groups.length);
    const stack = [];
    for (let g = 0; g < reqs.length; g++) {
      const p = reqs[g];
      if (p === 0) continue;
      stack.push(g);
      while (stack.length > 0) {
        const cur = stack.pop();
        if (visited[cur]) continue;
        visited[cur] = 1;
        const grp = groups[cur];
        if (!this.pageResident[grp.pageId] && !this.inFlightPages.has(grp.pageId)) {
          const prev = neededPages.get(grp.pageId) || 0;
          if (p > prev) neededPages.set(grp.pageId, p);
        }
        for (const pg of grp.parentGroups) {
          if (!visited[pg] && !this.pageResident[groups[pg].pageId]) stack.push(pg);
        }
      }
    }

    if (neededPages.size === 0) {
      if (!this.converged && this.inFlightPages.size === 0 && this.lastStats.fallbackClusters === 0 && this.lastStats.requestedGroups === 0) {
        this.converged = true;
        this.timeToFullMs = performance.now() - this.cutStartMs;
      }
      return;
    }

    // Pick top-priority missing pages (up to 48 per burst) & coalesce contiguous byte ranges!
    const sorted = Array.from(neededPages.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 48)
      .map(([pid]) => pages[pid])
      .sort((a, b) => a.byteOffset - b.byteOffset);

    const ranges = [];
    for (const pg of sorted) {
      this.inFlightPages.add(pg.pageId);
      const last = ranges[ranges.length - 1];
      if (last && pg.byteOffset - last.end <= 16384 && (pg.byteOffset + pg.byteSize - last.start) <= 262144) {
        last.end = pg.byteOffset + pg.byteSize;
        last.pages.push(pg);
      } else {
        ranges.push({ start: pg.byteOffset, end: pg.byteOffset + pg.byteSize, pages: [pg] });
      }
    }

    for (const rg of ranges) {
      fetch(`${this.url}?r=${rg.start}-${rg.end - 1}`, {
        headers: { Range: `bytes=${rg.start}-${rg.end - 1}` },
      })
        .then((r) => {
          if (!r.ok && r.status !== 206) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then((ab) => {
          this.wireBytes += ab.byteLength;
          let installedAny = false;
          for (const pg of rg.pages) {
            this.inFlightPages.delete(pg.pageId);
            const relOff = pg.byteOffset - rg.start;
            if (relOff + pg.byteSize <= ab.byteLength) {
              const dec = decodeVmz8SinglePage(new Uint8Array(ab, relOff, pg.byteSize), this.meta.header.aabbExtent);
              this._installDecodedPage(pg.pageId, dec);
              installedAny = true;
            }
          }
          if (installedAny) this._recomputeAndUploadGroupReady();
        })
        .catch((err) => {
          console.warn('[VGM stream range error]', err);
          for (const pg of rg.pages) this.inFlightPages.delete(pg.pageId);
        });
    }
  }

  /** Emit the 4 indirect bucket draws inside any native 4x MSAA GPURenderPassEncoder. */
  encodeDraw(rp) {
    if (!this.loaded) return;
    rp.drawIndirect(this.ctrlBuf, 0);
    rp.drawIndirect(this.ctrlBuf, 16);
    rp.drawIndirect(this.ctrlBuf, 32);
    rp.drawIndirect(this.ctrlBuf, 48);
  }

  getMetrics() {
    return {
      streaming: this.streaming,
      errorThresholdPx: this.errorThresholdPx,
      sourceTriangles: this.meta?.header.sourceTriangleCount ?? 0,
      effectiveSourceTriangles: (this.meta?.header.sourceTriangleCount ?? 0) * this.instancesSpec.length,
      totalDagClusters: this.meta?.header.totalClusters ?? 0,
      totalPages: this.meta?.header.totalPages ?? 0,
      residentPages: this.residentPages,
      wireBytes: this.wireBytes,
      bootBytes: this.bootBytes,
      gpuPoolBytes: this.gpuPoolBytes,
      gpuTotalBufferBytes: this.gpuTotalBufferBytes,
      timeToCoarseMs: Math.round(this.timeToCoarseMs * 10) / 10,
      timeToFullMs: Math.round(this.timeToFullMs * 10) / 10,
      converged: this.converged,
      ...this.lastStats,
    };
  }
}
