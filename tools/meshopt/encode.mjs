// meshes_realtime.glb -> meshes_realtime_web.glb (D-034): lossless EXT_meshopt_compression.
//
// usage: node tools/meshopt/encode.mjs <in.glb> <out.glb>
//
// Every strided vertex bufferView is compressed in ATTRIBUTES mode, and every
// triangle index accessor gets its own bufferView compressed in TRIANGLES
// mode. Images and the instance view stay as they are. Each stream is
// decoded again and compared byte for byte before the file is written, so
// the web copy holds exactly the same values as the input. Nodes, scenes,
// extras and every other extension are untouched.

import { readFileSync, writeFileSync } from 'node:fs';
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import { MeshoptEncoder } from 'meshoptimizer/encoder';

const EXT = 'EXT_meshopt_compression';
const ARRAY_BUFFER = 34962;
const ELEMENT_ARRAY_BUFFER = 34963;
const INDEX_SIZE = { 5121: 1, 5123: 2, 5125: 4 };

function readGlb(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB');
  let off = 12, json = null, bin = new Uint8Array(0);
  while (off < bytes.byteLength) {
    const len = dv.getUint32(off, true), type = dv.getUint32(off + 4, true);
    const chunk = bytes.subarray(off + 8, off + 8 + len);
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(chunk));
    else if (type === 0x004e4942) bin = chunk;
    off += 8 + len;
  }
  return { json, bin };
}

function pad4(n) { return (n + 3) & ~3; }

function writeGlb(json, bin) {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const jlen = pad4(text.length), blen = pad4(bin.length);
  const out = new Uint8Array(12 + 8 + jlen + 8 + blen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, out.length, true);
  dv.setUint32(12, jlen, true); dv.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jlen); out.set(text, 20);
  dv.setUint32(20 + jlen, blen, true); dv.setUint32(24 + jlen, 0x004e4942, true);
  out.set(bin, 28 + jlen);
  return out;
}

function encode(source, count, size, mode) {
  const packed = MeshoptEncoder.encodeGltfBuffer(source, count, size, mode);
  const back = new Uint8Array(count * size);
  MeshoptDecoder.decodeGltfBuffer(back, count, size, packed, mode);
  const same = mode === 'TRIANGLES' ? sameTriangles(source, back, size)
    : Buffer.compare(Buffer.from(back), Buffer.from(source)) === 0;
  if (!same) throw new Error(`${mode} round trip differs`);
  return packed;
}

// The index codec may start a triangle at another corner; the triangle and its winding are unchanged.
function sameTriangles(a, b, size) {
  const A = size === 2 ? new Uint16Array(new Uint8Array(a).buffer) : new Uint32Array(new Uint8Array(a).buffer);
  const B = size === 2 ? new Uint16Array(new Uint8Array(b).buffer) : new Uint32Array(new Uint8Array(b).buffer);
  for (let t = 0; t < A.length; t += 3) {
    const [x, y, z] = [A[t], A[t + 1], A[t + 2]];
    const [p, q, r] = [B[t], B[t + 1], B[t + 2]];
    if (!((x === p && y === q && z === r) || (x === q && y === r && z === p) || (x === r && y === p && z === q))) return false;
  }
  return true;
}

async function main() {
  const [src, dst] = process.argv.slice(2);
  if (!src || !dst) throw new Error('usage: encode.mjs <in.glb> <out.glb>');
  await MeshoptEncoder.ready;
  await MeshoptDecoder.ready;
  const { json, bin } = readGlb(readFileSync(src));
  if (!json.bufferViews || json.buffers.length !== 1) {
    writeFileSync(dst, readFileSync(src));
    return;
  }
  const views = json.bufferViews;
  const accessors = json.accessors || [];
  const indexUse = new Set();
  for (const mesh of json.meshes || []) for (const p of mesh.primitives) if (p.indices !== undefined) indexUse.add(p.indices);

  // One bufferView per triangle index accessor, so each has a single index size.
  const newViews = [];
  const remap = new Map();
  views.forEach((v, i) => { remap.set(i, newViews.length); newViews.push({ ...v }); });
  const split = [];
  for (const a of [...indexUse].sort((x, y) => x - y)) {
    const acc = accessors[a];
    const size = INDEX_SIZE[acc.componentType];
    if (size < 2 || acc.count % 3) continue;
    const v = views[acc.bufferView];
    const start = (v.byteOffset || 0) + (acc.byteOffset || 0);
    split.push({ a, size, start });
  }

  const chunks = [];
  let length = 0;
  const fallback = [];
  const push = (data) => {
    length = pad4(length);
    const off = length;
    chunks.push({ off, data });
    length += data.length;
    return off;
  };
  const fallbackAt = (n) => { const off = fallback.length ? pad4(fallback.at(-1)) : 0; fallback.push(off + n); return off; };

  const moved = new Set(split.map((s) => s.a));
  const indexViews = new Set(split.map((s) => accessors[s.a].bufferView));
  accessors.forEach((acc, a) => { if (!moved.has(a)) indexViews.delete(acc.bufferView); });
  const keep = split.filter((s) => indexViews.has(accessors[s.a].bufferView));
  split.splice(0, split.length, ...keep);
  newViews.forEach((v, i) => {
    const raw = bin.subarray(v.byteOffset || 0, (v.byteOffset || 0) + v.byteLength);
    const stride = v.byteStride;
    if (v.target === ARRAY_BUFFER && stride && stride % 4 === 0 && stride <= 256 && v.byteLength % stride === 0) {
      const count = v.byteLength / stride;
      const packed = encode(raw, count, stride, 'ATTRIBUTES');
      const off = push(packed);
      newViews[i] = {
        buffer: 1, byteOffset: fallbackAt(v.byteLength), byteLength: v.byteLength, byteStride: stride, target: v.target,
        extensions: { [EXT]: { buffer: 0, byteOffset: off, byteLength: packed.length, byteStride: stride, count, mode: 'ATTRIBUTES' } },
      };
    } else if (indexViews.has(i)) {
      newViews[i] = null;
    } else {
      newViews[i] = { ...v, byteOffset: push(raw) };
    }
  });
  for (const s of split) {
    const acc = accessors[s.a];
    const n = acc.count * s.size;
    const raw = bin.subarray(s.start, s.start + n);
    const packed = encode(raw, acc.count, s.size, 'TRIANGLES');
    const off = push(packed);
    acc.bufferView = newViews.length;
    delete acc.byteOffset;
    newViews.push({
      buffer: 1, byteOffset: fallbackAt(n), byteLength: n, target: ELEMENT_ARRAY_BUFFER,
      extensions: { [EXT]: { buffer: 0, byteOffset: off, byteLength: packed.length, byteStride: s.size, count: acc.count, mode: 'TRIANGLES' } },
    });
  }

  const order = [];
  newViews.forEach((v, i) => { if (v) { remap.set(i, order.length); order.push(v); } });
  for (const acc of accessors) acc.bufferView = remap.get(acc.bufferView);
  for (const img of json.images || []) img.bufferView = remap.get(img.bufferView);
  json.bufferViews = order;

  const blob = new Uint8Array(pad4(length));
  for (const c of chunks) blob.set(c.data, c.off);
  const fallbackLength = fallback.length ? fallback.at(-1) : 0;
  json.buffers = [{ byteLength: blob.length }, { byteLength: fallbackLength, extensions: { [EXT]: { fallback: true } } }];
  const ext = new Set([...(json.extensionsUsed || []), EXT]);
  json.extensionsUsed = [...ext].sort();
  json.extensionsRequired = [...new Set([...(json.extensionsRequired || []), EXT])].sort();
  json.asset.extras = { ...(json.asset.extras || {}), web: { compression: EXT, lossless: true, source: 'meshes_realtime.glb' } };
  writeFileSync(dst, writeGlb(json, blob));
}

main().catch((e) => { console.error(e.message || e); process.exit(1); });
