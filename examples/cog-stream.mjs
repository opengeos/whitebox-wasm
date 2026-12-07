// Stream a window out of a remote Cloud Optimized GeoTIFF using HTTP range
// requests - fetching only the header and the tiles that overlap the window,
// never the whole file.
//
//   node examples/cog-stream.mjs [url] [x y w h]
//
// The wasm module does no network I/O; it parses the header and tells us which
// byte ranges to fetch. JS issues the range requests and feeds tiles back.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import init, { CogStream } from "../crates/whitebox-wasm/pkg/whitebox_wasm.js";

const wasmPath = fileURLToPath(new URL("../crates/whitebox-wasm/pkg/whitebox_wasm_bg.wasm", import.meta.url));
await init({ module_or_path: readFileSync(wasmPath) });

const url = process.argv[2] || "https://data.source.coop/giswqs/opengeos/dem.tif";
const rawArgs = process.argv.slice(3);
const optInt = (raw, min, fallback) => {
  if (raw === undefined || raw === "") return fallback;
  const v = Number(raw);
  return Number.isInteger(v) && v >= min ? v : fallback;
};
const win = {
  x: optInt(rawArgs[0], 0, 1200),
  y: optInt(rawArgs[1], 0, 800),
  w: optInt(rawArgs[2], 1, 256),
  h: optInt(rawArgs[3], 1, 256),
};

// Fetch a byte range [start, end] inclusive.
let bytesFetched = 0;
async function range(start, end) {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
  if (res.status !== 206) throw new Error(`range not supported (HTTP ${res.status})`);
  const buf = new Uint8Array(await res.arrayBuffer());
  bytesFetched += buf.length;
  return buf;
}

// 1) header: grow the prefix until the layout parses.
let stream, headerLen = 32768;
for (;;) {
  try { stream = new CogStream(await range(0, headerLen - 1)); break; }
  catch (e) { headerLen *= 2; if (headerLen > (1 << 24)) throw e; }
}
console.log(`parsed header (${headerLen >> 10} KiB), levels=${stream.num_levels}, epsg=${stream.epsg}`);

// 2) pick full-res level 0, list the tiles overlapping the window.
const level = 0;
const lv = JSON.parse(stream.levels_json())[level];
const tiles = JSON.parse(stream.tiles_for_window(level, win.x, win.y, win.w, win.h));
console.log(`window ${win.w}x${win.h}@(${win.x},${win.y}) needs ${tiles.length} tiles`);

// 3) range-fetch each tile, decode, assemble band 0 into the window.
const out = new Float64Array(win.w * win.h).fill(NaN);
const bands = lv.bands || 1;
for (const t of tiles) {
  if (t.length === 0) continue;
  const tileBytes = await range(t.offset, t.offset + t.length - 1);
  const px = stream.decode_tile_f64(level, tileBytes);
  const tx0 = t.col * lv.tile_width, ty0 = t.row * lv.tile_height;
  for (let r = 0; r < lv.tile_height; r++) for (let c = 0; c < lv.tile_width; c++) {
    const gx = tx0 + c, gy = ty0 + r;
    if (gx >= win.x && gx < win.x + win.w && gy >= win.y && gy < win.y + win.h)
      out[(gy - win.y) * win.w + (gx - win.x)] = px[(r * lv.tile_width + c) * bands];
  }
}

// summary: bytes fetched vs full file size
const head = await fetch(url, { method: "HEAD" });
const total = Number(head.headers.get("content-length")) || 0;
let validCount = 0, min = Infinity, max = -Infinity;
for (let i = 0; i < out.length; i++) {
  const v = out[i];
  if (!Number.isFinite(v)) continue;
  validCount++;
  if (v < min) min = v;
  if (v > max) max = v;
}
console.log(`fetched ${(bytesFetched/1024).toFixed(1)} KiB of ${(total/1024/1024).toFixed(1)} MiB total` +
  (total > 0 ? ` (${(100*bytesFetched/total).toFixed(1)}%)` : ""));
console.log(`window samples: ${validCount} finite` +
  (validCount > 0 ? `, min=${min.toFixed(2)} max=${max.toFixed(2)}` : ""));
