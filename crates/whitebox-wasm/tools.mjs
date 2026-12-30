// whitebox-wasm/tools - run the WhiteboxTools (wbtools_oss) algorithm suite from
// JavaScript. The tools are the WASI binary `whitebox-cli.wasm` (733 path-based
// tools); this module executes them through a WASI shim with an in-memory
// filesystem, so they run in browsers, Node, Deno, and bundlers without a real
// disk. Raster outputs are Cloud Optimized GeoTIFFs.
//
//   import { runTool, listTools, describeTool, catalogTools } from "whitebox-wasm/tools";
//   const { files, outputs } = await runTool("slope", {
//     args: ["--input=/work/dem.tif", "--output=/work/slope.tif", "--units=degrees"],
//     input: { "dem.tif": demBytes },   // Uint8Array, placed under /work
//   });
//   const slopeCog = files["slope.tif"];  // Uint8Array
import { WASI, WASIProcExit, File, Directory, OpenFile, ConsoleStdout, PreopenDirectory } from "@bjorn3/browser_wasi_shim";

let _module = null;
let _modulePromise = null;
let _toolList = null;
let _catalog = null;

async function compileResponse(res) {
  if (!res.ok) {
    throw new Error(`Failed to fetch whitebox-cli.wasm: HTTP ${res.status} ${res.statusText}`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fallback when a static server omits Content-Type: application/wasm.
    }
  }
  return WebAssembly.compile(await res.arrayBuffer());
}

/**
 * Compile the WASI tool runner once. In browsers/bundlers it loads the bundled
 * `whitebox-cli.wasm` relative to this module. In Node (no fetch of file URLs),
 * pass the wasm bytes or a URL/Response explicitly.
 * @param {URL|Response|BufferSource|string} [source]
 * @returns {Promise<WebAssembly.Module>}
 */
export async function initTools(source) {
  if (_module) return _module;
  if (_modulePromise) return _modulePromise;
  _modulePromise = (async () => {
    const src = source ?? new URL("./whitebox-cli.wasm", import.meta.url);
    let mod;
    if (ArrayBuffer.isView(src) || src instanceof ArrayBuffer) {
      mod = await WebAssembly.compile(src);
    } else if (src instanceof Response) {
      mod = await compileResponse(src);
    } else {
      mod = await compileResponse(await fetch(src));
    }
    _module = mod;
    return mod;
  })().catch((err) => {
    _modulePromise = null;
    throw err;
  });
  return _modulePromise;
}

function bytesEqual(a, b) {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function normalizeRelPath(key) {
  const parts = String(key)
    .replace(/^\/+/, "")
    .split("/")
    .filter((p) => p && p !== ".");
  for (const p of parts) {
    if (p === "..") {
      throw new Error(`Invalid input path '${key}': '..' segments are not allowed`);
    }
  }
  if (parts.length === 0) {
    throw new Error(`Invalid empty input path '${key}'`);
  }
  return parts;
}

function insertInputFile(rootMap, parts, data) {
  let cur = rootMap;
  for (let i = 0; i < parts.length - 1; i++) {
    const seg = parts[i];
    let existing = cur.get(seg);
    if (!existing) {
      existing = new Directory(new Map());
      cur.set(seg, existing);
    }
    cur = existing.contents;
  }
  cur.set(parts[parts.length - 1], new File(new Uint8Array(data)));
}

function collectOutputs(dirMap, prefix, inputSnapshots, outFiles) {
  for (const [name, entry] of dirMap) {
    const rel = prefix ? `${prefix}/${name}` : name;
    if (entry && entry.contents instanceof Map) {
      collectOutputs(entry.contents, rel, inputSnapshots, outFiles);
    } else if (entry && entry.data instanceof Uint8Array) {
      const prev = inputSnapshots.get(rel);
      if (!prev || !bytesEqual(prev, entry.data)) {
        outFiles[rel] = entry.data;
      }
    }
  }
}

async function exec(argv, inputFiles) {
  const mod = await initTools();
  const rootMap = new Map();
  const inputSnapshots = new Map();
  for (const [k, v] of Object.entries(inputFiles)) {
    const parts = normalizeRelPath(k);
    const rel = parts.join("/");
    const copy = new Uint8Array(v);
    inputSnapshots.set(rel, copy);
    insertInputFile(rootMap, parts, copy);
  }
  const work = new PreopenDirectory("/work", rootMap);
  const stdout = [];
  let outputs = {};
  const handleLine = (s) => {
    if (s.startsWith("OUTPUTS_JSON:")) {
      try {
        outputs = JSON.parse(s.slice("OUTPUTS_JSON:".length));
        return;
      } catch {
        // Fall through to stdout if malformed
      }
    }
    stdout.push(s);
  };
  const fds = [
    new OpenFile(new File(new Uint8Array())),
    ConsoleStdout.lineBuffered(handleLine),
    ConsoleStdout.lineBuffered((s) => stdout.push(s)),
    work,
  ];
  const wasi = new WASI(["whitebox", ...argv], [], fds, { debug: false });
  const inst = await WebAssembly.instantiate(mod, { wasi_snapshot_preview1: wasi.wasiImport });
  let exitCode = 0;
  try { exitCode = wasi.start(inst); }
  catch (e) {
    if (e instanceof WASIProcExit) {
      exitCode = e.code;
    } else {
      throw e;
    }
  }
  const files = {};
  collectOutputs(work.dir.contents, "", inputSnapshots, files);
  return { exitCode, stdout, files, outputs };
}

/**
 * List every available tool id (733 of them).
 * @returns {Promise<string[]>}
 */
export async function listTools() {
  if (_toolList) return [..._toolList];
  const { stdout } = await exec(["list"], {});
  _toolList = stdout.map((s) => s.trim()).filter((s) => s && !/tools:$/.test(s));
  return [..._toolList];
}

/**
 * Return structured JSON metadata (parameters, IO schema, examples) for one tool.
 * @param {string} tool  tool id, e.g. "slope"
 * @returns {Promise<object>}
 */
export async function describeTool(tool) {
  const { exitCode, stdout } = await exec(["describe", tool], {});
  if (exitCode !== 0) {
    throw new Error(stdout.join("\n") || `Failed to describe tool '${tool}'`);
  }
  return JSON.parse(stdout.join("\n"));
}

/**
 * Return structured JSON metadata for every available tool.
 * @returns {Promise<object[]>}
 */
export async function catalogTools() {
  if (_catalog) return _catalog;
  const { exitCode, stdout } = await exec(["catalog"], {});
  if (exitCode !== 0) {
    throw new Error(stdout.join("\n") || "Failed to load tool catalog");
  }
  _catalog = JSON.parse(stdout.join("\n"));
  return _catalog;
}

/**
 * Run one tool over an in-memory filesystem.
 * @param {string} tool  tool id, e.g. "slope" (see {@link listTools})
 * @param {object} [opts]
 * @param {string[]} [opts.args]  CLI args, e.g. ["--input=/work/dem.tif","--output=/work/out.tif","--units=degrees"]
 * @param {Object<string, Uint8Array>} [opts.input]  files placed under /work (key = relative path, subdirectories supported)
 * @returns {Promise<{exitCode:number, stdout:string[], files:Object<string,Uint8Array>, outputs:Object<string,any>}>}
 *   `files` contains any new or modified files under /work; `outputs` contains structured tool outputs.
 */
export async function runTool(tool, opts = {}) {
  const { args = [], input = {} } = opts;
  return exec([tool, ...args], input);
}
