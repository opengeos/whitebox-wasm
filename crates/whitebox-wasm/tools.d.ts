/** Result of running a tool. */
export interface ToolResult {
  /** Process exit code (0 = success). */
  exitCode: number;
  /** Captured stdout/stderr lines. */
  stdout: string[];
  /** New or in-place modified files under /work, keyed by relative path. */
  files: Record<string, Uint8Array>;
  /** Structured key/value outputs returned by the tool (`ToolRunResult.outputs`). */
  outputs: Record<string, unknown>;
}

export interface RunToolOptions {
  /** CLI args, e.g. ["--input=/work/dem.tif", "--output=/work/out.tif", "--units=degrees"]. */
  args?: string[];
  /** Input files placed under /work, keyed by relative path (subdirectories supported). */
  input?: Record<string, Uint8Array>;
}

/** Compile the WASI tool runner once. Omit `source` in browsers/bundlers; pass
 *  the wasm bytes or a URL/Response in Node. */
export function initTools(source?: URL | Response | BufferSource | string): Promise<WebAssembly.Module>;

/** List every available tool id. */
export function listTools(): Promise<string[]>;

/** Return structured JSON metadata and parameter schemas for one tool. */
export function describeTool(tool: string): Promise<Record<string, unknown>>;

/** Return structured JSON metadata and parameter schemas for every available tool. */
export function catalogTools(): Promise<Array<Record<string, unknown>>>;

/** Run one tool over an in-memory filesystem. */
export function runTool(tool: string, opts?: RunToolOptions): Promise<ToolResult>;
