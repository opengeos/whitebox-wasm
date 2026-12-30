# Maintaining whitebox-wasm

This repository **vendors** the pure-Rust geospatial crates from
[`jblindsay/whitebox_next_gen`](https://github.com/jblindsay/whitebox_next_gen)
and exposes them through WebAssembly. Vendoring (rather than depending on
published crates) is necessary because the crates are not on crates.io and
because a handful of small, local patches are needed for WASM. This document
explains those patches and how to pull in upstream updates.

## Repository layout

| Path | What it is | Target |
|---|---|---|
| `crates/wbgeotiff`, `wbprojection`, `wbhdf`, `wbvector`, `wblidar`, `wbtopology`, `wbspatialstats` | vendored engine crates | browser `wasm32-unknown-unknown` |
| `crates/whitebox-wasm` | the `wasm-bindgen` wrapper (the npm package) | browser |
| `crates/wbcore`, `wbraster`, `wbtools_oss` | vendored, used only by the tool runner | WASI `wasm32-wasip1` |
| `crates/whitebox-cli` | WASI binary that runs the 733 `wbtools_oss` tools on files | WASI |
| `crates/kdtree-wasm` | patched copy of the `kdtree` crate (see below) | both |

The browser-library wasm (`whitebox_wasm_bg.wasm`) is built **only** from
`whitebox-wasm` and its dependencies and does not link
`wbcore`/`wbraster`/`wbtools_oss`. The npm package, however, also **bundles the
WASI tool runner** (`whitebox-cli.wasm` + `tools.mjs`, exposed at
`whitebox-wasm/tools`) so the 733 tools are usable from npm; `scripts/finalize-pkg.mjs`
adds those files, the `@bjorn3/browser_wasi_shim` dependency, and the `./tools`
export to the wasm-pack-generated package during the release build.

## WASM compatibility reference (the issues and how they were solved)

1. **`getrandom` on `wasm32-unknown-unknown`** - `rand` pulls `getrandom`, which
   refuses the browser target by default. Fixed in `crates/whitebox-wasm/Cargo.toml`
   with a target-gated dependency enabling the `js` feature:
   ```toml
   [target.'cfg(target_arch = "wasm32")'.dependencies]
   getrandom = { version = "0.2", features = ["js"] }
   ```
   (Not needed for the WASI build - WASI provides randomness natively.)

2. **`kdtree 0.8.0` ships `criterion` as a normal dependency** (a packaging bug;
   it belongs in `dev-dependencies`), and `criterion` has a `compile_error!` for
   `wasm + rayon`. This blocks `wbtools_oss` on both WASM targets. Fixed by the
   vendored `crates/kdtree-wasm` (criterion removed) plus the workspace
   `[patch.crates-io] kdtree = { path = "crates/kdtree-wasm" }`.

3. **`ureq` -> `rustls` -> `ring`** (used by one tool, `DownloadOsmVectorTool`) -
   `ring` needs OS entropy and `rustls` needs a wall clock, so it fails on
   `wasm32-unknown-unknown`. It is **not** a blocker on WASI (which provides
   both), so the WASI tool runner builds it unchanged. For a future browser build
   of `wbtools_oss`, make `ureq` optional behind a `network` feature and do HTTP
   in JS (as `CogStream` does).

4. **Path-based file I/O** - `wbtools_oss` tools read/write rasters by file path.
   That cannot run in the browser (no filesystem) but works under **WASI**, where
   `--dir host::/guest` maps real directories into the sandbox. This is why the
   tool runner targets `wasm32-wasip1`. Browser-side readers instead use
   byte-based entry points (see the patch set).

## Local patch set (re-apply after re-vendoring)

Re-copying a crate's `src/` from upstream **overwrites these edits**, so they
must be re-applied. All are small, additive, and backward-compatible.

| Crate / file | Change | Why |
|---|---|---|
| `wbgeotiff/src/reader.rs` | `from_bytes` parses from a borrowed cursor (one copy, not three); add `peek_meta()` + `GeoTiffMeta`; add `CogLevel`/`CogLayout` + `parse_cog_layout()` + `decode_tile_f64()`; add `GeoTiff::proj_string()`; validate zero tile/strip/bps dimensions and checked 32-bit offsets; restrict `GdalMetadata` NoData fallback to named `NODATA` items; keep the `JPEGTables` tag (up to 64 KiB) on `ImageInfo`/`CogLevel` and pass it to each strip/tile decode; decode `PlanarConfiguration = 2` (`INTERLEAVE=BAND`) one plane at a time through `decode_plane()` and reject it in `parse_cog_layout()` when there is more than one band; check the length of each decoded strip and tile, filling empty (sparse) ones with NoData or zero; bound the Deflate and PackBits buffer reservations by the input size (`compression.rs`) | header-only metadata for huge files; COG range-request streaming; prevent panics/OOM on hostile TIFF headers and false NoData from metadata dates; band-sequential files panicked or returned mixed-up pixels |
| `wbgeotiff/src/ifd.rs` | detect cyclic IFD chains and cap untrusted IFD entry/tag allocations | hostile TIFF headers must return errors rather than loop or OOM-abort WASM |
| `wbgeotiff/src/compression.rs` | scale `jxl-oxide` `[0.0, 1.0]` samples by `255.0`; checked predictor row sizing; add `decompress_with_jpeg_tables()`; undo the CMYK inversion of four-band JPEGs | JPEG-XL 8-bit decodes were collapsed to `{0, 1}`; GDAL's default JPEG files share their tables and could not be decoded; RGB + infrared came out inverted; prevent predictor OOM on short buffers |
| `wbgeotiff/src/geo_keys.rs` | add `GeoKeyDirectory::to_proj_string()`; byte-safe `GeoAsciiParamsTag` slicing | lon/lat for user-defined projections (e.g. NLCD Albers); prevent UTF-8 char-boundary panic on non-ASCII tags |
| `wbgeotiff/src/cog.rs` | add `write_u8_to_vec` / `write_f32_to_vec` / `write_f64_to_vec` (+ `encode_to_vec`); compute overview dims from full-res factors and check classic TIFF 32-bit offsets | write COGs to bytes (no filesystem); fix cumulative 2x/8x/64x overview bug and 4 GiB offset truncation |
| `wbgeotiff/src/lib.rs` | re-export `CogLayout, CogLevel, GeoTiffMeta` | expose the above |
| `wbvector/src/geopackage/mod.rs`, `sqlite.rs`, `geometry.rs`, `geojson/mod.rs`, `topojson/mod.rs`, `shapefile/mod.rs`, `kmz/mod.rs` | add `from_bytes(Vec<u8>) -> Layer`; guard cyclic SQLite B-trees, varint OOMs, 48-bit sign extension, truncated GeoPackage WKB, EWKB SRID, empty GeoJSON Polygon/MultiPolygon, single-Feature schema, JSON/WKB nesting depth, Shapefile OOB/UTF-8 truncation, quantized TopoJSON points, and KMZ decompression cap; quote GeoPackage table and column names, make them unique without regard to ASCII case, keep layer names off the reserved `sqlite_`, `gpkg_` and `gpkgext_` prefixes, refuse names with a NUL, parse quoted names when reading, and split column definitions only at top-level commas | read GeoPackage from memory; prevent WASM panics, OOMs, stack overflows, and data loss on untrusted vector inputs; SQLite refused GeoPackages with a field called `order`, or `name` and `Name` |
| `wblidar/src/laz/reader.rs`, `chunk.rs`, `las/writer.rs`, `las/header.rs`, `las/vlr.rs`, `ply/reader.rs` | add `LazReader::header()` passthrough; guard `SystemTime::now()` on `wasm32-unknown-unknown`, PLY EOF infinite loop, `find_epsg` key 3072 vs 2048 & sentinel 32767, `point_data_record_length < core_size`, `chunk_size == 0`, and 64-bit chunk size cap before 32-bit cast | LAZ metadata without decoding all points; prevent browser WASM panics, hangs, and wrong CRS on LiDAR I/O |
| `wblidar/src/laz/laszip_chunk_table.rs` | cap the up-front `Vec::with_capacity` of the chunk table | a misread/corrupt chunk count must not cause a `capacity overflow` panic (e.g. COPC read via the standard path) |
| `wbraster/src/formats/geotiff.rs`, `raster.rs`, `formats/surfer.rs`, `formats/jpeg2000_core/{boxes,codestream}.rs` | `geotiff::write` defaults to `GeoTiffLayout::Cog` + `Deflate`; remove UB `unsafe { set_len }` in `RasterData::new_uninit`; avoid double allocation in `Raster::from_data*`; fix Surfer ASCII NoData `1.70141e38`; bound JP2 box allocation and fix `Lqcd` length | tool raster outputs are tiled COGs; sound memory initialization, half peak load RAM, and valid JP2/Surfer handling |
| `wbtools_oss/src/tools/{lidar_processing/mod,gis/mod,gis/osm_download,gis/nibble_sieve,data_tools/mod,geostats/ordinary_kriging,geostats/ordinary_cokriging,raster_stack_validator,remote_sensing/non_filter_tools}.rs` | guard `rayon::ThreadPoolBuilder` on `wasm32`; fix kriging/cokriging Y coordinate orientation, `nibble_nodata` polarity + mask bounds + memory leak, UTF-8 CRS truncation + grayscale resampling, `total_cmp` NaN sort, `line_intersections` self-layer/FID handling, `network_service_area` origin-polygon dissolution, and `vector_*_to_raster` burn-field validation + edge-feature grid centering | prevents WASI thread-spawn traps, upside-down kriging grids, inverted nibble masking, panics, spurious self-intersections/merged hulls, and dropped/misburned rasterized features |
| `wbtools_oss/src/rendering/{mod,histogram,scattergram,box_whisker,line_graph,radial_line_graph}.rs` | drop the `\"` left inside raw strings in the histogram and scattergram scripts; write labels and ids through `js_string` / `js_string_array`; set labels and titles with `textContent` instead of `innerHTML`; take histogram tick decimals from the tick spacing | the literal backslashes were a JavaScript syntax error, so those HTML reports had no chart; a quote or `</script>` in a field name broke the script of any report, and markup in one was run as HTML; `toFixed` threw for value ranges of about 0.001 |
| `wbspatialstats/src/{autocorrelation/permutation,kriging/prediction_intervals}.rs`, `wbtopology/src/{io,algorithms/point_in_ring}.rs` | per-iteration RNG seeding in permutation tests; guard `SystemTime::now()` on `wasm32-unknown-unknown` and `total_cmp`; WKT nesting depth cap; fix `classify_point_in_ring_eps` ray-cast shift | fixes identical permutations, browser WASM panic, WKT stack overflow, and false interior classification |
| `wbprojection/src/datum.rs`, `wbprojection/src/proj_string.rs` | negate the rotations of `Datum::OSGB36`, `DHDN` and `TM65` and of a 7-parameter `+towgs84`; fix `AMERSFOORT` (microradians -> arc-seconds), `BELGE1972` (EPSG:15929 CF signs), `NAD83_CSRS` (radians -> arc-seconds), South Pole `ecef_to_geodetic`, and UTF-8-safe `strip_prefix_ci` | `HelmertParams::apply` uses coordinate frame form in arc-seconds; fixes 30-187 m datum errors, South Pole `-2b` height, and non-ASCII PROJ string panic |
| `wbprojection/src/epsg.rs`, `wbprojection/src/wkt.rs`, `wbprojection/src/projections/{lambert_conformal_conic,albers,polar_stereographic}.rs` | read EPSG identifiers only from the selected CRS node; recognize WKT2 natural-origin angular/linear params; O(1) `wrap_longitude_180`; fix Southern Hemisphere LCC inverse, Albers sphere/single-parallel/pole, and Polar Stereographic `lat_ts = ±90` | prevents datum/ellipsoid ID hijacking, WKT2 rad/deg confusion, Southern LCC ~400 deg error, and NaN/zero-scale collapses |
| `wbhdf/Cargo.toml` | `thiserror = "1"` instead of `{ workspace = true }` | optional now that the root defines `[workspace.dependencies]` |
| `crates/kdtree-wasm/Cargo.toml` | remove the `criterion` dependency + `[[bench]]` | issue 2 above |
| `wbtools_oss/Cargo.toml`, `wbtools_oss/src/expression.rs` | `evalexpr = "11.3.1"` instead of `13.1.0`; the raster, vector and LiDAR tools parse expressions through `crate::expression::build_operator_tree` (drop the `DefaultNumericTypes` arguments upstream's calls pass) | 11.3.1 is the last MIT-licensed `evalexpr`; 12.0 and later are AGPL-3.0-only. `expression.rs` keeps the `0b`/`0o` literals 13.1 added |

> Tip for future maintainability: prefer putting new functions in a **separate
> file** (e.g. `wbgeotiff/src/wasm_ext.rs` with `pub mod wasm_ext;`) so that
> re-copying upstream `src/` does not clobber them. The patches above are inline
> only because they extend existing `impl` blocks.

Everything else lives in `crates/whitebox-wasm/src/` (the wrapper) and
`crates/whitebox-cli/src/` (the runner), which are **not** vendored - upstream
updates never touch them.

## Updating from upstream

1. **Re-vendor the changed crates.** For each crate, copy `src/` and `Cargo.toml`
   from `whitebox_next_gen/crates/<name>/`, then strip `[dev-dependencies]`,
   `[[bench]]`, and `[[example]]` from the manifest (they pull `criterion`/test
   data we don't ship). A starting point:
   ```bash
   UP=/path/to/whitebox_next_gen/crates
   for c in wbgeotiff wbprojection wbhdf wbvector wblidar wbtopology \
            wbspatialstats wbcore wbraster wbtools_oss; do
     rm -rf crates/$c/src && cp -r $UP/$c/src crates/$c/src
     cp $UP/$c/Cargo.toml crates/$c/Cargo.toml   # then strip dev-deps/benches/examples
   done
   ```
2. **Re-apply the patch set** above (the table). `git diff` against the previous
   vendored version is the fastest way to see what was lost.
3. **Re-check the blockers.** If upstream bumped `kdtree`, verify it still ships
   `criterion` as a normal dependency; if upstream fixed it (or moved to a
   different nearest-neighbour crate), drop `crates/kdtree-wasm` and the
   `[patch.crates-io]`. Re-run the getrandom/ureq checks if `rand`/`ureq` versions
   changed.
   Run `cargo deny check licenses` (CI runs it too): every dependency must be
   usable under MIT OR Apache-2.0, and upstream's `wbtools_oss` requires the
   AGPL-licensed `evalexpr` 13.
4. **Build and test both targets:**
   ```bash
   # browser package
   wasm-pack build crates/whitebox-wasm --release --target web --out-dir pkg
   node examples/node-demo.mjs
   cargo test -p wbgeotiff -p whitebox-wasm

   # WASI tool runner
   cargo build -p whitebox-cli --target wasm32-wasip1 --release
   wasmtime run target/wasm32-wasip1/release/whitebox.wasm list
   ```
5. **Bump the npm version** (`crates/whitebox-wasm/Cargo.toml`) and tag
   `vX.Y.Z` to publish (see [README](README.md#releasing)).

## Upstreaming

The cleanest long-term fix is to push these changes upstream so vendoring becomes
a straight copy:
- **`kdtree`**: move `criterion` to `dev-dependencies` (patch 2).
- **`whitebox_next_gen`**: add the byte-based / in-memory entry points (the patch
  set) to the engine crates, and make `ureq` optional behind a `network` feature
  in `wbtools_oss`.
