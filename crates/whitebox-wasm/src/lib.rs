//! WebAssembly bindings for the pure-Rust Whitebox GeoTIFF engine ([`wbgeotiff`]).
//!
//! The whole stack is pure Rust with no C dependencies (no GDAL/PROJ/HDF5),
//! so it compiles to `wasm32-unknown-unknown` and runs in any browser, Node,
//! Deno, or Wasmtime host. All functions operate on in-memory byte buffers.
//!
//! Two layers are exposed:
//! - **Convenience functions** ([`geotiff_info`], [`geotiff_stats`],
//!   [`geotiff_read_band_f64`]) for one-shot use.
//! - **Stateful classes** ([`GeoTiffReader`] parses once and serves many reads;
//!   [`CogBuilder`] encodes Cloud Optimized GeoTIFFs to bytes;
//!   [`LidarReader`] decodes a point cloud once and exposes all attributes).
//!
//! # Error Contract
//!
//! Functions in this crate follow two documented error conventions to stay
//! backward-compatible with existing browser and Node callers:
//!
//! 1. **Infallible JSON status reporters** (`geotiff_info`, `geotiff_stats`,
//!    `GeoTiffReader::stats_json`, `crs_info`): always return a JSON string
//!    containing `"ok": true` on success or `{"ok": false, "error": "..."}` on
//!    failure, without throwing a JS exception.
//! 2. **Throwing constructors, readers, writers, and analysis functions**
//!    (`GeoTiffReader::new`, `CogBuilder::write_*`, `CogStream::new`,
//!    `LidarReader::new`, `vector_*`, `lidar_*`, `reproject_points`,
//!    `convex_hull`, `concave_hull`, `delaunay_triangles`, `morans_i`,
//!    `local_morans_i`, `getis_ord_gi_star`): return `Result<T, JsValue>` and
//!    throw a JS string error on failure. On success, JSON-returning functions
//!    still include `"ok": true` in their payload.
mod vector;
mod lidar;
mod analysis;
use wasm_bindgen::prelude::*;
use wbgeotiff::{CogLayout, CogWriter, Compression, GeoTiff, GeoTransform, SampleFormat};

/// Install a panic hook so Rust panics surface as readable `console.error`
/// messages instead of an opaque `RuntimeError: unreachable`.
#[wasm_bindgen(start)]
pub fn __start() {
    console_error_panic_hook::set_once();
}

// ───────────────────────── helpers ─────────────────────────

/// Format an `f64` as a JSON value: a finite number, or `null` for NaN /
/// infinity (which are not representable in JSON). Mirrors `JSON.stringify`.
pub(crate) fn json_f64(v: f64) -> String {
    if v.is_finite() { v.to_string() } else { "null".to_string() }
}

pub(crate) fn json_opt_f64(v: Option<f64>) -> String {
    v.map(json_f64).unwrap_or_else(|| "null".to_string())
}

/// Escape a string as a JSON string literal (including surrounding quotes).
pub(crate) fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64_array(vals: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&json_f64(v));
    }
    out.push(']');
    out
}

fn err_json(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":{}}}", json_escape_str(msg))
}

pub(crate) fn jerr<E: std::fmt::Display>(ctx: &str) -> impl Fn(E) -> JsValue + '_ {
    move |e| JsValue::from_str(&format!("{ctx}: {e}"))
}

fn sample_format_str(sf: SampleFormat) -> String {
    format!("{:?}", sf).to_lowercase()
}

/// Axis-aligned bounds `[min_x, min_y, max_x, max_y]` (dataset CRS) from an
/// affine geo-transform and image size, accounting for rotation/shear terms.
fn bbox_from_gt(g: &GeoTransform, width: u32, height: u32) -> [f64; 4] {
    let w = width as f64;
    let h = height as f64;
    let corners = [
        g.pixel_to_geo(0.0, 0.0),
        g.pixel_to_geo(w, 0.0),
        g.pixel_to_geo(0.0, h),
        g.pixel_to_geo(w, h),
    ];
    let (mut min_x, mut max_x) = (corners[0].0, corners[0].0);
    let (mut min_y, mut max_y) = (corners[0].1, corners[0].1);
    for &(x, y) in &corners[1..] {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}

/// Build the source CRS for lon/lat conversion using the pure-Rust
/// `wbprojection` engine (full EPSG support, no PROJ/C). A user-defined
/// projection's PROJ string is preferred (e.g. NLCD's Albers, which has no EPSG
/// code and only reports its geographic base 4326); otherwise the EPSG code.
fn lonlat_crs(epsg: Option<u16>, proj_string: Option<&str>) -> Option<wbprojection::Crs> {
    if let Some(ps) = proj_string {
        if let Ok(c) = wbprojection::from_proj_string(ps) { return Some(c); }
    }
    wbprojection::Crs::from_epsg(epsg? as u32).ok()
}

/// Transform one point from `src` to WGS84 `(lon, lat)`, rejecting implausible
/// results (which catches a wrong/ambiguous CRS tag).
fn project_lonlat(src: &wbprojection::Crs, x: f64, y: f64) -> Option<(f64, f64)> {
    let wgs84 = wbprojection::Crs::wgs84_geographic();
    let (lon, lat) = src.transform_to(x, y, &wgs84).ok()?;
    if lon.is_finite() && lat.is_finite() && lon.abs() <= 180.000_001 && lat.abs() <= 90.000_001 {
        Some((lon, lat))
    } else {
        None
    }
}

/// WGS84 `(lon, lat)` of a single coordinate, or `None` if not convertible.
fn to_lonlat(epsg: Option<u16>, proj_string: Option<&str>, x: f64, y: f64) -> Option<(f64, f64)> {
    project_lonlat(&lonlat_crs(epsg, proj_string)?, x, y)
}

/// `[min_lon, min_lat, max_lon, max_lat]` (WGS84) for a CRS-native bbox.
///
/// The bbox is densified - corners, edge midpoints, and center are reprojected
/// and the min/max taken - so the geographic envelope is correct even for
/// projections where the extremes fall on edges rather than corners. Returns
/// empty if the CRS is not convertible.
fn bounds_lonlat(epsg: Option<u16>, proj_string: Option<&str>, b: [f64; 4]) -> Vec<f64> {
    let src = match lonlat_crs(epsg, proj_string) { Some(c) => c, None => return Vec::new() };
    let (x0, y0, x1, y1) = (b[0], b[1], b[2], b[3]);
    let (mx, my) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let samples = [
        (x0, y0), (x1, y0), (x0, y1), (x1, y1), // corners
        (mx, y0), (mx, y1), (x0, my), (x1, my), // edge midpoints
        (mx, my),                               // center
    ];
    let (mut min_lon, mut min_lat, mut max_lon, mut max_lat) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut any = false;
    for (x, y) in samples {
        if let Some((lon, lat)) = project_lonlat(&src, x, y) {
            any = true;
            min_lon = min_lon.min(lon); max_lon = max_lon.max(lon);
            min_lat = min_lat.min(lat); max_lat = max_lat.max(lat);
        }
    }
    if any { vec![min_lon, min_lat, max_lon, max_lat] } else { Vec::new() }
}

/// Largest full-raster allocation we will attempt, in bytes. WASM is 32-bit
/// (4 GiB linear memory) and the input file already occupies part of it, so we
/// cap whole-raster decodes well below that. Beyond this, callers get a clean
/// error instead of a `capacity overflow` panic (which would poison the module).
const MAX_FULL_READ_BYTES: u64 = 1_200_000_000;

/// Validate that decoding `width * height * bands` elements of `elem_bytes`
/// each will not overflow 32-bit `usize` or blow the memory budget.
fn guard_full_read(width: u32, height: u32, bands: usize, elem_bytes: usize) -> Result<(), String> {
    let cells = (width as u64)
        .checked_mul(height as u64)
        .and_then(|v| v.checked_mul(bands as u64));
    let bytes = cells.and_then(|c| c.checked_mul(elem_bytes as u64));
    match bytes {
        Some(b) if b <= MAX_FULL_READ_BYTES => Ok(()),
        _ => Err(format!(
            "raster too large to fully decode in 32-bit WASM: {}x{} x {} band(s) = {} cells. \
Use geotiff_info for metadata, or stream tiles with CogStream.",
            width, height, bands,
            cells.map(|c| c.to_string()).unwrap_or_else(|| "overflow".into())
        )),
    }
}

/// Compute min/max/mean/valid over band 0, returned as a JSON string.
fn stats_json_from(gt: &GeoTiff) -> String {
    let (w, h, bands) = (gt.width(), gt.height(), gt.band_count());
    let epsg = gt.epsg().map(|e| e.to_string()).unwrap_or_else(|| "null".into());
    if let Err(e) = guard_full_read(w, h, 1, 8) {
        return err_json(&e);
    }
    let values = match gt.read_band_as_f64(0) {
        Ok(v) => v,
        Err(e) => return err_json(&format!("read: {e}")),
    };
    let nodata = gt.no_data();
    let (mut min, mut max, mut sum, mut count) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0u64);
    for &v in &values {
        if v.is_nan() { continue; }
        if let Some(nd) = nodata { if v == nd { continue; } }
        if v < min { min = v; }
        if v > max { max = v; }
        sum += v;
        count += 1;
    }
    if count == 0 {
        return format!(
            "{{\"ok\":true,\"width\":{w},\"height\":{h},\"bands\":{bands},\"epsg\":{epsg},\
\"valid\":0,\"min\":null,\"max\":null,\"mean\":null}}"
        );
    }
    let mean = sum / count as f64;
    format!(
        "{{\"ok\":true,\"width\":{w},\"height\":{h},\"bands\":{bands},\"epsg\":{epsg},\
\"valid\":{count},\"min\":{},\"max\":{},\"mean\":{}}}",
        json_f64(min), json_f64(max), json_f64(mean)
    )
}

// ───────────────────────── convenience functions ─────────────────────────

#[allow(clippy::too_many_arguments)]
fn format_geotiff_meta_json(
    width: u32,
    height: u32,
    bands: usize,
    epsg: Option<u16>,
    no_data: Option<f64>,
    bits_per_sample: u16,
    sample_format: SampleFormat,
    compression: Compression,
    tiled: bool,
    is_bigtiff: bool,
    geo_transform: Option<&GeoTransform>,
    proj_string: Option<&str>,
) -> String {
    let epsg_json = epsg.map(|e| e.to_string()).unwrap_or_else(|| "null".into());
    let (bbox, center, center_lonlat, bbox_lonlat) = match geo_transform {
        Some(g) => {
            let b = bbox_from_gt(g, width, height);
            let cx = (b[0] + b[2]) / 2.0;
            let cy = (b[1] + b[3]) / 2.0;
            let bbox = json_f64_array(&b);
            let center = json_f64_array(&[cx, cy]);
            let cll = match to_lonlat(epsg, proj_string, cx, cy) {
                Some((lon, lat)) => json_f64_array(&[lon, lat]),
                None => "null".into(),
            };
            let bll = match bounds_lonlat(epsg, proj_string, b).as_slice() {
                [a, c, d, e] => json_f64_array(&[*a, *c, *d, *e]),
                _ => "null".into(),
            };
            (bbox, center, cll, bll)
        }
        None => ("null".into(), "null".into(), "null".into(), "null".into()),
    };
    format!(
        "{{\"ok\":true,\"width\":{},\"height\":{},\"bands\":{},\"epsg\":{},\"nodata\":{},\
\"bits_per_sample\":{},\"sample_format\":\"{}\",\"compression\":\"{:?}\",\"tiled\":{},\"bigtiff\":{},\
\"bbox\":{},\"center\":{},\"center_lonlat\":{},\"bbox_lonlat\":{}}}",
        width, height, bands, epsg_json, json_opt_f64(no_data),
        bits_per_sample, sample_format_str(sample_format), compression, tiled, is_bigtiff,
        bbox, center, center_lonlat, bbox_lonlat
    )
}

/// Decode only a GeoTIFF's header and return its metadata as JSON. O(header)
/// memory, so it works on multi-gigabyte rasters that whole-image reads cannot
/// fit in WASM's 4 GiB address space.
///
/// `{"ok":true,"width","height","bands","epsg"|null,"nodata"|null,
///   "bits_per_sample","sample_format","compression","tiled","bigtiff"}`
#[wasm_bindgen]
pub fn geotiff_info(data: &[u8]) -> String {
    let m = match GeoTiff::peek_meta(data) {
        Ok(m) => m,
        Err(e) => return err_json(&format!("decode: {e}")),
    };
    format_geotiff_meta_json(
        m.width,
        m.height,
        m.bands as usize,
        m.epsg,
        m.no_data,
        m.bits_per_sample,
        m.sample_format,
        m.compression,
        m.tiled,
        m.is_bigtiff,
        m.geo_transform.as_ref(),
        m.proj_string.as_deref(),
    )
}

/// Decode a GeoTIFF and return band-0 summary statistics as JSON:
/// `{"ok":true,"width","height","bands","epsg","valid","min","max","mean"}`.
#[wasm_bindgen]
pub fn geotiff_stats(data: &[u8]) -> String {
    match GeoTiff::from_bytes(data) {
        Ok(gt) => stats_json_from(&gt),
        Err(e) => err_json(&format!("decode: {e}")),
    }
}

/// Read a single band of pixel values as an `f64` `Float64Array` (any on-disk
/// sample format is converted), row-major, length `width * height`.
#[wasm_bindgen]
pub fn geotiff_read_band_f64(data: &[u8], band: usize) -> Result<Vec<f64>, JsValue> {
    GeoTiffReader::new(data)?.read_band_f64(band)
}

/// Semantic version of this crate, exposed for runtime feature detection.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// ───────────────────────── GeoTiffReader ─────────────────────────

/// A parsed GeoTIFF held in memory. Construct once, then call the accessor and
/// `read_*` methods many times without re-parsing the file.
#[wasm_bindgen]
pub struct GeoTiffReader {
    inner: GeoTiff,
    tiled: bool,
}

#[wasm_bindgen]
impl GeoTiffReader {
    /// Parse a GeoTIFF / BigTIFF / COG from raw bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(data: &[u8]) -> Result<GeoTiffReader, JsValue> {
        let tiled = GeoTiff::peek_meta(data).map_err(jerr("decode"))?.tiled;
        let inner = GeoTiff::from_bytes(data).map_err(jerr("decode"))?;
        Ok(GeoTiffReader { inner, tiled })
    }

    // ── metadata accessors ──
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 { self.inner.width() }
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 { self.inner.height() }
    #[wasm_bindgen(getter)]
    pub fn bands(&self) -> usize { self.inner.band_count() }
    #[wasm_bindgen(getter)]
    pub fn bits_per_sample(&self) -> u16 { self.inner.bits_per_sample() }
    #[wasm_bindgen(getter)]
    pub fn sample_format(&self) -> String { sample_format_str(self.inner.sample_format()) }
    #[wasm_bindgen(getter)]
    pub fn compression(&self) -> String { format!("{:?}", self.inner.compression()) }
    #[wasm_bindgen(getter)]
    pub fn is_bigtiff(&self) -> bool { self.inner.is_bigtiff }
    /// EPSG code, or `undefined` if the file is not georeferenced by EPSG.
    #[wasm_bindgen(getter)]
    pub fn epsg(&self) -> Option<u32> { self.inner.epsg().map(|e| e as u32) }
    /// No-data sentinel, or `undefined` if none is declared.
    #[wasm_bindgen(getter)]
    pub fn nodata(&self) -> Option<f64> { self.inner.no_data() }

    /// Affine geo-transform as `[x_origin, pixel_width, row_rotation,
    /// y_origin, col_rotation, pixel_height]`, or an empty array if absent.
    pub fn geo_transform(&self) -> Vec<f64> {
        match self.inner.geo_transform() {
            Some(g) => vec![g.x_origin, g.pixel_width, g.row_rotation,
                            g.y_origin, g.col_rotation, g.pixel_height],
            None => Vec::new(),
        }
    }

    /// Bounding box as `[min_x, min_y, max_x, max_y]`, or empty if not georeferenced.
    pub fn bounding_box(&self) -> Vec<f64> {
        match self.inner.bounding_box() {
            Some(b) => vec![b.min_x, b.min_y, b.max_x, b.max_y],
            None => Vec::new(),
        }
    }

    /// Image center `[x, y]` in the dataset CRS, or empty if not georeferenced.
    pub fn center(&self) -> Vec<f64> {
        match self.inner.bounding_box() {
            Some(b) => vec![(b.min_x + b.max_x) / 2.0, (b.min_y + b.max_y) / 2.0],
            None => Vec::new(),
        }
    }

    /// Image center `[lon, lat]` in WGS84 degrees, or empty if not georeferenced
    /// or the CRS is not convertible.
    pub fn center_lonlat(&self) -> Vec<f64> {
        let b = match self.inner.bounding_box() { Some(b) => b, None => return Vec::new() };
        let cx = (b.min_x + b.max_x) / 2.0;
        let cy = (b.min_y + b.max_y) / 2.0;
        match to_lonlat(self.inner.epsg(), self.inner.proj_string().as_deref(), cx, cy) {
            Some((lon, lat)) => vec![lon, lat],
            None => Vec::new(),
        }
    }

    /// Bounds `[min_lon, min_lat, max_lon, max_lat]` in WGS84 degrees, or empty
    /// if not convertible.
    pub fn bounds_lonlat(&self) -> Vec<f64> {
        match self.inner.bounding_box() {
            Some(b) => bounds_lonlat(self.inner.epsg(), self.inner.proj_string().as_deref(),
                                     [b.min_x, b.min_y, b.max_x, b.max_y]),
            None => Vec::new(),
        }
    }

    /// GDAL value transform as `[scale, offset]` (physical = raw*scale+offset),
    /// or empty if none. Apply to `read_*` outputs to get physical values.
    pub fn value_transform(&self) -> Vec<f64> {
        match self.inner.value_transform() {
            Some(t) => vec![t.scale, t.offset],
            None => Vec::new(),
        }
    }

    /// Full metadata as a JSON string (same shape as [`geotiff_info`]).
    pub fn info_json(&self) -> String {
        let proj_string = self.inner.proj_string();
        format_geotiff_meta_json(
            self.inner.width(),
            self.inner.height(),
            self.inner.band_count(),
            self.inner.epsg(),
            self.inner.no_data(),
            self.inner.bits_per_sample(),
            self.inner.sample_format(),
            self.inner.compression(),
            self.tiled,
            self.inner.is_bigtiff,
            self.inner.geo_transform(),
            proj_string.as_deref(),
        )
    }

    /// Band-0 statistics as a JSON string (same shape as [`geotiff_stats`]).
    pub fn stats_json(&self) -> String { stats_json_from(&self.inner) }

    // ── data reads ──
    fn check_band(&self, band: usize) -> Result<(), JsValue> {
        let n = self.inner.band_count();
        if band >= n {
            return Err(JsValue::from_str(&format!("band {band} out of range (bands={n})")));
        }
        Ok(())
    }

    /// Read a band as `f64`, converting from any on-disk type. `Float64Array`.
    pub fn read_band_f64(&self, band: usize) -> Result<Vec<f64>, JsValue> {
        self.check_band(band)?;
        guard_full_read(self.inner.width(), self.inner.height(), 1, 8)
            .map_err(|e| JsValue::from_str(&e))?;
        self.inner.read_band_as_f64(band).map_err(jerr("read"))
    }

    /// Read every band as `f64`, interleaved per pixel (`band0,band1,...`).
    pub fn read_all_f64(&self) -> Result<Vec<f64>, JsValue> {
        guard_full_read(self.inner.width(), self.inner.height(), self.inner.band_count(), 8)
            .map_err(|e| JsValue::from_str(&e))?;
        self.inner.read_all_f64().map_err(jerr("read"))
    }

    // Guard a native full-image decode (the engine decodes all tiles/strips at
    // `elem_bytes` per sample) against 32-bit overflow / memory blowup.
    fn guard_native(&self, band: usize, elem_bytes: usize) -> Result<(), JsValue> {
        self.check_band(band)?;
        guard_full_read(self.inner.width(), self.inner.height(), self.inner.band_count(), elem_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Read a band's raw, undecoded-to-native bytes. `Uint8Array`.
    pub fn read_band_bytes(&self, band: usize) -> Result<Vec<u8>, JsValue> {
        let bps = self.inner.bits_per_sample() as usize;
        if bps == 0 {
            return Err(JsValue::from_str("read: invalid bits_per_sample 0"));
        }
        self.guard_native(band, bps.div_ceil(8))?;
        self.inner.read_band_bytes(band).map_err(jerr("read"))
    }

    // Native typed reads: these require the band's on-disk type to match and
    // error otherwise. Use `read_band_f64` for format-agnostic access.
    /// Native `u8` band. `Uint8Array`.
    pub fn read_band_u8(&self, band: usize) -> Result<Vec<u8>, JsValue> {
        self.guard_native(band, 1)?; self.inner.read_band_u8(band).map_err(jerr("read"))
    }
    /// Native `i8` band. `Int8Array`.
    pub fn read_band_i8(&self, band: usize) -> Result<Vec<i8>, JsValue> {
        self.guard_native(band, 1)?; self.inner.read_band_i8(band).map_err(jerr("read"))
    }
    /// Native `u16` band. `Uint16Array`.
    pub fn read_band_u16(&self, band: usize) -> Result<Vec<u16>, JsValue> {
        self.guard_native(band, 2)?; self.inner.read_band_u16(band).map_err(jerr("read"))
    }
    /// Native `i16` band. `Int16Array`.
    pub fn read_band_i16(&self, band: usize) -> Result<Vec<i16>, JsValue> {
        self.guard_native(band, 2)?; self.inner.read_band_i16(band).map_err(jerr("read"))
    }
    /// Native `u32` band. `Uint32Array`.
    pub fn read_band_u32(&self, band: usize) -> Result<Vec<u32>, JsValue> {
        self.guard_native(band, 4)?; self.inner.read_band_u32(band).map_err(jerr("read"))
    }
    /// Native `i32` band. `Int32Array`.
    pub fn read_band_i32(&self, band: usize) -> Result<Vec<i32>, JsValue> {
        self.guard_native(band, 4)?; self.inner.read_band_i32(band).map_err(jerr("read"))
    }
    /// Native `f32` band. `Float32Array`.
    pub fn read_band_f32(&self, band: usize) -> Result<Vec<f32>, JsValue> {
        self.guard_native(band, 4)?; self.inner.read_band_f32(band).map_err(jerr("read"))
    }
}

// ───────────────────────── CogBuilder (writer) ─────────────────────────

/// Builder for encoding a Cloud Optimized GeoTIFF (tiled, with overviews and
/// GDAL ghost metadata) to bytes. A COG is also a valid plain GeoTIFF.
///
/// Configure with the `set_*` methods, then call one of `write_*` with the
/// pixel data to get a `Uint8Array` of the encoded file.
#[wasm_bindgen]
pub struct CogBuilder {
    width: u32,
    height: u32,
    bands: u16,
    epsg: Option<u16>,
    nodata: Option<f64>,
    geo_transform: Option<[f64; 6]>,
    compression: Compression,
    tile_size: Option<u32>,
    bigtiff: bool,
    overview_levels: Option<Vec<u32>>,
    resampling: Option<wbgeotiff::Resampling>,
    jpeg_quality: Option<u8>,
}

#[wasm_bindgen]
impl CogBuilder {
    /// New builder for a `width` x `height` raster with `bands` bands.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, bands: u16) -> CogBuilder {
        CogBuilder {
            width, height, bands: bands.max(1),
            epsg: None, nodata: None, geo_transform: None,
            compression: Compression::Deflate, tile_size: None,
            bigtiff: false, overview_levels: None,
            resampling: None, jpeg_quality: None,
        }
    }

    /// Set the EPSG code (1..=65535).
    pub fn set_epsg(&mut self, epsg: u32) { if (1..=65535).contains(&epsg) { self.epsg = Some(epsg as u16); } }
    /// Set the no-data sentinel value.
    pub fn set_nodata(&mut self, v: f64) { self.nodata = Some(v); }
    /// Set the full affine geo-transform:
    /// `[x_origin, pixel_width, row_rotation, y_origin, col_rotation, pixel_height]`.
    pub fn set_geo_transform(&mut self, gt: Vec<f64>) -> Result<(), JsValue> {
        if gt.len() != 6 { return Err(JsValue::from_str("geo_transform needs 6 values")); }
        self.geo_transform = Some([gt[0], gt[1], gt[2], gt[3], gt[4], gt[5]]);
        Ok(())
    }
    /// Convenience: north-up geo-transform from upper-left origin and pixel size.
    pub fn set_origin(&mut self, x_min: f64, y_max: f64, pixel_size: f64) {
        self.geo_transform = Some([x_min, pixel_size, 0.0, y_max, 0.0, -pixel_size]);
    }
    /// Compression: `none`, `lzw`, `deflate`, `packbits`, `webp`, `jpeg`, `jpegxl`.
    pub fn set_compression(&mut self, name: &str) -> Result<(), JsValue> {
        self.compression = match name.to_lowercase().as_str() {
            "none" => Compression::None,
            "lzw" => Compression::Lzw,
            "deflate" | "zip" => Compression::Deflate,
            "packbits" => Compression::PackBits,
            "webp" => Compression::WebP,
            "jpeg" => Compression::Jpeg,
            "jpegxl" | "jxl" => Compression::JpegXl,
            other => return Err(JsValue::from_str(&format!("unknown compression: {other}"))),
        };
        Ok(())
    }
    /// Internal tile size in pixels (default 512).
    pub fn set_tile_size(&mut self, px: u32) { self.tile_size = Some(px); }
    /// Force BigTIFF (64-bit offsets) for very large outputs.
    pub fn set_bigtiff(&mut self, on: bool) { self.bigtiff = on; }
    /// Explicit overview decimation factors (e.g. `[2,4,8]`); empty disables overviews.
    pub fn set_overview_levels(&mut self, levels: Vec<u32>) { self.overview_levels = Some(levels); }
    /// Overview resampling algorithm: `"nearest"` or `"average"` (default).
    pub fn set_resampling(&mut self, method: &str) -> Result<(), JsValue> {
        self.resampling = Some(match method.to_ascii_lowercase().as_str() {
            "nearest" => wbgeotiff::Resampling::Nearest,
            "average" | "mean" => wbgeotiff::Resampling::Average,
            other => return Err(JsValue::from_str(&format!("unknown resampling '{other}' (expected 'nearest' or 'average')"))),
        });
        Ok(())
    }
    /// JPEG / WebP / JPEG-XL compression quality in 1..=100.
    pub fn set_jpeg_quality(&mut self, quality: u8) {
        self.jpeg_quality = Some(quality.clamp(1, 100));
    }

    fn build(&self) -> CogWriter {
        let mut w = CogWriter::new(self.width, self.height, self.bands)
            .compression(self.compression);
        if let Some(e) = self.epsg { w = w.epsg(e); }
        if let Some(nd) = self.nodata { w = w.no_data(nd); }
        if let Some(g) = self.geo_transform {
            w = w.geo_transform(GeoTransform::new(g[0], g[1], g[2], g[3], g[4], g[5]));
        }
        if let Some(ts) = self.tile_size { w = w.tile_size(ts); }
        if self.bigtiff { w = w.bigtiff(true); }
        if let Some(ref lv) = self.overview_levels { w = w.overview_levels(lv.clone()); }
        if let Some(r) = self.resampling { w = w.resampling(r); }
        if let Some(q) = self.jpeg_quality { w = w.jpeg_quality(q); }
        w
    }

    fn validate_write_params(&self, len: usize, elem_bytes: usize) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "invalid dimensions {}x{}: width and height must be > 0",
                self.width, self.height
            ));
        }
        if let Some(ts) = self.tile_size {
            if ts == 0 {
                return Err("tile_size must be > 0".into());
            }
        }
        if let Some(ref levels) = self.overview_levels {
            if let Some(&bad) = levels.iter().find(|&&f| f < 2) {
                return Err(format!("overview level factor must be >= 2, got {bad}"));
            }
        }
        guard_full_read(self.width, self.height, self.bands as usize, elem_bytes)?;
        let expected = (self.width as u64)
            .checked_mul(self.height as u64)
            .and_then(|v| v.checked_mul(self.bands as u64))
            .ok_or_else(|| "width*height*bands overflow".to_string())?;
        if (len as u64) != expected {
            return Err(format!(
                "data length {len} != width*height*bands {expected}"
            ));
        }
        Ok(())
    }

    /// Encode `u8` pixel data to a COG. `Uint8Array`.
    pub fn write_u8(&self, data: &[u8]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 1).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_u8_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `i8` pixel data to a COG. `Int8Array` -> `Uint8Array`.
    pub fn write_i8(&self, data: &[i8]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 1).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_i8_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `u16` pixel data to a COG. `Uint16Array` -> `Uint8Array`.
    pub fn write_u16(&self, data: &[u16]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 2).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_u16_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `i16` pixel data to a COG. `Int16Array` -> `Uint8Array`.
    pub fn write_i16(&self, data: &[i16]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 2).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_i16_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `u32` pixel data to a COG. `Uint32Array` -> `Uint8Array`.
    pub fn write_u32(&self, data: &[u32]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 4).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_u32_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `i32` pixel data to a COG. `Int32Array` -> `Uint8Array`.
    pub fn write_i32(&self, data: &[i32]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 4).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_i32_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `f32` pixel data to a COG. `Uint8Array`.
    pub fn write_f32(&self, data: &[f32]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 4).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_f32_to_vec(data).map_err(jerr("write"))
    }
    /// Encode `f64` pixel data to a COG. `Uint8Array`.
    pub fn write_f64(&self, data: &[f64]) -> Result<Vec<u8>, JsValue> {
        self.validate_write_params(data.len(), 8).map_err(|e| JsValue::from_str(&e))?;
        self.build().write_f64_to_vec(data).map_err(jerr("write"))
    }
}

// ───────────────────────── Standalone CRS / Projection API ─────────────────────────

fn parse_crs_spec(spec: &str) -> Result<wbprojection::Crs, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("CRS specification cannot be empty".into());
    }
    if let Some(code_str) = trimmed
        .strip_prefix("EPSG:")
        .or_else(|| trimmed.strip_prefix("epsg:"))
    {
        let code = code_str
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid EPSG code '{trimmed}'"))?;
        return wbprojection::Crs::from_epsg(code).map_err(|e| format!("CRS '{trimmed}': {e}"));
    }
    if let Ok(code) = trimmed.parse::<u32>() {
        return wbprojection::Crs::from_epsg(code).map_err(|e| format!("CRS EPSG:{code}: {e}"));
    }
    if trimmed.starts_with('+') {
        return wbprojection::from_proj_string(trimmed)
            .map_err(|e| format!("invalid PROJ string: {e}"));
    }
    wbprojection::Crs::from_wkt(trimmed).map_err(|e| format!("invalid WKT CRS: {e}"))
}

pub(crate) fn reproject_points_inner(
    points_xy: &[f64],
    src_crs: &str,
    dst_crs: &str,
) -> Result<Vec<f64>, String> {
    if !points_xy.len().is_multiple_of(2) {
        return Err("points_xy must have even length [x0,y0,x1,y1,...]".into());
    }
    let src = parse_crs_spec(src_crs)?;
    let dst = parse_crs_spec(dst_crs)?;
    let mut out = Vec::with_capacity(points_xy.len());
    for pair in points_xy.as_chunks::<2>().0 {
        let (tx, ty) = src
            .transform_to_in_units(pair[0], pair[1], &dst)
            .map_err(|e| format!("reproject failed for ({}, {}): {e}", pair[0], pair[1]))?;
        out.push(tx);
        out.push(ty);
    }
    Ok(out)
}

/// Reproject a flat `[x0,y0,x1,y1,...]` coordinate array from `src_crs` to `dst_crs`.
///
/// Each CRS may be an EPSG code (`"EPSG:4326"` or `"4326"`), a PROJ string
/// (`"+proj=..."`), or an OGC WKT string. Respects projected linear units
/// (`to_meter`) automatically.
#[wasm_bindgen]
pub fn reproject_points(
    points_xy: &[f64],
    src_crs: &str,
    dst_crs: &str,
) -> Result<Vec<f64>, JsValue> {
    reproject_points_inner(points_xy, src_crs, dst_crs).map_err(|e| JsValue::from_str(&e))
}

/// Return metadata about a CRS specification (EPSG code, PROJ string, or WKT)
/// as JSON: `{"ok":true,"name","is_geographic","is_projected","to_meter","wkt"}`.
#[wasm_bindgen]
pub fn crs_info(crs: &str) -> String {
    match parse_crs_spec(crs) {
        Ok(c) => {
            let wkt = c.to_wkt();
            format!(
                "{{\"ok\":true,\"name\":{},\"is_geographic\":{},\"is_projected\":{},\"to_meter\":{},\"wkt\":{}}}",
                json_escape_str(&c.name),
                c.is_geographic(),
                c.is_projected(),
                json_f64(c.to_meter()),
                json_escape_str(&wkt),
            )
        }
        Err(e) => err_json(&e),
    }
}

// ───────────────────────── CogStream (range-request reading) ─────────────────────────

/// Range-request reader for a (tiled) Cloud Optimized GeoTIFF.
///
/// The wasm module does no network I/O itself; this class parses the header and
/// tells the JS host exactly which byte ranges to fetch, then decodes the tiles
/// the host fetches. Typical flow:
///
/// 1. Range-fetch the first chunk of the file (e.g. 0..1 MiB) and
///    `new CogStream(headerBytes)`. If it throws "need more header bytes", fetch
///    a larger prefix and retry.
/// 2. Pick a level (0 = full res, higher = overviews) and a pixel window.
/// 3. `tiles_for_window(level, x, y, w, h)` returns the tiles and their byte
///    ranges; range-fetch each, then `decode_tile_f64(level, bytes)`.
///
/// A *plain* (non-COG) GeoTIFF, as GDAL and libtiff write one by default, keeps
/// its directory at the **end** of the file, so no front-of-file prefix short of
/// the whole file can reach it. Use `first_ifd_offset` to locate the directory
/// and `CogStream.from_windows` to parse it from a small tail window.
#[wasm_bindgen]
pub struct CogStream {
    layout: CogLayout,
}

/// Largest integer a JS number holds exactly (2^53 - 1). Byte offsets cross the
/// wasm boundary as `f64`, so anything past this would come back as a *nearby*
/// offset rather than the one meant — a silently wrong read. No real file gets
/// close (it is 8 PB); a corrupt or hostile header can, so it is rejected.
const MAX_SAFE_OFFSET: f64 = 9_007_199_254_740_991.0;

/// A byte offset that survives the round trip through a JS number.
fn checked_offset(what: &str, offset: f64) -> Result<u64, JsValue> {
    checked_offset_inner(what, offset).map_err(|e| JsValue::from_str(&e))
}

fn checked_offset_inner(what: &str, offset: f64) -> Result<u64, String> {
    if !offset.is_finite() || offset < 0.0 || offset > MAX_SAFE_OFFSET || offset.fract() != 0.0 {
        return Err(format!(
            "header: {what} must be a whole byte offset in 0..=2^53-1, got {offset}"
        ));
    }
    Ok(offset as u64)
}

fn checked_js_u64(what: &str, v: u64) -> Result<f64, String> {
    if v > MAX_SAFE_OFFSET as u64 {
        return Err(format!(
            "header: {what} {v} is past the exactly representable range (2^53-1)"
        ));
    }
    Ok(v as f64)
}

/// Offset of a GeoTIFF's first IFD, read from the file's first 8 (classic TIFF)
/// or 16 (BigTIFF) bytes. An offset past the prefix you already hold means the
/// directory lives further into the file: fetch that region and hand it to
/// `CogStream.from_windows`.
///
/// Throws on an offset a JS number cannot hold exactly, which only a corrupt
/// header produces: passing it back would address the wrong bytes.
#[wasm_bindgen]
pub fn first_ifd_offset(header_bytes: &[u8]) -> Result<f64, JsValue> {
    let off = GeoTiff::first_ifd_offset(header_bytes).map_err(jerr("header"))?;
    if off > MAX_SAFE_OFFSET as u64 {
        return Err(JsValue::from_str(&format!(
            "header: first IFD offset {off} is past the exactly representable range (2^53-1)"
        )));
    }
    Ok(off as f64)
}

#[wasm_bindgen]
impl CogStream {
    /// Parse a COG's tile layout from front-of-file header bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(header_bytes: &[u8]) -> Result<CogStream, JsValue> {
        let layout = GeoTiff::parse_cog_layout(header_bytes).map_err(jerr("header"))?;
        Ok(CogStream { layout })
    }

    /// Parse the tile layout from two disjoint windows of the file: a
    /// front-of-file `prefix` and a `tail` starting at absolute byte offset
    /// `tail_offset`.
    ///
    /// This is the path for a plain GeoTIFF whose directory sits at the end of
    /// the file. Fetch the first few kilobytes plus the region from
    /// `first_ifd_offset` to the end and pass both; the bytes in between are
    /// pixel data that header parsing never reads. If a tag array happens to sit
    /// *before* the directory, this throws "need more header bytes at offset N" —
    /// widen the tail to cover N and retry.
    pub fn from_windows(
        prefix: &[u8],
        tail_offset: f64,
        tail: &[u8],
    ) -> Result<CogStream, JsValue> {
        let tail_offset = checked_offset("tail_offset", tail_offset)?;
        let layout = GeoTiff::parse_cog_layout_windowed(prefix, tail_offset, tail)
            .map_err(jerr("header"))?;
        Ok(CogStream { layout })
    }

    /// Number of resolution levels (1 + overview count).
    #[wasm_bindgen(getter)]
    pub fn num_levels(&self) -> usize { self.layout.levels.len() }
    /// EPSG code of the full-resolution level, if any.
    #[wasm_bindgen(getter)]
    pub fn epsg(&self) -> Option<u32> { self.layout.epsg.map(|e| e as u32) }
    /// No-data sentinel, if declared.
    #[wasm_bindgen(getter)]
    pub fn nodata(&self) -> Option<f64> { self.layout.no_data }

    /// Level-0 geo-transform `[x_origin, pixel_width, row_rot, y_origin, col_rot,
    /// pixel_height]`, or empty if not georeferenced.
    pub fn geo_transform(&self) -> Vec<f64> {
        match self.layout.geo_transform.as_ref() {
            Some(g) => vec![g.x_origin, g.pixel_width, g.row_rotation,
                            g.y_origin, g.col_rotation, g.pixel_height],
            None => Vec::new(),
        }
    }

    // Full-resolution bbox (dataset CRS) from the level-0 geo-transform.
    fn bbox(&self) -> Option<[f64; 4]> {
        let g = self.layout.geo_transform.as_ref()?;
        let l0 = self.layout.levels.first()?;
        Some(bbox_from_gt(g, l0.width, l0.height))
    }

    /// Bounding box `[min_x, min_y, max_x, max_y]` in the dataset CRS, or empty.
    pub fn bounding_box(&self) -> Vec<f64> {
        self.bbox().map(|b| b.to_vec()).unwrap_or_default()
    }

    /// Image center `[x, y]` in the dataset CRS, or empty.
    pub fn center(&self) -> Vec<f64> {
        match self.bbox() {
            Some(b) => vec![(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0],
            None => Vec::new(),
        }
    }

    /// Image center `[lon, lat]` in WGS84 degrees, or empty if not convertible.
    pub fn center_lonlat(&self) -> Vec<f64> {
        let ps = self.layout.proj_string.as_deref();
        match self.bbox() {
            Some(b) => match to_lonlat(self.layout.epsg, ps, (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) {
                Some((lon, lat)) => vec![lon, lat],
                None => Vec::new(),
            },
            None => Vec::new(),
        }
    }

    /// Bounds `[min_lon, min_lat, max_lon, max_lat]` in WGS84 degrees, or empty.
    pub fn bounds_lonlat(&self) -> Vec<f64> {
        match self.bbox() {
            Some(b) => bounds_lonlat(self.layout.epsg, self.layout.proj_string.as_deref(), b),
            None => Vec::new(),
        }
    }

    /// JSON array describing every level: `[{level,width,height,tile_width,
    /// tile_height,tiles_x,tiles_y,bands,bits_per_sample,sample_format,compression}]`.
    pub fn levels_json(&self) -> String {
        let mut parts = Vec::with_capacity(self.layout.levels.len());
        for (i, lv) in self.layout.levels.iter().enumerate() {
            parts.push(format!(
                "{{\"level\":{},\"width\":{},\"height\":{},\"tile_width\":{},\"tile_height\":{},\
\"tiles_x\":{},\"tiles_y\":{},\"bands\":{},\"bits_per_sample\":{},\"sample_format\":\"{}\",\"compression\":\"{:?}\"}}",
                i, lv.width, lv.height, lv.tile_width, lv.tile_height, lv.tiles_x, lv.tiles_y,
                lv.samples_per_pixel, lv.bits_per_sample, sample_format_str(lv.sample_format), lv.compression
            ));
        }
        format!("[{}]", parts.join(","))
    }

    fn level(&self, level: usize) -> Result<&wbgeotiff::CogLevel, JsValue> {
        self.layout.levels.get(level)
            .ok_or_else(|| JsValue::from_str(&format!("level {level} out of range (levels={})", self.layout.levels.len())))
    }

    /// `[offset, length]` byte range of the tile at `(col, row)` on `level`.
    pub fn tile_range(&self, level: usize, col: u32, row: u32) -> Result<Vec<f64>, JsValue> {
        let lv = self.level(level)?;
        let (off, len) = lv.tile_range(col, row)
            .ok_or_else(|| JsValue::from_str(&format!("tile ({col},{row}) out of range")))?;
        let off = checked_js_u64("tile offset", off).map_err(|e| JsValue::from_str(&e))?;
        let len = checked_js_u64("tile length", len).map_err(|e| JsValue::from_str(&e))?;
        Ok(vec![off, len])
    }

    /// Tiles covering a pixel window on `level`, as a JSON array of
    /// `{col,row,offset,length}`. Fetch each byte range, then `decode_tile_f64`.
    pub fn tiles_for_window(&self, level: usize, x: u32, y: u32, w: u32, h: u32) -> Result<String, JsValue> {
        let lv = self.level(level)?;
        if w == 0 || h == 0 { return Ok("[]".to_string()); }
        if lv.tile_width == 0 || lv.tile_height == 0 {
            return Err(JsValue::from_str("invalid tile dimensions (0)"));
        }
        let x1 = (x.saturating_add(w).min(lv.width)).saturating_sub(1);
        let y1 = (y.saturating_add(h).min(lv.height)).saturating_sub(1);
        if x >= lv.width || y >= lv.height {
            return Err(JsValue::from_str("window origin outside image"));
        }
        let c0 = x / lv.tile_width;
        let c1 = x1 / lv.tile_width;
        let r0 = y / lv.tile_height;
        let r1 = y1 / lv.tile_height;
        let mut parts = Vec::new();
        for row in r0..=r1 {
            for col in c0..=c1 {
                if let Some((off, len)) = lv.tile_range(col, row) {
                    checked_js_u64("tile offset", off).map_err(|e| JsValue::from_str(&e))?;
                    checked_js_u64("tile length", len).map_err(|e| JsValue::from_str(&e))?;
                    parts.push(format!(
                        "{{\"col\":{col},\"row\":{row},\"offset\":{off},\"length\":{len}}}"));
                }
            }
        }
        Ok(format!("[{}]", parts.join(",")))
    }

    /// Decode one tile's fetched (compressed) bytes into an `f64` `Float64Array`,
    /// pixel-interleaved, length `tile_width * tile_height * bands`. Edge tiles
    /// come back full-size; clip to the image/window on the JS side.
    pub fn decode_tile_f64(&self, level: usize, tile_bytes: &[u8]) -> Result<Vec<f64>, JsValue> {
        let lv = self.level(level)?;
        guard_full_read(lv.tile_width, lv.tile_height, lv.samples_per_pixel as usize, 8)
            .map_err(|e| JsValue::from_str(&e))?;
        lv.decode_tile_f64(tile_bytes).map_err(jerr("decode tile"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn err_json_escapes_backslashes_quotes_and_controls() {
        let s = err_json("bad \"path\" C:\\tmp\\a\nb\x01");
        let parsed: serde_json::Value = serde_json::from_str(&s).expect("valid JSON");
        assert_eq!(parsed["ok"], false);
        assert_eq!(parsed["error"], "bad \"path\" C:\\tmp\\a\nb\x01");
    }

    #[test]
    fn bbox_from_gt_accounts_for_rotation() {
        // 90-degree rotated transform: pixel_width == 0, pixel_height == 0,
        // row_rotation == 2.0, col_rotation == -3.0
        let gt = GeoTransform::new(10.0, 0.0, 2.0, 20.0, -3.0, 0.0);
        let b = bbox_from_gt(&gt, 4, 5);
        // Corners: (10,20), (10, 20-12=8), (10+10=20, 20), (20, 8)
        assert_eq!(b, [10.0, 8.0, 20.0, 20.0]);
    }

    #[test]
    fn cog_builder_rejects_overflow_and_zero_params() {
        let cb = CogBuilder::new(65_536, 65_536, 1);
        let err = cb.validate_write_params(0, 1).unwrap_err();
        assert!(err.contains("too large"), "expected budget guard error, got: {err}");

        let mut zero_tile = CogBuilder::new(8, 8, 1);
        zero_tile.set_tile_size(0);
        assert!(zero_tile.validate_write_params(64, 1).is_err());

        let mut zero_ov = CogBuilder::new(8, 8, 1);
        zero_ov.set_overview_levels(vec![0]);
        assert!(zero_ov.validate_write_params(64, 1).is_err());

        let mut one_ov = CogBuilder::new(8, 8, 1);
        one_ov.set_overview_levels(vec![1]);
        assert!(one_ov.validate_write_params(64, 1).is_err());

        let zero_dim = CogBuilder::new(0, 8, 1);
        assert!(zero_dim.validate_write_params(0, 1).is_err());

        assert!(CogBuilder::new(4, 4, 1).validate_write_params(16, 1).is_ok());
    }

    #[test]
    fn geotiff_reader_info_json_matches_geotiff_info_fields() {
        let pixels: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let cog = CogWriter::new(4, 4, 1)
            .epsg(4326)
            .geo_transform(GeoTransform::new(0.0, 1.0, 0.0, 4.0, 0.0, -1.0))
            .write_f32_to_vec(&pixels)
            .unwrap();
        let info_a: serde_json::Value = serde_json::from_str(&geotiff_info(&cog)).unwrap();
        let tiled = GeoTiff::peek_meta(&cog).unwrap().tiled;
        let reader = GeoTiffReader { inner: GeoTiff::from_bytes(&cog).unwrap(), tiled };
        let info_b: serde_json::Value = serde_json::from_str(&reader.info_json()).unwrap();
        for key in ["ok", "width", "height", "bands", "epsg", "tiled", "bigtiff", "bbox", "center", "center_lonlat", "bbox_lonlat"] {
            assert_eq!(info_a[key], info_b[key], "mismatch on key {key}");
        }
        let stats: serde_json::Value = serde_json::from_str(&geotiff_stats(&cog)).unwrap();
        assert_eq!(stats["ok"], true);
        assert_eq!(stats["valid"], 16);
        assert_eq!(stats["min"], 0.0);
        assert_eq!(stats["max"], 15.0);
    }

    #[test]
    fn vector_info_escapes_special_property_names() {
        let gj = br#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[1.0,2.0]},"properties":{"a\"b\\c\nd":1}}]}"#;
        let out = crate::vector::vector_info_inner(gj, "geojson").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["fields"][0]["name"], "a\"b\\c\nd");
    }

    #[test]
    fn morans_i_emits_valid_json_when_no_neighbors() {
        // Points are far apart (> distance_threshold = 0.1), so sum_weights == 0 -> NaN stats.
        let pts = [0.0, 0.0, 100.0, 0.0, 200.0, 0.0];
        let vals = [1.0, 2.0, 3.0];
        let out = crate::analysis::morans_i_inner(&pts, &vals, 0.1).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(parsed["ok"], true);
        assert!(parsed["morans_i"].is_null());
    }

    #[test]
    fn lidar_read_xyz_rejects_huge_las_header_before_decoding() {
        // Craft a minimal valid 227-byte LAS 1.2 header claiming 100_000_000 points
        // (100M * 24 bytes = 2.4 GB > 1 GB budget), with 0 bytes of point payload.
        let mut hdr = vec![0u8; 227];
        hdr[0..4].copy_from_slice(b"LASF");
        hdr[24] = 1; // version major
        hdr[25] = 2; // version minor
        hdr[94..96].copy_from_slice(&227u16.to_le_bytes()); // header size
        hdr[96..100].copy_from_slice(&227u32.to_le_bytes()); // offset to point data
        hdr[104] = 0; // point data format 0
        hdr[105..107].copy_from_slice(&20u16.to_le_bytes()); // record length
        hdr[107..111].copy_from_slice(&100_000_000u32.to_le_bytes()); // legacy point count
        hdr[131..139].copy_from_slice(&0.01f64.to_le_bytes()); // x scale
        hdr[139..147].copy_from_slice(&0.01f64.to_le_bytes()); // y scale
        hdr[147..155].copy_from_slice(&0.01f64.to_le_bytes()); // z scale
        let err = crate::lidar::lidar_read_xyz_inner(&hdr, "las").unwrap_err();
        assert!(err.contains("too large"), "expected budget error, got: {err}");
    }

    #[test]
    fn checked_js_u64_rejects_unsafe_offsets() {
        assert!(checked_js_u64("offset", 9_007_199_254_740_991).is_ok());
        assert!(checked_js_u64("offset", 9_007_199_254_740_992).is_err());
        assert!(checked_offset_inner("offset", f64::NAN).is_err());
        assert!(checked_offset_inner("offset", -1.0).is_err());
    }

    #[test]
    fn reproject_points_and_crs_info_work() {
        let info: serde_json::Value = serde_json::from_str(&crs_info("EPSG:3857")).unwrap();
        assert_eq!(info["ok"], true);
        assert_eq!(info["is_projected"], true);
        assert_eq!(info["to_meter"], 1.0);

        let bad: serde_json::Value = serde_json::from_str(&crs_info("EPSG:9999999")).unwrap();
        assert_eq!(bad["ok"], false);

        let out = reproject_points_inner(&[0.0, 0.0, -75.0, 40.0], "EPSG:4326", "EPSG:3857").unwrap();
        assert_eq!(out.len(), 4);
        assert!(out[0].abs() < 1e-6 && out[1].abs() < 1e-6);
        assert!((out[2] - (-8348961.8)).abs() < 50.0);
        assert!((out[3] - 4865942.3).abs() < 50.0);
    }

    #[test]
    fn cog_builder_integer_writers_and_options_roundtrip() {
        let mut cb = CogBuilder::new(4, 4, 1);
        cb.set_tile_size(16);
        cb.resampling = Some(wbgeotiff::Resampling::Nearest);
        cb.set_jpeg_quality(80);

        let u16_data: Vec<u16> = (0..16).map(|i| i * 100).collect();
        let bytes = cb.build().write_u16_to_vec(&u16_data).unwrap();
        let gt = GeoTiff::from_bytes(&bytes).unwrap();
        assert_eq!(gt.read_band_u16(0).unwrap(), u16_data);

        let i16_data: Vec<i16> = (-8..8).map(|i| i * 50).collect();
        let bytes_i16 = cb.build().write_i16_to_vec(&i16_data).unwrap();
        let gt_i16 = GeoTiff::from_bytes(&bytes_i16).unwrap();
        assert_eq!(gt_i16.read_band_i16(0).unwrap(), i16_data);

        let i8_data: Vec<i8> = (-8..8).collect();
        let bytes_i8 = cb.build().write_i8_to_vec(&i8_data).unwrap();
        let gt_i8 = GeoTiff::from_bytes(&bytes_i8).unwrap();
        assert_eq!(gt_i8.read_band_i8(0).unwrap(), i8_data);

        let u32_data: Vec<u32> = (0..16).map(|i| i * 100_000).collect();
        let bytes_u32 = cb.build().write_u32_to_vec(&u32_data).unwrap();
        let gt_u32 = GeoTiff::from_bytes(&bytes_u32).unwrap();
        assert_eq!(gt_u32.read_band_u32(0).unwrap(), u32_data);

        let i32_data: Vec<i32> = (-8..8).map(|i| i * 100_000).collect();
        let bytes_i32 = cb.build().write_i32_to_vec(&i32_data).unwrap();
        let gt_i32 = GeoTiff::from_bytes(&bytes_i32).unwrap();
        assert_eq!(gt_i32.read_band_i32(0).unwrap(), i32_data);
    }
}
