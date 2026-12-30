//! LiDAR point clouds: read LAS / LAZ / PLY from memory. Backed by the pure-Rust
//! `wblidar` engine (native LAS reader + LASzip decoder, no C deps).
use std::io::Cursor;
use wasm_bindgen::prelude::*;
use wblidar::las::reader::LasReader;
use wblidar::laz::reader::LazReader;
use wblidar::ply::reader::PlyReader;
use wblidar::{PointReader, PointRecord};
use crate::json_f64;

const MAX_LIDAR_OUTPUT_BYTES: u64 = 1_000_000_000;

struct LasMeta {
    points: u64,
    epsg: Option<u32>,
    point_format: String,
    bounds: [f64; 6],
    copc: bool,
}

/// LiDAR formats this build can read from memory.
#[wasm_bindgen]
pub fn lidar_formats() -> String {
    "las,laz,ply".to_string()
}

/// Guard point-cloud output allocations before reading points so huge LAS/LAZ/PLY
/// headers return a clean error instead of aborting 32-bit WASM linear memory.
fn guard_point_budget(points: u64, bytes_per_point: u64) -> Result<usize, String> {
    let total_bytes = points.saturating_mul(bytes_per_point);
    if total_bytes > MAX_LIDAR_OUTPUT_BYTES {
        return Err(format!(
            "{points} points too large to return as one array in 32-bit WASM; downsample first"
        ));
    }
    usize::try_from(points).map_err(|_| {
        format!("{points} points exceed 32-bit WASM addressable range; downsample first")
    })
}

/// `LasReader` parses only the header + VLRs, so this never triggers the LAZ
/// chunk-table decode (which can fail on COPC's structure).
fn las_meta(data: &[u8], ctx: &str) -> Result<LasMeta, String> {
    let r = LasReader::new(Cursor::new(data)).map_err(|e| format!("{ctx}: {e}"))?;
    let h = r.header();
    let points = h.point_count_64.unwrap_or(h.legacy_point_count as u64);
    let bounds = [h.min_x, h.min_y, h.min_z, h.max_x, h.max_y, h.max_z];
    let copc = r.vlrs().iter().any(|v| v.key.user_id.eq_ignore_ascii_case("copc"));
    Ok(LasMeta {
        points,
        epsg: r.crs().and_then(|c| c.epsg),
        point_format: format!("{:?}", h.point_data_format),
        bounds,
        copc,
    })
}

fn stream_points<F>(data: &[u8], format: &str, bytes_per_point: u64, mut on_point: F) -> Result<(), String>
where
    F: FnMut(&PointRecord),
{
    let fmt = format.to_lowercase();
    match fmt.as_str() {
        "las" => {
            let meta = las_meta(data, "las")?;
            guard_point_budget(meta.points, bytes_per_point)?;
            let mut reader = LasReader::new(Cursor::new(data)).map_err(|e| format!("las: {e}"))?;
            drain_reader(&mut reader, "las", bytes_per_point, &mut on_point)
        }
        "laz" => {
            // COPC streams have a variable-chunk LASzip structure the standard
            // LazReader does not decode; refuse cleanly rather than risk a panic.
            let meta = las_meta(data, "laz")?;
            if meta.copc {
                return Err(
                    "COPC point clouds are not supported for full point reads yet; \
use lidar_info for header metadata"
                        .to_string(),
                );
            }
            guard_point_budget(meta.points, bytes_per_point)?;
            let mut reader = LazReader::new(Cursor::new(data)).map_err(|e| format!("laz: {e}"))?;
            drain_reader(&mut reader, "laz", bytes_per_point, &mut on_point)
        }
        "ply" => {
            let mut reader = PlyReader::new(Cursor::new(data)).map_err(|e| format!("ply: {e}"))?;
            if let Some(n) = reader.point_count() {
                guard_point_budget(n, bytes_per_point)?;
            }
            drain_reader(&mut reader, "ply", bytes_per_point, &mut on_point)
        }
        other => Err(format!("unsupported LiDAR format '{other}'")),
    }
}

fn drain_reader<R: PointReader, F: FnMut(&PointRecord)>(
    reader: &mut R,
    ctx: &str,
    bytes_per_point: u64,
    on_point: &mut F,
) -> Result<(), String> {
    let mut rec = PointRecord::default();
    let mut count = 0u64;
    while reader.read_point(&mut rec).map_err(|e| format!("{ctx}: {e}"))? {
        count = count.saturating_add(1);
        if count.saturating_mul(bytes_per_point) > MAX_LIDAR_OUTPUT_BYTES {
            return Err(format!(
                "{count} points too large to return as one array in 32-bit WASM; downsample first"
            ));
        }
        on_point(&rec);
    }
    Ok(())
}

pub(crate) fn lidar_info_inner(data: &[u8], format: &str) -> Result<String, String> {
    let fmt = format.to_lowercase();
    let (points, epsg, pfmt, bounds, copc) = match fmt.as_str() {
        "las" | "laz" => {
            let meta = las_meta(data, &fmt)?;
            (meta.points, meta.epsg, Some(meta.point_format), Some(meta.bounds), meta.copc)
        }
        "ply" => {
            let mut r = PlyReader::new(Cursor::new(data)).map_err(|e| format!("ply: {e}"))?;
            let mut rec = PointRecord::default();
            let mut count = 0u64;
            let mut b = [
                f64::INFINITY, f64::INFINITY, f64::INFINITY,
                f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY,
            ];
            let mut any_finite = false;
            while r.read_point(&mut rec).map_err(|e| format!("ply: {e}"))? {
                count += 1;
                if rec.x.is_finite() && rec.y.is_finite() && rec.z.is_finite() {
                    any_finite = true;
                    b[0] = b[0].min(rec.x); b[1] = b[1].min(rec.y); b[2] = b[2].min(rec.z);
                    b[3] = b[3].max(rec.x); b[4] = b[4].max(rec.y); b[5] = b[5].max(rec.z);
                }
            }
            (count, None, None, if any_finite { Some(b) } else { None }, false)
        }
        other => return Err(format!("unsupported LiDAR format '{other}' (las, laz, ply)")),
    };
    let epsg = epsg.map(|e| e.to_string()).unwrap_or_else(|| "null".into());
    let pfmt = pfmt.map(|s| format!("\"{s}\"")).unwrap_or_else(|| "null".into());
    let bounds = bounds
        .map(|b| {
            format!(
                "[{},{},{},{},{},{}]",
                json_f64(b[0]), json_f64(b[1]), json_f64(b[2]),
                json_f64(b[3]), json_f64(b[4]), json_f64(b[5])
            )
        })
        .unwrap_or_else(|| "null".into());
    Ok(format!(
        "{{\"ok\":true,\"format\":\"{fmt}\",\"points\":{points},\"epsg\":{epsg},\"point_format\":{pfmt},\"bounds\":{bounds},\"copc\":{copc}}}"
    ))
}

/// Read a LiDAR file's metadata as JSON. For LAS/LAZ this is header-only (count,
/// bounds, CRS, point format, COPC flag) and never decodes points:
/// `{"ok":true,"format","points","epsg"|null,"point_format"|null,
///   "bounds":[min_x,min_y,min_z,max_x,max_y,max_z]|null,"copc":bool}`.
#[wasm_bindgen]
pub fn lidar_info(data: &[u8], format: &str) -> Result<String, JsValue> {
    lidar_info_inner(data, format).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn lidar_read_xyz_inner(data: &[u8], format: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    stream_points(data, format, 24, |p| {
        out.push(p.x);
        out.push(p.y);
        out.push(p.z);
    })?;
    Ok(out)
}

/// Read all point coordinates as an interleaved `Float64Array`
/// `[x0,y0,z0, x1,y1,z1, ...]` (length `3 * point_count`).
///
/// Guarded against 32-bit memory blowup; very large clouds return a clean error
/// (read the header with `lidar_info`, or downsample on your side).
#[wasm_bindgen]
pub fn lidar_read_xyz(data: &[u8], format: &str) -> Result<Vec<f64>, JsValue> {
    lidar_read_xyz_inner(data, format).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn lidar_read_classification_inner(data: &[u8], format: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    stream_points(data, format, 1, |p| {
        out.push(p.classification);
    })?;
    Ok(out)
}

/// Read per-point classification codes as a `Uint8Array` (length `point_count`).
#[wasm_bindgen]
pub fn lidar_read_classification(data: &[u8], format: &str) -> Result<Vec<u8>, JsValue> {
    lidar_read_classification_inner(data, format).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn lidar_read_intensity_inner(data: &[u8], format: &str) -> Result<Vec<u16>, String> {
    let mut out = Vec::new();
    stream_points(data, format, 2, |p| {
        out.push(p.intensity);
    })?;
    Ok(out)
}

/// Read per-point intensity as a `Uint16Array` (length `point_count`).
#[wasm_bindgen]
pub fn lidar_read_intensity(data: &[u8], format: &str) -> Result<Vec<u16>, JsValue> {
    lidar_read_intensity_inner(data, format).map_err(|e| JsValue::from_str(&e))
}

/// Stateful LiDAR point-cloud reader that decodes a LAS, LAZ, or PLY file once
/// so callers can inspect metadata and extract XYZ, intensity, classification,
/// RGB color, return numbers, and GPS time without re-decoding the file on
/// every attribute read.
#[wasm_bindgen]
pub struct LidarReader {
    format: String,
    epsg: Option<u32>,
    point_format: Option<String>,
    bounds: Option<[f64; 6]>,
    points: Vec<PointRecord>,
}

impl LidarReader {
    pub(crate) fn from_bytes_inner(data: &[u8], format: &str) -> Result<Self, String> {
        let fmt = format.to_lowercase();
        let (epsg, point_format, header_bounds) = match fmt.as_str() {
            "las" | "laz" => {
                let meta = las_meta(data, &fmt)?;
                if fmt == "laz" && meta.copc {
                    return Err(
                        "COPC point clouds are not supported for full point reads yet; \
use lidar_info for header metadata"
                            .to_string(),
                    );
                }
                (meta.epsg, Some(meta.point_format), Some(meta.bounds))
            }
            "ply" => (None, None, None),
            other => return Err(format!("unsupported LiDAR format '{other}' (las, laz, ply)")),
        };

        // Guard memory budget using the full PointRecord footprint so large clouds
        // fail cleanly before exhausting 32-bit WASM linear memory.
        let bytes_per_record = std::mem::size_of::<PointRecord>() as u64;
        let mut points = Vec::new();
        stream_points(data, &fmt, bytes_per_record.max(24), |p| {
            points.push(p.clone());
        })?;

        let bounds = header_bounds.or_else(|| {
            let mut b = [
                f64::INFINITY, f64::INFINITY, f64::INFINITY,
                f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY,
            ];
            let mut any_finite = false;
            for rec in &points {
                if rec.x.is_finite() && rec.y.is_finite() && rec.z.is_finite() {
                    any_finite = true;
                    b[0] = b[0].min(rec.x); b[1] = b[1].min(rec.y); b[2] = b[2].min(rec.z);
                    b[3] = b[3].max(rec.x); b[4] = b[4].max(rec.y); b[5] = b[5].max(rec.z);
                }
            }
            any_finite.then_some(b)
        });

        Ok(Self {
            format: fmt,
            epsg,
            point_format,
            bounds,
            points,
        })
    }
}

#[wasm_bindgen]
impl LidarReader {
    /// Decode a LAS, LAZ, or PLY file once into a reusable point-cloud handle.
    #[wasm_bindgen(constructor)]
    pub fn new(data: &[u8], format: &str) -> Result<LidarReader, JsValue> {
        Self::from_bytes_inner(data, format).map_err(|e| JsValue::from_str(&e))
    }

    /// Number of decoded points.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.points.len()
    }

    /// Whether any decoded point carries RGB color channels.
    pub fn has_rgb(&self) -> bool {
        self.points.iter().any(|p| p.color.is_some())
    }

    /// Whether any decoded point carries GPS timestamps.
    pub fn has_gps_time(&self) -> bool {
        self.points.iter().any(|p| p.gps_time.is_some())
    }

    /// Return metadata JSON matching `lidar_info`, plus `has_rgb` and `has_gps_time`.
    pub fn info_json(&self) -> String {
        let epsg = self.epsg.map(|e| e.to_string()).unwrap_or_else(|| "null".into());
        let pfmt = self
            .point_format
            .as_ref()
            .map(|s| format!("\"{s}\""))
            .unwrap_or_else(|| "null".into());
        let bounds = self
            .bounds
            .map(|b| {
                format!(
                    "[{},{},{},{},{},{}]",
                    json_f64(b[0]), json_f64(b[1]), json_f64(b[2]),
                    json_f64(b[3]), json_f64(b[4]), json_f64(b[5])
                )
            })
            .unwrap_or_else(|| "null".into());
        format!(
            "{{\"ok\":true,\"format\":\"{}\",\"points\":{},\"epsg\":{epsg},\"point_format\":{pfmt},\"bounds\":{bounds},\"copc\":false,\"has_rgb\":{},\"has_gps_time\":{}}}",
            self.format,
            self.points.len(),
            self.has_rgb(),
            self.has_gps_time()
        )
    }

    /// Read interleaved `[x0,y0,z0, ...]` coordinates as a `Float64Array`.
    pub fn read_xyz(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.points.len() * 3);
        for p in &self.points {
            out.push(p.x);
            out.push(p.y);
            out.push(p.z);
        }
        out
    }

    /// Read per-point intensity as a `Uint16Array`.
    pub fn read_intensity(&self) -> Vec<u16> {
        self.points.iter().map(|p| p.intensity).collect()
    }

    /// Read per-point ASPRS classification codes as a `Uint8Array`.
    pub fn read_classification(&self) -> Vec<u8> {
        self.points.iter().map(|p| p.classification).collect()
    }

    /// Read interleaved 16-bit RGB channels `[r0,g0,b0, ...]` as a `Uint16Array`
    /// (length `3 * count`). Points without color emit `[0, 0, 0]`.
    pub fn read_rgb(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.points.len() * 3);
        for p in &self.points {
            if let Some(c) = p.color {
                out.push(c.red);
                out.push(c.green);
                out.push(c.blue);
            } else {
                out.extend_from_slice(&[0, 0, 0]);
            }
        }
        out
    }

    /// Read interleaved `[return_number, number_of_returns, ...]` pairs as a
    /// `Uint8Array` (length `2 * count`).
    pub fn read_returns(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.points.len() * 2);
        for p in &self.points {
            out.push(p.return_number);
            out.push(p.number_of_returns);
        }
        out
    }

    /// Read per-point GPS timestamps as a `Float64Array` (`NaN` when absent).
    pub fn read_gps_time(&self) -> Vec<f64> {
        self.points
            .iter()
            .map(|p| p.gps_time.map(|g| g.0).unwrap_or(f64::NAN))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wblidar::las::header::PointDataFormat;
    use wblidar::las::writer::{LasWriter, WriterConfig};
    use wblidar::point::{GpsTime, Rgb16};
    use wblidar::PointWriter;

    #[test]
    fn lidar_reader_decodes_once_and_exposes_all_attributes() {
        let cfg = WriterConfig {
            point_data_format: PointDataFormat::Pdrf3,
            x_scale: 0.01,
            y_scale: 0.01,
            z_scale: 0.01,
            ..WriterConfig::default()
        };
        let mut buf = Cursor::new(Vec::new());
        let mut writer = LasWriter::new(&mut buf, cfg).unwrap();
        let p1 = PointRecord {
            x: 10.0,
            y: 20.0,
            z: 30.0,
            intensity: 500,
            classification: 2,
            return_number: 1,
            number_of_returns: 2,
            gps_time: Some(GpsTime(12345.5)),
            color: Some(Rgb16 { red: 1000, green: 2000, blue: 3000 }),
            ..Default::default()
        };
        writer.write_point(&p1).unwrap();

        let p2 = PointRecord {
            x: 11.0,
            y: 21.0,
            z: 31.0,
            intensity: 700,
            classification: 5,
            return_number: 2,
            number_of_returns: 2,
            gps_time: Some(GpsTime(12346.25)),
            color: Some(Rgb16 { red: 4000, green: 5000, blue: 6000 }),
            ..Default::default()
        };
        writer.write_point(&p2).unwrap();
        writer.finish().unwrap();

        let bytes = buf.into_inner();
        let reader = LidarReader::from_bytes_inner(&bytes, "las").unwrap();
        assert_eq!(reader.count(), 2);
        assert!(reader.has_rgb());
        assert!(reader.has_gps_time());
        assert!(reader.info_json().contains("\"points\":2"));
        assert_eq!(reader.read_intensity(), vec![500, 700]);
        assert_eq!(reader.read_classification(), vec![2, 5]);
        assert_eq!(reader.read_rgb(), vec![1000, 2000, 3000, 4000, 5000, 6000]);
        assert_eq!(reader.read_returns(), vec![1, 2, 2, 2]);
        let gps = reader.read_gps_time();
        assert!((gps[0] - 12345.5).abs() < 1e-6);
        assert!((gps[1] - 12346.25).abs() < 1e-6);
        let xyz = reader.read_xyz();
        assert_eq!(xyz.len(), 6);
        assert!((xyz[0] - 10.0).abs() < 0.02);
        assert!((xyz[5] - 31.0).abs() < 0.02);
    }
}
