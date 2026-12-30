//! Cloud Optimized GeoTIFF (COG) writer.
//!
//! A COG is a regular GeoTIFF that follows a specific layout to enable efficient
//! HTTP range-request based access:
//!
//! ```text
//! ┌─────────────────────────────────────────────┐
//! │  TIFF/BigTIFF header                        │
//! │  Ghost metadata block ("GDAL_STRUCTURAL_METADATA") │
//! │  Overview IFDs  (lowest-res → highest-res)  │
//! │  Full-resolution IFD                        │
//! │  Overview tile data (lowest → highest res)  │
//! │  Full-resolution tile data                  │
//! └─────────────────────────────────────────────┘
//! ```
//!
//! Key properties:
//! - All image data is **tiled** (default 512×512).
//! - Overview (reduced-resolution) levels are embedded.
//! - The full-resolution data comes **last** so range requests can efficiently
//!   stream any tile without reading the entire file.
//! - A "ghost" ASCII metadata block at the start lets clients detect COG layout
//!   without parsing all IFDs.
//!
//! # Example
//! ```rust,ignore
//! use wbraster::formats::geotiff_core::{CogWriter, Compression, GeoTransform};
//!
//! let data: Vec<f32> = vec![0.0; 4096 * 4096];
//! CogWriter::new(4096, 4096, 1)
//!     .compression(Compression::Deflate)
//!     .tile_size(512)
//!     .geo_transform(GeoTransform::north_up(-180.0, 0.0879, 90.0, -0.0879))
//!     .epsg(4326)
//!     .write_f32("output.cog.tif", &data)
//!     .unwrap();
//! ```

#![allow(dead_code)]

use std::io::{Seek, Write};
use std::path::Path;
use std::fs::File;

use super::compression;
use super::error::{GeoTiffError, Result};
use super::geo_keys::{GeoKeyBuilder, GeoKeyDirectory};
use super::ifd::ByteOrder;
use super::tags::{tag, Compression, PhotometricInterpretation, SampleFormat};
use super::types::GeoTransform;
use super::writer::{
    push_ascii, push_doubles, push_long, push_longs,
    push_short, push_shorts, push_shorts_u16, TiffTag,
};

const BO: ByteOrder = ByteOrder::LittleEndian;

// ── Overview resampling ───────────────────────────────────────────────────────

/// Overview resampling algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Resampling {
    /// Nearest-neighbour (fast, good for categorical data).
    #[default]
    Nearest,
    /// 2×2 average (good for continuous data like elevation / imagery).
    Average,
}

// ── CogWriter ────────────────────────────────────────────────────────────────

/// Builder for writing Cloud Optimized GeoTIFF files.
pub struct CogWriter {
    width:           u32,
    height:          u32,
    bands:           u16,
    bits_per_sample: u16,
    sample_format:   SampleFormat,
    compression:     Compression,
    photometric:     PhotometricInterpretation,
    tile_size:       u32,
    geo_transform:   Option<GeoTransform>,
    geo_keys:        Option<GeoKeyDirectory>,
    no_data:         Option<f64>,
    jpeg_quality:    u8,
    predictor:       u16,
    resampling:      Resampling,
    /// Explicit overview levels; `None` = auto-generate power-of-two levels.
    overview_levels: Option<Vec<u32>>,
    bigtiff:         bool,
}

#[allow(missing_docs)]
impl CogWriter {
    /// Create a new COG writer for a `width × height × bands` raster.
    pub fn new(width: u32, height: u32, bands: u16) -> Self {
        Self {
            width, height, bands,
            bits_per_sample: 8,
            sample_format:   SampleFormat::Uint,
            compression:     Compression::Deflate,
            photometric:     PhotometricInterpretation::MinIsBlack,
            tile_size:       512,
            geo_transform:   None,
            geo_keys:        None,
            no_data:         None,
            jpeg_quality:    85,
            predictor:       compression::PREDICTOR_NONE,
            resampling:      Resampling::Average,
            overview_levels: None,
            bigtiff:         false,
        }
    }

    // ── Builder setters ───────────────────────────────────────────────────────

    pub fn compression(mut self, c: Compression) -> Self { self.compression = c; self }
    pub fn sample_format(mut self, sf: SampleFormat) -> Self { self.sample_format = sf; self }
    pub fn bits_per_sample(mut self, bps: u16) -> Self { self.bits_per_sample = bps; self }
    pub fn photometric(mut self, p: PhotometricInterpretation) -> Self { self.photometric = p; self }
    pub fn tile_size(mut self, sz: u32) -> Self { self.tile_size = sz; self }
    pub fn geo_transform(mut self, gt: GeoTransform) -> Self { self.geo_transform = Some(gt); self }
    pub fn geo_key_directory(mut self, gkd: GeoKeyDirectory) -> Self { self.geo_keys = Some(gkd); self }
    pub fn no_data(mut self, v: f64) -> Self { self.no_data = Some(v); self }
    /// Set JPEG quality in range 1..=100 (used when `Compression::Jpeg` is selected).
    pub fn jpeg_quality(mut self, quality: u8) -> Self {
        self.jpeg_quality = quality.clamp(1, 100);
        self
    }
    /// Set TIFF predictor (1 = none, 2 = horizontal differencing, 3 = floating point).
    pub fn predictor(mut self, predictor: u16) -> Self {
        self.predictor = predictor;
        self
    }
    /// Set the overview resampling method used when generating reduced-resolution levels.
    pub fn resampling(mut self, r: Resampling) -> Self { self.resampling = r; self }
    /// Enable or disable BigTIFF output (8-byte offsets).
    pub fn bigtiff(mut self, b: bool) -> Self { self.bigtiff = b; self }
    /// Override the automatically-derived overview levels.
    pub fn overview_levels(mut self, levels: Vec<u32>) -> Self { self.overview_levels = Some(levels); self }

    /// Convenience: set EPSG code.
    pub fn epsg(mut self, epsg: u16) -> Self {
        let gkd = if epsg / 1000 == 4 {
            GeoKeyBuilder::new().geographic_epsg(epsg).build()
        } else {
            GeoKeyBuilder::new().projected_epsg(epsg).build()
        };
        self.geo_keys = Some(gkd);
        self
    }

    // ── Typed write entry points ──────────────────────────────────────────────

    /// Write `u8` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_u8<P: AsRef<Path>>(mut self, path: P, data: &[u8]) -> Result<()> {
        self.bits_per_sample = 8; self.sample_format = SampleFormat::Uint;
        let bytes = data.to_vec();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `i8` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_i8<P: AsRef<Path>>(mut self, path: P, data: &[i8]) -> Result<()> {
        self.bits_per_sample = 8; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().map(|v| *v as u8).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `u16` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_u16<P: AsRef<Path>>(mut self, path: P, data: &[u16]) -> Result<()> {
        self.bits_per_sample = 16; self.sample_format = SampleFormat::Uint;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `i16` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_i16<P: AsRef<Path>>(mut self, path: P, data: &[i16]) -> Result<()> {
        self.bits_per_sample = 16; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `u32` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_u32<P: AsRef<Path>>(mut self, path: P, data: &[u32]) -> Result<()> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::Uint;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `u64` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_u64<P: AsRef<Path>>(mut self, path: P, data: &[u64]) -> Result<()> {
        self.bits_per_sample = 64; self.sample_format = SampleFormat::Uint;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `i32` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_i32<P: AsRef<Path>>(mut self, path: P, data: &[i32]) -> Result<()> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `i64` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_i64<P: AsRef<Path>>(mut self, path: P, data: &[i64]) -> Result<()> {
        self.bits_per_sample = 64; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `f32` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_f32<P: AsRef<Path>>(mut self, path: P, data: &[f32]) -> Result<()> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::IeeeFloat;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    /// Write `f64` raster data as a Cloud Optimized GeoTIFF.
    pub fn write_f64<P: AsRef<Path>>(mut self, path: P, data: &[f64]) -> Result<()> {
        self.bits_per_sample = 64; self.sample_format = SampleFormat::IeeeFloat;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut f = File::create(path).map_err(GeoTiffError::Io)?;
        self.write_cog(&mut f, bytes)
    }

    // ── In-memory COG writers (return the encoded bytes) ───────────────────────
    // These mirror the path-based writers but serialise to a `Vec<u8>` instead
    // of a file, which is what browser/WASM hosts need (no filesystem).

    /// Encode `u8` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_u8_to_vec(mut self, data: &[u8]) -> Result<Vec<u8>> {
        self.bits_per_sample = 8; self.sample_format = SampleFormat::Uint;
        self.encode_to_vec(data.to_vec())
    }

    /// Encode `i8` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_i8_to_vec(mut self, data: &[i8]) -> Result<Vec<u8>> {
        self.bits_per_sample = 8; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `u16` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_u16_to_vec(mut self, data: &[u16]) -> Result<Vec<u8>> {
        self.bits_per_sample = 16; self.sample_format = SampleFormat::Uint;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `i16` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_i16_to_vec(mut self, data: &[i16]) -> Result<Vec<u8>> {
        self.bits_per_sample = 16; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `u32` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_u32_to_vec(mut self, data: &[u32]) -> Result<Vec<u8>> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::Uint;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `i32` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_i32_to_vec(mut self, data: &[i32]) -> Result<Vec<u8>> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::Int;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `f32` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_f32_to_vec(mut self, data: &[f32]) -> Result<Vec<u8>> {
        self.bits_per_sample = 32; self.sample_format = SampleFormat::IeeeFloat;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    /// Encode `f64` raster data as a Cloud Optimized GeoTIFF, returned as bytes.
    pub fn write_f64_to_vec(mut self, data: &[f64]) -> Result<Vec<u8>> {
        self.bits_per_sample = 64; self.sample_format = SampleFormat::IeeeFloat;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.encode_to_vec(bytes)
    }

    fn encode_to_vec(&self, pixel_bytes: Vec<u8>) -> Result<Vec<u8>> {
        let mut cur = std::io::Cursor::new(Vec::new());
        self.write_cog(&mut cur, pixel_bytes)?;
        Ok(cur.into_inner())
    }

    // ── Core COG writer ───────────────────────────────────────────────────────

    fn write_cog<W: Write + Seek>(&self, w: &mut W, pixel_bytes: Vec<u8>) -> Result<()> {
        if self.width == 0 || self.height == 0 || self.bands == 0 {
            return Err(GeoTiffError::InvalidDimensions {
                width: self.width,
                height: self.height,
                bands: self.bands,
            });
        }
        if self.tile_size == 0 {
            return Err(GeoTiffError::CorruptData {
                location: "cog".into(),
                message: "tile_size must be > 0".into(),
            });
        }
        let bps_b = (self.bits_per_sample as usize).div_ceil(8);
        let spp   = self.bands as usize;
        let ts    = self.tile_size as usize;
        let expected_bytes = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|v| v.checked_mul(spp))
            .and_then(|v| v.checked_mul(bps_b))
            .ok_or_else(|| GeoTiffError::CorruptData {
                location: "cog".into(),
                message: "image byte size overflow".into(),
            })?;
        if pixel_bytes.len() != expected_bytes {
            return Err(GeoTiffError::CorruptData {
                location: "cog".into(),
                message: format!(
                    "pixel buffer length {} != expected {} bytes",
                    pixel_bytes.len(),
                    expected_bytes
                ),
            });
        }

        self.validate_compression_settings(spp)?;

        // ── 1. Generate overview pixel data ───────────────────────────────────
        // Each factor in `levels` is relative to the full-resolution dimensions
        // (e.g. [2, 4, 8] yields W/2, W/4, W/8), not cumulative against the
        // previous overview. When a level is an exact multiple of the previous
        // factor we pyramid from the previous overview; otherwise we resample
        // from full resolution.
        let levels = self.compute_overview_levels();
        let mut overview_pixels: Vec<(u32, u32, u32, Vec<u8>)> = Vec::with_capacity(levels.len());

        let mut prev_factor: Option<u32> = None;
        for &factor in &levels {
            if factor < 2 {
                return Err(GeoTiffError::CorruptData {
                    location: "cog".into(),
                    message: format!("overview factor must be >= 2, got {factor}"),
                });
            }
            if let Some(prev) = prev_factor {
                if factor <= prev {
                    return Err(GeoTiffError::CorruptData {
                        location: "cog".into(),
                        message: format!(
                            "overview factors must be strictly ascending, got {factor} after {prev}"
                        ),
                    });
                }
            }
            prev_factor = Some(factor);
            let ov_w = self.width.div_ceil(factor);
            let ov_h = self.height.div_ceil(factor);
            let (src_bytes, src_w, src_h, step_factor) = match overview_pixels.last() {
                Some(&(pf, pw, ph, ref pbytes))
                    if factor > pf && factor.is_multiple_of(pf) && pw >= ov_w && ph >= ov_h =>
                {
                    (pbytes.as_slice(), pw, ph, factor / pf)
                }
                _ => (pixel_bytes.as_slice(), self.width, self.height, factor),
            };
            let resampled = self.resample_overview(
                src_bytes, src_w, src_h, spp, bps_b, ov_w, ov_h, step_factor,
            )?;
            overview_pixels.push((factor, ov_w, ov_h, resampled));
        }

        // ── 2. Encode tiles for each level ────────────────────────────────────
        // Write full-resolution first (IFD0), then overviews.
        let mut encoded_levels: Vec<EncodedLevel> = Vec::new();

        // Full resolution (first)
        let full_tiles = self.encode_tile_set(&pixel_bytes, self.width, self.height, spp, bps_b, ts)?;
        encoded_levels.push(EncodedLevel {
            width: self.width, height: self.height, tiles: full_tiles, is_overview: false,
        });

        // Overviews (lowest-res -> highest-res)
        for (_, ov_w, ov_h, ov_bytes) in overview_pixels.iter().rev() {
            let tiles = self.encode_tile_set(ov_bytes, *ov_w, *ov_h, spp, bps_b, ts)?;
            encoded_levels.push(EncodedLevel { width: *ov_w, height: *ov_h, tiles, is_overview: true });
        }

        // ── 3. Serialise to a temporary buffer so we know all offsets ─────────
        let geo_keys_enc = self.geo_keys.as_ref().map(|gk| gk.encode());
        let mut buf: Vec<u8> = Vec::new();
        self.serialise_cog(&mut buf, &encoded_levels, &geo_keys_enc, spp)?;

        // ── 4. Write to output ────────────────────────────────────────────────
        w.write_all(&buf).map_err(GeoTiffError::Io)?;
        w.flush().map_err(GeoTiffError::Io)
    }

    fn serialise_cog(
        &self,
        buf: &mut Vec<u8>,
        levels: &[EncodedLevel],
        geo_keys_enc: &Option<(Vec<u16>, Vec<f64>, String)>,
        spp: usize,
    ) -> Result<()> {
        // ── Ghost metadata block ──────────────────────────────────────────────
        // GDAL-compatible structural metadata at byte 0 offset 16 (after header).
        // Classic TIFF header = 8 bytes; we place ghost block right after.
        // We need to write the header first (placeholder), then ghost, then IFDs.

        let ghost = self.ghost_metadata_block(levels);

        // ── Compute full file layout ──────────────────────────────────────────
        let header_size: u64 = if self.bigtiff { 16 } else { 8 };
        let ghost_size   = ghost.len() as u64;

        // Build IFD list: full-res first (IFD0), then overviews
        let num_ifds = levels.len();

        // Each IFD is variable size; we need a pass to compute it.
        // We build all IFDs as byte blobs and compute offsets.

        let bps = self.bits_per_sample;

        // Phase 1: build IFD blobs without tile data offsets
        let mut ifd_blobs: Vec<Vec<u8>> = Vec::with_capacity(num_ifds);
        for level in levels.iter() {
            let blob = self.build_ifd_blob(
                level, bps, spp, geo_keys_enc,
                !level.is_overview,       // only full-res gets geo tags
                level.is_overview,
                0, // tile offsets placeholder
                0, // next IFD placeholder
                0,
            )?;
            ifd_blobs.push(blob);
        }

        // Phase 2: compute offsets
        let mut cursor = header_size + ghost_size;
        let mut ifd_offsets: Vec<u64> = Vec::with_capacity(num_ifds);
        for blob in &ifd_blobs {
            ifd_offsets.push(cursor);
            cursor += blob.len() as u64;
            if cursor % 2 != 0 { cursor += 1; }
        }

        // Tile data section: per the COG specification, coarsest overview tile
        // payloads come first (levels[1..]) and full-resolution tile payloads
        // (levels[0]) come last so HTTP range requests can fetch overviews at
        // the start of the data region.
        let payload_order: Vec<usize> = (1..num_ifds).chain(std::iter::once(0)).collect();
        let mut tile_start_offsets: Vec<Vec<u64>> = vec![Vec::new(); num_ifds];
        for &lvl_idx in &payload_order {
            let level = &levels[lvl_idx];
            let mut offsets = Vec::with_capacity(level.tiles.len());
            for tile in &level.tiles {
                offsets.push(cursor);
                cursor += tile.len() as u64;
            }
            tile_start_offsets[lvl_idx] = offsets;
        }

        // Phase 3: re-build IFD blobs with real offsets
        ifd_blobs.clear();
        for (i, level) in levels.iter().enumerate() {
            let is_last_ifd = i == num_ifds - 1;
            let next_ifd = if is_last_ifd { 0 } else { ifd_offsets[i + 1] };
            let blob = self.build_ifd_blob_full(
                level, bps, spp, geo_keys_enc,
                !level.is_overview,
                level.is_overview,
                &tile_start_offsets[i],
                next_ifd,
                self.bigtiff,
                ifd_offsets[i],
            )?;
            ifd_blobs.push(blob);
        }

        // ── Write header ──────────────────────────────────────────────────────
        if self.bigtiff {
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&BO.u16_bytes(43));
            buf.extend_from_slice(&BO.u16_bytes(8));
            buf.extend_from_slice(&BO.u16_bytes(0));
            buf.extend_from_slice(&BO.u64_bytes(header_size + ghost_size));
        } else {
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&BO.u16_bytes(42));
            buf.extend_from_slice(&BO.u32_bytes((header_size + ghost_size) as u32));
        }

        // ── Write ghost block ─────────────────────────────────────────────────
        buf.extend_from_slice(&ghost);

        // ── Write IFD blobs ───────────────────────────────────────────────────
        for blob in &ifd_blobs {
            buf.extend_from_slice(blob);
            if buf.len() % 2 != 0 { buf.push(0); }
        }

        // ── Write tile data (overviews coarsest->finest, then full-res last) ──
        for &lvl_idx in &payload_order {
            for tile in &levels[lvl_idx].tiles {
                buf.extend_from_slice(tile);
            }
        }

        Ok(())
    }

    // ── Ghost metadata block ──────────────────────────────────────────────────

    fn ghost_metadata_block(&self, levels: &[EncodedLevel]) -> Vec<u8> {
        // GDAL writes a raw ASCII block that looks like:
        //   GDAL_STRUCTURAL_METADATA_SIZE=NNNNNN bytes\n
        //   LAYOUT=COG\n
        //   OVERVIEW_LEVELS=N\n
        //   COMPRESSION=name\n
        //   TILE_SIZE=NNN\n
        // The size field refers to the total length of this block and is
        // padded so the IFD starts on a word boundary.

        let num_overviews = levels.iter().filter(|l| l.is_overview).count();
        let codec_name = self.compression.name().to_uppercase();

        let inner = format!(
            "LAYOUT=COG\nOVERVIEW_COUNT={}\nCOMPRESSION={}\nTILE_SIZE={}\n",
            num_overviews,
            codec_name,
            self.tile_size,
        );
        // Header line includes total size (header line itself + inner)
        let size_field_placeholder = inner.len() + 40; // rough size for the header line
        let header_line = format!("GDAL_STRUCTURAL_METADATA_SIZE={:06} bytes\n", size_field_placeholder);
        let total = header_line.len() + inner.len();
        // Re-do with accurate size
        let header_line = format!("GDAL_STRUCTURAL_METADATA_SIZE={:06} bytes\n", total);

        let mut block = header_line.into_bytes();
        block.extend_from_slice(inner.as_bytes());
        // Pad to even length
        if block.len() % 2 != 0 { block.push(0); }
        block
    }

    // ── IFD blob builder (full, with real offsets) ────────────────────────────

    fn build_ifd_blob(
        &self,
        level: &EncodedLevel,
        bps: u16,
        spp: usize,
        geo_keys_enc: &Option<(Vec<u16>, Vec<f64>, String)>,
        include_geo: bool,
        is_overview: bool,
        _placeholder_tile_offset: u64,
        _next_ifd: u64,
        ifd_base_offset: u64,
    ) -> Result<Vec<u8>> {
        // Minimal blob for sizing — real one built by build_ifd_blob_full
        self.build_ifd_blob_full(
            level, bps, spp, geo_keys_enc, include_geo, is_overview,
            &vec![0u64; level.tiles.len()], 0, self.bigtiff, ifd_base_offset,
        )
    }

    fn build_ifd_blob_full(
        &self,
        level: &EncodedLevel,
        bps: u16,
        spp: usize,
        geo_keys_enc: &Option<(Vec<u16>, Vec<f64>, String)>,
        include_geo: bool,
        is_overview: bool,
        tile_offsets: &[u64],
        next_ifd_offset: u64,
        bigtiff: bool,
        ifd_base_offset: u64,
    ) -> Result<Vec<u8>> {
        let mut tags: Vec<TiffTag> = Vec::new();
        let ts = self.tile_size;
        let tile_bc_u32: Vec<u32> = level.tiles.iter().map(|t| t.len() as u32).collect();

        if is_overview {
            push_long(&mut tags, tag::NewSubFileType, 1); // reduced-resolution
        }

        push_long(&mut tags, tag::ImageWidth,  level.width);
        push_long(&mut tags, tag::ImageLength, level.height);
        push_shorts(&mut tags, tag::BitsPerSample, &vec![bps; spp]);
        push_short(&mut tags, tag::Compression, self.compression.tag_value() as u32);
        push_short(
            &mut tags,
            tag::PhotometricInterpretation,
            self.effective_photometric(spp).tag_value() as u32,
        );
        if (self.compression == Compression::WebP || self.compression == Compression::JpegXl) && spp == 4 {
            push_short(&mut tags, tag::ExtraSamples, 2);
        }
        push_short(&mut tags, tag::SamplesPerPixel, spp as u32);
        push_long(&mut tags, tag::TileWidth,  ts);
        push_long(&mut tags, tag::TileLength, ts);

        // TileOffsets (LONG8 for bigtiff, LONG for classic)
        if bigtiff {
            let bytes: Vec<u8> = tile_offsets.iter().flat_map(|&v| BO.u64_bytes(v)).collect();
            tags.push(TiffTag { code: tag::TileOffsets, data_type: 16, count: tile_offsets.len() as u32, extra_data: bytes, extra_offset64: 0 });
            let bc_bytes: Vec<u8> = level.tiles.iter().flat_map(|t| BO.u64_bytes(t.len() as u64)).collect();
            tags.push(TiffTag { code: tag::TileByteCounts, data_type: 16, count: level.tiles.len() as u32, extra_data: bc_bytes, extra_offset64: 0 });
        } else {
            let longs: Vec<u32> = tile_offsets
                .iter()
                .map(|&v| {
                    u32::try_from(v).map_err(|_| GeoTiffError::CorruptData {
                        location: "cog".into(),
                        message: format!("tile offset {v} exceeds classic TIFF 4 GiB limit; enable BigTIFF"),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            push_longs(&mut tags, tag::TileOffsets, &longs);
            push_longs(&mut tags, tag::TileByteCounts, &tile_bc_u32);
        }
        push_short(&mut tags, tag::PlanarConfiguration, 1);
        if self.predictor > compression::PREDICTOR_NONE {
            push_short(&mut tags, tag::Predictor, self.predictor as u32);
        }
        // One SampleFormat value per sample, like BitsPerSample: readers such
        // as geotiff.js index it by sample and fail on band 2+ of a short array.
        push_shorts(&mut tags, tag::SampleFormat, &vec![self.sample_format.tag_value(); spp]);

        if include_geo {
            if let Some(gt) = &self.geo_transform {
                push_doubles(&mut tags, tag::ModelPixelScaleTag, &gt.to_pixel_scale());
                push_doubles(&mut tags, tag::ModelTiepointTag,   &gt.to_tiepoint());
            }
            if let Some((dir, dbl, asc)) = geo_keys_enc {
                push_shorts_u16(&mut tags, tag::GeoKeyDirectoryTag, dir);
                if !dbl.is_empty() { push_doubles(&mut tags, tag::GeoDoubleParamsTag, dbl); }
                if !asc.is_empty() { push_ascii(&mut tags, tag::GeoAsciiParamsTag, asc); }
            }
            if let Some(nd) = self.no_data {
                push_ascii(&mut tags, tag::GdalNodata, &format!("{}", nd));
            }
        }

        tags.sort_by_key(|t| t.code);

        // Serialise IFD into a byte blob
        let mut blob: Vec<u8> = Vec::new();

        if bigtiff {
            blob.extend_from_slice(&BO.u64_bytes(tags.len() as u64));
        } else {
            blob.extend_from_slice(&BO.u16_bytes(tags.len() as u16));
        }

        // First pass: compute extra-data offsets relative to blob start
        let header_len = if bigtiff { 8u64 } else { 2u64 };
        let entry_len  = if bigtiff { 20u64 } else { 12u64 };
        let footer_len = if bigtiff { 8u64 } else { 4u64 };
        let inline_max = if bigtiff { 8usize } else { 4usize };

        let ifd_header_bytes = header_len + tags.len() as u64 * entry_len + footer_len;
        let mut extra_cur: u64 = ifd_header_bytes;

        let mut extra_offsets: Vec<u64> = Vec::with_capacity(tags.len());
        for t in &tags {
            if t.extra_data.len() > inline_max {
                extra_offsets.push(extra_cur + ifd_base_offset);
                extra_cur += t.extra_data.len() as u64;
                if extra_cur % 2 != 0 { extra_cur += 1; }
            } else {
                extra_offsets.push(0);
            }
        }

        // Write IFD entries
        // For COG: tile offsets must be absolute file offsets, which the caller
        // already placed in extra_data.  But the extra_offset in TiffTag is
        // relative to blob-start here; we pass the file offset directly in
        // extra_data for TileOffsets so it will be written inline if it fits,
        // or we trust the caller set it correctly.

        for (t, &ex_off) in tags.iter().zip(extra_offsets.iter()) {
            if bigtiff {
                blob.extend_from_slice(&BO.u16_bytes(t.code));
                blob.extend_from_slice(&BO.u16_bytes(t.data_type));
                blob.extend_from_slice(&BO.u64_bytes(t.count as u64));
                if t.extra_data.len() <= 8 {
                    let mut b = [0u8; 8];
                    b[..t.extra_data.len()].copy_from_slice(&t.extra_data);
                    blob.extend_from_slice(&b);
                } else {
                    blob.extend_from_slice(&BO.u64_bytes(ex_off));
                }
            } else {
                blob.extend_from_slice(&BO.u16_bytes(t.code));
                blob.extend_from_slice(&BO.u16_bytes(t.data_type));
                blob.extend_from_slice(&BO.u32_bytes(t.count));
                if t.extra_data.len() <= 4 {
                    let mut b = [0u8; 4];
                    b[..t.extra_data.len()].copy_from_slice(&t.extra_data);
                    blob.extend_from_slice(&b);
                } else {
                    let ex_u32 = u32::try_from(ex_off).map_err(|_| GeoTiffError::CorruptData {
                        location: "cog".into(),
                        message: format!("tag data offset {ex_off} exceeds classic TIFF 4 GiB limit; enable BigTIFF"),
                    })?;
                    blob.extend_from_slice(&BO.u32_bytes(ex_u32));
                }
            }
        }

        // Next IFD offset
        if bigtiff {
            blob.extend_from_slice(&BO.u64_bytes(next_ifd_offset));
        } else {
            let next_u32 = u32::try_from(next_ifd_offset).map_err(|_| GeoTiffError::CorruptData {
                location: "cog".into(),
                message: format!("next IFD offset {next_ifd_offset} exceeds classic TIFF 4 GiB limit; enable BigTIFF"),
            })?;
            blob.extend_from_slice(&BO.u32_bytes(next_u32));
        }

        // Extra data
        for (t, &_ex_off) in tags.iter().zip(extra_offsets.iter()) {
            if t.extra_data.len() > inline_max {
                blob.extend_from_slice(&t.extra_data);
                if t.extra_data.len() % 2 != 0 { blob.push(0); }
            }
        }

        Ok(blob)
    }

    // ── Tile encoder ──────────────────────────────────────────────────────────

    fn encode_tile_set(
        &self,
        pixel_bytes: &[u8],
        width: u32,
        height: u32,
        spp: usize,
        bps_b: usize,
        ts: usize,
    ) -> Result<Vec<Vec<u8>>> {
        let w = width as usize;
        let h = height as usize;
        let tiles_x = (w + ts - 1) / ts;
        let tiles_y = (h + ts - 1) / ts;
        let tile_raw = ts * ts * spp * bps_b;

        let mut out = Vec::with_capacity(tiles_x * tiles_y);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let img_x0 = tx * ts;
                let img_y0 = ty * ts;
                let copy_w = ts.min(w.saturating_sub(img_x0));
                let copy_h = ts.min(h.saturating_sub(img_y0));

                let mut tile = vec![0u8; tile_raw];
                for row in 0..copy_h {
                    let src_off = ((img_y0 + row) * w + img_x0) * spp * bps_b;
                    let dst_off = row * ts * spp * bps_b;
                    let len = copy_w * spp * bps_b;
                    if src_off + len <= pixel_bytes.len() {
                        tile[dst_off..dst_off + len]
                            .copy_from_slice(&pixel_bytes[src_off..src_off + len]);
                    }
                }
                if self.predictor > compression::PREDICTOR_NONE {
                    compression::apply_predictor(
                        &mut tile,
                        self.predictor,
                        ts,
                        ts,
                        spp,
                        bps_b,
                        BO,
                    )?;
                }
                out.push(self.compress_chunk(&tile, ts as u32, ts as u32, spp)?);
            }
        }
        Ok(out)
    }

    fn validate_compression_settings(&self, spp: usize) -> Result<()> {
        if self.compression == Compression::Jpeg {
            if self.sample_format != SampleFormat::Uint || self.bits_per_sample != 8 {
                return Err(GeoTiffError::UnsupportedSampleFormat {
                    bits_per_sample: self.bits_per_sample,
                    sample_format: self.sample_format.tag_value(),
                });
            }
            if spp != 1 && spp != 3 {
                return Err(GeoTiffError::UnsupportedTagValue {
                    tag: "SamplesPerPixel",
                    value: spp as u64,
                });
            }
        }
        if self.compression == Compression::WebP {
            if self.sample_format != SampleFormat::Uint || self.bits_per_sample != 8 {
                return Err(GeoTiffError::UnsupportedSampleFormat {
                    bits_per_sample: self.bits_per_sample,
                    sample_format: self.sample_format.tag_value(),
                });
            }
            if spp != 3 && spp != 4 {
                return Err(GeoTiffError::UnsupportedTagValue {
                    tag: "SamplesPerPixel",
                    value: spp as u64,
                });
            }
        }
        if self.compression == Compression::JpegXl {
            if self.sample_format != SampleFormat::Uint || self.bits_per_sample != 8 {
                return Err(GeoTiffError::UnsupportedSampleFormat {
                    bits_per_sample: self.bits_per_sample,
                    sample_format: self.sample_format.tag_value(),
                });
            }
            if spp != 1 && spp != 3 && spp != 4 {
                return Err(GeoTiffError::UnsupportedTagValue {
                    tag: "SamplesPerPixel",
                    value: spp as u64,
                });
            }
        }
        if self.predictor > compression::PREDICTOR_NONE {
            if matches!(
                self.compression,
                Compression::Jpeg | Compression::WebP | Compression::JpegXl
            ) {
                return Err(GeoTiffError::CompressionError {
                    codec: "Predictor",
                    message: format!(
                        "TIFF predictor {} cannot be combined with lossy pixel codec {:?}",
                        self.predictor, self.compression
                    ),
                });
            }
            match self.predictor {
                compression::PREDICTOR_HORIZONTAL => {
                    if !matches!(self.bits_per_sample, 8 | 16 | 32 | 64) {
                        return Err(GeoTiffError::UnsupportedSampleFormat {
                            bits_per_sample: self.bits_per_sample,
                            sample_format: self.sample_format.tag_value(),
                        });
                    }
                }
                compression::PREDICTOR_FLOATING_POINT => {
                    if self.sample_format != SampleFormat::IeeeFloat
                        || !matches!(self.bits_per_sample, 16 | 32 | 64)
                    {
                        return Err(GeoTiffError::UnsupportedSampleFormat {
                            bits_per_sample: self.bits_per_sample,
                            sample_format: self.sample_format.tag_value(),
                        });
                    }
                }
                other => {
                    return Err(GeoTiffError::UnsupportedTagValue {
                        tag: "Predictor",
                        value: other as u64,
                    });
                }
            }
        }
        Ok(())
    }

    fn compress_chunk(&self, raw: &[u8], chunk_w: u32, chunk_h: u32, spp: usize) -> Result<Vec<u8>> {
        if self.compression == Compression::Jpeg {
            let width = u16::try_from(chunk_w).map_err(|_| GeoTiffError::CompressionError {
                codec: "JPEG",
                message: format!("chunk width {} exceeds JPEG u16 limit", chunk_w),
            })?;
            let height = u16::try_from(chunk_h).map_err(|_| GeoTiffError::CompressionError {
                codec: "JPEG",
                message: format!("chunk height {} exceeds JPEG u16 limit", chunk_h),
            })?;
            compression::compress_jpeg(raw, width, height, spp, self.jpeg_quality)
        } else if self.compression == Compression::WebP {
            compression::compress_webp(raw, chunk_w, chunk_h, spp, self.jpeg_quality as f32)
        } else if self.compression == Compression::JpegXl {
            compression::compress_jpegxl(raw, chunk_w, chunk_h, spp, self.jpeg_quality)
        } else {
            compression::compress(self.compression, raw)
        }
    }

    fn effective_photometric(&self, spp: usize) -> PhotometricInterpretation {
        if self.compression == Compression::Jpeg {
            if spp == 3 {
                return match self.photometric {
                    PhotometricInterpretation::YCbCr => PhotometricInterpretation::YCbCr,
                    _ => PhotometricInterpretation::Rgb,
                };
            }
            if spp == 1 {
                return PhotometricInterpretation::MinIsBlack;
            }
        }
        if self.compression == Compression::WebP {
            return PhotometricInterpretation::Rgb;
        }
        if self.compression == Compression::JpegXl {
            if spp == 1 {
                return PhotometricInterpretation::MinIsBlack;
            }
            return PhotometricInterpretation::Rgb;
        }
        self.photometric
    }

    // ── Overview level computation ────────────────────────────────────────────

    fn compute_overview_levels(&self) -> Vec<u32> {
        if let Some(ref explicit) = self.overview_levels {
            return explicit.clone();
        }
        // Generate power-of-two levels until the overview fits in one tile
        // along both axes (max dimension <= tile_size).
        let max_dim = self.width.max(self.height);
        if max_dim <= self.tile_size {
            return Vec::new();
        }
        let num_levels = ((max_dim as f64) / (self.tile_size as f64)).log2().ceil() as u32;
        (0..num_levels).map(|i| 2u32.pow(i + 1)).collect()
    }

    // ── Overview resampling ───────────────────────────────────────────────────

    fn resample_overview(
        &self,
        src: &[u8],
        src_w: u32,
        src_h: u32,
        spp: usize,
        bps_b: usize,
        dst_w: u32,
        dst_h: u32,
        _factor: u32,
    ) -> Result<Vec<u8>> {
        let sw = src_w as usize;
        let sh = src_h as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let mut out = vec![0u8; dw * dh * spp * bps_b];

        match self.resampling {
            Resampling::Nearest => {
                for dy in 0..dh {
                    for dx in 0..dw {
                        let sx = (dx * sw + sw / 2) / dw;
                        let sy = (dy * sh + sh / 2) / dh;
                        let sx = sx.min(sw - 1);
                        let sy = sy.min(sh - 1);
                        let src_off = (sy * sw + sx) * spp * bps_b;
                        let dst_off = (dy * dw + dx) * spp * bps_b;
                        let len = spp * bps_b;
                        out[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
                    }
                }
            }
            Resampling::Average => {
                // Box average using f64 arithmetic. NoData (and NaN) samples are
                // skipped, as GDAL's AVERAGE overviews do: averaging a -9999
                // sentinel into its valid neighbours would write finite outliers
                // along every NoData edge. A block with no valid sample stays
                // NoData. Samples are matched against the sentinel's encoded
                // bytes, so a float sentinel such as 0.1 matches its f32 form and
                // 64-bit integers compare exactly (no f64 rounding). An integer
                // sentinel the sample type cannot hold (e.g. -9999 for u8) would
                // encode as a clamped valid value, so it filters nothing.
                let is_float = self.sample_format == SampleFormat::IeeeFloat;
                let nodata_bytes = self.no_data.and_then(|nd| {
                    let mut buf = vec![0u8; bps_b];
                    f64_to_bytes(nd, self.sample_format, &mut buf);
                    let representable = is_float || bytes_to_f64(&buf, self.sample_format) == nd;
                    representable.then_some(buf)
                });
                let nodata = nodata_bytes.as_ref().map(|b| bytes_to_f64(b, self.sample_format));
                let is_nodata = |raw: &[u8]| {
                    nodata_bytes.as_deref() == Some(raw)
                        || (is_float && bytes_to_f64(raw, self.sample_format).is_nan())
                };
                for dy in 0..dh {
                    for dx in 0..dw {
                        let x0 = dx * sw / dw;
                        let y0 = dy * sh / dh;
                        let x1 = ((dx + 1) * sw / dw).min(sw);
                        let y1 = ((dy + 1) * sh / dh).min(sh);
                        for band in 0..spp {
                            let mut acc = 0f64;
                            let mut count = 0usize;
                            for sy in y0..y1 {
                                for sx in x0..x1 {
                                    let off = (sy * sw + sx) * spp * bps_b + band * bps_b;
                                    let raw = &src[off..off + bps_b];
                                    if is_nodata(raw) { continue; }
                                    acc += bytes_to_f64(raw, self.sample_format);
                                    count += 1;
                                }
                            }
                            let avg = if count > 0 {
                                acc / count as f64
                            } else {
                                nodata.unwrap_or(f64::NAN)
                            };
                            let dst_off = (dy * dw + dx) * spp * bps_b + band * bps_b;
                            f64_to_bytes(avg, self.sample_format, &mut out[dst_off..dst_off + bps_b]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

// ── EncodedLevel ─────────────────────────────────────────────────────────────

struct EncodedLevel {
    width:       u32,
    height:      u32,
    tiles:       Vec<Vec<u8>>,
    is_overview: bool,
}

// ── Sample byte converters ────────────────────────────────────────────────────

fn bytes_to_f64(bytes: &[u8], fmt: SampleFormat) -> f64 {
    match (fmt, bytes.len()) {
        (SampleFormat::Uint,      1) => bytes[0] as f64,
        (SampleFormat::Uint,      2) => u16::from_le_bytes(bytes.try_into().unwrap_or([0;2])) as f64,
        (SampleFormat::Uint,      4) => u32::from_le_bytes(bytes.try_into().unwrap_or([0;4])) as f64,
        (SampleFormat::Uint,      8) => u64::from_le_bytes(bytes.try_into().unwrap_or([0;8])) as f64,
        (SampleFormat::Int,       1) => bytes[0] as i8 as f64,
        (SampleFormat::Int,       2) => i16::from_le_bytes(bytes.try_into().unwrap_or([0;2])) as f64,
        (SampleFormat::Int,       4) => i32::from_le_bytes(bytes.try_into().unwrap_or([0;4])) as f64,
        (SampleFormat::Int,       8) => i64::from_le_bytes(bytes.try_into().unwrap_or([0;8])) as f64,
        (SampleFormat::IeeeFloat, 4) => f32::from_le_bytes(bytes.try_into().unwrap_or([0;4])) as f64,
        (SampleFormat::IeeeFloat, 8) => f64::from_le_bytes(bytes.try_into().unwrap_or([0;8])),
        _ => 0.0,
    }
}

fn f64_to_bytes(v: f64, fmt: SampleFormat, out: &mut [u8]) {
    match (fmt, out.len()) {
        (SampleFormat::Uint,      1) => out[0] = v.clamp(0.0, 255.0) as u8,
        (SampleFormat::Uint,      2) => out.copy_from_slice(&(v.clamp(0.0, 65535.0) as u16).to_le_bytes()),
        (SampleFormat::Uint,      4) => out.copy_from_slice(&(v.clamp(0.0, u32::MAX as f64) as u32).to_le_bytes()),
        (SampleFormat::Uint,      8) => out.copy_from_slice(&(v.clamp(0.0, u64::MAX as f64) as u64).to_le_bytes()),
        (SampleFormat::Int,       1) => out[0] = v.clamp(-128.0, 127.0) as i8 as u8,
        (SampleFormat::Int,       2) => out.copy_from_slice(&(v.clamp(-32768.0, 32767.0) as i16).to_le_bytes()),
        (SampleFormat::Int,       4) => out.copy_from_slice(&(v.clamp(i32::MIN as f64, i32::MAX as f64) as i32).to_le_bytes()),
        (SampleFormat::Int,       8) => out.copy_from_slice(&(v.clamp(i64::MIN as f64, i64::MAX as f64) as i64).to_le_bytes()),
        (SampleFormat::IeeeFloat, 4) => out.copy_from_slice(&(v as f32).to_le_bytes()),
        (SampleFormat::IeeeFloat, 8) => out.copy_from_slice(&v.to_le_bytes()),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::reader::GeoTiff;
    use super::super::types::GeoTransform;
    use tempfile::NamedTempFile;

    #[test]
    fn cog_readable() {
        let w = 256u32;
        let h = 256u32;
        let data: Vec<f32> = (0..(w * h)).map(|i| i as f32 * 0.01).collect();

        // Use a unique temp file
        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();
        CogWriter::new(w, h, 1)
            .compression(Compression::None)
            .tile_size(64)
            .geo_transform(GeoTransform::north_up(0.0, 1.0, h as f64, -1.0))
            .epsg(4326)
            .write_f32(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert!(tiff.width() > 0);
        assert!(tiff.height() > 0);
        let read_back = tiff.read_band_f32(0).unwrap();
        assert_eq!(read_back.len(), (tiff.width() * tiff.height()) as usize);
    }

    #[test]
    fn cog_writes_one_sample_format_per_band() {
        // TIFF 6.0 sizes SampleFormat by SamplesPerPixel; geotiff.js indexes it
        // by sample, so a single value made band 2+ of a multi-band COG fail.
        let (w, h, bands) = (32u32, 32u32, 3u16);
        let data = vec![7u8; (w * h) as usize * bands as usize];
        let bytes = CogWriter::new(w, h, bands)
            .compression(Compression::None)
            .tile_size(16)
            .write_u8_to_vec(&data)
            .unwrap();
        assert_eq!(&bytes[0..2], b"II", "expected a little-endian classic TIFF");
        let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let ifd = u32_at(4) as usize;
        let entries = u16_at(ifd) as usize;
        let count_of = |code: u16| {
            (0..entries)
                .map(|i| ifd + 2 + i * 12)
                .find(|&e| u16_at(e) == code)
                .map(|e| u32_at(e + 4))
        };
        assert_eq!(count_of(tag::BitsPerSample), Some(bands as u32));
        assert_eq!(count_of(tag::SampleFormat), Some(bands as u32));
    }

    #[test]
    fn overview_levels_computed() {
        let cog = CogWriter::new(4096, 4096, 1).tile_size(512);
        let levels = cog.compute_overview_levels();
        // Should give [2, 4, 8] for a 4096×4096 image with 512 tiles
        assert!(!levels.is_empty());
        assert!(levels.iter().all(|&l| l > 1 && l.is_power_of_two()));
    }

    fn average_overview_f32(src: &[f32], w: u32, h: u32, factor: u32, no_data: Option<f64>) -> Vec<f32> {
        let mut cog = CogWriter::new(w, h, 1).resampling(Resampling::Average);
        if let Some(nd) = no_data { cog = cog.no_data(nd); }
        cog.bits_per_sample = 32;
        cog.sample_format = SampleFormat::IeeeFloat;
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ow, oh) = ((w + factor - 1) / factor, (h + factor - 1) / factor);
        let out = cog.resample_overview(&bytes, w, h, 1, 4, ow, oh, factor).unwrap();
        out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn average_overview_skips_nodata() {
        // One valid pixel in a 4x4 block of -9999 NoData used to average to
        // -9374.06, a finite outlier that wrecked auto stretches (GeoLibre#3255).
        let nd = -9999.0f32;
        let mut src = vec![nd; 16];
        src[5] = 0.5;
        assert_eq!(average_overview_f32(&src, 4, 4, 4, Some(nd as f64)), vec![0.5]);

        // Mixed block: the mean of the valid samples only.
        let src = [0.2f32, nd, 0.4, nd];
        let out = average_overview_f32(&src, 2, 2, 2, Some(nd as f64));
        assert!((out[0] - 0.3).abs() < 1e-6, "got {}", out[0]);

        // An all-NoData block stays NoData.
        assert_eq!(average_overview_f32(&[nd; 4], 2, 2, 2, Some(nd as f64)), vec![nd]);

        // A sentinel that is inexact in f32 still matches its stored form.
        let src = [0.1f32, 0.1, 0.1, 0.9];
        assert_eq!(average_overview_f32(&src, 2, 2, 2, Some(0.1)), vec![0.9]);

        // NaN is skipped even without a declared NoData value.
        let src = [f32::NAN, 1.0, 3.0, f32::NAN];
        assert_eq!(average_overview_f32(&src, 2, 2, 2, None), vec![2.0]);

        // Without NoData, a plain average is unchanged.
        assert_eq!(average_overview_f32(&[1.0, 2.0, 3.0, 6.0], 2, 2, 2, None), vec![3.0]);
    }

    fn average_overview_int(src: &[u8], bps_b: usize, fmt: SampleFormat, no_data: f64) -> Vec<u8> {
        let mut cog = CogWriter::new(2, 2, 1).resampling(Resampling::Average).no_data(no_data);
        cog.bits_per_sample = (bps_b * 8) as u16;
        cog.sample_format = fmt;
        cog.resample_overview(src, 2, 2, 1, bps_b, 1, 1, 2).unwrap()
    }

    #[test]
    fn average_overview_integer_nodata_is_exact() {
        // A sentinel u8 cannot hold (-9999 clamps to 0) must not drop valid zeros.
        assert_eq!(average_overview_int(&[0, 0, 100, 100], 1, SampleFormat::Uint, -9999.0), vec![50]);
        // A representable u8 sentinel is skipped.
        assert_eq!(average_overview_int(&[0, 0, 100, 100], 1, SampleFormat::Uint, 0.0), vec![100]);

        // u64 values past 2^53 compare exactly: 2^53 + 1 is not the 2^53 sentinel.
        let nd = 1u64 << 53;
        // Comparing in f64 would skip both and average to 0; the valid 2^53 + 1
        // must count, giving (2^53 + 1 + 0 + 0) / 3.
        let src: Vec<u8> = [nd, nd + 1, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = average_overview_int(&src, 8, SampleFormat::Uint, nd as f64);
        let mean = u64::from_le_bytes(out.try_into().unwrap());
        assert_eq!(mean, ((nd + 1) as f64 / 3.0) as u64);
        let all_nodata: Vec<u8> = [nd; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            u64::from_le_bytes(average_overview_int(&all_nodata, 8, SampleFormat::Uint, nd as f64).try_into().unwrap()),
            nd
        );
    }

    #[test]
    fn cog_jpeg_u8_readable() {
        let w = 256u32;
        let h = 256u32;
        let data: Vec<u8> = (0..(w * h)).map(|i| ((i * 13) % 256) as u8).collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();

        CogWriter::new(w, h, 1)
            .compression(Compression::Jpeg)
            .jpeg_quality(80)
            .tile_size(128)
            .write_u8(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert_eq!(tiff.compression(), Compression::Jpeg);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), data.len());
    }

    #[test]
    fn cog_webp_u8_readable() {
        let w = 256u32;
        let h = 256u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 17) % 256) as u8;
                [v, v.wrapping_add(19), v.wrapping_add(37)]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();

        CogWriter::new(w, h, 3)
            .compression(Compression::WebP)
            .jpeg_quality(80)
            .tile_size(128)
            .write_u8(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert_eq!(tiff.compression(), Compression::WebP);
        assert_eq!(tiff.band_count(), 3);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
    }

    #[test]
    fn cog_webp_u8_rgba_readable() {
        let w = 128u32;
        let h = 128u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 11) % 256) as u8;
                [v, v.wrapping_add(21), v.wrapping_add(43), 180]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();

        CogWriter::new(w, h, 4)
            .compression(Compression::WebP)
            .jpeg_quality(82)
            .tile_size(128)
            .write_u8(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert_eq!(tiff.compression(), Compression::WebP);
        assert_eq!(tiff.band_count(), 4);
        let read_back = tiff.read_band_u8(3).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
    }

    #[test]
    fn cog_jpegxl_u8_readable() {
        let w = 256u32;
        let h = 256u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 5) % 256) as u8;
                [v, v.wrapping_add(11), v.wrapping_add(23)]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();

        CogWriter::new(w, h, 3)
            .compression(Compression::JpegXl)
            .jpeg_quality(88)
            .tile_size(128)
            .write_u8(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert_eq!(tiff.compression(), Compression::JpegXl);
        assert_eq!(tiff.band_count(), 3);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
    }

    #[test]
    fn cog_jpegxl_u8_rgba_readable() {
        let w = 128u32;
        let h = 128u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 7) % 256) as u8;
                [v, v.wrapping_add(17), v.wrapping_add(29), 200]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_path_buf();

        CogWriter::new(w, h, 4)
            .compression(Compression::JpegXl)
            .jpeg_quality(92)
            .tile_size(128)
            .write_u8(&path, &data)
            .unwrap();

        let tiff = GeoTiff::open(&path).unwrap();
        assert_eq!(tiff.compression(), Compression::JpegXl);
        assert_eq!(tiff.band_count(), 4);
        let read_back = tiff.read_band_u8(3).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
    }

    #[test]
    fn cog_integer_roundtrip_i16_u32_i32() {
        let file_i16 = NamedTempFile::new().unwrap();
        let path_i16 = file_i16.path().to_path_buf();
        let data_i16: Vec<i16> = vec![-32768, -1000, -1, 0, 1, 1000, 32767, 42, -42];
        CogWriter::new(3, 3, 1)
            .compression(Compression::Deflate)
            .tile_size(64)
            .write_i16(&path_i16, &data_i16)
            .unwrap();
        let tiff_i16 = GeoTiff::open(&path_i16).unwrap();
        assert_eq!(tiff_i16.read_band_i16(0).unwrap(), data_i16);

        let file_u32 = NamedTempFile::new().unwrap();
        let path_u32 = file_u32.path().to_path_buf();
        let data_u32: Vec<u32> = vec![0, 1, 255, 65_535, 100_000, 1_000_000, u32::MAX - 1, u32::MAX, 77];
        CogWriter::new(3, 3, 1)
            .compression(Compression::Deflate)
            .tile_size(64)
            .write_u32(&path_u32, &data_u32)
            .unwrap();
        let tiff_u32 = GeoTiff::open(&path_u32).unwrap();
        assert_eq!(tiff_u32.read_band_u32(0).unwrap(), data_u32);

        let file_i32 = NamedTempFile::new().unwrap();
        let path_i32 = file_i32.path().to_path_buf();
        let data_i32: Vec<i32> = vec![i32::MIN, -1_000_000, -32_768, -1, 0, 1, 32_767, 1_000_000, i32::MAX];
        CogWriter::new(3, 3, 1)
            .compression(Compression::Deflate)
            .tile_size(64)
            .write_i32(&path_i32, &data_i32)
            .unwrap();
        let tiff_i32 = GeoTiff::open(&path_i32).unwrap();
        assert_eq!(tiff_i32.read_band_i32(0).unwrap(), data_i32);

        let file_u64 = NamedTempFile::new().unwrap();
        let path_u64 = file_u64.path().to_path_buf();
        let data_u64: Vec<u64> = vec![0, 1, 255, 65_535, 1_000_000, 9_007_199_254_740_991, u64::MAX - 1, u64::MAX, 77];
        CogWriter::new(3, 3, 1)
            .compression(Compression::Deflate)
            .tile_size(64)
            .write_u64(&path_u64, &data_u64)
            .unwrap();
        let tiff_u64 = GeoTiff::open(&path_u64).unwrap();
        assert_eq!(tiff_u64.read_band_u64(0).unwrap(), data_u64);

        let file_i64 = NamedTempFile::new().unwrap();
        let path_i64 = file_i64.path().to_path_buf();
        let data_i64: Vec<i64> = vec![i64::MIN, -1_000_000, -32_768, -1, 0, 1, 32_767, 9_007_199_254_740_991, i64::MAX];
        CogWriter::new(3, 3, 1)
            .compression(Compression::Deflate)
            .tile_size(64)
            .write_i64(&path_i64, &data_i64)
            .unwrap();
        let tiff_i64 = GeoTiff::open(&path_i64).unwrap();
        assert_eq!(tiff_i64.read_band_i64(0).unwrap(), data_i64);
    }

    /// The in-memory integer writers keep their sample type and values, so a
    /// browser host can save 16-bit imagery (e.g. Landsat) without widening it.
    #[test]
    fn integer_to_vec_writers_round_trip() {
        let (w, h) = (300u32, 200u32);
        let n = (w * h) as usize;
        let writer = || CogWriter::new(w, h, 1).tile_size(256);

        let u16s: Vec<u16> = (0..n).map(|i| (i * 7 % 65_536) as u16).collect();
        let tiff = GeoTiff::from_bytes(&writer().write_u16_to_vec(&u16s).unwrap()).unwrap();
        assert_eq!((tiff.sample_format(), tiff.bits_per_sample()), (SampleFormat::Uint, 16));
        assert_eq!(tiff.read_band_u16(0).unwrap(), u16s);

        let i16s: Vec<i16> = (0..n).map(|i| (i as i32 % 60_000 - 30_000) as i16).collect();
        let tiff = GeoTiff::from_bytes(&writer().write_i16_to_vec(&i16s).unwrap()).unwrap();
        assert_eq!((tiff.sample_format(), tiff.bits_per_sample()), (SampleFormat::Int, 16));
        assert_eq!(tiff.read_band_i16(0).unwrap(), i16s);

        let u32s: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(70_001)).collect();
        let tiff = GeoTiff::from_bytes(&writer().write_u32_to_vec(&u32s).unwrap()).unwrap();
        assert_eq!((tiff.sample_format(), tiff.bits_per_sample()), (SampleFormat::Uint, 32));
        assert_eq!(tiff.read_band_u32(0).unwrap(), u32s);

        let i32s: Vec<i32> = (0..n).map(|i| (i as i32).wrapping_mul(-70_001)).collect();
        let tiff = GeoTiff::from_bytes(&writer().write_i32_to_vec(&i32s).unwrap()).unwrap();
        assert_eq!((tiff.sample_format(), tiff.bits_per_sample()), (SampleFormat::Int, 32));
        assert_eq!(tiff.read_band_i32(0).unwrap(), i32s);

        let i8s: Vec<i8> = (0..n).map(|i| (i % 256) as u8 as i8).collect();
        let tiff = GeoTiff::from_bytes(&writer().write_i8_to_vec(&i8s).unwrap()).unwrap();
        assert_eq!((tiff.sample_format(), tiff.bits_per_sample()), (SampleFormat::Int, 8));
        assert_eq!(tiff.read_band_i8(0).unwrap(), i8s);
    }

    #[test]
    fn cog_overview_levels_use_full_resolution_factors_not_cumulative() {
        let (w, h) = (128u32, 128u32);
        let data = vec![42u8; (w * h) as usize];
        let bytes = CogWriter::new(w, h, 1)
            .tile_size(16)
            .overview_levels(vec![2, 4, 8])
            .write_u8_to_vec(&data)
            .unwrap();
        let layout = GeoTiff::parse_cog_layout(&bytes).unwrap();
        let dims: Vec<(u32, u32)> = layout.levels.iter().map(|lv| (lv.width, lv.height)).collect();
        // Level 0 = 128x128; overviews written lowest-res -> highest-res: 16x16, 32x32, 64x64.
        assert_eq!(dims, vec![(128, 128), (16, 16), (32, 32), (64, 64)]);
    }

    #[test]
    fn cog_writer_rejects_invalid_tile_size_factor_and_length() {
        let data = vec![0u8; 64];
        assert!(CogWriter::new(8, 8, 1).tile_size(0).write_u8_to_vec(&data).is_err());
        assert!(CogWriter::new(8, 8, 1).overview_levels(vec![0]).write_u8_to_vec(&data).is_err());
        assert!(CogWriter::new(8, 8, 1).overview_levels(vec![1]).write_u8_to_vec(&data).is_err());
        assert!(CogWriter::new(8, 8, 1).overview_levels(vec![4, 2]).write_u8_to_vec(&data).is_err());
        assert!(CogWriter::new(8, 8, 1).overview_levels(vec![2, 2]).write_u8_to_vec(&data).is_err());
        assert!(CogWriter::new(8, 8, 1).write_u8_to_vec(&[0u8; 10]).is_err());
    }

    #[test]
    fn cog_tile_payloads_place_overviews_before_full_resolution_and_strip_uses_max_dim() {
        // Wide strip 1024x128 with tile_size=256: max_dim=1024 -> 2 overview levels [2, 4].
        let strip_writer = CogWriter::new(1024, 128, 1).tile_size(256);
        assert_eq!(strip_writer.compute_overview_levels(), vec![2, 4]);

        let (w, h) = (128u32, 128u32);
        let data: Vec<f32> = (0..(w * h)).map(|i| i as f32 * 0.25).collect();
        let bytes = CogWriter::new(w, h, 1)
            .compression(Compression::Zstd)
            .predictor(compression::PREDICTOR_FLOATING_POINT)
            .tile_size(32)
            .overview_levels(vec![2, 4])
            .write_f32_to_vec(&data)
            .unwrap();

        let layout = GeoTiff::parse_cog_layout(&bytes).unwrap();
        assert_eq!(layout.levels.len(), 3);
        let full_min_off = *layout.levels[0].tile_offsets.iter().min().unwrap();
        let ov_coarse_max_off = *layout.levels[1].tile_offsets.iter().max().unwrap();
        let ov_fine_max_off = *layout.levels[2].tile_offsets.iter().max().unwrap();
        assert!(
            ov_coarse_max_off < ov_fine_max_off && ov_fine_max_off < full_min_off,
            "COG tile payloads must place coarsest overview first and full-resolution last"
        );

        let rt = GeoTiff::from_bytes(&bytes).unwrap();
        assert_eq!(rt.compression(), Compression::Zstd);
        assert_eq!(rt.read_band_f32(0).unwrap(), data);
    }

    #[test]
    fn cog_and_geotiff_writers_reject_incompatible_predictors() {
        let rgb = vec![128u8; 16 * 16 * 3];
        // Lossy codecs must reject predictors up front rather than corrupting image data.
        assert!(
            CogWriter::new(16, 16, 3)
                .compression(Compression::Jpeg)
                .predictor(compression::PREDICTOR_HORIZONTAL)
                .write_u8_to_vec(&rgb)
                .is_err()
        );
        assert!(
            CogWriter::new(16, 16, 3)
                .compression(Compression::WebP)
                .predictor(compression::PREDICTOR_HORIZONTAL)
                .write_u8_to_vec(&rgb)
                .is_err()
        );
        // Floating-point predictor requires floating-point samples.
        assert!(
            CogWriter::new(16, 16, 1)
                .compression(Compression::Deflate)
                .predictor(compression::PREDICTOR_FLOATING_POINT)
                .write_u8_to_vec(&vec![1u8; 256])
                .is_err()
        );
        assert!(
            crate::GeoTiffWriter::new(16, 16, 1)
                .compression(Compression::Jpeg)
                .predictor(compression::PREDICTOR_HORIZONTAL)
                .write_f32_to_writer(std::io::Cursor::new(Vec::new()), &vec![1.0f32; 256])
                .is_err()
        );
        assert!(
            crate::GeoTiffWriter::new(16, 16, 1)
                .compression(Compression::Deflate)
                .predictor(99)
                .write_f32_to_writer(std::io::Cursor::new(Vec::new()), &vec![1.0f32; 256])
                .is_err()
        );
    }
}
