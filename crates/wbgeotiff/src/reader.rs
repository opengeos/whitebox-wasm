//! High-level GeoTIFF reader.

#![allow(dead_code)]

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use super::compression;
use super::error::{GeoTiffError, Result};
use super::geo_keys::GeoKeyDirectory;
use super::ifd::{ByteOrder, Ifd, IfdValue, TiffReader};
use super::tags::{tag, Compression, PhotometricInterpretation, PlanarConfig, SampleFormat};
use super::types::{BoundingBox, GeoTransform};

// ── ImageLayout ───────────────────────────────────────────────────────────────

/// Whether the image is organised as strips or tiles.
#[derive(Debug, Clone)]
enum ImageLayout {
    Stripped {
        rows_per_strip: u32,
        offsets: Vec<u64>,
        byte_counts: Vec<u64>,
    },
    Tiled {
        tile_width: u32,
        tile_height: u32,
        offsets: Vec<u64>,
        byte_counts: Vec<u64>,
    },
}

// ── ImageInfo ─────────────────────────────────────────────────────────────────

/// Decoded image metadata from the IFD.
#[derive(Debug, Clone)]
struct ImageInfo {
    width: u32,
    height: u32,
    samples_per_pixel: u16,
    bits_per_sample: u16,
    sample_format: SampleFormat,
    compression: Compression,
    /// TIFF `Predictor` tag (317); 1 = none, 2 = horizontal, 3 = floating point.
    predictor: u16,
    /// `JPEGTables` tag (347): tables shared by every JPEG strip/tile, if any.
    jpeg_tables: Option<Vec<u8>>,
    photometric: PhotometricInterpretation,
    planar_config: PlanarConfig,
    no_data: Option<f64>,
    layout: ImageLayout,
}

impl ImageInfo {
    /// Number of bytes per sample.
    fn bytes_per_sample(&self) -> usize {
        (self.bits_per_sample as usize + 7) / 8
    }

    /// Bytes needed for one uncompressed row (all bands, interleaved).
    fn row_bytes(&self) -> usize {
        self.width as usize * self.samples_per_pixel as usize * self.bytes_per_sample()
    }
}

// ── GeoTiff ───────────────────────────────────────────────────────────────────

/// Lightweight header metadata produced by [`GeoTiff::peek_meta`] without
/// loading any pixel data.
#[derive(Debug, Clone)]
pub struct GeoTiffMeta {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Samples per pixel (band count).
    pub bands: u16,
    /// EPSG code, if the GeoTIFF keys identify one.
    pub epsg: Option<u16>,
    /// No-data sentinel value, if declared.
    pub no_data: Option<f64>,
    /// Bits per sample.
    pub bits_per_sample: u16,
    /// Sample format (unsigned / signed / float).
    pub sample_format: SampleFormat,
    /// Compression codec.
    pub compression: Compression,
    /// True for BigTIFF (64-bit offsets).
    pub is_bigtiff: bool,
    /// True if the image is tiled (vs stripped).
    pub tiled: bool,
    /// Affine geo-transform, if the file is georeferenced.
    pub geo_transform: Option<GeoTransform>,
    /// PROJ string for a user-defined projected CRS (no EPSG code), if any.
    pub proj_string: Option<String>,
}

/// A decoded GeoTIFF file, ready for data access.
///
/// # Example
/// ```rust,ignore
/// use wbraster::formats::geotiff_core::GeoTiff;
///
/// let tiff = GeoTiff::open("dem.tif").unwrap();
/// println!("{}x{} pixels, {} bands", tiff.width(), tiff.height(), tiff.band_count());
///
/// let elevation: Vec<f32> = tiff.read_band_f32(0).unwrap();
/// ```
pub struct GeoTiff {
    info: ImageInfo,
    geo_transform: Option<GeoTransform>,
    geo_keys: Option<GeoKeyDirectory>,
    value_transform: Option<ValueTransform>,
    /// True if the source file was BigTIFF (64-bit offsets).
    pub is_bigtiff: bool,
    /// The file's declared byte order ("II" or "MM"). Sample bytes are stored
    /// in it just as the IFD values are, so every read that turns bytes into
    /// numbers has to honor it.
    byte_order: ByteOrder,
    /// The raw bytes of the file, loaded fully into memory for random access.
    data: Vec<u8>,
}

/// Optional linear value transform associated with raster samples.
///
/// This is intended for metadata-defined conversions such as
/// `physical_value = raw_value * scale + offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueTransform {
    /// Multiplicative scale term.
    pub scale: f64,
    /// Additive offset term.
    pub offset: f64,
}

impl GeoTiff {
    // ── Constructors ─────────────────────────────────────────────────────────

    /// Open a GeoTIFF file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path).map_err(GeoTiffError::Io)?;
        Self::from_reader(BufReader::new(file))
    }

    /// Parse a GeoTIFF from an in-memory byte slice.
    ///
    /// Metadata is parsed from a borrowed cursor (no copy); the bytes are then
    /// retained once for random-access tile/strip reads. This holds at most two
    /// copies in memory (the caller's slice plus one owned copy) rather than the
    /// three that routing through `from_reader` would require.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut tiff = TiffReader::new(std::io::Cursor::new(bytes))?;
        let is_bigtiff = tiff.variant.is_bigtiff();
        let byte_order = tiff.byte_order;
        let ifd = tiff.read_ifd(tiff.first_ifd_offset)?;
        let info = Self::parse_image_info(&ifd)?;
        let geo_transform = Self::parse_geo_transform(&ifd);
        let geo_keys = Self::parse_geo_keys(&ifd)?;
        let value_transform = Self::parse_value_transform(&ifd);
        Ok(Self {
            info,
            geo_transform,
            geo_keys,
            value_transform,
            is_bigtiff,
            byte_order,
            data: bytes.to_vec(),
        })
    }

    /// Parse only the header metadata of a GeoTIFF without retaining any pixel
    /// data. Memory use is O(header), so this works on multi-gigabyte rasters
    /// that whole-image reads cannot fit in a 32-bit (4 GiB) address space.
    pub fn peek_meta(bytes: &[u8]) -> Result<GeoTiffMeta> {
        let mut tiff = TiffReader::new(std::io::Cursor::new(bytes))?;
        let is_bigtiff = tiff.variant.is_bigtiff();
        let ifd = tiff.read_ifd(tiff.first_ifd_offset)?;
        let info = Self::parse_image_info(&ifd)?;
        let geo_keys = Self::parse_geo_keys(&ifd)?;
        let tiled = matches!(info.layout, ImageLayout::Tiled { .. });
        Ok(GeoTiffMeta {
            width: info.width,
            height: info.height,
            bands: info.samples_per_pixel,
            epsg: geo_keys.as_ref().and_then(|gk| gk.epsg()),
            no_data: info.no_data,
            bits_per_sample: info.bits_per_sample,
            sample_format: info.sample_format,
            compression: info.compression,
            is_bigtiff,
            tiled,
            geo_transform: Self::parse_geo_transform(&ifd),
            proj_string: geo_keys.as_ref().and_then(|gk| gk.to_proj_string()),
        })
    }

    /// Parse a GeoTIFF from any `Read + Seek` reader.
    pub fn from_reader<R: Read + Seek>(reader: R) -> Result<Self> {
        let mut tiff = TiffReader::new(reader)?;
        let is_bigtiff = tiff.variant.is_bigtiff();
        let byte_order = tiff.byte_order;

        // Load entire file into memory for fast random access during tile/strip reads
        tiff.inner_mut().seek(std::io::SeekFrom::Start(0)).map_err(GeoTiffError::Io)?;
        let mut data = Vec::new();
        tiff.inner_mut().read_to_end(&mut data).map_err(GeoTiffError::Io)?;

        // Parse the first IFD (GeoTIFFs typically only have one)
        let ifd = tiff.read_ifd(tiff.first_ifd_offset)?;

        let info = Self::parse_image_info(&ifd)?;
        let geo_transform = Self::parse_geo_transform(&ifd);
        let geo_keys = Self::parse_geo_keys(&ifd)?;
        let value_transform = Self::parse_value_transform(&ifd);

        Ok(Self { info, geo_transform, geo_keys, value_transform, is_bigtiff, byte_order, data })
    }

    // ── IFD parsing helpers ───────────────────────────────────────────────────

    fn parse_image_info(ifd: &Ifd) -> Result<ImageInfo> {
        let width = ifd.require_u64(tag::ImageWidth, "ImageWidth")? as u32;
        let height = ifd.require_u64(tag::ImageLength, "ImageLength")? as u32;

        let samples_per_pixel = ifd
            .get(tag::SamplesPerPixel)
            .and_then(|e| e.value.as_u64())
            .unwrap_or(1) as u16;

        let bits_per_sample = ifd
            .get(tag::BitsPerSample)
            .and_then(|e| e.value.as_u64())
            .unwrap_or(8) as u16;

        let sample_format = ifd
            .get(tag::SampleFormat)
            .and_then(|e| e.value.as_u64())
            .map(|v| SampleFormat::from_tag(v as u16))
            .unwrap_or_default();

        let compression = ifd
            .get(tag::Compression)
            .and_then(|e| e.value.as_u64())
            .map(|v| Compression::from_tag(v as u16))
            .unwrap_or(Compression::None);

        // Predictor (317): 1 = none (default), 2 = horizontal differencing,
        // 3 = floating point. Reversed after decompression before samples are read.
        let predictor = ifd
            .get(tag::Predictor)
            .and_then(|e| e.value.as_u64())
            .unwrap_or(1) as u16;

        // JPEGTables (347): GDAL and libtiff store the quantization/Huffman
        // tables here once and leave them out of each JPEG strip/tile. Every
        // table JPEG allows fits in 4 KiB; ignore an oversized tag, since it is
        // copied for each chunk.
        const MAX_JPEG_TABLES: usize = 64 * 1024;
        let jpeg_tables = ifd
            .get(tag::JPEGTables)
            .filter(|_| compression == Compression::Jpeg)
            .and_then(|e| e.value.as_bytes())
            .filter(|t| t.len() <= MAX_JPEG_TABLES)
            .map(<[u8]>::to_vec);

        let photometric = ifd
            .get(tag::PhotometricInterpretation)
            .and_then(|e| e.value.as_u64())
            .map(|v| PhotometricInterpretation::from_tag(v as u16))
            .unwrap_or_default();

        let planar_config = ifd
            .get(tag::PlanarConfiguration)
            .and_then(|e| e.value.as_u64())
            .map(|v| PlanarConfig::from_tag(v as u16))
            .unwrap_or_default();

        let no_data = Self::parse_no_data(ifd);

        if width == 0 || height == 0 || samples_per_pixel == 0 {
            return Err(GeoTiffError::InvalidDimensions {
                width,
                height,
                bands: samples_per_pixel,
            });
        }
        if bits_per_sample == 0 {
            return Err(GeoTiffError::UnsupportedSampleFormat {
                bits_per_sample,
                sample_format: sample_format.tag_value(),
            });
        }

        // Determine layout: tiled or stripped
        let layout = if let (Some(tw_entry), Some(th_entry)) = (
            ifd.get(tag::TileWidth),
            ifd.get(tag::TileLength),
        ) {
            let tile_width = tw_entry.value.as_u64().unwrap_or(256) as u32;
            let tile_height = th_entry.value.as_u64().unwrap_or(256) as u32;
            if tile_width == 0 || tile_height == 0 {
                return Err(GeoTiffError::CorruptData {
                    location: "tile_size".into(),
                    message: format!("invalid tile dimensions {tile_width}x{tile_height}"),
                });
            }
            let offsets = ifd.require_u64_vec(tag::TileOffsets, "TileOffsets")?;
            let byte_counts = ifd.require_u64_vec(tag::TileByteCounts, "TileByteCounts")?;
            if offsets.len() != byte_counts.len() {
                return Err(GeoTiffError::CorruptData {
                    location: "tiles".into(),
                    message: format!(
                        "TileOffsets length {} != TileByteCounts length {}",
                        offsets.len(),
                        byte_counts.len()
                    ),
                });
            }
            let tiles_x = width.div_ceil(tile_width) as u64;
            let tiles_y = height.div_ceil(tile_height) as u64;
            let expected_tiles = tiles_x.checked_mul(tiles_y).ok_or_else(|| GeoTiffError::CorruptData {
                location: "tiles".into(),
                message: "tile grid count overflow".into(),
            })?;
            if (offsets.len() as u64) < expected_tiles {
                return Err(GeoTiffError::CorruptData {
                    location: "tiles".into(),
                    message: format!(
                        "TileOffsets length {} < expected tiles {}",
                        offsets.len(),
                        expected_tiles
                    ),
                });
            }
            ImageLayout::Tiled { tile_width, tile_height, offsets, byte_counts }
        } else {
            let rows_per_strip = ifd
                .get(tag::RowsPerStrip)
                .and_then(|e| e.value.as_u64())
                .unwrap_or(height as u64) as u32;
            if rows_per_strip == 0 {
                return Err(GeoTiffError::CorruptData {
                    location: "rows_per_strip".into(),
                    message: "RowsPerStrip must be > 0".into(),
                });
            }
            let offsets = ifd.require_u64_vec(tag::StripOffsets, "StripOffsets")?;
            let byte_counts = ifd.require_u64_vec(tag::StripByteCounts, "StripByteCounts")?;
            if offsets.len() != byte_counts.len() {
                return Err(GeoTiffError::CorruptData {
                    location: "strips".into(),
                    message: format!(
                        "StripOffsets length {} != StripByteCounts length {}",
                        offsets.len(),
                        byte_counts.len()
                    ),
                });
            }
            ImageLayout::Stripped { rows_per_strip, offsets, byte_counts }
        };

        Ok(ImageInfo {
            width,
            height,
            samples_per_pixel,
            bits_per_sample,
            sample_format,
            compression,
            predictor,
            jpeg_tables,
            photometric,
            planar_config,
            no_data,
            layout,
        })
    }

    fn parse_geo_transform(ifd: &Ifd) -> Option<GeoTransform> {
        if let Some(matrix) = ifd
            .get(tag::ModelTransformationTag)
            .and_then(|e| e.value.as_f64_vec())
        {
            if let Some(gt) = GeoTransform::from_transformation_matrix(&matrix) {
                return Some(gt);
            }
        }
        let scale = ifd.get(tag::ModelPixelScaleTag)?.value.as_f64_vec()?;
        let tiepoint = ifd.get(tag::ModelTiepointTag)?.value.as_f64_vec()?;
        GeoTransform::from_scale_tiepoint(&scale, &tiepoint)
    }

    fn parse_geo_keys(ifd: &Ifd) -> Result<Option<GeoKeyDirectory>> {
        let Some(dir_entry) = ifd.get(tag::GeoKeyDirectoryTag) else {
            return Ok(None);
        };
        let dir_words = match &dir_entry.value {
            IfdValue::Shorts(v) => v.clone(),
            _ => return Ok(None),
        };

        let doubles = ifd
            .get(tag::GeoDoubleParamsTag)
            .and_then(|e| e.value.as_f64_vec())
            .unwrap_or_default();

        let ascii = ifd
            .get(tag::GeoAsciiParamsTag)
            .and_then(|e| e.value.as_str().map(|s| s.to_owned()))
            .unwrap_or_default();

        Ok(Some(GeoKeyDirectory::parse(&dir_words, &doubles, &ascii)?))
    }

    fn parse_no_data(ifd: &Ifd) -> Option<f64> {
        if let Some(entry) = ifd.get(tag::GdalNodata) {
            if let Some(text) = entry.value.as_str() {
                if let Some(v) = Self::parse_no_data_text(text) {
                    return Some(v);
                }
            }
            if let Some(bytes) = entry.value.as_bytes() {
                let text = String::from_utf8_lossy(bytes);
                if let Some(v) = Self::parse_no_data_text(&text) {
                    return Some(v);
                }
            }
        }

        if let Some(meta) = ifd.get(tag::GdalMetadata).and_then(|e| e.value.as_str()) {
            if let Some(v) = Self::parse_named_numeric(meta, &["nodata", "nodata_value"]) {
                return Some(v);
            }
        }

        None
    }

    fn parse_value_transform(ifd: &Ifd) -> Option<ValueTransform> {
        let metadata = ifd
            .get(tag::GdalMetadata)
            .and_then(|e| e.value.as_str().map(|s| s.to_owned()).or_else(|| {
                e.value
                    .as_bytes()
                    .map(|b| String::from_utf8_lossy(b).to_string())
            }));

        let metadata = metadata?;

        let scale = Self::parse_named_numeric(&metadata, &[
            "scale",
            "scalefactor",
            "scale_factor",
            "multiplicative_factor",
        ])
        .unwrap_or(1.0);
        let offset = Self::parse_named_numeric(&metadata, &[
            "offset",
            "add_offset",
            "data_offset",
        ])
        .unwrap_or(0.0);

        if !scale.is_finite() || !offset.is_finite() {
            return None;
        }

        if (scale - 1.0).abs() <= f64::EPSILON && offset.abs() <= f64::EPSILON {
            return None;
        }

        Some(ValueTransform { scale, offset })
    }

    fn parse_named_numeric(text: &str, names: &[&str]) -> Option<f64> {
        for name in names {
            if let Some(v) = Self::parse_xml_item_value(text, name) {
                return Some(v);
            }
            if let Some(v) = Self::parse_token_value(text, name) {
                return Some(v);
            }
        }
        None
    }

    fn parse_xml_item_value(text: &str, name: &str) -> Option<f64> {
        let lower = text.to_ascii_lowercase();
        let name_attr_double = format!("name=\"{}\"", name);
        let name_attr_single = format!("name='{}'", name);

        let mut cursor = 0usize;
        while let Some(rel_start) = lower[cursor..].find("<item") {
            let start = cursor + rel_start;
            let rel_tag_end = lower[start..].find('>')?;
            let tag_end = start + rel_tag_end;
            let rel_close = lower[tag_end + 1..].find("</item>")?;
            let close = tag_end + 1 + rel_close;

            let header = &lower[start..=tag_end];
            if header.contains(&name_attr_double) || header.contains(&name_attr_single) {
                let value_text = text[tag_end + 1..close].trim();
                if let Ok(v) = value_text.parse::<f64>() {
                    return Some(v);
                }
            }

            cursor = close + "</item>".len();
        }
        None
    }

    fn parse_token_value(text: &str, name: &str) -> Option<f64> {
        let lower_name = name.to_ascii_lowercase();
        for token in text.split(|c: char| c.is_whitespace() || c == ';' || c == ',' || c == '|') {
            if token.is_empty() {
                continue;
            }

            let token_lower = token.to_ascii_lowercase();
            if let Some(value) = token_lower.strip_prefix(&(lower_name.clone() + "=")) {
                if let Ok(v) = value.trim_matches(|c| c == '"' || c == '\'' || c == '\0').parse::<f64>() {
                    return Some(v);
                }
            }
            if let Some(value) = token_lower.strip_prefix(&(lower_name.clone() + ":")) {
                if let Ok(v) = value.trim_matches(|c| c == '"' || c == '\'' || c == '\0').parse::<f64>() {
                    return Some(v);
                }
            }
        }
        None
    }

    fn parse_no_data_text(text: &str) -> Option<f64> {
        let cleaned = text.trim_matches(|c: char| c.is_whitespace() || c == '\0');
        if cleaned.is_empty() {
            return None;
        }

        if let Ok(v) = cleaned.parse::<f64>() {
            return Some(v);
        }

        for token in cleaned.split(|c: char| c == '|' || c == ',' || c == ';' || c.is_whitespace()) {
            let token = token.trim_matches('\0');
            if token.is_empty() {
                continue;
            }
            if let Ok(v) = token.parse::<f64>() {
                return Some(v);
            }
        }

        if let Some(pos) = cleaned.find("NODATA") {
            let tail = &cleaned[pos..];
            for token in tail.split(|c: char| c == '<' || c == '>' || c == '"' || c == '=' || c == '|' || c == ',' || c == ';' || c.is_whitespace()) {
                if let Ok(v) = token.parse::<f64>() {
                    return Some(v);
                }
            }
        }

        None
    }

    // ── Public metadata accessors ─────────────────────────────────────────────

    /// Image width in pixels.
    pub fn width(&self) -> u32 { self.info.width }

    /// Image height in pixels.
    pub fn height(&self) -> u32 { self.info.height }

    /// Number of bands (samples per pixel).
    pub fn band_count(&self) -> usize { self.info.samples_per_pixel as usize }

    /// Bits per sample.
    pub fn bits_per_sample(&self) -> u16 { self.info.bits_per_sample }

    /// Sample format.
    pub fn sample_format(&self) -> SampleFormat { self.info.sample_format }

    /// Compression codec used.
    pub fn compression(&self) -> Compression { self.info.compression }

    /// Photometric interpretation.
    pub fn photometric(&self) -> PhotometricInterpretation { self.info.photometric }

    /// No-data value (if set via GDAL NODATA tag).
    pub fn no_data(&self) -> Option<f64> { self.info.no_data }

    /// The byte order declared by the file header (`II` or `MM`).
    pub fn byte_order(&self) -> ByteOrder { self.byte_order }

    /// The affine geo-transform, if present.
    pub fn geo_transform(&self) -> Option<&GeoTransform> { self.geo_transform.as_ref() }

    /// The decoded GeoKey directory, if present.
    pub fn geo_keys(&self) -> Option<&GeoKeyDirectory> { self.geo_keys.as_ref() }

    /// EPSG code derived from the GeoKey directory.
    pub fn epsg(&self) -> Option<u16> {
        self.geo_keys.as_ref()?.epsg()
    }

    /// PROJ string for a user-defined projected CRS (no EPSG code), if any.
    pub fn proj_string(&self) -> Option<String> {
        self.geo_keys.as_ref()?.to_proj_string()
    }

    /// Optional linear value transform parsed from GDAL metadata.
    ///
    /// When present, data consumers may apply:
    /// `physical_value = raw_value * scale + offset`.
    pub fn value_transform(&self) -> Option<ValueTransform> {
        self.value_transform
    }

    /// Bounding box in geographic / projected coordinates (computed across all four corners).
    ///
    /// Returns `None` if no geo-transform is available.
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        let t = self.geo_transform.as_ref()?;
        Some(t.bounding_box(self.info.width, self.info.height))
    }

    // ── Data access ───────────────────────────────────────────────────────────

    /// Read all bands as separate band-sequential byte vectors in a single decode pass.
    ///
    /// For chunky multi-band GeoTIFFs this decompresses each tile/strip only once
    /// and de-interleaves all bands together instead of re-decoding the raster once
    /// per band.
    pub fn read_all_bands_bytes(&self) -> Result<Vec<Vec<u8>>> {
        let spp = self.band_count();
        if self.info.planar_config == PlanarConfig::Planar {
            let mut out = Vec::with_capacity(spp);
            for band in 0..spp {
                out.push(self.decode_plane(band, 1)?);
            }
            return Ok(out);
        }
        let raw = self.decode_all_pixels()?;
        if spp == 1 {
            return Ok(vec![raw]);
        }
        let bps = self.info.bytes_per_sample();
        let npix = self.info.width as usize * self.info.height as usize;
        let band_bytes = npix * bps;
        let mut bands: Vec<Vec<u8>> = (0..spp).map(|_| Vec::with_capacity(band_bytes)).collect();
        for pixel in raw.chunks_exact(spp * bps) {
            for b in 0..spp {
                bands[b].extend_from_slice(&pixel[b * bps..(b + 1) * bps]);
            }
        }
        Ok(bands)
    }

    /// Read all pixel data for a single band as raw bytes.
    ///
    /// Bands are zero-indexed.  For multi-band chunky images the band samples
    /// are de-interleaved automatically.
    pub fn read_band_bytes(&self, band: usize) -> Result<Vec<u8>> {
        if band >= self.band_count() {
            return Err(GeoTiffError::BandOutOfRange {
                index: band,
                bands: self.band_count(),
            });
        }

        if self.info.planar_config == PlanarConfig::Planar {
            return self.decode_plane(band, 1);
        }
        let raw = self.decode_all_pixels()?;
        // Fast path for the common DEM case: one-band chunky storage means
        // decode_all_pixels already returned the requested band bytes directly.
        if self.info.samples_per_pixel == 1 {
            return Ok(raw);
        }
        self.extract_band_bytes(&raw, band)
    }

    /// Read a band as `u8` values.
    pub fn read_band_u8(&self, band: usize) -> Result<Vec<u8>> {
        self.validate_sample_type(SampleFormat::Uint, 8)?;
        self.read_band_bytes(band)
    }

    /// Read a band as `u16` values.
    pub fn read_band_u16(&self, band: usize) -> Result<Vec<u16>> {
        self.validate_sample_type(SampleFormat::Uint, 16)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(2)
            .map(|c| bo.read_u16(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `u32` values.
    pub fn read_band_u32(&self, band: usize) -> Result<Vec<u32>> {
        self.validate_sample_type(SampleFormat::Uint, 32)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(4)
            .map(|c| bo.read_u32(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `u64` values.
    pub fn read_band_u64(&self, band: usize) -> Result<Vec<u64>> {
        self.validate_sample_type(SampleFormat::Uint, 64)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(8)
            .map(|c| bo.read_u64(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `i8` values.
    pub fn read_band_i8(&self, band: usize) -> Result<Vec<i8>> {
        self.validate_sample_type(SampleFormat::Int, 8)?;
        let bytes = self.read_band_bytes(band)?;
        Ok(bytes.into_iter().map(|v| v as i8).collect())
    }

    /// Read a band as `i16` values.
    pub fn read_band_i16(&self, band: usize) -> Result<Vec<i16>> {
        self.validate_sample_type(SampleFormat::Int, 16)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(2)
            .map(|c| bo.read_i16(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `i32` values.
    pub fn read_band_i32(&self, band: usize) -> Result<Vec<i32>> {
        self.validate_sample_type(SampleFormat::Int, 32)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(4)
            .map(|c| bo.read_i32(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `i64` values.
    pub fn read_band_i64(&self, band: usize) -> Result<Vec<i64>> {
        self.validate_sample_type(SampleFormat::Int, 64)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(8)
            .map(|c| bo.read_i64(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `f32` values.
    pub fn read_band_f32(&self, band: usize) -> Result<Vec<f32>> {
        self.validate_sample_type(SampleFormat::IeeeFloat, 32)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(4)
            .map(|c| bo.read_f32(c.try_into().unwrap()))
            .collect())
    }

    /// Read a band as `f64` values (requires 64-bit IEEE float samples).
    pub fn read_band_f64(&self, band: usize) -> Result<Vec<f64>> {
        self.validate_sample_type(SampleFormat::IeeeFloat, 64)?;
        let bytes = self.read_band_bytes(band)?;
        let bo = self.byte_order;
        Ok(bytes.chunks_exact(8)
            .map(|c| bo.read_f64(c.try_into().unwrap()))
            .collect())
    }

    /// Read a single band converted to `f64` values regardless of the file's
    /// native sample format (u8/i8/u16/i16/u32/i32/u64/i64/f32/f64).
    pub fn read_band_as_f64(&self, band: usize) -> Result<Vec<f64>> {
        let raw = self.read_band_bytes(band)?;
        let bps = self.info.bytes_per_sample();
        let sf = self.info.sample_format;
        let bo = self.byte_order;
        raw.chunks_exact(bps)
            .map(|c| sample_to_f64(c, sf, bo))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| GeoTiffError::UnsupportedSampleFormat {
                bits_per_sample: self.info.bits_per_sample,
                sample_format: sf.tag_value(),
            })
    }

    /// Read all bands, returned as a flat `[band0_px0, band1_px0, …, band0_px1, …]`
    /// (chunky/RGBRGB… order) vector of `f64`.
    pub fn read_all_f64(&self) -> Result<Vec<f64>> {
        let raw = self.decode_all_pixels()?;
        let bps = self.info.bytes_per_sample();
        let sf = self.info.sample_format;

        let bo = self.byte_order;
        raw.chunks_exact(bps)
            .map(|c| sample_to_f64(c, sf, bo))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| GeoTiffError::UnsupportedSampleFormat {
                bits_per_sample: self.info.bits_per_sample,
                sample_format: sf.tag_value(),
            })
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    fn validate_sample_type(&self, expected_fmt: SampleFormat, expected_bits: u16) -> Result<()> {
        if self.info.sample_format != expected_fmt || self.info.bits_per_sample != expected_bits {
            Err(GeoTiffError::UnsupportedSampleFormat {
                bits_per_sample: self.info.bits_per_sample,
                sample_format: self.info.sample_format.tag_value(),
            })
        } else {
            Ok(())
        }
    }

    /// Decode all strips or tiles into one contiguous byte buffer
    /// (full-image, row-major, all bands interleaved).
    fn decode_all_pixels(&self) -> Result<Vec<u8>> {
        let spp = self.info.samples_per_pixel as usize;
        if spp == 1 || self.info.planar_config == PlanarConfig::Chunky {
            return self.decode_plane(0, spp);
        }

        let bps = self.info.bytes_per_sample();
        let mut out = Vec::new();
        for band in 0..spp {
            let plane = self.decode_plane(band, 1)?;
            if band == 0 {
                let total = plane.len().saturating_mul(spp);
                out.try_reserve_exact(total).map_err(|e| GeoTiffError::CorruptData {
                    location: "image".into(),
                    message: format!("cannot allocate {total} bytes for decoded raster: {e}"),
                })?;
                out.resize(total, 0u8);
            }
            for (pixel, sample) in out.chunks_exact_mut(spp * bps).zip(plane.chunks_exact(bps)) {
                pixel[band * bps..(band + 1) * bps].copy_from_slice(sample);
            }
        }
        Ok(out)
    }

    /// Decode the strips or tiles of one plane into a contiguous row-major
    /// buffer. `spp` is the number of samples stored per pixel in each strip or
    /// tile: every band for a chunky file, which has a single plane, and 1 for a
    /// planar file, which stores all strips or tiles of band 0, then of band 1,
    /// and so on.
    fn decode_plane(&self, plane: usize, spp: usize) -> Result<Vec<u8>> {
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        let bps = self.info.bytes_per_sample();
        let row_bytes = w
            .checked_mul(spp)
            .and_then(|v| v.checked_mul(bps))
            .ok_or_else(|| GeoTiffError::CorruptData {
                location: "image".into(),
                message: "image row byte size overflow".into(),
            })?;
        let expected_total = row_bytes.checked_mul(h).ok_or_else(|| GeoTiffError::CorruptData {
            location: "image".into(),
            message: "image total byte size overflow".into(),
        })?;

        match &self.info.layout {
            ImageLayout::Stripped { rows_per_strip, offsets, byte_counts } => {
                // Validate strip count and ranges before allocating the output buffer so
                // tiny hostile files claiming huge dimensions fail immediately.
                let rps = *rows_per_strip as usize;
                let strips_per_plane = h.div_ceil(rps);
                let first_strip = plane.saturating_mul(strips_per_plane);
                let expected_strips = first_strip.saturating_add(strips_per_plane);
                if offsets.len() < expected_strips || byte_counts.len() < expected_strips {
                    return Err(GeoTiffError::CorruptData {
                        location: "strips".into(),
                        message: format!(
                            "strip table has {} offsets / {} byte counts, need at least {} for height {}",
                            offsets.len(),
                            byte_counts.len(),
                            expected_strips,
                            h
                        ),
                    });
                }
                let mut strip_ranges = Vec::with_capacity(strips_per_plane);
                for i in first_strip..expected_strips {
                    let (off, bc) = (offsets[i], byte_counts[i]);
                    let start = usize::try_from(off).map_err(|_| GeoTiffError::CorruptData {
                        location: format!("strip {}", i),
                        message: format!("offset {} exceeds addressable memory", off),
                    })?;
                    let len = usize::try_from(bc).map_err(|_| GeoTiffError::CorruptData {
                        location: format!("strip {}", i),
                        message: format!("byte count {} exceeds addressable memory", bc),
                    })?;
                    let end = start.checked_add(len).ok_or_else(|| GeoTiffError::CorruptData {
                        location: format!("strip {}", i),
                        message: format!("offset {} + count {} overflow", off, bc),
                    })?;
                    if end > self.data.len() {
                        return Err(GeoTiffError::CorruptData {
                            location: format!("strip {}", i),
                            message: format!("offset {} + count {} > file size {}", off, bc, self.data.len()),
                        });
                    }
                    strip_ranges.push((start, end));
                }
                let mut out = Vec::new();
                out.try_reserve_exact(expected_total).map_err(|e| GeoTiffError::CorruptData {
                    location: "image".into(),
                    message: format!("cannot allocate {expected_total} bytes for decoded raster: {e}"),
                })?;

                let fill = self.fill_sample();
                for (i, (start, end)) in strip_ranges.into_iter().enumerate() {
                    let row_start = i.saturating_mul(rps);
                    let compressed = &self.data[start..end];
                    let strip_rows = rps.min(h - row_start);
                    let expected_strip = strip_rows.checked_mul(row_bytes).ok_or_else(|| GeoTiffError::CorruptData {
                        location: format!("strip {}", i),
                        message: "strip byte size overflow".into(),
                    })?;
                    if start == end {
                        fill_samples(&mut out, &fill, expected_strip / bps);
                        continue;
                    }
                    let block = self.decode_block(compressed, w, strip_rows, spp, expected_strip, || {
                        format!("strip {}", first_strip + i)
                    })?;
                    out.extend_from_slice(&block[..expected_strip]);
                }
                Ok(out)
            }

            ImageLayout::Tiled { tile_width, tile_height, offsets, byte_counts } => {
                let tw = *tile_width as usize;
                let th = *tile_height as usize;

                let tiles_x = w.div_ceil(tw);
                let tiles_y = h.div_ceil(th);

                let tile_bytes_raw = tw
                    .checked_mul(th)
                    .and_then(|v| v.checked_mul(spp))
                    .and_then(|v| v.checked_mul(bps))
                    .ok_or_else(|| GeoTiffError::CorruptData {
                        location: "tile".into(),
                        message: "tile byte size overflow".into(),
                    })?;

                let tiles_per_plane = tiles_x.checked_mul(tiles_y).ok_or_else(|| GeoTiffError::CorruptData {
                    location: "tile".into(),
                    message: "tile grid count overflow".into(),
                })?;
                let first_tile = plane.saturating_mul(tiles_per_plane);
                let total_tiles = first_tile.saturating_add(tiles_per_plane);
                if offsets.len() < total_tiles || byte_counts.len() < total_tiles {
                    return Err(GeoTiffError::CorruptData {
                        location: "tile".into(),
                        message: format!(
                            "tile table has {} offsets / {} byte counts, need at least {}",
                            offsets.len(),
                            byte_counts.len(),
                            total_tiles
                        ),
                    });
                }

                // Validate all tile ranges before allocating the full output buffer.
                let mut tile_ranges = Vec::with_capacity(tiles_per_plane);
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let idx = first_tile + ty * tiles_x + tx;
                        let off_u64 = offsets[idx];
                        let bc_u64 = byte_counts[idx];
                        let off = usize::try_from(off_u64).map_err(|_| GeoTiffError::CorruptData {
                            location: format!("tile ({}, {})", tx, ty),
                            message: "tile offset exceeds addressable memory".into(),
                        })?;
                        let bc = usize::try_from(bc_u64).map_err(|_| GeoTiffError::CorruptData {
                            location: format!("tile ({}, {})", tx, ty),
                            message: "tile byte count exceeds addressable memory".into(),
                        })?;
                        let end = off.checked_add(bc).ok_or_else(|| GeoTiffError::CorruptData {
                            location: format!("tile ({}, {})", tx, ty),
                            message: "tile offset + byte count overflow".into(),
                        })?;
                        if end > self.data.len() {
                            return Err(GeoTiffError::CorruptData {
                                location: format!("tile ({}, {})", tx, ty),
                                message: "tile data out of range".into(),
                            });
                        }
                        tile_ranges.push((off, end));
                    }
                }

                let mut out = Vec::new();
                out.try_reserve_exact(expected_total).map_err(|e| GeoTiffError::CorruptData {
                    location: "image".into(),
                    message: format!("cannot allocate {expected_total} bytes for decoded raster: {e}"),
                })?;
                // Tiles a sparse file never wrote keep this fill.
                fill_samples(&mut out, &self.fill_sample(), expected_total / bps);

                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let idx = ty * tiles_x + tx;
                        let (off, end) = tile_ranges[idx];
                        let compressed = &self.data[off..end];
                        if off == end {
                            continue;
                        }
                        let block = self.decode_block(compressed, tw, th, spp, tile_bytes_raw, || {
                            format!("tile {}", first_tile + idx)
                        })?;

                        // Copy tile into the output buffer, clipping at image edges
                        let img_x0 = tx * tw;
                        let img_y0 = ty * th;
                        let copy_w = tw.min(w - img_x0);
                        let copy_h = th.min(h - img_y0);

                        for row in 0..copy_h {
                            let src_off = row * tw * spp * bps;
                            let dst_off = ((img_y0 + row) * w + img_x0) * spp * bps;
                            let len = copy_w * spp * bps;
                            out[dst_off..dst_off + len].copy_from_slice(&block[src_off..src_off + len]);
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Decompress one strip or tile and undo its predictor. A block that decodes
    /// to fewer than `expected` bytes is an error, because its missing rows would
    /// otherwise read as real zeros.
    fn decode_block(
        &self,
        stored: &[u8],
        cols: usize,
        rows: usize,
        spp: usize,
        expected: usize,
        location: impl Fn() -> String,
    ) -> Result<Vec<u8>> {
        let mut block = compression::decompress_with_jpeg_tables(
            self.info.compression,
            self.info.jpeg_tables.as_deref(),
            stored,
            expected,
        )?;
        if block.len() < expected {
            return Err(GeoTiffError::CorruptData {
                location: location(),
                message: format!("decoded to {} bytes, expected {expected}", block.len()),
            });
        }
        compression::undo_predictor(
            &mut block,
            self.info.predictor,
            cols,
            rows,
            spp,
            self.info.bytes_per_sample(),
            self.byte_order,
        )?;
        Ok(block)
    }

    /// The stored bytes of one sample of a strip or tile that a sparse file never
    /// wrote (byte count 0): the NoData value, as GDAL reads it, or zero when
    /// there is none or the sample type cannot hold it.
    fn fill_sample(&self) -> Vec<u8> {
        let bps = self.info.bytes_per_sample();
        self.info
            .no_data
            .and_then(|v| f64_to_sample(v, self.info.sample_format, bps, self.byte_order))
            .unwrap_or_else(|| vec![0u8; bps])
    }

    /// Extract a single band from an interleaved byte buffer.
    fn extract_band_bytes(&self, all_bytes: &[u8], band: usize) -> Result<Vec<u8>> {
        let npix = self.info.width as usize * self.info.height as usize;
        let bps = self.info.bytes_per_sample();
        let spp = self.info.samples_per_pixel as usize;
        let mut out = Vec::with_capacity(npix * bps);

        for p in 0..npix {
            let off = (p * spp + band) * bps;
            out.extend_from_slice(&all_bytes[off..off + bps]);
        }
        Ok(out)
    }
}

// ── COG range-request streaming layout ────────────────────────────────────────

/// One resolution level (IFD) of a tiled GeoTIFF / COG: its dimensions, tile
/// grid, and the byte range of every tile within the file. Enough to issue HTTP
/// range requests for individual tiles without downloading the whole file.
#[derive(Debug, Clone)]
pub struct CogLevel {
    /// Level image width in pixels.
    pub width: u32,
    /// Level image height in pixels.
    pub height: u32,
    /// Tile width in pixels.
    pub tile_width: u32,
    /// Tile height in pixels.
    pub tile_height: u32,
    /// Number of tile columns.
    pub tiles_x: u32,
    /// Number of tile rows.
    pub tiles_y: u32,
    /// Byte offset of each tile (row-major: `row * tiles_x + col`).
    pub tile_offsets: Vec<u64>,
    /// Compressed byte length of each tile.
    pub tile_byte_counts: Vec<u64>,
    /// Samples per pixel (bands).
    pub samples_per_pixel: u16,
    /// Bits per sample.
    pub bits_per_sample: u16,
    /// Sample format.
    pub sample_format: SampleFormat,
    /// Compression codec.
    pub compression: Compression,
    /// TIFF `Predictor` tag (317); 1 = none, 2 = horizontal, 3 = floating point.
    /// Private and read only by the decoder so adding it stays a non-breaking
    /// change for downstream code that constructs or destructures `CogLevel`.
    predictor: u16,
    /// The file's declared byte order, which its tile samples are stored in.
    /// Private for the same reason as `predictor`.
    byte_order: ByteOrder,
    /// `JPEGTables` tag (347): tables shared by every JPEG tile of this level.
    /// Private for the same reason as `predictor`.
    jpeg_tables: Option<Vec<u8>>,
}

impl CogLevel {
    /// Flat tile index for a `(col, row)`, or `None` if out of range.
    pub fn tile_index(&self, col: u32, row: u32) -> Option<usize> {
        if col >= self.tiles_x || row >= self.tiles_y { return None; }
        Some((row as usize) * (self.tiles_x as usize) + col as usize)
    }

    /// `(byte_offset, byte_length)` of the tile at `(col, row)`.
    pub fn tile_range(&self, col: u32, row: u32) -> Option<(u64, u64)> {
        let i = self.tile_index(col, row)?;
        Some((*self.tile_offsets.get(i)?, *self.tile_byte_counts.get(i)?))
    }

    /// Decode one tile's compressed bytes into `f64` samples, pixel-interleaved,
    /// length `tile_width * tile_height * samples_per_pixel`. Edge tiles are
    /// returned at full tile size; the caller clips to the image/window.
    pub fn decode_tile_f64(&self, tile_bytes: &[u8]) -> Result<Vec<f64>> {
        if self.bits_per_sample == 0 || self.tile_width == 0 || self.tile_height == 0 || self.samples_per_pixel == 0 {
            return Err(GeoTiffError::CorruptData {
                location: "tile".into(),
                message: "invalid zero tile dimension or bits_per_sample".into(),
            });
        }
        let bps = (self.bits_per_sample as usize).div_ceil(8);
        let spp = self.samples_per_pixel as usize;
        let raw = (self.tile_width as usize)
            .checked_mul(self.tile_height as usize)
            .and_then(|v| v.checked_mul(spp))
            .and_then(|v| v.checked_mul(bps))
            .ok_or_else(|| GeoTiffError::CorruptData {
                location: "tile".into(),
                message: "tile byte size overflow".into(),
            })?;
        let mut decompressed = compression::decompress_with_jpeg_tables(
            self.compression,
            self.jpeg_tables.as_deref(),
            tile_bytes,
            raw,
        )?;
        // Undo any TIFF predictor across each full tile row before reading samples.
        compression::undo_predictor(
            &mut decompressed,
            self.predictor,
            self.tile_width as usize,
            self.tile_height as usize,
            spp,
            bps,
            self.byte_order,
        )?;
        let mut out = Vec::with_capacity(raw / bps);
        for chunk in decompressed.chunks_exact(bps) {
            out.push(sample_to_f64(chunk, self.sample_format, self.byte_order).unwrap_or(f64::NAN));
        }
        Ok(out)
    }
}

// ── HeaderWindows ─────────────────────────────────────────────────────────────

/// A `Read + Seek` view over two disjoint byte windows of a file: a
/// front-of-file `prefix` and an optional `tail` starting at an arbitrary
/// offset. Everything between them reads as an error naming the offset that is
/// missing, so a caller streaming over the network knows what to fetch next.
///
/// A Cloud Optimized GeoTIFF keeps every IFD at the front, so the prefix alone
/// covers the header. A plain GeoTIFF written by GDAL or libtiff keeps its
/// directory at the *end* of the file, out of reach of any front-only prefix.
struct HeaderWindows<'a> {
    prefix: &'a [u8],
    tail_offset: u64,
    tail: &'a [u8],
    pos: u64,
}

impl<'a> HeaderWindows<'a> {
    fn new(prefix: &'a [u8], tail_offset: u64, tail: &'a [u8]) -> Self {
        Self { prefix, tail_offset, tail, pos: 0 }
    }

    /// The bytes available from `pos` onwards, or `None` if `pos` sits in the gap.
    fn available_at(&self, pos: u64) -> Option<&'a [u8]> {
        if pos < self.prefix.len() as u64 {
            return Some(&self.prefix[pos as usize..]);
        }
        if pos >= self.tail_offset {
            let rel = pos - self.tail_offset;
            if rel < self.tail.len() as u64 {
                return Some(&self.tail[rel as usize..]);
            }
        }
        None
    }

    /// One past the highest readable offset, used to resolve `SeekFrom::End`.
    fn end(&self) -> u64 {
        let tail_end = self.tail_offset.saturating_add(self.tail.len() as u64);
        tail_end.max(self.prefix.len() as u64)
    }
}

impl Read for HeaderWindows<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // Erroring out (rather than reporting 0 bytes) keeps the offset in the
        // message: `read_exact` would otherwise turn this into the opaque
        // "failed to fill whole buffer".
        let Some(avail) = self.available_at(self.pos) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("need more header bytes at offset {}", self.pos),
            ));
        };
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for HeaderWindows<'_> {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        let target = match from {
            SeekFrom::Start(n) => Some(n as i128),
            SeekFrom::End(d) => Some(self.end() as i128 + d as i128),
            SeekFrom::Current(d) => Some(self.pos as i128 + d as i128),
        }
        .filter(|p| *p >= 0 && *p <= u64::MAX as i128);
        match target {
            Some(p) => {
                self.pos = p as u64;
                Ok(self.pos)
            }
            None => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek to a negative offset",
            )),
        }
    }
}

/// Multi-resolution tile layout of a COG, parsed from front-of-file bytes only.
#[derive(Debug, Clone)]
pub struct CogLayout {
    /// Resolution levels: index 0 is full resolution, the rest are overviews.
    pub levels: Vec<CogLevel>,
    /// EPSG code of level 0, if any.
    pub epsg: Option<u16>,
    /// No-data sentinel, if declared.
    pub no_data: Option<f64>,
    /// Affine geo-transform of level 0, if present.
    pub geo_transform: Option<GeoTransform>,
    /// PROJ string for a user-defined projected CRS (no EPSG code), if any.
    pub proj_string: Option<String>,
}

impl GeoTiff {
    /// Parse the IFD chain and tile layout of a tiled GeoTIFF / COG from the
    /// front-of-file bytes, without the pixel data.
    ///
    /// Returns an error if `header_bytes` is too short to contain the IFDs and
    /// their tile-offset arrays (fetch more bytes and retry), or if any level is
    /// striped rather than tiled (tile-by-tile range streaming needs a tiled COG).
    ///
    /// A plain (non-COG) GeoTIFF keeps its directory at the *end* of the file,
    /// which no front-of-file prefix can reach; use
    /// [`parse_cog_layout_windowed`](Self::parse_cog_layout_windowed) for those.
    pub fn parse_cog_layout(header_bytes: &[u8]) -> Result<CogLayout> {
        Self::parse_cog_layout_windowed(header_bytes, 0, &[])
    }

    /// Offset of the first IFD, read from a file's first 8 (classic TIFF) or 16
    /// (BigTIFF) bytes. A caller streaming over range requests uses this to find
    /// the directory of a plain GeoTIFF, which sits at the end of the file.
    pub fn first_ifd_offset(header_bytes: &[u8]) -> Result<u64> {
        Ok(TiffReader::new(std::io::Cursor::new(header_bytes))?.first_ifd_offset)
    }

    /// Like [`parse_cog_layout`](Self::parse_cog_layout), but reading from two
    /// disjoint windows of the file: a front-of-file `prefix` and a `tail`
    /// beginning at absolute offset `tail_offset`.
    ///
    /// This is what a plain GDAL- or libtiff-written GeoTIFF needs: its IFD and
    /// tag arrays live at the end of the file, so a front-only prefix would have
    /// to span the whole file to reach them. Pass the last few hundred kilobytes
    /// as `tail` instead. Bytes in the gap between the windows are never touched
    /// by header parsing; a read that lands there fails with the offset it wanted,
    /// so the caller can widen the tail and retry.
    pub fn parse_cog_layout_windowed(
        prefix: &[u8],
        tail_offset: u64,
        tail: &[u8],
    ) -> Result<CogLayout> {
        let mut tiff = TiffReader::new(HeaderWindows::new(prefix, tail_offset, tail))?;
        let ifds = tiff.read_all_ifds()?;
        if ifds.is_empty() {
            return Err(GeoTiffError::CorruptData {
                location: "ifd".into(), message: "no IFDs in header".into(),
            });
        }
        let mut levels = Vec::with_capacity(ifds.len());
        let mut no_data = None;
        for (i, ifd) in ifds.iter().enumerate() {
            // Skip TIFF transparency/mask subfiles (NewSubFileType bit 2 = 4)
            // so overview pyramids do not mix 1-bit masks with data levels.
            let subfile_type = ifd
                .get(tag::NewSubFileType)
                .and_then(|e| e.value.as_u64())
                .unwrap_or(0);
            if i > 0 && (subfile_type & 4) != 0 {
                continue;
            }
            let info = Self::parse_image_info(ifd)?;
            if i == 0 { no_data = info.no_data; }
            match &info.layout {
                ImageLayout::Tiled { tile_width, tile_height, offsets, byte_counts } => {
                    if info.planar_config == PlanarConfig::Planar && info.samples_per_pixel > 1 {
                        return Err(GeoTiffError::CorruptData {
                            location: "layout".into(),
                            message: "bands are stored one after another (INTERLEAVE=BAND); tile range streaming requires pixel-interleaved tiles".into(),
                        });
                    }
                    let tiles_x = (info.width + tile_width - 1) / tile_width;
                    let tiles_y = (info.height + tile_height - 1) / tile_height;
                    levels.push(CogLevel {
                        width: info.width, height: info.height,
                        tile_width: *tile_width, tile_height: *tile_height,
                        tiles_x, tiles_y,
                        tile_offsets: offsets.clone(),
                        tile_byte_counts: byte_counts.clone(),
                        samples_per_pixel: info.samples_per_pixel,
                        bits_per_sample: info.bits_per_sample,
                        sample_format: info.sample_format,
                        compression: info.compression,
                        predictor: info.predictor,
                        byte_order: tiff.byte_order,
                        jpeg_tables: info.jpeg_tables.clone(),
                    });
                }
                ImageLayout::Stripped { .. } => {
                    return Err(GeoTiffError::CorruptData {
                        location: "layout".into(),
                        message: "image is striped, not tiled; tile range streaming requires a tiled COG".into(),
                    });
                }
            }
        }
        let gk0 = Self::parse_geo_keys(&ifds[0])?;
        let epsg = gk0.as_ref().and_then(|gk| gk.epsg());
        let proj_string = gk0.as_ref().and_then(|gk| gk.to_proj_string());
        let geo_transform = Self::parse_geo_transform(&ifds[0]);
        Ok(CogLayout { levels, epsg, no_data, geo_transform, proj_string })
    }
}

// ── StreamingGeoTiff (Read + Seek windowed reader) ────────────────────────────

/// Streaming, windowed GeoTIFF / BigTIFF reader backed by any `Read + Seek`
/// source without loading the entire file into memory.
///
/// Ideal for >4 GiB BigTIFFs and local/cloud COG sub-window extraction: only
/// the tiles or strips intersecting the requested window are read and decoded.
pub struct StreamingGeoTiff<R: Read + Seek> {
    reader: R,
    info: ImageInfo,
    geo_transform: Option<GeoTransform>,
    geo_keys: Option<GeoKeyDirectory>,
    value_transform: Option<ValueTransform>,
    /// Whether this is a BigTIFF (64-bit offsets).
    pub is_bigtiff: bool,
    byte_order: ByteOrder,
    stream_len: u64,
}

impl StreamingGeoTiff<std::io::BufReader<File>> {
    /// Open a GeoTIFF/BigTIFF file for streaming windowed reads.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path).map_err(GeoTiffError::Io)?;
        Self::from_reader(std::io::BufReader::new(file))
    }
}

impl<R: Read + Seek> StreamingGeoTiff<R> {
    /// Parse only the TIFF header and first IFD from `reader` without buffering
    /// image pixel data into memory.
    pub fn from_reader(reader: R) -> Result<Self> {
        let mut tiff = TiffReader::new(reader)?;
        let is_bigtiff = tiff.variant.is_bigtiff();
        let byte_order = tiff.byte_order;
        let ifd = tiff.read_ifd(tiff.first_ifd_offset)?;
        let info = GeoTiff::parse_image_info(&ifd)?;
        let geo_transform = GeoTiff::parse_geo_transform(&ifd);
        let geo_keys = GeoTiff::parse_geo_keys(&ifd)?;
        let value_transform = GeoTiff::parse_value_transform(&ifd);
        let mut inner = tiff.into_inner();
        let stream_len = inner.seek(SeekFrom::End(0)).map_err(GeoTiffError::Io)?;
        Ok(Self {
            reader: inner,
            info,
            geo_transform,
            geo_keys,
            value_transform,
            is_bigtiff,
            byte_order,
            stream_len,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 { self.info.width }
    /// Image height in pixels.
    pub fn height(&self) -> u32 { self.info.height }
    /// Number of bands (samples per pixel).
    pub fn band_count(&self) -> usize { self.info.samples_per_pixel as usize }
    /// Bits per sample.
    pub fn bits_per_sample(&self) -> u16 { self.info.bits_per_sample }
    /// Sample format.
    pub fn sample_format(&self) -> SampleFormat { self.info.sample_format }
    /// Compression codec.
    pub fn compression(&self) -> Compression { self.info.compression }
    /// No-data value, if set.
    pub fn no_data(&self) -> Option<f64> { self.info.no_data }
    /// File byte order.
    pub fn byte_order(&self) -> ByteOrder { self.byte_order }
    /// Affine geo-transform, if present.
    pub fn geo_transform(&self) -> Option<&GeoTransform> { self.geo_transform.as_ref() }
    /// GeoKey directory, if present.
    pub fn geo_keys(&self) -> Option<&GeoKeyDirectory> { self.geo_keys.as_ref() }
    /// EPSG code, if present.
    pub fn epsg(&self) -> Option<u16> { self.geo_keys.as_ref()?.epsg() }
    /// Value scale/offset transform, if present.
    pub fn value_transform(&self) -> Option<ValueTransform> { self.value_transform }
    /// Bounding box across all four corners, if georeferenced.
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        Some(self.geo_transform.as_ref()?.bounding_box(self.info.width, self.info.height))
    }

    /// Read a rectangular pixel window `[col..col+win_w, row..row+win_h]` of
    /// `band` as raw native-endian bytes (file byte order), reading only the
    /// intersecting tiles or strips from the underlying stream.
    pub fn read_window_bytes(
        &mut self,
        col: u32,
        row: u32,
        win_w: u32,
        win_h: u32,
        band: usize,
    ) -> Result<Vec<u8>> {
        if band >= self.band_count() {
            return Err(GeoTiffError::BandOutOfRange {
                index: band,
                bands: self.band_count(),
            });
        }
        if win_w == 0 || win_h == 0 {
            return Ok(Vec::new());
        }
        let x1 = col.checked_add(win_w).ok_or_else(|| GeoTiffError::CorruptData {
            location: "window".into(),
            message: "window column range overflow".into(),
        })?;
        let y1 = row.checked_add(win_h).ok_or_else(|| GeoTiffError::CorruptData {
            location: "window".into(),
            message: "window row range overflow".into(),
        })?;
        if x1 > self.info.width || y1 > self.info.height {
            return Err(GeoTiffError::CorruptData {
                location: "window".into(),
                message: format!(
                    "window ({col}..{x1}, {row}..{y1}) exceeds image dimensions {}x{}",
                    self.info.width, self.info.height
                ),
            });
        }

        let bps = self.info.bytes_per_sample();
        let is_planar = self.info.planar_config == PlanarConfig::Planar;
        let chunk_spp = if is_planar { 1 } else { self.info.samples_per_pixel as usize };
        let sample_band = if is_planar { 0 } else { band };
        let plane = if is_planar { band } else { 0 };
        let out_len = (win_w as usize)
            .checked_mul(win_h as usize)
            .and_then(|v| v.checked_mul(bps))
            .ok_or_else(|| GeoTiffError::CorruptData {
                location: "window".into(),
                message: "window byte size overflow".into(),
            })?;
        let mut out = vec![0u8; out_len];

        match &self.info.layout {
            ImageLayout::Tiled { tile_width, tile_height, offsets, byte_counts } => {
                let tile_width = *tile_width;
                let tile_height = *tile_height;
                let tw = tile_width as usize;
                let th = tile_height as usize;
                let tiles_x = self.info.width.div_ceil(tile_width) as usize;
                let tiles_y = self.info.height.div_ceil(tile_height) as usize;
                let tiles_per_plane = tiles_x * tiles_y;
                let plane_base = plane * tiles_per_plane;

                let tx0 = (col / tile_width) as usize;
                let tx1 = ((x1 - 1) / tile_width) as usize;
                let ty0 = (row / tile_height) as usize;
                let ty1 = ((y1 - 1) / tile_height) as usize;
                let expected_tile_bytes = tw
                    .checked_mul(th)
                    .and_then(|v| v.checked_mul(chunk_spp))
                    .and_then(|v| v.checked_mul(bps))
                    .filter(|&v| v <= compression::MAX_DECOMPRESSED_CHUNK_BYTES)
                    .ok_or_else(|| GeoTiffError::CorruptData {
                        location: "tile".into(),
                        message: "tile byte size overflows or exceeds chunk limit".into(),
                    })?;

                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let idx = plane_base + ty * tiles_x + tx;
                        let off = *offsets.get(idx).ok_or_else(|| GeoTiffError::CorruptData {
                            location: "tile".into(),
                            message: format!("tile index {idx} out of bounds"),
                        })?;
                        let bc = *byte_counts.get(idx).ok_or_else(|| GeoTiffError::CorruptData {
                            location: "tile".into(),
                            message: format!("tile byte count {idx} out of bounds"),
                        })?;
                        if bc == 0 {
                            continue;
                        }
                        if bc > compression::MAX_DECOMPRESSED_CHUNK_BYTES as u64
                            || off.checked_add(bc).map_or(true, |end| end > self.stream_len)
                        {
                            return Err(GeoTiffError::CorruptData {
                                location: "tile".into(),
                                message: format!(
                                    "tile byte range {off}..+{bc} exceeds stream length {} or chunk limit",
                                    self.stream_len
                                ),
                            });
                        }
                        let mut raw_chunk = vec![0u8; bc as usize];
                        self.reader.seek(SeekFrom::Start(off)).map_err(GeoTiffError::Io)?;
                        self.reader.read_exact(&mut raw_chunk).map_err(GeoTiffError::Io)?;
                        let mut dec = compression::decompress_with_jpeg_tables(
                            self.info.compression,
                            self.info.jpeg_tables.as_deref(),
                            &raw_chunk,
                            expected_tile_bytes,
                        )?;
                        compression::undo_predictor(
                            &mut dec,
                            self.info.predictor,
                            tw,
                            th,
                            chunk_spp,
                            bps,
                            self.byte_order,
                        )?;

                        let tile_x0 = (tx as u32) * tile_width;
                        let tile_y0 = (ty as u32) * tile_height;
                        let ix0 = col.max(tile_x0);
                        let ix1 = x1.min(tile_x0 + tile_width);
                        let iy0 = row.max(tile_y0);
                        let iy1 = y1.min(tile_y0 + tile_height);

                        for y in iy0..iy1 {
                            let src_row = (y - tile_y0) as usize;
                            let dst_row = (y - row) as usize;
                            for x in ix0..ix1 {
                                let src_col = (x - tile_x0) as usize;
                                let dst_col = (x - col) as usize;
                                let src_off = ((src_row * tw + src_col) * chunk_spp + sample_band) * bps;
                                let dst_off = (dst_row * win_w as usize + dst_col) * bps;
                                if src_off + bps <= dec.len() {
                                    out[dst_off..dst_off + bps].copy_from_slice(&dec[src_off..src_off + bps]);
                                }
                            }
                        }
                    }
                }
            }
            ImageLayout::Stripped { rows_per_strip, offsets, byte_counts } => {
                let rps = *rows_per_strip as usize;
                let w = self.info.width as usize;
                let strips_per_plane = (self.info.height as usize).div_ceil(rps);
                let plane_base = plane * strips_per_plane;

                let s0 = (row as usize) / rps;
                let s1 = ((y1 as usize) - 1) / rps;

                for s in s0..=s1 {
                    let strip_y0 = (s * rps) as u32;
                    let strip_rows = ((self.info.height as usize).saturating_sub(s * rps)).min(rps);
                    let idx = plane_base + s;
                    let off = *offsets.get(idx).ok_or_else(|| GeoTiffError::CorruptData {
                        location: "strip".into(),
                        message: format!("strip index {idx} out of bounds"),
                    })?;
                    let bc = *byte_counts.get(idx).ok_or_else(|| GeoTiffError::CorruptData {
                        location: "strip".into(),
                        message: format!("strip byte count {idx} out of bounds"),
                    })?;
                    if bc == 0 {
                        continue;
                    }
                    if bc > compression::MAX_DECOMPRESSED_CHUNK_BYTES as u64
                        || off.checked_add(bc).map_or(true, |end| end > self.stream_len)
                    {
                        return Err(GeoTiffError::CorruptData {
                            location: "strip".into(),
                            message: format!(
                                "strip byte range {off}..+{bc} exceeds stream length {} or chunk limit",
                                self.stream_len
                            ),
                        });
                    }
                    let expected_strip_bytes = w
                        .checked_mul(strip_rows)
                        .and_then(|v| v.checked_mul(chunk_spp))
                        .and_then(|v| v.checked_mul(bps))
                        .filter(|&v| v <= compression::MAX_DECOMPRESSED_CHUNK_BYTES)
                        .ok_or_else(|| GeoTiffError::CorruptData {
                            location: "strip".into(),
                            message: "strip byte size overflows or exceeds chunk limit".into(),
                        })?;
                    let mut raw_chunk = vec![0u8; bc as usize];
                    self.reader.seek(SeekFrom::Start(off)).map_err(GeoTiffError::Io)?;
                    self.reader.read_exact(&mut raw_chunk).map_err(GeoTiffError::Io)?;
                    let mut dec = compression::decompress_with_jpeg_tables(
                        self.info.compression,
                        self.info.jpeg_tables.as_deref(),
                        &raw_chunk,
                        expected_strip_bytes,
                    )?;
                    compression::undo_predictor(
                        &mut dec,
                        self.info.predictor,
                        w,
                        strip_rows,
                        chunk_spp,
                        bps,
                        self.byte_order,
                    )?;

                    let iy0 = row.max(strip_y0);
                    let iy1 = y1.min(strip_y0 + strip_rows as u32);
                    for y in iy0..iy1 {
                        let src_row = (y - strip_y0) as usize;
                        let dst_row = (y - row) as usize;
                        for x in col..x1 {
                            let src_off = ((src_row * w + x as usize) * chunk_spp + sample_band) * bps;
                            let dst_off = (dst_row * win_w as usize + (x - col) as usize) * bps;
                            if src_off + bps <= dec.len() {
                                out[dst_off..dst_off + bps].copy_from_slice(&dec[src_off..src_off + bps]);
                            }
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    /// Read a rectangular pixel window of `band` converted to `f64` values.
    pub fn read_window_f64(
        &mut self,
        col: u32,
        row: u32,
        win_w: u32,
        win_h: u32,
        band: usize,
    ) -> Result<Vec<f64>> {
        let bytes = self.read_window_bytes(col, row, win_w, win_h, band)?;
        let bps = self.info.bytes_per_sample();
        let sf = self.info.sample_format;
        let bo = self.byte_order;
        bytes
            .chunks_exact(bps)
            .map(|c| sample_to_f64(c, sf, bo))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| GeoTiffError::UnsupportedSampleFormat {
                bits_per_sample: self.info.bits_per_sample,
                sample_format: sf.tag_value(),
            })
    }
}

// ── Helper: sample byte → f64 ─────────────────────────────────────────────────

fn sample_to_f64(bytes: &[u8], fmt: SampleFormat, bo: ByteOrder) -> Option<f64> {
    Some(match (fmt, bytes.len()) {
        (SampleFormat::Uint, 1) => bytes[0] as f64,
        (SampleFormat::Uint, 2) => bo.read_u16(bytes.try_into().ok()?) as f64,
        (SampleFormat::Uint, 4) => bo.read_u32(bytes.try_into().ok()?) as f64,
        (SampleFormat::Uint, 8) => bo.read_u64(bytes.try_into().ok()?) as f64,
        (SampleFormat::Int, 1) => bytes[0] as i8 as f64,
        (SampleFormat::Int, 2) => bo.read_i16(bytes.try_into().ok()?) as f64,
        (SampleFormat::Int, 4) => bo.read_i32(bytes.try_into().ok()?) as f64,
        (SampleFormat::Int, 8) => bo.read_i64(bytes.try_into().ok()?) as f64,
        (SampleFormat::IeeeFloat, 4) => bo.read_f32(bytes.try_into().ok()?) as f64,
        (SampleFormat::IeeeFloat, 8) => bo.read_f64(bytes.try_into().ok()?),
        _ => return None,
    })
}

/// Encode `v` as one stored sample, or `None` when an integer type cannot hold it.
fn f64_to_sample(v: f64, fmt: SampleFormat, bps: usize, bo: ByteOrder) -> Option<Vec<u8>> {
    let bytes = match (fmt, bps) {
        (SampleFormat::Uint, 1) => vec![v as u8],
        (SampleFormat::Uint, 2) => bo.u16_bytes(v as u16).to_vec(),
        (SampleFormat::Uint, 4) => bo.u32_bytes(v as u32).to_vec(),
        (SampleFormat::Uint, 8) => bo.u64_bytes(v as u64).to_vec(),
        (SampleFormat::Int, 1) => vec![v as i8 as u8],
        (SampleFormat::Int, 2) => bo.u16_bytes(v as i16 as u16).to_vec(),
        (SampleFormat::Int, 4) => bo.u32_bytes(v as i32 as u32).to_vec(),
        (SampleFormat::Int, 8) => bo.u64_bytes(v as i64 as u64).to_vec(),
        (SampleFormat::IeeeFloat, 4) => return Some(bo.f32_bytes(v as f32).to_vec()),
        (SampleFormat::IeeeFloat, 8) => return Some(bo.f64_bytes(v).to_vec()),
        _ => return None,
    };
    (sample_to_f64(&bytes, fmt, bo) == Some(v)).then_some(bytes)
}

/// Append `count` copies of `sample` to `out`, whose capacity the caller reserved.
fn fill_samples(out: &mut Vec<u8>, sample: &[u8], count: usize) {
    if sample.iter().all(|&b| b == 0) {
        out.resize(out.len() + count * sample.len(), 0u8);
    } else {
        out.extend(sample.iter().copied().cycle().take(count * sample.len()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::writer::GeoTiffWriter;
    use super::super::types::GeoTransform;
    use super::super::tags::{Compression, DataType};
    use tempfile::NamedTempFile;

    fn make_tiff(compression: Compression) -> Vec<u8> {
        let data: Vec<f32> = (0..16u32).map(|i| i as f32 * 0.5).collect();
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        GeoTiffWriter::new(4, 4, 1)
            .compression(compression)
            .sample_format(SampleFormat::IeeeFloat)
            .geo_transform(GeoTransform::north_up(0.0, 1.0, 4.0, -1.0))
            .epsg(4326)
            .write_f32_to_writer(&mut cursor, &data)
            .unwrap();
        cursor.into_inner()
    }

    #[test]
    fn roundtrip_none() {
        let buf = make_tiff(Compression::None);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        assert_eq!(tiff.width(), 4);
        assert_eq!(tiff.height(), 4);
        let vals = tiff.read_band_f32(0).unwrap();
        assert!((vals[3] - 1.5f32).abs() < 1e-6);
    }

    #[test]
    fn roundtrip_deflate() {
        let buf = make_tiff(Compression::Deflate);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        let vals = tiff.read_band_f32(0).unwrap();
        assert_eq!(vals.len(), 16);
        assert!((vals[0] - 0.0f32).abs() < 1e-6);
    }

    #[test]
    fn roundtrip_packbits() {
        let buf = make_tiff(Compression::PackBits);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        let vals = tiff.read_band_f32(0).unwrap();
        assert_eq!(vals.len(), 16);
    }

    #[test]
    fn roundtrip_lzw() {
        let buf = make_tiff(Compression::Lzw);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        let vals = tiff.read_band_f32(0).unwrap();
        assert_eq!(vals.len(), 16);
        assert!((vals[15] - 7.5f32).abs() < 1e-6);
    }

    #[test]
    fn geo_transform_roundtrip() {
        let buf = make_tiff(Compression::None);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        let gt = tiff.geo_transform().unwrap();
        assert!((gt.x_origin - 0.0).abs() < 1e-9);
        assert!((gt.y_origin - 4.0).abs() < 1e-9);
        assert!((gt.pixel_width - 1.0).abs() < 1e-9);
        assert!((gt.pixel_height - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn epsg_roundtrip() {
        let buf = make_tiff(Compression::None);
        let tiff = GeoTiff::from_bytes(&buf).unwrap();
        assert_eq!(tiff.epsg(), Some(4326));
    }

    #[test]
    fn parse_scale_offset_from_gdal_xml_metadata() {
        let xml = "<GDALMetadata><Item name=\"scale\" sample=\"0\">0.1</Item><Item name=\"offset\" sample=\"0\">5</Item></GDALMetadata>";
        let scale = GeoTiff::parse_named_numeric(xml, &["scale"]).unwrap();
        let offset = GeoTiff::parse_named_numeric(xml, &["offset"]).unwrap();
        assert!((scale - 0.1).abs() < 1e-12);
        assert!((offset - 5.0).abs() < 1e-12);
    }

    #[test]
    fn parse_scale_offset_from_key_value_tokens() {
        let text = "SCALE=0.25 OFFSET=-12";
        let scale = GeoTiff::parse_named_numeric(text, &["scale"]).unwrap();
        let offset = GeoTiff::parse_named_numeric(text, &["offset"]).unwrap();
        assert!((scale - 0.25).abs() < 1e-12);
        assert!((offset + 12.0).abs() < 1e-12);
    }

    #[test]
    fn jpeg_u8_roundtrip() {
        let w = 64u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h)).map(|i| (i % 251) as u8).collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 1)
            .compression(Compression::Jpeg)
            .jpeg_quality(72)
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert_eq!(tiff.compression(), Compression::Jpeg);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), data.len());

        let max_abs_err = data.iter()
            .zip(read_back.iter())
            .map(|(a, b)| (*a as i16 - *b as i16).abs() as u8)
            .max()
            .unwrap_or(0);
        assert!(max_abs_err <= 40, "JPEG error too large: {}", max_abs_err);
    }

    #[test]
    fn jpeg_u8_bigtiff_roundtrip() {
        let w = 128u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h)).map(|i| ((i * 3) % 256) as u8).collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 1)
            .bigtiff(true)
            .compression(Compression::Jpeg)
            .jpeg_quality(90)
            .layout(super::super::writer::WriteLayout::Tiled { tile_width: 32, tile_height: 32 })
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert!(tiff.is_bigtiff);
        assert_eq!(tiff.compression(), Compression::Jpeg);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), data.len());
    }

    /// Split a complete JPEG into (`JPEGTables` stream, abbreviated chunk) the way
    /// libtiff does, moving every segment whose marker is in `shared`.
    fn split_jpeg(jpeg: &[u8], shared: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (mut tables, mut chunk) = (vec![0xFF, 0xD8], vec![0xFF, 0xD8]);
        let mut p = 2;
        loop {
            assert_eq!(jpeg[p], 0xFF);
            let marker = jpeg[p + 1];
            if marker == 0xDA {
                chunk.extend_from_slice(&jpeg[p..]);
                break;
            }
            let end = p + 2 + u16::from_be_bytes([jpeg[p + 2], jpeg[p + 3]]) as usize;
            let out = if shared.contains(&marker) { &mut tables } else { &mut chunk };
            out.extend_from_slice(&jpeg[p..end]);
            p = end;
        }
        tables.extend_from_slice(&[0xFF, 0xD9]);
        (tables, chunk)
    }

    /// A 16x32 single-band classic TIFF of two 16x16 JPEG chunks (tiles or
    /// strips) sharing one `JPEGTables` tag, plus the values each chunk decodes
    /// to when it carries its own tables.
    fn shared_tables_tiff(tiled: bool, shared: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let mut chunks = Vec::new();
        let mut tables = Vec::new();
        let mut expected = Vec::new();
        for k in 0..2usize {
            let px: Vec<u8> = (0..256).map(|i| (i % 16 * 9 + i / 16 * 4 + k * 40) as u8).collect();
            let mut jpeg = Vec::new();
            jpeg_encoder::Encoder::new(&mut jpeg, 80)
                .encode(&px, 16, 16, jpeg_encoder::ColorType::Luma)
                .unwrap();
            expected.extend(compression::decompress_jpeg(&jpeg, 256).unwrap());
            let (t, c) = split_jpeg(&jpeg, shared);
            tables = t;
            chunks.push(c);
        }

        let mut buf = b"II*\0\0\0\0\0".to_vec();
        let mut put = |bytes: &[u8]| {
            let at = buf.len() as u32;
            buf.extend_from_slice(bytes);
            at
        };
        let offs: Vec<u32> = chunks.iter().map(|c| put(c)).collect();
        let lens: Vec<u32> = chunks.iter().map(|c| c.len() as u32).collect();
        let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (offs_at, lens_at, tables_at) = (put(&le(&offs)), put(&le(&lens)), put(&tables));

        // (tag, type, count, value); type 3 = SHORT, 4 = LONG, 7 = UNDEFINED.
        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (256, 3, 1, 16), (257, 3, 1, 32), (258, 3, 1, 8), (259, 3, 1, 7), (262, 3, 1, 1),
            (277, 3, 1, 1), (347, 7, tables.len() as u32, tables_at),
        ];
        if tiled {
            entries.extend([(322, 3, 1, 16), (323, 3, 1, 16), (324, 4, 2, offs_at), (325, 4, 2, lens_at)]);
        } else {
            entries.extend([(273, 4, 2, offs_at), (278, 3, 1, 16), (279, 4, 2, lens_at)]);
        }
        entries.sort_by_key(|e| e.0);
        let ifd_at = buf.len() as u32;
        buf[4..8].copy_from_slice(&ifd_at.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&value.to_le_bytes());
        }
        buf.extend_from_slice(&[0; 4]);
        (buf, expected)
    }

    // GDAL's JPEGTABLESMODE: 1 shares DQT (0xDB), 2 shares DHT (0xC4), 3 both,
    // 0 neither, which leaves an empty table stream here.
    const JPEG_TABLE_MODES: [&[u8]; 4] = [&[], &[0xDB], &[0xC4], &[0xDB, 0xC4]];

    #[test]
    fn jpeg_shared_tables_decode_when_streaming_tiles() {
        for shared in JPEG_TABLE_MODES {
            let (buf, expected) = shared_tables_tiff(true, shared);
            let layout = GeoTiff::parse_cog_layout(&buf).unwrap();
            let mut got = Vec::new();
            for row in 0..2 {
                let (off, len) = layout.levels[0].tile_range(0, row).unwrap();
                let tile = &buf[off as usize..(off + len) as usize];
                got.extend(layout.levels[0].decode_tile_f64(tile).unwrap());
            }
            let expected: Vec<f64> = expected.iter().map(|&v| v as f64).collect();
            assert_eq!(got, expected, "shared markers {shared:x?}");
        }
    }

    #[test]
    fn jpeg_shared_tables_decode_whole_file() {
        for tiled in [true, false] {
            for shared in JPEG_TABLE_MODES {
                let (buf, expected) = shared_tables_tiff(tiled, shared);
                let got = GeoTiff::from_bytes(&buf).unwrap().read_band_u8(0).unwrap();
                assert_eq!(got, expected, "tiled {tiled}, shared markers {shared:x?}");
            }
        }
    }

    #[test]
    fn webp_u8_roundtrip() {
        let w = 64u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = (i % 251) as u8;
                [v, v.wrapping_add(23), v.wrapping_add(47)]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 3)
            .compression(Compression::WebP)
            .jpeg_quality(72)
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert_eq!(tiff.compression(), Compression::WebP);
        assert_eq!(tiff.band_count(), 3);
        let read_r = tiff.read_band_u8(0).unwrap();
        let read_g = tiff.read_band_u8(1).unwrap();
        let read_b = tiff.read_band_u8(2).unwrap();
        assert_eq!(read_r.len(), (w * h) as usize);
        assert_eq!(read_g.len(), (w * h) as usize);
        assert_eq!(read_b.len(), (w * h) as usize);
    }

    #[test]
    fn webp_u8_bigtiff_roundtrip() {
        let w = 128u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 5) % 256) as u8;
                [v, v.wrapping_add(31), v.wrapping_add(63)]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 3)
            .bigtiff(true)
            .compression(Compression::WebP)
            .jpeg_quality(85)
            .layout(super::super::writer::WriteLayout::Tiled { tile_width: 32, tile_height: 32 })
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert!(tiff.is_bigtiff);
        assert_eq!(tiff.compression(), Compression::WebP);
        assert_eq!(tiff.band_count(), 3);
        let read_back = tiff.read_band_u8(0).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
    }

    #[test]
    fn webp_u8_rgba_roundtrip() {
        let w = 64u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 7) % 256) as u8;
                [v, v.wrapping_add(29), v.wrapping_add(61), 200]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 4)
            .compression(Compression::WebP)
            .jpeg_quality(80)
            .layout(super::super::writer::WriteLayout::Tiled { tile_width: 32, tile_height: 32 })
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert_eq!(tiff.compression(), Compression::WebP);
        assert_eq!(tiff.band_count(), 4);

        let read_r = tiff.read_band_u8(0).unwrap();
        let read_a = tiff.read_band_u8(3).unwrap();
        assert_eq!(read_r.len(), (w * h) as usize);
        assert_eq!(read_a.len(), (w * h) as usize);
    }

    #[test]
    fn jpegxl_u8_roundtrip() {
        let w = 64u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = (i % 251) as u8;
                [v, v.wrapping_add(13), v.wrapping_add(27)]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 3)
            .compression(Compression::JpegXl)
            .jpeg_quality(84)
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert_eq!(tiff.compression(), Compression::JpegXl);
        assert_eq!(tiff.band_count(), 3);
        let read_r = tiff.read_band_u8(0).unwrap();
        let read_g = tiff.read_band_u8(1).unwrap();
        let read_b = tiff.read_band_u8(2).unwrap();
        assert_eq!(read_r.len(), (w * h) as usize);
        assert_eq!(read_g.len(), (w * h) as usize);
        assert_eq!(read_b.len(), (w * h) as usize);
        // Verify decoded samples span the full 0..=255 range (not collapsed to 0/1).
        let max_r = *read_r.iter().max().unwrap();
        assert!(max_r > 200, "JPEG-XL decoded max red channel too low: {max_r}");
        let mean_abs_err: f64 = read_r
            .iter()
            .enumerate()
            .map(|(i, &got)| (got as f64 - (i % 251) as f64).abs())
            .sum::<f64>()
            / read_r.len() as f64;
        assert!(mean_abs_err < 15.0, "JPEG-XL decoded error too large: {mean_abs_err}");
    }

    #[test]
    fn jpegxl_u8_bigtiff_roundtrip() {
        let w = 128u32;
        let h = 64u32;
        let data: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                let v = ((i * 9) % 256) as u8;
                [v, v.wrapping_add(33), v.wrapping_add(67), 220]
            })
            .collect();

        let file = NamedTempFile::new().unwrap();
        let path = file.path();

        GeoTiffWriter::new(w, h, 4)
            .bigtiff(true)
            .compression(Compression::JpegXl)
            .jpeg_quality(90)
            .layout(super::super::writer::WriteLayout::Tiled { tile_width: 32, tile_height: 32 })
            .write_u8(path, &data)
            .unwrap();

        let tiff = GeoTiff::open(path).unwrap();
        assert!(tiff.is_bigtiff);
        assert_eq!(tiff.compression(), Compression::JpegXl);
        assert_eq!(tiff.band_count(), 4);
        let read_back = tiff.read_band_u8(3).unwrap();
        assert_eq!(read_back.len(), (w * h) as usize);
        assert!(read_back.iter().all(|&v| v > 180), "JPEG-XL alpha channel collapsed: {:?}", &read_back[..8]);
    }

    #[test]
    fn integer_roundtrip_i8_u32_i32() {
        let file_i8 = NamedTempFile::new().unwrap();
        let path_i8 = file_i8.path();
        let data_i8: Vec<i8> = vec![-128, -5, -1, 0, 1, 5, 12, 127];
        GeoTiffWriter::new(4, 2, 1)
            .write_i8(path_i8, &data_i8)
            .unwrap();
        let tiff_i8 = GeoTiff::open(path_i8).unwrap();
        assert_eq!(tiff_i8.read_band_i8(0).unwrap(), data_i8);

        let file_u32 = NamedTempFile::new().unwrap();
        let path_u32 = file_u32.path();
        let data_u32: Vec<u32> = vec![0, 1, 255, 65_535, 100_000, 1_000_000, u32::MAX - 1, u32::MAX];
        GeoTiffWriter::new(4, 2, 1)
            .write_u32(path_u32, &data_u32)
            .unwrap();
        let tiff_u32 = GeoTiff::open(path_u32).unwrap();
        assert_eq!(tiff_u32.read_band_u32(0).unwrap(), data_u32);

        let file_i32 = NamedTempFile::new().unwrap();
        let path_i32 = file_i32.path();
        let data_i32: Vec<i32> = vec![i32::MIN, -1_000_000, -32_768, -1, 0, 1, 32_767, i32::MAX];
        GeoTiffWriter::new(4, 2, 1)
            .write_i32(path_i32, &data_i32)
            .unwrap();
        let tiff_i32 = GeoTiff::open(path_i32).unwrap();
        assert_eq!(tiff_i32.read_band_i32(0).unwrap(), data_i32);

        let file_u64 = NamedTempFile::new().unwrap();
        let path_u64 = file_u64.path();
        let data_u64: Vec<u64> = vec![0, 1, 255, 65_535, 1_000_000, 9_007_199_254_740_991, u64::MAX - 1, u64::MAX];
        GeoTiffWriter::new(4, 2, 1)
            .write_u64(path_u64, &data_u64)
            .unwrap();
        let tiff_u64 = GeoTiff::open(path_u64).unwrap();
        assert_eq!(tiff_u64.read_band_u64(0).unwrap(), data_u64);

        let file_i64 = NamedTempFile::new().unwrap();
        let path_i64 = file_i64.path();
        let data_i64: Vec<i64> = vec![i64::MIN, -9_007_199_254_740_991, -1_000_000, -1, 0, 1, 9_007_199_254_740_991, i64::MAX];
        GeoTiffWriter::new(4, 2, 1)
            .write_i64(path_i64, &data_i64)
            .unwrap();
        let tiff_i64 = GeoTiff::open(path_i64).unwrap();
        assert_eq!(tiff_i64.read_band_i64(0).unwrap(), data_i64);
    }

    // ── Header parsing from a directory that sits past the pixel data ─────────

    /// A 512x512 tiled f32 GeoTIFF, the layout `parse_cog_layout` accepts.
    fn make_tiled_tiff() -> Vec<u8> {
        use super::super::writer::WriteLayout;
        let data: Vec<f32> = (0..512 * 512).map(|i| i as f32).collect();
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        GeoTiffWriter::new(512, 512, 1)
            .layout(WriteLayout::Tiled { tile_width: 256, tile_height: 256 })
            .compression(Compression::Deflate)
            .sample_format(SampleFormat::IeeeFloat)
            .geo_transform(GeoTransform::north_up(0.0, 1.0, 512.0, -1.0))
            .epsg(4326)
            .write_f32_to_writer(&mut cursor, &data)
            .unwrap();
        cursor.into_inner()
    }

    /// Rebuild `orig` (a single-IFD classic little-endian TIFF) with everything
    /// after the 8-byte header pushed `pad` bytes further into the file, so the
    /// directory ends up past a front-of-file prefix. That is the layout GDAL and
    /// libtiff write by default, and the one the reporter's file in GeoLibre#1743
    /// has. Every absolute offset moves by the same `pad`, so the IFD, its value
    /// arrays and the tile offsets all stay consistent.
    fn push_directory_back(orig: &[u8], pad: usize) -> Vec<u8> {
        fn rd(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
        /// Add `pad` to the 32-bit offset stored at `o`.
        fn bump(b: &mut [u8], o: usize, pad: u32) {
            let v = rd(b, o) + pad;
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }

        let pad32 = pad as u32;
        let mut out = Vec::with_capacity(orig.len() + pad);
        out.extend_from_slice(&orig[..4]);
        out.extend_from_slice(&(rd(orig, 4) + pad32).to_le_bytes());
        out.resize(8 + pad, 0); // the gap: pixel data in a real file, never read as header
        out.extend_from_slice(&orig[8..]);

        let ifd = rd(&out, 4) as usize;
        let n = u16::from_le_bytes(out[ifd..ifd + 2].try_into().unwrap()) as usize;
        for i in 0..n {
            let e = ifd + 2 + i * 12;
            let tag_code = u16::from_le_bytes(out[e..e + 2].try_into().unwrap());
            let type_code = u16::from_le_bytes(out[e + 2..e + 4].try_into().unwrap());
            let count = rd(&out, e + 4) as usize;
            let type_size = DataType::from_u16(type_code).map(|t| t.byte_size()).unwrap_or(0);
            let inline = type_size * count <= 4;
            // Where the tag's values live: in the entry itself, or out of line.
            let values = if inline { e + 8 } else { rd(&out, e + 8) as usize + pad };
            if !inline {
                bump(&mut out, e + 8, pad32);
            }
            // Tile offsets point at the pixel data, which moved by `pad` as well.
            if tag_code == tag::TileOffsets {
                for k in 0..count {
                    bump(&mut out, values + k * 4, pad32);
                }
            }
        }
        let next = ifd + 2 + n * 12;
        if rd(&out, next) != 0 {
            bump(&mut out, next, pad32);
        }
        out
    }

    #[test]
    fn front_prefix_cannot_reach_a_trailing_directory() {
        let buf = push_directory_back(&make_tiled_tiff(), 4 << 20);
        // The prefix holds the file header but not the directory 4 MB later, which
        // is exactly how GeoLibre#1743 failed: an opaque short-read, not a hint.
        assert!(GeoTiff::parse_cog_layout(&buf[..64 << 10]).is_err());
        assert_eq!(GeoTiff::first_ifd_offset(&buf).unwrap(), 8 + (4 << 20));
    }

    #[test]
    fn windowed_parse_reads_a_trailing_directory() {
        let buf = push_directory_back(&make_tiled_tiff(), 4 << 20);
        let ifd = GeoTiff::first_ifd_offset(&buf).unwrap() as usize;
        let windowed =
            GeoTiff::parse_cog_layout_windowed(&buf[..1024], ifd as u64, &buf[ifd..]).unwrap();
        // Same layout as parsing the whole file, from ~1 KB + the tail.
        let whole = GeoTiff::parse_cog_layout(&buf).unwrap();
        assert_eq!(windowed.levels.len(), whole.levels.len());
        assert_eq!(windowed.epsg, Some(4326));
        let lv = &windowed.levels[0];
        assert_eq!((lv.width, lv.height), (512, 512));
        assert_eq!((lv.tile_width, lv.tile_height), (256, 256));
        assert_eq!(lv.tile_offsets, whole.levels[0].tile_offsets);
        assert_eq!(lv.tile_byte_counts, whole.levels[0].tile_byte_counts);
    }

    #[test]
    fn windowed_parse_names_the_offset_it_still_needs() {
        let buf = push_directory_back(&make_tiled_tiff(), 4 << 20);
        let ifd = GeoTiff::first_ifd_offset(&buf).unwrap() as usize;
        // A tail that starts after the directory leaves a hole the parser walks into.
        let short = ifd + 64;
        let err = GeoTiff::parse_cog_layout_windowed(&buf[..1024], short as u64, &buf[short..])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("need more header bytes at offset"),
            "expected an actionable offset, got: {err}"
        );
    }

    #[test]
    fn a_front_loaded_directory_still_parses_from_the_prefix_alone() {
        // A COG keeps its IFD at the front; the windowed path must not regress it.
        let buf = make_tiled_tiff();
        assert_eq!(GeoTiff::first_ifd_offset(&buf).unwrap(), 8);
        let layout = GeoTiff::parse_cog_layout(&buf).unwrap();
        assert_eq!(layout.levels.len(), 1);
        assert_eq!(layout.levels[0].width, 512);
    }

    /// Build a minimal classic big-endian ("MM") TIFF: one uncompressed strip
    /// holding `sample_bytes` (already in big-endian order), a
    /// `GDAL_NODATA` tag, and nothing else.
    ///
    /// Motorola TIFFs are rare from GDAL (which only writes `II`) but geotiff.js
    /// emits them for every file it writes, and `GeoTiffWriter` only writes
    /// little-endian, so the fixture has to be assembled by hand.
    fn make_big_endian_tiff(
        width: u32,
        height: u32,
        bits_per_sample: u16,
        sample_format: SampleFormat,
        sample_bytes: &[u8],
        nodata: &str,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MM");
        out.extend_from_slice(&42u16.to_be_bytes());
        let ifd_offset_at = out.len();
        out.extend_from_slice(&0u32.to_be_bytes()); // patched once the IFD is placed

        let strip_offset = out.len() as u32;
        out.extend_from_slice(sample_bytes);

        let nodata_offset = out.len() as u32;
        out.extend_from_slice(nodata.as_bytes());
        out.push(0); // TIFF ASCII fields are NUL-terminated
        if out.len() % 2 == 1 {
            out.push(0);
        }

        let ifd_offset = out.len() as u32;
        out[ifd_offset_at..ifd_offset_at + 4].copy_from_slice(&ifd_offset.to_be_bytes());

        // A SHORT that fits inline sits in the FIRST two bytes of the 4-byte
        // value field in a big-endian file, not the last.
        let short = |code: u16, value: u16| -> Vec<u8> {
            let mut e = Vec::with_capacity(12);
            e.extend_from_slice(&code.to_be_bytes());
            e.extend_from_slice(&3u16.to_be_bytes()); // SHORT
            e.extend_from_slice(&1u32.to_be_bytes());
            e.extend_from_slice(&value.to_be_bytes());
            e.extend_from_slice(&[0, 0]);
            e
        };
        let long = |code: u16, value: u32| -> Vec<u8> {
            let mut e = Vec::with_capacity(12);
            e.extend_from_slice(&code.to_be_bytes());
            e.extend_from_slice(&4u16.to_be_bytes()); // LONG
            e.extend_from_slice(&1u32.to_be_bytes());
            e.extend_from_slice(&value.to_be_bytes());
            e
        };
        let ascii = |code: u16, count: u32, offset: u32| -> Vec<u8> {
            let mut e = Vec::with_capacity(12);
            e.extend_from_slice(&code.to_be_bytes());
            e.extend_from_slice(&2u16.to_be_bytes()); // ASCII
            e.extend_from_slice(&count.to_be_bytes());
            e.extend_from_slice(&offset.to_be_bytes());
            e
        };

        // Entries must be written in ascending tag order.
        let entries = vec![
            long(tag::ImageWidth, width),
            long(tag::ImageLength, height),
            short(tag::BitsPerSample, bits_per_sample),
            short(tag::Compression, 1), // none
            short(tag::PhotometricInterpretation, 1), // min-is-black
            long(tag::StripOffsets, strip_offset),
            short(tag::SamplesPerPixel, 1),
            long(tag::RowsPerStrip, height),
            long(tag::StripByteCounts, sample_bytes.len() as u32),
            short(tag::PlanarConfiguration, 1), // chunky
            short(tag::SampleFormat, sample_format.tag_value()),
            ascii(tag::GdalNodata, nodata.len() as u32 + 1, nodata_offset),
        ];
        out.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        for entry in entries {
            out.extend_from_slice(&entry);
        }
        out.extend_from_slice(&0u32.to_be_bytes()); // no next IFD
        out
    }

    /// A little-endian, uncompressed, 3-band Int16 GeoTIFF stored the way GDAL
    /// writes `INTERLEAVE=BAND`: every block of band 0, then band 1, then band 2.
    /// `block` is the strip or tile size; tiles are padded to full size.
    fn make_planar_tiff(w: usize, h: usize, block: (usize, usize), tiled: bool, predictor: u16, bands: &[Vec<i16>]) -> Vec<u8> {
        let (bw, bh) = block;
        let mut out = b"II\x2a\x00\x00\x00\x00\x00".to_vec();
        let (mut offsets, mut counts) = (Vec::new(), Vec::new());
        for band in bands {
            for y0 in (0..h).step_by(bh) {
                for x0 in (0..w).step_by(bw) {
                    offsets.push(out.len() as u32);
                    let rows = if tiled { bh } else { bh.min(h - y0) };
                    for y in y0..y0 + rows {
                        let mut prev = 0i16;
                        for x in x0..x0 + bw {
                            let v = if x < w && y < h { band[y * w + x] } else { 0 };
                            let stored = if predictor == 2 { v.wrapping_sub(prev) } else { v };
                            out.extend_from_slice(&stored.to_le_bytes());
                            prev = v;
                        }
                    }
                    counts.push(out.len() as u32 - offsets[offsets.len() - 1]);
                }
            }
        }

        let mut array = |values: &[u32]| {
            let at = out.len() as u32;
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            at
        };
        let (offsets_at, counts_at) = (array(&offsets), array(&counts));
        let bits_at = array(&[16 | 16 << 16, 16]); // three SHORTs, padded
        let format_at = array(&[2 | 2 << 16, 2]);

        let n = offsets.len() as u32;
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        // Entries must be written in ascending tag order.
        let mut entries = vec![
            (tag::ImageWidth, LONG, 1, w as u32),
            (tag::ImageLength, LONG, 1, h as u32),
            (tag::BitsPerSample, SHORT, 3, bits_at),
            (tag::Compression, SHORT, 1, 1),
            (tag::PhotometricInterpretation, SHORT, 1, 1),
        ];
        if !tiled {
            entries.push((tag::StripOffsets, LONG, n, offsets_at));
        }
        entries.push((tag::SamplesPerPixel, SHORT, 1, 3));
        if !tiled {
            entries.push((tag::RowsPerStrip, LONG, 1, bh as u32));
            entries.push((tag::StripByteCounts, LONG, n, counts_at));
        }
        entries.push((tag::PlanarConfiguration, SHORT, 1, 2));
        entries.push((tag::Predictor, SHORT, 1, predictor as u32));
        if tiled {
            entries.push((tag::TileWidth, LONG, 1, bw as u32));
            entries.push((tag::TileLength, LONG, 1, bh as u32));
            entries.push((tag::TileOffsets, LONG, n, offsets_at));
            entries.push((tag::TileByteCounts, LONG, n, counts_at));
        }
        entries.push((tag::SampleFormat, SHORT, 3, format_at));

        let ifd_at = out.len() as u32;
        out[4..8].copy_from_slice(&ifd_at.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (code, kind, count, value) in entries {
            out.extend_from_slice(&code.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
        out
    }

    #[test]
    fn planar_bands_are_read_from_their_own_strips_and_tiles() {
        // 20 x 21 is not a multiple of either block size, so both the short last
        // strip and the padded edge tiles are exercised.
        let (w, h) = (20usize, 21usize);
        let bands: Vec<Vec<i16>> = (0..3i16)
            .map(|b| (0..(w * h) as i16).map(|i| (b + 1) * 1000 - i * (b + 1)).collect())
            .collect();
        let interleaved: Vec<f64> =
            (0..w * h).flat_map(|p| bands.iter().map(move |b| b[p] as f64)).collect();

        for (block, tiled) in [((w, 8), false), ((16, 16), true)] {
            for predictor in [1, 2] {
                let tiff = make_planar_tiff(w, h, block, tiled, predictor, &bands);
                let reader = GeoTiff::from_bytes(&tiff).unwrap();
                for (i, band) in bands.iter().enumerate() {
                    assert_eq!(
                        &reader.read_band_i16(i).unwrap(), band,
                        "band {i}, tiled={tiled}, predictor={predictor}"
                    );
                }
                assert_eq!(
                    reader.read_all_f64().unwrap(), interleaved,
                    "tiled={tiled}, predictor={predictor}"
                );
            }
        }
    }

    #[test]
    fn planar_file_missing_a_plane_is_an_error() {
        // Header says 3 bands but the strip arrays only cover two of them.
        let bands = vec![vec![1i16; 16], vec![2i16; 16]];
        let tiff = make_planar_tiff(4, 4, (4, 2), false, 1, &bands);
        let reader = GeoTiff::from_bytes(&tiff).unwrap();
        assert_eq!(reader.read_band_i16(1).unwrap(), bands[1]);
        assert!(reader.read_band_i16(2).is_err());
        assert!(reader.read_all_f64().is_err());
    }

    /// Overwrite the stored byte count of one strip or tile.
    fn set_block_byte_count(tiff: &mut [u8], code: u16, index: usize, count: u32) {
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        let ifd = u32_at(tiff, 4);
        let n = u16::from_le_bytes([tiff[ifd], tiff[ifd + 1]]) as usize;
        let entry = (0..n)
            .map(|i| ifd + 2 + i * 12)
            .find(|&e| u16::from_le_bytes([tiff[e], tiff[e + 1]]) == code)
            .unwrap();
        let at = u32_at(tiff, entry + 8) + index * 4;
        tiff[at..at + 4].copy_from_slice(&count.to_le_bytes());
    }

    #[test]
    fn short_uncompressed_blocks_are_an_error_and_empty_ones_read_as_zeros() {
        let bands: Vec<Vec<i16>> = (1..4i16).map(|b| vec![b; 16 * 16]).collect();
        for (block, tiled, code) in [
            ((16, 8), false, tag::StripByteCounts),
            ((16, 16), true, tag::TileByteCounts),
        ] {
            let tiff = make_planar_tiff(16, 16, block, tiled, 1, &bands);
            // The first block of band 1.
            let index = if tiled { 1 } else { 2 };

            let mut short = tiff.clone();
            set_block_byte_count(&mut short, code, index, 100);
            let reader = GeoTiff::from_bytes(&short).unwrap();
            assert!(reader.read_band_i16(1).is_err(), "tiled={tiled}");
            assert!(reader.read_all_f64().is_err(), "tiled={tiled}");
            assert_eq!(reader.read_band_i16(2).unwrap(), bands[2], "tiled={tiled}");

            // `SPARSE_OK` files store unwritten blocks with a byte count of 0.
            let mut sparse = tiff;
            set_block_byte_count(&mut sparse, code, index, 0);
            let reader = GeoTiff::from_bytes(&sparse).unwrap();
            let band = reader.read_band_i16(1).unwrap();
            assert_eq!(band.len(), 256);
            assert_eq!((band[0], band[255]), (0, if tiled { 0 } else { 2 }));
        }
    }

    /// A copy of `tiff` with the first value of a tag's IFD entry overwritten.
    fn with_tag_value(tiff: &[u8], code: u16, value: u32) -> Vec<u8> {
        let mut out = tiff.to_vec();
        let ifd = u32::from_le_bytes(out[4..8].try_into().unwrap()) as usize;
        let n = u16::from_le_bytes([out[ifd], out[ifd + 1]]) as usize;
        let entry = (0..n)
            .map(|i| ifd + 2 + i * 12)
            .find(|&e| u16::from_le_bytes([out[e], out[e + 1]]) == code)
            .unwrap();
        out[entry + 8..entry + 12].copy_from_slice(&value.to_le_bytes());
        out
    }

    /// Re-store every block of an uncompressed test file with `codec`, dropping
    /// `cut` bytes from the end of each block before compressing it.
    fn recompress(tiff: &[u8], codec: Compression, code: (u16, u16), cut: usize) -> Vec<u8> {
        let mut out = with_tag_value(tiff, tag::Compression, codec.tag_value() as u32);
        let ifd = u32::from_le_bytes(out[4..8].try_into().unwrap()) as usize;
        let n = u16::from_le_bytes([out[ifd], out[ifd + 1]]) as usize;
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        let array = |b: &[u8], code: u16| {
            let e = (0..n)
                .map(|i| ifd + 2 + i * 12)
                .find(|&e| u16::from_le_bytes([b[e], b[e + 1]]) == code)
                .unwrap();
            (u32_at(b, e + 8), u32_at(b, e + 4))
        };
        let ((offsets, blocks), (counts, _)) = (array(&out, code.0), array(&out, code.1));
        for i in 0..blocks {
            let (at, len) = (u32_at(&out, offsets + i * 4), u32_at(&out, counts + i * 4));
            let packed = compression::compress(codec, &out[at..at + len - cut]).unwrap();
            let new_at = out.len() as u32;
            out[offsets + i * 4..offsets + i * 4 + 4].copy_from_slice(&new_at.to_le_bytes());
            out[counts + i * 4..counts + i * 4 + 4].copy_from_slice(&(packed.len() as u32).to_le_bytes());
            out.extend_from_slice(&packed);
        }
        out
    }

    #[test]
    fn compressed_blocks_that_decode_short_are_an_error_and_empty_ones_are_filled() {
        let bands: Vec<Vec<i16>> = (1..4i16).map(|b| vec![b; 16 * 16]).collect();
        for codec in [Compression::Deflate, Compression::Lzw, Compression::PackBits] {
            for (tiled, codes) in [
                (false, (tag::StripOffsets, tag::StripByteCounts)),
                (true, (tag::TileOffsets, tag::TileByteCounts)),
            ] {
                for predictor in [1, 2] {
                    let label = format!("{codec:?}, tiled={tiled}, predictor={predictor}");
                    let plain = make_planar_tiff(16, 16, (16, 16), tiled, predictor, &bands);

                    let mut good = recompress(&plain, codec, codes, 0);
                    let reader = GeoTiff::from_bytes(&good).unwrap();
                    assert_eq!(reader.read_band_i16(1).unwrap(), bands[1], "{label}");

                    set_block_byte_count(&mut good, codes.1, 1, 0);
                    let reader = GeoTiff::from_bytes(&good).unwrap();
                    assert_eq!(reader.read_band_i16(1).unwrap(), vec![0; 256], "{label}");
                    assert_eq!(reader.read_band_i16(2).unwrap(), bands[2], "{label}");

                    // Whole rows missing, part of a row missing, and nearly all of it.
                    for cut in [32, 7, 511] {
                        let short = recompress(&plain, codec, codes, cut);
                        let reader = GeoTiff::from_bytes(&short).unwrap();
                        assert!(reader.read_band_i16(1).is_err(), "{label}, cut={cut}");
                        assert!(reader.read_all_f64().is_err(), "{label}, cut={cut}");
                    }
                }
            }
        }
    }

    #[test]
    fn huge_tile_size_in_a_tiny_file_does_not_panic() {
        // The image stays 16 x 16, so only the tile buffers are oversized. An
        // empty tile needs none, and a stored one is far too short.
        let bands = vec![vec![7i16; 16 * 16]; 3];
        let plain = make_planar_tiff(16, 16, (16, 16), true, 1, &bands);
        let codes = (tag::TileOffsets, tag::TileByteCounts);
        for codec in [Compression::None, Compression::Deflate, Compression::Lzw, Compression::PackBits] {
            let tiff = recompress(&plain, codec, codes, 0);
            let tiff = with_tag_value(&tiff, tag::TileWidth, 0x7fff_fff0);
            let mut tiff = with_tag_value(&tiff, tag::TileLength, 0x7fff_fff0);
            assert!(GeoTiff::from_bytes(&tiff).unwrap().read_band_i16(0).is_err(), "{codec:?}");
            set_block_byte_count(&mut tiff, codes.1, 0, 0);
            assert_eq!(GeoTiff::from_bytes(&tiff).unwrap().read_band_i16(0).unwrap(), vec![0; 256], "{codec:?}");
        }
    }

    #[test]
    fn fill_sample_encodes_nodata_only_when_the_type_holds_it() {
        let (le, be) = (ByteOrder::LittleEndian, ByteOrder::BigEndian);
        assert_eq!(f64_to_sample(-9999.0, SampleFormat::Int, 2, le), Some((-9999i16).to_le_bytes().to_vec()));
        assert_eq!(f64_to_sample(-9999.0, SampleFormat::IeeeFloat, 4, be), Some((-9999f32).to_be_bytes().to_vec()));
        assert_eq!(f64_to_sample(-9999.0, SampleFormat::Uint, 1, le), None);
        assert_eq!(f64_to_sample(f64::NAN, SampleFormat::Int, 2, le), None);
        let mut out = vec![9u8];
        fill_samples(&mut out, &[1, 2], 2);
        assert_eq!(out, [9, 1, 2, 1, 2]);
    }

    #[test]
    fn short_strip_of_an_interleaved_file_is_an_error() {
        // Relabelling a planar file as interleaved leaves its only strip row with
        // a third of the bytes it needs. This used to panic.
        let mut tiff = make_planar_tiff(6, 1, (6, 1), false, 1, &[vec![0; 6], vec![0; 6], vec![0; 6]]);
        let ifd = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
        let n = u16::from_le_bytes([tiff[ifd], tiff[ifd + 1]]) as usize;
        let planar = (0..n)
            .map(|i| ifd + 2 + i * 12)
            .find(|&e| u16::from_le_bytes([tiff[e], tiff[e + 1]]) == tag::PlanarConfiguration)
            .unwrap();
        tiff[planar + 8] = 1;
        let reader = GeoTiff::from_bytes(&tiff).unwrap();
        assert!(reader.read_band_i16(2).is_err());
    }

    #[test]
    fn planar_tiles_are_rejected_for_range_streaming() {
        // `CogLevel` addresses one tile per grid cell, which holds a single band
        // here, so streaming it as pixel-interleaved would mix up the pixels.
        let bands = vec![vec![7i16; 16 * 16]; 3];
        let tiff = make_planar_tiff(16, 16, (16, 16), true, 1, &bands);
        let err = GeoTiff::parse_cog_layout(&tiff).unwrap_err().to_string();
        assert!(err.contains("INTERLEAVE=BAND"), "{err}");
    }

    #[test]
    fn big_endian_float32_samples_are_not_byte_swapped() {
        // The reporting case (opengeos/GeoLibre#2410): a Float32 raster whose
        // padding is the -9999 GDAL_NODATA sentinel. Read as little-endian the
        // sentinel decodes as ~5.5e-39 and no pixel matches `no_data()` any
        // more, so nothing downstream can mask it.
        let values: Vec<f32> = vec![-9999.0, 0.5, 1.5, 2.5, 3.5, -9999.0, 5.5, 6.5,
                                    7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5];
        let mut bytes = Vec::new();
        for v in &values {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        let tiff = make_big_endian_tiff(4, 4, 32, SampleFormat::IeeeFloat, &bytes, "-9999");

        let reader = GeoTiff::from_bytes(&tiff).unwrap();
        assert_eq!(reader.byte_order(), ByteOrder::BigEndian);
        assert_eq!(reader.no_data(), Some(-9999.0));
        assert_eq!(reader.read_band_f32(0).unwrap(), values);
        assert_eq!(
            reader.read_all_f64().unwrap(),
            values.iter().map(|v| *v as f64).collect::<Vec<f64>>()
        );
        // The sentinel survives as itself, which is what keeps nodata maskable.
        assert_eq!(reader.read_all_f64().unwrap()[0], reader.no_data().unwrap());
    }

    #[test]
    fn big_endian_uint16_samples_are_not_byte_swapped() {
        // Integer samples go through the same per-type readers, so cover one.
        let values: Vec<u16> = vec![0, 1, 256, 4095, 65535, 32768, 7, 300, 12];
        let mut bytes = Vec::new();
        for v in &values {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        let tiff = make_big_endian_tiff(3, 3, 16, SampleFormat::Uint, &bytes, "0");

        let reader = GeoTiff::from_bytes(&tiff).unwrap();
        assert_eq!(reader.read_band_u16(0).unwrap(), values);
        assert_eq!(
            reader.read_all_f64().unwrap(),
            values.iter().map(|v| *v as f64).collect::<Vec<f64>>()
        );
    }

    #[test]
    fn hostile_tiff_cyclic_ifd_and_huge_counts_error_cleanly() {
        // 1) Classic TIFF whose first IFD points back to itself (cycle at offset 8).
        let mut cyclic = Vec::new();
        cyclic.extend_from_slice(b"II");
        cyclic.extend_from_slice(&42u16.to_le_bytes());
        cyclic.extend_from_slice(&8u32.to_le_bytes());
        cyclic.extend_from_slice(&0u16.to_le_bytes()); // 0 entries
        cyclic.extend_from_slice(&8u32.to_le_bytes()); // next_ifd_offset == 8 (cycle)
        let err = GeoTiff::parse_cog_layout(&cyclic).unwrap_err().to_string();
        assert!(err.contains("cyclic"), "expected cycle error, got: {err}");

        // 2) Classic TIFF with a single ASCII tag claiming 0x7fff_ffff bytes.
        let mut oom_tag = Vec::new();
        oom_tag.extend_from_slice(b"II");
        oom_tag.extend_from_slice(&42u16.to_le_bytes());
        oom_tag.extend_from_slice(&8u32.to_le_bytes());
        oom_tag.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        oom_tag.extend_from_slice(&270u16.to_le_bytes()); // ImageDescription
        oom_tag.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        oom_tag.extend_from_slice(&0x7fff_ffffu32.to_le_bytes()); // huge count
        oom_tag.extend_from_slice(&26u32.to_le_bytes()); // offset
        oom_tag.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        assert!(GeoTiff::from_bytes(&oom_tag).is_err());
    }

    #[test]
    fn zero_tile_width_and_zero_bps_return_errors_instead_of_panicking() {
        // Minimal classic TIFF with TileWidth = 0.
        let build = |tw: u32, bps: u16| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"II");
            out.extend_from_slice(&42u16.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            let entries: [(u16, u16, u32, u32); 6] = [
                (256, 4, 1, 16),      // ImageWidth
                (257, 4, 1, 16),      // ImageLength
                (258, 3, 1, bps as u32), // BitsPerSample
                (322, 4, 1, tw),      // TileWidth
                (323, 4, 1, 16),      // TileLength
                (324, 4, 1, 0),       // TileOffsets
            ];
            out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out
        };
        assert!(GeoTiff::from_bytes(&build(0, 8)).is_err());
        assert!(GeoTiff::from_bytes(&build(16, 0)).is_err());
    }

    #[test]
    fn gdal_metadata_non_nodata_numbers_are_not_misread_as_nodata() {
        let build_with_meta = |meta: &str| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"II");
            out.extend_from_slice(&42u16.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            let mut meta_bytes = meta.as_bytes().to_vec();
            meta_bytes.push(0);
            let entries_count: u16 = 7;
            let data_start: u32 = 8 + 2 + (entries_count as u32) * 12 + 4;
            let pixel_offset = data_start;
            let meta_offset = data_start + 4;
            let entries: [(u16, u16, u32, u32); 7] = [
                (256, 4, 1, 2),                            // ImageWidth
                (257, 4, 1, 2),                            // ImageLength
                (258, 3, 1, 8),                            // BitsPerSample
                (273, 4, 1, pixel_offset),                 // StripOffsets
                (278, 4, 1, 2),                            // RowsPerStrip
                (279, 4, 1, 4),                            // StripByteCounts
                (42112, 2, meta_bytes.len() as u32, meta_offset), // GdalMetadata
            ];
            out.extend_from_slice(&entries_count.to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&[1u8, 2, 3, 4]);
            out.extend_from_slice(&meta_bytes);
            out
        };

        let date_tif = build_with_meta(
            "<GDALMetadata><Item name=\"DATE\">2024 01 15</Item></GDALMetadata>",
        );
        assert_eq!(GeoTiff::from_bytes(&date_tif).unwrap().no_data(), None);

        let nd_tif = build_with_meta(
            "<GDALMetadata><Item name=\"NODATA\">-9999</Item></GDALMetadata>",
        );
        assert_eq!(GeoTiff::from_bytes(&nd_tif).unwrap().no_data(), Some(-9999.0));
    }

    #[test]
    fn geo_ascii_params_non_ascii_bytes_do_not_panic() {
        // Multi-byte UTF-8 sequence where byte index 1 lands mid-character.
        let dir = [1u16, 1, 0, 1, 1026, 34737, 2, 1];
        let ascii = "\u{00e9}abc|"; // "é" is 2 UTF-8 bytes; offset=1 is mid-char
        let gk = GeoKeyDirectory::parse(&dir, &[], ascii).unwrap();
        assert_eq!(gk.entries.len(), 1);
    }

    #[test]
    fn streaming_geotiff_reads_tiled_and_stripped_windows_and_all_bands() {
        // 3-band 64x48 u16 raster written as tiled COG with Predictor 2 + Zstd
        let (w, h, bands) = (64u32, 48u32, 3usize);
        let mut pixels = Vec::with_capacity((w * h) as usize * bands);
        for y in 0..h {
            for x in 0..w {
                pixels.push((x + y * 100) as u16);
                pixels.push((1000 + x * 2 + y) as u16);
                pixels.push((2000 + y * 3) as u16);
            }
        }

        let cog_bytes = crate::CogWriter::new(w, h, bands as u16)
            .compression(Compression::Zstd)
            .predictor(crate::compression::PREDICTOR_HORIZONTAL)
            .tile_size(32)
            .write_u16_to_vec(&pixels)
            .unwrap();

        // Single-pass multi-band read matches per-band read
        let tiff = GeoTiff::from_bytes(&cog_bytes).unwrap();
        let all_bands = tiff.read_all_bands_bytes().unwrap();
        assert_eq!(all_bands.len(), 3);
        assert_eq!(all_bands[1], tiff.read_band_bytes(1).unwrap());

        // Streaming windowed read across tile boundary (col 24..44, row 20..36)
        let mut stream = StreamingGeoTiff::from_reader(std::io::Cursor::new(&cog_bytes)).unwrap();
        let win_b1 = stream.read_window_f64(24, 20, 20, 16, 1).unwrap();
        assert_eq!(win_b1.len(), 20 * 16);
        for dy in 0..16u32 {
            for dx in 0..20u32 {
                let x = 24 + dx;
                let y = 20 + dy;
                let expected = (1000 + x * 2 + y) as f64;
                assert_eq!(win_b1[(dy * 20 + dx) as usize], expected);
            }
        }

        // Rotated ModelTransformationTag 4-corner bounding_box
        let rotated = GeoTransform::from_transformation_matrix(&[
            0.0, 10.0, 0.0, 100.0,
            -10.0, 0.0, 0.0, 200.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
        .unwrap();
        let bb = rotated.bounding_box(4, 2);
        assert_eq!(bb, BoundingBox::new(100.0, 160.0, 120.0, 200.0));
    }

    #[test]
    fn streaming_geotiff_rejects_oversized_byte_count_without_oom() {
        let mut tiled = crate::CogWriter::new(32, 32, 1)
            .tile_size(16)
            .write_u8_to_vec(&vec![7u8; 32 * 32])
            .unwrap();
        // Patch TileByteCounts[0] to 0x7FFF_FFFF (2 GiB) on a tiny file.
        set_block_byte_count(&mut tiled, tag::TileByteCounts, 0, 0x7fff_ffff);
        let mut stream = StreamingGeoTiff::from_reader(std::io::Cursor::new(&tiled)).unwrap();
        assert!(stream.read_window_bytes(0, 0, 16, 16, 0).is_err());

        // Also verify stripped layout rejects oversized StripByteCounts without OOM.
        let bands: Vec<Vec<i16>> = (1..4i16).map(|b| vec![b; 16 * 16]).collect();
        let mut stripped = make_planar_tiff(16, 16, (16, 8), false, 1, &bands);
        set_block_byte_count(&mut stripped, tag::StripByteCounts, 0, 0x7fff_ffff);
        let mut s_stream = StreamingGeoTiff::from_reader(std::io::Cursor::new(&stripped)).unwrap();
        assert!(s_stream.read_window_bytes(0, 0, 16, 8, 0).is_err());
    }
}
