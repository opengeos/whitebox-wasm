use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;
use rayon::prelude::*;
use kdtree::distance::squared_euclidean;
use kdtree::KdTree;
use wbcore::{PercentCoalescer, 
    parse_optional_output_path, parse_raster_path_arg, parse_vector_path_arg, IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH, LicenseTier, Tool,
    ToolArgs, ToolCategory, ToolContext, ToolError, ToolExample, ToolManifest, ToolMetadata,
    ToolParamDescriptor, ToolParamSchema, ToolParamSpec, ToolRunResult, ToolStability, ToolVectorGeometry,
};
use wbgeotiff::{ifd::{IfdValue, TiffReader}, tags::tag, GeoTiff};
use wbraster::{CrsInfo, DataType, Raster, RasterConfig, RasterFormat};
use wbvector::{Coord, FieldDef, FieldType, FieldValue, Geometry, GeometryType, Layer, Ring, VectorFormat};
use wbvector::memory_store as vector_memory_store;
use wbtopology::{
    from_wkb as topology_from_wkb, overlaps as topology_overlaps, to_wkb as topology_to_wkb,
    Geometry as TopologyGeometry, Polygon as TopologyPolygon, is_simple_linestring, is_valid_polygon,
    geometry_distance, coord_dist, Envelope as TopologyEnvelope, SpatialIndex,
    Coord as TopoCoord,
};

use crate::memory_store;

fn param_schema_map(entries: &[(&str, ToolParamSchema)]) -> BTreeMap<String, ToolParamSchema> {
    let mut map = BTreeMap::new();
    for (name, schema) in entries {
        map.insert((*name).to_string(), schema.clone());
    }
    map
}

pub fn data_tools_param_schemas(tool_id: &str) -> Option<BTreeMap<String, ToolParamSchema>> {
    match tool_id {
        "convert_nodata_to_zero" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "modify_nodata_value" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            ("new_value", ToolParamSchema::scalar_float()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "set_nodata_value" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            ("back_value", ToolParamSchema::scalar_float()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "remove_raster_polygon_holes" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            ("threshold", ToolParamSchema::scalar_float()),
            ("use_diagonals", ToolParamSchema::bool()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "raster_to_vector_points" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Point,
                }),
            ),
        ])),
        "raster_to_vector_lines" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Line,
                }),
            ),
        ])),
        "raster_to_vector_polygons" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_raster()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Polygon,
                }),
            ),
        ])),
        "vector_points_to_raster" => Some(param_schema_map(&[
            (
                "input",
                ToolParamSchema::input_vector(ToolVectorGeometry::Point),
            ),
            ("field", ToolParamSchema::string()),
            ("assign", ToolParamSchema::string()),
            ("zero_background", ToolParamSchema::bool()),
            ("cell_size", ToolParamSchema::scalar_float()),
            ("base", ToolParamSchema::input_raster()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "vector_lines_to_raster" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector(ToolVectorGeometry::Line)),
            ("field", ToolParamSchema::string()),
            ("zero_background", ToolParamSchema::bool()),
            ("cell_size", ToolParamSchema::scalar_float()),
            ("base", ToolParamSchema::input_raster()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "vector_polygons_to_raster" => Some(param_schema_map(&[
            (
                "input",
                ToolParamSchema::input_vector(ToolVectorGeometry::Polygon),
            ),
            ("field", ToolParamSchema::string()),
            ("zero_background", ToolParamSchema::bool()),
            ("cell_size", ToolParamSchema::scalar_float()),
            ("base", ToolParamSchema::input_raster()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "fix_dangling_arcs" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector(ToolVectorGeometry::Line)),
            ("snap", ToolParamSchema::scalar_float()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Line,
                }),
            ),
        ])),
        "lines_to_polygons" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector(ToolVectorGeometry::Line)),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Polygon,
                }),
            ),
        ])),
        "polygons_to_lines" => Some(param_schema_map(&[
            (
                "input",
                ToolParamSchema::input_vector(ToolVectorGeometry::Polygon),
            ),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Line,
                }),
            ),
        ])),
        "remove_polygon_holes" => Some(param_schema_map(&[
            (
                "input",
                ToolParamSchema::input_vector(ToolVectorGeometry::Polygon),
            ),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Polygon,
                }),
            ),
        ])),
        "merge_vectors" => Some(param_schema_map(&[
            (
                "inputs",
                ToolParamSchema::input_multiple(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Any,
                }),
            ),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "multipart_to_singlepart" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("exclude_holes", ToolParamSchema::bool()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "singlepart_to_multipart" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("field", ToolParamSchema::string()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "reinitialize_attribute_table" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "add_point_coordinates_to_table" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector(ToolVectorGeometry::Point)),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Point,
                }),
            ),
        ])),
        "clean_vector" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "csv_points_to_vector" => Some(param_schema_map(&[
            ("input_file", ToolParamSchema::string()),
            ("x_field_num", ToolParamSchema::scalar_integer()),
            ("y_field_num", ToolParamSchema::scalar_integer()),
            ("epsg", ToolParamSchema::scalar_integer()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Point,
                }),
            ),
        ])),
        "join_tables" => Some(param_schema_map(&[
            ("primary_vector", ToolParamSchema::input_vector_any()),
            ("primary_key_field", ToolParamSchema::string()),
            ("foreign_vector", ToolParamSchema::input_vector_any()),
            ("foreign_key_field", ToolParamSchema::string()),
            ("import_field", ToolParamSchema::string()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "merge_table_with_csv" => Some(param_schema_map(&[
            ("primary_vector", ToolParamSchema::input_vector_any()),
            ("primary_key_field", ToolParamSchema::string()),
            ("foreign_csv_filename", ToolParamSchema::string()),
            ("foreign_key_field", ToolParamSchema::string()),
            ("import_field", ToolParamSchema::string()),
            ("output", ToolParamSchema::output_vector_any()),
        ])),
        "new_raster_from_base_raster" => Some(param_schema_map(&[
            ("base", ToolParamSchema::input_raster()),
            ("output", ToolParamSchema::output_raster()),
            ("out_val", ToolParamSchema::scalar_float()),
            ("data_type", ToolParamSchema::string()),
        ])),
        "new_raster_from_base_vector" => Some(param_schema_map(&[
            ("base", ToolParamSchema::input_vector_any()),
            ("cell_size", ToolParamSchema::scalar_float()),
            ("out_val", ToolParamSchema::scalar_float()),
            ("data_type", ToolParamSchema::string()),
            ("output", ToolParamSchema::output_raster()),
        ])),
        "topology_rule_validate" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("rule_set", ToolParamSchema::string()),
            ("snap_tolerance", ToolParamSchema::scalar_float()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Vector {
                    geometry: ToolVectorGeometry::Point,
                }),
            ),
            ("report", ToolParamSchema::output(wbcore::ToolDatasetSchema::File)),
        ])),
        "topology_rule_autofix" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            ("rule_set", ToolParamSchema::string()),
            ("snap_tolerance", ToolParamSchema::scalar_float()),
            ("dry_run", ToolParamSchema::bool()),
            ("output", ToolParamSchema::output_vector_any()),
            (
                "change_report",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::File),
            ),
        ])),
        "export_table_to_csv" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            (
                "output_csv_file",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Table),
            ),
            ("headers", ToolParamSchema::bool()),
        ])),
        "print_geotiff_tags" => Some(param_schema_map(&[(
            "input",
            ToolParamSchema::input_raster(),
        )])),
        "topology_validation_report" => Some(param_schema_map(&[
            ("input", ToolParamSchema::input_vector_any()),
            (
                "output",
                ToolParamSchema::output(wbcore::ToolDatasetSchema::Table),
            ),
        ])),
        _ => None,
    }
}

pub struct AddPointCoordinatesToTableTool;
pub struct CleanVectorTool;
pub struct ConvertNodataToZeroTool;
pub struct CsvPointsToVectorTool;
pub struct ExportTableToCsvTool;
pub struct FixDanglingArcsTool;
pub struct JoinTablesTool;
pub struct TopologyValidationReportTool;
pub struct TopologyRuleValidateTool;
pub struct TopologyRuleAutoFixTool;
pub struct LinesToPolygonsTool;
pub struct ModifyNodataValueTool;
pub struct MergeTableWithCsvTool;
pub struct NewRasterFromBaseRasterTool;
pub struct NewRasterFromBaseVectorTool;
pub struct PolygonsToLinesTool;
pub struct PrintGeotiffTagsTool;
pub struct ReinitializeAttributeTableTool;
pub struct RasterToVectorPointsTool;
pub struct RemovePolygonHolesTool;
pub struct RemoveRasterPolygonHolesTool;
pub struct SetNodataValueTool;
pub struct RasterToVectorLinesTool;
pub struct RasterToVectorPolygonsTool;
pub struct VectorPointsToRasterTool;
pub struct VectorLinesToRasterTool;
pub struct VectorPolygonsToRasterTool;
pub struct MergeVectorsTool;
pub struct MultipartToSinglepartTool;
pub struct SinglepartToMultipartTool;

fn ensure_parent_dir(path: &Path) -> Result<(), ToolError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ToolError::Execution(format!("failed creating output directory: {e}")))?;
        }
    }
    Ok(())
}

fn write_raster_output(
    raster: Raster,
    output_path: Option<PathBuf>,
    ctx: &ToolContext,
) -> Result<ToolRunResult, ToolError> {
    let output_locator = if let Some(output_path) = output_path {
        ensure_parent_dir(&output_path)?;
        let output_path_str = output_path.to_string_lossy().to_string();
        let output_format = RasterFormat::for_output_path(&output_path_str)
            .map_err(|e| ToolError::Validation(format!("unsupported output path: {e}")))?;
        ctx.progress.info("writing output raster");
        raster
            .write(&output_path_str, output_format)
            .map_err(|e| ToolError::Execution(format!("failed writing output raster: {e}")))?;
        output_path_str
    } else {
        ctx.progress.info("storing output raster in memory");
        let id = memory_store::put_raster(raster);
        memory_store::make_raster_memory_path(&id)
    };

    let mut outputs = BTreeMap::new();
    outputs.insert("__wbw_type__".to_string(), json!("raster"));
    outputs.insert("path".to_string(), json!(output_locator));
    outputs.insert("active_band".to_string(), json!(0));
    Ok(ToolRunResult { outputs })
}

fn write_vector_output(layer: &Layer, output_path: &Path) -> Result<ToolRunResult, ToolError> {
    if output_path == Path::new(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH) {
        let id = vector_memory_store::put_vector(layer.clone());
        let mut outputs = BTreeMap::new();
        outputs.insert("__wbw_type__".to_string(), json!("vector"));
        outputs.insert(
            "path".to_string(),
            json!(vector_memory_store::make_vector_memory_path(&id)),
        );
        return Ok(ToolRunResult { outputs });
    }

    ensure_parent_dir(output_path)?;
    let format = VectorFormat::detect(output_path)
        .map_err(|e| ToolError::Validation(format!("unsupported vector output path: {e}")))?;
    wbvector::write(layer, output_path, format)
        .map_err(|e| ToolError::Execution(format!("failed writing output vector: {e}")))?;

    let mut outputs = BTreeMap::new();
    outputs.insert("__wbw_type__".to_string(), json!("vector"));
    outputs.insert(
        "path".to_string(),
        json!(output_path.to_string_lossy().to_string()),
    );
    Ok(ToolRunResult { outputs })
}

fn read_raster(path: &str, label: &str) -> Result<Arc<Raster>, ToolError> {
    if memory_store::raster_is_memory_path(path) {
        let id = memory_store::raster_path_to_id(path).ok_or_else(|| {
            ToolError::Validation(format!(
                "failed reading {label} raster '{path}': malformed in-memory raster path"
            ))
        })?;
        return memory_store::get_raster_arc_by_id(id).ok_or_else(|| {
            ToolError::Validation(format!(
                "failed reading {label} raster '{path}': unknown in-memory raster id '{id}'"
            ))
        });
    }

    Raster::read(path)
        .map(Arc::new)
        .map_err(|e| ToolError::Execution(format!("failed reading {label} raster: {e}")))
}

fn read_vector_layer(path: &str, label: &str) -> Result<Layer, ToolError> {
    if wbvector::memory_store::vector_is_memory_path(path) {
        let id = wbvector::memory_store::vector_path_to_id(path).ok_or_else(|| {
            ToolError::Validation(format!("failed reading {label} vector '{path}': malformed in-memory vector path"))
        })?;
        return wbvector::memory_store::get_vector_arc_by_id(id)
            .map(|layer| layer.as_ref().clone())
            .ok_or_else(|| {
                ToolError::Validation(format!(
                    "failed reading {label} vector '{path}': unknown in-memory vector id '{id}'"
                ))
            });
    }

    wbvector::read(path)
        .map_err(|e| ToolError::Validation(format!("failed reading {label} vector '{path}': {e}")))
}

fn write_string_output(key: &str, value: String) -> ToolRunResult {
    let mut outputs = BTreeMap::new();
    outputs.insert(key.to_string(), json!(value));
    ToolRunResult { outputs }
}

fn apply_input_crs_to_layer(input: &Layer, output: &mut Layer) {
    if let Some(epsg) = input.crs_epsg() {
        output.set_crs_epsg(Some(epsg));
    }
    if let Some(wkt) = input.crs_wkt() {
        output.set_crs_wkt(Some(wkt.to_string()));
    }
}

fn apply_raster_crs_to_layer(input: &Raster, output: &mut Layer) {
    if let Some(epsg) = input.crs.epsg {
        output.set_crs_epsg(Some(epsg));
    }
    if let Some(wkt) = &input.crs.wkt {
        output.set_crs_wkt(Some(wkt.clone()));
    }
}

fn clone_feature_attrs<'a>(layer: &'a Layer, feature: &'a wbvector::Feature) -> Vec<(&'a str, FieldValue)> {
    layer
        .schema
        .fields()
        .iter()
        .enumerate()
        .map(|(idx, field)| {
            (
                field.name.as_str(),
                feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null),
            )
        })
        .collect()
}

fn close_ring(coords: &[wbvector::Coord]) -> Vec<wbvector::Coord> {
    let mut ring = coords.to_vec();
    if let (Some(first), Some(last)) = (ring.first().cloned(), ring.last()) {
        if first != *last {
            ring.push(first);
        }
    }
    ring
}

/// Traces a polygon ring as a linestring.
///
/// `Ring` stores its vertices open, without the closing duplicate point, so a
/// straight copy of the coordinates loses the final segment from the last
/// vertex back to the first. Degenerate rings are passed through untouched
/// rather than closed into a doubled-back stub.
fn ring_boundary_line(ring: &Ring) -> Vec<Coord> {
    if ring.0.len() < 3 {
        return ring.0.clone();
    }
    close_ring(&ring.0)
}

fn strip_polygon_holes_with_topology(geometry: &Geometry) -> Result<Geometry, ToolError> {
    let topo_geom = topology_from_wkb(&geometry.to_wkb())
        .map_err(|e| ToolError::Execution(format!("failed converting geometry for topology processing: {e}")))?;

    let stripped = match topo_geom {
        TopologyGeometry::Polygon(poly) => {
            TopologyGeometry::Polygon(TopologyPolygon::new(poly.exterior, Vec::new()))
        }
        TopologyGeometry::MultiPolygon(polys) => TopologyGeometry::MultiPolygon(
            polys
                .into_iter()
                .map(|poly| TopologyPolygon::new(poly.exterior, Vec::new()))
                .collect(),
        ),
        _ => {
            return Err(ToolError::Validation(
                "input vector layer must contain polygon geometries".to_string(),
            ));
        }
    };

    Geometry::from_wkb(&topology_to_wkb(&stripped)).map_err(|e| {
        ToolError::Execution(format!("failed converting topology geometry back to vector geometry: {e}"))
    })
}

fn tiff_tag_name(tag_code: u16) -> &'static str {
    match tag_code {
        tag::NewSubFileType => "NewSubFileType",
        tag::SubFileType => "SubFileType",
        tag::ImageWidth => "ImageWidth",
        tag::ImageLength => "ImageLength",
        tag::BitsPerSample => "BitsPerSample",
        tag::Compression => "Compression",
        tag::PhotometricInterpretation => "PhotometricInterpretation",
        tag::StripOffsets => "StripOffsets",
        tag::SamplesPerPixel => "SamplesPerPixel",
        tag::RowsPerStrip => "RowsPerStrip",
        tag::StripByteCounts => "StripByteCounts",
        tag::XResolution => "XResolution",
        tag::YResolution => "YResolution",
        tag::PlanarConfiguration => "PlanarConfiguration",
        tag::ResolutionUnit => "ResolutionUnit",
        tag::Software => "Software",
        tag::DateTime => "DateTime",
        tag::ExtraSamples => "ExtraSamples",
        tag::SampleFormat => "SampleFormat",
        tag::TileWidth => "TileWidth",
        tag::TileLength => "TileLength",
        tag::TileOffsets => "TileOffsets",
        tag::TileByteCounts => "TileByteCounts",
        tag::ModelPixelScaleTag => "ModelPixelScaleTag",
        tag::ModelTiepointTag => "ModelTiepointTag",
        tag::ModelTransformationTag => "ModelTransformationTag",
        tag::GeoKeyDirectoryTag => "GeoKeyDirectoryTag",
        tag::GeoDoubleParamsTag => "GeoDoubleParamsTag",
        tag::GeoAsciiParamsTag => "GeoAsciiParamsTag",
        tag::GdalMetadata => "GdalMetadata",
        tag::GdalNodata => "GdalNodata",
        _ => "UnknownTag",
    }
}

fn preview_values<T>(values: &[T]) -> String
where
    T: std::fmt::Display,
{
    const LIMIT: usize = 8;
    let mut preview = values
        .iter()
        .take(LIMIT)
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() > LIMIT {
        preview.push_str(&format!(", ... ({} total)", values.len()));
    }
    preview
}

fn preview_pairs<T>(values: &[(T, T)]) -> String
where
    T: std::fmt::Display,
{
    const LIMIT: usize = 6;
    let mut preview = values
        .iter()
        .take(LIMIT)
        .map(|(a, b)| format!("({a}, {b})"))
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() > LIMIT {
        preview.push_str(&format!(", ... ({} total)", values.len()));
    }
    preview
}

fn format_ifd_value(value: &IfdValue) -> String {
    match value {
        IfdValue::Bytes(values) => preview_values(values),
        IfdValue::Shorts(values) => preview_values(values),
        IfdValue::Longs(values) => preview_values(values),
        IfdValue::Long8s(values) => preview_values(values),
        IfdValue::Rationals(values) => preview_pairs(values),
        IfdValue::SBytes(values) => preview_values(values),
        IfdValue::SShorts(values) => preview_values(values),
        IfdValue::SLongs(values) => preview_values(values),
        IfdValue::SLong8s(values) => preview_values(values),
        IfdValue::SRationals(values) => preview_pairs(values),
        IfdValue::Floats(values) => preview_values(values),
        IfdValue::Doubles(values) => preview_values(values),
        IfdValue::Ascii(value) => value.clone(),
        IfdValue::Undefined(values) => preview_values(values),
    }
}

fn looks_like_tiff_family(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".tif")
        || lower.ends_with(".tiff")
        || lower.ends_with(".gtif")
        || lower.ends_with(".gtiff")
        || lower.ends_with(".cog.tif")
        || lower.ends_with(".cog.tiff")
}

fn build_geotiff_tag_report(input_path: &str) -> Result<String, ToolError> {
    let tiff = GeoTiff::open(input_path)
        .map_err(|e| ToolError::Execution(format!("failed reading GeoTIFF metadata: {e}")))?;

    let file = File::open(input_path)
        .map_err(|e| ToolError::Execution(format!("failed opening input TIFF: {e}")))?;
    let mut reader = TiffReader::new(BufReader::new(file))
        .map_err(|e| ToolError::Execution(format!("failed parsing TIFF header: {e}")))?;
    let ifds = reader
        .read_all_ifds()
        .map_err(|e| ToolError::Execution(format!("failed reading TIFF directories: {e}")))?;

    let mut report = String::new();
    report.push_str("GeoTIFF Tag Report\n");
    report.push_str("==================\n");
    report.push_str(&format!("Input: {input_path}\n"));
    report.push_str(&format!(
        "Variant: {}\n",
        if tiff.is_bigtiff { "BigTIFF" } else { "Classic TIFF" }
    ));
    report.push_str(&format!("Dimensions: {} x {}\n", tiff.width(), tiff.height()));
    report.push_str(&format!("Bands: {}\n", tiff.band_count()));
    report.push_str(&format!("Bits per sample: {}\n", tiff.bits_per_sample()));
    report.push_str(&format!("Sample format: {:?}\n", tiff.sample_format()));
    report.push_str(&format!("Compression: {}\n", tiff.compression().name()));
    report.push_str(&format!("Photometric: {:?}\n", tiff.photometric()));
    report.push_str(&format!(
        "NoData: {}\n",
        tiff.no_data()
            .map(|value| value.to_string())
            .unwrap_or_else(|| "not set".to_string())
    ));
    report.push_str(&format!(
        "EPSG: {}\n",
        tiff.epsg()
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    ));
    if let Some(transform) = tiff.geo_transform() {
        report.push_str(&format!(
            "GeoTransform: [{}, {}, {}, {}, {}, {}]\n",
            transform.x_origin,
            transform.pixel_width,
            transform.row_rotation,
            transform.y_origin,
            transform.col_rotation,
            transform.pixel_height,
        ));
    }
    report.push_str("\nTIFF directories\n");
    report.push_str("----------------\n");

    for (ifd_index, ifd) in ifds.iter().enumerate() {
        report.push_str(&format!("IFD {ifd_index}: {} entries\n", ifd.entries.len()));
        for entry in &ifd.entries {
            report.push_str(&format!(
                "  {} ({}) [{} x {}] = {}\n",
                tiff_tag_name(entry.tag),
                entry.tag,
                format!("{:?}", entry.data_type),
                entry.count,
                format_ifd_value(&entry.value),
            ));
        }
        if ifd.next_ifd_offset != 0 {
            report.push_str(&format!("  next_ifd_offset = {}\n", ifd.next_ifd_offset));
        }
        report.push('\n');
    }

    Ok(report)
}

fn parse_optional_f64(args: &ToolArgs, key: &str) -> Result<Option<f64>, ToolError> {
    args.get(key)
        .map(|value| {
            value.as_f64().ok_or_else(|| {
                ToolError::Validation(format!("parameter '{key}' must be a number when provided"))
            })
        })
        .transpose()
}

fn parse_optional_usize(args: &ToolArgs, key: &str) -> Result<Option<usize>, ToolError> {
    args.get(key)
        .map(|value| {
            if let Some(v) = value.as_u64() {
                return usize::try_from(v).map_err(|_| {
                    ToolError::Validation(format!(
                        "parameter '{key}' is too large for this platform"
                    ))
                });
            }
            if let Some(v) = value.as_i64() {
                if v < 0 {
                    return Err(ToolError::Validation(format!(
                        "parameter '{key}' must be non-negative when provided"
                    )));
                }
                return usize::try_from(v as u64).map_err(|_| {
                    ToolError::Validation(format!(
                        "parameter '{key}' is too large for this platform"
                    ))
                });
            }
            Err(ToolError::Validation(format!(
                "parameter '{key}' must be an integer when provided"
            )))
        })
        .transpose()
}

fn parse_optional_string<'a>(args: &'a ToolArgs, key: &str) -> Result<Option<&'a str>, ToolError> {
    args.get(key)
        .map(|value| {
            value.as_str().ok_or_else(|| {
                ToolError::Validation(format!("parameter '{key}' must be a string when provided"))
            })
        })
        .transpose()
}

fn parse_vector_list_arg(args: &ToolArgs, key: &str) -> Result<Vec<String>, ToolError> {
    let value = args
        .get(key)
        .ok_or_else(|| ToolError::Validation(format!("parameter '{key}' is required")))?;
    if let Some(s) = value.as_str() {
        let out: Vec<String> = s
            .split(|c: char| c == ',' || c == ';')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .map(|p| p.to_string())
            .collect();
        if out.is_empty() {
            return Err(ToolError::Validation(format!(
                "parameter '{key}' did not contain any vector paths"
            )));
        }
        return Ok(out);
    }
    if let Some(arr) = value.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let s = v.as_str().ok_or_else(|| {
                ToolError::Validation(format!(
                    "parameter '{key}' array element {i} must be a string path"
                ))
            })?;
            let s = s.trim();
            if s.is_empty() {
                return Err(ToolError::Validation(format!(
                    "parameter '{key}' array element {i} is empty"
                )));
            }
            out.push(s.to_string());
        }
        if out.is_empty() {
            return Err(ToolError::Validation(format!(
                "parameter '{key}' must contain at least one vector path"
            )));
        }
        return Ok(out);
    }
    Err(ToolError::Validation(format!(
        "parameter '{key}' must be a string or array of paths"
    )))
}

fn single_part_geom_type(gt: GeometryType) -> GeometryType {
    match gt {
        GeometryType::MultiPoint => GeometryType::Point,
        GeometryType::MultiLineString => GeometryType::LineString,
        GeometryType::MultiPolygon => GeometryType::Polygon,
        other => other,
    }
}

fn expand_to_single_part(geom: &Geometry, exclude_holes: bool) -> Vec<Geometry> {
    match geom {
        Geometry::Point(_) | Geometry::LineString(_) | Geometry::Polygon { .. } => {
            vec![geom.clone()]
        }
        Geometry::MultiPoint(coords) => coords
            .iter()
            .map(|c| Geometry::Point(c.clone()))
            .collect(),
        Geometry::MultiLineString(lines) => lines
            .iter()
            .map(|ls| Geometry::line_string(ls.clone()))
            .collect(),
        Geometry::MultiPolygon(polys) => {
            let mut out = Vec::new();
            for (exterior, interiors) in polys {
                if exclude_holes {
                    out.push(Geometry::Polygon {
                        exterior: exterior.clone(),
                        interiors: interiors.clone(),
                    });
                } else {
                    out.push(Geometry::Polygon {
                        exterior: exterior.clone(),
                        interiors: Vec::new(),
                    });
                    for hole in interiors {
                        out.push(Geometry::Polygon {
                            exterior: hole.clone(),
                            interiors: Vec::new(),
                        });
                    }
                }
            }
            out
        }
        Geometry::GeometryCollection(parts) => parts
            .iter()
            .flat_map(|g| expand_to_single_part(g, exclude_holes))
            .collect(),
    }
}

fn merge_to_multi(
    input: &Layer,
    feat_indices: &[usize],
    input_geom_type: GeometryType,
) -> Result<Geometry, ToolError> {
    match input_geom_type {
        GeometryType::Point => {
            let mut coords = Vec::new();
            for &i in feat_indices {
                if let Some(f) = input.features.get(i) {
                    if let Some(Geometry::Point(c)) = &f.geometry {
                        coords.push(c.clone());
                    }
                }
            }
            Ok(Geometry::MultiPoint(coords))
        }
        GeometryType::LineString => {
            let mut lines = Vec::new();
            for &i in feat_indices {
                if let Some(f) = input.features.get(i) {
                    if let Some(Geometry::LineString(cs)) = &f.geometry {
                        lines.push(cs.clone());
                    }
                }
            }
            Ok(Geometry::MultiLineString(lines))
        }
        GeometryType::Polygon => {
            let mut polys = Vec::new();
            for &i in feat_indices {
                if let Some(f) = input.features.get(i) {
                    if let Some(Geometry::Polygon { exterior, interiors }) = &f.geometry {
                        polys.push((exterior.clone(), interiors.clone()));
                    }
                }
            }
            Ok(Geometry::MultiPolygon(polys))
        }
        gt => Err(ToolError::Validation(format!(
            "unsupported input geometry type for singlepart_to_multipart: {gt}"
        ))),
    }
}

fn nodata_data_type_for_background(input_type: DataType, back_value: f64) -> DataType {
    if back_value >= 0.0 {
        return input_type;
    }
    match input_type {
        DataType::U64 | DataType::U32 => DataType::I64,
        DataType::U16 => DataType::I32,
        DataType::U8 => DataType::I16,
        _ => input_type,
    }
}

fn clean_geometry(geometry: &Geometry) -> Option<Geometry> {
    match geometry {
        Geometry::Point(_) => Some(geometry.clone()),
        Geometry::LineString(coords) => {
            if coords.len() >= 2 {
                Some(Geometry::line_string(coords.clone()))
            } else {
                None
            }
        }
        Geometry::Polygon { exterior, interiors } => {
            if exterior.0.len() < 3 {
                return None;
            }
            let cleaned_holes = interiors
                .iter()
                .filter(|ring| ring.0.len() >= 3)
                .map(|ring| ring.0.clone())
                .collect::<Vec<_>>();
            Some(Geometry::polygon(exterior.0.clone(), cleaned_holes))
        }
        Geometry::MultiPoint(points) => {
            if points.is_empty() {
                None
            } else {
                Some(Geometry::multi_point(points.clone()))
            }
        }
        Geometry::MultiLineString(lines) => {
            let cleaned_lines = lines
                .iter()
                .filter(|line| line.len() >= 2)
                .cloned()
                .collect::<Vec<_>>();
            if cleaned_lines.is_empty() {
                None
            } else {
                Some(Geometry::multi_line_string(cleaned_lines))
            }
        }
        Geometry::MultiPolygon(polygons) => {
            let cleaned_polygons = polygons
                .iter()
                .filter_map(|(exterior, interiors)| {
                    if exterior.0.len() < 3 {
                        return None;
                    }
                    let cleaned_holes = interiors
                        .iter()
                        .filter(|ring| ring.0.len() >= 3)
                        .map(|ring| ring.0.clone())
                        .collect::<Vec<_>>();
                    Some((exterior.0.clone(), cleaned_holes))
                })
                .collect::<Vec<_>>();
            if cleaned_polygons.is_empty() {
                None
            } else {
                Some(Geometry::multi_polygon(cleaned_polygons))
            }
        }
        Geometry::GeometryCollection(parts) => {
            let cleaned_parts = parts.iter().filter_map(clean_geometry).collect::<Vec<_>>();
            if cleaned_parts.is_empty() {
                None
            } else {
                Some(Geometry::GeometryCollection(cleaned_parts))
            }
        }
    }
}

fn field_value_as_f64(value: &FieldValue) -> Option<f64> {
    match value {
        FieldValue::Integer(v) => Some(*v as f64),
        FieldValue::Float(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

enum BurnSource<'a> {
    Fid,
    Field { index: usize, name: &'a str },
}

fn resolve_burn_field<'a>(layer: &Layer, field_arg: Option<&'a str>) -> Result<BurnSource<'a>, ToolError> {
    let Some(field_name) = field_arg else {
        return Ok(BurnSource::Fid);
    };
    if field_name.eq_ignore_ascii_case("FID") {
        return Ok(BurnSource::Fid);
    }
    let index = layer.schema.field_index(field_name).ok_or_else(|| {
        ToolError::Validation(format!(
            "field '{field_name}' does not exist in input vector layer"
        ))
    })?;
    Ok(BurnSource::Field {
        index,
        name: field_name,
    })
}

fn centered_grid_for_bbox(
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    cell_size: f64,
) -> (f64, f64, usize, usize) {
    let x_min = min_x - 0.5 * cell_size;
    let y_min = min_y - 0.5 * cell_size;
    let mut cols = ((max_x - x_min) / cell_size).floor().max(0.0) as usize + 1;
    if x_min + cols as f64 * cell_size <= max_x {
        cols += 1;
    }
    let mut rows = ((max_y - y_min) / cell_size).floor().max(0.0) as usize + 1;
    if y_min + rows as f64 * cell_size <= max_y {
        rows += 1;
    }
    (x_min, y_min, cols, rows)
}

fn world_to_pixel_inclusive(raster: &Raster, x: f64, y: f64) -> Option<(isize, isize)> {
    if !x.is_finite() || !y.is_finite() || raster.cols == 0 || raster.rows == 0 {
        return None;
    }
    let x_max = raster.x_max();
    let y_max = raster.y_max();
    if x < raster.x_min || x > x_max || y < raster.y_min || y > y_max {
        return None;
    }
    let col = ((x - raster.x_min) / raster.cell_size_x)
        .floor()
        .clamp(0.0, (raster.cols - 1) as f64) as isize;
    let row = ((y_max - y) / raster.cell_size_y)
        .floor()
        .clamp(0.0, (raster.rows - 1) as f64) as isize;
    Some((col, row))
}

fn feature_points(geometry: &Geometry) -> Vec<(f64, f64)> {
    match geometry {
        Geometry::Point(c) => vec![(c.x, c.y)],
        Geometry::MultiPoint(coords) => coords.iter().map(|c| (c.x, c.y)).collect(),
        _ => Vec::new(),
    }
}

fn parse_assign_op(args: &ToolArgs) -> String {
    args.get("assign")
        .and_then(|v| v.as_str())
        .unwrap_or("last")
        .trim()
        .to_ascii_lowercase()
}

fn vector_to_raster_crs(layer: &Layer) -> CrsInfo {
    let mut crs = CrsInfo::default();
    if let Some(epsg) = layer.crs_epsg() {
        crs.epsg = Some(epsg);
    }
    if let Some(wkt) = layer.crs_wkt() {
        crs.wkt = Some(wkt.to_string());
    }
    crs
}

fn geometry_line_parts(geometry: &Geometry, out: &mut Vec<Vec<Coord>>) {
    match geometry {
        Geometry::LineString(coords) => {
            if coords.len() >= 2 {
                out.push(coords.clone());
            }
        }
        Geometry::MultiLineString(lines) => {
            for line in lines {
                if line.len() >= 2 {
                    out.push(line.clone());
                }
            }
        }
        Geometry::Polygon { exterior, interiors } => {
            if exterior.0.len() >= 2 {
                out.push(ring_boundary_line(exterior));
            }
            for ring in interiors {
                if ring.0.len() >= 2 {
                    out.push(ring_boundary_line(ring));
                }
            }
        }
        Geometry::MultiPolygon(polys) => {
            for (exterior, interiors) in polys {
                if exterior.0.len() >= 2 {
                    out.push(ring_boundary_line(exterior));
                }
                for ring in interiors {
                    if ring.0.len() >= 2 {
                        out.push(ring_boundary_line(ring));
                    }
                }
            }
        }
        Geometry::GeometryCollection(parts) => {
            for g in parts {
                geometry_line_parts(g, out);
            }
        }
        Geometry::Point(_) | Geometry::MultiPoint(_) => {}
    }
}

fn coord_distance(a: &Coord, b: &Coord) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn project_point_to_segment(point: &Coord, start: &Coord, end: &Coord) -> (Coord, f64) {
    let vx = end.x - start.x;
    let vy = end.y - start.y;
    let wx = point.x - start.x;
    let wy = point.y - start.y;
    let vv = vx * vx + vy * vy;
    if vv <= f64::EPSILON {
        let c = Coord::xy(start.x, start.y);
        return (c.clone(), coord_distance(&c, point));
    }

    let t = ((wx * vx + wy * vy) / vv).clamp(0.0, 1.0);
    let c = Coord::xy(start.x + t * vx, start.y + t * vy);
    (c.clone(), coord_distance(&c, point))
}

fn point_to_segment_distance(point: &Coord, start: &Coord, end: &Coord) -> f64 {
    let (_, dist) = project_point_to_segment(point, start, end);
    dist
}

fn segment_intersection_point(a1: &Coord, a2: &Coord, b1: &Coord, b2: &Coord, tol: f64) -> Option<Coord> {
    let x1 = a1.x;
    let y1 = a1.y;
    let x2 = a2.x;
    let y2 = a2.y;
    let x3 = b1.x;
    let y3 = b1.y;
    let x4 = b2.x;
    let y4 = b2.y;

    let den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if den.abs() <= f64::EPSILON {
        return None;
    }

    let t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den;
    let u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den;
    if !(-tol..=1.0 + tol).contains(&t) || !(-tol..=1.0 + tol).contains(&u) {
        return None;
    }

    Some(Coord::xy(x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
}

fn dedupe_consecutive_coords(coords: &[Coord], tol: f64) -> Vec<Coord> {
    let mut out: Vec<Coord> = Vec::with_capacity(coords.len());
    for c in coords {
        if out
            .last()
            .map(|last| coord_distance(last, c) <= tol)
            .unwrap_or(false)
        {
            continue;
        }
        out.push(c.clone());
    }
    out
}

#[derive(Clone)]
struct TopologyIssue {
    issue_type: String,
    detail: String,
}

/// Whether a coordinate sequence repeats a vertex. `closed_ring` must be
/// `true` only when the sequence is *stored* closed (first == last), so the
/// legitimate closing duplicate is excluded; for open-stored rings and
/// linestrings every vertex participates in the check.
fn coords_have_duplicate_vertices(coords: &[Coord], closed_ring: bool) -> bool {
    if coords.len() < 2 {
        return false;
    }
    let limit = if closed_ring && coords.len() > 1 { coords.len() - 1 } else { coords.len() };
    let mut seen = HashMap::<(u64, u64), usize>::new();
    for coord in coords.iter().take(limit) {
        let key = (coord.x.to_bits(), coord.y.to_bits());
        if seen.insert(key, 1).is_some() {
            return true;
        }
    }
    false
}

fn ring_closed(coords: &[Coord]) -> bool {
    coords
        .first()
        .zip(coords.last())
        .map(|(a, b)| a == b)
        .unwrap_or(false)
}

/// Number of distinct vertices in a ring, tolerating both storage
/// conventions: the vector readers (GeoJSON, Shapefile, FlatGeobuf) strip the
/// closing vertex and store rings *open*, while other producers (e.g. the OSM
/// PBF reader) keep them explicitly closed.
fn ring_distinct_vertices(coords: &[Coord]) -> usize {
    if ring_closed(coords) && coords.len() > 1 {
        coords.len() - 1
    } else {
        coords.len()
    }
}

// Ring closure is a property of the storage convention, not the data: readers
// normalize rings (open for the file readers, closed for OSM PBF), so by the
// time geometry reaches these checks an "unclosed ring" in the source file is
// indistinguishable from a normal open-stored ring. Consequently there is no
// `polygon_*_unclosed` issue here — emitting one flagged every polygon read
// from GeoJSON/Shapefile (issue #7). Structural validity is covered by the
// vertex-count check below and by `polygon_topology_invalid`.
fn polygon_topology_issues(exterior: &Ring, interiors: &[Ring]) -> Vec<TopologyIssue> {
    let mut issues = Vec::<TopologyIssue>::new();

    if ring_distinct_vertices(&exterior.0) < 3 {
        issues.push(TopologyIssue {
            issue_type: "polygon_exterior_too_short".to_string(),
            detail: format!("exterior ring has {} distinct vertices; expected at least 3", ring_distinct_vertices(&exterior.0)),
        });
    }
    if coords_have_duplicate_vertices(&exterior.0, ring_closed(&exterior.0)) {
        issues.push(TopologyIssue {
            issue_type: "polygon_duplicate_vertices".to_string(),
            detail: "exterior ring contains duplicate vertices".to_string(),
        });
    }

    for (idx, hole) in interiors.iter().enumerate() {
        if ring_distinct_vertices(&hole.0) < 3 {
            issues.push(TopologyIssue {
                issue_type: "polygon_hole_too_short".to_string(),
                detail: format!("hole {} has {} distinct vertices; expected at least 3", idx + 1, ring_distinct_vertices(&hole.0)),
            });
        }
        if coords_have_duplicate_vertices(&hole.0, ring_closed(&hole.0)) {
            issues.push(TopologyIssue {
                issue_type: "polygon_duplicate_vertices".to_string(),
                detail: format!("hole {} contains duplicate vertices", idx + 1),
            });
        }
    }

    let geom = Geometry::polygon(
        exterior.0.clone(),
        interiors.iter().map(|ring| ring.0.clone()).collect(),
    );
    if let Ok(topo_geom) = topology_from_wkb(&geom.to_wkb()) {
        if let TopologyGeometry::Polygon(poly) = topo_geom {
            if !is_valid_polygon(&poly) {
                issues.push(TopologyIssue {
                    issue_type: "polygon_topology_invalid".to_string(),
                    detail: "polygon fails topology validity checks".to_string(),
                });
            }
        }
    } else {
        issues.push(TopologyIssue {
            issue_type: "polygon_conversion_failed".to_string(),
            detail: "polygon could not be converted for topology validation".to_string(),
        });
    }

    issues
}

fn linestring_topology_issues(coords: &[Coord]) -> Vec<TopologyIssue> {
    let mut issues = Vec::<TopologyIssue>::new();
    if coords.len() < 2 {
        issues.push(TopologyIssue {
            issue_type: "linestring_too_short".to_string(),
            detail: format!("line has {} coordinates; expected at least 2", coords.len()),
        });
        return issues;
    }
    if coords_have_duplicate_vertices(coords, false) {
        issues.push(TopologyIssue {
            issue_type: "linestring_duplicate_vertices".to_string(),
            detail: "line contains duplicate vertices".to_string(),
        });
    }
    let geom = Geometry::line_string(coords.to_vec());
    if let Ok(topo_geom) = topology_from_wkb(&geom.to_wkb()) {
        if let TopologyGeometry::LineString(ls) = topo_geom {
            if !is_simple_linestring(&ls) {
                issues.push(TopologyIssue {
                    issue_type: "linestring_self_intersection".to_string(),
                    detail: "line is not simple; self-intersection or self-overlap detected".to_string(),
                });
            }
        }
    } else {
        issues.push(TopologyIssue {
            issue_type: "linestring_conversion_failed".to_string(),
            detail: "line could not be converted for topology validation".to_string(),
        });
    }
    issues
}

fn collect_topology_issues(geometry: &Geometry) -> Vec<TopologyIssue> {
    match geometry {
        Geometry::Point(_) => Vec::new(),
        Geometry::MultiPoint(points) => {
            if points.is_empty() {
                vec![TopologyIssue {
                    issue_type: "multipoint_empty".to_string(),
                    detail: "multipoint geometry is empty".to_string(),
                }]
            } else {
                Vec::new()
            }
        }
        Geometry::LineString(coords) => linestring_topology_issues(coords),
        Geometry::MultiLineString(lines) => {
            if lines.is_empty() {
                return vec![TopologyIssue {
                    issue_type: "multilinestring_empty".to_string(),
                    detail: "multilinestring geometry is empty".to_string(),
                }];
            }
            let mut issues = Vec::<TopologyIssue>::new();
            for (idx, line) in lines.iter().enumerate() {
                for issue in linestring_topology_issues(line) {
                    issues.push(TopologyIssue {
                        issue_type: issue.issue_type,
                        detail: format!("part {}: {}", idx + 1, issue.detail),
                    });
                }
            }
            issues
        }
        Geometry::Polygon { exterior, interiors } => polygon_topology_issues(exterior, interiors),
        Geometry::MultiPolygon(polys) => {
            if polys.is_empty() {
                return vec![TopologyIssue {
                    issue_type: "multipolygon_empty".to_string(),
                    detail: "multipolygon geometry is empty".to_string(),
                }];
            }
            let mut issues = Vec::<TopologyIssue>::new();
            for (idx, (exterior, interiors)) in polys.iter().enumerate() {
                for issue in polygon_topology_issues(exterior, interiors) {
                    issues.push(TopologyIssue {
                        issue_type: issue.issue_type,
                        detail: format!("part {}: {}", idx + 1, issue.detail),
                    });
                }
            }
            issues
        }
        Geometry::GeometryCollection(parts) => {
            if parts.is_empty() {
                return vec![TopologyIssue {
                    issue_type: "geometry_collection_empty".to_string(),
                    detail: "geometry collection is empty".to_string(),
                }];
            }
            let mut issues = Vec::<TopologyIssue>::new();
            for (idx, part) in parts.iter().enumerate() {
                for issue in collect_topology_issues(part) {
                    issues.push(TopologyIssue {
                        issue_type: issue.issue_type,
                        detail: format!("part {}: {}", idx + 1, issue.detail),
                    });
                }
            }
            issues
        }
    }
}

fn csv_escape(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}

fn collect_line_parts(layer: &Layer) -> (Vec<Vec<Coord>>, Vec<Vec<usize>>) {
    let mut parts: Vec<Vec<Coord>> = Vec::new();
    let mut feature_part_ids: Vec<Vec<usize>> = vec![Vec::new(); layer.features.len()];

    for (feature_idx, feature) in layer.features.iter().enumerate() {
        match &feature.geometry {
            Some(Geometry::LineString(line)) if line.len() >= 2 => {
                let id = parts.len();
                parts.push(line.clone());
                feature_part_ids[feature_idx].push(id);
            }
            Some(Geometry::MultiLineString(lines)) => {
                for line in lines {
                    if line.len() >= 2 {
                        let id = parts.len();
                        parts.push(line.clone());
                        feature_part_ids[feature_idx].push(id);
                    }
                }
            }
            _ => {}
        }
    }

    (parts, feature_part_ids)
}

#[derive(Clone)]
struct SnapSegment {
    part_id: usize,
    start: Coord,
    end: Coord,
}

#[derive(Clone)]
struct ArcSnapCandidate {
    nearest: Coord,
    distance: f64,
    segment: SnapSegment,
}

fn find_best_snap_candidate(
    endpoint: &Coord,
    current_part_id: usize,
    segments: &[SnapSegment],
    snap_dist: f64,
) -> Option<ArcSnapCandidate> {
    let mut best: Option<ArcSnapCandidate> = None;
    for segment in segments {
        if segment.part_id == current_part_id {
            continue;
        }
        let (nearest, dist) = project_point_to_segment(endpoint, &segment.start, &segment.end);
        if dist > snap_dist {
            continue;
        }

        if best
            .as_ref()
            .map(|b| dist < b.distance)
            .unwrap_or(true)
        {
            best = Some(ArcSnapCandidate {
                nearest,
                distance: dist,
                segment: segment.clone(),
            });
        }
    }
    best
}

fn rasterize_segment(raster: &mut Raster, start: &Coord, end: &Coord, value: f64) -> bool {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let sx = raster.cell_size_x.abs().max(f64::EPSILON);
    let sy = raster.cell_size_y.abs().max(f64::EPSILON);
    let steps = ((dx.abs() / sx).max(dy.abs() / sy).ceil() as usize)
        .saturating_mul(2)
        .max(1);
    let mut touched = false;
    for step in 0..=steps {
        let t = step as f64 / steps as f64;
        let x = start.x + t * dx;
        let y = start.y + t * dy;
        if let Some((col, row)) = world_to_pixel_inclusive(raster, x, y) {
            raster.set_unchecked(0, row, col, value);
            touched = true;
        }
    }
    touched
}

fn ring_signed_area(points: &[(f64, f64)]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 0..points.len() {
        let j = (i + 1) % points.len();
        area += points[i].0 * points[j].1 - points[j].0 * points[i].1;
    }
    area * 0.5
}

/// Cuts a closed traced ring into simple closed loops wherever it passes
/// through the same vertex twice, as it does where two cells meet only at a
/// corner. `key` maps a point to an exact vertex identity.
///
/// The trace walks every segment in one direction, so each loop keeps the
/// ring's winding and stays an exterior or a hole like the ring it came from;
/// GeoJSON and OGC consumers reject a ring that touches itself, but accept
/// separate rings that touch at a point.
fn split_ring_at_repeated_vertices<K: Eq + std::hash::Hash>(
    points: Vec<(f64, f64)>,
    key: impl Fn((f64, f64)) -> K,
) -> Vec<Vec<(f64, f64)>> {
    let mut loops = Vec::new();
    let mut stack: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    let mut position: HashMap<K, usize> = HashMap::new();
    // The last point repeats the first; it is restored by the final loop.
    let open = match points.split_last() {
        Some((last, rest)) if !rest.is_empty() && key(*last) == key(rest[0]) => rest,
        _ => points.as_slice(),
    };
    for &p in open {
        if let Some(&start) = position.get(&key(p)) {
            let mut lp: Vec<(f64, f64)> = stack.drain(start..).collect();
            for q in &lp {
                position.remove(&key(*q));
            }
            lp.push(lp[0]);
            loops.push(lp);
        }
        position.insert(key(p), stack.len());
        stack.push(p);
    }
    if !stack.is_empty() {
        stack.push(stack[0]);
        loops.push(stack);
    }
    loops
}

/// A polygon assembled from traced rings: one exterior plus its holes.
type TracedPolygon = (Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>);

/// Groups the boundary rings traced around one raster clump into polygons.
///
/// The tracer winds every exterior one way and every hole the other, but which
/// way depends on the grid orientation (a south-up raster flips it), so the
/// absolute sign of a ring's area cannot tell an exterior from a hole. The
/// ring with the largest absolute area is always an exterior: rings winding the
/// same way are exteriors too, and rings winding the other way are holes, each
/// given to the smallest exterior that contains it. Zero-area rings are
/// dropped. Each ring is used exactly once.
fn group_traced_rings(rings: &[Vec<(f64, f64)>]) -> Vec<TracedPolygon> {
    let areas: Vec<f64> = rings.iter().map(|r| ring_signed_area(r)).collect();
    let Some(largest) = (0..rings.len())
        .filter(|&i| areas[i] != 0.0)
        .max_by(|&a, &b| areas[a].abs().total_cmp(&areas[b].abs()))
    else {
        return Vec::new();
    };
    let exterior_positive = areas[largest] > 0.0;

    let mut polygons: Vec<TracedPolygon> = Vec::new();
    let mut exterior_areas: Vec<f64> = Vec::new();
    let mut holes: Vec<&Vec<(f64, f64)>> = Vec::new();
    for (ring, &area) in rings.iter().zip(&areas) {
        if area == 0.0 {
            continue;
        }
        if (area > 0.0) == exterior_positive {
            polygons.push((ring.clone(), Vec::new()));
            exterior_areas.push(area.abs());
        } else {
            holes.push(ring);
        }
    }

    for hole in holes {
        // The midpoint of a hole edge is never on another ring: rings share
        // corners at diagonal pinches, but never edges.
        let test_pt = match (hole.first(), hole.get(1)) {
            (Some(a), Some(b)) => ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5),
            _ => continue,
        };
        let owner = (0..polygons.len())
            .filter(|&i| point_in_ring(test_pt, &polygons[i].0))
            .min_by(|&a, &b| exterior_areas[a].total_cmp(&exterior_areas[b]))
            .unwrap_or(0);
        polygons[owner].1.push(hole.clone());
    }
    polygons
}

fn point_in_ring(pt: (f64, f64), ring: &[(f64, f64)]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut inside = false;
    let (x, y) = pt;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        let intersects = ((yi > y) != (yj > y))
            && (x < (xj - xi) * (y - yi) / (yj - yi + f64::EPSILON) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn normalize_ring(points: &[(f64, f64)]) -> Vec<Coord> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Coord> = points.iter().map(|(x, y)| Coord::xy(*x, *y)).collect();
    if out.len() >= 2 {
        let first = &out[0];
        let last = &out[out.len() - 1];
        if (first.x - last.x).abs() < 1e-12 && (first.y - last.y).abs() < 1e-12 {
            out.pop();
        }
    }
    out
}

fn detect_delimiter(line: &str) -> char {
    if line.contains(',') {
        ','
    } else if line.contains(';') {
        ';'
    } else if line.contains('\t') {
        '\t'
    } else {
        ' '
    }
}

fn split_line(line: &str, delimiter: char) -> Vec<String> {
    if delimiter == ' ' {
        line.split_whitespace().map(|s| s.trim().to_string()).collect()
    } else {
        line.split(delimiter)
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect()
    }
}

fn parse_csv_table(path: &str) -> Result<(Vec<String>, Vec<Vec<String>>), ToolError> {
    let file = File::open(path)
        .map_err(|e| ToolError::Execution(format!("failed opening csv file '{}': {e}", path)))?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();
    let header_line = lines
        .next()
        .ok_or_else(|| ToolError::Validation("csv file is empty".to_string()))?
        .map_err(|e| ToolError::Execution(format!("failed reading csv header: {e}")))?;
    let delimiter = detect_delimiter(&header_line);
    let headers = split_line(&header_line, delimiter);
    if headers.is_empty() {
        return Err(ToolError::Validation("csv header has no fields".to_string()));
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in lines {
        let line = line
            .map_err(|e| ToolError::Execution(format!("failed reading csv line: {e}")))?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = split_line(&line, delimiter);
        if fields.len() != headers.len() {
            return Err(ToolError::Validation(format!(
                "csv row has {} fields but header has {}",
                fields.len(),
                headers.len()
            )));
        }
        rows.push(fields);
    }
    Ok((headers, rows))
}

fn infer_field_type(samples: &[String]) -> FieldType {
    let mut all_bool = true;
    let mut all_int = true;
    let mut all_float = true;
    for s in samples {
        if s.trim().is_empty() {
            continue;
        }
        if s.parse::<bool>().is_err() {
            all_bool = false;
        }
        if s.parse::<i64>().is_err() {
            all_int = false;
        }
        if s.parse::<f64>().is_err() {
            all_float = false;
        }
    }
    if all_int {
        FieldType::Integer
    } else if all_float {
        FieldType::Float
    } else if all_bool {
        FieldType::Boolean
    } else {
        FieldType::Text
    }
}

fn parse_typed_value(value: &str, field_type: FieldType) -> FieldValue {
    let s = value.trim();
    if s.is_empty() {
        return FieldValue::Null;
    }
    match field_type {
        FieldType::Integer => s
            .parse::<i64>()
            .map(FieldValue::Integer)
            .unwrap_or(FieldValue::Null),
        FieldType::Float => s
            .parse::<f64>()
            .map(FieldValue::Float)
            .unwrap_or(FieldValue::Null),
        FieldType::Boolean => s
            .parse::<bool>()
            .map(FieldValue::Boolean)
            .unwrap_or(FieldValue::Null),
        _ => FieldValue::Text(s.to_string()),
    }
}

fn field_value_to_csv(value: &FieldValue) -> String {
    match value {
        FieldValue::Null => "null".to_string(),
        FieldValue::Text(s) | FieldValue::Date(s) | FieldValue::DateTime(s) => {
            format!("\"{}\"", s.replace('"', "\"\""))
        }
        FieldValue::Boolean(v) => v.to_string(),
        FieldValue::Integer(v) => v.to_string(),
        FieldValue::Float(v) => v.to_string(),
        FieldValue::Blob(_) => "\"<blob>\"".to_string(),
    }
}

impl Tool for AddPointCoordinatesToTableTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "add_point_coordinates_to_table",
            display_name: "AddPointCoordinatesToTable",
            summary: "Copies a point layer and appends XCOORD and YCOORD attribute fields.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input point vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("points.geojson"));
        defaults.insert("output".to_string(), json!("points_with_coords.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("samples.gpkg"));
        example_args.insert("output".to_string(), json!("samples_with_coords.geojson"));

        ToolManifest {
            id: "add_point_coordinates_to_table".to_string(),
            display_name: "AddPointCoordinatesToTable".to_string(),
            summary: "Copies a point layer and appends XCOORD and YCOORD attribute fields.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input point vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Append X and Y coordinate fields to a point layer.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "attributes".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running add_point_coordinates_to_table");
        let input = read_vector_layer(&input_path, "input")?;
        if !matches!(input.geom_type, Some(GeometryType::Point)) {
            return Err(ToolError::Validation(
                "input vector layer must have Point geometry type".to_string(),
            ));
        }

        let mut output = Layer::new(input.name.clone()).with_geom_type(GeometryType::Point);
        apply_input_crs_to_layer(&input, &mut output);
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }
        output.add_field(FieldDef::new("XCOORD", FieldType::Float).width(18).precision(8));
        output.add_field(FieldDef::new("YCOORD", FieldType::Float).width(18).precision(8));

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        for (feature_idx, feature) in input.features.iter().enumerate() {
            let (x, y) = match &feature.geometry {
                Some(Geometry::Point(coord)) => (coord.x, coord.y),
                Some(_) => {
                    return Err(ToolError::Validation(
                        "encountered non-point geometry while converting add_point_coordinates_to_table".to_string(),
                    ));
                }
                None => {
                    return Err(ToolError::Validation(
                        "point features must contain geometry".to_string(),
                    ));
                }
            };

            let mut attrs = input
                .schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    (
                        field.name.as_str(),
                        feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null),
                    )
                })
                .collect::<Vec<_>>();
            attrs.push(("XCOORD", FieldValue::Float(x)));
            attrs.push(("YCOORD", FieldValue::Float(y)));
            output
                .add_feature(feature.geometry.clone(), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            coalescer.emit_unit_fraction(ctx.progress, (feature_idx + 1) as f64 / total);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for CleanVectorTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "clean_vector",
            display_name: "CleanVector",
            summary: "Removes null and invalid vector geometries (e.g., undersized lines/polygons) while preserving valid features and attributes.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.geojson"));
        defaults.insert("output".to_string(), json!("cleaned.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("linework.gpkg"));
        example_args.insert("output".to_string(), json!("linework_cleaned.geojson"));

        ToolManifest {
            id: "clean_vector".to_string(),
            display_name: "CleanVector".to_string(),
            summary: "Removes null and invalid vector geometries (e.g., undersized lines/polygons) while preserving valid features and attributes.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Drop null and invalid features from a vector layer.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "cleaning".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running clean_vector");
        let input = read_vector_layer(&input_path, "input")?;

        let mut output = Layer::new(input.name.clone());
        output.geom_type = input.geom_type;
        apply_input_crs_to_layer(&input, &mut output);
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let prepared_rows: Vec<(Option<Geometry>, Vec<FieldValue>)> = input
            .features
            .par_iter()
            .map(|feature| {
                let cleaned = feature.geometry.as_ref().and_then(clean_geometry);
                let attr_values = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                    .collect::<Vec<_>>();
                (cleaned, attr_values)
            })
            .collect();

        for (feature_idx, (cleaned, attr_values)) in prepared_rows.into_iter().enumerate() {
            if let Some(geometry) = cleaned {
                let attrs = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, field)| {
                        (
                            field.name.as_str(),
                            attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                        )
                    })
                    .collect::<Vec<_>>();
                output
                    .add_feature(Some(geometry), &attrs)
                    .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            }
            coalescer.emit_unit_fraction(ctx.progress, (feature_idx + 1) as f64 / total);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for FixDanglingArcsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "fix_dangling_arcs",
            display_name: "FixDanglingArcs",
            summary: "Fixes undershot and overshot dangling arcs in a line network by snapping line endpoints within a threshold distance.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input polyline vector path.", required: true },
                ToolParamSpec { name: "snap", description: "Snap distance threshold in map units.", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("lines.gpkg"));
        defaults.insert("snap".to_string(), json!(2.0));
        defaults.insert("output".to_string(), json!("lines_fixed.geojson"));

        let mut example = ToolArgs::new();
        example.insert("input".to_string(), json!("stream_network.gpkg"));
        example.insert("snap".to_string(), json!(5.0));
        example.insert("output".to_string(), json!("stream_network_fixed.gpkg"));

        ToolManifest {
            id: "fix_dangling_arcs".to_string(),
            display_name: "FixDanglingArcs".to_string(),
            summary: "Fixes undershot and overshot dangling arcs in a line network by snapping line endpoints within a threshold distance.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input polyline vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "snap".to_string(), description: "Snap distance threshold in map units.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "fix_network".to_string(),
                description: "Fix dangling arcs in a polyline network.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "topology".to_string(), "lines".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let snap = parse_optional_f64(args, "snap")?
            .ok_or_else(|| ToolError::Validation("parameter 'snap' is required".to_string()))?;
        if snap <= 0.0 {
            return Err(ToolError::Validation(
                "parameter 'snap' must be greater than 0".to_string(),
            ));
        }
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let snap_dist = parse_optional_f64(args, "snap")?
            .ok_or_else(|| ToolError::Validation("parameter 'snap' is required".to_string()))?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running fix_dangling_arcs");
        let coalescer = PercentCoalescer::new(1, 99);
        let input = read_vector_layer(&input_path, "input")?;
        if !matches!(input.geom_type, Some(GeometryType::LineString | GeometryType::MultiLineString)) {
            return Err(ToolError::Validation(
                "input vector layer must have LineString or MultiLineString geometry type".to_string(),
            ));
        }

        let (parts, feature_part_ids) = collect_line_parts(&input);
        if parts.is_empty() {
            let mut passthrough = Layer::new(input.name.clone());
            passthrough.geom_type = input.geom_type;
            passthrough.crs = input.crs.clone();
            for field in input.schema.fields() {
                passthrough.add_field(field.clone());
            }
            let prepared_rows: Vec<(Option<Geometry>, Vec<FieldValue>)> = input
                .features
                .par_iter()
                .map(|feature| {
                    let attr_values = input
                        .schema
                        .fields()
                        .iter()
                        .enumerate()
                        .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                        .collect::<Vec<_>>();
                    (feature.geometry.clone(), attr_values)
                })
                .collect();
            for (geometry, attr_values) in prepared_rows {
                let attrs = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, field)| {
                        (
                            field.name.as_str(),
                            attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                        )
                    })
                    .collect::<Vec<_>>();
                passthrough
                    .add_feature(geometry, &attrs)
                    .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            }
            return write_vector_output(&passthrough, &output_path);
        }

        let mut segments: Vec<SnapSegment> = Vec::new();
        for (part_id, part) in parts.iter().enumerate() {
            for i in 1..part.len() {
                segments.push(SnapSegment {
                    part_id,
                    start: part[i - 1].clone(),
                    end: part[i].clone(),
                });
            }
        }

        let precision = f64::EPSILON * 10.0;
        let mut fixed_parts: Vec<Vec<Coord>> = vec![Vec::new(); parts.len()];
        let total_parts = parts.len().max(1) as f64;

        for (part_id, part) in parts.iter().enumerate() {
            if part.len() < 2 {
                fixed_parts[part_id] = part.clone();
                continue;
            }

            let mut new_points: Vec<Coord> = Vec::new();
            let start = part[0].clone();
            let second = part[1].clone();

            if let Some(candidate) = find_best_snap_candidate(&start, part_id, &segments, snap_dist) {
                if candidate.distance >= precision {
                    let d_current = point_to_segment_distance(&candidate.nearest, &start, &second);
                    if (d_current - candidate.distance).abs() <= precision {
                        new_points.push(candidate.nearest.clone());
                        new_points.push(start.clone());
                    } else {
                        let intersection = segment_intersection_point(
                            &start,
                            &second,
                            &candidate.segment.start,
                            &candidate.segment.end,
                            precision,
                        )
                        .unwrap_or(candidate.nearest.clone());
                        if coord_distance(&second, &intersection) > precision {
                            new_points.push(intersection);
                        }
                    }
                } else {
                    new_points.push(start.clone());
                }
            } else {
                new_points.push(start.clone());
            }

            for coord in part.iter().skip(1).take(part.len().saturating_sub(2)) {
                new_points.push(coord.clone());
            }

            let end_prev = part[part.len() - 2].clone();
            let end = part[part.len() - 1].clone();

            if let Some(candidate) = find_best_snap_candidate(&end, part_id, &segments, snap_dist) {
                if candidate.distance >= precision {
                    let d_current = point_to_segment_distance(&candidate.nearest, &end_prev, &end);
                    let endpoint = if (d_current - candidate.distance).abs() <= precision {
                        new_points.push(end.clone());
                        candidate.nearest.clone()
                    } else {
                        segment_intersection_point(
                            &end_prev,
                            &end,
                            &candidate.segment.start,
                            &candidate.segment.end,
                            precision,
                        )
                        .unwrap_or(candidate.nearest.clone())
                    };

                    if new_points
                        .last()
                        .map(|last| coord_distance(last, &endpoint) > precision)
                        .unwrap_or(true)
                    {
                        new_points.push(endpoint);
                    }
                } else {
                    new_points.push(end.clone());
                }
            } else {
                new_points.push(end.clone());
            }

            let cleaned = dedupe_consecutive_coords(&new_points, precision);
            fixed_parts[part_id] = if cleaned.len() >= 2 { cleaned } else { part.clone() };
            coalescer.emit_unit_fraction(ctx.progress, (part_id + 1) as f64 / total_parts);
        }

        let mut output = Layer::new(input.name.clone());
        output.geom_type = input.geom_type;
        output.crs = input.crs.clone();
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }

        let prepared_rows: Vec<(Option<Geometry>, Vec<FieldValue>)> = input
            .features
            .par_iter()
            .enumerate()
            .map(|(feature_idx, feature)| {
                let part_ids = &feature_part_ids[feature_idx];
                let out_geom = match &feature.geometry {
                    Some(Geometry::LineString(_)) => {
                        let geom = part_ids
                            .first()
                            .and_then(|id| fixed_parts.get(*id))
                            .cloned()
                            .filter(|coords| coords.len() >= 2)
                            .map(Geometry::line_string);
                        geom.or_else(|| feature.geometry.clone())
                    }
                    Some(Geometry::MultiLineString(_)) => {
                        let lines = part_ids
                            .iter()
                            .filter_map(|id| fixed_parts.get(*id))
                            .filter(|coords| coords.len() >= 2)
                            .cloned()
                            .collect::<Vec<_>>();
                        if lines.is_empty() {
                            feature.geometry.clone()
                        } else {
                            Some(Geometry::multi_line_string(lines))
                        }
                    }
                    Some(_) | None => feature.geometry.clone(),
                };

                let attr_values = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                    .collect::<Vec<_>>();
                (out_geom, attr_values)
            })
            .collect();

        for (out_geom, attr_values) in prepared_rows {
            let attrs = input
                .schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    (
                        field.name.as_str(),
                        attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                    )
                })
                .collect::<Vec<_>>();
            output
                .add_feature(out_geom, &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for TopologyValidationReportTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "topology_validation_report",
            display_name: "TopologyValidationReport",
            summary: "Audits a vector layer for topology issues and writes a per-feature CSV report.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output CSV path.", required: true },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.gpkg"));
        defaults.insert("output".to_string(), json!("topology_report.csv"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("parcels.gpkg"));
        example_args.insert("output".to_string(), json!("parcels_topology_report.csv"));

        ToolManifest {
            id: "topology_validation_report".to_string(),
            display_name: "TopologyValidationReport".to_string(),
            summary: "Audits a vector layer for topology issues and writes a per-feature CSV report.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output CSV path.".to_string(), required: true },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Generate a CSV report of topology issues for a vector layer.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "topology".to_string(), "qa".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let output = parse_optional_output_path(args, "output")?
            .ok_or_else(|| ToolError::Validation("missing required parameter 'output'".to_string()))?;
        if output
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("csv"))
            != Some(true)
        {
            return Err(ToolError::Validation("output must be a .csv path".to_string()));
        }
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .ok_or_else(|| ToolError::Validation("missing required parameter 'output'".to_string()))?;

        ctx.progress.info("running topology_validation_report");
        let input = read_vector_layer(&input_path, "input")?;
        ensure_parent_dir(&output_path)?;

        let mut csv = String::from("feature_fid,geometry_type,issue_type,detail\n");
        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);

        let issue_rows: Vec<(u64, String, Vec<TopologyIssue>)> = input
            .features
            .par_iter()
            .map(|feature| {
                let geom_type = feature
                    .geometry
                    .as_ref()
                    .map(|geom| format!("{:?}", geom.geom_type()))
                    .unwrap_or_else(|| "Null".to_string());

                let issues = match feature.geometry.as_ref() {
                    Some(geometry) if geometry.is_empty() => vec![TopologyIssue {
                        issue_type: "empty_geometry".to_string(),
                        detail: "geometry is empty".to_string(),
                    }],
                    Some(geometry) => collect_topology_issues(geometry),
                    None => vec![TopologyIssue {
                        issue_type: "null_geometry".to_string(),
                        detail: "feature has no geometry".to_string(),
                    }],
                };

                (feature.fid, geom_type, issues)
            })
            .collect();

        for (feature_idx, (fid, geom_type, issues)) in issue_rows.into_iter().enumerate() {
            for issue in issues {
                csv.push_str(&format!(
                    "{},{},{},{}\n",
                    fid,
                    csv_escape(&geom_type),
                    csv_escape(&issue.issue_type),
                    csv_escape(&issue.detail)
                ));
            }

            coalescer.emit_unit_fraction(ctx.progress, (feature_idx + 1) as f64 / total);
        }

        std::fs::write(&output_path, csv)
            .map_err(|e| ToolError::Execution(format!("failed writing topology report: {e}")))?;

        let mut outputs = BTreeMap::new();
        outputs.insert("path".to_string(), json!(output_path.to_string_lossy().to_string()));
        Ok(ToolRunResult { outputs })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TopologyRuleType {
    LineMustNotSelfIntersect,
    PolygonMustNotOverlap,
    PolygonMustNotHaveGaps,
    LineMustNotHaveDangles,
    PointMustBeCoveredByLine,
    LineEndpointsMustSnapWithinTolerance,
}

impl TopologyRuleType {
    fn id(self) -> &'static str {
        match self {
            Self::LineMustNotSelfIntersect => "line_must_not_self_intersect",
            Self::PolygonMustNotOverlap => "polygon_must_not_overlap",
            Self::PolygonMustNotHaveGaps => "polygon_must_not_have_gaps",
            Self::LineMustNotHaveDangles => "line_must_not_have_dangles",
            Self::PointMustBeCoveredByLine => "point_must_be_covered_by_line",
            Self::LineEndpointsMustSnapWithinTolerance => "line_endpoints_must_snap_within_tolerance",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "line_must_not_self_intersect" => Some(Self::LineMustNotSelfIntersect),
            "polygon_must_not_overlap" => Some(Self::PolygonMustNotOverlap),
            "polygon_must_not_have_gaps" => Some(Self::PolygonMustNotHaveGaps),
            "line_must_not_have_dangles" => Some(Self::LineMustNotHaveDangles),
            "point_must_be_covered_by_line" => Some(Self::PointMustBeCoveredByLine),
            "line_endpoints_must_snap_within_tolerance" => Some(Self::LineEndpointsMustSnapWithinTolerance),
            _ => None,
        }
    }
}

struct TopologyRuleViolation {
    rule_type: TopologyRuleType,
    feature_fid: i64,
    related_fid: Option<i64>,
    detail: String,
    anchor: Coord,
}

struct IndexedPolygonFeature {
    fid: u64,
    anchor: Coord,
    topo: TopologyGeometry,
}

struct IndexedLineFeature {
    topo: TopologyGeometry,
}

struct LineEndpointRecord {
    fid: u64,
    coord: Coord,
}

fn build_indexed_polygon_features(input: &Layer) -> Result<Vec<IndexedPolygonFeature>, ToolError> {
    let prepared: Result<Vec<Option<IndexedPolygonFeature>>, ToolError> = input
        .features
        .par_iter()
        .map(|feature| {
            let Some(geometry) = feature.geometry.as_ref() else {
                return Ok(None);
            };
            if !matches!(geometry, Geometry::Polygon { .. } | Geometry::MultiPolygon(_)) {
                return Ok(None);
            }
            let Some(anchor) = geometry_anchor_coord(geometry) else {
                return Ok(None);
            };
            let topo = topology_from_wkb(&geometry.to_wkb()).map_err(|e| {
                ToolError::Execution(format!(
                    "failed converting feature {} polygon geometry for topology checks: {e}",
                    feature.fid
                ))
            })?;
            Ok(Some(IndexedPolygonFeature {
                fid: feature.fid,
                anchor,
                topo,
            }))
        })
        .collect();
    Ok(prepared?.into_iter().flatten().collect())
}

fn build_indexed_line_features(input: &Layer) -> Result<Vec<IndexedLineFeature>, ToolError> {
    let prepared: Result<Vec<Option<IndexedLineFeature>>, ToolError> = input
        .features
        .par_iter()
        .map(|feature| {
            let Some(geometry) = feature.geometry.as_ref() else {
                return Ok(None);
            };
            if !matches!(geometry, Geometry::LineString(_) | Geometry::MultiLineString(_)) {
                return Ok(None);
            }
            let topo = topology_from_wkb(&geometry.to_wkb()).map_err(|e| {
                ToolError::Execution(format!(
                    "failed converting feature {} line geometry for topology checks: {e}",
                    feature.fid
                ))
            })?;
            Ok(Some(IndexedLineFeature { topo }))
        })
        .collect();
    Ok(prepared?.into_iter().flatten().collect())
}

fn collect_line_endpoint_records(input: &Layer) -> Vec<LineEndpointRecord> {
    let per_feature: Vec<Vec<LineEndpointRecord>> = input
        .features
        .par_iter()
        .map(|feature| {
            let Some(geometry) = feature.geometry.as_ref() else {
                return Vec::new();
            };
            let mut endpoints = Vec::<LineEndpointRecord>::new();
            match geometry {
                Geometry::LineString(coords) => {
                    if coords.len() >= 2 {
                        endpoints.push(LineEndpointRecord {
                            fid: feature.fid,
                            coord: coords[0].clone(),
                        });
                        endpoints.push(LineEndpointRecord {
                            fid: feature.fid,
                            coord: coords[coords.len() - 1].clone(),
                        });
                    }
                }
                Geometry::MultiLineString(parts) => {
                    for part in parts {
                        if part.len() >= 2 {
                            endpoints.push(LineEndpointRecord {
                                fid: feature.fid,
                                coord: part[0].clone(),
                            });
                            endpoints.push(LineEndpointRecord {
                                fid: feature.fid,
                                coord: part[part.len() - 1].clone(),
                            });
                        }
                    }
                }
                _ => {}
            }
            endpoints
        })
        .collect();
    per_feature.into_iter().flatten().collect()
}

fn expand_topology_envelope(env: TopologyEnvelope, distance: f64) -> TopologyEnvelope {
    TopologyEnvelope::new(
        env.min_x - distance,
        env.min_y - distance,
        env.max_x + distance,
        env.max_y + distance,
    )
}

fn geometry_anchor_coord(geometry: &Geometry) -> Option<Coord> {
    match geometry {
        Geometry::Point(coord) => Some(coord.clone()),
        Geometry::MultiPoint(coords) | Geometry::LineString(coords) => coords.first().cloned(),
        Geometry::MultiLineString(parts) => parts.first().and_then(|coords| coords.first()).cloned(),
        Geometry::Polygon { exterior, .. } => exterior.0.first().cloned(),
        Geometry::MultiPolygon(polys) => polys
            .first()
            .and_then(|(exterior, _)| exterior.0.first())
            .cloned(),
        Geometry::GeometryCollection(parts) => parts.iter().find_map(geometry_anchor_coord),
    }
}

fn parse_topology_rule_set(args: &ToolArgs) -> Result<Vec<TopologyRuleType>, ToolError> {
    fn parse_rule_array(values: &[serde_json::Value]) -> Result<Vec<TopologyRuleType>, ToolError> {
        let mut out = Vec::<TopologyRuleType>::new();
        for value in values {
            match value {
                serde_json::Value::String(rule_name) => {
                    let rule = TopologyRuleType::parse(rule_name).ok_or_else(|| {
                        ToolError::Validation(format!("unsupported rule_type '{}'", rule_name))
                    })?;
                    if !out.contains(&rule) {
                        out.push(rule);
                    }
                }
                serde_json::Value::Object(obj) => {
                    let enabled = obj.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
                    if !enabled {
                        continue;
                    }
                    let rule_name = obj
                        .get("rule_type")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            ToolError::Validation("rule entries must include string rule_type".to_string())
                        })?;
                    let rule = TopologyRuleType::parse(rule_name).ok_or_else(|| {
                        ToolError::Validation(format!("unsupported rule_type '{}'", rule_name))
                    })?;
                    if !out.contains(&rule) {
                        out.push(rule);
                    }
                }
                _ => {
                    return Err(ToolError::Validation(
                        "rule_set array entries must be strings or objects".to_string(),
                    ));
                }
            }
        }
        Ok(out)
    }

    let fallback = vec![
        TopologyRuleType::LineMustNotSelfIntersect,
        TopologyRuleType::PolygonMustNotOverlap,
        TopologyRuleType::PolygonMustNotHaveGaps,
        TopologyRuleType::LineMustNotHaveDangles,
        TopologyRuleType::PointMustBeCoveredByLine,
        TopologyRuleType::LineEndpointsMustSnapWithinTolerance,
    ];

    let Some(raw) = args.get("rule_set") else {
        return Ok(fallback);
    };

    match raw {
        serde_json::Value::Array(values) => {
            let rules = parse_rule_array(values)?;
            if rules.is_empty() {
                return Err(ToolError::Validation("rule_set resolved to zero enabled rules".to_string()));
            }
            Ok(rules)
        }
        serde_json::Value::Object(obj) => {
            let Some(values) = obj.get("rules").and_then(|v| v.as_array()) else {
                return Err(ToolError::Validation(
                    "rule_set object must contain a rules array".to_string(),
                ));
            };
            let rules = parse_rule_array(values)?;
            if rules.is_empty() {
                return Err(ToolError::Validation("rule_set resolved to zero enabled rules".to_string()));
            }
            Ok(rules)
        }
        serde_json::Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(fallback);
            }

            let source_text = if Path::new(trimmed).exists() {
                std::fs::read_to_string(trimmed).map_err(|e| {
                    ToolError::Validation(format!("failed reading rule_set file '{}': {e}", trimmed))
                })?
            } else {
                trimmed.to_string()
            };

            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&source_text) {
                return match parsed {
                    serde_json::Value::Array(values) => {
                        let rules = parse_rule_array(&values)?;
                        if rules.is_empty() {
                            Err(ToolError::Validation("rule_set resolved to zero enabled rules".to_string()))
                        } else {
                            Ok(rules)
                        }
                    }
                    serde_json::Value::Object(obj) => {
                        let Some(values) = obj.get("rules").and_then(|v| v.as_array()) else {
                            return Err(ToolError::Validation(
                                "rule_set object must contain a rules array".to_string(),
                            ));
                        };
                        let rules = parse_rule_array(values)?;
                        if rules.is_empty() {
                            Err(ToolError::Validation("rule_set resolved to zero enabled rules".to_string()))
                        } else {
                            Ok(rules)
                        }
                    }
                    _ => Err(ToolError::Validation(
                        "rule_set JSON must be an array or object".to_string(),
                    )),
                };
            }

            let mut rules = Vec::<TopologyRuleType>::new();
            for token in source_text.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()) {
                let rule = TopologyRuleType::parse(token)
                    .ok_or_else(|| ToolError::Validation(format!("unsupported rule_type '{}'", token)))?;
                if !rules.contains(&rule) {
                    rules.push(rule);
                }
            }
            if rules.is_empty() {
                Err(ToolError::Validation("rule_set resolved to zero enabled rules".to_string()))
            } else {
                Ok(rules)
            }
        }
        _ => Err(ToolError::Validation(
            "rule_set must be an array, object, or string".to_string(),
        )),
    }
}

impl Tool for TopologyRuleValidateTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "topology_rule_validate",
            display_name: "Topology Rule Validate",
            summary: "Validates vector topology against rule-set checks (self-intersection, overlap, gaps, dangles, point coverage, endpoint snapping) and emits feature-level violations.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "rule_set", description: "Rule configuration as JSON array/object, CSV string, or file path. Defaults to all 6 MVP rules. Supported: line_must_not_self_intersect, polygon_must_not_overlap, polygon_must_not_have_gaps, line_must_not_have_dangles, point_must_be_covered_by_line, line_endpoints_must_snap_within_tolerance.", required: false },
                ToolParamSpec { name: "snap_tolerance", description: "Tolerance for line_endpoints_must_snap_within_tolerance rule in coordinate units. Defaults to 1.0.", required: false },
                ToolParamSpec { name: "output", description: "Output vector path for violations.", required: false },
                ToolParamSpec { name: "report", description: "Optional JSON summary report path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.gpkg"));
        defaults.insert("rule_set".to_string(), json!([
            "line_must_not_self_intersect",
            "polygon_must_not_overlap",
            "polygon_must_not_have_gaps",
            "line_must_not_have_dangles",
            "point_must_be_covered_by_line",
            "line_endpoints_must_snap_within_tolerance"
        ]));
        defaults.insert("snap_tolerance".to_string(), json!(1.0));
        defaults.insert("output".to_string(), json!("topology_rule_violations.gpkg"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("network.gpkg"));
        example_args.insert("rule_set".to_string(), json!([
            "line_must_not_self_intersect",
            "line_endpoints_must_snap_within_tolerance"
        ]));
        example_args.insert("snap_tolerance".to_string(), json!(0.5));
        example_args.insert("output".to_string(), json!("network_topology_violations.gpkg"));
        example_args.insert("report".to_string(), json!("network_topology_violations.json"));

        ToolManifest {
            id: "topology_rule_validate".to_string(),
            display_name: "Topology Rule Validate".to_string(),
            summary: "Validates vector topology against rule-set checks (self-intersection, overlap, gaps, dangles, point coverage, endpoint snapping) and emits feature-level violations.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "rule_set".to_string(), description: "Rule configuration as JSON array/object, CSV string, or file path. Defaults to all 6 MVP rules. Supported: line_must_not_self_intersect, polygon_must_not_overlap, polygon_must_not_have_gaps, line_must_not_have_dangles, point_must_be_covered_by_line, line_endpoints_must_snap_within_tolerance.".to_string(), required: false },
                ToolParamDescriptor { name: "snap_tolerance".to_string(), description: "Tolerance for line_endpoints_must_snap_within_tolerance rule in coordinate units. Defaults to 1.0.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path for violations. If omitted, derived beside input.".to_string(), required: false },
                ToolParamDescriptor { name: "report".to_string(), description: "Optional JSON summary report path.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "comprehensive_topology_check".to_string(),
                description: "Validate network topology including self-intersections, dangles, and endpoint snapping.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "topology".to_string(), "rules".to_string(), "qa".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        if std::fs::metadata(&input_path).is_err() {
            return Err(ToolError::Validation(format!("input '{}' does not exist", input_path)));
        }

        let _ = parse_topology_rule_set(args)?;

        if let Some(output) = parse_optional_output_path(args, "output")? {
            let _ = VectorFormat::detect(&output)
                .map_err(|e| ToolError::Validation(format!("unsupported output vector path: {e}")))?;
        }

        if let Some(report) = parse_optional_output_path(args, "report")? {
            if report.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("json")) != Some(true) {
                return Err(ToolError::Validation("report must be a .json path".to_string()));
            }
        }

        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));
        let report_path = parse_optional_output_path(args, "report")?;
        let rules = parse_topology_rule_set(args)?;

        ctx.progress.info("running topology_rule_validate");
        let input = read_vector_layer(&input_path, "input")?;
        let mut violations = Vec::<TopologyRuleViolation>::new();
        let polygon_features = if rules.contains(&TopologyRuleType::PolygonMustNotOverlap)
            || rules.contains(&TopologyRuleType::PolygonMustNotHaveGaps)
        {
            Some(build_indexed_polygon_features(&input)?)
        } else {
            None
        };
        let line_features = if rules.contains(&TopologyRuleType::PointMustBeCoveredByLine) {
            Some(build_indexed_line_features(&input)?)
        } else {
            None
        };
        let line_endpoints = if rules.contains(&TopologyRuleType::LineMustNotHaveDangles)
            || rules.contains(&TopologyRuleType::LineEndpointsMustSnapWithinTolerance)
        {
            Some(collect_line_endpoint_records(&input))
        } else {
            None
        };

        if rules.contains(&TopologyRuleType::LineMustNotSelfIntersect) {
            let self_intersections: Vec<TopologyRuleViolation> = input
                .features
                .par_iter()
                .flat_map(|feature| {
                    let Some(geometry) = feature.geometry.as_ref() else {
                        return Vec::new();
                    };
                    let Some(anchor) = geometry_anchor_coord(geometry) else {
                        return Vec::new();
                    };
                    collect_topology_issues(geometry)
                        .into_iter()
                        .filter(|issue| issue.issue_type == "linestring_self_intersection")
                        .map(|issue| TopologyRuleViolation {
                            rule_type: TopologyRuleType::LineMustNotSelfIntersect,
                            feature_fid: feature.fid as i64,
                            related_fid: None,
                            detail: issue.detail,
                            anchor: anchor.clone(),
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            violations.extend(self_intersections);
        }

        if rules.contains(&TopologyRuleType::PolygonMustNotOverlap) {
            let polygon_features = polygon_features.as_ref().expect("polygon features prepared");
            let polygon_geometries = polygon_features
                .iter()
                .map(|feature| feature.topo.clone())
                .collect::<Vec<_>>();
            let polygon_index = SpatialIndex::build_str(&polygon_geometries, 16);

            for (i, polygon_feature) in polygon_features.iter().enumerate() {
                let fid_a = polygon_feature.fid;
                let anchor_a = &polygon_feature.anchor;
                let topo_a = &polygon_feature.topo;
                for j in polygon_index.query_geometry(topo_a) {
                    if j <= i {
                        continue;
                    }
                    let other = &polygon_features[j];
                    let fid_b = other.fid;
                    let anchor_b = &other.anchor;
                    let topo_b = &other.topo;
                    if topology_overlaps(topo_a, topo_b) {
                        violations.push(TopologyRuleViolation {
                            rule_type: TopologyRuleType::PolygonMustNotOverlap,
                            feature_fid: fid_a as i64,
                            related_fid: Some(fid_b as i64),
                            detail: format!("overlaps with feature {}", fid_b),
                            anchor: anchor_a.clone(),
                        });
                        violations.push(TopologyRuleViolation {
                            rule_type: TopologyRuleType::PolygonMustNotOverlap,
                            feature_fid: fid_b as i64,
                            related_fid: Some(fid_a as i64),
                            detail: format!("overlaps with feature {}", fid_a),
                            anchor: anchor_b.clone(),
                        });
                    }
                }
            }
        }

        if rules.contains(&TopologyRuleType::PointMustBeCoveredByLine) {
            let line_features = line_features.as_ref().expect("line features prepared");
            let line_geometries = line_features
                .iter()
                .map(|feature| feature.topo.clone())
                .collect::<Vec<_>>();
            let line_index = SpatialIndex::build_str(&line_geometries, 16);

            let uncovered_points: Result<Vec<Option<TopologyRuleViolation>>, ToolError> = input
                .features
                .par_iter()
                .map(|feature| {
                    let Some(geometry) = feature.geometry.as_ref() else {
                        return Ok(None);
                    };
                    if !matches!(geometry, Geometry::Point(_)) {
                        return Ok(None);
                    }
                    let Some(anchor) = geometry_anchor_coord(geometry) else {
                        return Ok(None);
                    };

                    let point_topo = topology_from_wkb(&geometry.to_wkb()).map_err(|e| {
                        ToolError::Execution(format!(
                            "failed converting feature {} point geometry for coverage checks: {e}",
                            feature.fid
                        ))
                    })?;

                    let covered = line_index
                        .query_geometry(&point_topo)
                        .into_iter()
                        .any(|line_idx| geometry_distance(&point_topo, &line_features[line_idx].topo) < 1e-9);

                    if covered {
                        Ok(None)
                    } else {
                        Ok(Some(TopologyRuleViolation {
                            rule_type: TopologyRuleType::PointMustBeCoveredByLine,
                            feature_fid: feature.fid as i64,
                            related_fid: None,
                            detail: "point not on any line".to_string(),
                            anchor,
                        }))
                    }
                })
                .collect();
            violations.extend(uncovered_points?.into_iter().flatten());
        }

        if rules.contains(&TopologyRuleType::LineMustNotHaveDangles) {
            const DANGLE_EPSILON: f64 = 1e-9;

            let line_endpoints = line_endpoints.as_ref().expect("line endpoints prepared");
            let endpoint_geometries = line_endpoints
                .iter()
                .map(|endpoint| TopologyGeometry::Point(TopoCoord::xy(endpoint.coord.x, endpoint.coord.y)))
                .collect::<Vec<_>>();
            let endpoint_index = SpatialIndex::build_str(&endpoint_geometries, 16);

            for endpoint in line_endpoints {
                let mut connected = false;
                let env = TopologyEnvelope::new(
                    endpoint.coord.x - DANGLE_EPSILON,
                    endpoint.coord.y - DANGLE_EPSILON,
                    endpoint.coord.x + DANGLE_EPSILON,
                    endpoint.coord.y + DANGLE_EPSILON,
                );
                for candidate_idx in endpoint_index.query_envelope(env) {
                    let candidate = &line_endpoints[candidate_idx];
                    if candidate.fid == endpoint.fid {
                        continue;
                    }
                    if coord_dist(
                        TopoCoord::xy(endpoint.coord.x, endpoint.coord.y),
                        TopoCoord::xy(candidate.coord.x, candidate.coord.y),
                    ) < DANGLE_EPSILON
                    {
                        connected = true;
                        break;
                    }
                }
                if !connected {
                    violations.push(TopologyRuleViolation {
                        rule_type: TopologyRuleType::LineMustNotHaveDangles,
                        feature_fid: endpoint.fid as i64,
                        related_fid: None,
                        detail: format!("endpoint at ({}, {}) does not connect to other lines", endpoint.coord.x, endpoint.coord.y),
                        anchor: endpoint.coord.clone(),
                    });
                }
            }
        }

        if rules.contains(&TopologyRuleType::LineEndpointsMustSnapWithinTolerance) {
            let snap_tolerance = args
                .get("snap_tolerance")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);

            let line_endpoints = line_endpoints.as_ref().expect("line endpoints prepared");
            let endpoint_geometries = line_endpoints
                .iter()
                .map(|endpoint| TopologyGeometry::Point(TopoCoord::xy(endpoint.coord.x, endpoint.coord.y)))
                .collect::<Vec<_>>();
            let endpoint_index = SpatialIndex::build_str(&endpoint_geometries, 16);

            // An endpoint satisfies the rule when ANY endpoint of a different
            // feature lies within the tolerance - including an exactly
            // coincident one. The previous nearest-k form skipped distances
            // <= 1e-9 outright, so a perfectly connected endpoint pair (the
            // ideal state) was reported as a violation, and it accepted the
            // same feature's own other endpoint as a "connection" (issue #8).
            for endpoint in line_endpoints.iter() {
                let env = TopologyEnvelope::new(
                    endpoint.coord.x - snap_tolerance,
                    endpoint.coord.y - snap_tolerance,
                    endpoint.coord.x + snap_tolerance,
                    endpoint.coord.y + snap_tolerance,
                );
                let connected = endpoint_index.query_envelope(env).into_iter().any(|candidate_idx| {
                    let candidate = &line_endpoints[candidate_idx];
                    candidate.fid != endpoint.fid
                        && coord_dist(
                            TopoCoord::xy(endpoint.coord.x, endpoint.coord.y),
                            TopoCoord::xy(candidate.coord.x, candidate.coord.y),
                        ) <= snap_tolerance
                });
                if !connected {
                    violations.push(TopologyRuleViolation {
                        rule_type: TopologyRuleType::LineEndpointsMustSnapWithinTolerance,
                        feature_fid: endpoint.fid as i64,
                        related_fid: None,
                        detail: format!("endpoint at ({}, {}) does not snap within tolerance {}", endpoint.coord.x, endpoint.coord.y, snap_tolerance),
                        anchor: endpoint.coord.clone(),
                    });
                }
            }
        }

        if rules.contains(&TopologyRuleType::PolygonMustNotHaveGaps) {
            const GAP_DISTANCE_TOLERANCE: f64 = 0.001;

            let polygon_features = polygon_features.as_ref().expect("polygon features prepared");
            let polygon_geometries = polygon_features
                .iter()
                .map(|feature| feature.topo.clone())
                .collect::<Vec<_>>();
            let polygon_index = SpatialIndex::build_str(&polygon_geometries, 16);

            for (i, polygon_feature) in polygon_features.iter().enumerate() {
                let fid_a = polygon_feature.fid;
                let anchor_a = &polygon_feature.anchor;
                let topo_a = &polygon_feature.topo;
                let Some(envelope) = topo_a.envelope() else {
                    continue;
                };
                for j in polygon_index.query_envelope(expand_topology_envelope(envelope, GAP_DISTANCE_TOLERANCE)) {
                    if j <= i {
                        continue;
                    }
                    let other = &polygon_features[j];
                    let fid_b = other.fid;
                    let anchor_b = &other.anchor;
                    let topo_b = &other.topo;
                    let dist = geometry_distance(topo_a, topo_b);
                    if dist > 1e-9 && dist < GAP_DISTANCE_TOLERANCE {
                        violations.push(TopologyRuleViolation {
                            rule_type: TopologyRuleType::PolygonMustNotHaveGaps,
                            feature_fid: fid_a as i64,
                            related_fid: Some(fid_b as i64),
                            detail: format!("gap of approximately {:.6} units to feature {}", dist, fid_b),
                            anchor: anchor_a.clone(),
                        });
                        violations.push(TopologyRuleViolation {
                            rule_type: TopologyRuleType::PolygonMustNotHaveGaps,
                            feature_fid: fid_b as i64,
                            related_fid: Some(fid_a as i64),
                            detail: format!("gap of approximately {:.6} units to feature {}", dist, fid_a),
                            anchor: anchor_b.clone(),
                        });
                    }
                }
            }
        }

        let mut output = Layer::new(format!("{}_topology_rule_violations", input.name))
            .with_geom_type(GeometryType::Point);
        apply_input_crs_to_layer(&input, &mut output);
        output.schema.add_field(FieldDef::new("RULE_ID", FieldType::Text));
        output.schema.add_field(FieldDef::new("RULE_TYPE", FieldType::Text));
        output.schema.add_field(FieldDef::new("SEVERITY", FieldType::Text));
        output.schema.add_field(FieldDef::new("CONFIDENCE", FieldType::Float));
        output.schema.add_field(FieldDef::new("FEATURE_FID", FieldType::Integer));
        output.schema.add_field(FieldDef::new("RELATED_FID", FieldType::Integer));
        output.schema.add_field(FieldDef::new("DETAIL", FieldType::Text));

        for violation in &violations {
            let mut attrs = vec![
                ("RULE_ID", FieldValue::Text(violation.rule_type.id().to_string())),
                ("RULE_TYPE", FieldValue::Text(violation.rule_type.id().to_string())),
                ("SEVERITY", FieldValue::Text("error".to_string())),
                ("CONFIDENCE", FieldValue::Float(1.0)),
                ("FEATURE_FID", FieldValue::Integer(violation.feature_fid)),
            ];
            if let Some(related_fid) = violation.related_fid {
                attrs.push(("RELATED_FID", FieldValue::Integer(related_fid)));
            } else {
                attrs.push(("RELATED_FID", FieldValue::Null));
            }
            attrs.push(("DETAIL", FieldValue::Text(violation.detail.clone())));

            output
                .add_feature(Some(Geometry::Point(violation.anchor.clone())), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding violation feature: {e}")))?;
        }

        if let Some(report) = report_path {
            let mut by_rule = BTreeMap::<String, usize>::new();
            for violation in &violations {
                *by_rule.entry(violation.rule_type.id().to_string()).or_insert(0) += 1;
            }
            let report_json = json!({
                "total_violations": violations.len(),
                "rules_evaluated": rules.iter().map(|r| r.id()).collect::<Vec<_>>(),
                "violations_by_rule": by_rule,
                "violations_by_severity": {
                    "error": violations.len()
                }
            });
            ensure_parent_dir(&report)?;
            let report_text = serde_json::to_string_pretty(&report_json)
                .map_err(|e| ToolError::Execution(format!("failed serializing report JSON: {e}")))?;
            std::fs::write(&report, report_text)
                .map_err(|e| ToolError::Execution(format!("failed writing report '{}': {e}", report.to_string_lossy())))?;
        }

        write_vector_output(&output, &output_path)
    }
}

struct AppliedFix {
    change_id: String,
    rule_id: String,
    action_type: String,
    target_fid: i64,
    pre_state_hash: String,
    post_state_hash: String,
    detail: String,
}

fn geom_to_hash_string(geom: Option<&Geometry>) -> String {
    match geom {
        Some(g) => format!("{:?}", g),
        None => "null".to_string(),
    }
}

fn hash_string(s: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    s.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

impl Tool for TopologyRuleAutoFixTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "topology_rule_autofix",
            display_name: "Topology Rule AutoFix",
            summary: "Automatically applies safe, auditable fixes to topology violations detected by topology_rule_validate: cross-feature endpoint snapping, dangling-endpoint snap/projection, and point-to-line projection. polygon_must_not_have_gaps has no automatic fix and is reported as zero changes.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "rule_set", description: "Rule configuration as JSON array/object, CSV string, or file path. Applies fixes for supported rules only.", required: false },
                ToolParamSpec { name: "snap_tolerance", description: "Tolerance for snapping operations in coordinate units. Defaults to 0.01.", required: false },
                ToolParamSpec { name: "dry_run", description: "If true (THE DEFAULT), previews only: the change report is emitted but no output is written. Pass false to apply fixes.", required: false },
                ToolParamSpec { name: "output", description: "Output vector path for fixed features. If omitted, derived beside input.", required: false },
                ToolParamSpec { name: "change_report", description: "Optional JSON change audit-trail report path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.gpkg"));
        defaults.insert("rule_set".to_string(), json!([
            "line_endpoints_must_snap_within_tolerance",
            "point_must_be_covered_by_line",
            "polygon_must_not_have_gaps",
            "line_must_not_have_dangles"
        ]));
        defaults.insert("snap_tolerance".to_string(), json!(0.01));
        defaults.insert("dry_run".to_string(), json!(true));
        defaults.insert("output".to_string(), json!("topology_fixed.gpkg"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("network_violations.gpkg"));
        example_args.insert("rule_set".to_string(), json!(["line_endpoints_must_snap_within_tolerance"]));
        example_args.insert("snap_tolerance".to_string(), json!(0.01));
        example_args.insert("dry_run".to_string(), json!(false));
        example_args.insert("output".to_string(), json!("network_fixed.gpkg"));
        example_args.insert("change_report".to_string(), json!("network_changes.json"));

        ToolManifest {
            id: "topology_rule_autofix".to_string(),
            display_name: "Topology Rule AutoFix".to_string(),
            summary: "Automatically applies safe, auditable fixes to topology violations detected by topology_rule_validate: cross-feature endpoint snapping, dangling-endpoint snap/projection, and point-to-line projection. polygon_must_not_have_gaps has no automatic fix and is reported as zero changes.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "rule_set".to_string(), description: "Rule configuration as JSON array/object, CSV string, or file path. Rules with automatic fixes: line_endpoints_must_snap_within_tolerance, line_must_not_have_dangles, point_must_be_covered_by_line. polygon_must_not_have_gaps is accepted but never produces changes.".to_string(), required: false },
                ToolParamDescriptor { name: "snap_tolerance".to_string(), description: "Tolerance for snapping operations in coordinate units. Defaults to 0.01.".to_string(), required: false },
                ToolParamDescriptor { name: "dry_run".to_string(), description: "If true (THE DEFAULT), previews only: the change report is emitted but no output is written. Pass false to apply fixes.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path for fixed features. If omitted, derived beside input.".to_string(), required: false },
                ToolParamDescriptor { name: "change_report".to_string(), description: "Optional JSON change audit-trail report path.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "dry_run_endpoint_snap".to_string(),
                description: "Preview endpoint snapping fixes in dry-run mode with change audit trail.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "topology".to_string(), "fix".to_string(), "quality".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        if std::fs::metadata(&input_path).is_err() {
            return Err(ToolError::Validation(format!("input '{}' does not exist", input_path)));
        }

        let _ = parse_topology_rule_set(args)?;

        if let Some(output) = parse_optional_output_path(args, "output")? {
            let _ = VectorFormat::detect(&output)
                .map_err(|e| ToolError::Validation(format!("unsupported output vector path: {e}")))?;
        }

        if let Some(report) = parse_optional_output_path(args, "change_report")? {
            if report.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("json")) != Some(true) {
                return Err(ToolError::Validation("change_report must be a .json path".to_string()));
            }
        }

        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));
        let change_report_path = parse_optional_output_path(args, "change_report")?;
        let rules = parse_topology_rule_set(args)?;
        let snap_tolerance = args
            .get("snap_tolerance")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.01);
        let dry_run = args
            .get("dry_run")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        ctx.progress.info(&format!(
            "running topology_rule_autofix (dry_run={})",
            dry_run
        ));
        if dry_run && args.get("dry_run").is_none() {
            // Defaulting to a preview is safe, but silently so: without this
            // note a user who omitted --dry_run believes fixes were applied
            // when no output was written at all (issue #8).
            ctx.progress.info(
                "dry_run defaulted to true (preview): no output is written; pass --dry_run=false to apply fixes",
            );
        }
        let mut input = read_vector_layer(&input_path, "input")?;
        let mut changes = Vec::<AppliedFix>::new();
        let mut change_counter = 0u32;

        if rules.contains(&TopologyRuleType::LineEndpointsMustSnapWithinTolerance) {
            autofix_snap_endpoints(&mut input, snap_tolerance, &mut changes, &mut change_counter);
        }

        if rules.contains(&TopologyRuleType::PointMustBeCoveredByLine) {
            let lines = input
                .features
                .par_iter()
                .filter_map(|feature| {
                    let Some(geometry) = feature.geometry.as_ref() else {
                        return None;
                    };
                    if matches!(geometry, Geometry::LineString(_) | Geometry::MultiLineString(_)) {
                        Some((feature.fid, geometry.clone()))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();

            if !lines.is_empty() {
                let point_updates = input
                    .features
                    .par_iter()
                    .map(|feature| {
                        let Some(geometry) = feature.geometry.as_ref() else {
                            return None;
                        };
                        let Geometry::Point(coord) = geometry else {
                            return None;
                        };

                        let pre_hash = hash_string(&geom_to_hash_string(Some(geometry)));
                        let Some(snap_coord) = find_nearest_point_on_lines(coord, &lines, snap_tolerance, None) else {
                            return None;
                        };
                        if coord_dist(
                            TopoCoord::xy(coord.x, coord.y),
                            TopoCoord::xy(snap_coord.x, snap_coord.y),
                        ) <= 1e-9
                        {
                            return None;
                        }

                        let post_hash = hash_string(&geom_to_hash_string(Some(&Geometry::Point(snap_coord.clone()))));
                        Some((Geometry::Point(snap_coord), feature.fid as i64, pre_hash, post_hash))
                    })
                    .collect::<Vec<_>>();

                for (idx, pending) in point_updates.into_iter().enumerate() {
                    let Some((updated_geometry, target_fid, pre_hash, post_hash)) = pending else {
                        continue;
                    };
                    if let Some(feature) = input.features.get_mut(idx) {
                        feature.geometry = Some(updated_geometry);
                    }
                    changes.push(AppliedFix {
                        change_id: format!("fix_{}", change_counter),
                        rule_id: "point_must_be_covered_by_line".to_string(),
                        action_type: "project_to_line".to_string(),
                        target_fid,
                        pre_state_hash: pre_hash,
                        post_state_hash: post_hash,
                        detail: "projected point onto nearest line".to_string(),
                    });
                    change_counter += 1;
                }
            }
        }

        if rules.contains(&TopologyRuleType::LineMustNotHaveDangles) {
            autofix_dangles(&mut input, snap_tolerance, &mut changes, &mut change_counter);
        }

        if let Some(report_path) = change_report_path {
            let mut change_log = Vec::<serde_json::Value>::new();
            for fix in &changes {
                change_log.push(json!({
                    "change_id": fix.change_id,
                    "rule_id": fix.rule_id,
                    "action_type": fix.action_type,
                    "target_fid": fix.target_fid,
                    "pre_state_hash": fix.pre_state_hash,
                    "post_state_hash": fix.post_state_hash,
                    "detail": fix.detail,
                }));
            }
            let report_json = json!({
                "dry_run": dry_run,
                "total_changes": changes.len(),
                "changes_by_rule": {
                    "line_endpoints_must_snap_within_tolerance": changes.iter().filter(|f| f.rule_id == "line_endpoints_must_snap_within_tolerance").count(),
                    "point_must_be_covered_by_line": changes.iter().filter(|f| f.rule_id == "point_must_be_covered_by_line").count(),
                    "polygon_must_not_have_gaps": changes.iter().filter(|f| f.rule_id == "polygon_must_not_have_gaps").count(),
                    "line_must_not_have_dangles": changes.iter().filter(|f| f.rule_id == "line_must_not_have_dangles").count(),
                },
                "change_log": change_log,
            });
            ensure_parent_dir(&report_path)?;
            let report_text = serde_json::to_string_pretty(&report_json)
                .map_err(|e| ToolError::Execution(format!("failed serializing change report JSON: {e}")))?;
            std::fs::write(&report_path, report_text).map_err(|e| {
                ToolError::Execution(format!(
                    "failed writing change report '{}': {e}",
                    report_path.to_string_lossy()
                ))
            })?;
        }

        if !dry_run {
            write_vector_output(&input, &output_path)
        } else {
            let mut result = BTreeMap::new();
            result.insert("path".to_string(), json!(output_path.to_string_lossy().to_string()));
            result.insert("dry_run_mode".to_string(), json!(true));
            result.insert("total_changes".to_string(), json!(changes.len()));
            Ok(ToolRunResult { outputs: result })
        }
    }
}

fn snap_line_endpoints(coords: &[Coord], tolerance: f64) -> Vec<Coord> {
    if coords.len() < 2 {
        return coords.to_vec();
    }

    let mut result = coords.to_vec();
    let first = result[0].clone();
    let last_idx = result.len() - 1;
    let last = result[last_idx].clone();

    // Check if endpoints should snap to each other
    let endpoint_dist = coord_dist(
        TopoCoord::xy(first.x, first.y),
        TopoCoord::xy(last.x, last.y)
    );
    if endpoint_dist > 1e-9 && endpoint_dist <= tolerance {
        // Snap both endpoints to midpoint
        let mid_x = (first.x + last.x) / 2.0;
        let mid_y = (first.y + last.y) / 2.0;
        result[0] = Coord::xy(mid_x, mid_y);
        result[last_idx] = Coord::xy(mid_x, mid_y);
    }

    result
}

fn find_nearest_point_on_lines(point: &Coord, lines: &[(u64, Geometry)], tolerance: f64, exclude_fid: Option<u64>) -> Option<Coord> {
    let mut nearest: Option<Coord> = None;
    let mut nearest_dist = f64::INFINITY;

    for (line_fid, line_geom) in lines {
        if exclude_fid == Some(*line_fid) {
            continue;
        }
        match line_geom {
            Geometry::LineString(coords) => {
                if let Some((closest, dist)) = closest_point_on_linestring(point, coords) {
                    if dist < nearest_dist && dist <= tolerance {
                        nearest = Some(closest);
                        nearest_dist = dist;
                    }
                }
            }
            Geometry::MultiLineString(parts) => {
                for part in parts {
                    if let Some((closest, dist)) = closest_point_on_linestring(point, part) {
                        if dist < nearest_dist && dist <= tolerance {
                            nearest = Some(closest);
                            nearest_dist = dist;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    nearest
}

fn closest_point_on_linestring(point: &Coord, coords: &[Coord]) -> Option<(Coord, f64)> {
    if coords.is_empty() {
        return None;
    }
    if coords.len() == 1 {
        let dist = coord_dist(
            TopoCoord::xy(point.x, point.y),
            TopoCoord::xy(coords[0].x, coords[0].y)
        );
        return Some((coords[0].clone(), dist));
    }

    let mut closest: Option<(Coord, f64)> = None;
    for i in 0..(coords.len() - 1) {
        let seg_start = &coords[i];
        let seg_end = &coords[i + 1];
        if let Some((proj, dist)) = project_point_on_segment(point, seg_start, seg_end) {
            match closest {
                None => closest = Some((proj, dist)),
                Some((_, best_dist)) if dist < best_dist => closest = Some((proj, dist)),
                _ => {}
            }
        }
    }

    closest
}

fn project_point_on_segment(point: &Coord, seg_start: &Coord, seg_end: &Coord) -> Option<(Coord, f64)> {
    let dx = seg_end.x - seg_start.x;
    let dy = seg_end.y - seg_start.y;
    let seg_len_sq = dx * dx + dy * dy;

    if seg_len_sq < 1e-12 {
        let dist = coord_dist(
            TopoCoord::xy(point.x, point.y),
            TopoCoord::xy(seg_start.x, seg_start.y)
        );
        return Some((seg_start.clone(), dist));
    }

    let px = point.x - seg_start.x;
    let py = point.y - seg_start.y;
    let t = ((px * dx + py * dy) / seg_len_sq).max(0.0).min(1.0);

    let proj_x = seg_start.x + t * dx;
    let proj_y = seg_start.y + t * dy;
    let dist = coord_dist(
        TopoCoord::xy(point.x, point.y),
        TopoCoord::xy(proj_x, proj_y)
    );

    Some((Coord::xy(proj_x, proj_y), dist))
}

impl Tool for ConvertNodataToZeroTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "convert_nodata_to_zero",
            display_name: "ConvertNodataToZero",
            summary: "Replaces raster nodata cells with 0 while leaving valid cells unchanged.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec {
                    name: "input",
                    description: "Input raster path.",
                    required: true,
                },
                ToolParamSpec {
                    name: "output",
                    description: "Optional output raster path. If omitted, returns an in-memory raster.",
                    required: false,
                },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.tif"));
        defaults.insert("output".to_string(), json!("input_zeroed.tif"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("landcover.tif"));
        example_args.insert("output".to_string(), json!("landcover_zeroed.tif"));

        ToolManifest {
            id: "convert_nodata_to_zero".to_string(),
            display_name: "ConvertNodataToZero".to_string(),
            summary: "Replaces raster nodata cells with 0 while leaving valid cells unchanged.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor {
                    name: "input".to_string(),
                    description: "Input raster path.".to_string(),
                    required: true,
                },
                ToolParamDescriptor {
                    name: "output".to_string(),
                    description: "Optional output raster path. If omitted, returns an in-memory raster.".to_string(),
                    required: false,
                },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Convert raster nodata cells to zero.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "conversion".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;

        ctx.progress.info("running convert_nodata_to_zero");
        let input = read_raster(&input_path, "input")?;
        let mut output = input.as_ref().clone();
        output.par_fill_with(|i| {
            let value = input.data.get_f64(i);
            if input.is_nodata(value) { 0.0 } else { value }
        });
        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for ModifyNodataValueTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "modify_nodata_value",
            display_name: "ModifyNodataValue",
            summary: "Changes the raster nodata value and rewrites existing nodata cells to the new value.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path.", required: true },
                ToolParamSpec { name: "new_value", description: "New nodata value. Defaults to -32768.0.", required: false },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, returns an in-memory raster.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.tif"));
        defaults.insert("new_value".to_string(), json!(-32768.0));
        defaults.insert("output".to_string(), json!("nodata_modified.tif"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("dem.tif"));
        example_args.insert("new_value".to_string(), json!(-9999.0));
        example_args.insert("output".to_string(), json!("dem_nodata_modified.tif"));

        ToolManifest {
            id: "modify_nodata_value".to_string(),
            display_name: "ModifyNodataValue".to_string(),
            summary: "Changes the raster nodata value and rewrites existing nodata cells to the new value.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path.".to_string(), required: true },
                ToolParamDescriptor { name: "new_value".to_string(), description: "New nodata value. Defaults to -32768.0.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, returns an in-memory raster.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Update raster nodata metadata and nodata pixels together.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "nodata".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_f64(args, "new_value")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let new_value = parse_optional_f64(args, "new_value")?.unwrap_or(-32768.0);

        ctx.progress.info("running modify_nodata_value");
        let input = read_raster(&input_path, "input")?;
        let mut output = input.as_ref().clone();
        output.par_fill_with(|i| {
            let value = input.data.get_f64(i);
            if input.is_nodata(value) { new_value } else { value }
        });
        output.nodata = new_value;
        ctx.progress.progress(1.0);

        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for LinesToPolygonsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "lines_to_polygons",
            display_name: "LinesToPolygons",
            summary: "Converts polyline features into polygon features, treating the first part as the exterior ring and later parts as holes.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input polyline vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output polygon vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("lines.geojson"));
        defaults.insert("output".to_string(), json!("polygons.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("parcel_lines.gpkg"));
        example_args.insert("output".to_string(), json!("parcel_polygons.geojson"));

        ToolManifest {
            id: "lines_to_polygons".to_string(),
            display_name: "LinesToPolygons".to_string(),
            summary: "Converts polyline features into polygon features, treating the first part as the exterior ring and later parts as holes.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input polyline vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output polygon vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Convert parcel boundary lines into polygons.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "conversion".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running lines_to_polygons");
        let input = read_vector_layer(&input_path, "input")?;
        if !matches!(input.geom_type, Some(GeometryType::LineString | GeometryType::MultiLineString)) {
            return Err(ToolError::Validation(
                "input vector layer must have LineString or MultiLineString geometry type".to_string(),
            ));
        }

        let mut output = Layer::new(input.name.clone()).with_geom_type(GeometryType::Polygon);
        apply_input_crs_to_layer(&input, &mut output);
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let prepared_rows: Result<Vec<(Geometry, Vec<FieldValue>)>, ToolError> = input
            .features
            .par_iter()
            .map(|feature| {
                let polygon_geom = match &feature.geometry {
                    Some(Geometry::LineString(coords)) => {
                        Geometry::polygon(close_ring(coords), Vec::new())
                    }
                    Some(Geometry::MultiLineString(parts)) => {
                        if parts.is_empty() {
                            return Err(ToolError::Validation(
                                "encountered empty multipart line geometry while converting lines_to_polygons".to_string(),
                            ));
                        }
                        let exterior = close_ring(&parts[0]);
                        let interiors = parts[1..]
                            .iter()
                            .map(|part| close_ring(part))
                            .collect::<Vec<_>>();
                        Geometry::polygon(exterior, interiors)
                    }
                    Some(_) => {
                        return Err(ToolError::Validation(
                            "encountered non-line geometry while converting lines_to_polygons".to_string(),
                        ));
                    }
                    None => {
                        return Err(ToolError::Validation(
                            "line features must contain geometry".to_string(),
                        ));
                    }
                };

                let attr_values = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                    .collect::<Vec<_>>();

                Ok((polygon_geom, attr_values))
            })
            .collect();

        for (feature_idx, (polygon_geom, attr_values)) in prepared_rows?.into_iter().enumerate() {
            let attrs = input
                .schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    (
                        field.name.as_str(),
                        attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                    )
                })
                .collect::<Vec<_>>();
            output
                .add_feature(Some(polygon_geom), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            coalescer.emit_unit_fraction(ctx.progress, (feature_idx + 1) as f64 / total);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for NewRasterFromBaseRasterTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "new_raster_from_base_raster",
            display_name: "NewRasterFromBaseRaster",
            summary: "Creates a new raster using the extent, dimensions, and CRS of a base raster.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "base", description: "Base raster path.", required: true },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, returns an in-memory raster.", required: false },
                ToolParamSpec { name: "out_val", description: "Optional fill value. Defaults to raster nodata.", required: false },
                ToolParamSpec { name: "data_type", description: "Optional data type: 'float', 'double', or 'integer'.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("base".to_string(), json!("base.tif"));
        defaults.insert("output".to_string(), json!("new_raster.tif"));
        defaults.insert("data_type".to_string(), json!("float"));

        let mut example_args = ToolArgs::new();
        example_args.insert("base".to_string(), json!("dem.tif"));
        example_args.insert("output".to_string(), json!("blank_dem.tif"));
        example_args.insert("out_val".to_string(), json!(0.0));

        ToolManifest {
            id: "new_raster_from_base_raster".to_string(),
            display_name: "NewRasterFromBaseRaster".to_string(),
            summary: "Creates a new raster using the extent, dimensions, and CRS of a base raster.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "base".to_string(), description: "Base raster path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, returns an in-memory raster.".to_string(), required: false },
                ToolParamDescriptor { name: "out_val".to_string(), description: "Optional fill value. Defaults to raster nodata.".to_string(), required: false },
                ToolParamDescriptor { name: "data_type".to_string(), description: "Optional data type: 'float', 'double', or 'integer'.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Create a new blank raster from a base raster.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "creation".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "base")?;
        let _ = parse_optional_output_path(args, "output")?;
        let _ = parse_optional_f64(args, "out_val")?;
        let _ = parse_optional_string(args, "data_type")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let base_path = parse_raster_path_arg(args, "base")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let fill_value = parse_optional_f64(args, "out_val")?;
        let data_type = parse_optional_string(args, "data_type")?.unwrap_or("float").to_ascii_lowercase();

        ctx.progress.info("running new_raster_from_base_raster");
        let base = read_raster(&base_path, "base")?;

        let output_data_type = if data_type.contains('i') {
            DataType::I16
        } else if data_type.contains('d') {
            DataType::F64
        } else {
            DataType::F32
        };

        let nodata = base.nodata;
        let fill = fill_value.unwrap_or(nodata);
        let mut output = Raster::new(RasterConfig {
            cols: base.cols,
            rows: base.rows,
            bands: base.bands,
            x_min: base.x_min,
            y_min: base.y_min,
            cell_size: base.cell_size_x,
            cell_size_y: Some(base.cell_size_y),
            nodata,
            data_type: output_data_type,
            crs: base.crs.clone(),
            metadata: base.metadata.clone(),
        });

        if fill != nodata {
            for i in 0..output.data.len() {
                output.data.set_f64(i, fill);
            }
        }

        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for PolygonsToLinesTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "polygons_to_lines",
            display_name: "PolygonsToLines",
            summary: "Converts polygon and multipolygon features into linework tracing their boundaries.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input polygon vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output line vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("polygons.geojson"));
        defaults.insert("output".to_string(), json!("polygon_boundaries.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("watersheds.gpkg"));
        example_args.insert("output".to_string(), json!("watershed_boundaries.geojson"));

        ToolManifest {
            id: "polygons_to_lines".to_string(),
            display_name: "PolygonsToLines".to_string(),
            summary: "Converts polygon and multipolygon features into linework tracing their boundaries.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input polygon vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output line vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Convert polygon boundaries to linework.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "conversion".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running polygons_to_lines");
        let input = read_vector_layer(&input_path, "input")?;

        if !matches!(input.geom_type, Some(GeometryType::Polygon | GeometryType::MultiPolygon)) {
            return Err(ToolError::Validation(
                "input vector layer must have Polygon or MultiPolygon geometry type".to_string(),
            ));
        }

        let mut output = Layer::new(input.name.clone())
            .with_geom_type(GeometryType::MultiLineString);
        if let Some(epsg) = input.crs_epsg() {
            output = output.with_crs_epsg(epsg);
        }
        if let Some(wkt) = input.crs_wkt() {
            output = output.with_crs_wkt(wkt.to_string());
        }
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }

        let prepared_rows: Result<Vec<(Option<Geometry>, Vec<FieldValue>)>, ToolError> = input
            .features
            .par_iter()
            .map(|feature| {
                let geom = match &feature.geometry {
                    Some(Geometry::Polygon { exterior, interiors }) => {
                        let mut lines = vec![ring_boundary_line(exterior)];
                        for ring in interiors {
                            lines.push(ring_boundary_line(ring));
                        }
                        Some(Geometry::multi_line_string(lines))
                    }
                    Some(Geometry::MultiPolygon(polys)) => {
                        let mut lines = Vec::new();
                        for (exterior, interiors) in polys {
                            lines.push(ring_boundary_line(exterior));
                            for ring in interiors {
                                lines.push(ring_boundary_line(ring));
                            }
                        }
                        Some(Geometry::multi_line_string(lines))
                    }
                    Some(_) => {
                        return Err(ToolError::Validation(
                            "encountered non-polygon geometry while converting polygons_to_lines".to_string(),
                        ));
                    }
                    None => None,
                };

                let attr_values = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                    .collect::<Vec<_>>();
                Ok((geom, attr_values))
            })
            .collect();

        for (geom, attr_values) in prepared_rows? {
            let attrs = input
                .schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    (
                        field.name.as_str(),
                        attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                    )
                })
                .collect::<Vec<_>>();
            output
                .add_feature(geom, &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for PrintGeotiffTagsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "print_geotiff_tags",
            display_name: "PrintGeoTiffTags",
            summary: "Produces a text report describing TIFF/GeoTIFF tags and key metadata for an input GeoTIFF-family raster.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![ToolParamSpec {
                name: "input",
                description: "Input raster path.",
                required: true,
            }],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.tif"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("dem.tif"));

        ToolManifest {
            id: "print_geotiff_tags".to_string(),
            display_name: "PrintGeoTiffTags".to_string(),
            summary: "Produces a text report describing TIFF/GeoTIFF tags and key metadata for an input GeoTIFF-family raster.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![ToolParamDescriptor {
                name: "input".to_string(),
                description: "Input raster path.".to_string(),
                required: true,
            }],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Report TIFF and GeoTIFF tags for a raster.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "metadata".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        ctx.progress.info("running print_geotiff_tags");

        if !looks_like_tiff_family(&input_path) {
            let report = format!(
                "Warning: '{input_path}' does not appear to be a GeoTIFF, BigTIFF, or COG input. Provide a TIFF-family raster such as .tif, .tiff, .gtif, or .gtiff."
            );
            ctx.progress.info(&report);
            return Ok(write_string_output("report", report));
        }

        match build_geotiff_tag_report(&input_path) {
            Ok(report) => {
                ctx.progress.info("generated TIFF tag report");
                Ok(write_string_output("report", report))
            }
            Err(_) => {
                let report = format!(
                    "Warning: '{input_path}' could not be opened as a GeoTIFF, BigTIFF, or COG raster. Verify that the file is a TIFF-family raster with GeoTIFF-compatible structure."
                );
                ctx.progress.info(&report);
                Ok(write_string_output("report", report))
            }
        }
    }
}

impl Tool for ReinitializeAttributeTableTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "reinitialize_attribute_table",
            display_name: "ReinitializeAttributeTable",
            summary: "Creates a copy of a vector layer with only a regenerated FID attribute.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output vector path. If omitted, overwrites the input path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("parcels.geojson"));
        defaults.insert("output".to_string(), json!("parcels_reinit.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("streams.gpkg"));
        example_args.insert("output".to_string(), json!("streams_fid_only.geojson"));

        ToolManifest {
            id: "reinitialize_attribute_table".to_string(),
            display_name: "ReinitializeAttributeTable".to_string(),
            summary: "Creates a copy of a vector layer with only a regenerated FID attribute.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, overwrites the input path.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Reset the attribute table so only FID remains.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "attributes".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(&input_path));

        ctx.progress.info("running reinitialize_attribute_table");
        let input = read_vector_layer(&input_path, "input")?;

        let mut output = Layer::new(input.name.clone());
        output.geom_type = input.geom_type;
        output.crs = input.crs.clone();
        output.add_field(FieldDef::new("FID", FieldType::Integer));

        let geometries: Vec<Option<Geometry>> = input
            .features
            .par_iter()
            .map(|feature| feature.geometry.clone())
            .collect();

        for (feature_idx, geometry) in geometries.into_iter().enumerate() {
            output
                .add_feature(
                    geometry,
                    &[("FID", FieldValue::Integer((feature_idx + 1) as i64))],
                )
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for RasterToVectorPointsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "raster_to_vector_points",
            display_name: "RasterToVectorPoints",
            summary: "Converts non-zero, non-nodata cells in a raster into point features located at cell centres.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path.", required: true },
                ToolParamSpec { name: "output", description: "Output point vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.tif"));
        defaults.insert("output".to_string(), json!("points.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("classified.tif"));
        example_args.insert("output".to_string(), json!("classified_points.geojson"));

        ToolManifest {
            id: "raster_to_vector_points".to_string(),
            display_name: "RasterToVectorPoints".to_string(),
            summary: "Converts non-zero, non-nodata cells in a raster into point features located at cell centres.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output point vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Convert non-zero raster cells into points.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "vectorization".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running raster_to_vector_points");
        let coalescer = PercentCoalescer::new(1, 99);
        let input = read_raster(&input_path, "input")?;
        if input.bands != 1 {
            return Err(ToolError::Validation(
                "input raster must be single-band for raster_to_vector_points".to_string(),
            ));
        }

        let mut output = Layer::new(
            Path::new(&input_path)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("raster_points"),
        )
        .with_geom_type(GeometryType::Point);
        apply_raster_crs_to_layer(&input, &mut output);
        output.add_field(FieldDef::new("FID", FieldType::Integer));
        output.add_field(FieldDef::new("VALUE", FieldType::Float).width(18).precision(8));

        let total_rows = input.rows.max(1) as f64;
        let row_records: Vec<Vec<(f64, f64, f64)>> = (0..input.rows as isize)
            .into_par_iter()
            .map(|row| {
                let mut records = Vec::<(f64, f64, f64)>::new();
                for col in 0..input.cols as isize {
                    let value = input.get_raw(0, row, col).unwrap_or(input.nodata);
                    if input.is_nodata(value) || value == 0.0 {
                        continue;
                    }
                    records.push((input.col_center_x(col), input.row_center_y(row), value));
                }
                records
            })
            .collect();

        let mut next_fid = 1i64;
        for (row_idx, records) in row_records.into_iter().enumerate() {
            for (x, y, value) in records {
                output
                    .add_feature(
                        Some(Geometry::point(x, y)),
                        &[
                            ("FID", FieldValue::Integer(next_fid)),
                            ("VALUE", FieldValue::Float(value)),
                        ],
                    )
                    .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
                next_fid += 1;
            }
            coalescer.emit_unit_fraction(ctx.progress, (row_idx as f64 + 1.0) / total_rows);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for RemovePolygonHolesTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "remove_polygon_holes",
            display_name: "RemovePolygonHoles",
            summary: "Removes interior rings from polygon features while preserving attributes.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input polygon vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output polygon vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("polygons.geojson"));
        defaults.insert("output".to_string(), json!("polygons_no_holes.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("watersheds.gpkg"));
        example_args.insert("output".to_string(), json!("watersheds_no_holes.geojson"));

        ToolManifest {
            id: "remove_polygon_holes".to_string(),
            display_name: "RemovePolygonHoles".to_string(),
            summary: "Removes interior rings from polygon features while preserving attributes.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input polygon vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output polygon vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Remove polygon holes from a vector layer.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "topology".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running remove_polygon_holes");
        let input = read_vector_layer(&input_path, "input")?;
        if !matches!(input.geom_type, Some(GeometryType::Polygon | GeometryType::MultiPolygon)) {
            return Err(ToolError::Validation(
                "input vector layer must have Polygon or MultiPolygon geometry type".to_string(),
            ));
        }

        let mut output = Layer::new(input.name.clone());
        output.geom_type = input.geom_type;
        apply_input_crs_to_layer(&input, &mut output);
        for field in input.schema.fields() {
            output.add_field(field.clone());
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let prepared_rows: Result<Vec<(Option<Geometry>, Vec<FieldValue>)>, ToolError> = input
            .features
            .par_iter()
            .map(|feature| {
                let geometry = match &feature.geometry {
                    Some(geometry) => Some(strip_polygon_holes_with_topology(geometry)?),
                    None => None,
                };
                let attr_values = input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(idx, _)| feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null))
                    .collect::<Vec<_>>();
                Ok((geometry, attr_values))
            })
            .collect();

        for (feature_idx, (geometry, attr_values)) in prepared_rows?.into_iter().enumerate() {
            let attrs = input
                .schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    (
                        field.name.as_str(),
                        attr_values.get(idx).cloned().unwrap_or(FieldValue::Null),
                    )
                })
                .collect::<Vec<_>>();
            output
                .add_feature(geometry, &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            coalescer.emit_unit_fraction(ctx.progress, (feature_idx + 1) as f64 / total);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for SetNodataValueTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "set_nodata_value",
            display_name: "SetNodataValue",
            summary: "Sets a raster nodata value and maps existing nodata cells to the specified background value.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path.", required: true },
                ToolParamSpec { name: "back_value", description: "Background value to assign as nodata. Defaults to 0.0.", required: false },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, returns an in-memory raster.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.tif"));
        defaults.insert("back_value".to_string(), json!(0.0));
        defaults.insert("output".to_string(), json!("nodata_set.tif"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("landcover.tif"));
        example_args.insert("back_value".to_string(), json!(-9999.0));
        example_args.insert("output".to_string(), json!("landcover_nodata_set.tif"));

        ToolManifest {
            id: "set_nodata_value".to_string(),
            display_name: "SetNodataValue".to_string(),
            summary: "Sets a raster nodata value and maps existing nodata cells to the specified background value.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path.".to_string(), required: true },
                ToolParamDescriptor { name: "back_value".to_string(), description: "Background value to assign as nodata. Defaults to 0.0.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, returns an in-memory raster.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Set raster nodata value using a specific background value.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "nodata".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_f64(args, "back_value")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let back_value = parse_optional_f64(args, "back_value")?.unwrap_or(0.0);

        ctx.progress.info("running set_nodata_value");
        let input = read_raster(&input_path, "input")?;

        let output_data_type = nodata_data_type_for_background(input.data_type, back_value);
        let mut output = Raster::new(RasterConfig {
            cols: input.cols,
            rows: input.rows,
            bands: input.bands,
            x_min: input.x_min,
            y_min: input.y_min,
            cell_size: input.cell_size_x,
            cell_size_y: Some(input.cell_size_y),
            nodata: back_value,
            data_type: output_data_type,
            crs: input.crs.clone(),
            metadata: input.metadata.clone(),
        });

        output.par_fill_with(|i| {
            let value = input.data.get_f64(i);
            if input.is_nodata(value) { back_value } else { value }
        });

        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

// ── MultipartToSinglepartTool ─────────────────────────────────────────────────

impl Tool for MultipartToSinglepartTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "multipart_to_singlepart",
            display_name: "MultipartToSinglepart",
            summary: "Converts a vector containing multi-part features into one with only single-part features. For polygon vectors, the `exclude_holes` flag controls whether interior rings are emitted as separate features (false, default) or kept attached to their enclosing exterior ring (true).",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path (polyline, polygon, or multipoint).", required: true },
                ToolParamSpec { name: "output", description: "Output vector path. Defaults to a timestamped GeoJSON beside the input.", required: false },
                ToolParamSpec { name: "exclude_holes", description: "When true, polygon holes remain attached to their enclosing exterior ring (default: false).", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.geojson"));
        defaults.insert("output".to_string(), json!("singlepart.geojson"));
        defaults.insert("exclude_holes".to_string(), json!(false));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("parcels.gpkg"));
        example_args.insert("output".to_string(), json!("parcels_single.geojson"));
        example_args.insert("exclude_holes".to_string(), json!(true));

        ToolManifest {
            id: "multipart_to_singlepart".to_string(),
            display_name: "MultipartToSinglepart".to_string(),
            summary: "Converts a vector containing multi-part features into one with only single-part features.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path (polyline, polygon, or multipoint).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. Defaults to a timestamped GeoJSON beside the input.".to_string(), required: false },
                ToolParamDescriptor { name: "exclude_holes".to_string(), description: "When true, polygon holes remain attached to their enclosing exterior ring (default: false).".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "split_multipolygon".to_string(),
                description: "Split multi-part parcel polygons, keeping holes attached.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "multipart".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));
        let exclude_holes = args
            .get("exclude_holes")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        ctx.progress.info("running multipart_to_singlepart");
        let input = read_vector_layer(&input_path, "input")?;

        let out_geom_type = input.geom_type.map(single_part_geom_type).unwrap_or(GeometryType::Point);
        let mut output = Layer::new(input.name.clone());
        output.geom_type = Some(out_geom_type);
        apply_input_crs_to_layer(&input, &mut output);

        output.add_field(FieldDef::new("FID", FieldType::Integer));
        for field in input.schema.fields() {
            if field.name.to_uppercase() != "FID" {
                output.add_field(field.clone());
            }
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let per_feature_parts: Vec<Vec<(wbvector::Geometry, Vec<(&str, FieldValue)>)>> = input
            .features
            .par_iter()
            .map(|feature| {
                let mut result = Vec::new();
                if let Some(geom) = &feature.geometry {
                    let parts = expand_to_single_part(geom, exclude_holes);
                    let src_attrs = clone_feature_attrs(&input, feature);
                    for part_geom in parts {
                        let attrs: Vec<(&str, FieldValue)> = vec![
                            ("FID", FieldValue::Integer(0)), // placeholder, will be set sequentially
                        ]
                        .into_iter()
                        .chain(src_attrs.iter().filter(|(name, _)| name.to_uppercase() != "FID").map(|(n, v)| (*n, v.clone())))
                        .collect();
                        result.push((part_geom, attrs));
                    }
                }
                result
            })
            .collect();

        let mut fid = 1i64;
        for per_feature_rows in per_feature_parts {
            for (part_geom, mut attrs) in per_feature_rows {
                // Update FID to deterministic sequential value
                attrs[0] = ("FID", FieldValue::Integer(fid));
                output
                    .add_feature(Some(part_geom), &attrs)
                    .map_err(|e| ToolError::Execution(format!("failed adding feature: {e}")))?;
                fid += 1;
            }
        }
        for (feat_idx, _) in input.features.iter().enumerate() {
            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total);
        }

        write_vector_output(&output, &output_path)
    }
}

// ── SinglepartToMultipartTool ─────────────────────────────────────────────────

impl Tool for SinglepartToMultipartTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "singlepart_to_multipart",
            display_name: "SinglepartToMultipart",
            summary: "Merges single-part features into multi-part features. Features may be grouped by a categorical field, or all collected into one multi-part geometry when no field is specified.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "output", description: "Output vector path. Defaults to a timestamped GeoJSON beside the input.", required: false },
                ToolParamSpec { name: "field", description: "Optional attribute field name to group features by. When omitted, all features are merged into one geometry.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.geojson"));
        defaults.insert("output".to_string(), json!("multipart.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("parcels.geojson"));
        example_args.insert("field".to_string(), json!("OWNER_ID"));
        example_args.insert("output".to_string(), json!("parcels_multi.geojson"));

        ToolManifest {
            id: "singlepart_to_multipart".to_string(),
            display_name: "SinglepartToMultipart".to_string(),
            summary: "Merges single-part features into multi-part features, grouped by an optional categorical field.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. Defaults to a timestamped GeoJSON beside the input.".to_string(), required: false },
                ToolParamDescriptor { name: "field".to_string(), description: "Optional attribute field name to group features by. When omitted, all features are merged into one geometry.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "group_by_owner".to_string(),
                description: "Merge parcels belonging to the same owner into multi-part polygons.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "multipart".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));
        let field_name = parse_optional_string(args, "field")?;

        ctx.progress.info("running singlepart_to_multipart");
        let input = read_vector_layer(&input_path, "input")?;

        let input_geom_type = input.geom_type.unwrap_or(GeometryType::Point);
        let output_geom_type = match input_geom_type {
            GeometryType::Point => GeometryType::MultiPoint,
            GeometryType::LineString => GeometryType::MultiLineString,
            GeometryType::Polygon => GeometryType::MultiPolygon,
            other => other,
        };

        let mut output = Layer::new(input.name.clone());
        output.geom_type = Some(output_geom_type);
        apply_input_crs_to_layer(&input, &mut output);
        output.add_field(FieldDef::new("FID", FieldType::Integer));

        if let Some(fname) = field_name {
            let field_idx = input
                .schema
                .field_index(fname)
                .ok_or_else(|| ToolError::Validation(format!("field '{fname}' not found in input layer")))?;

            if let Some(fdef) = input.schema.field(fname) {
                output.add_field(fdef.clone());
            }

            // Group feature indices by string representation of the grouping field value
            let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
            for (feat_idx, feature) in input.features.iter().enumerate() {
                let key = feature
                    .attributes
                    .get(field_idx)
                    .cloned()
                    .unwrap_or(FieldValue::Null)
                    .to_string();
                if let Some(group) = groups.iter_mut().find(|(k, _)| k == &key) {
                    group.1.push(feat_idx);
                } else {
                    groups.push((key, vec![feat_idx]));
                }
            }

            let total = groups.len().max(1) as f64;
            let coalescer = PercentCoalescer::new(1, 99);
            let mut fid = 1i64;
            for (group_idx, (key_str, feat_indices)) in groups.iter().enumerate() {
                let geom = merge_to_multi(&input, feat_indices, input_geom_type)?;
                let key_val: FieldValue = if let Some(f) = input.features.get(feat_indices[0]) {
                    f.attributes.get(field_idx).cloned().unwrap_or(FieldValue::Null)
                } else {
                    FieldValue::Text(key_str.clone())
                };
                output
                    .add_feature(Some(geom), &[("FID", FieldValue::Integer(fid)), (fname, key_val)])
                    .map_err(|e| ToolError::Execution(format!("failed adding feature: {e}")))?;
                fid += 1;
                coalescer.emit_unit_fraction(ctx.progress, (group_idx + 1) as f64 / total);
            }
        } else {
            let all_indices: Vec<usize> = (0..input.features.len()).collect();
            let geom = merge_to_multi(&input, &all_indices, input_geom_type)?;
            output
                .add_feature(Some(geom), &[("FID", FieldValue::Integer(1))])
                .map_err(|e| ToolError::Execution(format!("failed adding feature: {e}")))?;
            ctx.progress.progress(1.0);
        }

        write_vector_output(&output, &output_path)
    }
}

// ── MergeVectorsTool ──────────────────────────────────────────────────────────

impl Tool for MergeVectorsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "merge_vectors",
            display_name: "MergeVectors",
            summary: "Combines two or more input vectors of the same geometry type into a single output vector. Output attributes include FID, PARENT (source layer name), PARENT_FID, and any fields common to all inputs.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "inputs", description: "Array of input vector paths (at least two required).", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: true },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("inputs".to_string(), json!(["layer1.geojson", "layer2.geojson"]));
        defaults.insert("output".to_string(), json!("merged.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("inputs".to_string(), json!(["roads_a.shp", "roads_b.shp", "roads_c.shp"]));
        example_args.insert("output".to_string(), json!("roads_merged.geojson"));

        ToolManifest {
            id: "merge_vectors".to_string(),
            display_name: "MergeVectors".to_string(),
            summary: "Combines two or more input vectors of the same geometry type into a single output vector.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "inputs".to_string(), description: "Array of input vector paths (at least two required).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path.".to_string(), required: true },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "merge_three".to_string(),
                description: "Merge three road layer files into one.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "merge".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let inputs = parse_vector_list_arg(args, "inputs")?;
        if inputs.len() < 2 {
            return Err(ToolError::Validation(
                "parameter 'inputs' must contain at least two vector paths".to_string(),
            ));
        }
        let _ = parse_vector_path_arg(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_paths = parse_vector_list_arg(args, "inputs")?;
        if input_paths.len() < 2 {
            return Err(ToolError::Validation(
                "parameter 'inputs' must contain at least two vector paths".to_string(),
            ));
        }
        let output_path_str = parse_vector_path_arg(args, "output")?;
        let output_path = PathBuf::from(&output_path_str);

        ctx.progress.info("running merge_vectors");

        let mut layers: Vec<Layer> = Vec::with_capacity(input_paths.len());
        for path in &input_paths {
            layers.push(read_vector_layer(path, "inputs")?);
        }

        let base_geom_type = layers[0].geom_type;
        for (i, layer) in layers.iter().enumerate().skip(1) {
            if layer.geom_type != base_geom_type {
                return Err(ToolError::Validation(format!(
                    "input {} has geometry type {:?} but input 0 has {:?}; all inputs must share the same geometry type",
                    i, layer.geom_type, base_geom_type
                )));
            }
        }

        // Find fields common to all layers (same name and field_type), excluding FID
        let mut common_fields: Vec<FieldDef> = layers[0]
            .schema
            .fields()
            .iter()
            .filter(|f| f.name.to_uppercase() != "FID")
            .cloned()
            .collect();
        for layer in layers.iter().skip(1) {
            common_fields.retain(|cf| {
                layer
                    .schema
                    .field(&cf.name)
                    .map(|f| f.field_type == cf.field_type)
                    .unwrap_or(false)
            });
        }

        let mut output = Layer::new("merged");
        output.geom_type = base_geom_type;
        apply_input_crs_to_layer(&layers[0], &mut output);
        output.add_field(FieldDef::new("FID", FieldType::Integer));
        output.add_field(FieldDef::new("PARENT", FieldType::Text));
        output.add_field(FieldDef::new("PARENT_FID", FieldType::Integer));
        for cf in &common_fields {
            output.add_field(cf.clone());
        }

        let total_features: usize = layers.iter().map(|l| l.features.len()).sum();
        let total = total_features.max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let mut fid = 1i64;
        let mut processed = 0usize;

        for (layer_idx, layer) in layers.iter().enumerate() {
            let parent_name = Path::new(&input_paths[layer_idx])
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();

            for (feat_idx, feature) in layer.features.iter().enumerate() {
                let mut attrs: Vec<(&str, FieldValue)> = vec![
                    ("FID", FieldValue::Integer(fid)),
                    ("PARENT", FieldValue::Text(parent_name.clone())),
                    ("PARENT_FID", FieldValue::Integer(feat_idx as i64 + 1)),
                ];
                for cf in &common_fields {
                    let val = if let Some(idx) = layer.schema.field_index(&cf.name) {
                        feature.attributes.get(idx).cloned().unwrap_or(FieldValue::Null)
                    } else {
                        FieldValue::Null
                    };
                    attrs.push((cf.name.as_str(), val));
                }
                output
                    .add_feature(feature.geometry.clone(), &attrs)
                    .map_err(|e| ToolError::Execution(format!("failed adding feature: {e}")))?;
                fid += 1;
                processed += 1;
                coalescer.emit_unit_fraction(ctx.progress, processed as f64 / total);
            }
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for VectorLinesToRasterTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "vector_lines_to_raster",
            display_name: "VectorLinesToRaster",
            summary: "Rasterizes line and polygon boundary geometries to a raster grid.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path (lines or polygons).", required: true },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, output remains in memory.", required: false },
                ToolParamSpec { name: "field", description: "Optional numeric field name to burn. Defaults to FID.", required: false },
                ToolParamSpec { name: "zero_background", description: "When true, initialize output background to 0 instead of nodata.", required: false },
                ToolParamSpec { name: "cell_size", description: "Output cell size when 'base' is not supplied. If omitted and no base is given, auto cell size is max extent / 500.", required: false },
                ToolParamSpec { name: "base", description: "Optional base raster path defining output grid and extent.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("lines.gpkg"));
        defaults.insert("field".to_string(), json!("FID"));
        defaults.insert("cell_size".to_string(), json!(10.0));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("roads.gpkg"));
        example_args.insert("field".to_string(), json!("CLASS_ID"));
        example_args.insert("base".to_string(), json!("base_dem.tif"));
        example_args.insert("output".to_string(), json!("roads_lines.tif"));

        ToolManifest {
            id: "vector_lines_to_raster".to_string(),
            display_name: "VectorLinesToRaster".to_string(),
            summary: "Rasterizes line and polygon boundary geometries to a raster grid.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path (lines or polygons).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, output remains in memory.".to_string(), required: false },
                ToolParamDescriptor { name: "field".to_string(), description: "Optional numeric field name to burn. Defaults to FID.".to_string(), required: false },
                ToolParamDescriptor { name: "zero_background".to_string(), description: "When true, initialize output background to 0 instead of nodata.".to_string(), required: false },
                ToolParamDescriptor { name: "cell_size".to_string(), description: "Output cell size when 'base' is not supplied. If omitted and no base is given, auto cell size is max extent / 500.".to_string(), required: false },
                ToolParamDescriptor { name: "base".to_string(), description: "Optional base raster path defining output grid and extent.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "roads_to_raster".to_string(),
                description: "Burn line values onto a base raster grid.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "raster".to_string(), "lines".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        let _ = parse_optional_string(args, "field")?;
        let _ = parse_optional_f64(args, "cell_size")?;
        let _ = parse_optional_string(args, "base")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let field_arg = parse_optional_string(args, "field")?;
        let zero_background = args.get("zero_background").and_then(|v| v.as_bool()).unwrap_or(false);
        let cell_size = parse_optional_f64(args, "cell_size")?.unwrap_or(0.0);
        let base_path = parse_optional_string(args, "base")?;

        ctx.progress.info("running vector_lines_to_raster");
        let input = read_vector_layer(&input_path, "input")?;
        let gt = input.geom_type.unwrap_or(GeometryType::LineString);
        if gt != GeometryType::LineString
            && gt != GeometryType::MultiLineString
            && gt != GeometryType::Polygon
            && gt != GeometryType::MultiPolygon
        {
            return Err(ToolError::Validation(
                "input vector must contain line or polygon geometries for vector_lines_to_raster".to_string(),
            ));
        }

        let nodata = -32768.0;
        let background = if zero_background { 0.0 } else { nodata };
        let burn_source = resolve_burn_field(&input, field_arg)?;
        let data_type = if matches!(burn_source, BurnSource::Fid) {
            DataType::I32
        } else {
            DataType::F32
        };

        let mut output = if let Some(base) = base_path {
            let base_raster = read_raster(base, "base")?;
            Raster::new(RasterConfig {
                cols: base_raster.cols,
                rows: base_raster.rows,
                bands: 1,
                x_min: base_raster.x_min,
                y_min: base_raster.y_min,
                cell_size: base_raster.cell_size_x,
                cell_size_y: Some(base_raster.cell_size_y),
                nodata,
                data_type,
                crs: base_raster.crs.clone(),
                metadata: base_raster.metadata.clone(),
            })
        } else {
            let mut input_for_bbox = input.clone();
            let bbox = input_for_bbox
                .bbox()
                .ok_or_else(|| ToolError::Validation("input vector has no geometry extent".to_string()))?;
            let mut auto_cs = cell_size;
            if auto_cs <= 0.0 {
                auto_cs = ((bbox.max_x - bbox.min_x).max(bbox.max_y - bbox.min_y) / 500.0).max(1e-9);
            }
            let (x_min, y_min, cols, rows) =
                centered_grid_for_bbox(bbox.min_x, bbox.max_x, bbox.min_y, bbox.max_y, auto_cs);
            Raster::new(RasterConfig {
                cols,
                rows,
                bands: 1,
                x_min,
                y_min,
                cell_size: auto_cs,
                cell_size_y: Some(auto_cs),
                nodata,
                data_type,
                crs: vector_to_raster_crs(&input),
                metadata: Vec::new(),
            })
        };

        if background != nodata {
            output.fill(background);
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let mut skipped_no_value = 0usize;
        let mut skipped_outside = 0usize;
        for (feat_idx, feature) in input.features.iter().enumerate() {
            let Some(geometry) = &feature.geometry else {
                continue;
            };
            let burn_value = match burn_source {
                BurnSource::Fid => feat_idx as f64 + 1.0,
                BurnSource::Field { index, .. } => {
                    match feature.attributes.get(index).and_then(field_value_as_f64) {
                        Some(v) => v,
                        None => {
                            skipped_no_value += 1;
                            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total);
                            continue;
                        }
                    }
                }
            };

            let mut parts: Vec<Vec<Coord>> = Vec::new();
            geometry_line_parts(geometry, &mut parts);
            let mut touched_any = false;
            let mut has_segments = false;
            for part in parts {
                if part.len() < 2 {
                    continue;
                }
                has_segments = true;
                for i in 0..part.len() - 1 {
                    if rasterize_segment(&mut output, &part[i], &part[i + 1], burn_value) {
                        touched_any = true;
                    }
                }
            }
            if has_segments && !touched_any {
                skipped_outside += 1;
            }

            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total);
        }

        if skipped_no_value > 0 {
            if let BurnSource::Field { name, .. } = burn_source {
                ctx.progress.info(&format!(
                    "vector_lines_to_raster: skipped {skipped_no_value} feature(s) with null or non-numeric '{name}' values"
                ));
            }
        }
        if skipped_outside > 0 {
            ctx.progress.info(&format!(
                "vector_lines_to_raster: skipped {skipped_outside} feature(s) outside the raster grid"
            ));
        }

        write_raster_output(output, output_path, ctx)
    }
}

#[derive(Clone, Copy)]
struct PolygonTraceSegment {
    p1: (f64, f64),
    p2: (f64, f64),
    value: u32,
}

impl Tool for RasterToVectorPolygonsTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "raster_to_vector_polygons",
            display_name: "RasterToVectorPolygons",
            summary: "Converts non-zero, non-nodata raster regions into polygon vector features with FID and VALUE attributes.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path (single-band).", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("classes.tif"));
        defaults.insert("output".to_string(), json!("classes_polygons.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("landcover.tif"));
        example_args.insert("output".to_string(), json!("landcover_polygons.geojson"));

        ToolManifest {
            id: "raster_to_vector_polygons".to_string(),
            display_name: "RasterToVectorPolygons".to_string(),
            summary: "Converts non-zero, non-nodata raster regions into polygon vector features with FID and VALUE attributes.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path (single-band).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "polygonize_classes".to_string(),
                description: "Convert classified raster patches to polygon features.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "vector".to_string(), "polygonize".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running raster_to_vector_polygons");
        let coalescer = PercentCoalescer::new(1, 99);
        let input = read_raster(&input_path, "input")?;
        if input.bands != 1 {
            return Err(ToolError::Validation(
                "input raster must be single-band for raster_to_vector_polygons".to_string(),
            ));
        }

        let rows = input.rows as isize;
        let cols = input.cols as isize;
        let dx = [0isize, 1, 0, -1, 1, 1, -1, -1];
        let dy = [-1isize, 0, 1, 0, -1, 1, 1, -1];

        // 8-connected clumping by equal value.
        let mut clumps = vec![0u32; input.rows * input.cols];
        let mut visited = vec![false; input.rows * input.cols];
        let mut queue: VecDeque<(isize, isize)> = VecDeque::new();
        let mut clump_val = 1u32;
        let mut clump_to_value = vec![0.0f64];

        for row in 0..rows {
            for col in 0..cols {
                let idx = row as usize * input.cols + col as usize;
                if visited[idx] {
                    continue;
                }
                let Some(v) = input.get_raw(0, row, col) else { continue };
                if input.is_nodata(v) || v == 0.0 {
                    visited[idx] = true;
                    continue;
                }

                visited[idx] = true;
                clumps[idx] = clump_val;
                clump_to_value.push(v);
                queue.push_back((row, col));
                while let Some((rr, cc)) = queue.pop_front() {
                    for n in 0..8 {
                        let rn = rr + dy[n];
                        let cn = cc + dx[n];
                        if rn < 0 || rn >= rows || cn < 0 || cn >= cols {
                            continue;
                        }
                        let n_idx = rn as usize * input.cols + cn as usize;
                        if visited[n_idx] {
                            continue;
                        }
                        let Some(vn) = input.get_raw(0, rn, cn) else { continue };
                        if !input.is_nodata(vn) && vn == v {
                            visited[n_idx] = true;
                            clumps[n_idx] = clump_val;
                            queue.push_back((rn, cn));
                        }
                    }
                }
                clump_val += 1;
            }
            coalescer.emit_unit_fraction(ctx.progress, (row as f64 + 1.0) / rows.max(1) as f64 * 0.25);
        }

        let half_x = input.cell_size_x / 2.0;
        let half_y = input.cell_size_y / 2.0;
        let edge_offsets_pt1_x = [-half_x, half_x, half_x, -half_x];
        let edge_offsets_pt1_y = [half_y, half_y, -half_y, -half_y];
        let edge_offsets_pt2_x = [half_x, half_x, -half_x, -half_x];
        let edge_offsets_pt2_y = [half_y, -half_y, -half_y, half_y];

        // Build boundary segments for each clump.
        let mut segments: Vec<PolygonTraceSegment> = Vec::new();
        let mut tree = KdTree::with_capacity(2, 64);
        let mut node_id = 0usize;
        for row in 0..rows {
            for col in 0..cols {
                let idx = row as usize * input.cols + col as usize;
                let z = clumps[idx];
                if z == 0 {
                    continue;
                }
                for n in 0..4 {
                    let rn = row + dy[n];
                    let cn = col + dx[n];
                    let zn = if rn >= 0 && rn < rows && cn >= 0 && cn < cols {
                        clumps[rn as usize * input.cols + cn as usize]
                    } else {
                        0
                    };
                    if z == zn {
                        continue;
                    }

                    let cx = input.col_center_x(col);
                    let cy = input.row_center_y(row);
                    let p1 = (cx + edge_offsets_pt1_x[n], cy + edge_offsets_pt1_y[n]);
                    let p2 = (cx + edge_offsets_pt2_x[n], cy + edge_offsets_pt2_y[n]);
                    tree.add([p1.0, p1.1], node_id)
                        .map_err(|e| ToolError::Execution(format!("failed adding boundary node: {e}")))?;
                    node_id += 1;
                    tree.add([p2.0, p2.1], node_id)
                        .map_err(|e| ToolError::Execution(format!("failed adding boundary node: {e}")))?;
                    node_id += 1;
                    segments.push(PolygonTraceSegment { p1, p2, value: z });
                }
            }
            coalescer.emit_unit_fraction(ctx.progress, 0.25 + (row as f64 + 1.0) / rows.max(1) as f64 * 0.25);
        }

        let mut rings_by_clump: Vec<Vec<Vec<(f64, f64)>>> = vec![Vec::new(); clump_val as usize];
        let mut node_live = vec![true; segments.len() * 2];
        let prec = (5.0 * f64::EPSILON).tan();

        for node in 0..segments.len() * 2 {
            if !node_live[node] {
                continue;
            }
            let seg_idx = node / 2;
            let z = segments[seg_idx].value as usize;
            let mut current_node = node;
            let line_start = node;
            let mut points: Vec<(f64, f64)> = Vec::new();
            let node_point = |n: usize| {
                if n % 2 == 0 {
                    segments[n / 2].p1
                } else {
                    segments[n / 2].p2
                }
            };
            // Each segment runs clockwise around its cell, so the region is on
            // its right. A trace that starts at a p1 node walks the segments
            // backwards (region on the left) and one that starts at a p2 node
            // walks them forwards (region on the right). Only nodes that keep
            // that direction may continue the trace: at a corner where two
            // diagonal cells meet, taking a segment the other way reverses the
            // ring partway, and its signed area cancels towards zero.
            let backward = line_start % 2 == 0;

            loop {
                let p1 = node_point(current_node);
                points.push(p1);
                node_live[current_node] = false;

                let ret = tree
                    .within(&[p1.0, p1.1], prec, &squared_euclidean)
                    .map_err(|e| ToolError::Execution(format!("failed boundary node lookup: {e}")))?;

                let mut connected_nodes: Vec<usize> = Vec::new();
                for hit in &ret {
                    let node_n = *hit.1;
                    let seg_n = node_n / 2;
                    if segments[seg_n].value as usize == z
                        && node_live[node_n]
                        && (node_n % 2 == 1) == backward
                    {
                        connected_nodes.push(node_n);
                    }
                }

                if connected_nodes.is_empty() {
                    current_node = if current_node % 2 == 0 {
                        current_node + 1
                    } else {
                        current_node - 1
                    };
                    if !node_live[current_node] {
                        let p_close = if line_start % 2 == 0 {
                            segments[line_start / 2].p1
                        } else {
                            segments[line_start / 2].p2
                        };
                        points.push(p_close);
                        break;
                    }
                } else {
                    // Where two diagonal cells meet at a corner there are two
                    // ways on. Take the sharpest turn towards the region, so
                    // each cell's loop closes on itself and the loops only
                    // touch at the corner instead of crossing there.
                    let chosen = if connected_nodes.len() == 1 {
                        connected_nodes[0]
                    } else {
                        // Arriving at the start node, the trace came along the
                        // start segment from its other end.
                        let p_prev = if points.len() >= 2 {
                            points[points.len() - 2]
                        } else {
                            node_point(line_start ^ 1)
                        };
                        let incoming = (p1.0 - p_prev.0, p1.1 - p_prev.1);
                        let turn = |n: usize| {
                            let p_next = node_point(n ^ 1);
                            let outgoing = (p_next.0 - p1.0, p_next.1 - p1.1);
                            let cross = incoming.0 * outgoing.1 - incoming.1 * outgoing.0;
                            let dot = incoming.0 * outgoing.0 + incoming.1 * outgoing.1;
                            // Left turns are positive; the region is on the
                            // left when walking backwards.
                            let angle = cross.atan2(dot);
                            if backward { angle } else { -angle }
                        };
                        *connected_nodes
                            .iter()
                            .max_by(|&&a, &&b| turn(a).total_cmp(&turn(b)))
                            .expect("connected_nodes is not empty")
                    };
                    node_live[chosen] = false;
                    current_node = chosen ^ 1;
                    // Back at the start: close the ring here, or a start node
                    // at a corner would carry the trace on into the next loop.
                    if current_node == line_start {
                        points.push(node_point(line_start));
                        break;
                    }
                }
            }

            // Every vertex is a cell corner, so its lattice index identifies it
            // exactly, where the coordinates of one corner reached from two
            // cells can differ in the last bit.
            let corner = |p: (f64, f64)| {
                (
                    ((p.0 - input.x_min) / input.cell_size_x).round() as i64,
                    ((p.1 - input.y_min) / input.cell_size_y).round() as i64,
                )
            };
            for mut points in split_ring_at_repeated_vertices(points, corner) {
                if points.len() < 4 {
                    continue;
                }
                // Remove collinear interior points.
                let mut i = 1usize;
                while i + 1 < points.len() {
                    let p0 = points[i - 1];
                    let p1 = points[i];
                    let p2 = points[i + 1];
                    let cross = ((p1.1 - p0.1) * (p2.0 - p1.0) - (p2.1 - p1.1) * (p1.0 - p0.0)).abs();
                    let dot = ((p1.0 - p0.0) * (p2.0 - p1.0) + (p1.1 - p0.1) * (p2.1 - p1.1)).abs();
                    if cross <= dot * prec {
                        points.remove(i);
                    } else {
                        i += 1;
                    }
                }
                if points.first() != points.last() {
                    points.push(points[0]);
                }
                rings_by_clump[z].push(points);
            }
        }

        // Build vector output with VALUE and FID fields.
        let mut output = Layer::new(
            Path::new(&input_path)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("raster_polygons"),
        )
        .with_geom_type(GeometryType::Polygon);
        apply_raster_crs_to_layer(&input, &mut output);
        output.add_field(FieldDef::new("FID", FieldType::Integer));
        output.add_field(FieldDef::new("VALUE", FieldType::Float).width(18).precision(8));

        let mut next_fid = 1i64;
        let total_clumps = (clump_val as usize).saturating_sub(1).max(1) as f64;
        for clump_id in 1..clump_val as usize {
            let polygons = group_traced_rings(&rings_by_clump[clump_id]);
            if polygons.is_empty() {
                continue;
            }

            let geom = if polygons.len() == 1 {
                let (exterior, holes) = &polygons[0];
                Geometry::Polygon {
                    exterior: Ring(normalize_ring(exterior)),
                    interiors: holes.iter().map(|r| Ring(normalize_ring(r))).collect(),
                }
            } else {
                Geometry::MultiPolygon(
                    polygons
                        .iter()
                        .map(|(exterior, holes)| {
                            (
                                Ring(normalize_ring(exterior)),
                                holes.iter().map(|r| Ring(normalize_ring(r))).collect(),
                            )
                        })
                        .collect(),
                )
            };

            output
                .add_feature(
                    Some(geom),
                    &[
                        ("FID", FieldValue::Integer(next_fid)),
                        ("VALUE", FieldValue::Float(clump_to_value[clump_id])),
                    ],
                )
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
            next_fid += 1;

            coalescer.emit_unit_fraction(ctx.progress, 0.5 + (clump_id as f64 / total_clumps) * 0.5);
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for RasterToVectorLinesTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "raster_to_vector_lines",
            display_name: "RasterToVectorLines",
            summary: "Converts non-zero, non-nodata raster line cells into polyline vector features.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path (single-band).", required: true },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("lines.tif"));
        defaults.insert("output".to_string(), json!("lines.geojson"));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("streams_binary.tif"));
        example_args.insert("output".to_string(), json!("streams_lines.geojson"));

        ToolManifest {
            id: "raster_to_vector_lines".to_string(),
            display_name: "RasterToVectorLines".to_string(),
            summary: "Converts non-zero, non-nodata raster line cells into polyline vector features.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path (single-band).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. If omitted, a GeoJSON path is derived beside the input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "basic_run".to_string(),
                description: "Convert line raster cells to polylines.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "vector".to_string(), "lines".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running raster_to_vector_lines");
        let coalescer = PercentCoalescer::new(1, 99);
        let input = read_raster(&input_path, "input")?;
        if input.bands != 1 {
            return Err(ToolError::Validation(
                "input raster must be single-band for raster_to_vector_lines".to_string(),
            ));
        }

        let rows = input.rows as isize;
        let cols = input.cols as isize;
        let dx = [1isize, 1, 1, 0, -1, -1, -1, 0];
        let dy = [-1isize, 0, 1, 1, 1, 0, -1, -1];
        let mut queue: VecDeque<(isize, isize)> = VecDeque::new();
        let mut visited = vec![1i8; input.rows * input.cols];
        let mut num_neigh = vec![0i8; input.rows * input.cols];
        let mut active_cells = 0usize;

        for row in 0..rows {
            for col in 0..cols {
                let Some(v) = input.get_raw(0, row, col) else { continue };
                if input.is_nodata(v) || v == 0.0 {
                    continue;
                }
                let idx = row as usize * input.cols + col as usize;
                visited[idx] = 0;
                active_cells += 1;
                let mut count = 0i8;
                for i in 0..8 {
                    let rn = row + dy[i];
                    let cn = col + dx[i];
                    if let Some(vn) = input.get_raw(0, rn, cn) {
                        if !input.is_nodata(vn) && vn != 0.0 {
                            count += 1;
                        }
                    }
                }
                num_neigh[idx] = count;
                if count == 1 {
                    queue.push_back((row, col));
                }
            }
            coalescer.emit_unit_fraction(ctx.progress, (row as f64 + 1.0) / rows.max(1) as f64 * 0.2);
        }

        let mut output = Layer::new(
            Path::new(&input_path)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("raster_lines"),
        )
        .with_geom_type(GeometryType::LineString);
        apply_raster_crs_to_layer(&input, &mut output);
        output.add_field(FieldDef::new("FID", FieldType::Integer));
        output.add_field(FieldDef::new("VALUE", FieldType::Float).width(18).precision(8));

        let mut next_fid = 1i64;
        let mut solved_cells = 0usize;

        while let Some((mut row, mut col)) = queue.pop_front() {
            let idx = row as usize * input.cols + col as usize;
            if visited[idx] != 0 {
                continue;
            }
            let current_val = input.get_raw(0, row, col).unwrap_or(input.nodata);
            let mut points: Vec<(f64, f64)> = Vec::new();

            loop {
                let current_idx = row as usize * input.cols + col as usize;
                if visited[current_idx] != 0 {
                    break;
                }
                points.push((input.col_center_x(col), input.row_center_y(row)));
                visited[current_idx] = 1;
                solved_cells += 1;

                let mut highest = 0i8;
                let mut next_rc: Option<(isize, isize)> = None;
                let mut other_nodes: Vec<(isize, isize)> = Vec::new();
                for i in 0..8 {
                    let rn = row + dy[i];
                    let cn = col + dx[i];
                    if rn < 0 || rn >= rows || cn < 0 || cn >= cols {
                        continue;
                    }
                    let n_idx = rn as usize * input.cols + cn as usize;
                    if visited[n_idx] != 0 {
                        continue;
                    }
                    let Some(vn) = input.get_raw(0, rn, cn) else { continue };
                    if input.is_nodata(vn) || vn != current_val {
                        continue;
                    }
                    let neigh = num_neigh[n_idx];
                    if neigh > highest {
                        if let Some(rc) = next_rc {
                            other_nodes.push(rc);
                        }
                        highest = neigh;
                        next_rc = Some((rn, cn));
                    } else {
                        other_nodes.push((rn, cn));
                    }
                }

                for rc in other_nodes {
                    queue.push_back(rc);
                }

                if let Some((rn, cn)) = next_rc {
                    row = rn;
                    col = cn;
                } else {
                    break;
                }
            }

            if points.len() > 1 {
                let geom = Geometry::line_string(points.into_iter().map(|(x, y)| wbvector::Coord::xy(x, y)).collect());
                output
                    .add_feature(
                        Some(geom),
                        &[
                            ("FID", FieldValue::Integer(next_fid)),
                            ("VALUE", FieldValue::Float(current_val)),
                        ],
                    )
                    .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
                next_fid += 1;
            }

            let trace_part = if active_cells == 0 {
                1.0
            } else {
                solved_cells as f64 / active_cells as f64
            };
            coalescer.emit_unit_fraction(ctx.progress, 0.2 + trace_part * 0.8);
        }

        // Catch closed loops disconnected from endpoints.
        for row in 0..rows {
            for col in 0..cols {
                let idx = row as usize * input.cols + col as usize;
                if visited[idx] != 0 {
                    continue;
                }

                let current_val = input.get_raw(0, row, col).unwrap_or(input.nodata);
                let mut points: Vec<(f64, f64)> = Vec::new();
                let (mut rr, mut cc) = (row, col);
                loop {
                    let current_idx = rr as usize * input.cols + cc as usize;
                    if visited[current_idx] != 0 {
                        break;
                    }
                    points.push((input.col_center_x(cc), input.row_center_y(rr)));
                    visited[current_idx] = 1;

                    let mut highest = 0i8;
                    let mut next_rc: Option<(isize, isize)> = None;
                    for i in 0..8 {
                        let rn = rr + dy[i];
                        let cn = cc + dx[i];
                        if rn < 0 || rn >= rows || cn < 0 || cn >= cols {
                            continue;
                        }
                        let n_idx = rn as usize * input.cols + cn as usize;
                        if visited[n_idx] != 0 {
                            continue;
                        }
                        let Some(vn) = input.get_raw(0, rn, cn) else { continue };
                        if input.is_nodata(vn) || vn != current_val {
                            continue;
                        }
                        let neigh = num_neigh[n_idx];
                        if neigh > highest {
                            highest = neigh;
                            next_rc = Some((rn, cn));
                        }
                    }

                    if let Some((rn, cn)) = next_rc {
                        rr = rn;
                        cc = cn;
                    } else {
                        break;
                    }
                }

                if points.len() > 1 {
                    let geom = Geometry::line_string(points.into_iter().map(|(x, y)| wbvector::Coord::xy(x, y)).collect());
                    output
                        .add_feature(
                            Some(geom),
                            &[
                                ("FID", FieldValue::Integer(next_fid)),
                                ("VALUE", FieldValue::Float(current_val)),
                            ],
                        )
                        .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
                    next_fid += 1;
                }
            }
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for VectorPointsToRasterTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "vector_points_to_raster",
            display_name: "VectorPointsToRaster",
            summary: "Rasterizes point or multipoint vectors to a grid using a selected assignment operation.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path (point/multipoint).", required: true },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, result is in-memory.", required: false },
                ToolParamSpec { name: "field", description: "Optional numeric field used for raster values. Defaults to FID.", required: false },
                ToolParamSpec { name: "assign", description: "Assignment operation: last, first, min, max, sum, num, mean.", required: false },
                ToolParamSpec { name: "zero_background", description: "When true, initializes background to 0; otherwise nodata.", required: false },
                ToolParamSpec { name: "cell_size", description: "Output cell size. Required when 'base' is not provided.", required: false },
                ToolParamSpec { name: "base", description: "Optional base raster path to define extent/grid.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("points.gpkg"));
        defaults.insert("assign".to_string(), json!("last"));
        defaults.insert("cell_size".to_string(), json!(10.0));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("samples.geojson"));
        example_args.insert("field".to_string(), json!("ELEV"));
        example_args.insert("assign".to_string(), json!("mean"));
        example_args.insert("base".to_string(), json!("dem_base.tif"));
        example_args.insert("output".to_string(), json!("samples_mean.tif"));

        ToolManifest {
            id: "vector_points_to_raster".to_string(),
            display_name: "VectorPointsToRaster".to_string(),
            summary: "Rasterizes point or multipoint vectors to a grid using a selected assignment operation.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path (point/multipoint).".to_string(), required: true },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, result is in-memory.".to_string(), required: false },
                ToolParamDescriptor { name: "field".to_string(), description: "Optional numeric field used for raster values. Defaults to FID.".to_string(), required: false },
                ToolParamDescriptor { name: "assign".to_string(), description: "Assignment operation: last, first, min, max, sum, num, mean.".to_string(), required: false },
                ToolParamDescriptor { name: "zero_background".to_string(), description: "When true, initializes background to 0; otherwise nodata.".to_string(), required: false },
                ToolParamDescriptor { name: "cell_size".to_string(), description: "Output cell size. Required when 'base' is not provided.".to_string(), required: false },
                ToolParamDescriptor { name: "base".to_string(), description: "Optional base raster path to define extent/grid.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "mean_to_base".to_string(),
                description: "Rasterize point samples to a base raster grid using mean aggregation.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "raster".to_string(), "rasterize".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_output_path(args, "output")?;
        let _ = parse_optional_f64(args, "cell_size")?;
        let _ = parse_optional_string(args, "field")?;
        let _ = parse_optional_string(args, "assign")?;
        let _ = parse_optional_string(args, "base")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let field_arg = parse_optional_string(args, "field")?;
        let assign = parse_assign_op(args);
        let zero_background = args.get("zero_background").and_then(|v| v.as_bool()).unwrap_or(false);
        let cell_size = parse_optional_f64(args, "cell_size")?.unwrap_or(0.0);
        let base_path = parse_optional_string(args, "base")?;

        ctx.progress.info("running vector_points_to_raster");
        let input = read_vector_layer(&input_path, "input")?;
        let input_geom_type = input.geom_type.unwrap_or(GeometryType::Point);
        if input_geom_type != GeometryType::Point && input_geom_type != GeometryType::MultiPoint {
            return Err(ToolError::Validation(
                "input vector must contain point or multipoint geometries for vector_points_to_raster".to_string(),
            ));
        }

        let nodata = -32768.0;
        let background = if zero_background { 0.0 } else { nodata };
        let burn_source = resolve_burn_field(&input, field_arg)?;
        let count_only = assign.contains("num");

        let data_type = if matches!(burn_source, BurnSource::Fid) || count_only {
            DataType::I32
        } else {
            DataType::F32
        };

        let mut output = if let Some(base) = base_path {
            let base_raster = read_raster(base, "base")?;
            Raster::new(RasterConfig {
                cols: base_raster.cols,
                rows: base_raster.rows,
                bands: 1,
                x_min: base_raster.x_min,
                y_min: base_raster.y_min,
                cell_size: base_raster.cell_size_x,
                cell_size_y: Some(base_raster.cell_size_y),
                nodata,
                data_type,
                crs: base_raster.crs.clone(),
                metadata: base_raster.metadata.clone(),
            })
        } else {
            if cell_size <= 0.0 {
                return Err(ToolError::Validation(
                    "either 'cell_size' (> 0) or 'base' must be provided".to_string(),
                ));
            }
            let mut input_for_bbox = input.clone();
            let bbox = input_for_bbox.bbox().ok_or_else(|| {
                ToolError::Validation("input vector has no geometry extent".to_string())
            })?;
            let (x_min, y_min, cols, rows) =
                centered_grid_for_bbox(bbox.min_x, bbox.max_x, bbox.min_y, bbox.max_y, cell_size);
            Raster::new(RasterConfig {
                cols,
                rows,
                bands: 1,
                x_min,
                y_min,
                cell_size,
                cell_size_y: Some(cell_size),
                nodata,
                data_type,
                crs: vector_to_raster_crs(&input),
                metadata: Vec::new(),
            })
        };

        if background != nodata {
            output.fill(background);
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let mut counts: Option<Vec<f64>> = if assign.contains("mean") || assign.contains("average") {
            Some(vec![0.0; output.rows * output.cols])
        } else {
            None
        };
        let mut skipped_no_value = 0usize;
        let mut skipped_outside = 0usize;

        for (feat_idx, feature) in input.features.iter().enumerate() {
            let Some(geom) = &feature.geometry else {
                continue;
            };
            let value = if count_only {
                1.0
            } else {
                match burn_source {
                    BurnSource::Fid => feat_idx as f64 + 1.0,
                    BurnSource::Field { index, .. } => {
                        match feature.attributes.get(index).and_then(field_value_as_f64) {
                            Some(v) => v,
                            None => {
                                skipped_no_value += 1;
                                coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total * 0.9);
                                continue;
                            }
                        }
                    }
                }
            };

            let pts = feature_points(geom);
            let mut inside_any = false;
            for (x, y) in &pts {
                let Some((col, row)) = world_to_pixel_inclusive(&output, *x, *y) else {
                    continue;
                };
                inside_any = true;
                let existing = output.get(0, row, col);
                let incoming = if assign.contains("num") {
                    1.0
                } else {
                    value
                };

                if assign.contains("first") {
                    if output.is_nodata(existing) || existing == background {
                        output
                            .set(0, row, col, incoming)
                            .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                    }
                } else if assign.contains("min") {
                    if output.is_nodata(existing) || existing == background || incoming < existing {
                        output
                            .set(0, row, col, incoming)
                            .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                    }
                } else if assign.contains("max") {
                    if output.is_nodata(existing) || existing == background || incoming > existing {
                        output
                            .set(0, row, col, incoming)
                            .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                    }
                } else if assign.contains("sum") || assign.contains("total") || assign.contains("num") {
                    let updated = if output.is_nodata(existing) || existing == background {
                        incoming
                    } else {
                        existing + incoming
                    };
                    output
                        .set(0, row, col, updated)
                        .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                } else if assign.contains("mean") || assign.contains("average") {
                    let updated = if output.is_nodata(existing) || existing == background {
                        incoming
                    } else {
                        existing + incoming
                    };
                    output
                        .set(0, row, col, updated)
                        .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                    if let Some(ref mut n) = counts {
                        let idx = row as usize * output.cols + col as usize;
                        n[idx] += 1.0;
                    }
                } else {
                    // default: last
                    output
                        .set(0, row, col, incoming)
                        .map_err(|e| ToolError::Execution(format!("failed setting raster value: {e}")))?;
                }
            }
            if !pts.is_empty() && !inside_any {
                skipped_outside += 1;
            }

            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total * 0.9);
        }

        if let Some(n) = counts {
            for row in 0..output.rows as isize {
                for col in 0..output.cols as isize {
                    let idx = row as usize * output.cols + col as usize;
                    if n[idx] > 0.0 {
                        let sum = output.get(0, row, col);
                        output
                            .set(0, row, col, sum / n[idx])
                            .map_err(|e| ToolError::Execution(format!("failed finalizing mean value: {e}")))?;
                    }
                }
            }
        }

        if skipped_no_value > 0 {
            if let BurnSource::Field { name, .. } = burn_source {
                ctx.progress.info(&format!(
                    "vector_points_to_raster: skipped {skipped_no_value} feature(s) with null or non-numeric '{name}' values"
                ));
            }
        }
        if skipped_outside > 0 {
            ctx.progress.info(&format!(
                "vector_points_to_raster: skipped {skipped_outside} feature(s) outside the raster grid"
            ));
        }

        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for NewRasterFromBaseVectorTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "new_raster_from_base_vector",
            display_name: "NewRasterFromBaseVector",
            summary: "Creates a new raster from a base vector extent and cell size, filled with an optional value.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "base", description: "Base vector path.", required: true },
                ToolParamSpec { name: "cell_size", description: "Output grid cell size (> 0).", required: true },
                ToolParamSpec { name: "out_val", description: "Optional fill value. Defaults to nodata (-32768).", required: false },
                ToolParamSpec { name: "data_type", description: "Optional output data type keyword: integer, float, or double.", required: false },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, output remains in memory.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("base".to_string(), json!("boundary.gpkg"));
        defaults.insert("cell_size".to_string(), json!(10.0));
        defaults.insert("out_val".to_string(), json!(-32768.0));
        defaults.insert("data_type".to_string(), json!("float"));

        let mut example_args = ToolArgs::new();
        example_args.insert("base".to_string(), json!("study_area.geojson"));
        example_args.insert("cell_size".to_string(), json!(5.0));
        example_args.insert("out_val".to_string(), json!(0.0));
        example_args.insert("data_type".to_string(), json!("integer"));
        example_args.insert("output".to_string(), json!("new_grid.tif"));

        ToolManifest {
            id: "new_raster_from_base_vector".to_string(),
            display_name: "NewRasterFromBaseVector".to_string(),
            summary: "Creates a new raster from a base vector extent and cell size, filled with an optional value.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "base".to_string(), description: "Base vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "cell_size".to_string(), description: "Output grid cell size (> 0).".to_string(), required: true },
                ToolParamDescriptor { name: "out_val".to_string(), description: "Optional fill value. Defaults to nodata (-32768).".to_string(), required: false },
                ToolParamDescriptor { name: "data_type".to_string(), description: "Optional output data type keyword: integer, float, or double.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, output remains in memory.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "new_grid_from_vector".to_string(),
                description: "Create a zero-filled integer raster from vector extent.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "vector".to_string(), "grid".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "base")?;
        let cell_size = parse_optional_f64(args, "cell_size")?
            .ok_or_else(|| ToolError::Validation("parameter 'cell_size' is required".to_string()))?;
        if cell_size <= 0.0 {
            return Err(ToolError::Validation(
                "parameter 'cell_size' must be greater than zero".to_string(),
            ));
        }
        let _ = parse_optional_f64(args, "out_val")?;
        let _ = parse_optional_string(args, "data_type")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let base_path = parse_vector_path_arg(args, "base")?;
        let cell_size = parse_optional_f64(args, "cell_size")?
            .ok_or_else(|| ToolError::Validation("parameter 'cell_size' is required".to_string()))?;
        if cell_size <= 0.0 {
            return Err(ToolError::Validation(
                "parameter 'cell_size' must be greater than zero".to_string(),
            ));
        }
        let output_path = parse_optional_output_path(args, "output")?;
        let nodata = -32768.0;
        let out_val = parse_optional_f64(args, "out_val")?.unwrap_or(nodata);
        let data_type_str = parse_optional_string(args, "data_type")?.unwrap_or("float");

        ctx.progress.info("running new_raster_from_base_vector");
        let base = read_vector_layer(&base_path, "base")?;
        let mut base_for_bbox = base.clone();
        let bbox = base_for_bbox
            .bbox()
            .ok_or_else(|| ToolError::Validation("base vector has no geometry extent".to_string()))?;

        let west = bbox.min_x;
        let north = bbox.max_y;
        let rows = ((north - bbox.min_y) / cell_size).ceil().max(1.0) as usize;
        let cols = ((bbox.max_x - west) / cell_size).ceil().max(1.0) as usize;

        let data_type = {
            let lower = data_type_str.to_ascii_lowercase();
            if lower.contains('i') {
                DataType::I16
            } else if lower.contains('d') {
                DataType::F64
            } else {
                DataType::F32
            }
        };

        let mut output = Raster::new(RasterConfig {
            cols,
            rows,
            bands: 1,
            x_min: west,
            y_min: north - rows as f64 * cell_size,
            cell_size,
            cell_size_y: Some(cell_size),
            nodata,
            data_type,
            crs: vector_to_raster_crs(&base),
            metadata: Vec::new(),
        });

        if out_val != nodata {
            output.fill(out_val);
        }

        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for RemoveRasterPolygonHolesTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "remove_raster_polygon_holes",
            display_name: "RemoveRasterPolygonHoles",
            summary: "Removes interior background holes (0 or nodata regions enclosed by foreground) from raster polygons.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input raster path (single-band).", required: true },
                ToolParamSpec { name: "threshold", description: "Optional maximum hole size in cells to remove. 0 means all enclosed holes.", required: false },
                ToolParamSpec { name: "use_diagonals", description: "Use 8-neighbour connectedness for clumping and edge connectivity.", required: false },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, output remains in memory.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("classified.tif"));
        defaults.insert("threshold".to_string(), json!(0));
        defaults.insert("use_diagonals".to_string(), json!(false));

        let mut example_args = ToolArgs::new();
        example_args.insert("input".to_string(), json!("water_mask.tif"));
        example_args.insert("threshold".to_string(), json!(500));
        example_args.insert("use_diagonals".to_string(), json!(true));
        example_args.insert("output".to_string(), json!("water_no_holes.tif"));

        ToolManifest {
            id: "remove_raster_polygon_holes".to_string(),
            display_name: "RemoveRasterPolygonHoles".to_string(),
            summary: "Removes interior background holes (0 or nodata regions enclosed by foreground) from raster polygons.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input raster path (single-band).".to_string(), required: true },
                ToolParamDescriptor { name: "threshold".to_string(), description: "Optional maximum hole size in cells to remove. 0 means all enclosed holes.".to_string(), required: false },
                ToolParamDescriptor { name: "use_diagonals".to_string(), description: "Use 8-neighbour connectedness for clumping and edge connectivity.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, output remains in memory.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "remove_small_holes".to_string(),
                description: "Remove enclosed background holes smaller than a threshold size.".to_string(),
                args: example_args,
            }],
            tags: vec!["data-tools".to_string(), "raster".to_string(), "holes".to_string(), "morphology".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_raster_path_arg(args, "input")?;
        let _ = parse_optional_usize(args, "threshold")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_raster_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let mut threshold = parse_optional_usize(args, "threshold")?.unwrap_or(usize::MAX);
        if threshold == 0 {
            threshold = usize::MAX;
        }
        let use_diagonals = args
            .get("use_diagonals")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        ctx.progress.info("running remove_raster_polygon_holes");
        let input = read_raster(&input_path, "input")?;
        if input.bands != 1 {
            return Err(ToolError::Validation(
                "input raster must be single-band for remove_raster_polygon_holes".to_string(),
            ));
        }

        let rows = input.rows as isize;
        let coalescer = PercentCoalescer::new(1, 99);
        let cols = input.cols as isize;
        let is_bg = |v: f64| input.is_nodata(v) || v == 0.0;

        let (dx, dy): (Vec<isize>, Vec<isize>) = if use_diagonals {
            (
                vec![1, 1, 1, 0, -1, -1, -1, 0],
                vec![-1, 0, 1, 1, 1, 0, -1, -1],
            )
        } else {
            (vec![1, 0, -1, 0], vec![0, 1, 0, -1])
        };

        let mut labels = vec![-1i32; input.rows * input.cols];
        let mut clump_sizes: Vec<usize> = vec![0];
        let mut clump_touches_edge: Vec<bool> = vec![false];
        let mut next_label = 1i32;
        let mut stack: Vec<(isize, isize)> = Vec::new();

        for row in 0..rows {
            for col in 0..cols {
                let idx = row as usize * input.cols + col as usize;
                if labels[idx] != -1 {
                    continue;
                }
                let v = input.get(0, row, col);
                if !is_bg(v) {
                    labels[idx] = 0;
                    continue;
                }

                labels[idx] = next_label;
                stack.push((row, col));
                let mut size = 0usize;
                let mut touches_edge = row == 0 || col == 0 || row == rows - 1 || col == cols - 1;

                while let Some((r, c)) = stack.pop() {
                    size += 1;
                    for n in 0..dx.len() {
                        let rn = r + dy[n];
                        let cn = c + dx[n];
                        if rn < 0 || rn >= rows || cn < 0 || cn >= cols {
                            continue;
                        }
                        if rn == 0 || cn == 0 || rn == rows - 1 || cn == cols - 1 {
                            touches_edge = true;
                        }
                        let n_idx = rn as usize * input.cols + cn as usize;
                        if labels[n_idx] != -1 {
                            continue;
                        }
                        let vn = input.get(0, rn, cn);
                        if is_bg(vn) {
                            labels[n_idx] = next_label;
                            stack.push((rn, cn));
                        } else {
                            labels[n_idx] = 0;
                        }
                    }
                }

                clump_sizes.push(size);
                clump_touches_edge.push(touches_edge);
                next_label += 1;
            }
            coalescer.emit_unit_fraction(ctx.progress, (row as f64 + 1.0) / rows.max(1) as f64 * 0.35);
        }

        let mut output = input.as_ref().clone();

        // For each removable hole clump, fill with the most common neighbouring foreground value.
        for label in 1..next_label {
            let lidx = label as usize;
            if clump_touches_edge[lidx] || clump_sizes[lidx] >= threshold {
                continue;
            }

            let mut value_counts: std::collections::HashMap<u64, (f64, usize)> =
                std::collections::HashMap::new();
            let mut cells: Vec<(isize, isize)> = Vec::with_capacity(clump_sizes[lidx]);

            for row in 0..rows {
                for col in 0..cols {
                    let idx = row as usize * input.cols + col as usize;
                    if labels[idx] != label {
                        continue;
                    }
                    cells.push((row, col));
                    for n in 0..8 {
                        let ndx = [1isize, 1, 1, 0, -1, -1, -1, 0][n];
                        let ndy = [-1isize, 0, 1, 1, 1, 0, -1, -1][n];
                        let rn = row + ndy;
                        let cn = col + ndx;
                        if rn < 0 || rn >= rows || cn < 0 || cn >= cols {
                            continue;
                        }
                        let n_idx = rn as usize * input.cols + cn as usize;
                        if labels[n_idx] == label {
                            continue;
                        }
                        let v = output.get(0, rn, cn);
                        if is_bg(v) {
                            continue;
                        }
                        let key = v.to_bits();
                        let entry = value_counts.entry(key).or_insert((v, 0));
                        entry.1 += 1;
                    }
                }
            }

            let fill_value = if let Some((_, (v, _))) = value_counts
                .iter()
                .max_by_key(|(_, (_, count))| *count)
            {
                *v
            } else {
                1.0
            };

            for (row, col) in cells {
                output
                    .set(0, row, col, fill_value)
                    .map_err(|e| ToolError::Execution(format!("failed filling hole cell: {e}")))?;
            }
        }

        ctx.progress.progress(1.0);
        write_raster_output(output, output_path, ctx)
    }
}

impl Tool for CsvPointsToVectorTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "csv_points_to_vector",
            display_name: "CsvPointsToVector",
            summary: "Imports point records from a CSV file into a point vector layer.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input_file", description: "Input CSV file path.", required: true },
                ToolParamSpec { name: "x_field_num", description: "Zero-based index for X coordinate field. Defaults to 0.", required: false },
                ToolParamSpec { name: "y_field_num", description: "Zero-based index for Y coordinate field. Defaults to 1.", required: false },
                ToolParamSpec { name: "epsg", description: "Optional EPSG code for output CRS.", required: false },
                ToolParamSpec { name: "output", description: "Output vector path.", required: true },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input_file".to_string(), json!("points.csv"));
        defaults.insert("x_field_num".to_string(), json!(0));
        defaults.insert("y_field_num".to_string(), json!(1));
        defaults.insert("output".to_string(), json!("points.geojson"));

        let mut example = ToolArgs::new();
        example.insert("input_file".to_string(), json!("samples.csv"));
        example.insert("x_field_num".to_string(), json!(2));
        example.insert("y_field_num".to_string(), json!(3));
        example.insert("epsg".to_string(), json!(4326));
        example.insert("output".to_string(), json!("samples_points.gpkg"));

        ToolManifest {
            id: "csv_points_to_vector".to_string(),
            display_name: "CsvPointsToVector".to_string(),
            summary: "Imports point records from a CSV file into a point vector layer.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input_file".to_string(), description: "Input CSV file path.".to_string(), required: true },
                ToolParamDescriptor { name: "x_field_num".to_string(), description: "Zero-based index for X coordinate field. Defaults to 0.".to_string(), required: false },
                ToolParamDescriptor { name: "y_field_num".to_string(), description: "Zero-based index for Y coordinate field. Defaults to 1.".to_string(), required: false },
                ToolParamDescriptor { name: "epsg".to_string(), description: "Optional EPSG code for output CRS.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path.".to_string(), required: true },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "csv_import".to_string(),
                description: "Import CSV points with explicit X/Y fields.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "csv".to_string(), "vector".to_string(), "points".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_optional_string(args, "input_file")?
            .ok_or_else(|| ToolError::Validation("parameter 'input_file' is required".to_string()))?;
        let _ = parse_vector_path_arg(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, _ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_file = parse_optional_string(args, "input_file")?
            .ok_or_else(|| ToolError::Validation("parameter 'input_file' is required".to_string()))?;
        let output_path = PathBuf::from(parse_vector_path_arg(args, "output")?);
        let x_field = parse_optional_usize(args, "x_field_num")?.unwrap_or(0);
        let y_field = parse_optional_usize(args, "y_field_num")?.unwrap_or(1);
        let epsg = parse_optional_usize(args, "epsg")?.and_then(|v| u32::try_from(v).ok());

        let (headers, rows) = parse_csv_table(input_file)?;
        if headers.is_empty() || rows.is_empty() {
            return Err(ToolError::Validation("csv file does not contain data rows".to_string()));
        }
        if x_field >= headers.len() || y_field >= headers.len() {
            return Err(ToolError::Validation(
                "x_field_num or y_field_num index out of bounds".to_string(),
            ));
        }

        let mut field_types: Vec<FieldType> = Vec::with_capacity(headers.len());
        for (idx, _) in headers.iter().enumerate() {
            if idx == x_field || idx == y_field {
                field_types.push(FieldType::Float);
            } else {
                let samples = rows.iter().map(|r| r[idx].clone()).collect::<Vec<_>>();
                field_types.push(infer_field_type(&samples));
            }
        }

        let mut output = Layer::new(
            Path::new(input_file)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("csv_points"),
        )
        .with_geom_type(GeometryType::Point);
        if let Some(epsg_code) = epsg {
            output.set_crs_epsg(Some(epsg_code));
        }

        for (name, ty) in headers.iter().zip(field_types.iter()) {
            output.add_field(FieldDef::new(name.clone(), *ty));
        }

        for row in &rows {
            let x = row[x_field].trim().parse::<f64>().map_err(|_| {
                ToolError::Validation(format!("failed parsing X coordinate '{}': expected numeric", row[x_field]))
            })?;
            let y = row[y_field].trim().parse::<f64>().map_err(|_| {
                ToolError::Validation(format!("failed parsing Y coordinate '{}': expected numeric", row[y_field]))
            })?;

            let attrs: Vec<(&str, FieldValue)> = headers
                .iter()
                .enumerate()
                .map(|(i, h)| (h.as_str(), parse_typed_value(&row[i], field_types[i])))
                .collect();

            output
                .add_feature(Some(Geometry::point(x, y)), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding output feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for ExportTableToCsvTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "export_table_to_csv",
            display_name: "ExportTableToCsv",
            summary: "Exports a vector attribute table to a CSV file.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input vector path.", required: true },
                ToolParamSpec { name: "output_csv_file", description: "Output CSV file path.", required: true },
                ToolParamSpec { name: "headers", description: "Include header row in output. Defaults to true.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("input.gpkg"));
        defaults.insert("output_csv_file".to_string(), json!("table.csv"));
        defaults.insert("headers".to_string(), json!(true));

        let mut example = ToolArgs::new();
        example.insert("input".to_string(), json!("parcels.geojson"));
        example.insert("output_csv_file".to_string(), json!("parcels_table.csv"));
        example.insert("headers".to_string(), json!(true));

        ToolManifest {
            id: "export_table_to_csv".to_string(),
            display_name: "ExportTableToCsv".to_string(),
            summary: "Exports a vector attribute table to a CSV file.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "output_csv_file".to_string(), description: "Output CSV file path.".to_string(), required: true },
                ToolParamDescriptor { name: "headers".to_string(), description: "Include header row in output. Defaults to true.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "export_csv".to_string(),
                description: "Export attribute table to CSV.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "csv".to_string(), "attributes".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_string(args, "output_csv_file")?
            .ok_or_else(|| ToolError::Validation("parameter 'output_csv_file' is required".to_string()))?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, _ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let mut output_csv = parse_optional_string(args, "output_csv_file")?
            .ok_or_else(|| ToolError::Validation("parameter 'output_csv_file' is required".to_string()))?
            .to_string();
        if !output_csv.to_ascii_lowercase().ends_with(".csv") {
            output_csv.push_str(".csv");
        }
        let output_path = PathBuf::from(output_csv);
        ensure_parent_dir(&output_path)?;
        let headers = args.get("headers").and_then(|v| v.as_bool()).unwrap_or(true);

        let input = read_vector_layer(&input_path, "input")?;
        let file = File::create(&output_path)
            .map_err(|e| ToolError::Execution(format!("failed creating csv output: {e}")))?;
        let mut writer = BufWriter::new(file);

        if headers {
            let line = input
                .schema
                .fields()
                .iter()
                .map(|f| format!("\"{}\"", f.name.replace('"', "\"\"")))
                .collect::<Vec<_>>()
                .join(",");
            writer
                .write_all(format!("{}\n", line).as_bytes())
                .map_err(|e| ToolError::Execution(format!("failed writing csv header: {e}")))?;
        }

        let rows: Vec<String> = input
            .features
            .par_iter()
            .map(|feature| {
                input
                    .schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        let v = feature.attributes.get(i).unwrap_or(&FieldValue::Null);
                        field_value_to_csv(v)
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();

        for row in rows {
            writer
                .write_all(format!("{}\n", row).as_bytes())
                .map_err(|e| ToolError::Execution(format!("failed writing csv row: {e}")))?;
        }

        let mut outputs = BTreeMap::new();
        outputs.insert("path".to_string(), json!(output_path.to_string_lossy().to_string()));
        Ok(ToolRunResult { outputs })
    }
}

impl Tool for JoinTablesTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "join_tables",
            display_name: "JoinTables",
            summary: "Joins attributes from a foreign vector table to a primary vector table using key fields.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "primary_vector", description: "Primary vector path to receive joined fields.", required: true },
                ToolParamSpec { name: "primary_key_field", description: "Primary key field in primary vector.", required: true },
                ToolParamSpec { name: "foreign_vector", description: "Foreign vector path containing source fields.", required: true },
                ToolParamSpec { name: "foreign_key_field", description: "Foreign key field in foreign vector.", required: true },
                ToolParamSpec { name: "import_field", description: "Optional single field to import; defaults to all non-key, non-FID fields.", required: false },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("primary_vector".to_string(), json!("countries.gpkg"));
        defaults.insert("primary_key_field".to_string(), json!("COUNTRY"));
        defaults.insert("foreign_vector".to_string(), json!("country_stats.gpkg"));
        defaults.insert("foreign_key_field".to_string(), json!("COUNTRY"));

        let mut example = ToolArgs::new();
        example.insert("primary_vector".to_string(), json!("countries.gpkg"));
        example.insert("primary_key_field".to_string(), json!("COUNTRY"));
        example.insert("foreign_vector".to_string(), json!("country_stats.gpkg"));
        example.insert("foreign_key_field".to_string(), json!("COUNTRY"));
        example.insert("import_field".to_string(), json!("POPULATION"));
        example.insert("output".to_string(), json!("countries_joined.gpkg"));

        ToolManifest {
            id: "join_tables".to_string(),
            display_name: "JoinTables".to_string(),
            summary: "Joins attributes from a foreign vector table to a primary vector table using key fields.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "primary_vector".to_string(), description: "Primary vector path to receive joined fields.".to_string(), required: true },
                ToolParamDescriptor { name: "primary_key_field".to_string(), description: "Primary key field in primary vector.".to_string(), required: true },
                ToolParamDescriptor { name: "foreign_vector".to_string(), description: "Foreign vector path containing source fields.".to_string(), required: true },
                ToolParamDescriptor { name: "foreign_key_field".to_string(), description: "Foreign key field in foreign vector.".to_string(), required: true },
                ToolParamDescriptor { name: "import_field".to_string(), description: "Optional single field to import; defaults to all non-key, non-FID fields.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. Defaults to a derived GeoJSON path beside primary input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "join_pop".to_string(),
                description: "Join one field by country key.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "table".to_string(), "join".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "primary_vector")?;
        let _ = parse_vector_path_arg(args, "foreign_vector")?;
        let _ = parse_optional_string(args, "primary_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'primary_key_field' is required".to_string()))?;
        let _ = parse_optional_string(args, "foreign_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_key_field' is required".to_string()))?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let primary_path = parse_vector_path_arg(args, "primary_vector")?;
        let foreign_path = parse_vector_path_arg(args, "foreign_vector")?;
        let primary_key = parse_optional_string(args, "primary_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'primary_key_field' is required".to_string()))?;
        let foreign_key = parse_optional_string(args, "foreign_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_key_field' is required".to_string()))?;
        let import_field = parse_optional_string(args, "import_field")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running join_tables");
        let primary = read_vector_layer(&primary_path, "primary_vector")?;
        let foreign = read_vector_layer(&foreign_path, "foreign_vector")?;

        let primary_key_idx = primary.schema.field_index(primary_key).ok_or_else(|| {
            ToolError::Validation(format!("primary key field '{}' not found", primary_key))
        })?;
        let foreign_key_idx = foreign.schema.field_index(foreign_key).ok_or_else(|| {
            ToolError::Validation(format!("foreign key field '{}' not found", foreign_key))
        })?;

        let fields_to_append: Vec<FieldDef> = if let Some(import_name) = import_field {
            vec![foreign
                .schema
                .field(import_name)
                .ok_or_else(|| ToolError::Validation(format!("import field '{}' not found", import_name)))?
                .clone()]
        } else {
            foreign
                .schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(i, f)| *i != foreign_key_idx && f.name.to_ascii_lowercase() != "fid")
                .map(|(_, f)| f.clone())
                .collect()
        };

        let mut map: HashMap<String, Vec<FieldValue>> = HashMap::new();
        for feat in &foreign.features {
            let key = feat
                .attributes
                .get(foreign_key_idx)
                .cloned()
                .unwrap_or(FieldValue::Null)
                .to_string();
            let vals = fields_to_append
                .iter()
                .map(|f| {
                    let idx = foreign.schema.field_index(&f.name).unwrap_or(usize::MAX);
                    if idx == usize::MAX {
                        FieldValue::Null
                    } else {
                        feat.attributes.get(idx).cloned().unwrap_or(FieldValue::Null)
                    }
                })
                .collect::<Vec<_>>();
            map.insert(key, vals);
        }

        let mut output = Layer::new(primary.name.clone());
        output.geom_type = primary.geom_type;
        apply_input_crs_to_layer(&primary, &mut output);
        for f in primary.schema.fields() {
            output.add_field(f.clone());
        }
        for f in &fields_to_append {
            output.add_field(f.clone());
        }

        for feature in &primary.features {
            let mut attrs = clone_feature_attrs(&primary, feature);
            let key = feature
                .attributes
                .get(primary_key_idx)
                .cloned()
                .unwrap_or(FieldValue::Null)
                .to_string();
            if let Some(extra_vals) = map.get(&key) {
                for (field_def, value) in fields_to_append.iter().zip(extra_vals.iter()) {
                    attrs.push((field_def.name.as_str(), value.clone()));
                }
            } else {
                for field_def in &fields_to_append {
                    attrs.push((field_def.name.as_str(), FieldValue::Null));
                }
            }

            output
                .add_feature(feature.geometry.clone(), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding joined feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for MergeTableWithCsvTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "merge_table_with_csv",
            display_name: "MergeTableWithCsv",
            summary: "Merges attributes from a CSV table into a vector attribute table by key fields.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "primary_vector", description: "Primary vector path to receive merged fields.", required: true },
                ToolParamSpec { name: "primary_key_field", description: "Primary key field in primary vector.", required: true },
                ToolParamSpec { name: "foreign_csv_filename", description: "CSV file containing foreign table.", required: true },
                ToolParamSpec { name: "foreign_key_field", description: "Foreign key field name in CSV header.", required: true },
                ToolParamSpec { name: "import_field", description: "Optional single CSV field to import; defaults to all non-key fields.", required: false },
                ToolParamSpec { name: "output", description: "Output vector path.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("primary_vector".to_string(), json!("countries.gpkg"));
        defaults.insert("primary_key_field".to_string(), json!("COUNTRY"));
        defaults.insert("foreign_csv_filename".to_string(), json!("country_stats.csv"));
        defaults.insert("foreign_key_field".to_string(), json!("COUNTRY"));

        let mut example = ToolArgs::new();
        example.insert("primary_vector".to_string(), json!("countries.gpkg"));
        example.insert("primary_key_field".to_string(), json!("COUNTRY"));
        example.insert("foreign_csv_filename".to_string(), json!("country_stats.csv"));
        example.insert("foreign_key_field".to_string(), json!("COUNTRY"));
        example.insert("import_field".to_string(), json!("GDP"));
        example.insert("output".to_string(), json!("countries_merged.gpkg"));

        ToolManifest {
            id: "merge_table_with_csv".to_string(),
            display_name: "MergeTableWithCsv".to_string(),
            summary: "Merges attributes from a CSV table into a vector attribute table by key fields.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "primary_vector".to_string(), description: "Primary vector path to receive merged fields.".to_string(), required: true },
                ToolParamDescriptor { name: "primary_key_field".to_string(), description: "Primary key field in primary vector.".to_string(), required: true },
                ToolParamDescriptor { name: "foreign_csv_filename".to_string(), description: "CSV file containing foreign table.".to_string(), required: true },
                ToolParamDescriptor { name: "foreign_key_field".to_string(), description: "Foreign key field name in CSV header.".to_string(), required: true },
                ToolParamDescriptor { name: "import_field".to_string(), description: "Optional single CSV field to import; defaults to all non-key fields.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Output vector path. Defaults to a derived GeoJSON path beside primary input.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "merge_csv_field".to_string(),
                description: "Merge one CSV field into vector table by key.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "table".to_string(), "csv".to_string(), "join".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "primary_vector")?;
        let _ = parse_optional_string(args, "primary_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'primary_key_field' is required".to_string()))?;
        let _ = parse_optional_string(args, "foreign_csv_filename")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_csv_filename' is required".to_string()))?;
        let _ = parse_optional_string(args, "foreign_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_key_field' is required".to_string()))?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let primary_path = parse_vector_path_arg(args, "primary_vector")?;
        let primary_key = parse_optional_string(args, "primary_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'primary_key_field' is required".to_string()))?;
        let csv_path = parse_optional_string(args, "foreign_csv_filename")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_csv_filename' is required".to_string()))?;
        let foreign_key = parse_optional_string(args, "foreign_key_field")?
            .ok_or_else(|| ToolError::Validation("parameter 'foreign_key_field' is required".to_string()))?;
        let import_field = parse_optional_string(args, "import_field")?;
        let output_path = parse_optional_output_path(args, "output")?
            .unwrap_or_else(|| PathBuf::from(IMPLICIT_MEMORY_VECTOR_OUTPUT_PATH));

        ctx.progress.info("running merge_table_with_csv");
        let primary = read_vector_layer(&primary_path, "primary_vector")?;
        let primary_key_idx = primary.schema.field_index(primary_key).ok_or_else(|| {
            ToolError::Validation(format!("primary key field '{}' not found", primary_key))
        })?;

        let (headers, rows) = parse_csv_table(csv_path)?;
        let foreign_key_idx = headers
            .iter()
            .position(|h| h == foreign_key)
            .ok_or_else(|| ToolError::Validation(format!("foreign key field '{}' not found in csv", foreign_key)))?;

        let append_indices: Vec<usize> = if let Some(import_name) = import_field {
            vec![headers
                .iter()
                .position(|h| h == import_name)
                .ok_or_else(|| ToolError::Validation(format!("import field '{}' not found in csv", import_name)))?]
        } else {
            headers
                .iter()
                .enumerate()
                .filter(|(i, h)| *i != foreign_key_idx && h.to_ascii_lowercase() != "fid")
                .map(|(i, _)| i)
                .collect()
        };

        let mut append_types: Vec<FieldType> = Vec::new();
        for idx in &append_indices {
            let samples = rows.iter().map(|r| r[*idx].clone()).collect::<Vec<_>>();
            append_types.push(infer_field_type(&samples));
        }

        let mut map: HashMap<String, Vec<FieldValue>> = HashMap::new();
        for row in &rows {
            let key = row[foreign_key_idx].trim().to_string();
            let vals = append_indices
                .iter()
                .zip(append_types.iter())
                .map(|(i, ty)| parse_typed_value(&row[*i], *ty))
                .collect::<Vec<_>>();
            map.insert(key, vals);
        }

        let mut output = Layer::new(primary.name.clone());
        output.geom_type = primary.geom_type;
        apply_input_crs_to_layer(&primary, &mut output);
        for f in primary.schema.fields() {
            output.add_field(f.clone());
        }
        for (i, idx) in append_indices.iter().enumerate() {
            output.add_field(FieldDef::new(headers[*idx].clone(), append_types[i]));
        }

        for feature in &primary.features {
            let mut attrs = clone_feature_attrs(&primary, feature);
            let key = feature
                .attributes
                .get(primary_key_idx)
                .cloned()
                .unwrap_or(FieldValue::Null)
                .to_string();
            if let Some(extra_vals) = map.get(&key) {
                for (i, idx) in append_indices.iter().enumerate() {
                    attrs.push((headers[*idx].as_str(), extra_vals[i].clone()));
                }
            } else {
                for idx in &append_indices {
                    attrs.push((headers[*idx].as_str(), FieldValue::Null));
                }
            }
            output
                .add_feature(feature.geometry.clone(), &attrs)
                .map_err(|e| ToolError::Execution(format!("failed adding merged feature: {e}")))?;
        }

        write_vector_output(&output, &output_path)
    }
}

impl Tool for VectorPolygonsToRasterTool {
    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            id: "vector_polygons_to_raster",
            display_name: "VectorPolygonsToRaster",
            summary: "Rasterizes polygon vectors to a grid, supporting attribute-driven burn values.",
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamSpec { name: "input", description: "Input polygon vector path.", required: true },
                ToolParamSpec { name: "field", description: "Optional numeric field name for burn values (defaults to FID).", required: false },
                ToolParamSpec { name: "zero_background", description: "When true, initializes output background to 0 instead of nodata.", required: false },
                ToolParamSpec { name: "cell_size", description: "Output cell size when 'base' is not supplied.", required: false },
                ToolParamSpec { name: "base", description: "Optional base raster path defining output grid and extent.", required: false },
                ToolParamSpec { name: "output", description: "Optional output raster path. If omitted, output remains in memory.", required: false },
            ],
        }
    }

    fn manifest(&self) -> ToolManifest {
        let mut defaults = ToolArgs::new();
        defaults.insert("input".to_string(), json!("polygons.gpkg"));
        defaults.insert("field".to_string(), json!("FID"));
        defaults.insert("cell_size".to_string(), json!(10.0));

        let mut example = ToolArgs::new();
        example.insert("input".to_string(), json!("landcover_polys.gpkg"));
        example.insert("field".to_string(), json!("CLASS_ID"));
        example.insert("base".to_string(), json!("base.tif"));
        example.insert("output".to_string(), json!("landcover_raster.tif"));

        ToolManifest {
            id: "vector_polygons_to_raster".to_string(),
            display_name: "VectorPolygonsToRaster".to_string(),
            summary: "Rasterizes polygon vectors to a grid, supporting attribute-driven burn values.".to_string(),
            category: ToolCategory::Conversion,
            license_tier: LicenseTier::Open,
            params: vec![
                ToolParamDescriptor { name: "input".to_string(), description: "Input polygon vector path.".to_string(), required: true },
                ToolParamDescriptor { name: "field".to_string(), description: "Optional numeric field name for burn values (defaults to FID).".to_string(), required: false },
                ToolParamDescriptor { name: "zero_background".to_string(), description: "When true, initializes output background to 0 instead of nodata.".to_string(), required: false },
                ToolParamDescriptor { name: "cell_size".to_string(), description: "Output cell size when 'base' is not supplied.".to_string(), required: false },
                ToolParamDescriptor { name: "base".to_string(), description: "Optional base raster path defining output grid and extent.".to_string(), required: false },
                ToolParamDescriptor { name: "output".to_string(), description: "Optional output raster path. If omitted, output remains in memory.".to_string(), required: false },
            ],
            defaults,
            examples: vec![ToolExample {
                name: "polygons_to_grid".to_string(),
                description: "Rasterize polygons to a base grid.".to_string(),
                args: example,
            }],
            tags: vec!["data-tools".to_string(), "vector".to_string(), "raster".to_string(), "polygons".to_string()],
            stability: ToolStability::Stable,
        }
    }

    fn validate(&self, args: &ToolArgs) -> Result<(), ToolError> {
        let _ = parse_vector_path_arg(args, "input")?;
        let _ = parse_optional_string(args, "field")?;
        let _ = parse_optional_f64(args, "cell_size")?;
        let _ = parse_optional_string(args, "base")?;
        let _ = parse_optional_output_path(args, "output")?;
        Ok(())
    }

    fn run(&self, args: &ToolArgs, ctx: &ToolContext) -> Result<ToolRunResult, ToolError> {
        let input_path = parse_vector_path_arg(args, "input")?;
        let output_path = parse_optional_output_path(args, "output")?;
        let field_arg = parse_optional_string(args, "field")?;
        let zero_background = args.get("zero_background").and_then(|v| v.as_bool()).unwrap_or(false);
        let cell_size = parse_optional_f64(args, "cell_size")?.unwrap_or(0.0);
        let base_path = parse_optional_string(args, "base")?;

        if base_path.is_none() && cell_size <= 0.0 {
            return Err(ToolError::Validation(
                "either 'cell_size' (> 0) or 'base' must be provided".to_string(),
            ));
        }

        ctx.progress.info("running vector_polygons_to_raster");
        let input = read_vector_layer(&input_path, "input")?;
        let gt = input.geom_type.unwrap_or(GeometryType::Polygon);
        if gt != GeometryType::Polygon && gt != GeometryType::MultiPolygon {
            return Err(ToolError::Validation(
                "input vector must contain polygon or multipolygon geometries".to_string(),
            ));
        }

        let nodata = -32768.0;
        let background = if zero_background { 0.0 } else { nodata };
        let burn_source = resolve_burn_field(&input, field_arg)?;
        let data_type = if matches!(burn_source, BurnSource::Fid) {
            DataType::I32
        } else {
            DataType::F32
        };

        let mut output = if let Some(base) = base_path {
            let base_raster = read_raster(base, "base")?;
            Raster::new(RasterConfig {
                cols: base_raster.cols,
                rows: base_raster.rows,
                bands: 1,
                x_min: base_raster.x_min,
                y_min: base_raster.y_min,
                cell_size: base_raster.cell_size_x,
                cell_size_y: Some(base_raster.cell_size_y),
                nodata,
                data_type,
                crs: base_raster.crs.clone(),
                metadata: base_raster.metadata.clone(),
            })
        } else {
            let mut input_for_bbox = input.clone();
            let bbox = input_for_bbox
                .bbox()
                .ok_or_else(|| ToolError::Validation("input vector has no geometry extent".to_string()))?;
            let cols = ((bbox.max_x - bbox.min_x) / cell_size).ceil().max(1.0) as usize;
            let rows = ((bbox.max_y - bbox.min_y) / cell_size).ceil().max(1.0) as usize;
            Raster::new(RasterConfig {
                cols,
                rows,
                bands: 1,
                x_min: bbox.min_x,
                y_min: bbox.min_y,
                cell_size,
                cell_size_y: Some(cell_size),
                nodata,
                data_type,
                crs: vector_to_raster_crs(&input),
                metadata: Vec::new(),
            })
        };

        if background != nodata {
            output.fill(background);
        }

        let total = input.features.len().max(1) as f64;
        let coalescer = PercentCoalescer::new(1, 99);
        let mut skipped_no_value = 0usize;
        let mut skipped_outside = 0usize;
        for (feat_idx, feature) in input.features.iter().enumerate() {
            let Some(geometry) = &feature.geometry else {
                continue;
            };
            let burn = match burn_source {
                BurnSource::Fid => feat_idx as f64 + 1.0,
                BurnSource::Field { index, .. } => {
                    match feature.attributes.get(index).and_then(field_value_as_f64) {
                        Some(v) => v,
                        None => {
                            skipped_no_value += 1;
                            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total);
                            continue;
                        }
                    }
                }
            };

            let polygons: Vec<(Ring, Vec<Ring>)> = match geometry {
                Geometry::Polygon { exterior, interiors } => vec![(exterior.clone(), interiors.clone())],
                Geometry::MultiPolygon(polys) => polys.clone(),
                _ => Vec::new(),
            };

            let mut overlaps_grid = false;
            let mut has_rings = false;
            for (exterior, holes) in polygons {
                if exterior.0.is_empty() {
                    continue;
                }
                has_rings = true;
                let min_x = exterior.0.iter().map(|c| c.x).fold(f64::INFINITY, f64::min);
                let max_x = exterior.0.iter().map(|c| c.x).fold(f64::NEG_INFINITY, f64::max);
                let min_y = exterior.0.iter().map(|c| c.y).fold(f64::INFINITY, f64::min);
                let max_y = exterior.0.iter().map(|c| c.y).fold(f64::NEG_INFINITY, f64::max);

                if max_x < output.x_min
                    || min_x > output.x_max()
                    || max_y < output.y_min
                    || min_y > output.y_max()
                {
                    continue;
                }
                overlaps_grid = true;

                let c0 = (((min_x - output.x_min) / output.cell_size_x).floor() as isize)
                    .clamp(0, output.cols as isize - 1);
                let c1 = (((max_x - output.x_min) / output.cell_size_x).floor() as isize)
                    .clamp(0, output.cols as isize - 1);
                let r0 = (((output.y_max() - max_y) / output.cell_size_y).floor() as isize)
                    .clamp(0, output.rows as isize - 1);
                let r1 = (((output.y_max() - min_y) / output.cell_size_y).floor() as isize)
                    .clamp(0, output.rows as isize - 1);

                let ext = exterior.0.iter().map(|c| (c.x, c.y)).collect::<Vec<_>>();
                let hole_rings = holes
                    .iter()
                    .map(|h| h.0.iter().map(|c| (c.x, c.y)).collect::<Vec<_>>())
                    .collect::<Vec<_>>();

                for row in r0..=r1 {
                    let y = output.row_center_y(row);
                    for col in c0..=c1 {
                        let x = output.col_center_x(col);
                        if !point_in_ring((x, y), &ext) {
                            continue;
                        }
                        let mut in_hole = false;
                        for h in &hole_rings {
                            if point_in_ring((x, y), h) {
                                in_hole = true;
                                break;
                            }
                        }
                        if !in_hole {
                            output
                                .set(0, row, col, burn)
                                .map_err(|e| ToolError::Execution(format!("failed raster write: {e}")))?;
                        }
                    }
                }
            }
            if has_rings && !overlaps_grid {
                skipped_outside += 1;
            }

            coalescer.emit_unit_fraction(ctx.progress, (feat_idx + 1) as f64 / total);
        }

        if skipped_no_value > 0 {
            if let BurnSource::Field { name, .. } = burn_source {
                ctx.progress.info(&format!(
                    "vector_polygons_to_raster: skipped {skipped_no_value} feature(s) with null or non-numeric '{name}' values"
                ));
            }
        }
        if skipped_outside > 0 {
            ctx.progress.info(&format!(
                "vector_polygons_to_raster: skipped {skipped_outside} feature(s) outside the raster grid"
            ));
        }

        write_raster_output(output, output_path, ctx)
    }
}

/// Which end of which part of a line geometry an endpoint lives at.
/// `part` is 0 for a plain `LineString`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LineEndpointSlot {
    part: usize,
    at_end: bool,
}

/// Every line endpoint of a geometry with its slot, in part order.
/// Non-line geometry (and degenerate parts with fewer than 2 vertices)
/// contribute nothing.
fn line_endpoint_slots(geometry: &Geometry) -> Vec<(LineEndpointSlot, Coord)> {
    match geometry {
        Geometry::LineString(coords) if coords.len() >= 2 => vec![
            (LineEndpointSlot { part: 0, at_end: false }, coords[0].clone()),
            (LineEndpointSlot { part: 0, at_end: true }, coords[coords.len() - 1].clone()),
        ],
        Geometry::MultiLineString(parts) => parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.len() >= 2)
            .flat_map(|(idx, part)| {
                vec![
                    (LineEndpointSlot { part: idx, at_end: false }, part[0].clone()),
                    (LineEndpointSlot { part: idx, at_end: true }, part[part.len() - 1].clone()),
                ]
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Move one line endpoint of `geometry` to `coord`.
fn set_line_endpoint(geometry: &mut Geometry, slot: LineEndpointSlot, coord: Coord) {
    match geometry {
        Geometry::LineString(coords) => {
            if let Some(target) = if slot.at_end { coords.last_mut() } else { coords.first_mut() } {
                *target = coord;
            }
        }
        Geometry::MultiLineString(parts) => {
            if let Some(part) = parts.get_mut(slot.part) {
                if let Some(target) = if slot.at_end { part.last_mut() } else { part.first_mut() } {
                    *target = coord;
                }
            }
        }
        _ => {}
    }
}

/// Endpoints closer than this are considered already connected; snapping
/// them would be a no-op (and validate treats them as connected too).
const ENDPOINT_COINCIDENT: f64 = 1e-9;

/// Fixer for `line_endpoints_must_snap_within_tolerance`: snap line endpoints
/// onto endpoints of *other* features within `(1e-9, tolerance]`.
///
/// Features are processed in order and each snaps onto the already-settled
/// endpoints of earlier features, so a mutually-close endpoint pair converges
/// onto the earlier feature's coordinate instead of the two swapping past
/// each other. A line whose own two endpoints are within tolerance (a nearly
/// closed ring) still closes onto their midpoint — the pre-existing
/// `snap_line_endpoints` behavior — when neither end snapped to another
/// feature.
///
/// The previous implementation only ever performed that self-closure, so
/// cross-feature near-misses (the case the validate rule actually reports)
/// were never fixed (issue #8).
fn autofix_snap_endpoints(
    input: &mut Layer,
    tolerance: f64,
    changes: &mut Vec<AppliedFix>,
    change_counter: &mut u32,
) {
    let mut anchors: Vec<(u64, Coord)> = Vec::new();
    let mut anchor_tree: KdTree<f64, usize, [f64; 2]> = KdTree::new(2);

    for idx in 0..input.features.len() {
        let fid = input.features[idx].fid;
        let Some(original) = input.features[idx].geometry.clone() else {
            continue;
        };
        let slots = line_endpoint_slots(&original);
        if slots.is_empty() {
            continue;
        }

        let mut updated = original.clone();
        let mut details = Vec::<String>::new();
        let mut snapped = std::collections::HashSet::<LineEndpointSlot>::new();

        for (slot, coord) in &slots {
            let candidates = anchor_tree
                .within(&[coord.x, coord.y], tolerance * tolerance, &squared_euclidean)
                .unwrap_or_default();
            // `within` returns candidates sorted by ascending distance.
            for (sq_dist, anchor_idx) in candidates {
                let (anchor_fid, anchor_coord) = &anchors[*anchor_idx];
                if *anchor_fid == fid {
                    continue;
                }
                if sq_dist.sqrt() <= ENDPOINT_COINCIDENT {
                    // Already connected to another feature; nothing to fix.
                    break;
                }
                details.push(format!(
                    "snapped endpoint ({}, {}) to ({}, {})",
                    coord.x, coord.y, anchor_coord.x, anchor_coord.y
                ));
                set_line_endpoint(&mut updated, *slot, anchor_coord.clone());
                snapped.insert(*slot);
                break;
            }
        }

        // Self-closure of nearly-closed parts, only where cross-feature
        // snapping left both ends of the part untouched.
        let mut close_part = |part_idx: usize, coords: &mut Vec<Coord>| {
            let start = LineEndpointSlot { part: part_idx, at_end: false };
            let end = LineEndpointSlot { part: part_idx, at_end: true };
            if snapped.contains(&start) || snapped.contains(&end) || coords.len() < 2 {
                return;
            }
            let closed = snap_line_endpoints(coords, tolerance);
            if closed != *coords {
                details.push("closed nearly-closed line onto its endpoint midpoint".to_string());
                *coords = closed;
            }
        };
        match &mut updated {
            Geometry::LineString(coords) => close_part(0, coords),
            Geometry::MultiLineString(parts) => {
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    close_part(part_idx, part);
                }
            }
            _ => {}
        }

        if !details.is_empty() {
            let pre_hash = hash_string(&geom_to_hash_string(Some(&original)));
            let post_hash = hash_string(&geom_to_hash_string(Some(&updated)));
            for detail in details {
                changes.push(AppliedFix {
                    change_id: format!("fix_{}", change_counter),
                    rule_id: "line_endpoints_must_snap_within_tolerance".to_string(),
                    action_type: "snap_endpoints".to_string(),
                    target_fid: fid as i64,
                    pre_state_hash: pre_hash.clone(),
                    post_state_hash: post_hash.clone(),
                    detail,
                });
                *change_counter += 1;
            }
            input.features[idx].geometry = Some(updated.clone());
        }

        // Register this feature's (possibly moved) endpoints as anchors for
        // the features that follow.
        for (_, coord) in line_endpoint_slots(&updated) {
            anchors.push((fid, coord.clone()));
            let _ = anchor_tree.add([coord.x, coord.y], anchors.len() - 1);
        }
    }
}

/// Fixer for `line_must_not_have_dangles`: a dangling endpoint (no endpoint
/// of a different feature exactly coincident) is repaired by snapping to the
/// nearest other-feature endpoint within tolerance, else by projecting onto
/// the nearest point of another feature's line within tolerance.
///
/// Two kinds of dangle are deliberately left alone: free ends with nothing
/// within tolerance (unfixable without inventing geometry), and T-junction
/// ends that already touch another line mid-segment — connecting those would
/// require splitting the touched line, which is not a safe automatic fix.
/// Both keep being reported by `topology_rule_validate`. This rule previously
/// had no fixer at all despite being advertised in the change report
/// (issue #8).
fn autofix_dangles(
    input: &mut Layer,
    tolerance: f64,
    changes: &mut Vec<AppliedFix>,
    change_counter: &mut u32,
) {
    let endpoints: Vec<(u64, Coord)> = input
        .features
        .iter()
        .filter_map(|feature| {
            feature
                .geometry
                .as_ref()
                .map(|geometry| (feature.fid, line_endpoint_slots(geometry)))
        })
        .flat_map(|(fid, slots)| slots.into_iter().map(move |(_, coord)| (fid, coord)))
        .collect();
    if endpoints.is_empty() {
        return;
    }
    let mut endpoint_tree: KdTree<f64, usize, [f64; 2]> = KdTree::new(2);
    for (idx, (_, coord)) in endpoints.iter().enumerate() {
        let _ = endpoint_tree.add([coord.x, coord.y], idx);
    }
    let lines: Vec<(u64, Geometry)> = input
        .features
        .iter()
        .filter_map(|feature| {
            let geometry = feature.geometry.as_ref()?;
            matches!(geometry, Geometry::LineString(_) | Geometry::MultiLineString(_))
                .then(|| (feature.fid, geometry.clone()))
        })
        .collect();

    for idx in 0..input.features.len() {
        let fid = input.features[idx].fid;
        let Some(original) = input.features[idx].geometry.clone() else {
            continue;
        };
        let slots = line_endpoint_slots(&original);
        if slots.is_empty() {
            continue;
        }

        let mut updated = original.clone();
        let mut fixes = Vec::<(String, String)>::new();

        for (slot, coord) in &slots {
            let candidates = endpoint_tree
                .within(&[coord.x, coord.y], tolerance * tolerance, &squared_euclidean)
                .unwrap_or_default();
            let connected = candidates.iter().any(|(sq_dist, endpoint_idx)| {
                endpoints[**endpoint_idx].0 != fid && sq_dist.sqrt() <= ENDPOINT_COINCIDENT
            });
            if connected {
                continue;
            }
            // Nearest other-feature endpoint within tolerance wins...
            let nearest_endpoint = candidates.iter().find_map(|(sq_dist, endpoint_idx)| {
                let (candidate_fid, candidate_coord) = &endpoints[**endpoint_idx];
                (*candidate_fid != fid && sq_dist.sqrt() > ENDPOINT_COINCIDENT)
                    .then(|| candidate_coord.clone())
            });
            if let Some(target) = nearest_endpoint {
                fixes.push((
                    "snap_to_endpoint".to_string(),
                    format!(
                        "snapped dangling endpoint ({}, {}) to endpoint ({}, {})",
                        coord.x, coord.y, target.x, target.y
                    ),
                ));
                set_line_endpoint(&mut updated, *slot, target);
                continue;
            }
            // ...otherwise project onto the nearest other line within tolerance.
            if let Some(target) = find_nearest_point_on_lines(coord, &lines, tolerance, Some(fid)) {
                if coord_dist(
                    TopoCoord::xy(coord.x, coord.y),
                    TopoCoord::xy(target.x, target.y),
                ) > ENDPOINT_COINCIDENT
                {
                    fixes.push((
                        "snap_endpoint_to_line".to_string(),
                        format!(
                            "projected dangling endpoint ({}, {}) onto line at ({}, {})",
                            coord.x, coord.y, target.x, target.y
                        ),
                    ));
                    set_line_endpoint(&mut updated, *slot, target);
                }
            }
        }

        if !fixes.is_empty() {
            let pre_hash = hash_string(&geom_to_hash_string(Some(&original)));
            let post_hash = hash_string(&geom_to_hash_string(Some(&updated)));
            for (action_type, detail) in fixes {
                changes.push(AppliedFix {
                    change_id: format!("fix_{}", change_counter),
                    rule_id: "line_must_not_have_dangles".to_string(),
                    action_type,
                    target_fid: fid as i64,
                    pre_state_hash: pre_hash.clone(),
                    post_state_hash: post_hash.clone(),
                    detail,
                });
                *change_counter += 1;
            }
            input.features[idx].geometry = Some(updated);
        }
    }
}

#[cfg(test)]
mod topology_autofix_tests {
    use super::*;
    use wbvector::Feature;

    fn c(x: f64, y: f64) -> Coord {
        Coord::xy(x, y)
    }

    fn line_layer(lines: Vec<Vec<Coord>>) -> Layer {
        let mut layer = Layer::new("test");
        for (idx, coords) in lines.into_iter().enumerate() {
            let mut feature = Feature::new();
            feature.fid = idx as u64;
            feature.geometry = Some(Geometry::LineString(coords));
            layer.features.push(feature);
        }
        layer
    }

    fn line_coords(layer: &Layer, idx: usize) -> &[Coord] {
        match layer.features[idx].geometry.as_ref().unwrap() {
            Geometry::LineString(coords) => coords,
            other => panic!("expected LineString, got {other:?}"),
        }
    }

    #[test]
    fn snap_endpoints_joins_cross_feature_near_miss() {
        // Issue #8: the near-miss end of the second line must land exactly on
        // the first line's endpoint; the earlier feature's geometry wins.
        let mut layer = line_layer(vec![
            vec![c(12.0, 10.0), c(15.0, 10.0), c(15.0, 14.0)],
            vec![c(10.0, 10.0), c(12.0, 10.0001)],
        ]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_snap_endpoints(&mut layer, 0.001, &mut changes, &mut counter);
        assert_eq!(changes.len(), 1, "changes: {:?}", changes.iter().map(|f| &f.detail).collect::<Vec<_>>());
        assert_eq!(changes[0].rule_id, "line_endpoints_must_snap_within_tolerance");
        assert_eq!(line_coords(&layer, 0)[0], c(12.0, 10.0), "earlier feature must not move");
        assert_eq!(line_coords(&layer, 1)[1], c(12.0, 10.0), "near-miss end must snap exactly");
    }

    #[test]
    fn snap_endpoints_ignores_connected_and_far_endpoints() {
        // Exactly-connected pair plus a far-away line: nothing to do.
        let mut layer = line_layer(vec![
            vec![c(0.0, 0.0), c(5.0, 0.0)],
            vec![c(5.0, 0.0), c(5.0, 5.0)],
            vec![c(100.0, 100.0), c(110.0, 100.0)],
        ]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_snap_endpoints(&mut layer, 0.01, &mut changes, &mut counter);
        assert!(changes.is_empty(), "changes: {:?}", changes.iter().map(|f| &f.detail).collect::<Vec<_>>());
    }

    #[test]
    fn snap_endpoints_still_closes_nearly_closed_rings() {
        // The pre-existing self-closure behavior must survive the rework.
        let mut layer = line_layer(vec![vec![
            c(0.0, 0.0),
            c(4.0, 0.0),
            c(4.0, 4.0),
            c(0.0, 4.0),
            c(0.0, 0.004),
        ]]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_snap_endpoints(&mut layer, 0.01, &mut changes, &mut counter);
        assert_eq!(changes.len(), 1);
        let coords = line_coords(&layer, 0);
        assert_eq!(coords[0], coords[coords.len() - 1], "ring must be closed");
    }

    #[test]
    fn dangles_project_spur_end_onto_line() {
        // Issue #8's short-spur case: the free end near line 0 projects onto
        // it; the far network ends have nothing in tolerance and stay put.
        let mut layer = line_layer(vec![
            vec![c(0.0, 0.0), c(5.0, 0.0)],
            vec![c(5.0, 0.0), c(5.0, 5.0)],
            vec![c(2.0, 0.0), c(2.003, 0.003)],
        ]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_dangles(&mut layer, 0.01, &mut changes, &mut counter);
        let details: Vec<_> = changes.iter().map(|f| f.detail.clone()).collect();
        assert!(
            changes.iter().any(|f| f.action_type == "snap_endpoint_to_line" && f.target_fid == 2),
            "expected spur projection, got {details:?}"
        );
        // The spur's near end (2.003, 0.003) must now lie on y = 0.
        let spur = line_coords(&layer, 2);
        assert!(spur[1].y.abs() < 1e-12, "spur end not projected: {:?}", spur[1]);
        // Free ends far from anything must not move or invent geometry.
        assert_eq!(line_coords(&layer, 0)[0], c(0.0, 0.0));
        assert_eq!(line_coords(&layer, 1)[1], c(5.0, 5.0));
    }

    #[test]
    fn dangles_prefer_endpoint_snap_over_projection() {
        let mut layer = line_layer(vec![
            vec![c(0.0, 0.0), c(5.0, 0.0)],
            vec![c(5.002, 0.002), c(9.0, 3.0)],
        ]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_dangles(&mut layer, 0.01, &mut changes, &mut counter);
        assert!(
            changes.iter().any(|f| f.action_type == "snap_to_endpoint" && f.target_fid == 1),
            "details: {:?}",
            changes.iter().map(|f| &f.detail).collect::<Vec<_>>()
        );
        assert_eq!(line_coords(&layer, 1)[0], c(5.0, 0.0));
    }

    #[test]
    fn dangles_leave_t_junctions_alone() {
        // An endpoint resting mid-segment on another line is a dangle by the
        // endpoint-connectivity definition, but moving it cannot connect it —
        // splitting the touched line is not a safe automatic fix.
        let mut layer = line_layer(vec![
            vec![c(0.0, 0.0), c(10.0, 0.0)],
            vec![c(5.0, 0.0), c(5.0, 4.0)],
        ]);
        let mut changes = Vec::new();
        let mut counter = 0u32;
        autofix_dangles(&mut layer, 0.01, &mut changes, &mut counter);
        assert!(
            changes.iter().all(|f| f.target_fid != 1 || f.action_type != "snap_endpoint_to_line" || f.detail.contains("(5, 4)") == false),
            "T-junction end must not be re-projected: {:?}",
            changes.iter().map(|f| &f.detail).collect::<Vec<_>>()
        );
        assert_eq!(line_coords(&layer, 1)[0], c(5.0, 0.0), "touching end must not move");
    }
}

#[cfg(test)]
mod polygon_topology_issue_tests {
    use super::*;

    fn c(x: f64, y: f64) -> Coord {
        Coord::xy(x, y)
    }

    fn ring(coords: Vec<Coord>) -> Ring {
        Ring::new(coords)
    }

    fn issue_types(exterior: Ring, interiors: Vec<Ring>) -> Vec<String> {
        polygon_topology_issues(&exterior, &interiors)
            .into_iter()
            .map(|issue| issue.issue_type)
            .collect()
    }

    #[test]
    fn open_valid_square_has_no_issues() {
        // Reader convention: closing vertex stripped (issue #7 regression).
        let types = issue_types(
            ring(vec![c(10.0, 0.0), c(14.0, 0.0), c(14.0, 4.0), c(10.0, 4.0)]),
            vec![],
        );
        assert!(types.is_empty(), "expected no issues, got {types:?}");
    }

    #[test]
    fn explicitly_closed_square_has_no_issues() {
        // OSM PBF convention: rings stored closed. The closing duplicate must
        // not count as a duplicate vertex or shrink the ring below minimum.
        let types = issue_types(
            ring(vec![
                c(10.0, 0.0),
                c(14.0, 0.0),
                c(14.0, 4.0),
                c(10.0, 4.0),
                c(10.0, 0.0),
            ]),
            vec![],
        );
        assert!(types.is_empty(), "expected no issues, got {types:?}");
    }

    #[test]
    fn open_triangle_is_not_too_short() {
        let types = issue_types(
            ring(vec![c(0.0, 0.0), c(4.0, 0.0), c(2.0, 3.0)]),
            vec![],
        );
        assert!(types.is_empty(), "expected no issues, got {types:?}");
    }

    #[test]
    fn two_vertex_ring_is_too_short() {
        let types = issue_types(ring(vec![c(0.0, 0.0), c(4.0, 0.0)]), vec![]);
        assert!(types.contains(&"polygon_exterior_too_short".to_string()));
    }

    #[test]
    fn bowtie_is_invalid_but_not_unclosed() {
        let types = issue_types(
            ring(vec![c(0.0, 0.0), c(2.0, 2.0), c(2.0, 0.0), c(0.0, 2.0)]),
            vec![],
        );
        assert!(types.contains(&"polygon_topology_invalid".to_string()));
        assert!(
            !types.iter().any(|t| t.contains("unclosed")),
            "unclosed issues must never be emitted, got {types:?}"
        );
    }

    #[test]
    fn duplicate_last_vertex_in_open_ring_is_flagged() {
        // With the old hardcoded closed_ring=true, the last vertex was skipped
        // and this genuine duplicate went undetected.
        let types = issue_types(
            ring(vec![
                c(0.0, 0.0),
                c(4.0, 0.0),
                c(4.0, 4.0),
                c(0.0, 4.0),
                c(4.0, 4.0),
            ]),
            vec![],
        );
        assert!(types.contains(&"polygon_duplicate_vertices".to_string()));
    }

    #[test]
    fn hole_issues_follow_the_same_conventions() {
        let exterior = ring(vec![
            c(0.0, 0.0),
            c(10.0, 0.0),
            c(10.0, 10.0),
            c(0.0, 10.0),
        ]);
        // Open hole with enough vertices: fine.
        let ok = issue_types(
            exterior.clone(),
            vec![ring(vec![c(1.0, 1.0), c(2.0, 1.0), c(2.0, 2.0), c(1.0, 2.0)])],
        );
        assert!(ok.is_empty(), "expected no issues, got {ok:?}");
        // Two-vertex hole: too short.
        let short = issue_types(exterior, vec![ring(vec![c(1.0, 1.0), c(2.0, 1.0)])]);
        assert!(short.contains(&"polygon_hole_too_short".to_string()));
    }
}

#[cfg(test)]
mod ring_boundary_line_tests {
    use super::*;

    fn c(x: f64, y: f64) -> Coord {
        Coord::xy(x, y)
    }

    fn square() -> Ring {
        Ring::new(vec![c(0.0, 0.0), c(10.0, 0.0), c(10.0, 10.0), c(0.0, 10.0)])
    }

    #[test]
    fn open_ring_gains_the_closing_vertex() {
        let line = ring_boundary_line(&square());
        assert_eq!(line.len(), 5, "the traced boundary must return to its start");
        assert_eq!(line.first().map(|p| (p.x, p.y)), Some((0.0, 0.0)));
        assert_eq!(line.last().map(|p| (p.x, p.y)), Some((0.0, 0.0)));
    }

    #[test]
    fn already_closed_ring_is_not_doubled() {
        let closed = Ring::new(vec![
            c(0.0, 0.0),
            c(10.0, 0.0),
            c(10.0, 10.0),
            c(0.0, 10.0),
            c(0.0, 0.0),
        ]);
        assert_eq!(ring_boundary_line(&closed).len(), 5);
    }

    #[test]
    fn degenerate_rings_are_passed_through() {
        assert!(ring_boundary_line(&Ring::new(Vec::new())).is_empty());
        assert_eq!(ring_boundary_line(&Ring::new(vec![c(1.0, 1.0)])).len(), 1);
        assert_eq!(
            ring_boundary_line(&Ring::new(vec![c(1.0, 1.0), c(2.0, 2.0)])).len(),
            2
        );
    }

    #[test]
    fn polygons_to_lines_traces_the_whole_boundary() {
        let hole = vec![c(2.0, 2.0), c(4.0, 2.0), c(4.0, 4.0), c(2.0, 4.0)];
        let geom = Geometry::Polygon {
            exterior: square(),
            interiors: vec![Ring::new(hole)],
        };
        let Geometry::Polygon { exterior, interiors } = &geom else {
            panic!("expected a polygon");
        };
        let mut lines = vec![ring_boundary_line(exterior)];
        for ring in interiors {
            lines.push(ring_boundary_line(ring));
        }
        assert_eq!(lines.len(), 2);
        for line in &lines {
            assert_eq!(
                line.first().map(|p| (p.x, p.y)),
                line.last().map(|p| (p.x, p.y)),
                "every ring must be traced as a closed line"
            );
        }
    }

    #[test]
    fn geometry_line_parts_closes_polygon_rings() {
        let geom = Geometry::Polygon {
            exterior: square(),
            interiors: Vec::new(),
        };
        let mut parts: Vec<Vec<Coord>> = Vec::new();
        geometry_line_parts(&geom, &mut parts);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 5);
        assert_eq!(parts[0].first().map(|p| (p.x, p.y)), Some((0.0, 0.0)));
        assert_eq!(parts[0].last().map(|p| (p.x, p.y)), Some((0.0, 0.0)));
    }

    #[test]
    fn geometry_line_parts_leaves_linestrings_open() {
        let geom = Geometry::line_string(vec![c(0.0, 0.0), c(1.0, 1.0), c(2.0, 0.0)]);
        let mut parts: Vec<Vec<Coord>> = Vec::new();
        geometry_line_parts(&geom, &mut parts);
        assert_eq!(parts, vec![vec![c(0.0, 0.0), c(1.0, 1.0), c(2.0, 0.0)]]);
    }
}

#[cfg(test)]
mod raster_to_vector_polygons_tests {
    use super::*;
    use wbcore::{AllowAllCapabilities, ProgressSink};

    struct NoopProgress;
    impl ProgressSink for NoopProgress {}

    fn make_ctx() -> ToolContext<'static> {
        static PROGRESS: NoopProgress = NoopProgress;
        static CAPS: AllowAllCapabilities = AllowAllCapabilities;
        ToolContext { progress: &PROGRESS, capabilities: &CAPS }
    }

    /// Polygonizes a grid (row 0 = north, `None` = nodata) and returns its
    /// features' geometries.
    fn polygonize(grid: &[&[Option<f64>]]) -> Vec<Geometry> {
        let rows = grid.len();
        let cols = grid[0].len();
        let mut raster = Raster::new(RasterConfig {
            rows,
            cols,
            bands: 1,
            nodata: -9999.0,
            cell_size: 1.0,
            ..Default::default()
        });
        for (r, line) in grid.iter().enumerate() {
            for (c, v) in line.iter().enumerate() {
                raster.set(0, r as isize, c as isize, v.unwrap_or(-9999.0)).unwrap();
            }
        }
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let input = std::env::temp_dir().join(format!("r2vp_{}_{n}.tif", std::process::id()));
        let input = input.to_string_lossy().to_string();
        raster.write(&input, RasterFormat::GeoTiff).unwrap();
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(input));
        let result = RasterToVectorPolygonsTool.run(&args, &make_ctx()).unwrap();
        let _ = std::fs::remove_file(&input);
        let path = result.outputs.get("path").unwrap().as_str().unwrap();
        read_vector_layer(path, "output")
            .unwrap()
            .features
            .into_iter()
            .map(|f| f.geometry.unwrap())
            .collect()
    }

    fn ring_area(ring: &Ring) -> f64 {
        let pts: Vec<(f64, f64)> = ring.0.iter().map(|c| (c.x, c.y)).collect();
        ring_signed_area(&pts).abs()
    }

    /// A `size` x `size` block of 1s with a `hole` x `hole` nodata gap in the
    /// middle (no gap when `hole` is 0), inside a one-cell nodata margin.
    fn block(size: usize, hole: usize) -> Vec<Vec<Option<f64>>> {
        let n = size + 2;
        let lo = 1 + (size - hole) / 2;
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| {
                        let inside = (1..=size).contains(&r) && (1..=size).contains(&c);
                        let in_hole = hole > 0 && (lo..lo + hole).contains(&r) && (lo..lo + hole).contains(&c);
                        (inside && !in_hole).then_some(1.0)
                    })
                    .collect()
            })
            .collect()
    }

    fn polygonize_block(size: usize, hole: usize) -> Vec<Geometry> {
        let grid = block(size, hole);
        let rows: Vec<&[Option<f64>]> = grid.iter().map(|r| r.as_slice()).collect();
        polygonize(&rows)
    }

    #[test]
    fn solid_region_has_one_ring() {
        // Issue opengeos/geolibre-rust#569: the shell came back a second time
        // as a hole, cancelling the polygon's area to zero.
        let geoms = polygonize_block(4, 0);
        assert_eq!(geoms.len(), 1);
        let Geometry::Polygon { exterior, interiors } = &geoms[0] else {
            panic!("expected Polygon, got {:?}", geoms[0]);
        };
        assert!(interiors.is_empty(), "spurious holes: {interiors:?}");
        assert_eq!(ring_area(exterior), 16.0);
    }

    #[test]
    fn region_with_hole_keeps_outline_as_exterior() {
        // The hole used to become the exterior and the outline its "hole".
        let geoms = polygonize_block(6, 2);
        assert_eq!(geoms.len(), 1);
        let Geometry::Polygon { exterior, interiors } = &geoms[0] else {
            panic!("expected Polygon, got {:?}", geoms[0]);
        };
        assert_eq!(ring_area(exterior), 36.0);
        assert_eq!(interiors.len(), 1);
        assert_eq!(ring_area(&interiors[0]), 4.0);
    }

    #[test]
    fn separate_regions_are_separate_features() {
        let geoms = polygonize(&[
            &[Some(1.0), None, Some(2.0)],
            &[Some(1.0), None, Some(2.0)],
        ]);
        assert_eq!(geoms.len(), 2);
        for g in &geoms {
            let Geometry::Polygon { exterior, interiors } = g else {
                panic!("expected Polygon, got {g:?}");
            };
            assert!(interiors.is_empty());
            assert_eq!(ring_area(exterior), 2.0);
        }
    }

    /// All rings of a Polygon or MultiPolygon, as (exterior?, ring) pairs.
    fn rings_of(geom: &Geometry) -> Vec<(bool, &Ring)> {
        match geom {
            Geometry::Polygon { exterior, interiors } => {
                std::iter::once((true, exterior)).chain(interiors.iter().map(|r| (false, r))).collect()
            }
            Geometry::MultiPolygon(polys) => polys
                .iter()
                .flat_map(|(ext, holes)| std::iter::once((true, ext)).chain(holes.iter().map(|r| (false, r))))
                .collect(),
            other => panic!("expected polygonal geometry, got {other:?}"),
        }
    }

    /// Exterior area minus hole area, with every ring checked to be simple
    /// (no repeated vertex, which is how a ring touching itself shows up).
    fn checked_area(geoms: &[Geometry]) -> f64 {
        let mut total = 0.0;
        for geom in geoms {
            for (is_exterior, ring) in rings_of(geom) {
                let mut seen: Vec<(f64, f64)> = Vec::new();
                for c in &ring.0 {
                    assert!(!seen.contains(&(c.x, c.y)), "ring touches itself at ({}, {}): {ring:?}", c.x, c.y);
                    seen.push((c.x, c.y));
                }
                let area = ring_area(ring);
                assert!(area > 0.0, "zero-area ring: {ring:?}");
                total += if is_exterior { area } else { -area };
            }
        }
        total
    }

    #[test]
    fn diagonal_cells_become_touching_parts() {
        // Cells that meet only at a corner used to make one ring that reversed
        // there, so its area cancelled. Down-right also puts the start node of
        // the second loop on the shared corner.
        let o = Some(1.0);
        for grid in [[[o, None], [None, o]], [[None, o], [o, None]]] {
            let rows: Vec<&[Option<f64>]> = grid.iter().map(|r| r.as_slice()).collect();
            let geoms = polygonize(&rows);
            assert_eq!(geoms.len(), 1, "one clump, one feature");
            assert_eq!(checked_area(&geoms), 2.0);
        }
    }

    #[test]
    fn diagonal_staircase_keeps_its_area() {
        let n = 6;
        let grid: Vec<Vec<Option<f64>>> =
            (0..n).map(|r| (0..n).map(|c| (r == c).then_some(1.0)).collect()).collect();
        let rows: Vec<&[Option<f64>]> = grid.iter().map(|r| r.as_slice()).collect();
        let geoms = polygonize(&rows);
        assert_eq!(geoms.len(), 1);
        assert_eq!(checked_area(&geoms), n as f64);
    }

    #[test]
    fn hole_pinched_at_a_corner_keeps_its_area() {
        // Two nodata cells meeting diagonally inside a solid block.
        let mut grid = block(4, 0);
        grid[2][2] = None;
        grid[3][3] = None;
        let rows: Vec<&[Option<f64>]> = grid.iter().map(|r| r.as_slice()).collect();
        let geoms = polygonize(&rows);
        assert_eq!(geoms.len(), 1);
        assert_eq!(checked_area(&geoms), 14.0);
    }

    fn square(x0: f64, y0: f64, s: f64, ccw: bool) -> Vec<(f64, f64)> {
        let mut r = vec![(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0)];
        if !ccw {
            r.reverse();
        }
        r
    }

    #[test]
    fn grouping_does_not_depend_on_winding_convention() {
        // A flipped (south-up) grid reverses every ring; the grouping must not
        // care which way the exteriors wind.
        for ccw in [true, false] {
            let rings = vec![
                square(4.0, 4.0, 2.0, !ccw), // hole
                square(0.0, 0.0, 10.0, ccw), // shell
                square(20.0, 0.0, 3.0, ccw), // second part
            ];
            let polys = group_traced_rings(&rings);
            assert_eq!(polys.len(), 2, "ccw={ccw}");
            assert_eq!(polys[0].0, rings[1]);
            assert_eq!(polys[0].1, vec![rings[0].clone()]);
            assert_eq!(polys[1].0, rings[2]);
            assert!(polys[1].1.is_empty());
        }
    }

    #[test]
    fn grouping_lone_ring_is_never_its_own_hole() {
        for ccw in [true, false] {
            let polys = group_traced_rings(&[square(0.0, 0.0, 5.0, ccw)]);
            assert_eq!(polys.len(), 1);
            assert!(polys[0].1.is_empty(), "ccw={ccw}");
        }
        assert!(group_traced_rings(&[]).is_empty());
    }

    #[test]
    fn data_tools_read_in_memory_rasters() {
        let ctx = make_ctx();

        // 7x7 raster with a 5x5 foreground block and a 1-cell interior hole at (3, 3),
        // plus nodata at (0, 0).
        let mut raster = Raster::new(RasterConfig {
            rows: 7,
            cols: 7,
            bands: 1,
            nodata: -9999.0,
            cell_size: 1.0,
            ..Default::default()
        });
        for r in 0..7isize {
            for c in 0..7isize {
                let v = if r == 0 && c == 0 {
                    -9999.0
                } else if (1..=5).contains(&r) && (1..=5).contains(&c) && !(r == 3 && c == 3) {
                    1.0
                } else {
                    0.0
                };
                raster.set(0, r, c, v).unwrap();
            }
        }
        let mem_id = memory_store::put_raster(raster);
        let mem_path = memory_store::make_raster_memory_path(&mem_id);

        // RemoveRasterPolygonHolesTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        args.insert("threshold".to_string(), json!(10));
        args.insert("use_diagonals".to_string(), json!(true));
        let res = RemoveRasterPolygonHolesTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs.get("path").unwrap().as_str().unwrap();
        let filled = read_raster(out_path, "output").unwrap();
        assert_eq!(filled.get(0, 3, 3), 1.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // ConvertNodataToZeroTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        let res = ConvertNodataToZeroTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs.get("path").unwrap().as_str().unwrap();
        let converted = read_raster(out_path, "output").unwrap();
        assert_eq!(converted.get(0, 0, 0), 0.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // ModifyNodataValueTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        args.insert("new_value".to_string(), json!(-1.0));
        let res = ModifyNodataValueTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs.get("path").unwrap().as_str().unwrap();
        let modified = read_raster(out_path, "output").unwrap();
        assert_eq!(modified.nodata, -1.0);
        assert_eq!(modified.get(0, 0, 0), -1.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // SetNodataValueTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        args.insert("back_value".to_string(), json!(-5.0));
        let res = SetNodataValueTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs.get("path").unwrap().as_str().unwrap();
        let nodata_set = read_raster(out_path, "output").unwrap();
        assert_eq!(nodata_set.nodata, -5.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // NewRasterFromBaseRasterTool
        let mut args = ToolArgs::new();
        args.insert("base".to_string(), json!(mem_path));
        args.insert("out_val".to_string(), json!(42.0));
        let res = NewRasterFromBaseRasterTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs.get("path").unwrap().as_str().unwrap();
        let from_base = read_raster(out_path, "output").unwrap();
        assert_eq!((from_base.rows, from_base.cols), (7, 7));
        assert_eq!(from_base.get(0, 2, 2), 42.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // RasterToVectorPointsTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        let res = RasterToVectorPointsTool.run(&args, &ctx).unwrap();
        let pts_path = res.outputs.get("path").unwrap().as_str().unwrap().to_string();
        let pts_layer = read_vector_layer(&pts_path, "output").unwrap();
        assert_eq!(pts_layer.features.len(), 24);

        // RasterToVectorPolygonsTool
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(mem_path));
        let res = RasterToVectorPolygonsTool.run(&args, &ctx).unwrap();
        let poly_path = res.outputs.get("path").unwrap().as_str().unwrap().to_string();
        let poly_layer = read_vector_layer(&poly_path, "output").unwrap();
        assert_eq!(poly_layer.features.len(), 1);

        // RasterToVectorLinesTool (1-cell-wide line in memory)
        let mut line_raster = Raster::new(RasterConfig {
            rows: 5,
            cols: 5,
            bands: 1,
            nodata: -9999.0,
            cell_size: 1.0,
            ..Default::default()
        });
        for r in 0..5isize {
            for c in 0..5isize {
                line_raster.set(0, r, c, if r == 2 { 1.0 } else { 0.0 }).unwrap();
            }
        }
        let line_mem_id = memory_store::put_raster(line_raster);
        let line_mem_path = memory_store::make_raster_memory_path(&line_mem_id);
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(line_mem_path));
        let res = RasterToVectorLinesTool.run(&args, &ctx).unwrap();
        let line_vec_path = res.outputs.get("path").unwrap().as_str().unwrap().to_string();
        let line_layer = read_vector_layer(&line_vec_path, "output").unwrap();
        assert_eq!(line_layer.features.len(), 1);
        let _ = memory_store::remove_raster_by_id(&line_mem_id);

        // Vector{Points,Lines,Polygons}ToRasterTool with in-memory base raster
        for (vec_path, tool_res) in [
            (&pts_path, {
                let mut a = ToolArgs::new();
                a.insert("input".to_string(), json!(&pts_path));
                a.insert("base".to_string(), json!(&mem_path));
                VectorPointsToRasterTool.run(&a, &ctx).unwrap()
            }),
            (&line_vec_path, {
                let mut a = ToolArgs::new();
                a.insert("input".to_string(), json!(&line_vec_path));
                a.insert("base".to_string(), json!(&mem_path));
                VectorLinesToRasterTool.run(&a, &ctx).unwrap()
            }),
            (&poly_path, {
                let mut a = ToolArgs::new();
                a.insert("input".to_string(), json!(&poly_path));
                a.insert("base".to_string(), json!(&mem_path));
                VectorPolygonsToRasterTool.run(&a, &ctx).unwrap()
            }),
        ] {
            let out_path = tool_res.outputs.get("path").unwrap().as_str().unwrap();
            let r = read_raster(out_path, "output").unwrap();
            assert_eq!((r.rows, r.cols), (7, 7), "base grid mismatch for {vec_path}");
            let _ = memory_store::remove_raster_by_path(out_path);
        }

        let _ = vector_memory_store::remove_vector_by_path(&pts_path);
        let _ = vector_memory_store::remove_vector_by_path(&line_vec_path);
        let _ = vector_memory_store::remove_vector_by_path(&poly_path);
        let _ = memory_store::remove_raster_by_id(&mem_id);
    }

    #[test]
    fn vector_points_and_lines_to_raster_preserve_edge_features_and_report_outside() {
        use std::sync::Mutex;

        struct CollectingProgress {
            messages: Mutex<Vec<String>>,
        }
        impl wbcore::ProgressSink for CollectingProgress {
            fn progress(&self, _fraction: f64) {}
            fn info(&self, message: &str) {
                self.messages.lock().unwrap().push(message.to_string());
            }
        }

        // Issue #113: 5x5 grid of points spaced 100 m apart in EPSG:31983.
        let mut pts = Layer::new("pts_5x5".to_string());
        pts.geom_type = Some(GeometryType::Point);
        pts.set_crs_epsg(Some(31983));
        pts.schema.add_field(FieldDef::new("n", FieldType::Integer));
        let mut val = 1i64;
        for row in 0..5 {
            for col in 0..5 {
                let x = 500000.0 + col as f64 * 100.0;
                let y = 7700000.0 + row as f64 * 100.0;
                pts.add_feature(
                    Some(Geometry::point(x, y)),
                    &[("n", FieldValue::Integer(val))],
                )
                .unwrap();
                val += 1;
            }
        }
        let pts_path = vector_memory_store::make_vector_memory_path(
            &vector_memory_store::put_vector(pts),
        );

        let sink = CollectingProgress {
            messages: Mutex::new(Vec::new()),
        };
        let caps = AllowAllCapabilities;
        let ctx = ToolContext { progress: &sink, capabilities: &caps };
        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(&pts_path));
        args.insert("field".to_string(), json!("n"));
        args.insert("assign".to_string(), json!("last"));
        args.insert("cell_size".to_string(), json!(100.0));
        let res = VectorPointsToRasterTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs["path"].as_str().unwrap();
        let r = read_raster(out_path, "output").unwrap();
        assert_eq!((r.rows, r.cols), (5, 5));
        for row in 0..5isize {
            for col in 0..5isize {
                let expected = ((4 - row) * 5 + col + 1) as f64;
                assert_eq!(
                    r.get(0, row, col),
                    expected,
                    "mismatch at row={row}, col={col}"
                );
            }
        }
        let _ = memory_store::remove_raster_by_path(out_path);

        // With a smaller base raster, outside points are reported.
        let base = Raster::new(RasterConfig {
            cols: 2,
            rows: 2,
            bands: 1,
            x_min: 500000.0,
            y_min: 7700000.0,
            cell_size: 100.0,
            cell_size_y: Some(100.0),
            nodata: -32768.0,
            data_type: DataType::F32,
            crs: CrsInfo::default(),
            metadata: Vec::new(),
        });
        let base_id = memory_store::put_raster(base);
        let base_path = memory_store::make_raster_memory_path(&base_id);
        let sink2 = CollectingProgress {
            messages: Mutex::new(Vec::new()),
        };
        let ctx2 = ToolContext { progress: &sink2, capabilities: &caps };
        let mut args2 = ToolArgs::new();
        args2.insert("input".to_string(), json!(&pts_path));
        args2.insert("field".to_string(), json!("n"));
        args2.insert("base".to_string(), json!(&base_path));
        let res2 = VectorPointsToRasterTool.run(&args2, &ctx2).unwrap();
        let out_path2 = res2.outputs["path"].as_str().unwrap();
        let msgs = sink2.messages.lock().unwrap();
        assert!(
            msgs.iter().any(|m| m.contains("outside the raster grid")),
            "expected outside-grid log message, got: {:?}",
            *msgs
        );
        // Point on the exact NE corner (500200, 7700200) of the 2x2 base raster is kept.
        let r2 = read_raster(out_path2, "output").unwrap();
        assert_eq!(r2.get(0, 0, 1), 13.0);
        let _ = memory_store::remove_raster_by_path(out_path2);
        let _ = memory_store::remove_raster_by_id(&base_id);
        let _ = vector_memory_store::remove_vector_by_path(&pts_path);

        // Issue #113: three horizontal lines 400 m apart in vector_lines_to_raster.
        let mut lines = Layer::new("lines_3".to_string());
        lines.geom_type = Some(GeometryType::LineString);
        lines.schema.add_field(FieldDef::new("id", FieldType::Integer));
        for (i, y) in [0.0_f64, 400.0, 800.0].into_iter().enumerate() {
            lines
                .add_feature(
                    Some(Geometry::LineString(vec![
                        Coord::xy(0.0, y),
                        Coord::xy(400.0, y),
                    ])),
                    &[("id", FieldValue::Integer((i + 1) as i64))],
                )
                .unwrap();
        }
        let lines_path = vector_memory_store::make_vector_memory_path(
            &vector_memory_store::put_vector(lines),
        );
        let mut l_args = ToolArgs::new();
        l_args.insert("input".to_string(), json!(&lines_path));
        l_args.insert("field".to_string(), json!("id"));
        l_args.insert("cell_size".to_string(), json!(100.0));
        let l_res = VectorLinesToRasterTool.run(&l_args, &ctx).unwrap();
        let l_out_path = l_res.outputs["path"].as_str().unwrap();
        let lr = read_raster(l_out_path, "output").unwrap();
        let mut burned = std::collections::BTreeSet::new();
        for row in 0..lr.rows as isize {
            for col in 0..lr.cols as isize {
                let v = lr.get(0, row, col);
                if !lr.is_nodata(v) {
                    burned.insert(v as i64);
                }
            }
        }
        assert_eq!(burned, [1, 2, 3].into_iter().collect());
        let _ = memory_store::remove_raster_by_path(l_out_path);
        let _ = vector_memory_store::remove_vector_by_path(&lines_path);
    }

    #[test]
    fn vector_to_raster_skips_null_values_and_rejects_unknown_field() {
        let sink = NoopProgress;
        let caps = AllowAllCapabilities;
        let ctx = ToolContext { progress: &sink, capabilities: &caps };

        // Issue #112: three 300 m squares with n = 7, null, 9.
        let mut polys = Layer::new("squares".to_string());
        polys.geom_type = Some(GeometryType::Polygon);
        polys.schema.add_field(FieldDef::new("n", FieldType::Integer));
        for (i, val) in [FieldValue::Integer(7), FieldValue::Null, FieldValue::Integer(9)]
            .into_iter()
            .enumerate()
        {
            let x0 = i as f64 * 300.0;
            let ring = Ring::new(vec![
                Coord::xy(x0, 0.0),
                Coord::xy(x0 + 300.0, 0.0),
                Coord::xy(x0 + 300.0, 300.0),
                Coord::xy(x0, 300.0),
                Coord::xy(x0, 0.0),
            ]);
            polys
                .add_feature(
                    Some(Geometry::Polygon {
                        exterior: ring,
                        interiors: Vec::new(),
                    }),
                    &[("n", val)],
                )
                .unwrap();
        }
        let polys_path = vector_memory_store::make_vector_memory_path(
            &vector_memory_store::put_vector(polys),
        );

        let mut args = ToolArgs::new();
        args.insert("input".to_string(), json!(&polys_path));
        args.insert("field".to_string(), json!("n"));
        args.insert("cell_size".to_string(), json!(100.0));
        let res = VectorPolygonsToRasterTool.run(&args, &ctx).unwrap();
        let out_path = res.outputs["path"].as_str().unwrap();
        let r = read_raster(out_path, "output").unwrap();
        assert_eq!(r.get(0, 1, 1), 7.0);
        assert!(r.is_nodata(r.get(0, 1, 4)), "null feature must stay nodata, not burn feature index");
        assert_eq!(r.get(0, 1, 7), 9.0);
        let _ = memory_store::remove_raster_by_path(out_path);

        // Unknown field returns a validation error naming the field.
        let mut bad_args = args.clone();
        bad_args.insert("field".to_string(), json!("nn"));
        let err = VectorPolygonsToRasterTool.run(&bad_args, &ctx).unwrap_err();
        assert!(
            matches!(err, ToolError::Validation(ref msg) if msg.contains("nn")),
            "expected validation error naming 'nn', got: {err:?}"
        );

        // Same check for points and lines with null values and unknown field.
        let mut pts = Layer::new("pts_null".to_string());
        pts.geom_type = Some(GeometryType::Point);
        pts.schema.add_field(FieldDef::new("n", FieldType::Integer));
        for (i, val) in [FieldValue::Integer(7), FieldValue::Null, FieldValue::Integer(9)]
            .into_iter()
            .enumerate()
        {
            pts.add_feature(Some(Geometry::point(i as f64 * 100.0, 0.0)), &[("n", val)])
                .unwrap();
        }
        let pts_path = vector_memory_store::make_vector_memory_path(
            &vector_memory_store::put_vector(pts),
        );
        let mut p_args = ToolArgs::new();
        p_args.insert("input".to_string(), json!(&pts_path));
        p_args.insert("field".to_string(), json!("n"));
        p_args.insert("cell_size".to_string(), json!(100.0));
        let p_res = VectorPointsToRasterTool.run(&p_args, &ctx).unwrap();
        let p_out = p_res.outputs["path"].as_str().unwrap();
        let pr = read_raster(p_out, "output").unwrap();
        assert_eq!(pr.get(0, 0, 0), 7.0);
        assert!(pr.is_nodata(pr.get(0, 0, 1)));
        assert_eq!(pr.get(0, 0, 2), 9.0);
        let _ = memory_store::remove_raster_by_path(p_out);

        // assign="num" counts points even when the field value is null.
        let mut p_num_args = p_args.clone();
        p_num_args.insert("assign".to_string(), json!("num"));
        let p_num_res = VectorPointsToRasterTool.run(&p_num_args, &ctx).unwrap();
        let p_num_out = p_num_res.outputs["path"].as_str().unwrap();
        let pr_num = read_raster(p_num_out, "output").unwrap();
        assert_eq!(pr_num.get(0, 0, 0), 1.0);
        assert_eq!(pr_num.get(0, 0, 1), 1.0);
        assert_eq!(pr_num.get(0, 0, 2), 1.0);
        let _ = memory_store::remove_raster_by_path(p_num_out);

        p_args.insert("field".to_string(), json!("nn"));
        let p_err = VectorPointsToRasterTool.run(&p_args, &ctx).unwrap_err();
        assert!(matches!(p_err, ToolError::Validation(ref msg) if msg.contains("nn")));

        let mut lines = Layer::new("lines_null".to_string());
        lines.geom_type = Some(GeometryType::LineString);
        lines.schema.add_field(FieldDef::new("n", FieldType::Integer));
        for (i, val) in [FieldValue::Integer(7), FieldValue::Null, FieldValue::Integer(9)]
            .into_iter()
            .enumerate()
        {
            let y = i as f64 * 100.0;
            lines
                .add_feature(
                    Some(Geometry::LineString(vec![Coord::xy(0.0, y), Coord::xy(100.0, y)])),
                    &[("n", val)],
                )
                .unwrap();
        }
        let lines_path = vector_memory_store::make_vector_memory_path(
            &vector_memory_store::put_vector(lines),
        );
        let mut l_args = ToolArgs::new();
        l_args.insert("input".to_string(), json!(&lines_path));
        l_args.insert("field".to_string(), json!("n"));
        l_args.insert("cell_size".to_string(), json!(100.0));
        let l_res = VectorLinesToRasterTool.run(&l_args, &ctx).unwrap();
        let l_out = l_res.outputs["path"].as_str().unwrap();
        let lr = read_raster(l_out, "output").unwrap();
        assert_eq!(lr.get(0, 0, 0), 9.0);
        assert!(lr.is_nodata(lr.get(0, 1, 0)));
        assert_eq!(lr.get(0, 2, 0), 7.0);
        let _ = memory_store::remove_raster_by_path(l_out);

        l_args.insert("field".to_string(), json!("nn"));
        let l_err = VectorLinesToRasterTool.run(&l_args, &ctx).unwrap_err();
        assert!(matches!(l_err, ToolError::Validation(ref msg) if msg.contains("nn")));

        let _ = vector_memory_store::remove_vector_by_path(&polys_path);
        let _ = vector_memory_store::remove_vector_by_path(&pts_path);
        let _ = vector_memory_store::remove_vector_by_path(&lines_path);
    }
}
