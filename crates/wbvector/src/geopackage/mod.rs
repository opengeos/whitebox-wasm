//! GeoPackage (`.gpkg`) reader and writer.
//!
//! GeoPackage is an OGC standard (OGC 12-128r18) for storing vector and raster
//! geospatial data in a SQLite 3 database with a well-defined schema.
//!
//! ## Mandatory tables
//! | Table                    | Purpose                              |
//! |--------------------------|--------------------------------------|
//! | `gpkg_spatial_ref_sys`   | SRS / CRS definitions                |
//! | `gpkg_contents`          | Per-layer metadata (bbox, SRS, type) |
//! | `gpkg_geometry_columns`  | Geometry column name and type        |
//!
//! ## Feature tables
//! Each vector layer is a user table containing:
//! * `fid` — integer primary key
//! * a geometry column (BLOB: GeoPackage-WKB)
//! * additional attribute columns
//!
//! ## GeoPackage WKB
//! `GP` (2 bytes) + flags (1 byte) + srs_id (4 bytes LE) + optional envelope
//! (32 bytes for XY) + ISO WKB geometry.

mod sqlite;

use std::collections::HashSet;
use std::path::Path;
use crate::crs;
use crate::error::{GeoError, Result};
use crate::feature::{FieldDef, FieldType, FieldValue, Feature, Layer};
use crate::geometry::{Geometry, GeometryType};
use sqlite::{quote_identifier, Db, SqlVal, Row};

// ══════════════════════════════════════════════════════════════════════════════
// Required GeoPackage table DDL
// ══════════════════════════════════════════════════════════════════════════════

const DDL_SRS: &str = "\
CREATE TABLE gpkg_spatial_ref_sys (\
  srs_name TEXT NOT NULL,\
    srs_id INTEGER NOT NULL,\
  organization TEXT NOT NULL,\
  organization_coordsys_id INTEGER NOT NULL,\
  definition TEXT NOT NULL,\
  description TEXT\
)";

const DDL_CONTENTS: &str = "\
CREATE TABLE gpkg_contents (\
    table_name TEXT NOT NULL,\
  data_type TEXT NOT NULL,\
    identifier TEXT,\
  description TEXT DEFAULT '',\
  last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),\
  min_x REAL,\
  min_y REAL,\
  max_x REAL,\
    max_y REAL,\
    srs_id INTEGER\
)";

const DDL_GEOM_COLS: &str = "\
CREATE TABLE gpkg_geometry_columns (\
  table_name TEXT NOT NULL,\
  column_name TEXT NOT NULL,\
  geometry_type_name TEXT NOT NULL,\
  srs_id INTEGER NOT NULL,\
  z TINYINT NOT NULL,\
    m TINYINT NOT NULL\
)";

// ══════════════════════════════════════════════════════════════════════════════
// Public API
// ══════════════════════════════════════════════════════════════════════════════

/// Read the first feature layer from a GeoPackage file.
pub fn read<P: AsRef<Path>>(path: P) -> Result<Layer> {
    let data = std::fs::read(path).map_err(GeoError::Io)?;
    let db   = Db::from_bytes(data)?;
    read_first_layer(&db)
}

/// Read the first feature layer of a GeoPackage from in-memory bytes.
pub fn from_bytes(data: Vec<u8>) -> Result<Layer> {
    read_first_layer(&Db::from_bytes(data)?)
}

/// Read a named layer from a GeoPackage file.
pub fn read_layer<P: AsRef<Path>>(path: P, layer_name: &str) -> Result<Layer> {
    let data = std::fs::read(path).map_err(GeoError::Io)?;
    let db   = Db::from_bytes(data)?;
    extract_layer(&db, layer_name)
}

/// List all feature layer names in a GeoPackage file.
pub fn list_layers<P: AsRef<Path>>(path: P) -> Result<Vec<String>> {
    let data = std::fs::read(path).map_err(GeoError::Io)?;
    let db   = Db::from_bytes(data)?;
    layer_names(&db)
}

/// Write a single [`Layer`] to a GeoPackage file.
///
/// SQLite compares names without regard to ASCII case, so a field that clashes
/// with an earlier one, or with the geometry column `geom`, gets a numeric
/// suffix (`name`, `Name` become `name`, `Name_2`).
///
/// A layer or field name that contains a NUL character is an error.
pub fn write<P: AsRef<Path>>(layer: &Layer, path: P) -> Result<()> {
    std::fs::write(path, to_bytes(layer)?).map_err(GeoError::Io)
}

/// Serialise a single [`Layer`] into GeoPackage bytes in memory.
pub fn to_bytes(layer: &Layer) -> Result<Vec<u8>> {
    to_bytes_layers(&[layer])
}

/// Serialise multiple [`Layer`]s into GeoPackage bytes in memory.
pub fn to_bytes_layers(layers: &[&Layer]) -> Result<Vec<u8>> {
    let db = layers_to_db(layers)?;
    Ok(db.to_bytes())
}

/// Write multiple layers to a GeoPackage file.
///
/// Clashing layer names get a numeric suffix, as field names do in [`write`].
/// A layer name with a prefix that SQLite or the GeoPackage format keeps for its
/// own tables (`sqlite_`, `gpkg_` or `gpkgext_`) gets a leading underscore.
pub fn write_layers<P: AsRef<Path>>(layers: &[&Layer], path: P) -> Result<()> {
    std::fs::write(path, to_bytes_layers(layers)?).map_err(GeoError::Io)
}

// ══════════════════════════════════════════════════════════════════════════════
// DB → Layer
// ══════════════════════════════════════════════════════════════════════════════

fn layer_names(db: &Db) -> Result<Vec<String>> {
    // Try gpkg_contents first
    if db.table_meta("gpkg_contents").is_some() {
        let rows = db.select_all("gpkg_contents")?;
        return Ok(rows.iter()
            .filter(|r| r.get(1).and_then(|v| v.as_str()) == Some("features"))
            .filter_map(|r| r.get(0).and_then(|v| v.as_str()).map(|s| s.to_owned()))
            .collect());
    }
    // Fall back: all non-system tables
    Ok(db.table_names().into_iter()
        .filter(|n| !n.starts_with("gpkg_") && !n.starts_with("sqlite_"))
        .map(|s| s.to_owned())
        .collect())
}

fn read_first_layer(db: &Db) -> Result<Layer> {
    let names = layer_names(db)?;
    let name  = names.into_iter().next()
        .ok_or_else(|| GeoError::GpkgSchema("no feature layers found".into()))?;
    extract_layer(db, &name)
}

fn extract_layer(db: &Db, name: &str) -> Result<Layer> {
    let meta = db.table_meta(name)
        .ok_or_else(|| GeoError::GpkgSchema(format!("table '{name}' not found")))?;

    // Identify geometry column and SRS
    let (geom_col, srs_id, geom_type_name) = geometry_column_info(db, name)?;

    let mut layer = Layer::new(name);
    if let Some(srs_info) = spatial_ref_info(db, srs_id) {
        if srs_info.organization.eq_ignore_ascii_case("EPSG") && srs_info.org_coordsys_id > 0 {
            layer.set_crs_epsg(Some(srs_info.org_coordsys_id as u32));
        } else {
            layer.set_crs_epsg(None);
        }
        layer.set_crs_wkt(
            srs_info
                .definition
                .or_else(|| layer.crs_epsg().and_then(crs::ogc_wkt_from_epsg)),
        );
    } else {
        layer.set_crs_epsg(if srs_id > 0 { Some(srs_id as u32) } else { None });
        layer.set_crs_wkt(layer.crs_epsg().and_then(crs::ogc_wkt_from_epsg));
    }
    layer.geom_type = parse_geom_type_name(&geom_type_name);

    // Identify non-geometry, non-fid columns
    let all_cols = &meta.columns;
    let fid_idx = all_cols.iter().position(|n| n.eq_ignore_ascii_case("fid"));
    let geom_idx = all_cols.iter().position(|n| n.eq_ignore_ascii_case(&geom_col));
    let attr_cols: Vec<(usize, &str)> = all_cols.iter().enumerate()
        .filter(|(i, _)| Some(*i) != fid_idx && Some(*i) != geom_idx)
        .map(|(i, n)| (i, n.as_str()))
        .collect();

    // Decode the table once (with rowids) and infer column types from the same rows.
    let all_rows_with_rowid = db.select_all_with_rowid(name)?;

    // Infer column types
    let inferred = infer_types_with_rowid(&all_rows_with_rowid, &attr_cols);
    for (_, col_name) in &attr_cols {
        let ft = inferred.get(*col_name).copied().unwrap_or(FieldType::Text);
        layer.add_field(FieldDef::new(*col_name, ft));
    }

    for (rowid, row) in &all_rows_with_rowid {
        let fid = fid_idx
            .and_then(|i| row.get(i))
            .and_then(|v| v.as_i64())
            .unwrap_or(*rowid)
            .max(0) as u64;

        let geom = geom_idx
            .and_then(|i| row.get(i))
            .and_then(|v| v.as_blob())
            .and_then(|b| Geometry::from_gpkg_wkb(b).ok().map(|(g, _)| g));

        let mut attrs = vec![FieldValue::Null; attr_cols.len()];
        for (field_idx, (row_idx, _)) in attr_cols.iter().enumerate() {
            if let Some(sv) = row.get(*row_idx) {
                attrs[field_idx] = sqlval_to_field(sv);
            }
        }

        layer.push(Feature { fid, geometry: geom, attributes: attrs });
    }

    Ok(layer)
}

fn geometry_column_info(db: &Db, table_name: &str) -> Result<(String, i64, String)> {
    if db.table_meta("gpkg_geometry_columns").is_some() {
        if let Ok(rows) = db.select_all("gpkg_geometry_columns") {
            for row in &rows {
                let tn = row.get(0).and_then(|v| v.as_str()).unwrap_or("");
                if tn == table_name {
                    let col   = row.get(1).and_then(|v| v.as_str()).unwrap_or("geom").to_owned();
                    let srs   = row.get(3).and_then(|v| v.as_i64()).unwrap_or(4326);
                    let gtype = row.get(2).and_then(|v| v.as_str()).unwrap_or("GEOMETRY").to_owned();
                    return Ok((col, srs, gtype));
                }
            }
        }
    }
    // Heuristic fallback
    if let Some(meta) = db.table_meta(table_name) {
        for col in &meta.columns {
            let lc = col.to_ascii_lowercase();
            if ["geom","geometry","shape","wkb_geometry","the_geom"].contains(&lc.as_str()) {
                return Ok((col.clone(), 4326, "GEOMETRY".into()));
            }
        }
    }
    Ok(("geom".into(), 4326, "GEOMETRY".into()))
}

struct SpatialRefInfo {
    organization: String,
    org_coordsys_id: i64,
    definition: Option<String>,
}

fn spatial_ref_info(db: &Db, srs_id: i64) -> Option<SpatialRefInfo> {
    if db.table_meta("gpkg_spatial_ref_sys").is_none() {
        return None;
    }

    let rows = db.select_all_with_rowid("gpkg_spatial_ref_sys").ok()?;
    for (rowid, row) in rows {
        if srs_row_id(rowid, &row) == srs_id {
            let organization = row
                .get(2)
                .and_then(|v| v.as_str())
                .unwrap_or("NONE")
                .trim()
                .to_owned();
            let org_coordsys_id = row.get(3).and_then(|v| v.as_i64()).unwrap_or(srs_id);
            let definition = row
                .get(4)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("undefined"))
                .map(str::to_owned);
            return Some(SpatialRefInfo {
                organization,
                org_coordsys_id,
                definition,
            });
        }
    }
    None
}

fn infer_types_with_rowid(
    rows: &[(i64, Row)],
    cols: &[(usize, &str)],
) -> std::collections::HashMap<String, FieldType> {
    let mut map: std::collections::HashMap<String, FieldType> = std::collections::HashMap::new();
    for (_, row) in rows {
        for &(row_idx, col_name) in cols {
            if let Some(sv) = row.get(row_idx) {
                let ft = match sv {
                    SqlVal::Null    => continue,
                    SqlVal::Int(_)  => FieldType::Integer,
                    SqlVal::Real(_) => FieldType::Float,
                    SqlVal::Blob(_) => FieldType::Blob,
                    SqlVal::Text(s) => if looks_like_date(s) { FieldType::Date } else { FieldType::Text },
                };
                let e = map.entry(col_name.to_owned()).or_insert(ft);
                *e = FieldValue::widen_type(*e, ft);
            }
        }
    }
    map
}

fn looks_like_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 10 && b[4] == b'-' && b[7] == b'-'
}

fn sqlval_to_field(v: &SqlVal) -> FieldValue {
    match v {
        SqlVal::Null    => FieldValue::Null,
        SqlVal::Int(n)  => FieldValue::Integer(*n),
        SqlVal::Real(n) => FieldValue::Float(*n),
        SqlVal::Text(s) => FieldValue::Text(s.clone()),
        SqlVal::Blob(b) => FieldValue::Blob(b.clone()),
    }
}

fn parse_geom_type_name(s: &str) -> Option<GeometryType> {
    match s.to_ascii_uppercase().trim_end_matches(|c: char| c == 'Z' || c == 'M') {
        "POINT"              => Some(GeometryType::Point),
        "LINESTRING"         => Some(GeometryType::LineString),
        "POLYGON"            => Some(GeometryType::Polygon),
        "MULTIPOINT"         => Some(GeometryType::MultiPoint),
        "MULTILINESTRING"    => Some(GeometryType::MultiLineString),
        "MULTIPOLYGON"       => Some(GeometryType::MultiPolygon),
        "GEOMETRYCOLLECTION" => Some(GeometryType::GeometryCollection),
        _                    => None,
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Layer → DB
// ══════════════════════════════════════════════════════════════════════════════

/// Prefixes of the tables that belong to SQLite and to the GeoPackage format.
/// SQLite can't read a layer called `sqlite_master` and won't drop or alter any
/// `sqlite_` table. GDAL can't open a file with a layer called `gpkg_extensions`
/// or `gpkgext_relations` and won't copy any `gpkg_` layer.
const RESERVED_TABLE_PREFIXES: [&str; 3] = ["sqlite_", "gpkg_", "gpkgext_"];

fn layers_to_db(layers: &[&Layer]) -> Result<Db> {
    // SQLite refuses a file whose schema has a NUL in it.
    for layer in layers {
        let fields = layer.schema.fields().iter().map(|fd| &fd.name);
        if let Some(name) = std::iter::once(&layer.name).chain(fields).find(|n| n.contains('\0')) {
            return Err(GeoError::GpkgSchema(format!("name {name:?} contains a NUL character")));
        }
    }

    let mut db = Db::new_empty();

    // Create mandatory GeoPackage tables
    db.create_table(DDL_SRS)?;
    db.create_table(DDL_CONTENTS)?;
    db.create_table(DDL_GEOM_COLS)?;

    // Insert standard SRS rows required by the spec
    seed_srs(&mut db)?;

    let names: Vec<String> = layers.iter().map(|l| {
        let lower = l.name.to_ascii_lowercase();
        let is_reserved = RESERVED_TABLE_PREFIXES.iter().any(|p| lower.starts_with(p));
        if is_reserved { format!("_{}", l.name) } else { l.name.clone() }
    }).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let tables = unique_names(&names, &db.table_names());
    for (layer, table) in layers.iter().zip(&tables) { write_layer(&mut db, layer, table)?; }

    Ok(db)
}

fn seed_srs(db: &mut Db) -> Result<()> {
    // WGS 84 (EPSG:4326)
    db.insert("gpkg_spatial_ref_sys", vec![
        SqlVal::Text("WGS 84 geodetic".into()),
        SqlVal::Int(4326),
        SqlVal::Text("EPSG".into()),
        SqlVal::Int(4326),
        SqlVal::Text(r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#.into()),
        SqlVal::Null,
    ])?;
    // Undefined Cartesian
    db.insert("gpkg_spatial_ref_sys", vec![
        SqlVal::Text("Undefined Cartesian SRS".into()),
        SqlVal::Int(-1),
        SqlVal::Text("NONE".into()),
        SqlVal::Int(-1),
        SqlVal::Text("undefined".into()),
        SqlVal::Null,
    ])?;
    // Undefined Geographic
    db.insert("gpkg_spatial_ref_sys", vec![
        SqlVal::Text("Undefined geographic SRS".into()),
        SqlVal::Int(0),
        SqlVal::Text("NONE".into()),
        SqlVal::Int(0),
        SqlVal::Text("undefined".into()),
        SqlVal::Null,
    ])?;
    Ok(())
}

/// Returns `names` with a numeric suffix added to each one that SQLite would
/// take for an earlier name or for one in `reserved`.
fn unique_names(names: &[&str], reserved: &[&str]) -> Vec<String> {
    let originals: HashSet<String> = names.iter().map(|n| n.to_ascii_lowercase()).collect();
    let mut used: HashSet<String> = reserved.iter().map(|n| n.to_ascii_lowercase()).collect();
    names.iter().map(|name| {
        if used.insert(name.to_ascii_lowercase()) { return name.to_string(); }
        let mut suffix = 2;
        loop {
            let unique = format!("{name}_{suffix}");
            let key    = unique.to_ascii_lowercase();
            // Leave the name of a later field or layer to its owner.
            if !originals.contains(&key) && used.insert(key) { return unique; }
            suffix += 1;
        }
    }).collect()
}

fn write_layer(db: &mut Db, layer: &Layer, table: &str) -> Result<()> {
    let geom_col = "geom";
    let (srs_id, org_name, org_code) = resolve_layer_srs_authority(db, layer)?;
    let gt_name = layer.geom_type.map(|g| g.as_str().to_ascii_uppercase())
                       .unwrap_or_else(|| "GEOMETRY".into());

    ensure_srs_row(db, layer, srs_id, &org_name, org_code)?;

    // GeoPackage reserves the primary key column name `fid` for row IDs.
    // Skip user schema fields with this name (case-insensitive) to avoid
    // duplicate-column DDL failures when writing layers.
    let schema_fields: Vec<(usize, &FieldDef)> = layer
        .schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, fd)| !fd.name.eq_ignore_ascii_case("fid"))
        .collect();
    let field_names: Vec<&str> = schema_fields.iter().map(|(_, fd)| fd.name.as_str()).collect();
    let columns = unique_names(&field_names, &[geom_col]);

    // CREATE TABLE for this layer
    let mut col_defs = format!("  fid INTEGER PRIMARY KEY,\n  {geom_col} BLOB");
    for ((_idx, fd), column) in schema_fields.iter().zip(&columns) {
        let sql_type = match fd.field_type {
            FieldType::Integer  => "INTEGER",
            FieldType::Float    => "REAL",
            FieldType::Boolean  => "INTEGER",
            FieldType::Blob     => "BLOB",
            _                   => "TEXT",
        };
        col_defs.push_str(&format!(",\n  {} {}", quote_identifier(column), sql_type));
    }
    let create_sql = format!("CREATE TABLE {} (\n{col_defs}\n)", quote_identifier(table));
    db.create_table(&create_sql)?;

    // Register in gpkg_geometry_columns
    db.insert("gpkg_geometry_columns", vec![
        SqlVal::Text(table.to_owned()),
        SqlVal::Text(geom_col.into()),
        SqlVal::Text(gt_name),
        SqlVal::Int(srs_id),
        SqlVal::Int(0), // z
        SqlVal::Int(0), // m
    ])?;

    // Register in gpkg_contents
    let mut bb_vals = [SqlVal::Null, SqlVal::Null, SqlVal::Null, SqlVal::Null];
    if let Some(bb) = layer.features.iter()
        .filter_map(|f| f.geometry.as_ref().and_then(|g| g.bbox()))
        .reduce(|mut a, b| { a.expand_to(&b); a })
    {
        bb_vals = [SqlVal::Real(bb.min_x), SqlVal::Real(bb.min_y),
                   SqlVal::Real(bb.max_x), SqlVal::Real(bb.max_y)];
    }

    db.insert("gpkg_contents", vec![
        SqlVal::Text(table.to_owned()),
        SqlVal::Text("features".into()),
        SqlVal::Text(table.to_owned()),
        SqlVal::Text(String::new()),
        SqlVal::Text("2024-01-01T00:00:00Z".into()),
        bb_vals[0].clone(), bb_vals[1].clone(), bb_vals[2].clone(), bb_vals[3].clone(),
        SqlVal::Int(srs_id),
    ])?;

    // Preserve explicit FIDs when all features carry strictly ascending positive
    // IDs (SQLite B-tree leaf appends require ascending rowids); if FIDs are
    // unique positive integers in arbitrary order, store them in the fid column.
    let strictly_ascending_fids = {
        let mut prev = 0u64;
        !layer.features.is_empty()
            && layer.features.iter().all(|f| {
                let ok = f.fid > prev && f.fid <= i64::MAX as u64;
                prev = f.fid;
                ok
            })
    };
    let unique_positive_fids = !strictly_ascending_fids && {
        let mut seen = std::collections::HashSet::with_capacity(layer.features.len());
        !layer.features.is_empty()
            && layer.features.iter().all(|f| {
                f.fid > 0 && f.fid <= i64::MAX as u64 && seen.insert(f.fid)
            })
    };

    // Insert feature rows
    for feat in &layer.features {
        let geom_blob = feat.geometry.as_ref()
            .map(|g| SqlVal::Blob(g.to_gpkg_wkb(srs_id as i32)))
            .unwrap_or(SqlVal::Null);

        let fid_col_val = if unique_positive_fids {
            SqlVal::Int(feat.fid as i64)
        } else {
            SqlVal::Null
        };
        let mut row: Vec<SqlVal> = vec![fid_col_val, geom_blob];

        for (idx, _fd) in &schema_fields {
            let sql_val = feat
                .attributes
                .get(*idx)
                .map(field_to_sqlval)
                .unwrap_or(SqlVal::Null);
            row.push(sql_val);
        }
        // Pad if feature has fewer attributes than expected filtered columns.
        while row.len() < 2 + schema_fields.len() {
            row.push(SqlVal::Null);
        }

        if strictly_ascending_fids {
            db.insert_with_rowid(table, feat.fid as i64, row)?;
        } else {
            db.insert(table, row)?;
        }
    }

    Ok(())
}

/// Extract the top-level `AUTHORITY["ORG","CODE"]` or WKT2 `ID["ORG",CODE]` from WKT.
fn parse_wkt_top_level_authority(wkt: &str) -> Option<(String, i64)> {
    // Walk to the final top-level child of the root WKT node (depth == 1).
    let bytes = wkt.as_bytes();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut last_match: Option<(String, i64)> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes {
            if b == b'[' {
                depth += 1;
            } else if b == b']' {
                depth = depth.saturating_sub(1);
            } else if depth == 1 {
                let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let prefix_len = if prev_is_ident {
                    None
                } else if bytes
                    .get(i..i + 10)
                    .is_some_and(|s| s.eq_ignore_ascii_case(b"AUTHORITY["))
                {
                    Some(10)
                } else if bytes
                    .get(i..i + 3)
                    .is_some_and(|s| s.eq_ignore_ascii_case(b"ID["))
                {
                    Some(3)
                } else {
                    None
                };
                if let Some(plen) = prefix_len {
                    let start = i + plen;
                    if let Some(close_rel) = bytes[start..].iter().position(|&c| c == b']') {
                        if let Ok(inner) = std::str::from_utf8(&bytes[start..start + close_rel]) {
                            let mut parts = inner.split(',');
                            if let (Some(org_raw), Some(code_raw)) = (parts.next(), parts.next()) {
                                let org = org_raw.trim().trim_matches('"').trim();
                                let code_str = code_raw.trim().trim_matches('"').trim();
                                if !org.is_empty() {
                                    if let Ok(code) = code_str.parse::<i64>() {
                                        last_match = Some((org.to_owned(), code));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    last_match
}

fn resolve_layer_srs_authority(db: &Db, layer: &Layer) -> Result<(i64, String, i64)> {
    if let Some(epsg) = layer.crs_epsg() {
        return Ok((epsg as i64, "EPSG".to_owned(), epsg as i64));
    }
    if let Some(wkt) = layer.crs_wkt() {
        if let Some((org, code)) = parse_wkt_top_level_authority(wkt) {
            if code > 0 {
                return Ok((code, org, code));
            }
        }
        // Custom WKT without a numeric authority: allocate a local srs_id >= 100_000.
        let mut local_id = 100_000i64;
        if let Ok(rows) = db.select_all_with_rowid("gpkg_spatial_ref_sys") {
            while rows.iter().any(|(rowid, row)| srs_row_id(*rowid, row) == local_id) {
                local_id += 1;
            }
        }
        return Ok((local_id, "NONE".to_owned(), local_id));
    }
    Ok((4326, "EPSG".to_owned(), 4326))
}

fn ensure_srs_row(
    db: &mut Db,
    layer: &Layer,
    srs_id: i64,
    organization: &str,
    org_coordsys_id: i64,
) -> Result<()> {
    if srs_id <= 0 || srs_row_exists(db, srs_id)? {
        return Ok(());
    }

    let is_epsg = organization.eq_ignore_ascii_case("EPSG") && org_coordsys_id > 0;
    let definition = layer
        .crs_wkt()
        .map(|w| w.to_owned())
        .or_else(|| is_epsg.then(|| crs::ogc_wkt_from_epsg(org_coordsys_id as u32)).flatten())
        .unwrap_or_else(|| "undefined".to_owned());
    let srs_name = if is_epsg {
        crs::crs_name_from_epsg(org_coordsys_id as u32)
            .unwrap_or_else(|| format!("EPSG:{org_coordsys_id}"))
    } else if !organization.eq_ignore_ascii_case("NONE") {
        format!("{organization}:{org_coordsys_id}")
    } else {
        format!("Custom SRS {srs_id}")
    };

    db.insert("gpkg_spatial_ref_sys", vec![
        SqlVal::Text(srs_name),
        SqlVal::Int(srs_id),
        SqlVal::Text(organization.to_owned()),
        SqlVal::Int(org_coordsys_id),
        SqlVal::Text(definition),
        SqlVal::Null,
    ])?;

    Ok(())
}

fn srs_row_exists(db: &Db, srs_id: i64) -> Result<bool> {
    let rows = db.select_all_with_rowid("gpkg_spatial_ref_sys")?;
    Ok(rows.iter().any(|(rowid, row)| srs_row_id(*rowid, row) == srs_id))
}

/// `srs_id` of a `gpkg_spatial_ref_sys` row. The GeoPackage spec declares it
/// `INTEGER PRIMARY KEY`, an alias of the rowid, so SQLite (and GDAL) store
/// NULL in the record and the id is the rowid. Tables this crate writes keep
/// it as an ordinary column.
fn srs_row_id(rowid: i64, row: &Row) -> i64 {
    row.get(1).and_then(|v| v.as_i64()).unwrap_or(rowid)
}

fn field_to_sqlval(v: &FieldValue) -> SqlVal {
    match v {
        FieldValue::Null        => SqlVal::Null,
        FieldValue::Integer(n)  => SqlVal::Int(*n),
        FieldValue::Float(n)    => SqlVal::Real(*n),
        FieldValue::Boolean(b)  => SqlVal::Int(*b as i64),
        FieldValue::Text(s) | FieldValue::Date(s) | FieldValue::DateTime(s) => SqlVal::Text(s.clone()),
        FieldValue::Blob(b)     => SqlVal::Blob(b.clone()),
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Tests
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::{FieldDef, FieldType};
    use crate::geometry::{Coord, Geometry, GeometryType};

    fn point_layer() -> Layer {
        let mut l = Layer::new("cities")
            .with_geom_type(GeometryType::Point)
            .with_epsg(4326);
        l.add_field(FieldDef::new("name",       FieldType::Text));
        l.add_field(FieldDef::new("population", FieldType::Integer));
        l.add_feature(
            Some(Geometry::point(-0.1278, 51.5074)),
            &[("name", "London".into()), ("population", 9_000_000i64.into())],
        ).unwrap();
        l.add_feature(
            Some(Geometry::point(2.3522, 48.8566)),
            &[("name", "Paris".into()), ("population", 2_100_000i64.into())],
        ).unwrap();
        l
    }

    fn polygon_layer() -> Layer {
        let mut l = Layer::new("regions").with_geom_type(GeometryType::Polygon).with_epsg(4326);
        l.add_field(FieldDef::new("region_id", FieldType::Integer));
        l.add_feature(
            Some(Geometry::polygon(
                vec![Coord::xy(0.,0.), Coord::xy(10.,0.), Coord::xy(10.,10.), Coord::xy(0.,10.)],
                vec![],
            )),
            &[("region_id", 42i64.into())],
        ).unwrap();
        l
    }

    fn large_point_layer(count: usize) -> Layer {
        let mut l = Layer::new("large_points")
            .with_geom_type(GeometryType::Point)
            .with_epsg(2958);
        l.add_field(FieldDef::new("name", FieldType::Text));
        l.add_field(FieldDef::new("id", FieldType::Integer));

        for i in 0..count {
            let x = 500_000.0 + (i as f64) * 0.5;
            let y = 4_820_000.0 + (i as f64) * 0.5;
            let name = format!("pt_{i:05}_{}", "x".repeat(96));
            l.add_feature(
                Some(Geometry::point(x, y)),
                &[("name", name.into()), ("id", (i as i64).into())],
            )
            .unwrap();
        }

        l
    }

    #[test]
    fn roundtrip_points() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("cities.gpkg");
        let l1   = point_layer();
        write(&l1, &path).unwrap();
        let l2 = read(&path).unwrap();
        assert_eq!(l2.len(), 2);
        if let Some(Geometry::Point(c)) = &l2[0].geometry {
            assert!((c.x - (-0.1278)).abs() < 1e-6);
        } else { panic!("expected Point"); }
    }

    #[test]
    fn attributes_preserved() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("cities.gpkg");
        write(&point_layer(), &path).unwrap();
        let l = read(&path).unwrap();
        let name = l[0].get(&l.schema, "name").unwrap();
        assert_eq!(name.as_str(), Some("London"));
        let pop  = l[0].get(&l.schema, "population").unwrap().as_i64();
        assert_eq!(pop, Some(9_000_000));
    }

    #[test]
    fn roundtrip_polygon() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("regions.gpkg");
        write(&polygon_layer(), &path).unwrap();
        let l = read(&path).unwrap();
        assert_eq!(l.len(), 1);
        assert!(matches!(l[0].geometry, Some(Geometry::Polygon { .. })));
    }

    #[test]
    fn list_layers_works() {
        let dir   = tempfile::tempdir().unwrap();
        let path  = dir.path().join("multi.gpkg");
        write_layers(&[&point_layer(), &polygon_layer()], &path).unwrap();
        let names = list_layers(&path).unwrap();
        assert!(names.contains(&"cities".to_owned()));
        assert!(names.contains(&"regions".to_owned()));
    }

    #[test]
    fn read_named_layer() {
        let dir   = tempfile::tempdir().unwrap();
        let path  = dir.path().join("multi.gpkg");
        write_layers(&[&point_layer(), &polygon_layer()], &path).unwrap();
        let l = read_layer(&path, "regions").unwrap();
        assert_eq!(l.len(), 1);
    }

    /// A one-point layer whose fields hold their own position as the value.
    fn layer_with_fields(layer_name: &str, field_names: &[&str]) -> Layer {
        let mut l = Layer::new(layer_name).with_geom_type(GeometryType::Point).with_epsg(4326);
        for name in field_names {
            l.add_field(FieldDef::new(*name, FieldType::Integer));
        }
        l.push(Feature {
            fid: 1,
            geometry: Some(Geometry::point(1.0, 2.0)),
            attributes: (0..field_names.len()).map(|i| FieldValue::Integer(i as i64)).collect(),
        });
        l
    }

    fn assert_fields(l: &Layer, expected: &[&str]) {
        let names: Vec<&str> = l.schema.fields().iter().map(|fd| fd.name.as_str()).collect();
        assert_eq!(names, expected);
        let values: Vec<Option<i64>> = l[0].attributes.iter().map(|v| v.as_i64()).collect();
        assert_eq!(values, (0..expected.len()).map(|i| Some(i as i64)).collect::<Vec<_>>());
        assert!(matches!(l[0].geometry, Some(Geometry::Point(_))));
    }

    #[test]
    fn names_are_written_as_quoted_identifiers() {
        let dir   = tempfile::tempdir().unwrap();
        let path  = dir.path().join("names.gpkg");
        let table = r#"Land (cover), "2024""#;
        let names = ["order", "primary", "Land Use", "x, y", r#"5" pipe"#, "area (m2)", "[a]", "", "a,\n  b", "last"];
        write(&layer_with_fields(table, &names), &path).unwrap();

        // SQLite refuses the whole file when a reserved word is not quoted.
        let bytes = std::fs::read(&path).unwrap();
        let text  = String::from_utf8_lossy(&bytes);
        assert!(text.contains(r#"CREATE TABLE "Land (cover), ""2024""" ("#));
        assert!(text.contains(r#""order" INTEGER"#));
        assert!(text.contains(r#""5"" pipe" INTEGER"#));

        assert_eq!(list_layers(&path).unwrap(), [table]);
        assert_fields(&read(&path).unwrap(), &names);
    }

    #[test]
    fn clashing_field_names_are_made_unique() {
        let dir   = tempfile::tempdir().unwrap();
        let path  = dir.path().join("fields.gpkg");
        write(&layer_with_fields("t", &["name", "Name", "NAME", "name_2", "Geom"]), &path).unwrap();
        assert_fields(&read(&path).unwrap(), &["name", "Name_3", "NAME_4", "name_2", "Geom_2"]);
    }

    #[test]
    fn clashing_layer_names_are_made_unique() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("layers.gpkg");
        let a = layer_with_fields("roads", &["a"]);
        let b = layer_with_fields("Roads", &["b"]);
        let c = layer_with_fields("gpkg_contents", &["c"]);
        write_layers(&[&a, &b, &c], &path).unwrap();
        assert_eq!(list_layers(&path).unwrap(), ["roads", "Roads_2", "_gpkg_contents"]);
        assert_fields(&read_layer(&path, "Roads_2").unwrap(), &["b"]);
        assert_fields(&read_layer(&path, "_gpkg_contents").unwrap(), &["c"]);
    }

    #[test]
    fn reserved_layer_name_prefixes_get_an_underscore() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("internal.gpkg");
        let a = layer_with_fields("SQLite_master", &["a"]);
        let b = layer_with_fields("sqlite_stat1", &["b"]);
        let c = layer_with_fields("_sqlite_stat1", &["c"]);
        let d = layer_with_fields("sqlite", &["d"]);
        let e = layer_with_fields("GPKG_extensions", &["e"]);
        let f = layer_with_fields("gpkgext_relations", &["f"]);
        write_layers(&[&a, &b, &c, &d, &e, &f], &path).unwrap();
        assert_eq!(list_layers(&path).unwrap(), [
            "_SQLite_master", "_sqlite_stat1", "_sqlite_stat1_2", "sqlite", "_GPKG_extensions", "_gpkgext_relations",
        ]);
        assert_fields(&read_layer(&path, "_SQLite_master").unwrap(), &["a"]);
        assert_fields(&read_layer(&path, "_sqlite_stat1_2").unwrap(), &["c"]);
    }

    #[test]
    fn a_nul_in_a_name_is_an_error_and_keeps_the_old_file() {
        let dir  = tempfile::tempdir().unwrap();
        let path = dir.path().join("nul.gpkg");
        let good = layer_with_fields("good", &["a"]);
        write(&good, &path).unwrap();
        for bad in [layer_with_fields("my\0 layer", &["a"]), layer_with_fields("t", &["a", "b\0"])] {
            assert!(matches!(write(&bad, &path), Err(GeoError::GpkgSchema(_))));
            assert!(matches!(write_layers(&[&good, &bad], &path), Err(GeoError::GpkgSchema(_))));
        }
        assert_eq!(list_layers(&path).unwrap(), ["good"]);
    }

    #[test]
    fn preserves_non_default_epsg_and_wkt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mercator.gpkg");

        let mut layer = Layer::new("mercator_pts")
            .with_geom_type(GeometryType::Point)
            .with_epsg(3857);
        layer.add_field(FieldDef::new("name", FieldType::Text));
        layer.add_feature(
            Some(Geometry::point(0.0, 0.0)),
            &[("name", "origin".into())],
        ).unwrap();

        write(&layer, &path).unwrap();
        let out = read(&path).unwrap();

        assert_eq!(out.crs_epsg(), Some(3857));
        assert!(out.crs_wkt().map(|w| !w.trim().is_empty()).unwrap_or(false));
    }

    #[test]
    fn large_end_to_end_roundtrip_preserves_all_features() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large_points.gpkg");
        let expected = 5000usize;

        let layer = large_point_layer(expected);
        write(&layer, &path).unwrap();

        let out = read(&path).unwrap();
        assert_eq!(out.len(), expected);

        let out_named = read_layer(&path, "large_points").unwrap();
        assert_eq!(out_named.len(), expected);

        let db = Db::from_bytes(std::fs::read(&path).unwrap()).unwrap();
        let rows = db.select_all("large_points").unwrap();
        assert_eq!(rows.len(), expected);
    }

    #[test]
    fn real_mississauga_parcel_fixture_decodes_when_enabled() {
        let enabled = std::env::var("WBVECTOR_REAL_MISSISSAUGA_GPKG_SMOKE")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !enabled {
            println!(
                "Skipping wbvector Mississauga GeoPackage smoke (set WBVECTOR_REAL_MISSISSAUGA_GPKG_SMOKE=1)"
            );
            return;
        }

        let path = std::env::var("WBVECTOR_REAL_MISSISSAUGA_GPKG")
            .expect("WBVECTOR_REAL_MISSISSAUGA_GPKG must point to the Mississauga parcel fixture");
        assert!(std::fs::metadata(&path).is_ok(), "fixture path does not exist: {}", path);

        let db = Db::from_bytes(std::fs::read(&path).unwrap()).unwrap();
        let rows = db.select_all("Parcel").unwrap();
        let rows_with_rowid = db.select_all_with_rowid("Parcel").unwrap();
        assert!(!rows.is_empty(), "expected Parcel table rows");

        assert!(rows_with_rowid[0].0 > 0, "expected positive rowid for first Parcel row");
        assert!(matches!(rows[0][0], SqlVal::Null), "expected FID payload placeholder to be NULL");

        let first_blob = rows[0][1]
            .as_blob()
            .expect("expected second Parcel column to be geometry blob");
        let (geom, srs) = Geometry::from_gpkg_wkb(first_blob)
            .expect("expected first GeoPackage geometry blob to decode");
        assert_eq!(srs, 3857, "expected EPSG:3857 in first Mississauga geometry blob");
        assert!(
            matches!(geom, Geometry::Polygon { .. } | Geometry::MultiPolygon(_)),
            "expected polygonal geometry from Mississauga blob"
        );

        let layer = read(&path).unwrap();
        let decoded_geometries = layer.features.iter().filter(|f| f.geometry.is_some()).count();
        assert!(decoded_geometries > 0, "expected at least one decoded geometry in layer read");
        assert!(layer.features[0].fid > 0, "expected rowid-backed feature fid");

        // Verify that decoded MultiPolygon rings have non-zero shoelace area.
        let areas_nonzero = layer.features.iter().take(100).filter(|f| {
            match &f.geometry {
                Some(Geometry::MultiPolygon(polys)) => polys.iter().any(|(ext, _)| {
                    ext.signed_area().abs() > 0.0
                }),
                Some(Geometry::Polygon { exterior, .. }) => exterior.signed_area().abs() > 0.0,
                _ => false,
            }
        }).count();
        assert!(
            areas_nonzero > 0,
            "expected at least one decoded Mississauga parcel to have non-zero shoelace area"
        );

        println!(
            "✓ wbvector Mississauga smoke decoded {} / {} geometries, {} / 100 sampled have non-zero area",
            decoded_geometries,
            layer.features.len(),
            areas_nonzero
        );
    }

    #[test]
    fn gpkg_preserves_non_epsg_authority_and_explicit_fids() {
        let esri_wkt = concat!(
            r#"PROJCS["USA_Contiguous_Albers_Equal_Area_Conic","#,
            r#"GEOGCS["GCS_North_American_1983",DATUM["D_North_American_1983","#,
            r#"SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],"#,
            r#"UNIT["Degree",0.0174532925199433]],PROJECTION["Albers"],"#,
            r#"PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],"#,
            r#"PARAMETER["Central_Meridian",-96.0],PARAMETER["Standard_Parallel_1",29.5],"#,
            r#"PARAMETER["Standard_Parallel_2",45.5],PARAMETER["Latitude_Of_Origin",37.5],"#,
            r#"UNIT["Meter",1.0],AUTHORITY["ESRI","102003"]]"#
        );
        let mut layer = Layer::new("esri_albers")
            .with_geom_type(GeometryType::Point)
            .with_crs_wkt(esri_wkt);
        layer.add_field(FieldDef::new("label", FieldType::Text));
        layer.push(Feature {
            fid: 42,
            geometry: Some(Geometry::point(1000.0, 2000.0)),
            attributes: vec![FieldValue::Text("albers".into())],
        });

        let bytes = to_bytes(&layer).expect("gpkg to_bytes");
        let db = Db::from_bytes(bytes.clone()).expect("sqlite parse");
        let srs_rows = db.select_all("gpkg_spatial_ref_sys").expect("srs rows");
        assert!(
            srs_rows.iter().any(|r| {
                r.get(2).and_then(|v| v.as_str()) == Some("ESRI")
                    && r.get(3).and_then(|v| v.as_i64()) == Some(102003)
            }),
            "expected ESRI:102003 row in gpkg_spatial_ref_sys"
        );

        let rt = from_bytes(bytes).expect("gpkg from_bytes");
        assert_eq!(rt.crs_epsg(), None, "ESRI:102003 must not be mislabeled as EPSG:102003");
        assert!(
            rt.crs_wkt().is_some_and(|w| w.contains("USA_Contiguous_Albers_Equal_Area_Conic")),
            "WKT definition must be preserved"
        );
        assert_eq!(rt.features.len(), 1);
        assert_eq!(rt.features[0].fid, 42, "explicit feature FID should round-trip");

        // Non-ASCII WKT must not panic in top-level authority extraction.
        let non_ascii_wkt = r#"PROJCS["Réseau Géodésique",GEOGCS["RGF93"],AUTHORITY["IGNF","310024001"]]"#;
        assert_eq!(
            parse_wkt_top_level_authority(non_ascii_wkt),
            Some(("IGNF".to_owned(), 310024001))
        );
    }
}
