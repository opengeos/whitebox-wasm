use std::fs;
use tempfile::tempdir;
use wbraster::formats::geotiff;
use wbraster::raster::{values_match_nodata, DataType, Raster, RasterConfig};

#[test]
fn multiband_geotiff_single_pass_roundtrip_and_f32_nodata() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("multi.tif");
    let cols = 8usize;
    let rows = 6usize;
    let bands = 3usize;
    let mut vals = Vec::with_capacity(cols * rows * bands);
    for b in 0..bands {
        for r in 0..rows {
            for c in 0..cols {
                vals.push((b * 1000 + r * 10 + c) as f64);
            }
        }
    }
    let cfg = RasterConfig {
        cols,
        rows,
        bands,
        x_min: 0.0,
        y_min: 0.0,
        cell_size: 1.0,
        cell_size_y: Some(1.0),
        nodata: -9999.0,
        data_type: DataType::U16,
        ..Default::default()
    };
    let raster = Raster::from_data(cfg, vals.clone()).unwrap();
    geotiff::write(&raster, path.to_str().unwrap()).unwrap();

    let rt = geotiff::read(path.to_str().unwrap()).unwrap();
    assert_eq!(rt.bands, 3);
    assert_eq!(rt.rows, rows);
    assert_eq!(rt.cols, cols);
    for b in 0..bands {
        for r in 0..rows {
            for c in 0..cols {
                let expected = (b * 1000 + r * 10 + c) as f64;
                assert_eq!(rt.get(b as isize, r as isize, c as isize), expected);
            }
        }
    }

    // Float32 NoData sentinel parsed as f64 matches stored f32 value
    let nd_f64 = -3.4028235e38_f64;
    let stored_f32_as_f64 = (-3.4028235e38_f32) as f64;
    assert!(values_match_nodata(stored_f32_as_f64, nd_f64, DataType::F32));
    assert!(!values_match_nodata(12.5, nd_f64, DataType::F32));
}

#[test]
fn zarr_v2_3d_single_band_and_padded_boundary_chunk() {
    let dir = tempdir().unwrap();
    let zdir = dir.path().join("single_band_3d.zarr");
    fs::create_dir_all(&zdir).unwrap();

    // Shape [1, 3, 3] with chunk shape [1, 2, 2]: boundary chunks are padded to 2x2 (16 bytes each)
    let zarray = r#"{
        "zarr_format": 2,
        "shape": [1, 3, 3],
        "chunks": [1, 2, 2],
        "dtype": "<f4",
        "compressor": null,
        "fill_value": -9999.0,
        "order": "C",
        "filters": null
    }"#;
    fs::write(zdir.join(".zarray"), zarray).unwrap();
    fs::write(zdir.join(".zattrs"), r#"{"nodata": -9999.0}"#).unwrap();

    let write_chunk = |name: &str, vals: [f32; 4]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(zdir.join(name), bytes).unwrap();
    };
    write_chunk("0.0.0", [1.0, 2.0, 4.0, 5.0]);
    write_chunk("0.0.1", [3.0, 0.0, 6.0, 0.0]);
    write_chunk("0.1.0", [7.0, 8.0, 0.0, 0.0]);
    write_chunk("0.1.1", [9.0, 0.0, 0.0, 0.0]);

    let r = wbraster::formats::zarr::read(zdir.to_str().unwrap()).unwrap();
    assert_eq!((r.bands, r.rows, r.cols), (1, 3, 3));
    assert_eq!(r.get(0, 0, 0), 1.0);
    assert_eq!(r.get(0, 0, 2), 3.0);
    assert_eq!(r.get(0, 2, 0), 7.0);
    assert_eq!(r.get(0, 2, 2), 9.0);
}

#[test]
fn zarr_v3_3d_single_band_and_padded_boundary_chunk() {
    let dir = tempdir().unwrap();
    let zdir = dir.path().join("single_band_3d_v3.zarr");
    fs::create_dir_all(zdir.join("c/0/0")).unwrap();
    fs::create_dir_all(zdir.join("c/0/1")).unwrap();

    let zarr_json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 3, 3],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": -9999.0,
        "attributes": {"nodata": -9999.0}
    }"#;
    fs::write(zdir.join("zarr.json"), zarr_json).unwrap();

    let write_chunk = |rel: &str, vals: [f32; 4]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(zdir.join(rel), bytes).unwrap();
    };
    write_chunk("c/0/0/0", [1.0, 2.0, 4.0, 5.0]);
    write_chunk("c/0/0/1", [3.0, 0.0, 6.0, 0.0]);
    write_chunk("c/0/1/0", [7.0, 8.0, 0.0, 0.0]);
    write_chunk("c/0/1/1", [9.0, 0.0, 0.0, 0.0]);

    let r = wbraster::formats::zarr::read(zdir.to_str().unwrap()).unwrap();
    assert_eq!((r.bands, r.rows, r.cols), (1, 3, 3));
    assert_eq!(r.get(0, 0, 0), 1.0);
    assert_eq!(r.get(0, 0, 2), 3.0);
    assert_eq!(r.get(0, 2, 2), 9.0);
}

#[test]
fn hfa_invalid_header_errors_without_shelling_out() {
    let dir = tempdir().unwrap();
    let bad = dir.path().join("bad.img");
    fs::write(&bad, b"NOT_AN_HFA_FILE_00000000000000000000000000").unwrap();
    assert!(wbraster::formats::hfa::read(bad.to_str().unwrap()).is_err());
}

#[test]
fn band_view_is_nodata_matches_raster_f32_semantics() {
    let cfg = RasterConfig {
        cols: 2,
        rows: 1,
        bands: 1,
        x_min: 0.0,
        y_min: 0.0,
        cell_size: 1.0,
        nodata: -9999.9,
        data_type: DataType::F32,
        ..Default::default()
    };
    let r = Raster::from_data_native(cfg, wbraster::raster::RasterData::F32(vec![-9999.9f32, 42.5f32])).unwrap();
    let view = r.band_view(0);
    let stored_nd = view.get(0, 0);
    assert!(r.is_nodata(stored_nd));
    assert!(view.is_nodata(stored_nd));
    assert!(!view.is_nodata(view.get(0, 1)));
}
