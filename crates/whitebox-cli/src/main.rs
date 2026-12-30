//! WASI runner for whitebox_next_gen tools, operating on regular files.
//!
//! Build:    cargo build -p whitebox-cli --target wasm32-wasip1 --release
//! List:     wasmtime run whitebox.wasm -- list
//! Describe: wasmtime run whitebox.wasm -- describe slope
//! Catalog:  wasmtime run whitebox.wasm -- catalog
//! Run:      wasmtime run --dir DATA::/work whitebox.wasm -- \
//!               slope --input=/work/dem.tif --output=/work/slope.tif --units=degrees
//!
//! The tools read and write rasters by path; under WASI those paths resolve to
//! real files in the host directories mapped with `--dir`.
use std::collections::BTreeMap;
use serde_json::{json, Value};
use wbtools_oss::tools::tool_param_schemas;
use wbtools_oss::{register_default_tools, ToolRegistry};
use wbcore::{
    manifest_with_io_schema_json, AllowAllCapabilities, ProgressEvent, RecordingProgressSink,
    ToolContext, ToolParamSchema, ToolScalarKind,
};

fn parse_value(s: &str) -> Value {
    if let Ok(i) = s.parse::<i64>() {
        return Value::from(i);
    }
    if let Ok(f) = s.parse::<f64>() {
        if f.is_finite() {
            return Value::from(f);
        }
    }
    match s {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ => Value::String(s.to_string()),
    }
}

fn parse_value_for_schema(s: &str, schema: Option<&ToolParamSchema>) -> Value {
    match schema {
        Some(ToolParamSchema::String)
        | Some(ToolParamSchema::Enum(_))
        | Some(ToolParamSchema::Field(_))
        | Some(ToolParamSchema::Output(_)) => Value::String(s.to_string()),
        Some(ToolParamSchema::Input(inp)) => match inp.mode {
            wbcore::ToolInputMode::ExistingOrNumber => {
                if let Ok(i) = s.parse::<i64>() {
                    Value::from(i)
                } else if let Ok(f) = s.parse::<f64>() {
                    if f.is_finite() {
                        Value::from(f)
                    } else {
                        Value::String(s.to_string())
                    }
                } else {
                    Value::String(s.to_string())
                }
            }
            _ => Value::String(s.to_string()),
        },
        Some(ToolParamSchema::Bool) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Value::Bool(true),
            "false" | "0" | "no" => Value::Bool(false),
            _ => Value::String(s.to_string()),
        },
        Some(ToolParamSchema::Scalar { scalar }) => match scalar {
            ToolScalarKind::Integer => s
                .parse::<i64>()
                .map(Value::from)
                .unwrap_or_else(|_| parse_value(s)),
            ToolScalarKind::Float => s
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(Value::from)
                .unwrap_or_else(|| Value::String(s.to_string())),
        },
        None => parse_value(s),
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let mut reg = ToolRegistry::new();
    register_default_tools(&mut reg);

    let cmd = argv.get(1).map(|s| s.as_str()).unwrap_or("list");
    if cmd == "list" {
        let mut ids: Vec<String> = reg.list().into_iter().map(|m| m.id.to_string()).collect();
        ids.sort();
        println!("{} tools:", ids.len());
        for id in ids {
            println!("  {id}");
        }
        return;
    }
    if cmd == "help" {
        if let Some(id) = argv.get(2) {
            for m in reg.list() {
                if m.id == id.as_str() {
                    println!("{}: {}", m.id, m.display_name);
                }
            }
        }
        return;
    }
    if cmd == "describe" {
        let Some(id) = argv.get(2) else {
            eprintln!("ERROR: describe requires a tool id");
            std::process::exit(1);
        };
        if let Some(manifest) = reg.manifests().into_iter().find(|m| m.id == *id) {
            let mut doc = manifest_with_io_schema_json(&manifest);
            if let Some(schemas) = tool_param_schemas(&manifest.id) {
                if let Some(obj) = doc.as_object_mut() {
                    obj.insert("param_schemas".to_string(), json!(schemas));
                }
            }
            println!("{}", doc);
            return;
        }
        eprintln!("ERROR: unknown tool '{id}'");
        std::process::exit(1);
    }
    if cmd == "catalog" {
        let mut manifests = reg.manifests();
        manifests.sort_by(|a, b| a.id.cmp(&b.id));
        let catalog: Vec<Value> = manifests
            .iter()
            .map(|m| {
                let mut doc = manifest_with_io_schema_json(m);
                if let Some(schemas) = tool_param_schemas(&m.id) {
                    if let Some(obj) = doc.as_object_mut() {
                        obj.insert("param_schemas".to_string(), json!(schemas));
                    }
                }
                doc
            })
            .collect();
        println!("{}", Value::Array(catalog));
        return;
    }

    // cmd is a tool id; remaining args are --key=value parsed with schema awareness
    let schemas = tool_param_schemas(cmd);
    let mut args: BTreeMap<String, Value> = BTreeMap::new();
    for a in &argv[2..] {
        let kv = a.strip_prefix("--").unwrap_or(a);
        if let Some((k, v)) = kv.split_once('=') {
            let schema = schemas.as_ref().and_then(|map| map.get(k));
            args.insert(k.to_string(), parse_value_for_schema(v, schema));
        } else {
            args.insert(kv.to_string(), Value::Bool(true));
        }
    }

    let progress = RecordingProgressSink::new();
    let caps = AllowAllCapabilities;
    let result = {
        let ctx = ToolContext {
            progress: &progress,
            capabilities: &caps,
        };
        reg.run(cmd, &args, &ctx)
    };

    // Surface the tool's own progress messages: the recording sink previously
    // captured them and they were silently dropped, which hid operational
    // notes like topology_rule_autofix's "dry_run defaulted to true" hint.
    for event in progress.take_events() {
        if let ProgressEvent::Info(msg) = event {
            println!("{msg}");
        }
    }

    match result {
        Ok(run_res) => {
            if !run_res.outputs.is_empty() {
                if let Ok(serialized) = serde_json::to_string(&run_res.outputs) {
                    println!("OUTPUTS_JSON:{serialized}");
                }
            }
            println!("OK: tool '{cmd}' completed");
        }
        Err(e) => {
            eprintln!("ERROR running '{cmd}': {e:?}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_value_keeps_non_finite_tokens_as_strings() {
        for tok in ["nan", "NaN", "inf", "-inf", "infinity", "+inf"] {
            assert_eq!(parse_value(tok), Value::String(tok.to_string()), "token {tok}");
        }
        assert_eq!(parse_value("42"), Value::from(42));
        assert_eq!(parse_value("3.5"), Value::from(3.5));
        assert_eq!(parse_value("true"), Value::Bool(true));
        assert_eq!(parse_value("false"), Value::Bool(false));
        assert_eq!(parse_value("degrees"), Value::String("degrees".to_string()));
    }

    #[test]
    fn parse_value_for_schema_preserves_numeric_strings_when_string_expected() {
        assert_eq!(
            parse_value_for_schema("0042", Some(&ToolParamSchema::String)),
            Value::String("0042".to_string())
        );
        assert_eq!(
            parse_value_for_schema("42", Some(&ToolParamSchema::scalar_integer())),
            Value::from(42)
        );
        assert_eq!(
            parse_value_for_schema("yes", Some(&ToolParamSchema::bool())),
            Value::Bool(true)
        );
    }
}
