//! Spec-compliant Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
//!
//! Keeps a single stateful [`LuminarsEngine`] alive across the entire AI Agent session
//! so repeated `apply_recipe` preview iterations hit the in-memory `AssetCache`.

use luminars_core::Recipe;
use luminars_service::{
    ApplyRequest, BatchExportRequest, ImportXmpRequest, LuminarsEngine, MatchColorRequest,
    PortraitEditRequest, RollbackRequest,
};
use schemars::schema_for;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: String,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct InspectArgs {
    image_path: PathBuf,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ValidateRecipeArgs {
    recipe: Recipe,
}

pub async fn run_mcp_stdio(engine: LuminarsEngine) -> Result<(), Box<dyn std::error::Error>> {
    tracing::info!(
        render_backend = engine.render_backend_name(),
        vision_backend = engine.vision_backend_name(),
        "Luminars MCP stdio server ready"
    );

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin).lines();

    while let Some(line) = reader.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let resp = JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("Parse error: {err}"),
                    }),
                };
                write_response(&mut stdout, &resp).await?;
                continue;
            }
        };

        // Notifications have no `id` and must not receive a JSON-RPC response.
        let Some(id) = req.id else {
            continue;
        };

        let resp = handle_request(&engine, id, &req.method, req.params);
        write_response(&mut stdout, &resp).await?;
    }

    Ok(())
}

async fn write_response(
    stdout: &mut tokio::io::Stdout,
    resp: &JsonRpcResponse,
) -> std::io::Result<()> {
    let mut bytes = serde_json::to_vec(resp).expect("JSON-RPC serialization cannot fail");
    bytes.push(b'\n');
    stdout.write_all(&bytes).await?;
    stdout.flush().await
}

fn negotiate_protocol_version(params: &Value) -> &'static str {
    if let Some(requested) = params.get("protocolVersion").and_then(|v| v.as_str()) {
        for &supported in SUPPORTED_PROTOCOL_VERSIONS {
            if supported == requested {
                return supported;
            }
        }
    }
    DEFAULT_PROTOCOL_VERSION
}

fn handle_request(engine: &LuminarsEngine, id: Value, method: &str, params: Value) -> JsonRpcResponse {
    match method {
        "initialize" => {
            let negotiated = negotiate_protocol_version(&params);
            ok_resp(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "luminars",
                        "title": "Luminars Portrait Engine MCP",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
        }
        "ping" => ok_resp(id, json!({})),
        "tools/list" => ok_resp(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(engine, id, params),
        _ => err_resp(id, -32601, format!("Method not found: {method}")),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "inspect_image",
            "description": "Analyze a portrait or photo in linear/Lab color space. Returns dimensions, highlight/shadow clipping ratios, global & skin-region CIE Lab telemetry, hair_coverage_ratio, blemish candidate counts, and actionable retouching hints. Also warms the engine's proxy & semantic mask cache.",
            "inputSchema": serde_json::to_value(schema_for!(InspectArgs)).unwrap()
        },
        {
            "name": "apply_recipe",
            "description": "Render a declarative Luminars Recipe JSON onto an image. Use preview_mode=true and side_by_side_compare=true for aligned visual review. For hair edits, check hair_coverage_ratio first and review the hairline. Check portrait_quality warnings, dark-feature lift and local contrast before export. No metrics means insufficient evidence, not a pass.",
            "inputSchema": serde_json::to_value(schema_for!(ApplyRequest)).unwrap()
        },
        {
            "name": "match_color",
            "description": "Transfer the color palette, tone curve, and visual mood from a reference photograph onto a source photograph ('大师追色'). Uses ONNX Neural AdaLUT / Style-Transfer distillation when available (or OkLab 3D Sliced Wasserstein Optimal Transport with Dual-Domain Portrait Matching), bakes an Adobe .cube 3D LUT with portrait skin-hue protection, returns an editable Recipe JSON + reference style summary, and optionally renders a preview or Before|After comparison.",
            "inputSchema": serde_json::to_value(schema_for!(MatchColorRequest)).unwrap()
        },
        {
            "name": "import_xmp",
            "description": "Import an Adobe Lightroom / Camera Raw `.xmp` Preset (Basic tone, 8-band HSL, RGB/channel curves, 3-way color grading, camera primary calibration, grain) and/or Creative Profile (decoding embedded 16-bit `crs:RGBTable` 3D LUTs into standard sRGB `.cube`). Automatically links sibling companion profiles by UUID, optionally exports `.cube` + `Recipe` JSON, and can immediately render a preview.",
            "inputSchema": serde_json::to_value(schema_for!(ImportXmpRequest)).unwrap()
        },
        {
            "name": "batch_export",
            "description": "Apply a validated Recipe in parallel across a list of full-resolution photos from the same shoot. Semantic skin masks and facial anchors are computed per image automatically.",
            "inputSchema": serde_json::to_value(schema_for!(BatchExportRequest)).unwrap()
        },
        {
            "name": "get_recipe_schema",
            "description": "Return the full JSON Schema for a Luminars Recipe, including valid parameter ranges and documentation.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "validate_recipe",
            "description": "Validate a candidate Recipe JSON against schema version and parameter bounds without running a render.",
            "inputSchema": serde_json::to_value(schema_for!(ValidateRecipeArgs)).unwrap()
        },
        {
            "name": "list_models",
            "description": "Inspect ONNX Runtime feature availability, configured hardware Execution Provider, active vision backend, and local SegFormer-B2/ViTMatte-B/BiSeNet/FaceMesh/BlazeFace/YOLOv8-Pose/AdaLUT model availability & SHA256 status.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "inspect_portrait",
            "description": "Run or retrieve cached subject-level portrait analysis for an image. Returns stable subject_ids (face_0, face_1, ...), face bboxes, quality metrics, per-subject and global capabilities, missing capabilities, and current session recipe/revision without mutating state.",
            "inputSchema": serde_json::to_value(schema_for!(InspectArgs)).unwrap(),
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "preview_portrait_edit",
            "description": "Preview a subject-level or global portrait edit without committing a session revision. Returns structured diff (changed_subjects, changed_paths), warnings, and preview artifact path.",
            "inputSchema": serde_json::to_value(schema_for!(PortraitEditRequest)).unwrap(),
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "apply_portrait_edit",
            "description": "Commit a subject-level or global portrait edit as a transactional revision snapshot. Supports merging per-subject overrides by subject_id and returns a rollback.snapshot_id for safe undo.",
            "inputSchema": serde_json::to_value(schema_for!(PortraitEditRequest)).unwrap(),
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "rollback_portrait_edit",
            "description": "Restore an image's session recipe to a previous revision_id (or 'initial') and optionally re-render the restored state.",
            "inputSchema": serde_json::to_value(schema_for!(RollbackRequest)).unwrap(),
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "list_portrait_history",
            "description": "List all committed portrait edit revision snapshots for an image in chronological order.",
            "inputSchema": serde_json::to_value(schema_for!(InspectArgs)).unwrap(),
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "list_content_assets",
            "description": "List licensed, SHA-256 versioned 2D makeup and portrait content assets (lipstick, blush, eyeshadow) that can be referenced by content_id in a Recipe.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
        }
    ])
}

fn handle_tool_call(engine: &LuminarsEngine, id: Value, params: Value) -> JsonRpcResponse {
    let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
        return err_resp(id, -32602, "Missing tool name".into());
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    let outcome: Result<Value, String> = match name {
        "inspect_image" => serde_json::from_value::<InspectArgs>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .inspect_image(&a.image_path)
                    .map_err(|e| e.to_string())
                    .and_then(|rep| serde_json::to_value(rep).map_err(|e| e.to_string()))
            }),
        "apply_recipe" => serde_json::from_value::<ApplyRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .apply_recipe(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "match_color" => serde_json::from_value::<MatchColorRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .match_color(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "import_xmp" => serde_json::from_value::<ImportXmpRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .import_xmp(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "batch_export" => serde_json::from_value::<BatchExportRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .batch_export(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "get_recipe_schema" => Ok(Recipe::json_schema()),
        "validate_recipe" => serde_json::from_value::<ValidateRecipeArgs>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                a.recipe
                    .validate()
                    .map(|_| json!({ "valid": true }))
                    .map_err(|e| e.to_string())
            }),
        "list_models" => serde_json::to_value(engine.model_status()).map_err(|e| e.to_string()),
        "inspect_portrait" => serde_json::from_value::<InspectArgs>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .inspect_portrait(&a.image_path)
                    .map_err(|e| e.to_string())
                    .and_then(|rep| serde_json::to_value(rep).map_err(|e| e.to_string()))
            }),
        "preview_portrait_edit" => serde_json::from_value::<PortraitEditRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .preview_portrait_edit(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "apply_portrait_edit" => serde_json::from_value::<PortraitEditRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .apply_portrait_edit(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "rollback_portrait_edit" => serde_json::from_value::<RollbackRequest>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                engine
                    .rollback_portrait_edit(&a)
                    .map_err(|e| e.to_string())
                    .and_then(|res| serde_json::to_value(res).map_err(|e| e.to_string()))
            }),
        "list_portrait_history" => serde_json::from_value::<InspectArgs>(args)
            .map_err(|e| format!("Invalid arguments: {e}"))
            .and_then(|a| {
                serde_json::to_value(engine.list_portrait_history(&a.image_path))
                    .map_err(|e| e.to_string())
            }),
        "list_content_assets" => {
            serde_json::to_value(engine.content_catalog()).map_err(|e| e.to_string())
        }
        other => return err_resp(id, -32602, format!("Unknown tool: {other}")),
    };

    match outcome {
        Ok(payload) => ok_resp(
            id,
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }],
                "structuredContent": payload,
                "isError": false
            }),
        ),
        Err(msg) => {
            let structured_err = classify_tool_error(&msg);
            ok_resp(
                id,
                json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&structured_err).unwrap_or(msg)
                    }],
                    "structuredContent": structured_err,
                    "isError": true
                }),
            )
        }
    }
}

fn classify_tool_error(msg: &str) -> Value {
    let (code, retryable) = if msg.starts_with("Invalid arguments:") {
        ("invalid_arguments", false)
    } else if msg.contains("revision_conflict:") {
        ("revision_conflict", true)
    } else if msg.contains("unknown revision_id") {
        ("revision_not_found", false)
    } else if msg.contains("No such file") || msg.contains("not found") {
        ("image_not_found", false)
    } else if msg.contains("invalid recipe") || msg.contains("must be within") {
        ("invalid_recipe", false)
    } else {
        ("internal_error", true)
    };
    json!({
        "code": code,
        "message": msg,
        "retryable": retryable
    })
}

fn ok_resp(id: Value, result: Value) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: Some(result),
        error: None,
    }
}

fn err_resp(id: Value, code: i32, message: String) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: None,
        error: Some(JsonRpcError { code, message }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_negotiates_protocol_version_and_classifies_errors() {
        assert_eq!(
            negotiate_protocol_version(&json!({ "protocolVersion": "2024-11-05" })),
            "2024-11-05"
        );
        assert_eq!(
            negotiate_protocol_version(&json!({ "protocolVersion": "2025-06-18" })),
            "2025-06-18"
        );
        assert_eq!(
            negotiate_protocol_version(&json!({ "protocolVersion": "2099-01-01" })),
            DEFAULT_PROTOCOL_VERSION
        );

        let conflict = classify_tool_error("invalid recipe: revision_conflict: expected rev_0001");
        assert_eq!(conflict["code"], "revision_conflict");
        assert_eq!(conflict["retryable"], true);

        let bad_args = classify_tool_error("Invalid arguments: missing field");
        assert_eq!(bad_args["code"], "invalid_arguments");
        assert_eq!(bad_args["retryable"], false);
    }
}
