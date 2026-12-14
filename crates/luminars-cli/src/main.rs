mod mcp;

use clap::{Parser, Subcommand};
use luminars_core::Recipe;
use luminars_service::{ApplyRequest, BatchExportRequest, LuminarsEngine};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "luminars",
    version,
    about = "Cross-platform, AI-native headless photo retouching engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect an image and emit structured CIE Lab / clipping / skin telemetry JSON.
    Inspect {
        /// Path to the source image (JPEG, PNG, TIFF, WebP).
        image: PathBuf,
    },
    /// Apply a declarative JSON recipe to an image.
    Apply {
        /// Path to the source image.
        image: PathBuf,
        /// Path to a JSON recipe file (omit to use default identity recipe).
        #[arg(short, long)]
        recipe: Option<PathBuf>,
        /// Destination path for the rendered output image.
        #[arg(short, long)]
        output: PathBuf,
        /// Render at proxy resolution for rapid AI iteration.
        #[arg(long, default_value_t = false)]
        preview: bool,
        /// Longest edge in pixels when `--preview` is enabled.
        #[arg(long, default_value_t = 1200)]
        max_edge: u32,
        /// Emit a side-by-side Before | After comparison image.
        #[arg(long, default_value_t = false)]
        compare: bool,
    },
    /// Apply one recipe across multiple full-resolution images in parallel.
    Batch {
        /// Path to a JSON recipe file.
        #[arg(short, long)]
        recipe: PathBuf,
        /// Output directory for exported images.
        #[arg(short, long)]
        out_dir: PathBuf,
        /// Suffix appended to each filename stem.
        #[arg(long, default_value = "_retouched")]
        suffix: String,
        /// Optional format extension override (e.g. jpg, png, tif).
        #[arg(long)]
        format: Option<String>,
        /// Input image paths.
        #[arg(required = true)]
        images: Vec<PathBuf>,
    },
    /// Print the JSON Schema for Luminars Recipe files (for LLM Structured Outputs).
    Schema,
    /// Inspect local ONNX model catalog availability, SHA256 digests, and active vision backend.
    Models,
    /// Start the Model Context Protocol (MCP) JSON-RPC 2.0 server on stdin/stdout.
    Mcp,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Always log to stderr so stdout remains clean JSON / MCP JSON-RPC.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env().add_directive("luminars=info".parse()?))
        .init();

    let cli = Cli::parse();

    match cli.command {
        Command::Schema => {
            println!("{}", serde_json::to_string_pretty(&Recipe::json_schema())?);
        }
        Command::Models => {
            let engine = LuminarsEngine::with_defaults();
            let status = engine.model_status();
            println!("{}", serde_json::to_string_pretty(&status)?);
        }
        Command::Inspect { image } => {
            let engine = LuminarsEngine::with_defaults();
            let report = engine.inspect_image(&image)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Apply {
            image,
            recipe,
            output,
            preview,
            max_edge,
            compare,
        } => {
            let engine = LuminarsEngine::with_defaults();
            let recipe_obj = match recipe {
                Some(path) => {
                    let text = std::fs::read_to_string(&path)?;
                    serde_json::from_str::<Recipe>(&text)?
                }
                None => Recipe::default(),
            };
            let res = engine.apply_recipe(&ApplyRequest {
                input_path: image,
                output_path: output,
                recipe: recipe_obj,
                preview_mode: preview,
                preview_max_edge: max_edge,
                side_by_side_compare: compare,
            })?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Command::Batch {
            recipe,
            out_dir,
            suffix,
            format,
            images,
        } => {
            let engine = LuminarsEngine::with_defaults();
            let text = std::fs::read_to_string(&recipe)?;
            let recipe_obj: Recipe = serde_json::from_str(&text)?;
            let res = engine.batch_export(&BatchExportRequest {
                recipe: recipe_obj,
                input_paths: images,
                output_dir: out_dir,
                filename_suffix: suffix,
                format_override: format,
            })?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Command::Mcp => {
            let engine = LuminarsEngine::with_defaults();
            mcp::run_mcp_stdio(engine).await?;
        }
    }

    Ok(())
}
