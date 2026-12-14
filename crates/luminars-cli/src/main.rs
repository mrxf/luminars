mod mcp;

use clap::{Parser, Subcommand, ValueEnum};
use luminars_core::Recipe;
use luminars_service::{
    ApplyRequest, BatchExportRequest, ColorMatchConfig, ColorMatchMode, ImportXmpRequest,
    LuminarsEngine, MatchColorRequest,
};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliColorMatchMode {
    Auto,
    OptimalTransport,
    NeuralOnnx,
}

impl From<CliColorMatchMode> for ColorMatchMode {
    fn from(m: CliColorMatchMode) -> Self {
        match m {
            CliColorMatchMode::Auto => ColorMatchMode::Auto,
            CliColorMatchMode::OptimalTransport => ColorMatchMode::OptimalTransport,
            CliColorMatchMode::NeuralOnnx => ColorMatchMode::NeuralOnnx,
        }
    }
}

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
    /// Transfer the color palette & mood from a reference photo onto a source photo ("大师追色").
    MatchColor {
        /// Path to the source image to color-grade.
        image: PathBuf,
        /// Path to the reference style photo.
        #[arg(short, long)]
        reference: PathBuf,
        /// Matching engine mode (auto prefers ONNX neural model if available, else OkLab OT).
        #[arg(long, value_enum, default_value_t = CliColorMatchMode::Auto)]
        mode: CliColorMatchMode,
        /// Global style transfer strength in [0.0, 1.0].
        #[arg(long, default_value_t = 0.85)]
        strength: f32,
        /// Portrait skin hue/chroma protection in [0.0, 1.0].
        #[arg(long, default_value_t = 0.60)]
        skin_protect: f32,
        /// Preserve source luminance ratio in [0.0, 1.0] (0=full reference tone, 1=color palette only).
        #[arg(long, default_value_t = 0.25)]
        preserve_luma: f32,
        /// Baked 3D LUT resolution (e.g. 17 or 33).
        #[arg(long, default_value_t = 33)]
        lut_size: usize,
        /// 3D LUT Laplacian smoothing iterations (0..=6).
        #[arg(long, default_value_t = 2)]
        smooth: usize,
        /// Optional path to write the baked Adobe `.cube` 3D LUT file.
        #[arg(long)]
        out_lut: Option<PathBuf>,
        /// Optional path to write the editable Luminars Recipe JSON file.
        #[arg(long)]
        out_recipe: Option<PathBuf>,
        /// Optional path to immediately render the matched image.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Render at proxy resolution when `--output` is specified.
        #[arg(long, default_value_t = false)]
        preview: bool,
        /// Longest edge in pixels when `--preview` is enabled.
        #[arg(long, default_value_t = 1200)]
        max_edge: u32,
        /// Emit a side-by-side Before | After comparison strip when `--output` is specified.
        #[arg(long, default_value_t = false)]
        compare: bool,
    },
    /// Import an Adobe Lightroom / Camera Raw `.xmp` Preset or Creative Profile (with embedded 3D LUT).
    ImportXmp {
        /// Path to the primary `.xmp` preset or Creative Profile file.
        xmp: PathBuf,
        /// Optional companion Creative Profile `.xmp` containing an embedded 3D LUT (`crs:RGBTable`).
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Optional override for 3D LUT opacity in [0.0, 1.0] (defaults to XMP `crs:Look` Amount or 1.0).
        #[arg(long)]
        lut_strength: Option<f32>,
        /// Portrait skin chroma protection when applying the XMP 3D LUT in [0.0, 1.0].
        #[arg(long, default_value_t = 0.0)]
        skin_protect: f32,
        /// Optional destination path to export the extracted Adobe `.cube` 3D LUT.
        #[arg(long)]
        out_lut: Option<PathBuf>,
        /// Optional destination path to export the translated Luminars Recipe JSON.
        #[arg(long)]
        out_recipe: Option<PathBuf>,
        /// Optional source photo to immediately render using the imported XMP preset/LUT.
        #[arg(long)]
        image: Option<PathBuf>,
        /// Destination path for the rendered photo (requires `--image`).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Render at proxy resolution when `--image` and `--output` are provided.
        #[arg(long, default_value_t = false)]
        preview: bool,
        /// Longest edge in pixels when `--preview` is enabled.
        #[arg(long, default_value_t = 1200)]
        max_edge: u32,
        /// Emit a side-by-side Before | After comparison strip when rendering.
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
        Command::MatchColor {
            image,
            reference,
            mode,
            strength,
            skin_protect,
            preserve_luma,
            lut_size,
            smooth,
            out_lut,
            out_recipe,
            output,
            preview,
            max_edge,
            compare,
        } => {
            let engine = LuminarsEngine::with_defaults();
            let res = engine.match_color(&MatchColorRequest {
                source_path: image,
                reference_path: reference,
                config: ColorMatchConfig {
                    mode: mode.into(),
                    strength,
                    skin_protect,
                    preserve_luma,
                    lut_size,
                    smooth_iterations: smooth,
                },
                out_lut_path: out_lut,
                out_recipe_path: out_recipe,
                output_image_path: output,
                preview_mode: preview,
                preview_max_edge: max_edge,
                side_by_side_compare: compare,
            })?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Command::ImportXmp {
            xmp,
            profile,
            lut_strength,
            skin_protect,
            out_lut,
            out_recipe,
            image,
            output,
            preview,
            max_edge,
            compare,
        } => {
            let engine = LuminarsEngine::with_defaults();
            let res = engine.import_xmp(&ImportXmpRequest {
                xmp_path: xmp,
                profile_xmp_path: profile,
                lut_strength_override: lut_strength,
                lut_skin_protect: skin_protect,
                out_lut_path: out_lut,
                out_recipe_path: out_recipe,
                image_path: image,
                output_image_path: output,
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
