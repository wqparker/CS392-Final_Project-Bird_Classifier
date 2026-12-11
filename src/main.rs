use clap::Parser;
use final_project::classifier::{BirdClassifier, ModelConfig};
use final_project::pipeline::{BirdWatcherPipeline, PipelineConfig};
use final_project::source::{FileSource, FrameSource, StreamSource};
use final_project::video::Region;
use opencv::imgcodecs;
use opencv::prelude::*;
use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

// Livestream used when no source is given on the command line
const DEFAULT_STREAM: &str = "https://www.youtube.com/live/x10vL6_47Dw";

/// Real-time bird species classifier for video files and YouTube livestreams.
///
/// With no source given, connects to the default livestream.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Process a local video file
    #[arg(long, value_name = "PATH", group = "source")]
    video: Option<String>,

    /// Process a YouTube livestream (needs yt-dlp on PATH)
    #[arg(long, value_name = "URL", group = "source")]
    stream: Option<String>,

    /// Classify a single image and print the top 5 predictions
    #[arg(long, value_name = "PATH", group = "source")]
    image: Option<String>,

    /// Region to classify, as OFFSET_X,OFFSET_Y,SIZE in pixels from the frame
    /// center (negative = left/up). Repeat for multiple regions.
    /// [default: tuned per source]
    #[arg(long = "region", value_name = "X,Y,SIZE", value_parser = parse_region, allow_hyphen_values = true)]
    regions: Vec<Region>,

    /// Minimum confidence (0-1) to show a species name
    #[arg(long, default_value_t = 0.90)]
    confidence: f32,

    /// Classify each region once every N frames [default: 30 for video, 90 for streams]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    interval: Option<u32>,

    /// Text file listing the species allowed at your feeder, one per line
    /// (names as in config.json). Other species are never predicted.
    #[arg(long, value_name = "PATH")]
    species: Option<PathBuf>,

    /// Hide the FPS / timing overlay
    #[arg(long)]
    no_stats: bool,

    /// Directory containing model.onnx, config.json and preprocessor_config.json
    #[arg(long, value_name = "DIR", default_value = ".")]
    model_dir: PathBuf,
}

fn parse_region(s: &str) -> Result<Region, String> {
    let parts: Vec<i32> = s
        .split(',')
        .map(|p| p.trim().parse::<i32>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("expected X,Y,SIZE integers, got '{s}'"))?;
    match parts[..] {
        [x, y, size] if size > 0 => Ok(Region::new(x, y, size)),
        [_, _, _] => Err("SIZE must be positive".into()),
        _ => Err(format!("expected X,Y,SIZE, got '{s}'")),
    }
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    println!("=== Bird Classifier ===\n");

    let mut model_config = ModelConfig::from_files(
        args.model_dir.join("config.json"),
        args.model_dir.join("preprocessor_config.json"),
    )
    .map_err(|e| format!("failed to load model config files: {e}"))?;

    if let Some(path) = &args.species {
        model_config = model_config.with_species_filter(path)?;
        let n = model_config.allowed.as_ref().map_or(0, |a| a.iter().filter(|&&x| x).count());
        println!("Species filter: {n} species from {}\n", path.display());
    }

    println!("Model: {}x{} input, {} species", model_config.input_size, model_config.input_size, model_config.labels.len());
    let classifier = BirdClassifier::new(args.model_dir.join("model.onnx"), model_config)?;

    // Single image mode: classify and exit
    if let Some(path) = &args.image {
        let img = imgcodecs::imread_def(path)?;
        if img.empty() {
            return Err(format!("could not read image: {path}").into());
        }
        classifier.classify(&img)?.print_summary();
        return Ok(());
    }

    // Per-source defaults (tuned for the clip and the default livestream)
    let (source, default_interval, default_regions): (Box<dyn FrameSource>, u32, Vec<Region>) =
        if let Some(path) = &args.video {
            println!("Mode: Video File\n");
            (Box::new(FileSource::new(path)?), 30, vec![Region::new(150, 75, 500)])
        } else {
            let url = args.stream.as_deref().unwrap_or(DEFAULT_STREAM);
            println!("Mode: YouTube Livestream\n");
            (
                Box::new(StreamSource::new(url)?),
                90,
                vec![Region::new(775, -100, 300), Region::new(-475, 250, 350)],
            )
        };

    let config = PipelineConfig {
        confidence_threshold: args.confidence,
        classification_interval: args.interval.unwrap_or(default_interval),
        regions: if args.regions.is_empty() { default_regions } else { args.regions },
        show_stats: !args.no_stats,
        ..PipelineConfig::default()
    };

    BirdWatcherPipeline::new(source, classifier, config).run()?;
    Ok(())
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_regions() {
        assert_eq!(parse_region("-475,250,350"), Ok(Region::new(-475, 250, 350)));
        assert_eq!(parse_region(" 1, 2, 3 "), Ok(Region::new(1, 2, 3)));
        assert!(parse_region("1,2").is_err());
        assert!(parse_region("1,2,0").is_err());
        assert!(parse_region("a,b,c").is_err());
    }
}
