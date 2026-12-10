mod classifier;
mod video;
mod source;
mod pipeline;

use classifier::ModelConfig;
use source::{FileSource, StreamSource};
use pipeline::{BirdWatcherPipeline, PipelineConfig};
use video::Region;

// ============================================================================
// Configuration - Change these to switch between video file and livestream
// ============================================================================

// Set to true to use YouTube livestream, false for local video file
const USE_LIVESTREAM: bool = true;

// Path to local video file (used when USE_LIVESTREAM is false)
const VIDEO_FILE: &str = "bird_feeder_clip.mp4";

// YouTube livestream URL (used when USE_LIVESTREAM is true)
const YOUTUBE_URL: &str = "https://www.youtube.com/live/x10vL6_47Dw?si=vooZy5c-XaPoU4rs";

// ============================================================================

fn main() {
    println!("=== Bird Classifier ===\n");

    // Load model configuration
    let model_config = ModelConfig::from_files("config.json", "preprocessor_config.json")
        .expect("Failed to load configuration files");

    // Configure regions based on source type
    let pipeline_config = if USE_LIVESTREAM {
        // Livestream: smaller region(s) at 260x260
        PipelineConfig::default()
            .with_confidence(0.90)
            .with_interval(90)
            .with_regions(vec![
                Region::new(775, -100, 300), // woodpeckers top right, 775R, 500L
                Region::new(-475, 250, 350),
            ])
    } else {
        // Video file: larger centered region
        PipelineConfig::default()
            .with_confidence(0.90)
            .with_interval(30)
            .with_offset_region(150, 75, 500)
    };

    // Create the appropriate frame source
    let source: Box<dyn source::FrameSource> = if USE_LIVESTREAM {
        println!("Mode: YouTube Livestream\n");
        Box::new(
            StreamSource::new(YOUTUBE_URL)
                .expect("Failed to connect to livestream")
        )
    } else {
        println!("Mode: Video File\n");
        Box::new(
            FileSource::new(VIDEO_FILE)
                .expect("Failed to open video file")
        )
    };

    // Create and run the pipeline
    let mut pipeline = BirdWatcherPipeline::new(
        source,
        "model.onnx",
        model_config,
        pipeline_config,
    ).expect("Failed to initialize pipeline");

    if let Err(e) = pipeline.run() {
        eprintln!("Pipeline error: {}", e);
    }
}