# CS 392 Final Project - Real-Time Bird Classifier

## Project Overview
This project utilizes Rust's performance characteristics to attempt to run a near real-time bird species classification neural network over live video feeds. The system processes video frames, extracts regions of interest, and identifies bird species using a pre-trained EfficientNetB2 model capable of recognizing 525 different species.

## Model Selection
The project uses the [dennisjooo/Birds-Classifier-EfficientNetB2](https://huggingface.co/dennisjooo/Birds-Classifier-EfficientNetB2) model from HuggingFace, exported to ONNX format for efficient Rust integration. While creating a custom model would be an interesting endeavor, the primary objective was building a performant real-time pipeline in Rust rather than model development.

Key model specifications:
- **Architecture**: EfficientNetB2
- **Input size**: 260×260 pixels
- **Classes**: 525 bird species
- **Normalization**: ImageNet standard (mean: [0.485, 0.456, 0.406], std: [0.479, 0.473, 0.474])

## Features

### Implemented
- **Video file processing**: Load and process local video files frame-by-frame (as well as single images)
- **YouTube livestream support**: Connect to live bird feeder streams via yt-dlp
- **Multi-region detection**: Monitor multiple areas of the frame simultaneously with staggered classification
- **Real-time overlay**: Display bounding boxes with species names and confidence-based coloring (green for high confidence, red for low/no detection)
- **In-memory processing**: BGR-to-RGB conversion without disk I/O for optimal performance
- **Configurable pipeline**: Adjustable confidence thresholds, classification intervals, and region placement

## Project Structure

### Core Modules

#### `main.rs`
Entry point with configuration for switching between video file and livestream modes. Defines regions of interest and pipeline parameters.

#### `classifier.rs`
Handles the ML model and inference pipeline:
- Model configuration loading from JSON files
- Image preprocessing (resize, normalize, channel ordering)
- ONNX model inference via tract
- Softmax application and result formatting
- Support for both file-based and in-memory (BGR bytes) classification

#### `video.rs`
Display and drawing utilities:
- Region definition with center-offset positioning
- OpenCV window management
- Bounding box and label rendering
- Frame region extraction for classification

#### `source.rs`
Frame source abstraction with the `FrameSource` trait:
- `FileSource`: Local video file processing
- `StreamSource`: YouTube livestream integration via yt-dlp

#### `pipeline.rs`
Main orchestration logic:
- Pipeline configuration (thresholds, intervals, regions)
- Staggered multi-region classification scheduling
- Frame processing loop with overlay rendering
- State management for classification results

#### `lib.rs`
Module declarations for the library structure.

### Configuration Files

- `config.json`: Model architecture config with class label mappings (id2label)
- `preprocessor_config.json`: Image preprocessing parameters (normalization values, input dimensions)
- `model.onnx`: Exported ONNX model file

## Dependencies

```toml
[dependencies]
tract-onnx = "0.21"    # ONNX model inference
image = "0.25"         # Image processing
ndarray = "0.16"       # N-dimensional arrays
serde = "1.0"          # Serialization
serde_json = "1.0"     # JSON parsing
opencv = "0.92"        # Video capture and display
```

External requirement: `yt-dlp` (for YouTube livestream support)

## Usage

### Video File Mode
```rust
const USE_LIVESTREAM: bool = false;
const VIDEO_FILE: &str = "bird_feeder_clip.mp4";
```

### Livestream Mode
```rust
const USE_LIVESTREAM: bool = true;
const YOUTUBE_URL: &str = "https://www.youtube.com/watch?v=...";
```

### Region Configuration
Regions are defined as offsets from frame center:
```rust
// Single centered region
.with_centered_region(500)

// Offset region (positive = right/down, negative = left/up)
.with_offset_region(150, 75, 500)

// Multiple regions for different feeder positions
.with_regions(vec![
    Region::new(775, -100, 300),   // Top right
    Region::new(-475, 250, 350),   // Left side
])
```

## Exploration & Development

Initial model exploration and testing was done via python before implementing the model in Rust via ONNX file import

## Technical Highlights

- **Performance optimization**: Classification runs every N frames (configurable) rather than every frame
- **Staggered classification**: Multiple regions are classified on different frames to distribute computational load
- **Zero-copy region extraction**: BGR bytes extracted directly from OpenCV Mat for classification
- **Graceful degradation**: Low-confidence results display "No Bird Identified" rather than potentially incorrect species

## Possible Future Enhancements

- Adjust model to only classify expected feeder birds and when no bird is present
- Use Rust Threads to do parallel computations and replace the need for frame staggering
- Move regions around in defined loops/paths to better capture birds unpredicable movements rather then wait for them to move into the classify region