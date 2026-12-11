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
Entry point: parses command-line flags (source, regions, thresholds, species filter) and sets up the classifier and pipeline. Also handles single-image mode.

#### `classifier.rs`
Handles the ML model and inference pipeline:
- Model configuration loading from JSON files
- Optional species filter (masks out species that can't appear at your feeder)
- Image preprocessing in OpenCV (resize, BGR→RGB, normalize, CHW layout)
- ONNX model inference via tract
- Softmax and top-5 result formatting

#### `video.rs`
Display and drawing utilities:
- Region definition with center-offset positioning, clamped to the frame
- OpenCV window management
- Bounding box and label rendering
- Cropping regions out of frames for classification

#### `source.rs`
Frame source abstraction with the `FrameSource` trait:
- `FileSource`: Local video file processing
- `StreamSource`: YouTube livestream integration via yt-dlp, with automatic reconnect

#### `pipeline.rs`
Main orchestration logic:
- Pipeline configuration (thresholds, intervals, regions)
- Staggered multi-region classification scheduling
- Frame processing loop with overlay rendering and real-time frame pacing
- FPS / classification-time overlay

#### `lib.rs`
Module declarations for the library structure.

### Configuration Files

- `config.json`: Model architecture config with class label mappings (id2label)
- `preprocessor_config.json`: Image preprocessing parameters (normalization values, input dimensions)
- `model.onnx`: Exported ONNX model file

## Dependencies

```toml
[dependencies]
tract-onnx = "0.23"    # ONNX model inference
opencv = "0.102"       # Video capture, image preprocessing and display
serde = "1.0"          # Config file parsing
serde_json = "1.0"     # JSON parsing
clap = "4"             # Command-line arguments
```

External requirement: `yt-dlp` (for YouTube livestream support)

## Setup

`cargo build` only downloads Rust crates. The `opencv` crate is a wrapper around the native OpenCV C++ library, so OpenCV and LLVM/libclang (used to generate the Rust bindings) must be installed on your system first. Livestream mode also needs `yt-dlp` and a JavaScript runtime (`deno`).

The steps below were tested on **Ubuntu under WSL2 (Windows 11)**. Native Linux (Ubuntu/Debian) is the same.

### 1. Clone the repo (with Git LFS)
`model.onnx` and `bird_feeder_clip.mp4` are stored with Git LFS. Without it you get small pointer files instead of the real model and video.
```bash
sudo apt install -y git-lfs
git lfs install
git clone <repo-url>
cd final_project
```
If you cloned before installing LFS, run `git lfs pull` inside the repo.

### 2. Install Rust
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```
Rust 1.85 or newer is required (the crate uses `edition = "2024"`).

### 3. Install OpenCV and clang
```bash
sudo apt update
sudo apt install -y build-essential pkg-config clang libclang-dev libopencv-dev
```
No environment variables are needed: the `opencv` crate finds the apt-installed OpenCV through `pkg-config`.

### 4. Install yt-dlp and deno (livestream mode only)
**Do not use `apt install yt-dlp`.** The apt version is too old, and YouTube rejects it. Install the latest release instead, along with deno, which yt-dlp needs to read YouTube's stream formats:
```bash
mkdir -p ~/.local/bin
curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp -o ~/.local/bin/yt-dlp
chmod +x ~/.local/bin/yt-dlp

sudo apt install -y unzip
curl -fsSL https://deno.land/install.sh | sh
```
Make sure `~/.local/bin` is on your PATH (add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` if needed), open a new terminal, and verify:
```bash
which yt-dlp    # should be ~/.local/bin/yt-dlp
yt-dlp -g "https://www.youtube.com/watch?v=<live-video-id>"    # should print a googlevideo.com URL
```
YouTube changes often. If stream extraction stops working, update with `yt-dlp -U`.

### 5. Build and run
```bash
cargo run --release -- --video bird_feeder_clip.mp4    # sample clip, no yt-dlp needed
cargo run --release                                    # default livestream
```
Use `--release`: model inference in a debug build is much slower. The first build takes several minutes. The OpenCV window opens on your desktop (on WSL2 this uses WSLg, which Windows 11 includes). Press `q` in the window (or close it) to quit.

### Other platforms (untested)
- **macOS:** `brew install opencv llvm yt-dlp deno`, then follow steps 1, 2 and 5. You may need `export DYLD_FALLBACK_LIBRARY_PATH="$(xcode-select --print-path)/Toolchains/XcodeDefault.xctoolchain/usr/lib/"` if libclang isn't found.
- **Windows (native):** in an admin PowerShell, run `choco install llvm opencv -y`. Then set `LIBCLANG_PATH=C:\Program Files\LLVM\bin`, `OPENCV_INCLUDE_PATHS=C:\tools\opencv\build\include`, `OPENCV_LINK_PATHS=C:\tools\opencv\build\x64\vc16\lib`, and `OPENCV_LINK_LIBS=opencv_world4xxx` (match the `.lib` filename in that folder). Add `C:\tools\opencv\build\x64\vc16\bin` to PATH. See the [opencv-rust install guide](https://github.com/twistedfall/opencv-rust/blob/master/INSTALL.md) for details.

### Troubleshooting
| Error | Cause / fix |
|---|---|
| `couldn't find any valid shared libraries matching: ['libclang.so' ...]` | libclang isn't installed. Install `clang libclang-dev` (or set `LIBCLANG_PATH`). |
| `Error: yt-dlp failed: ... Precondition check failed` | yt-dlp is outdated. Check `which yt-dlp`, remove the apt version (`sudo apt remove yt-dlp`), and install the latest release. |
| `Requested format is not available` | No JavaScript runtime was found (install deno), or the stream is offline. Check with `yt-dlp -F <url>`. |
| `failed to load model config files` / model load error | Run from the repo root, and make sure LFS files were pulled (`git lfs pull`). |

## Usage

Everything is configured with command-line flags, so you don't need to recompile to switch sources. Pass flags after `--` when using `cargo run`. Run `cargo run --release -- --help` for the full list.

### Video file
```bash
cargo run --release -- --video bird_feeder_clip.mp4
```

### Livestream
```bash
cargo run --release                                          # default feeder livestream
cargo run --release -- --stream "https://www.youtube.com/watch?v=..."
```
If the stream stalls, the program reconnects automatically (up to 3 attempts). This also covers YouTube stream URLs expiring after a few hours.

### Single image
```bash
cargo run --release -- --image some_bird.jpg    # prints the top 5 predictions
```

### Regions
Regions are squares given as `X,Y,SIZE`, where X and Y are pixel offsets of the region's center from the frame's center (positive = right/down, negative = left/up). Repeat `--region` for multiple regions. Regions that hang off the edge of the frame are shifted back inside it.
```bash
cargo run --release -- --region 775,-100,300 --region -475,250,350
```
Without `--region`, each source uses the regions tuned for it: one 500 px region for the sample clip, and two regions on the feeders for the default livestream.

### Other options
| Flag | Default | Meaning |
|---|---|---|
| `--confidence 0.9` | 0.90 | Minimum confidence to show a species name |
| `--interval N` | 30 (video), 90 (stream) | Each region is classified once every N frames, staggered across regions |
| `--species FILE` | none | Only allow the species listed in FILE (see below) |
| `--no-stats` | off | Hide the FPS / classification-time overlay |
| `--model-dir DIR` | `.` | Where `model.onnx` and the JSON configs live |

### Species filter
The model knows 525 species worldwide, and most of them can't appear at a given feeder. `--species` restricts predictions to a list of species, one per line, spelled as in `config.json` (case-insensitive). Every other species is masked out before softmax. [feeder_species.example.txt](feeder_species.example.txt) is a starting list for eastern North America:
```bash
cargo run --release -- --species feeder_species.example.txt
```

### Tests
```bash
cargo test --release
```
The unit tests cover softmax, region placement/clamping and the classification schedule. An integration test also runs the real model on a frame of `bird_feeder_clip.mp4`; it is skipped if the LFS files aren't present.

## Exploration & Development

Initial model exploration and testing was done via python before implementing the model in Rust via ONNX file import

## Technical Highlights

- **Performance optimization**: Classification runs every N frames (configurable) rather than every frame
- **Staggered classification**: Multiple regions are classified on different frames to distribute computational load
- **In-memory preprocessing**: regions are cropped from the OpenCV frame with a single copy, then resized and colour-converted by OpenCV's SIMD-optimized routines, with no disk I/O
- **Real-time pacing**: the wait between frames subtracts the time already spent reading and classifying, so playback runs at the source's frame rate
- **Graceful degradation**: Low-confidence results display "No Bird Identified" rather than potentially incorrect species

## Possible Future Enhancements

- Detect when no bird is present (the model has no "no bird" class; the species filter covers the "expected feeder birds" part)
- Use Rust Threads to do parallel computations and replace the need for frame staggering
- Move regions around in defined loops/paths to better capture birds unpredicable movements rather then wait for them to move into the classify region