use crate::classifier::{BirdClassifier, ModelConfig};
use crate::source::FrameSource;
use crate::video::{Display, Region, colors};
use std::error::Error;

// Configuration for the bird watching pipeline - glue workflow together
pub struct PipelineConfig {
    // Minimum confidence to display a species name (0.0 - 1.0)
    pub confidence_threshold: f32,
    // Run classification every N frames (per region, staggered)
    pub classification_interval: u32,
    // Regions to monitor for birds
    pub regions: Vec<Region>,
    // Thickness of the bounding box outline
    pub box_thickness: i32,
    // Font scale for the label text
    pub font_scale: f64,
    // Thickness of the label text
    pub text_thickness: i32,
    // Name of the display window
    pub window_name: String,
}

// standard default that was used in testing
impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.90,
            classification_interval: 30,
            regions: vec![Region::centered(560)],
            box_thickness: 3,
            font_scale: 0.8,
            text_thickness: 2,
            window_name: String::from("Bird Feeder"),
        }
    }
}

impl PipelineConfig {
    pub fn with_confidence(mut self, threshold: f32) -> Self {
        self.confidence_threshold = threshold;
        self
    }

    pub fn with_interval(mut self, interval: u32) -> Self {
        self.classification_interval = interval;
        self
    }

    // Set a single centered region (convenience method), not used in final build
    #[allow(dead_code)]
    pub fn with_centered_region(mut self, size: i32) -> Self {
        self.regions = vec![Region::centered(size)];
        self
    }

    // Set a single region offset from center (convenience method)
    // negative directions left and up, positive right and down
    pub fn with_offset_region(mut self, offset_x: i32, offset_y: i32, size: i32) -> Self {
        self.regions = vec![Region::new(offset_x, offset_y, size)];
        self
    }

    // Set multiple regions at once
    pub fn with_regions(mut self, regions: Vec<Region>) -> Self {
        self.regions = regions;
        self
    }

    // useful terminal debug print
    pub fn print(&self) {
        println!("Pipeline configuration:");
        println!("  Confidence threshold: {:.0}%", self.confidence_threshold * 100.0);
        println!("  Classification interval: every {} frames", self.classification_interval);
        println!("  Number of regions: {}", self.regions.len());
        for (i, region) in self.regions.iter().enumerate() {
            println!(
                "    Region {}: {}x{} at offset ({}, {})",
                i, region.width, region.height, region.offset_x, region.offset_y
            );
        }
        println!("  Window name: {}", self.window_name);
    }
}

// Tracks classification state for a single region
struct RegionState {
    label: String,
    color: (f64, f64, f64),
}

impl Default for RegionState {
    fn default() -> Self {
        Self {
            label: String::from("No Bird Identified"),
            color: colors::RED,
        }
    }
}

// Tracks the current classification state during video processing
struct ClassificationState {
    frame_count: u32,
    region_states: Vec<RegionState>,
}

impl ClassificationState {
    fn new(num_regions: usize) -> Self {
        Self {
            frame_count: 0,
            region_states: (0..num_regions).map(|_| RegionState::default()).collect(),
        }
    }
}

// Main pipeline that combines video processing with bird classification
pub struct BirdWatcherPipeline {
    source: Box<dyn FrameSource>,
    classifier: BirdClassifier,
    config: PipelineConfig,
    state: ClassificationState,
}

impl BirdWatcherPipeline {
    // Create a new pipeline with a frame source
    pub fn new(
        source: Box<dyn FrameSource>,
        model_path: &str,
        model_config: ModelConfig,
        pipeline_config: PipelineConfig,
    ) -> Result<Self, Box<dyn Error>> {
        println!("Initializing Bird Watcher Pipeline...\n");

        // Print model configuration
        println!("Model configuration:");
        println!("  Input size: {}x{}", model_config.input_size, model_config.input_size);
        println!("  Classes: {} bird species", model_config.labels.len());
        println!();

        // Initialize classifier
        let classifier = BirdClassifier::new(model_path, model_config)?;

        // Initialize state with correct number of regions
        let num_regions = pipeline_config.regions.len();
        let state = ClassificationState::new(num_regions);

        Ok(Self {
            source,
            classifier,
            config: pipeline_config,
            state,
        })
    }

    // Run the main video processing loop
    // Returns the total number of frames processed
    pub fn run(&mut self) -> Result<u32, Box<dyn Error>> {
        // Create display window
        Display::create_window(&self.config.window_name)?;

        // Print configuration
        self.config.print();

        let source_type = if self.source.is_live() { "livestream" } else { "video file" };
        println!("\nProcessing {}... Press 'q' to quit\n", source_type);

        // Main processing loop
        loop {
            match self.process_frame()? {
                FrameResult::Continue => continue,
                FrameResult::EndOfStream => {
                    if self.source.is_live() {
                        println!("\nStream ended or connection lost");
                    } else {
                        println!("\nEnd of video");
                    }
                    break;
                }
                FrameResult::UserQuit => {
                    println!("\nQuit signal received");
                    break;
                }
            }
        }

        // Cleanup
        let _ = Display::destroy_window(&self.config.window_name);

        println!("\nProcessed {} frames total", self.state.frame_count);
        Ok(self.state.frame_count)
    }

    // Determine which region (if any) should be classified on this frame
    // Returns None if no region should be classified this frame
    fn region_to_classify(&self) -> Option<usize> {
        let num_regions = self.config.regions.len();
        if num_regions == 0 {
            return None;
        }

        let interval = self.config.classification_interval;
        let frame = self.state.frame_count;

        // Stagger: divide interval among regions
        // ex: with interval=30 and 3 regions:
        //   region 0: frames 1, 31, 61, ...
        //   region 1: frames 11, 41, 71, ...
        let stagger_offset = interval / num_regions as u32;

        for i in 0..num_regions {
            let region_start = (i as u32 * stagger_offset) + 1;
            if frame >= region_start && (frame - region_start) % interval == 0 {
                return Some(i);
            }
        }

        None
    }

    // Process a single frame
    fn process_frame(&mut self) -> Result<FrameResult, Box<dyn Error>> {
        // Read next frame from source
        let mut frame = match self.source.next_frame()? {
            Some(f) => f,
            None => return Ok(FrameResult::EndOfStream),
        };

        self.state.frame_count += 1;

        // Check if we should classify a region this frame
        if let Some(region_idx) = self.region_to_classify() {
            self.classify_region(&frame, region_idx)?;
        }

        // Draw all region overlays
        for (i, region) in self.config.regions.iter().enumerate() {
            let state = &self.state.region_states[i];
            Display::draw_labeled_box(
                &mut frame,
                region,
                &state.label,
                state.color,
                self.config.box_thickness,
                self.config.font_scale,
                self.config.text_thickness,
            )?;
        }

        // Display the frame
        let delay = self.source.frame_delay_ms();
        if Display::show_frame(&self.config.window_name, &frame, delay)? {
            return Ok(FrameResult::UserQuit);
        }

        Ok(FrameResult::Continue)
    }

    // Run classification on a specific region
    fn classify_region(
        &mut self,
        frame: &opencv::core::Mat,
        region_idx: usize,
    ) -> Result<(), Box<dyn Error>> {
        let region = &self.config.regions[region_idx];

        // Extract the region
        let region_data = Display::extract_region(frame, region)?;

        // Run classification
        match self.classifier.classify_from_bgr(
            &region_data.bytes,
            region_data.width,
            region_data.height,
        ) {
            Ok(result) => {
                let state = &mut self.state.region_states[region_idx];

                if result.confidence >= self.config.confidence_threshold {
                    state.label = result.top_class.1.clone();
                    state.color = colors::GREEN;
                    println!(
                        "[Frame {} Region {}] Identified: {} ({:.1}%)",
                        self.state.frame_count,
                        region_idx,
                        state.label,
                        result.confidence * 100.0
                    );
                } else {
                    state.label = String::from("No Bird Identified");
                    state.color = colors::RED;
                    println!(
                        "[Frame {} Region {}] Low confidence: {} ({:.1}%)",
                        self.state.frame_count,
                        region_idx,
                        result.top_class.1,
                        result.confidence * 100.0
                    );
                }
            }
            Err(e) => {
                println!(
                    "[Frame {} Region {}] Classification error: {}",
                    self.state.frame_count, region_idx, e
                );
                let state = &mut self.state.region_states[region_idx];
                state.label = String::from("Classification Error");
                state.color = colors::RED;
            }
        }

        Ok(())
    }
}

// Result of processing a single frame
enum FrameResult {
    Continue,
    EndOfStream,
    UserQuit,
}