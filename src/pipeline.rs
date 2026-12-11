use crate::classifier::BirdClassifier;
use crate::source::FrameSource;
use crate::video::{colors, Display, Region};
use opencv::core::{Mat, Point};
use opencv::prelude::*;
use std::error::Error;
use std::time::Instant;

const NO_BIRD: &str = "No Bird Identified";

// Configuration for the bird watching pipeline - glue workflow together
pub struct PipelineConfig {
    // Minimum confidence to display a species name (0.0 - 1.0)
    pub confidence_threshold: f32,
    // Every region gets classified once per this many frames (regions are staggered)
    pub classification_interval: u32,
    // Regions to monitor for birds
    pub regions: Vec<Region>,
    // Draw FPS / classification timing in the top-left corner
    pub show_stats: bool,
    pub box_thickness: i32,
    pub font_scale: f64,
    pub text_thickness: i32,
    pub window_name: String,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.90,
            classification_interval: 30,
            regions: vec![Region::new(0, 0, 500)],
            show_stats: true,
            box_thickness: 3,
            font_scale: 0.8,
            text_thickness: 2,
            window_name: String::from("Bird Feeder"),
        }
    }
}

impl PipelineConfig {
    // useful terminal debug print
    pub fn print(&self) {
        println!("Pipeline configuration:");
        println!("  Confidence threshold: {:.0}%", self.confidence_threshold * 100.0);
        println!("  Classification interval: every {} frames", self.classification_interval);
        println!("  Number of regions: {}", self.regions.len());
        for (i, r) in self.regions.iter().enumerate() {
            println!("    Region {}: {}x{} at offset ({}, {})", i, r.size, r.size, r.offset_x, r.offset_y);
        }
    }
}

// Decide which region (if any) to classify on a given frame (frames are 1-based).
// The interval is split evenly between regions so their classifications are
// staggered, e.g. interval=30 with 3 regions:
//   region 0: frames 1, 31, 61, ...   region 1: 11, 41, ...   region 2: 21, 51, ...
// If there are more regions than the interval, one region is classified per frame.
pub fn region_for_frame(frame: u32, interval: u32, num_regions: usize) -> Option<usize> {
    if num_regions == 0 || frame == 0 {
        return None;
    }
    let step = (interval / num_regions as u32).max(1);
    let n = frame - 1;
    (n % step == 0).then(|| (n / step) as usize % num_regions)
}

// Latest classification result for a single region
struct RegionState {
    label: String,
    color: (f64, f64, f64),
}

impl Default for RegionState {
    fn default() -> Self {
        Self { label: NO_BIRD.to_string(), color: colors::RED }
    }
}

// Rolling performance numbers shown in the overlay
#[derive(Default)]
struct Stats {
    fps: f64,
    last_classify_ms: f64,
    last_frame_start: Option<Instant>,
}

impl Stats {
    fn tick(&mut self, now: Instant) {
        if let Some(prev) = self.last_frame_start {
            let instant_fps = 1.0 / now.duration_since(prev).as_secs_f64().max(1e-6);
            // exponential moving average so the number is readable
            self.fps = if self.fps == 0.0 { instant_fps } else { 0.9 * self.fps + 0.1 * instant_fps };
        }
        self.last_frame_start = Some(now);
    }
}

// Main pipeline that combines video processing with bird classification
pub struct BirdWatcherPipeline {
    source: Box<dyn FrameSource>,
    classifier: BirdClassifier,
    config: PipelineConfig,
    region_states: Vec<RegionState>,
    frame_count: u32,
    stats: Stats,
}

impl BirdWatcherPipeline {
    pub fn new(source: Box<dyn FrameSource>, classifier: BirdClassifier, config: PipelineConfig) -> Self {
        let region_states = config.regions.iter().map(|_| RegionState::default()).collect();
        Self {
            source,
            classifier,
            config,
            region_states,
            frame_count: 0,
            stats: Stats::default(),
        }
    }

    // Run the main video processing loop
    // Returns the total number of frames processed
    pub fn run(&mut self) -> Result<u32, Box<dyn Error>> {
        Display::create_window(&self.config.window_name)?;
        self.config.print();

        let source_type = if self.source.is_live() { "livestream" } else { "video file" };
        println!("\nProcessing {source_type}... Press 'q' to quit\n");

        loop {
            match self.process_frame()? {
                FrameResult::Continue => {}
                FrameResult::EndOfStream => {
                    println!("\n{}", if self.source.is_live() { "Stream ended or connection lost" } else { "End of video" });
                    break;
                }
                FrameResult::UserQuit => {
                    println!("\nQuit signal received");
                    break;
                }
            }
        }

        let _ = Display::destroy_window(&self.config.window_name);
        println!("\nProcessed {} frames total", self.frame_count);
        Ok(self.frame_count)
    }

    fn process_frame(&mut self) -> Result<FrameResult, Box<dyn Error>> {
        let frame_start = Instant::now();

        let mut frame = match self.source.next_frame()? {
            Some(f) => f,
            None => return Ok(FrameResult::EndOfStream),
        };
        self.frame_count += 1;
        self.stats.tick(frame_start);

        let interval = self.config.classification_interval;
        if let Some(i) = region_for_frame(self.frame_count, interval, self.config.regions.len()) {
            self.classify_region(&frame, i)?;
        }

        self.draw_overlays(&mut frame)?;

        // Only wait for whatever is left of this frame's time slot, so the time spent
        // reading/classifying doesn't make playback slower than real time
        let elapsed_ms = frame_start.elapsed().as_millis() as i32;
        let delay = self.source.frame_delay_ms() - elapsed_ms;
        if Display::show_frame(&self.config.window_name, &frame, delay)? {
            return Ok(FrameResult::UserQuit);
        }

        Ok(FrameResult::Continue)
    }

    fn draw_overlays(&self, frame: &mut Mat) -> Result<(), Box<dyn Error>> {
        let (w, h) = (frame.cols(), frame.rows());
        for (region, state) in self.config.regions.iter().zip(&self.region_states) {
            if let Some(rect) = region.rect(w, h) {
                Display::draw_labeled_box(
                    frame,
                    rect,
                    &state.label,
                    state.color,
                    self.config.box_thickness,
                    self.config.font_scale,
                    self.config.text_thickness,
                )?;
            }
        }

        if self.config.show_stats {
            let text = format!(
                "{:.1} fps | classify {:.0} ms",
                self.stats.fps, self.stats.last_classify_ms
            );
            Display::draw_text(frame, &text, Point::new(10, 30), colors::RED, 0.7, 2)?;
        }
        Ok(())
    }

    // Run classification on a specific region
    fn classify_region(&mut self, frame: &Mat, region_idx: usize) -> Result<(), Box<dyn Error>> {
        let Some(rect) = self.config.regions[region_idx].rect(frame.cols(), frame.rows()) else {
            return Ok(());
        };

        let started = Instant::now();
        let result = Display::crop(frame, rect).and_then(|crop| self.classifier.classify(&crop));
        self.stats.last_classify_ms = started.elapsed().as_secs_f64() * 1000.0;

        let frame_no = self.frame_count;
        let state = &mut self.region_states[region_idx];
        match result {
            Ok(r) if r.confidence >= self.config.confidence_threshold => {
                println!("[Frame {frame_no} Region {region_idx}] Identified: {} ({:.1}%)", r.species, r.confidence * 100.0);
                state.label = r.species;
                state.color = colors::GREEN;
            }
            Ok(r) => {
                println!("[Frame {frame_no} Region {region_idx}] Low confidence: {} ({:.1}%)", r.species, r.confidence * 100.0);
                state.label = NO_BIRD.to_string();
                state.color = colors::RED;
            }
            Err(e) => {
                println!("[Frame {frame_no} Region {region_idx}] Classification error: {e}");
                state.label = String::from("Classification Error");
                state.color = colors::RED;
            }
        }
        Ok(())
    }
}

enum FrameResult {
    Continue,
    EndOfStream,
    UserQuit,
}

#[cfg(test)]
mod tests {
    use super::region_for_frame;

    fn schedule(frames: u32, interval: u32, regions: usize) -> Vec<(u32, usize)> {
        (1..=frames)
            .filter_map(|f| region_for_frame(f, interval, regions).map(|r| (f, r)))
            .collect()
    }

    #[test]
    fn three_regions_are_staggered_evenly() {
        assert_eq!(
            schedule(61, 30, 3),
            vec![(1, 0), (11, 1), (21, 2), (31, 0), (41, 1), (51, 2), (61, 0)]
        );
    }

    #[test]
    fn two_regions_interval_90() {
        assert_eq!(schedule(136, 90, 2), vec![(1, 0), (46, 1), (91, 0), (136, 1)]);
    }

    #[test]
    fn more_regions_than_interval_still_visits_all() {
        // The original stagger formula only ever classified region 0 here
        assert_eq!(schedule(4, 2, 4), vec![(1, 0), (2, 1), (3, 2), (4, 3)]);
    }

    #[test]
    fn no_regions_means_nothing_to_do() {
        assert_eq!(region_for_frame(1, 30, 0), None);
    }
}
