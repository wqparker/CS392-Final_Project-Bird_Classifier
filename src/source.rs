use opencv::{
    prelude::*,
    videoio::{VideoCapture, CAP_ANY, CAP_PROP_FPS, CAP_PROP_FRAME_COUNT, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT},
    core::Mat,
};
use std::error::Error;
use std::process::Command;

// Trait for anything that can provide video frames, be it from video in file path or livestream
pub trait FrameSource {
    // Get the next frame, or None if the source is exhausted
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>>;
    
    // Frames per second (estimated for streams)
    // was helpful in initial builds but not needed for final run
    #[allow(dead_code)]
    fn fps(&self) -> f64;
    
    // Recommended delay between frames in milliseconds
    fn frame_delay_ms(&self) -> i32;
    
    // Whether this is a live source (affects end-of-stream behavior)
    fn is_live(&self) -> bool;
    
    // Frame dimensions (width, height)
    // was helpful in initial builds but not needed for final run
    #[allow(dead_code)]
    fn dimensions(&self) -> (i32, i32);
}

// FileSource - For local video files, initial method used for testing
// some fields we needed when initially building but no longer needed
// some can be removed
#[allow(dead_code)]
pub struct FileSource {
    capture: VideoCapture,
    fps: f64,
    frame_delay_ms: i32,
    width: i32,
    height: i32,
}

// grab video 
impl FileSource {
    pub fn new(video_path: &str) -> Result<Self, Box<dyn Error>> {
        println!("Opening video file: {}", video_path);
        
        let capture = VideoCapture::from_file(video_path, CAP_ANY)?;
        
        if !capture.is_opened()? {
            return Err(format!("Failed to open video file: {}", video_path).into());
        }
        
        let fps = capture.get(CAP_PROP_FPS)?;
        let frame_count = capture.get(CAP_PROP_FRAME_COUNT)? as i32;
        let width = capture.get(CAP_PROP_FRAME_WIDTH)? as i32;
        let height = capture.get(CAP_PROP_FRAME_HEIGHT)? as i32;
        
        let frame_delay_ms = if fps > 0.0 {
            (1000.0 / fps).round() as i32
        } else {
            33
        };
        
        println!("Video file opened successfully!");
        println!("  Resolution: {}x{}", width, height);
        println!("  FPS: {:.2}", fps);
        println!("  Total frames: {}", frame_count);
        println!();
        
        Ok(Self {
            capture,
            fps,
            frame_delay_ms,
            width,
            height,
        })
    }
}

// impl FrameSource for FileSource
impl FrameSource for FileSource {
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>> {
        let mut frame = Mat::default();
        self.capture.read(&mut frame)?;
        
        if frame.empty() {
            return Ok(None);
        }
        
        Ok(Some(frame))
    }
    
    fn fps(&self) -> f64 {
        self.fps
    }
    
    fn frame_delay_ms(&self) -> i32 {
        self.frame_delay_ms
    }
    
    fn is_live(&self) -> bool {
        false
    }
    
    fn dimensions(&self) -> (i32, i32) {
        (self.width, self.height)
    }
}

// StreamSource - For YouTube livestreams (via yt-dlp)
// same deal as file source, some fields were needed for initial building 
// some can be removed
#[allow(dead_code)]
pub struct StreamSource {
    capture: VideoCapture,
    fps: f64,
    frame_delay_ms: i32,
    width: i32,
    height: i32,
    youtube_url: String,
}

impl StreamSource {
    // Create a new stream source from a YouTube URL
    // Requires yt-dlp to be installed and available in PATH
    pub fn new(youtube_url: &str) -> Result<Self, Box<dyn Error>> {
        println!("Connecting to YouTube stream: {}", youtube_url);
        
        // Get the direct stream URL using yt-dlp
        let stream_url = Self::get_stream_url(youtube_url)?;
        println!("Stream URL acquired");
        
        // Open the stream with OpenCV
        let capture = VideoCapture::from_file(&stream_url, CAP_ANY)?;
        
        if !capture.is_opened()? {
            return Err("Failed to open stream".into());
        }
        
        // Get stream properties (may not be accurate for all streams)
        let fps = capture.get(CAP_PROP_FPS)?;
        let fps = if fps > 0.0 && fps < 120.0 { fps } else { 30.0 }; // Default to 30 if unreliable
        
        let width = capture.get(CAP_PROP_FRAME_WIDTH)? as i32;
        let height = capture.get(CAP_PROP_FRAME_HEIGHT)? as i32;
        
        let frame_delay_ms = (1000.0 / fps).round() as i32;
        
        println!("Stream connected successfully!");
        println!("  Resolution: {}x{}", width, height);
        println!("  FPS: {:.2} (estimated)", fps);
        println!();
        
        Ok(Self {
            capture,
            fps,
            frame_delay_ms,
            width,
            height,
            youtube_url: youtube_url.to_string(),
        })
    }
    
    // Use yt-dlp to extract the direct stream URL from a YouTube URL
    fn get_stream_url(youtube_url: &str) -> Result<String, Box<dyn Error>> {
        println!("Extracting stream URL with yt-dlp...");
        
        let output = Command::new("yt-dlp")
            .args([
                // Video-only is fine (OpenCV ignores audio); YouTube livestreams
                // often no longer offer combined audio+video formats
                "-f", "bv*[height<=1080][ext=mp4]/bv*[height<=1080]/best",
                "-g",                         // Just print the URL, don't download
                youtube_url,
            ])
            .output()?;
        
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("yt-dlp failed: {}", stderr).into());
        }
        
        let url = String::from_utf8(output.stdout)?
            .trim()
            .to_string();
        
        if url.is_empty() {
            return Err("yt-dlp returned empty URL".into());
        }
        
        Ok(url)
    }
    
    // Attempt to reconnect to the stream (useful if URL expires)
    // however for the length our presentation and livestream picked
    // this never came up as being needed, but still thought I'd leave it in
    #[allow(dead_code)]
    pub fn reconnect(&mut self) -> Result<(), Box<dyn Error>> {
        println!("Attempting to reconnect to stream...");
        
        let stream_url = Self::get_stream_url(&self.youtube_url)?;
        self.capture = VideoCapture::from_file(&stream_url, CAP_ANY)?;
        
        if !self.capture.is_opened()? {
            return Err("Failed to reconnect to stream".into());
        }
        
        println!("Reconnected successfully!");
        Ok(())
    }
}

// impl Framesource for StreamSource
impl FrameSource for StreamSource {
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>> {
        let mut frame = Mat::default();
        self.capture.read(&mut frame)?;
        
        // For live streams, empty frame might mean temporary issue, not end of stream
        if frame.empty() {
            return Ok(None);
        }
        
        Ok(Some(frame))
    }
    
    fn fps(&self) -> f64 {
        self.fps
    }
    
    fn frame_delay_ms(&self) -> i32 {
        self.frame_delay_ms
    }
    
    fn is_live(&self) -> bool {
        true
    }
    
    fn dimensions(&self) -> (i32, i32) {
        (self.width, self.height)
    }
}