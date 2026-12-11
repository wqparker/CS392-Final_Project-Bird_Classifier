use opencv::{
    core::Mat,
    prelude::*,
    videoio::{VideoCapture, CAP_ANY, CAP_PROP_FPS, CAP_PROP_FRAME_COUNT, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH},
};
use std::error::Error;
use std::process::Command;
use std::thread;
use std::time::Duration;

// Trait for anything that can provide video frames, be it from video in file path or livestream
pub trait FrameSource {
    // Get the next frame, or None if the source is exhausted
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>>;

    // Target delay between frames in milliseconds (1000 / fps)
    fn frame_delay_ms(&self) -> i32;

    // Whether this is a live source (affects end-of-stream behavior)
    fn is_live(&self) -> bool;
}

// Open a capture and print its properties; shared by both sources.
// Returns the capture and its fps (falling back to 30 if the reported value is unusable)
fn open_capture(path: &str) -> Result<(VideoCapture, f64), Box<dyn Error>> {
    let capture = VideoCapture::from_file(path, CAP_ANY)?;
    if !capture.is_opened()? {
        return Err(format!("OpenCV could not open: {path}").into());
    }

    let fps = capture.get(CAP_PROP_FPS)?;
    let fps = if fps > 0.0 && fps < 120.0 { fps } else { 30.0 };
    println!(
        "  Resolution: {}x{}",
        capture.get(CAP_PROP_FRAME_WIDTH)? as i32,
        capture.get(CAP_PROP_FRAME_HEIGHT)? as i32
    );
    println!("  FPS: {fps:.2}");
    Ok((capture, fps))
}

fn delay_for(fps: f64) -> i32 {
    (1000.0 / fps).round() as i32
}

// FileSource - For local video files
pub struct FileSource {
    capture: VideoCapture,
    frame_delay_ms: i32,
}

impl FileSource {
    pub fn new(video_path: &str) -> Result<Self, Box<dyn Error>> {
        println!("Opening video file: {video_path}");
        let (capture, fps) = open_capture(video_path)?;
        println!("  Total frames: {}\n", capture.get(CAP_PROP_FRAME_COUNT)? as i64);

        Ok(Self { capture, frame_delay_ms: delay_for(fps) })
    }
}

impl FrameSource for FileSource {
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>> {
        let mut frame = Mat::default();
        self.capture.read(&mut frame)?;
        Ok(if frame.empty() { None } else { Some(frame) })
    }

    fn frame_delay_ms(&self) -> i32 {
        self.frame_delay_ms
    }

    fn is_live(&self) -> bool {
        false
    }
}

// StreamSource - For YouTube livestreams (via yt-dlp)
pub struct StreamSource {
    capture: VideoCapture,
    frame_delay_ms: i32,
    youtube_url: String,
}

// Consecutive failed reads before we assume the connection dropped
const MAX_FAILED_READS: u32 = 30;
// Reconnect attempts before giving up on the stream
const MAX_RECONNECTS: u32 = 3;
const RECONNECT_WAIT: Duration = Duration::from_secs(2);

impl StreamSource {
    // Create a new stream source from a YouTube URL
    // Requires yt-dlp to be installed and available in PATH
    pub fn new(youtube_url: &str) -> Result<Self, Box<dyn Error>> {
        println!("Connecting to YouTube stream: {youtube_url}");
        let stream_url = Self::get_stream_url(youtube_url)?;
        let (capture, fps) = open_capture(&stream_url)?;
        println!("Stream connected successfully!\n");

        Ok(Self {
            capture,
            frame_delay_ms: delay_for(fps),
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
                "-f",
                "bv*[height<=1080][ext=mp4]/bv*[height<=1080]/best",
                "-g", // Just print the URL, don't download
                youtube_url,
            ])
            .output()
            .map_err(|e| format!("could not run yt-dlp (is it installed and on PATH?): {e}"))?;

        if !output.status.success() {
            return Err(format!("yt-dlp failed: {}", String::from_utf8_lossy(&output.stderr)).into());
        }

        // With video-only formats yt-dlp may print several URLs; the first is the video
        let stdout = String::from_utf8(output.stdout)?;
        let url = stdout.lines().next().unwrap_or("").trim().to_string();
        if url.is_empty() {
            return Err("yt-dlp returned empty URL".into());
        }
        Ok(url)
    }

    // Re-run yt-dlp and reopen the stream; YouTube stream URLs expire after a few hours
    fn reconnect(&mut self) -> Result<(), Box<dyn Error>> {
        let stream_url = Self::get_stream_url(&self.youtube_url)?;
        let (capture, fps) = open_capture(&stream_url)?;
        self.capture = capture;
        self.frame_delay_ms = delay_for(fps);
        Ok(())
    }

    // Try a run of reads; a single empty read on a stream is often just a hiccup
    fn try_read(&mut self) -> Option<Mat> {
        for _ in 0..MAX_FAILED_READS {
            let mut frame = Mat::default();
            if self.capture.read(&mut frame).unwrap_or(false) && !frame.empty() {
                return Some(frame);
            }
        }
        None
    }
}

impl FrameSource for StreamSource {
    fn next_frame(&mut self) -> Result<Option<Mat>, Box<dyn Error>> {
        if let Some(frame) = self.try_read() {
            return Ok(Some(frame));
        }

        for attempt in 1..=MAX_RECONNECTS {
            println!("\nStream stalled, reconnecting (attempt {attempt}/{MAX_RECONNECTS})...");
            thread::sleep(RECONNECT_WAIT);
            match self.reconnect() {
                Ok(()) => {
                    if let Some(frame) = self.try_read() {
                        println!("Reconnected successfully!\n");
                        return Ok(Some(frame));
                    }
                }
                Err(e) => println!("Reconnect failed: {e}"),
            }
        }

        Ok(None)
    }

    fn frame_delay_ms(&self) -> i32 {
        self.frame_delay_ms
    }

    fn is_live(&self) -> bool {
        true
    }
}
