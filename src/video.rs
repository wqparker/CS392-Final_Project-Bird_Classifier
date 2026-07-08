use opencv::{
    prelude::*,
    highgui,
    imgproc,
    core::{Scalar, Point, Rect, Mat, Vec3b},
};
use std::error::Error;

// Defines a region of interest for classification
// Position is defined as offset from frame center
#[derive(Clone)]
pub struct Region {
    pub offset_x: i32,  // from center, negative = left
    pub offset_y: i32,  // from center, negative = up, made sense at the time to think like array coords
    pub width: i32,
    pub height: i32,
}

// some small, helpful calls when I was initially building out the working of 
// this system, but for final livestream I needed to hardcode things a bit
impl Region {
    // Create a centered square region
    pub fn centered(size: i32) -> Self {
        Self { offset_x: 0, offset_y: 0, width: size, height: size }
    }
    
    // Create a square region at an offset from center
    pub fn new(offset_x: i32, offset_y: i32, size: i32) -> Self {
        Self { offset_x, offset_y, width: size, height: size }
    }
    
    // Create a rectangular region at an offset from center
    // looked into trying rect shapes but model worked best with squares
    #[allow(dead_code)]
    pub fn new_rect(offset_x: i32, offset_y: i32, width: i32, height: i32) -> Self {
        Self { offset_x, offset_y, width, height }
    }
    
    // Calculate the top-left (x, y) position given frame dimensions
    pub fn top_left(&self, frame_width: i32, frame_height: i32) -> (i32, i32) {
        let center_x = frame_width / 2;
        let center_y = frame_height / 2;
        
        let x = center_x + self.offset_x - self.width / 2;
        let y = center_y + self.offset_y - self.height / 2;
        
        (x, y)
    }
}

// Holds extracted region data for classification
pub struct RegionData {
    pub bytes: Vec<u8>,   // BGR bytes
    pub width: u32,
    pub height: u32,
}

// Display and drawing utilities for video frame
// our functionality to create output frames and draw overlays
pub struct Display;

impl Display {
    // Create a named window
    pub fn create_window(window_name: &str) -> Result<(), Box<dyn Error>> {
        let result = highgui::named_window(window_name, highgui::WINDOW_OPENGL);
        
        if result.is_err() {
            println!("OpenGL window not available, falling back to default");
            highgui::named_window(window_name, highgui::WINDOW_AUTOSIZE)?;
        }
        
        Ok(())
    }
    
    // Destroy a named window
    pub fn destroy_window(window_name: &str) -> Result<(), Box<dyn Error>> {
        highgui::destroy_window(window_name)?;
        Ok(())
    }
    
    // Display a frame in a window with specified delay
    // Returns true if user requested quit ('q' key or closed window)
    pub fn show_frame(
        window_name: &str,
        frame: &Mat,
        delay_ms: i32,
    ) -> Result<bool, Box<dyn Error>> {
        highgui::imshow(window_name, frame)?;
        
        let key = highgui::wait_key(delay_ms)?;
        
        // Check if 'q' or 'Q' pressed
        // just for easier keyboard signal to close
        let quit_key = (key & 0xFF) == ('q' as i32) || (key & 0xFF) == ('Q' as i32);
        
        // Check if window was closed
        let window_closed = highgui::get_window_property(
            window_name,
            highgui::WND_PROP_VISIBLE
        ).unwrap_or(-1.0) < 1.0;
        
        Ok(quit_key || window_closed)
    }
    
    // Draw text on a frame
    pub fn draw_text(
        frame: &mut Mat,
        text: &str,
        x: i32,
        y: i32,
        color: (f64, f64, f64),
        font_scale: f64,
        thickness: i32,
    ) -> Result<(), Box<dyn Error>> {
        let scalar_color = Scalar::new(color.0, color.1, color.2, 0.0);
        let position = Point::new(x, y);
        
        imgproc::put_text(
            frame,
            text,
            position,
            imgproc::FONT_HERSHEY_SIMPLEX,
            font_scale,
            scalar_color,
            thickness,
            imgproc::LINE_AA,
            false,
        )?;
        
        Ok(())
    }
    
    // Draw a bounding box on a frame
    pub fn draw_box(
        frame: &mut Mat,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        color: (f64, f64, f64),
        thickness: i32,
    ) -> Result<(), Box<dyn Error>> {
        let rect = Rect::new(x, y, width, height);
        let scalar_color = Scalar::new(color.0, color.1, color.2, 0.0);
        
        imgproc::rectangle(
            frame,
            rect,
            scalar_color,
            thickness,
            imgproc::LINE_8,
            0,
        )?;
        
        Ok(())
    }
    
    // Draw a bounding box with a label for a given region
    // Returns the box coordinates (x, y) for reference
    pub fn draw_labeled_box(
        frame: &mut Mat,
        region: &Region,
        label: &str,
        color: (f64, f64, f64),
        box_thickness: i32,
        font_scale: f64,
        text_thickness: i32,
    ) -> Result<(i32, i32), Box<dyn Error>> {
        let (x, y) = region.top_left(frame.cols(), frame.rows());
        
        Self::draw_box(frame, x, y, region.width, region.height, color, box_thickness)?;
        
        let text_x = x + 5;
        let text_y = y + 25;
        
        Self::draw_text(frame, label, text_x, text_y, color, font_scale, text_thickness)?;
        
        Ok((x, y))
    }
    
    // Extract a region from a frame as raw BGR bytes
    pub fn extract_region(
        frame: &Mat,
        region: &Region,
    ) -> Result<RegionData, Box<dyn Error>> {
        let (x, y) = region.top_left(frame.cols(), frame.rows());
        
        let roi = Rect::new(x, y, region.width, region.height);
        let region_mat = Mat::roi(frame, roi)?;
        
        let mut bytes = Vec::with_capacity((region.width * region.height * 3) as usize);
        
        for row in 0..region.height {
            for col in 0..region.width {
                let pixel = region_mat.at_2d::<Vec3b>(row, col)?;
                bytes.push(pixel[0]); // B
                bytes.push(pixel[1]); // G
                bytes.push(pixel[2]); // R
            }
        }
        
        Ok(RegionData {
            bytes,
            width: region.width as u32,
            height: region.height as u32,
        })
    }
}

// Colors in BGR format I ended up using
pub mod colors {
    pub const RED: (f64, f64, f64) = (0.0, 0.0, 255.0);
    pub const GREEN: (f64, f64, f64) = (0.0, 255.0, 0.0);
}