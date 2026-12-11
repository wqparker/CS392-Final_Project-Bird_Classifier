use opencv::{
    core::{Mat, Point, Rect, Scalar},
    highgui, imgproc,
    prelude::*,
};
use std::error::Error;

// Defines a region of interest for classification
// Position is defined as offset from frame center
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub offset_x: i32, // from center, negative = left
    pub offset_y: i32, // from center, negative = up, made sense at the time to think like array coords
    pub size: i32,     // square side length; the model works best on square crops
}

impl Region {
    // Create a square region at an offset from center
    pub fn new(offset_x: i32, offset_y: i32, size: i32) -> Self {
        Self { offset_x, offset_y, size }
    }

    // Pixel rectangle for this region in a frame of the given size.
    // If the region would hang off the edge it is shifted back inside the frame
    // (keeping it square); if it is bigger than the frame it is shrunk to fit.
    // Returns None for an empty frame.
    pub fn rect(&self, frame_width: i32, frame_height: i32) -> Option<Rect> {
        let size = self.size.min(frame_width).min(frame_height);
        if size <= 0 {
            return None;
        }

        let x = frame_width / 2 + self.offset_x - size / 2;
        let y = frame_height / 2 + self.offset_y - size / 2;

        Some(Rect::new(
            x.clamp(0, frame_width - size),
            y.clamp(0, frame_height - size),
            size,
            size,
        ))
    }
}

// Display and drawing utilities for video frame
// our functionality to create output frames and draw overlays
pub struct Display;

impl Display {
    // Create a named window
    pub fn create_window(window_name: &str) -> Result<(), Box<dyn Error>> {
        if highgui::named_window(window_name, highgui::WINDOW_OPENGL).is_err() {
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

    // Display a frame and wait up to delay_ms for a key press
    // Returns true if user requested quit ('q' key or closed window)
    pub fn show_frame(window_name: &str, frame: &Mat, delay_ms: i32) -> Result<bool, Box<dyn Error>> {
        highgui::imshow(window_name, frame)?;

        // wait_key(0) would block forever, so always wait at least 1 ms
        let key = highgui::wait_key(delay_ms.max(1))?;
        let quit_key = matches!((key & 0xFF) as u8, b'q' | b'Q');

        let window_closed = highgui::get_window_property(window_name, highgui::WND_PROP_VISIBLE)
            .unwrap_or(-1.0)
            < 1.0;

        Ok(quit_key || window_closed)
    }

    // Draw text on a frame
    pub fn draw_text(
        frame: &mut Mat,
        text: &str,
        origin: Point,
        color: (f64, f64, f64),
        font_scale: f64,
        thickness: i32,
    ) -> Result<(), Box<dyn Error>> {
        imgproc::put_text(
            frame,
            text,
            origin,
            imgproc::FONT_HERSHEY_SIMPLEX,
            font_scale,
            Scalar::new(color.0, color.1, color.2, 0.0),
            thickness,
            imgproc::LINE_AA,
            false,
        )?;
        Ok(())
    }

    // Draw a bounding box with a label in its top-left corner
    pub fn draw_labeled_box(
        frame: &mut Mat,
        rect: Rect,
        label: &str,
        color: (f64, f64, f64),
        box_thickness: i32,
        font_scale: f64,
        text_thickness: i32,
    ) -> Result<(), Box<dyn Error>> {
        imgproc::rectangle(
            frame,
            rect,
            Scalar::new(color.0, color.1, color.2, 0.0),
            box_thickness,
            imgproc::LINE_8,
            0,
        )?;
        let origin = Point::new(rect.x + 5, rect.y + 25);
        Self::draw_text(frame, label, origin, color, font_scale, text_thickness)
    }

    // Copy a rectangle out of a frame as its own (continuous) BGR Mat
    pub fn crop(frame: &Mat, rect: Rect) -> Result<Mat, Box<dyn Error>> {
        Ok(Mat::roi(frame, rect)?.try_clone()?)
    }
}

// Colors in BGR format
pub mod colors {
    pub const RED: (f64, f64, f64) = (0.0, 0.0, 255.0);
    pub const GREEN: (f64, f64, f64) = (0.0, 255.0, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_region_is_centered() {
        let r = Region::new(0, 0, 100).rect(1920, 1080).unwrap();
        assert_eq!((r.x, r.y, r.width, r.height), (910, 490, 100, 100));
    }

    #[test]
    fn offset_region_moves_from_center() {
        let r = Region::new(775, -100, 300).rect(1920, 1080).unwrap();
        assert_eq!((r.x, r.y), (1585, 290));
    }

    #[test]
    fn region_past_edge_is_shifted_inside() {
        // 775 right of center on a 720p frame would overflow the right edge
        let r = Region::new(775, -100, 300).rect(1280, 720).unwrap();
        assert_eq!((r.x, r.width), (1280 - 300, 300));
        assert!(r.y >= 0 && r.y + r.height <= 720);
    }

    #[test]
    fn region_bigger_than_frame_is_shrunk() {
        let r = Region::new(0, 0, 1000).rect(640, 360).unwrap();
        assert_eq!((r.x, r.y, r.width, r.height), (140, 0, 360, 360));
    }

    #[test]
    fn empty_frame_has_no_rect() {
        assert!(Region::new(0, 0, 100).rect(0, 0).is_none());
    }
}
