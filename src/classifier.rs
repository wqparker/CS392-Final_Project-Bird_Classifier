use tract_onnx::prelude::*;
use ndarray::Array4;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::error::Error;

// CONFIGURATION

pub struct ModelConfig {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub input_size: u32,
    pub labels: HashMap<String, String>,
}

// config object to read in json file of hyperparamter values to feed to model
impl ModelConfig {
    pub fn from_files(config_path: &str, prep_config_path: &str) -> Result<Self, Box<dyn Error>> {
        // grab config values
        let prep_config: Value = serde_json::from_str(
            &fs::read_to_string(prep_config_path)?
        )?;
        
        let mean: Vec<f32> = prep_config["image_mean"]
            .as_array()
            .ok_or("image_mean not found in config")?
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        
        let std: Vec<f32> = prep_config["image_std"]
            .as_array()
            .ok_or("image_std not found in config")?
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        
        let input_size = prep_config["size"]["height"].as_u64().unwrap() as u32;
        
        // Load class labels
        let config: Value = serde_json::from_str(
            &fs::read_to_string(config_path)?
        )?;
        
        let labels: HashMap<String, String> = config["id2label"]
            .as_object()
            .ok_or("id2label not found in config.json")?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();
        
        Ok(Self {
            mean,
            std,
            input_size,
            labels,
        })
    }
}

// BIRD CLASSIFIER
// combine config with onnx file that contains model architexture
pub struct BirdClassifier {
    model: SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>,
    config: ModelConfig,
}

impl BirdClassifier {
    pub fn new(model_path: &str, config: ModelConfig) -> TractResult<Self> {
        println!("Loading ONNX model from {}...", model_path);
        let model = tract_onnx::onnx()
            .model_for_path(model_path)?
            .into_optimized()?
            .into_runnable()?;
        println!("Model loaded successfully!\n");
        
        Ok(Self { model, config })
    }
    
    // Preprocess image from file path (original method for early testing)
    #[allow(dead_code)]
    fn preprocess_image(&self, image_path: &str) -> TractResult<Array4<f32>> {
        println!("Loading and preprocessing image: {}", image_path);
        
        let img = image::open(image_path)
            .expect("Failed to open image");
        
        let img = img.resize_exact(
            self.config.input_size,
            self.config.input_size,
            image::imageops::FilterType::Lanczos3
        );
        let img = img.to_rgb8();
        
        println!("Image resized to {}x{}", self.config.input_size, self.config.input_size);
        
        let mut input_array = Array4::<f32>::zeros((
            1,
            3,
            self.config.input_size as usize,
            self.config.input_size as usize
        ));
        
        for y in 0..self.config.input_size {
            for x in 0..self.config.input_size {
                let pixel = img.get_pixel(x, y);
                
                for c in 0..3 {
                    let normalized = pixel[c] as f32 / 255.0;
                    let standardized = (normalized - self.config.mean[c]) / self.config.std[c];
                    input_array[[0, c, y as usize, x as usize]] = standardized;
                }
            }
        }
        
        println!("Preprocessing complete\n");
        Ok(input_array)
    }
    
    // Preprocess image from raw BGR bytes (from OpenCV Mat)
    // This avoids disk I/O by working directly with memory to dynamically 
    // and quickly pass frames from video to model
    fn preprocess_from_bgr_bytes(
        &self,
        bgr_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Array4<f32>, Box<dyn Error>> {
        // Create an RGB image buffer from BGR data
        // OpenCV uses BGR, but the image crate expects RGB
        let mut rgb_data = Vec::with_capacity(bgr_data.len());
        for chunk in bgr_data.chunks(3) {
            if chunk.len() == 3 {
                rgb_data.push(chunk[2]); // R
                rgb_data.push(chunk[1]); // G
                rgb_data.push(chunk[0]); // B
            }
        }
        
        // Create image from raw RGB data
        let img: image::RgbImage = image::ImageBuffer::from_raw(width, height, rgb_data)
            .ok_or("Failed to create image from bytes")?;
        
        // Convert to DynamicImage for resizing
        let img = image::DynamicImage::ImageRgb8(img);
        
        // Resize to model input size
        let img = img.resize_exact(
            self.config.input_size,
            self.config.input_size,
            image::imageops::FilterType::Lanczos3
        );
        let img = img.to_rgb8();
        
        // Create normalized array
        let mut input_array = Array4::<f32>::zeros((
            1,
            3,
            self.config.input_size as usize,
            self.config.input_size as usize
        ));
        
        for y in 0..self.config.input_size {
            for x in 0..self.config.input_size {
                let pixel = img.get_pixel(x, y);
                
                for c in 0..3 {
                    let normalized = pixel[c] as f32 / 255.0;
                    let standardized = (normalized - self.config.mean[c]) / self.config.std[c];
                    input_array[[0, c, y as usize, x as usize]] = standardized;
                }
            }
        }
        
        Ok(input_array)
    }
    
    // method that runs the model on a processed image/frame
    fn run_inference(&self, input: Array4<f32>) -> TractResult<Vec<f32>> {
        let tensor: Tensor = input.into_dyn().into();
        let result = self.model.run(tvec!(tensor.into()))?;
        
        let output = result[0].to_array_view::<f32>()?;
        let output_sum: f32 = output.iter().sum();
        
        // Check if we need to apply softmax (we should as base model output is not softmaxed)
        let probabilities: Vec<f32> = if (output_sum - 1.0).abs() > 0.1 {
            let logits: Vec<f32> = output.iter().cloned().collect();
            softmax(&logits)
        } else {
            output.iter().cloned().collect()
        };
        
        Ok(probabilities)
    }
    
    // Classify from file path (original method)
    #[allow(dead_code)]
    pub fn classify(&self, image_path: &str) -> TractResult<ClassificationResult> {
        let input = self.preprocess_image(image_path)?;
        let probabilities = self.run_inference(input)?;
        
        Ok(ClassificationResult::new(probabilities, &self.config.labels))
    }
    
    // Classify directly from BGR bytes (in-memory, no disk I/O)
    // This is the preferred method for video frame classification
    pub fn classify_from_bgr(
        &self,
        bgr_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<ClassificationResult, Box<dyn Error>> {
        let input = self.preprocess_from_bgr_bytes(bgr_data, width, height)?;
        let probabilities = self.run_inference(input)?;
        
        Ok(ClassificationResult::new(probabilities, &self.config.labels))
    }

    // Run a suite of test images from file path for validation (early stage testing)
    #[allow(dead_code)]
    pub fn run_test_suite(&self) {
        println!("\n=== Running Test Suite ===\n");
        
        let test_cases = vec![
            ("Cardinal_test.jpg", "Cardinal test"),
            ("3_bird_test.jpg", "Multiple birds test"),
            ("3_bird_gf.jpg", "Goldfinch within 3-bird test"),
            ("gf_closeup.jpg", "Close-crop goldfinch"),
            ("empty_feeder.jpg", "Empty feeder test"),
        ];
        
        for (image_path, description) in test_cases {
            println!("--- {} ---", description);
            
            match self.classify(image_path) {
                Ok(result) => result.print_detailed(true),
                Err(e) => println!("Error classifying {}: {}\n", image_path, e),
            }
            
            println!();
        }
    }
}

// CLASSIFICATION RESULT

pub struct ClassificationResult {
    pub top_class: (usize, String),
    pub confidence: f32,
    pub top_5: Vec<(usize, String, f32)>,
    pub all_probabilities: Vec<f32>,
}

impl ClassificationResult {
    pub fn new(probabilities: Vec<f32>, labels: &HashMap<String, String>) -> Self {
        let num_classes = probabilities.len();
        let mut indexed_probs: Vec<(usize, f32)> = (0..num_classes)
            .map(|i| (i, probabilities[i]))
            .collect();
        
        indexed_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        
        let top_idx = indexed_probs[0].0;
        let top_prob = indexed_probs[0].1;
        
        let top_class_name = labels.get(&top_idx.to_string())
            .map(|s| s.clone())
            .unwrap_or_else(|| "Unknown Species".to_string());
        
        let top_5: Vec<(usize, String, f32)> = indexed_probs
            .iter()
            .take(5)
            .map(|(idx, prob)| {
                let name = labels.get(&idx.to_string())
                    .map(|s| s.clone())
                    .unwrap_or_else(|| "Unknown".to_string());
                (*idx, name, *prob)
            })
            .collect();
        
        Self {
            top_class: (top_idx, top_class_name),
            confidence: top_prob,
            top_5,
            all_probabilities: probabilities,
        }
    }
    
    pub fn print_summary(&self) {
        println!("=== Classification Results ===\n");
        println!("Predicted Bird: {}", self.top_class.1);
        println!("Confidence: {:.2}%", self.confidence * 100.0);
        println!("Class Index: {}", self.top_class.0);
        
        println!("\nTop 5 Predictions:");
        for (rank, (idx, name, prob)) in self.top_5.iter().enumerate() {
            println!("  {}. {} (class {}) - {:.2}%", rank + 1, name, idx, prob * 100.0);
        }
    }
    
    pub fn print_detailed(&self, show_diagnostics: bool) {
        self.print_summary();
        
        if show_diagnostics {
            println!("\n=== Diagnostics ===");
            let prob_sum: f32 = self.all_probabilities.iter().sum();
            println!("Probability sum: {:.6} (should be ~1.0)", prob_sum);
            
            // Check specific class (NORTHERN CARDINAL at index 355)
            if self.all_probabilities.len() > 355 {
                println!("Class 355 (NORTHERN CARDINAL): {:.4}%", 
                         self.all_probabilities[355] * 100.0);
            }
        }
        
        println!("\n{}", "=".repeat(60));
        if self.confidence > 0.9 {
            println!("High confidence prediction!");
        } else if self.confidence > 0.5 {
            println!("Moderate confidence prediction");
        } else {
            println!("Low confidence - results may be unreliable");
        }
        println!("{}", "=".repeat(60));
    }
}

// UTILITY FUNCTIONS
// softmax function to apply to model output for interpretable, scaled probabilities
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    
    let exp_logits: Vec<f32> = logits.iter()
        .map(|&x| (x - max_logit).exp())
        .collect();
    
    let sum_exp: f32 = exp_logits.iter().sum();
    
    exp_logits.iter().map(|&x| x / sum_exp).collect()
}

// early debug code that was useful when initially getting model to run in Rust
#[allow(dead_code)]
pub fn print_diagnostics(input: &Array4<f32>, probabilities: &[f32]) {
    println!("=== Preprocessing Diagnostics ===");
    println!("Input shape: {:?}", input.shape());
    print!("   [");
    for i in 0..5 {
        print!("{:.4}", input[[0, 0, 0, i]]);
        if i < 4 { print!(", "); }
    }
    println!("]");
    
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for val in input.iter() {
        min_val = min_val.min(*val);
        max_val = max_val.max(*val);
    }
    println!("Value range: min={:.4}, max={:.4}", min_val, max_val);
    
    println!("\n=== Inference Diagnostics ===");
    println!("Output probabilities (first 5):");
    print!("   [");
    for i in 0..5.min(probabilities.len()) {
        print!("{:.6}", probabilities[i]);
        if i < 4 { print!(", "); }
    }
    println!("]");
}