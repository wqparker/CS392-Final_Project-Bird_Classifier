use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use tract_onnx::prelude::*;

// CONFIGURATION

// Shape of preprocessor_config.json (only the fields we use)
#[derive(Deserialize)]
struct PreprocessorJson {
    image_mean: [f32; 3],
    image_std: [f32; 3],
    size: SizeJson,
}

#[derive(Deserialize)]
struct SizeJson {
    height: u32,
    width: u32,
}

// Shape of config.json (only the fields we use)
#[derive(Deserialize)]
struct ModelJson {
    id2label: HashMap<String, String>,
}

// Hyperparameter values read from the HuggingFace JSON files, fed to the model
pub struct ModelConfig {
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub input_size: i32,
    // labels[i] is the species name for class index i
    pub labels: Vec<String>,
    // allowed[i] == false masks class i out before softmax (see with_species_filter)
    pub allowed: Option<Vec<bool>>,
}

impl ModelConfig {
    pub fn from_files(
        config_path: impl AsRef<Path>,
        prep_config_path: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn Error>> {
        let prep: PreprocessorJson = serde_json::from_str(&fs::read_to_string(prep_config_path)?)?;
        if prep.size.height != prep.size.width {
            return Err("only square model inputs are supported".into());
        }

        let model: ModelJson = serde_json::from_str(&fs::read_to_string(config_path)?)?;
        let mut labels = vec![String::new(); model.id2label.len()];
        for (idx, name) in model.id2label {
            let idx: usize = idx.parse().map_err(|_| format!("bad class index in id2label: {idx}"))?;
            let slot = labels
                .get_mut(idx)
                .ok_or_else(|| format!("class index {idx} out of range in id2label"))?;
            *slot = name;
        }

        Ok(Self {
            mean: prep.image_mean,
            std: prep.image_std,
            input_size: prep.size.height as i32,
            labels,
            allowed: None,
        })
    }

    // Restrict predictions to the species listed in a text file (one name per line,
    // case-insensitive, blank lines and lines starting with # ignored).
    // The model was trained on 525 species worldwide; most can't appear at a given
    // feeder, so masking them out removes a whole class of misidentifications.
    pub fn with_species_filter(mut self, path: impl AsRef<Path>) -> Result<Self, Box<dyn Error>> {
        let text = fs::read_to_string(path)?;
        let mut allowed = vec![false; self.labels.len()];
        let mut unknown = Vec::new();

        for line in text.lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match self.labels.iter().position(|l| l.eq_ignore_ascii_case(line)) {
                Some(i) => allowed[i] = true,
                None => unknown.push(line.to_string()),
            }
        }

        if !unknown.is_empty() {
            return Err(format!(
                "species not found in model labels (check spelling against config.json): {}",
                unknown.join(", ")
            )
            .into());
        }
        if !allowed.iter().any(|&a| a) {
            return Err("species filter file contains no species".into());
        }

        self.allowed = Some(allowed);
        Ok(self)
    }
}

// BIRD CLASSIFIER
// combine config with onnx file that contains model architecture
pub struct BirdClassifier {
    model: Arc<TypedRunnableModel>,
    config: ModelConfig,
}

impl BirdClassifier {
    pub fn new(model_path: impl AsRef<Path>, config: ModelConfig) -> TractResult<Self> {
        println!("Loading ONNX model from {}...", model_path.as_ref().display());
        let model = tract_onnx::onnx()
            .model_for_path(model_path)?
            .into_optimized()?
            .into_runnable()?;
        println!("Model loaded successfully!\n");

        Ok(Self { model, config })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    // Turn a BGR image (any size, e.g. a region cropped from an OpenCV frame) into the
    // model's [1, 3, H, W] normalized RGB tensor. Resize and colour conversion are done
    // by OpenCV, which is SIMD-optimized and avoids any per-pixel FFI calls.
    fn preprocess(&self, bgr: &Mat) -> Result<Tensor, Box<dyn Error>> {
        let s = self.config.input_size;

        let mut resized = Mat::default();
        imgproc::resize(bgr, &mut resized, Size::new(s, s), 0.0, 0.0, imgproc::INTER_LINEAR)?;

        let mut rgb = Mat::default();
        imgproc::cvt_color_def(&resized, &mut rgb, imgproc::COLOR_BGR2RGB)?;

        // rgb is freshly allocated, so its data is continuous: HWC, u8
        let pixels = rgb.data_bytes()?;
        let plane = (s * s) as usize;
        let mut chw = vec![0f32; 3 * plane];
        for (i, px) in pixels.chunks_exact(3).enumerate() {
            for c in 0..3 {
                chw[c * plane + i] = (px[c] as f32 / 255.0 - self.config.mean[c]) / self.config.std[c];
            }
        }

        Ok(Tensor::from_shape(&[1, 3, s as usize, s as usize], &chw)?)
    }

    // Run the model on a preprocessed tensor; returns class probabilities
    fn run_inference(&self, input: Tensor) -> Result<Vec<f32>, Box<dyn Error>> {
        let result = self.model.run(tvec!(input.into()))?;
        let mut logits: Vec<f32> = result[0].to_plain_array_view::<f32>()?.iter().copied().collect();

        if let Some(allowed) = &self.config.allowed {
            for (logit, &ok) in logits.iter_mut().zip(allowed) {
                if !ok {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }

        // The model outputs raw logits, so softmax is always needed
        Ok(softmax(&logits))
    }

    // Classify a BGR image, e.g. a region cropped from a video frame
    pub fn classify(&self, bgr: &Mat) -> Result<ClassificationResult, Box<dyn Error>> {
        let input = self.preprocess(bgr)?;
        let probabilities = self.run_inference(input)?;
        Ok(ClassificationResult::new(&probabilities, &self.config.labels))
    }
}

// CLASSIFICATION RESULT

pub struct ClassificationResult {
    pub class_index: usize,
    pub species: String,
    pub confidence: f32,
    // (class index, species, probability), highest first
    pub top_5: Vec<(usize, String, f32)>,
}

impl ClassificationResult {
    pub fn new(probabilities: &[f32], labels: &[String]) -> Self {
        let mut order: Vec<usize> = (0..probabilities.len()).collect();
        order.sort_unstable_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));

        let name = |i: usize| labels.get(i).cloned().unwrap_or_else(|| "Unknown Species".to_string());

        let top_5 = order.iter().take(5).map(|&i| (i, name(i), probabilities[i])).collect();
        let best = order[0];

        Self {
            class_index: best,
            species: name(best),
            confidence: probabilities[best],
            top_5,
        }
    }

    pub fn print_summary(&self) {
        println!("Predicted Bird: {}", self.species);
        println!("Confidence: {:.2}%", self.confidence * 100.0);
        println!("\nTop 5 Predictions:");
        for (rank, (idx, name, prob)) in self.top_5.iter().enumerate() {
            println!("  {}. {} (class {}) - {:.2}%", rank + 1, name, idx, prob * 100.0);
        }
    }
}

// UTILITY FUNCTIONS
// softmax: turns raw logits into probabilities that sum to 1.
// Logits of -inf (masked-out classes) get probability 0.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_preserves_order() {
        let p = softmax(&[1.0, 3.0, 2.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[1] > p[2] && p[2] > p[0]);
    }

    #[test]
    fn softmax_is_stable_for_large_logits() {
        let p = softmax(&[1000.0, 1000.0]);
        assert!((p[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn softmax_masked_classes_get_zero() {
        let p = softmax(&[2.0, f32::NEG_INFINITY, 1.0]);
        assert_eq!(p[1], 0.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn result_picks_highest_probability() {
        let labels: Vec<String> = ["A", "B", "C"].iter().map(|s| s.to_string()).collect();
        let r = ClassificationResult::new(&[0.2, 0.7, 0.1], &labels);
        assert_eq!(r.class_index, 1);
        assert_eq!(r.species, "B");
        assert_eq!(r.top_5.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 0, 2]);
    }
}
