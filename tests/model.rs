// End-to-end check of the real model on a frame from the sample clip (no window).
// Skipped if the Git LFS files haven't been pulled.

use final_project::classifier::{BirdClassifier, ModelConfig};
use final_project::source::{FileSource, FrameSource};
use final_project::video::{Display, Region};
use opencv::prelude::*;
use std::fs;

fn lfs_files_present() -> bool {
    let big = |p: &str| fs::metadata(p).map(|m| m.len() > 1_000_000).unwrap_or(false);
    let ok = big("model.onnx") && big("bird_feeder_clip.mp4");
    if !ok {
        eprintln!("skipping: model.onnx / bird_feeder_clip.mp4 missing (run `git lfs pull`)");
    }
    ok
}

fn first_frame_crop() -> Mat {
    let mut source = FileSource::new("bird_feeder_clip.mp4").unwrap();
    let frame = source.next_frame().unwrap().expect("clip has at least one frame");
    let rect = Region::new(150, 75, 500).rect(frame.cols(), frame.rows()).unwrap();
    Display::crop(&frame, rect).unwrap()
}

#[test]
fn classifies_a_video_frame() {
    if !lfs_files_present() {
        return;
    }
    let config = ModelConfig::from_files("config.json", "preprocessor_config.json").unwrap();
    assert_eq!(config.labels.len(), 525);

    let classifier = BirdClassifier::new("model.onnx", config).unwrap();
    let result = classifier.classify(&first_frame_crop()).unwrap();
    result.print_summary();

    assert!(!result.species.is_empty());
    assert!(result.confidence > 0.0 && result.confidence <= 1.0);
    assert_eq!(result.top_5.len(), 5);
    assert!(result.top_5.windows(2).all(|w| w[0].2 >= w[1].2));
}

#[test]
fn species_filter_limits_predictions() {
    if !lfs_files_present() {
        return;
    }
    let list = std::env::temp_dir().join("bird_species_filter_test.txt");
    fs::write(&list, "# test list\nNorthern Cardinal\nAMERICAN GOLDFINCH\n").unwrap();

    let config = ModelConfig::from_files("config.json", "preprocessor_config.json")
        .unwrap()
        .with_species_filter(&list)
        .unwrap();
    let classifier = BirdClassifier::new("model.onnx", config).unwrap();
    let result = classifier.classify(&first_frame_crop()).unwrap();

    assert!(["NORTHERN CARDINAL", "AMERICAN GOLDFINCH"].contains(&result.species.as_str()));
    let total: f32 = result.top_5.iter().take(2).map(|t| t.2).sum();
    assert!((total - 1.0).abs() < 1e-4, "all probability mass should be on the 2 allowed species");
}

#[test]
fn species_filter_rejects_unknown_names() {
    let list = std::env::temp_dir().join("bird_species_filter_bad.txt");
    fs::write(&list, "Not A Real Bird\n").unwrap();
    let err = ModelConfig::from_files("config.json", "preprocessor_config.json")
        .unwrap()
        .with_species_filter(&list)
        .err()
        .expect("unknown species should be an error");
    assert!(err.to_string().contains("Not A Real Bird"));
}
