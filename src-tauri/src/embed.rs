//! Meaning, as numbers: CLIP embeddings, for semantic search and tag suggestions.
//!
//! CLIP puts pictures and sentences in one 512-number space: a photo of a cat and the
//! words "a cat" land near each other. So a search query becomes a point, every meme is a
//! point, and the closest memes are the matches, with no need for the words to appear in
//! the picture (that's OCR's job) or in its filename.
//!
//! Two small ONNX models (OpenAI's CLIP ViT-B/32, quantized to 8 bits, ONNX exports by
//! Xenova), on the same ONNX Runtime as OCR (see `ocr/paddle.rs`):
//! - the *image* encoder, run once per meme by the background worker (`textindex.rs`);
//! - the *text* encoder, run on each search, and for tag names.
//!
//! Only compiled with the `semantic` Cargo feature; see `models.rs` for the download.

use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

/// Numbers per embedding.
pub use crate::semantic::DIM;

const SIZE: usize = 224;
/// CLIP's own normalization (per colour channel).
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
/// Tokens a sentence may have (CLIP's context length), start and end markers included.
const CONTEXT: usize = 77;
/// Keep embedding from hogging the CPU: it runs in the background while you work.
const THREADS: usize = 2;

fn session(path: &Path, threads: usize) -> Result<Session, String> {
    let load = || -> ort::Result<Session> {
        let mut builder = Session::builder()?.with_intra_threads(threads)?;
        builder.commit_from_file(path)
    };
    load().map_err(|e| format!("Couldn't load the search model {}: {e}", path.display()))
}

/// Scales a vector to length 1, so a dot product is a cosine similarity.
pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

// ---------- images ----------

/// Turns a picture into what the image encoder wants: 3×224×224 numbers, normalized.
///
/// The whole picture is shrunk to fit a square, with neutral padding around it, instead
/// of CLIP's usual centre crop: memes keep their words at the top and bottom, which a
/// crop of a tall image would cut off.
pub fn preprocess(img: &image::RgbaImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let (w, h) = (w.max(1), h.max(1));
    let scale = SIZE as f32 / w.max(h) as f32;
    let (nw, nh) = (((w as f32 * scale).round() as u32).clamp(1, SIZE as u32), ((h as f32 * scale).round() as u32).clamp(1, SIZE as u32));
    // Transparency onto white first (dark-on-light is what most memes are), then shrink.
    let flat = image::RgbImage::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y).0;
        let a = p[3] as u16;
        image::Rgb([0, 1, 2].map(|c| ((p[c] as u16 * a + 255 * (255 - a)) / 255) as u8))
    });
    let small = image::imageops::resize(&flat, nw, nh, image::imageops::FilterType::CatmullRom);
    let (ox, oy) = ((SIZE as u32 - nw) / 2, (SIZE as u32 - nh) / 2);

    // Padding is the mean colour, which normalizes to exactly 0: "nothing here".
    let mut out = vec![0f32; 3 * SIZE * SIZE];
    for y in 0..nh {
        for x in 0..nw {
            let p = small.get_pixel(x, y).0;
            for c in 0..3 {
                let i = c * SIZE * SIZE + (y + oy) as usize * SIZE + (x + ox) as usize;
                out[i] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

pub struct ImageEncoder {
    session: Session,
}

impl ImageEncoder {
    pub fn new(dir: &Path) -> Result<Self, String> {
        Ok(ImageEncoder { session: session(&dir.join(crate::models::CLIP_VISION.name), THREADS)? })
    }

    /// The meme's embedding (normalized, `DIM` numbers).
    pub fn embed(&mut self, path: &Path) -> Result<Vec<f32>, String> {
        let pixels = preprocess(&crate::clipboard::decode(path)?);
        let input = Tensor::from_array(([1usize, 3, SIZE, SIZE], pixels)).map_err(|e| e.to_string())?;
        let outputs = self.session.run(ort::inputs!["pixel_values" => input]).map_err(|e| format!("Couldn't read the picture's meaning: {e}"))?;
        let (_, data) = outputs["image_embeds"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if data.len() != DIM {
            return Err(format!("The search model gave {} numbers, expected {DIM}.", data.len()));
        }
        Ok(normalize(data.to_vec()))
    }
}

// ---------- text ----------

pub struct TextEncoder {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    /// Some exports of the text model also take an attention mask.
    wants_mask: bool,
}

impl TextEncoder {
    pub fn new(dir: &Path) -> Result<Self, String> {
        // Searches should answer fast and the text model is small: give it more threads.
        let session = session(&dir.join(crate::models::CLIP_TEXT.name), 4)?;
        let wants_mask = session.inputs().iter().any(|i| i.name() == "attention_mask");
        let mut tokenizer = tokenizers::Tokenizer::from_file(dir.join(crate::models::CLIP_TOKENIZER.name))
            .map_err(|e| format!("Couldn't load the search vocabulary: {e}"))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams { max_length: CONTEXT, ..Default::default() }))
            .map_err(|e| e.to_string())?;
        Ok(TextEncoder { session, tokenizer, wants_mask })
    }

    /// What `text` means (normalized, `DIM` numbers).
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let encoding = self.tokenizer.encode(text, true).map_err(|e| format!("Couldn't read the search words: {e}"))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&i| i as i64).collect();
        // No padding: CLIP reads the sentence at its end marker, so a short query is a
        // short (fast) input.
        let len = ids.len();
        let tensor = |data: Vec<i64>| Tensor::from_array(([1usize, len], data)).map_err(|e| e.to_string());
        let outputs = if self.wants_mask {
            let mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
            self.session.run(ort::inputs!["input_ids" => tensor(ids)?, "attention_mask" => tensor(mask)?])
        } else {
            self.session.run(ort::inputs!["input_ids" => tensor(ids)?])
        }
        .map_err(|e| format!("Couldn't work out what the search means: {e}"))?;
        let (_, data) = outputs["text_embeds"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if data.len() != DIM {
            return Err(format!("The search model gave {} numbers, expected {DIM}.", data.len()));
        }
        Ok(normalize(data.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_to_unit_length() {
        let v = normalize(vec![3.0, 4.0]);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        assert_eq!(normalize(vec![0.0, 0.0]), vec![0.0, 0.0], "zero stays zero, no NaN");
    }

    #[test]
    fn letterboxes_instead_of_cropping() {
        // A wide red picture, with a blue strip at its very top (like a caption).
        let img = image::RgbaImage::from_fn(448, 112, |_, y| {
            if y < 8 { image::Rgba([0, 0, 255, 255]) } else { image::Rgba([255, 0, 0, 255]) }
        });
        let px = preprocess(&img);
        assert_eq!(px.len(), 3 * SIZE * SIZE);
        let at = |c: usize, x: usize, y: usize| px[c * SIZE * SIZE + y * SIZE + x];
        // 448x112 -> 224x56, centred: rows 84..140. Above and below is padding (exactly 0).
        assert_eq!(at(0, 100, 10), 0.0, "padding above");
        assert_eq!(at(0, 100, 200), 0.0, "padding below");
        // The caption strip survived (a centre crop of a *tall* image would lose it): the
        // first picture row is blue, the next ones red.
        assert!(at(2, 100, 84) > 1.0 && at(0, 100, 84) < 0.0, "blue strip kept");
        assert!(at(0, 100, 120) > 1.0, "red body");
    }

    #[test]
    fn transparency_becomes_white() {
        let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 0]));
        let px = preprocess(&img);
        let white = (1.0 - MEAN[0]) / STD[0];
        assert!((px[SIZE * SIZE / 2 + SIZE / 2] - white).abs() < 0.05);
    }

    /// Developer tool: embeds a real library (read-only!) and dumps the vectors as JSON, to
    /// tune search and tag-suggestion thresholds against real memes.
    /// `MEMEITY_CLIP_DIR=… MEMEITY_LIBRARY=~/memeity/memeity MEMEITY_DUMP=out.json \
    ///    cargo test dump_library -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_library() {
        use serde_json::json;
        let dir = std::path::PathBuf::from(std::env::var("MEMEITY_CLIP_DIR").expect("MEMEITY_CLIP_DIR"));
        let root = std::path::PathBuf::from(std::env::var("MEMEITY_LIBRARY").expect("MEMEITY_LIBRARY"));
        let out = std::env::var("MEMEITY_DUMP").expect("MEMEITY_DUMP");
        let mut images = ImageEncoder::new(&dir).expect("image encoder");
        let mut text = TextEncoder::new(&dir).expect("text encoder");

        // Tag names, from the synced tag files.
        let mut tag_names = std::collections::BTreeMap::new();
        for e in std::fs::read_dir(root.join(".meta")).unwrap().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("tag-") {
                let v: serde_json::Value = serde_json::from_slice(&std::fs::read(e.path()).unwrap()).unwrap();
                if v["deleted"] != true {
                    tag_names.insert(v["id"].as_str().unwrap().to_string(), v["name"].as_str().unwrap().to_string());
                }
            }
        }

        let mut memes = Vec::new();
        for e in walkdir::WalkDir::new(&root).into_iter().filter_entry(|e| !e.file_name().to_string_lossy().starts_with('.') || e.depth() == 0).flatten() {
            if !e.file_type().is_file() || !crate::library::is_meme_name(&e.file_name().to_string_lossy()) {
                continue;
            }
            let md5 = crate::sync::file_md5(e.path()).unwrap();
            let sc = crate::sidecar::read(&root, &md5);
            let rel = e.path().strip_prefix(&root).unwrap().to_string_lossy().into_owned();
            let Ok(emb) = images.embed(e.path()) else { continue };
            let ocr = sc.as_ref().and_then(|s| s.ocr.as_ref()).map(|o| o.text.replace('\n', " ")).unwrap_or_default();
            let ocr_emb = if ocr.trim().is_empty() { None } else { text.embed(&ocr).ok() };
            memes.push(json!({
                "ocr_emb": ocr_emb,
                "rel": rel,
                "tags": sc.as_ref().map(|s| s.tags.iter().filter_map(|t| tag_names.get(t).cloned()).collect::<Vec<_>>()).unwrap_or_default(),
                "ocr": sc.as_ref().and_then(|s| s.ocr.as_ref()).map(|o| o.text.clone()).unwrap_or_default(),
                "emb": emb,
            }));
        }

        let words = ["cat", "dog", "anime", "angry", "crying", "this is fine", "car", "formula 1", "seal", "flirty",
            "insult", "happy", "money", "sad", "food", "love", "funny", "game", "boy", "girl", "wojak", "sleeping", "asdfgh qwerty"];
        let mut queries = serde_json::Map::new();
        for w in words.iter().copied().chain(tag_names.values().map(|s| s.as_str())) {
            for template in ["{}", "a meme about {}", "a picture of {}", "an image of {}"] {
                let q = template.replace("{}", w);
                queries.insert(q.clone(), json!(text.embed(&q).unwrap()));
            }
        }
        for q in ["a meme", "an image", "a picture", "text"] {
            queries.insert(q.into(), json!(text.embed(q).unwrap()));
        }
        std::fs::write(out, serde_json::to_vec(&json!({ "memes": memes, "queries": queries, "tags": tag_names })).unwrap()).unwrap();
        println!("dumped {} memes", memes.len());
    }

    /// Runs the real models (put them in $MEMEITY_CLIP_DIR, see models.rs for the names).
    /// `MEMEITY_CLIP_DIR=… cargo test real_clip -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_clip() {
        let dir = std::path::PathBuf::from(std::env::var("MEMEITY_CLIP_DIR").expect("MEMEITY_CLIP_DIR"));
        let started = std::time::Instant::now();
        let mut images = ImageEncoder::new(&dir).expect("image encoder");
        let mut text = TextEncoder::new(&dir).expect("text encoder");
        println!("loaded in {:?}", started.elapsed());

        let tmp = std::env::temp_dir().join(format!("memeity-clip-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let colors = [("red", [255, 0, 0]), ("green", [0, 160, 0]), ("blue", [0, 0, 255])];
        let mut embedded = Vec::new();
        for (name, rgb) in colors {
            let path = tmp.join(format!("{name}.png"));
            image::RgbImage::from_pixel(300, 200, image::Rgb(rgb)).save(&path).unwrap();
            let t = std::time::Instant::now();
            embedded.push((name, images.embed(&path).expect("embed image")));
            println!("{name}: embedded in {:?}", t.elapsed());
        }
        for (name, _) in colors {
            let t = std::time::Instant::now();
            let q = text.embed(&format!("a solid {name} picture")).expect("embed text");
            println!("query {name:?} in {:?}", t.elapsed());
            let sim = |e: &[f32]| q.iter().zip(e).map(|(a, b)| a * b).sum::<f32>();
            let best = embedded.iter().max_by(|a, b| sim(&a.1).total_cmp(&sim(&b.1))).unwrap();
            for (n, e) in &embedded {
                println!("  {n}: {:.3}", sim(e));
            }
            assert_eq!(best.0, name, "the {name} picture should match 'a solid {name} picture' best");
        }
        std::fs::remove_dir_all(&tmp).ok();
    }
}
