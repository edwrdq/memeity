//! Downloading the on-device models (text recognition, semantic search).
//!
//! None of them are bundled: each is fetched once, on first use, into the app-data folder,
//! and checked against a pinned SHA-256 so a corrupted or swapped file is never loaded.

use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    /// Bytes, for progress. 0 = not known up front.
    pub size: u64,
}

// ---------- CLIP ViT-B/32 (semantic search), see embed.rs ----------
// (Only in builds with semantic search: the rest never names these files.)
// OpenAI's CLIP (MIT), ONNX exports and tokenizer by Xenova, pinned to one commit of
// https://huggingface.co/Xenova/clip-vit-base-patch32

#[cfg(feature = "semantic")]
macro_rules! clip_url {
    ($path:literal) => {
        concat!(
            "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/",
            $path
        )
    };
}

#[cfg(feature = "semantic")]
pub const CLIP_VISION: ModelFile = ModelFile {
    name: "vision_model_quantized.onnx",
    url: clip_url!("onnx/vision_model_quantized.onnx"),
    sha256: "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    size: 89_117_001,
};
#[cfg(feature = "semantic")]
pub const CLIP_TEXT: ModelFile = ModelFile {
    name: "text_model_quantized.onnx",
    url: clip_url!("onnx/text_model_quantized.onnx"),
    sha256: "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    size: 64_504_507,
};
#[cfg(feature = "semantic")]
pub const CLIP_TOKENIZER: ModelFile = ModelFile {
    name: "tokenizer.json",
    url: clip_url!("tokenizer.json"),
    sha256: "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    size: 2_224_119,
};
#[cfg(feature = "semantic")]
pub const CLIP_FILES: [&ModelFile; 3] = [&CLIP_VISION, &CLIP_TEXT, &CLIP_TOKENIZER];
/// Folder (inside the app-data dir) holding the CLIP files. Changes with the model.
#[cfg(feature = "semantic")]
pub const CLIP_DIR: &str = "models/clip-vit-b32-q8";
/// Shown in the UI before downloading.
#[cfg(feature = "semantic")]
pub const CLIP_DOWNLOAD_SIZE: &str = "155 MB";

/// True if every file is already downloaded (so `ensure_all` won't hit the network).
pub fn all_present(dir: &Path, files: &[&ModelFile]) -> bool {
    files.iter().all(|f| dir.join(f.name).is_file())
}

/// Makes sure every file exists in `dir` with the expected checksum, downloading what's
/// missing. `progress(done, total)` counts bytes across all the files, if their sizes are
/// known.
pub fn ensure_all(dir: &Path, files: &[&ModelFile], progress: &mut dyn FnMut(u64, u64)) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't create {}: {e}", dir.display()))?;
    let total: u64 = files.iter().filter(|f| !dir.join(f.name).is_file()).map(|f| f.size).sum();
    let mut done = 0u64;
    for file in files {
        if dir.join(file.name).is_file() {
            continue;
        }
        ensure_file(dir, file, &mut |n| progress(done + n, total))?;
        done += file.size;
        progress(done, total);
    }
    Ok(())
}

fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Makes sure `file` exists in `dir` with the expected checksum, downloading it if not.
pub fn ensure_file(dir: &Path, file: &ModelFile, progress: &mut dyn FnMut(u64)) -> Result<(), String> {
    let dest = dir.join(file.name);
    if dest.is_file() {
        // Trust files we verified when downloading; re-hashing them every launch is wasteful.
        return Ok(());
    }
    let part: PathBuf = dir.join(format!("{}.part", file.name));

    let mut last_err = String::new();
    for attempt in 1..=3 {
        match download(file.url, &part, progress) {
            Ok(()) => match sha256_of(&part) {
                Ok(hash) if hash == file.sha256 => {
                    return std::fs::rename(&part, &dest).map_err(|e| e.to_string());
                }
                Ok(hash) => last_err = format!("{} failed its integrity check (got {hash})", file.name),
                Err(e) => last_err = e.to_string(),
            },
            Err(e) => last_err = e,
        }
        let _ = std::fs::remove_file(&part);
        log::warn!("model download attempt {attempt} for {} failed: {last_err}", file.name);
        std::thread::sleep(Duration::from_secs(2 * attempt));
    }
    Err(format!("Couldn't download {}: {last_err}", file.name))
}

/// Streams `url` into `to`, reporting the bytes so far.
fn download(url: &str, to: &Path, progress: &mut dyn FnMut(u64)) -> Result<(), String> {
    tauri::async_runtime::block_on(async {
        let mut resp = reqwest::Client::new()
            .get(url)
            .timeout(Duration::from_secs(900))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        let mut out = std::fs::File::create(to).map_err(|e| e.to_string())?;
        let mut done = 0u64;
        let mut last_reported = 0u64;
        while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
            out.write_all(&chunk).map_err(|e| e.to_string())?;
            done += chunk.len() as u64;
            // A few hundred updates per file is plenty for a progress bar.
            if done - last_reported >= 256 * 1024 {
                last_reported = done;
                progress(done);
            }
        }
        out.sync_all().map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "semantic")]
    #[test]
    fn urls_are_pinned_to_one_commit() {
        for f in CLIP_FILES {
            assert!(f.url.contains("/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"), "{}", f.name);
            assert_eq!(f.sha256.len(), 64, "{}", f.name);
        }
    }

    #[test]
    fn hashes_files_in_chunks() {
        let path = std::env::temp_dir().join(format!("memeity-sha-{}", std::process::id()));
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(sha256_of(&path).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        std::fs::remove_file(&path).unwrap();
    }
}
