//! Per-meme metadata that syncs alongside the library, at `<root>/.meta/<md5>.json`.
//!
//! Sidecars are keyed by a hash of the image's *contents*, not its filename, so
//! renaming or moving a meme (on any device) never orphans its metadata, and the
//! same image added twice shares one sidecar.
//!
//! Schema (version 1):
//! ```json
//! {
//!   "version": 1,
//!   "tags": ["a1b2c3d4", "0f9e8d7c"],     // tag ids (see tags.rs), omitted while empty
//!   "ocr": { "text": "…", "engine": "windows.media.ocr", "lang": "en-US", "at": "2026-…Z" },
//!   "pinned": true,                        // omitted unless pinned
//!   "clip": { "engine": "clip.vit-b32.q8.letterbox1", "v": "<base64 of 512 signed bytes>" },
//!   "auto_tags": ["a1b2c3d4"],             // tags memeity added by itself, until you touch them
//!   "dismissed_tags": ["0f9e8d7c"]         // suggestions you turned down: never suggested again
//! }
//! ```
//! Unknown fields are preserved on rewrite, so an older memeity never drops data a
//! newer one added.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const META_DIR: &str = ".meta";
pub const VERSION: u32 = 1;
/// Which model and preprocessing made an embedding (`Clip::engine`). Embeddings from any
/// other can't be compared with ours, so they're ignored and recomputed: change this
/// whenever embed.rs changes what it computes.
pub const CLIP_ENGINE: &str = "clip.vit-b32.q8.letterbox1";
/// Scratch space for atomic writes. Dot-prefixed, so it's never indexed or synced.
const TMP_DIR: &str = ".memeity-tmp";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sidecar {
    #[serde(default = "current_version")]
    pub version: u32,
    /// Ids of the user's tags on this meme (names and colours live in tags.rs files).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Text found in the image, so other devices never re-run OCR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<Ocr>,
    /// Pinned to the top of the pane (on every device).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    /// What the picture means, as a CLIP embedding, so other devices never run the model
    /// on it either (see embed.rs). It's derived data: any device may recompute it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<Clip>,
    /// Which of `tags` memeity applied by itself (auto-tagging) and you haven't confirmed
    /// or removed since. Lets Settings take back all of them at once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auto_tags: Vec<String>,
    /// Tags suggested for this meme that you dismissed (or removed after memeity added
    /// them): never suggested or added again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dismissed_tags: Vec<String>,
    /// Anything a newer version wrote that we don't know about. Kept as-is.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A meme's embedding: 512 numbers in -1..1 (a unit vector), stored as signed bytes
/// (x127) and base64: 684 characters instead of ~5 KB, with no visible change in what
/// it's close to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    /// Embeddings from different models or preprocessing aren't comparable; see
    /// `embed::ENGINE_NAME`.
    pub engine: String,
    pub v: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ocr {
    pub text: String,
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// When the text was recognized (RFC 3339).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    /// The user typed/corrected this text. OCR (re-reads, engine upgrades) never
    /// overwrites it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edited: bool,
}

fn current_version() -> u32 {
    VERSION
}

impl Default for Sidecar {
    fn default() -> Self {
        Sidecar {
            version: VERSION,
            tags: Vec::new(),
            ocr: None,
            pinned: false,
            clip: None,
            auto_tags: Vec::new(),
            dismissed_tags: Vec::new(),
            extra: serde_json::Map::new(),
        }
    }
}

impl Sidecar {
    /// Keeps the auto-tagging bookkeeping honest after *you* changed `tags` from `before`
    /// (not for tags memeity applies itself): a tag you removed is never suggested or added
    /// again for this meme, and a tag you added is yours, no longer "automatic".
    pub fn tags_edited(&mut self, before: &[String]) {
        let removed: Vec<String> = before.iter().filter(|t| !self.tags.contains(t)).cloned().collect();
        let added: Vec<String> = self.tags.iter().filter(|t| !before.contains(t)).cloned().collect();
        for tag in removed {
            self.auto_tags.retain(|t| *t != tag);
            if !self.dismissed_tags.contains(&tag) {
                self.dismissed_tags.push(tag);
            }
        }
        for tag in added {
            self.auto_tags.retain(|t| *t != tag);
            self.dismissed_tags.retain(|t| *t != tag);
        }
    }
}

pub fn path(root: &Path, md5: &str) -> PathBuf {
    root.join(META_DIR).join(format!("{md5}.json"))
}

/// True for a sidecar's library-relative path, e.g. `.meta/<md5>.json`.
pub fn is_sidecar_rel(rel: &str) -> bool {
    rel.strip_prefix(META_DIR).and_then(|r| r.strip_prefix('/')).is_some_and(|name| {
        !name.contains('/') && name.ends_with(".json")
    })
}

pub fn read(root: &Path, md5: &str) -> Option<Sidecar> {
    let bytes = std::fs::read(path(root, md5)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Writes atomically (temp file + rename), so sync never uploads a half-written file.
pub fn write(root: &Path, md5: &str, sidecar: &Sidecar) -> std::io::Result<()> {
    let dest = path(root, md5);
    std::fs::create_dir_all(dest.parent().expect("sidecar path has a parent"))?;
    let tmp_dir = root.join(TMP_DIR);
    std::fs::create_dir_all(&tmp_dir)?;
    // Unique per process: two memeity processes never share a temp file.
    let tmp = tmp_dir.join(format!("{md5}.json.{}.part", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(sidecar).expect("sidecar serializes"))?;
    std::fs::rename(&tmp, &dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_keeps_unknown_fields() {
        let json = r#"{"version":1,"ocr":{"text":"hi","engine":"x"},"stars":5}"#;
        let mut sc: Sidecar = serde_json::from_str(json).unwrap();
        assert_eq!(sc.ocr.as_ref().unwrap().text, "hi");
        sc.tags.push("cat".into());
        let out = serde_json::to_value(&sc).unwrap();
        assert_eq!(out["stars"], 5, "future fields survive a rewrite");
        assert_eq!(out["tags"][0], "cat");
    }

    #[test]
    fn empty_tags_are_omitted_and_missing_fields_default() {
        let sc: Sidecar = serde_json::from_str("{}").unwrap();
        assert_eq!(sc.version, VERSION);
        let out = serde_json::to_string(&sc).unwrap();
        assert!(!out.contains("tags") && !out.contains("ocr"), "{out}");
    }

    #[test]
    fn new_fields_are_omitted_while_empty_and_round_trip() {
        let sc: Sidecar = serde_json::from_str("{}").unwrap();
        let out = serde_json::to_string(&sc).unwrap();
        assert!(!out.contains("clip") && !out.contains("auto_tags") && !out.contains("dismissed"), "{out}");

        let json = r#"{"clip":{"engine":"e","v":"AAEC"},"auto_tags":["a"],"dismissed_tags":["b"]}"#;
        let sc: Sidecar = serde_json::from_str(json).unwrap();
        assert_eq!((sc.clip.as_ref().unwrap().v.as_str(), &sc.auto_tags, &sc.dismissed_tags), ("AAEC", &vec!["a".to_string()], &vec!["b".to_string()]));
        assert!(sc.extra.is_empty(), "known fields are not 'extra'");
    }

    #[test]
    fn your_tag_edits_settle_the_auto_tagging_bookkeeping() {
        let mut sc = Sidecar {
            tags: vec!["cat".into(), "dog".into()],
            auto_tags: vec!["dog".into()],
            dismissed_tags: vec!["fish".into()],
            ..Default::default()
        };
        // You take off the automatic "dog" and put on "fish" (which you'd dismissed before).
        let before = sc.tags.clone();
        sc.tags = vec!["cat".into(), "fish".into()];
        sc.tags_edited(&before);
        assert!(sc.auto_tags.is_empty(), "no longer automatic");
        assert_eq!(sc.dismissed_tags, ["dog"], "removed: never suggested again; added: no longer dismissed");

        // Removing a tag you added yourself dismisses it too.
        let before = sc.tags.clone();
        sc.tags.retain(|t| t != "cat");
        sc.tags_edited(&before);
        assert_eq!(sc.dismissed_tags, ["dog", "cat"]);

        // No change, no bookkeeping.
        let snapshot = sc.clone();
        sc.tags_edited(&sc.tags.clone());
        assert_eq!(sc, snapshot);
    }

    #[test]
    fn recognizes_sidecar_paths() {
        assert!(is_sidecar_rel(".meta/abc.json"));
        assert!(!is_sidecar_rel(".meta/sub/abc.json"));
        assert!(!is_sidecar_rel("memes/abc.json"));
        assert!(!is_sidecar_rel(".metadata/abc.json"));
    }

    #[test]
    fn writes_atomically_and_reads_back() {
        let root = std::env::temp_dir().join(format!("memeity-sidecar-{}", std::process::id()));
        let sc = Sidecar {
            ocr: Some(Ocr { text: "when the".into(), engine: "test".into(), lang: None, at: None, edited: false }),
            ..Default::default()
        };
        write(&root, "deadbeef", &sc).unwrap();
        assert_eq!(read(&root, "deadbeef").unwrap().ocr.unwrap().text, "when the");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
