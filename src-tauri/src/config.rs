//! Per-device settings. Lives in the OS app-config dir, never in the synced folder.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriveFolder {
    pub id: String,
    pub name: String,
}

/// A colour theme choice. The themes themselves live in the frontend (src/themes.ts),
/// which falls back to defaults for anything it doesn't know.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Theme {
    pub theme: String,
    #[serde(default)]
    pub variant: Option<String>,
    /// None = the theme's default accent; "" = no accent (monochrome).
    #[serde(default)]
    pub accent: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    /// Signed-in Google account, for display only. The token lives in the OS keychain.
    pub account: Option<String>,
    /// The Drive folder memeity mirrors (on Google Drive or Proton Drive, see `backend`).
    pub drive_folder: Option<DriveFolder>,
    /// Where memes sync: "google" (None, the default) or "proton" (Proton Drive through
    /// rclone, beta). Per device.
    #[serde(default)]
    pub backend: Option<String>,
    /// The Drive access level this device's sign-in was granted. If memeity's scope
    /// changes, the sign-in is dropped and redone (see `migrate_auth_scope`).
    #[serde(default)]
    pub auth_scope: Option<String>,
    /// The pane's global shortcut, e.g. "control+alt+KeyM". None = the default.
    #[serde(default)]
    pub shortcut: Option<String>,
    /// What Enter (and a click) does in the pane: "paste" (default) or "copy".
    /// Shift+Enter / Shift+click does the other one.
    #[serde(default)]
    pub primary_action: Option<String>,
    /// The search pane's size, as a percentage of the default 750×475. None = 100.
    #[serde(default)]
    pub pane_scale: Option<u32>,
    /// Seconds the pane can stay closed before it reopens scrolled back to the top.
    /// 0 = every time. None = the default (60).
    #[serde(default)]
    pub scroll_reset_secs: Option<u32>,
    /// Colour theme (see src/themes.ts). None = memeity's own, following the system.
    #[serde(default)]
    pub theme: Option<Theme>,
    /// Random id for this device; names its usage file in the synced folder (usage.rs).
    #[serde(default)]
    pub device_id: Option<String>,
    /// The one-time "star memeity on GitHub" prompt (see `claim_star_prompt` in lib.rs).
    #[serde(default)]
    pub star_prompt: StarPrompt,
    /// The first-run feature tour in the pane. Some(false) = due (set when the Drive
    /// folder is first set up, or replayed from Settings). None = not set up yet; on
    /// devices set up before the tour existed, that's settled as seen at startup.
    #[serde(default)]
    pub toured: Option<bool>,
    /// Smart search and tags (Settings, and the first-run wizard).
    #[serde(default)]
    pub smart: Smart,
    /// The newest first-run wizard this device has been through (see `WIZARD_VERSION` in
    /// lib.rs). None = never; an older number means there are new questions to ask.
    #[serde(default)]
    pub wizard: Option<u32>,
}

/// Smart search and tags (see embed.rs, semantic.rs, smart.rs). Per device: it needs a model
/// downloaded here, and each device decides for itself whether to spend the CPU on it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Smart {
    /// Search by meaning, and everything built on it. Off until chosen (the first-run
    /// wizard or Settings > Smart search): it downloads a model and works in the background.
    #[serde(default)]
    pub enabled: bool,
    /// What memeity does about tags once it's on: "off" | "suggest" | "auto".
    #[serde(default = "default_tags")]
    pub tags: String,
    /// How readily it suggests or applies a tag: "careful" | "balanced" | "eager".
    #[serde(default = "default_sensitivity")]
    pub sensitivity: String,
    /// When "auto" was chosen (Unix ms): only memes added since then are tagged automatically,
    /// not the library you already had.
    #[serde(default)]
    pub auto_since: Option<i64>,
}

fn default_tags() -> String {
    "suggest".into()
}

fn default_sensitivity() -> String {
    "balanced".into()
}

impl Default for Smart {
    fn default() -> Self {
        Smart { enabled: false, tags: default_tags(), sensitivity: default_sensitivity(), auto_since: None }
    }
}

/// Tracks when the one-time star prompt is due. Per device, like the rest of the config.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StarPrompt {
    /// When this device started counting (Unix ms): the first time the pane opened
    /// after setup, or after updating to a version with the prompt.
    #[serde(default)]
    pub since_ms: Option<i64>,
    /// Memes copied, pasted or dragged out since then.
    #[serde(default)]
    pub uses: u32,
    /// Set the moment it's shown, so it never appears again.
    #[serde(default)]
    pub shown: bool,
}

impl Config {
    /// True if this device syncs through Proton Drive rather than Google Drive.
    pub fn proton(&self) -> bool {
        self.backend.as_deref() == Some("proton")
    }

    fn file(dir: &Path) -> PathBuf {
        dir.join("config.json")
    }

    pub fn load(dir: &Path) -> Self {
        std::fs::read(Self::file(dir))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let json = serde_json::to_vec_pretty(self).expect("config serializes");
        write_atomic(&Self::file(dir), &json)
    }
}

/// Writes `bytes` to a temp file next to `dest`, then renames it into place, so a crash
/// mid-write never leaves a half-written (unreadable) file behind.
pub fn write_atomic(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    // Unique per process: two memeity processes never share a temp file.
    let tmp = dest.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, dest)
}
