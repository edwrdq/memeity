//! Proton Drive, through rclone (beta).
//!
//! Proton has no public Drive API, so memeity drives a bundled `rclone` (a Tauri
//! sidecar, see `scripts/fetch-rclone.mjs`) and talks to its HTTP remote-control API:
//! `rclone rcd` listens on 127.0.0.1 with a random user/password for this run only.
//!
//! How this maps onto sync's `Drive`:
//! - A file's "id" is its path on the remote (`memeity/reactions/cat.png`). Renaming
//!   changes the id; sync copes (a rename made on Proton looks like delete + new file).
//! - Hashes are SHA-1 (all the protondrive backend exposes), see `sync::HashKind`.
//! - There are no reserved ids, so `generate_ids` hands out placeholders and `upload`
//!   dedupes by name + hash instead: retrying an upload that already went through
//!   finds the same file and doesn't make a second copy.
//! - There's no change feed: every poll is a full listing.
//! - "Trash" moves a file into `.memeity-trash/` on the remote, so a delete can be
//!   undone; empty that folder from Proton's website now and then.
//!
//! The password is handed to rclone once, when the remote is created, and never logged
//! or written anywhere by memeity. rclone keeps the account in its own config file in
//! memeity's app-data folder (`rclone.conf`): the password obscured (rclone's
//! reversible encoding, not encryption) plus the session tokens it signs in with.

use crate::google::{DriveItem, FOLDER_MIME, LIBRARY_FOLDER};
use crate::sync::{Drive, HashKind};
use rand::{distributions::Alphanumeric, Rng};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

/// The rclone remote memeity creates (in its own rclone.conf, never the user's).
pub const REMOTE: &str = "memeity-proton";
/// Stored as the sync state's "scope": switching backends starts sync state over.
pub const SCOPE: &str = "proton-drive";
/// Where "trashed" files go on the remote (dot-named, so sync never lists it).
const TRASH: &str = ".memeity-trash";
const START_TIMEOUT: Duration = Duration::from_secs(15);

/// One entry of rclone's `operations/list` / `operations/stat`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct RcItem {
    name: String,
    #[serde(default)]
    mime_type: String,
    #[serde(default)]
    mod_time: Option<String>,
    #[serde(default)]
    is_dir: bool,
    #[serde(default)]
    hashes: Option<std::collections::HashMap<String, String>>,
}

/// A running `rclone rcd`.
struct Rcd {
    child: tokio::process::Child,
    base: String,
    user: String,
    pass: String,
}

pub struct ProtonDrive {
    http: reqwest::Client,
    /// memeity's own rclone.conf (in the app-data dir). Set at startup.
    config: Mutex<Option<PathBuf>>,
    rcd: tokio::sync::Mutex<Option<Rcd>>,
    /// Overrides the remote ("memeity-proton:"). Tests point it at a local folder.
    fs: String,
}

impl Default for ProtonDrive {
    fn default() -> Self {
        Self::new()
    }
}

fn random_string(len: usize) -> String {
    rand::thread_rng().sample_iter(&Alphanumeric).take(len).map(char::from).collect()
}

/// `dir` + `name` as a remote path ("" is the remote's root).
fn join(dir: &str, name: &str) -> String {
    if dir.is_empty() { name.to_string() } else { format!("{dir}/{name}") }
}

/// `a/b/c.png` -> (`a/b`, `c.png`)
fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

fn trash_path(id: &str) -> String {
    format!("{TRASH}/{id}")
}

fn to_item(dir: &str, it: RcItem) -> DriveItem {
    DriveItem {
        id: join(dir, &it.name),
        mime_type: if it.is_dir { FOLDER_MIME.to_string() } else { it.mime_type },
        checksum: if it.is_dir { None } else { it.hashes.and_then(|h| h.get("sha1").cloned()).filter(|h| !h.is_empty()) },
        modified_time: it.mod_time,
        name: it.name,
    }
}

/// Where the rclone binary is: `MEMEITY_RCLONE`, else the sidecar Tauri puts next to
/// memeity's own executable, else whatever `rclone` is on the PATH.
fn rclone_binary() -> PathBuf {
    if let Some(p) = std::env::var_os("MEMEITY_RCLONE") {
        return PathBuf::from(p);
    }
    let name = if cfg!(windows) { "rclone.exe" } else { "rclone" };
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let beside = dir.join(name);
        if beside.is_file() {
            return beside;
        }
    }
    PathBuf::from(name)
}

/// rclone's error JSON (`{"error": "..."}`) as a readable message.
fn rc_error(status: reqwest::StatusCode, body: &str) -> String {
    let msg = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_owned))
        .unwrap_or_else(|| body.chars().take(200).collect());
    format!("Proton Drive error ({status}): {msg}")
}

fn net(e: reqwest::Error) -> String {
    format!("Couldn't reach rclone: {e}")
}

impl ProtonDrive {
    pub fn new() -> Self {
        Self::with_fs(format!("{REMOTE}:"))
    }

    fn with_fs(fs: String) -> Self {
        ProtonDrive {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .expect("http client"),
            config: Mutex::new(None),
            rcd: tokio::sync::Mutex::new(None),
            fs,
        }
    }

    /// Where memeity keeps its rclone.conf. Call once at startup.
    pub fn set_config_dir(&self, dir: &Path) {
        *self.config.lock().unwrap() = Some(dir.join("rclone.conf"));
    }

    fn config_path(&self) -> Option<PathBuf> {
        self.config.lock().unwrap().clone()
    }

    /// True if rclone.conf has memeity's Proton remote in it.
    pub fn signed_in(&self) -> bool {
        let Some(path) = self.config_path() else { return false };
        std::fs::read_to_string(path).is_ok_and(|c| c.lines().any(|l| l.trim() == format!("[{REMOTE}]")))
    }

    /// Starts `rclone rcd` if it isn't running (or has died). Returns (base url, user, pass).
    async fn rcd(&self) -> Result<(String, String, String), String> {
        let mut guard = self.rcd.lock().await;
        if let Some(r) = guard.as_mut()
            && matches!(r.child.try_wait(), Ok(None))
        {
            return Ok((r.base.clone(), r.user.clone(), r.pass.clone()));
        }
        *guard = None;

        let config = self.config_path().ok_or("rclone isn't set up yet.")?;
        if let Some(dir) = config.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        if !config.exists() {
            std::fs::write(&config, b"").map_err(|e| e.to_string())?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&config, std::fs::Permissions::from_mode(0o600));
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .map_err(|e| format!("Couldn't find a free port for rclone: {e}"))?
            .port();
        let (user, pass) = (random_string(16), random_string(32));
        let bin = rclone_binary();
        let mut cmd = tokio::process::Command::new(&bin);
        cmd.arg("rcd")
            .arg("--rc-addr")
            .arg(format!("127.0.0.1:{port}"))
            .arg("--rc-serve")
            .arg("--config")
            .arg(&config)
            .arg("--log-level")
            .arg("ERROR")
            // Credentials through the environment, not the command line (which other
            // local users can see in the process list).
            .env("RCLONE_RC_USER", &user)
            .env("RCLONE_RC_PASS", &pass)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("Couldn't start rclone ({}): {e}", bin.display()))?;
        let base = format!("http://127.0.0.1:{port}");

        let deadline = tokio::time::Instant::now() + START_TIMEOUT;
        loop {
            let ok = self
                .http
                .post(format!("{base}/rc/noop"))
                .basic_auth(&user, Some(&pass))
                .json(&json!({}))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success());
            if ok {
                break;
            }
            if tokio::time::Instant::now() > deadline {
                return Err("rclone didn't start in time.".into());
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        *guard = Some(Rcd { child, base: base.clone(), user: user.clone(), pass: pass.clone() });
        Ok((base, user, pass))
    }

    /// Stops rclone (it re-reads rclone.conf when next started).
    async fn stop(&self) {
        *self.rcd.lock().await = None; // kill_on_drop
    }

    /// POSTs `params` to an rc command and returns its JSON reply.
    async fn rc(&self, command: &str, params: Value) -> Result<Value, String> {
        let (base, user, pass) = self.rcd().await?;
        let resp = self
            .http
            .post(format!("{base}/{command}"))
            .basic_auth(user, Some(pass))
            .json(&params)
            .send()
            .await
            .map_err(net)?;
        let status = resp.status();
        let body = resp.text().await.map_err(net)?;
        if !status.is_success() {
            return Err(rc_error(status, &body));
        }
        serde_json::from_str(&body).map_err(|e| format!("rclone sent something unexpected: {e}"))
    }

    fn list_opt() -> Value {
        json!({ "showHash": true, "hashTypes": ["sha1"] })
    }

    /// Creates memeity's Proton remote and checks it can sign in. The password goes to
    /// rclone only; it's never logged or kept by memeity.
    pub async fn sign_in(&self, email: &str, password: &str, two_factor: Option<&str>) -> Result<(), String> {
        if email.trim().is_empty() || password.is_empty() {
            return Err("Enter your Proton email and password.".into());
        }
        let mut parameters = json!({ "username": email.trim(), "password": password });
        if let Some(code) = two_factor.map(str::trim).filter(|c| !c.is_empty()) {
            parameters["2fa"] = json!(code);
        }
        let _ = self.rc("config/delete", json!({ "name": REMOTE })).await;
        self.rc(
            "config/create",
            json!({
                "name": REMOTE,
                "type": "protondrive",
                "parameters": parameters,
                "opt": { "obscure": true, "nonInteractive": true },
            }),
        )
        .await?;
        // Creating the remote doesn't sign in; listing does.
        let check = self.rc("operations/list", json!({ "fs": self.fs, "remote": "", "opt": { "dirsOnly": true } })).await;
        if let Err(e) = check {
            let _ = self.rc("config/delete", json!({ "name": REMOTE })).await;
            self.stop().await;
            return Err(format!("Couldn't sign in to Proton: {e}"));
        }
        // The 2FA code was single-use; rclone signs in with its saved session from now on.
        let _ = self
            .rc("config/update", json!({ "name": REMOTE, "parameters": { "2fa": "" }, "opt": { "nonInteractive": true } }))
            .await;
        Ok(())
    }

    /// Forgets the Proton remote (and rclone's saved session for it): drops its section
    /// from memeity's rclone.conf and stops rclone, which re-reads the file next start.
    pub fn sign_out(&self) {
        if let Some(path) = self.config_path()
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            let _ = std::fs::write(&path, remove_section(&text, REMOTE));
        }
        if let Ok(mut rcd) = self.rcd.try_lock() {
            *rcd = None; // kill_on_drop
        }
    }

    /// The signed-in account, for display.
    pub fn account_email(&self) -> Option<String> {
        let text = std::fs::read_to_string(self.config_path()?).ok()?;
        let mut in_section = false;
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                in_section = line == format!("[{REMOTE}]");
            } else if in_section && let Some(v) = line.strip_prefix("username") {
                return Some(v.trim_start().trim_start_matches('=').trim().to_string());
            }
        }
        None
    }

    /// Finds (or creates) the "memeity" folder at the top of Proton Drive.
    pub async fn find_or_create_library(&self) -> Result<DriveItem, String> {
        self.rc("operations/mkdir", json!({ "fs": self.fs, "remote": LIBRARY_FOLDER })).await?;
        Ok(DriveItem {
            id: LIBRARY_FOLDER.into(),
            name: LIBRARY_FOLDER.into(),
            mime_type: FOLDER_MIME.into(),
            checksum: None,
            modified_time: None,
        })
    }

    async fn stat(&self, path: &str) -> Result<Option<DriveItem>, String> {
        let v = self.rc("operations/stat", json!({ "fs": self.fs, "remote": path, "opt": Self::list_opt() })).await?;
        match v.get("item") {
            None | Some(Value::Null) => Ok(None),
            Some(item) => {
                let it: RcItem = serde_json::from_value(item.clone()).map_err(|e| e.to_string())?;
                Ok(Some(to_item(split(path).0, it)))
            }
        }
    }

    async fn upload_bytes(&self, dir: &str, name: &str, mime: &str, bytes: Vec<u8>) -> Result<DriveItem, String> {
        let (base, user, pass) = self.rcd().await?;
        let part = reqwest::multipart::Part::bytes(bytes)
            .file_name(name.to_string())
            .mime_str(mime)
            .map_err(|e| e.to_string())?;
        let resp = self
            .http
            .post(format!("{base}/operations/uploadfile"))
            .query(&[("fs", self.fs.as_str()), ("remote", dir)])
            .basic_auth(user, Some(pass))
            .multipart(reqwest::multipart::Form::new().part("file0", part))
            .send()
            .await
            .map_err(net)?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(rc_error(status, &body));
        }
        self.stat(&join(dir, name)).await?.ok_or_else(|| "Proton didn't keep the upload.".into())
    }

    async fn move_file(&self, from: &str, to: &str) -> Result<(), String> {
        self.rc(
            "operations/movefile",
            json!({ "srcFs": self.fs, "srcRemote": from, "dstFs": self.fs, "dstRemote": to }),
        )
        .await
        .map(|_| ())
    }
}

/// `text` (an rclone.conf) without its `[name]` section.
fn remove_section(text: &str, name: &str) -> String {
    let header = format!("[{name}]");
    let mut out = String::new();
    let mut skipping = false;
    for line in text.lines() {
        if line.trim().starts_with('[') {
            skipping = line.trim() == header;
        }
        if !skipping {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

impl Drive for ProtonDrive {
    async fn list_children(&self, parent: &str) -> Result<Vec<DriveItem>, String> {
        let v = self.rc("operations/list", json!({ "fs": self.fs, "remote": parent, "opt": Self::list_opt() })).await?;
        let list: Vec<RcItem> =
            serde_json::from_value(v.get("list").cloned().unwrap_or(json!([]))).map_err(|e| e.to_string())?;
        Ok(list.into_iter().map(|it| to_item(parent, it)).collect())
    }

    async fn download(&self, id: &str) -> Result<Vec<u8>, String> {
        let (base, user, pass) = self.rcd().await?;
        // `--rc-serve` serves files at /[remote:]/path.
        let path: String = id.split('/').map(urlencode).collect::<Vec<_>>().join("/");
        let resp = self
            .http
            .get(format!("{base}/[{}]/{path}", self.fs))
            .basic_auth(user, Some(pass))
            .send()
            .await
            .map_err(net)?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("Proton Drive error ({status}) downloading {id}"));
        }
        resp.bytes().await.map(|b| b.to_vec()).map_err(net)
    }

    /// Uploads `name` into `parent`. `_id` is ignored (Proton can't reserve ids): if a
    /// file with this name and these exact bytes is already there (an earlier try that
    /// went through), that file is returned instead of uploading a second copy.
    async fn upload(&self, parent: &str, name: &str, mime: &str, bytes: Vec<u8>, _id: &str) -> Result<DriveItem, String> {
        if let Some(existing) = self.stat(&join(parent, name)).await? {
            let hash = HashKind::Sha1.of_bytes(&bytes);
            return if existing.checksum.as_deref() == Some(hash.as_str()) {
                Ok(existing)
            } else {
                // Never overwrite a different file; the next sync pass sorts out the clash.
                Err(format!("A different {name} is already on Proton Drive."))
            };
        }
        self.upload_bytes(parent, name, mime, bytes).await
    }

    /// Placeholders: Proton has no reserved ids (see `upload`).
    async fn generate_ids(&self, count: u32) -> Result<Vec<String>, String> {
        Ok((0..count).map(|_| format!("pending-{}", random_string(12))).collect())
    }

    async fn find(&self, id: &str) -> Result<Option<DriveItem>, String> {
        if id.starts_with("pending-") {
            return Ok(None);
        }
        self.stat(id).await
    }

    async fn create_folder(&self, parent: &str, name: &str) -> Result<String, String> {
        let path = join(parent, name);
        self.rc("operations/mkdir", json!({ "fs": self.fs, "remote": path })).await?;
        Ok(path)
    }

    async fn rename(&self, id: &str, new_name: &str, reparent: Option<(&str, &str)>) -> Result<DriveItem, String> {
        let dir = reparent.map_or(split(id).0, |(to, _)| to);
        let to = join(dir, new_name);
        if to != id {
            self.move_file(id, &to).await?;
        }
        self.stat(&to).await?.ok_or_else(|| format!("{to} vanished after renaming"))
    }

    async fn update_content(&self, id: &str, mime: &str, bytes: Vec<u8>) -> Result<DriveItem, String> {
        let (dir, name) = split(id);
        self.upload_bytes(dir, name, mime, bytes).await
    }

    /// Proton has no change feed: sync falls back to a full listing on every poll.
    async fn start_page_token(&self) -> Result<String, String> {
        Err("Proton Drive has no change feed.".into())
    }

    fn hash_kind(&self) -> HashKind {
        HashKind::Sha1
    }

    fn scope(&self) -> &'static str {
        SCOPE
    }

    fn signed_in(&self) -> bool {
        ProtonDrive::signed_in(self)
    }

    async fn trash(&self, id: &str) -> Result<(), String> {
        self.move_file(id, &trash_path(id)).await
    }

    async fn untrash(&self, id: &str) -> Result<(), String> {
        self.move_file(&trash_path(id), id).await
    }
}

/// Percent-encodes one path segment for the rc file server.
fn urlencode(seg: &str) -> String {
    let mut out = String::new();
    for b in seg.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rc_items_become_drive_items() {
        let file: RcItem = serde_json::from_value(json!({
            "Path": "memeity/cat.png", "Name": "cat.png", "Size": 5, "MimeType": "image/png",
            "ModTime": "2026-12-01T10:00:00Z", "IsDir": false,
            "Hashes": { "sha1": "aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d" }
        }))
        .unwrap();
        let item = to_item("memeity", file);
        assert_eq!(item.id, "memeity/cat.png");
        assert_eq!(item.checksum.as_deref(), Some("aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d"));
        assert_eq!(item.modified_time.as_deref(), Some("2026-12-01T10:00:00Z"));

        let dir: RcItem =
            serde_json::from_value(json!({ "Path": "memeity/sub", "Name": "sub", "IsDir": true, "MimeType": "inode/directory" }))
                .unwrap();
        let item = to_item("memeity", dir);
        assert_eq!((item.id.as_str(), item.mime_type.as_str(), item.checksum), ("memeity/sub", FOLDER_MIME, None));
    }

    #[test]
    fn missing_or_empty_hash_is_none() {
        let it: RcItem = serde_json::from_value(json!({ "Name": "a.png", "Hashes": { "sha1": "" } })).unwrap();
        assert_eq!(to_item("", it).checksum, None);
        let it: RcItem = serde_json::from_value(json!({ "Name": "a.png" })).unwrap();
        assert_eq!(to_item("", it).id, "a.png");
    }

    #[test]
    fn paths_and_trash() {
        assert_eq!(split("memeity/a/b.png"), ("memeity/a", "b.png"));
        assert_eq!(split("b.png"), ("", "b.png"));
        assert_eq!(trash_path("memeity/a/b.png"), ".memeity-trash/memeity/a/b.png");
        assert_eq!(urlencode("cat (this device).png"), "cat%20%28this%20device%29.png");
    }

    #[test]
    fn config_section_removed_and_account_read() {
        let conf = "[other]\ntype = s3\n\n[memeity-proton]\ntype = protondrive\nusername = me@proton.me\npassword = xyz\n\n[last]\ntype = local\n";
        let out = remove_section(conf, REMOTE);
        assert!(!out.contains("protondrive") && !out.contains("password"));
        assert!(out.contains("[other]") && out.contains("[last]"));

        let dir = std::env::temp_dir().join(format!("memeity-proton-conf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = ProtonDrive::new();
        p.set_config_dir(&dir);
        assert!(!p.signed_in());
        std::fs::write(dir.join("rclone.conf"), conf).unwrap();
        assert!(p.signed_in());
        assert_eq!(p.account_email().as_deref(), Some("me@proton.me"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Against a real `rclone rcd`, with a local folder standing in for Proton (same rc
    /// calls, same SHA-1 hashes). Skipped when rclone isn't installed: run
    /// `node scripts/fetch-rclone.mjs` (or install rclone) and set MEMEITY_RCLONE.
    #[tokio::test]
    async fn round_trip_through_real_rclone() {
        let bin = rclone_binary();
        if std::process::Command::new(&bin).arg("version").output().is_err() {
            eprintln!("skipping: no rclone at {}", bin.display());
            return;
        }
        let base = std::env::temp_dir().join(format!("memeity-rclone-{}", std::process::id()));
        let remote = base.join("remote");
        std::fs::create_dir_all(&remote).unwrap();
        let p = ProtonDrive::with_fs(remote.to_string_lossy().into_owned());
        p.set_config_dir(&base);

        let lib = p.find_or_create_library().await.unwrap();
        let up = Drive::upload(&p, &lib.id, "cat.png", "image/png", b"hello".to_vec(), "pending-x").await.unwrap();
        assert_eq!(up.id, "memeity/cat.png");
        assert_eq!(up.checksum.as_deref(), Some("aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d"));
        // Retrying the same upload finds the file instead of making a copy...
        let again = Drive::upload(&p, &lib.id, "cat.png", "image/png", b"hello".to_vec(), "pending-y").await.unwrap();
        assert_eq!(again.id, up.id);
        // ...but never overwrites different bytes.
        assert!(Drive::upload(&p, &lib.id, "cat.png", "image/png", b"other".to_vec(), "pending-z").await.is_err());

        assert_eq!(Drive::download(&p, &up.id).await.unwrap(), b"hello");
        let sub = Drive::create_folder(&p, &lib.id, "sub dir").await.unwrap();
        let moved = Drive::rename(&p, &up.id, "dog (1).png", Some((&sub, &lib.id))).await.unwrap();
        assert_eq!(moved.id, "memeity/sub dir/dog (1).png");
        assert_eq!(Drive::download(&p, &moved.id).await.unwrap(), b"hello");

        Drive::trash(&p, &moved.id).await.unwrap();
        assert!(Drive::find(&p, &moved.id).await.unwrap().is_none());
        Drive::untrash(&p, &moved.id).await.unwrap();
        assert!(Drive::find(&p, &moved.id).await.unwrap().is_some());

        let names: Vec<String> = p.list_children(&lib.id).await.unwrap().into_iter().map(|i| i.name).collect();
        assert_eq!(names, vec!["sub dir".to_string()]);
        p.stop().await;
        let _ = std::fs::remove_dir_all(&base);
    }
}
