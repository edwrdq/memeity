//! Adding memes from outside: files or images dropped on the pane, images pasted with
//! Ctrl/Cmd+V, and URLs: a direct image link, a post on a social site (every picture in it,
//! see social.rs), or any other web page, whose preview image we use.
//!
//! Imported files land in the library folder like any other new meme, so the watcher,
//! OCR and sync pick them up as usual.

use crate::{refresh_library, sync, sync_target, AppState};
use md5::{Digest, Md5};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use tauri::{AppHandle, Manager};

/// Refuse anything bigger than this (memes, not movies).
const MAX_BYTES: usize = 50 * 1024 * 1024;
const TMP_DIR: &str = ".memeity-tmp";

#[derive(Serialize, Default)]
pub struct ImportResult {
    /// Library-relative paths of memes that were added.
    pub added: Vec<String>,
    /// Library-relative paths of existing memes that were identical to an import.
    pub duplicates: Vec<String>,
}

/// File extension for a supported image, from its bytes (not its name).
fn extension_for(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => Some("png"),
        image::ImageFormat::Jpeg => Some("jpg"),
        image::ImageFormat::Gif => Some("gif"),
        image::ImageFormat::WebP => Some("webp"),
        image::ImageFormat::Bmp => Some("bmp"),
        _ => None,
    }
}

/// A clean, filesystem-safe base name (no extension), or `fallback`.
fn clean_stem(hint: &str, fallback: &str) -> String {
    let name = hint.rsplit(['/', '\\']).next().unwrap_or(hint);
    let stem = match name.rfind('.') {
        Some(i) if i > 0 => &name[..i],
        _ => name,
    };
    let stem = crate::sync::sanitize(stem);
    let stem: String = stem.chars().take(80).collect();
    if stem.trim().is_empty() { fallback.to_string() } else { stem.trim().to_string() }
}

/// `root/stem.ext`, or `root/stem (2).ext`, ... whichever is free.
fn free_path(root: &Path, stem: &str, ext: &str) -> PathBuf {
    (1..)
        .map(|n| {
            let name = if n == 1 { format!("{stem}.{ext}") } else { format!("{stem} ({n}).{ext}") };
            root.join(name)
        })
        .find(|p| !p.exists())
        .expect("some name is free")
}

fn pasted_name() -> String {
    let now = humantime::format_rfc3339_seconds(SystemTime::now()).to_string();
    // 2026-11-04T18:52:03Z -> "pasted 2026-11-04 18.52.03"
    format!("pasted {}", now.trim_end_matches('Z').replace('T', " ").replace(':', "."))
}

/// Adds one image to the library. `name_hint` is a filename or URL path, if known.
pub fn add_bytes(app: &AppHandle, name_hint: Option<&str>, bytes: &[u8]) -> Result<ImportResult, String> {
    save(app, &clean_stem(name_hint.unwrap_or(""), &pasted_name()), bytes)
}

/// Adds one image to the library as `stem` (a clean name, without extension).
fn save(app: &AppHandle, stem: &str, bytes: &[u8]) -> Result<ImportResult, String> {
    let (_, root) = sync_target(app).ok_or("No meme folder yet. Finish setting up memeity first.")?;
    if bytes.len() > MAX_BYTES {
        return Err("That file is too big (over 50 MB).".into());
    }
    let ext = extension_for(bytes).ok_or("That isn't a supported image (PNG, JPG, GIF, WebP or BMP).")?;

    // Same bytes already in the library? Don't add a copy.
    let md5 = format!("{:x}", Md5::digest(bytes));
    let existing = app
        .state::<AppState>()
        .index
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|idx| idx.rel_for_md5(&md5).ok().flatten());
    if let Some(rel) = existing {
        return Ok(ImportResult { duplicates: vec![rel], ..Default::default() });
    }

    let dest = free_path(&root, stem, ext);
    // Write to a hidden temp file, then rename: the watcher/sync never see a partial file.
    let tmp_dir = root.join(TMP_DIR);
    std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let tmp = tmp_dir.join(format!("import-{md5}.{}.part", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("Couldn't save the meme: {e}"))?;
    std::fs::rename(&tmp, &dest).map_err(|e| format!("Couldn't save the meme: {e}"))?;

    let rel = dest.strip_prefix(&root).unwrap_or(&dest).to_string_lossy().replace('\\', "/");
    Ok(ImportResult { added: vec![rel], ..Default::default() })
}

/// After a batch of imports: show them right away and start indexing/uploading.
pub(crate) fn finish(app: &AppHandle, result: &ImportResult) {
    if !result.added.is_empty() {
        refresh_library(app);
        sync::trigger(app);
    }
}

// ---------- URLs ----------

pub(crate) fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("memeity (https://memeity.stelle.codes)")
        .timeout(Duration::from_secs(30))
        .build()
        .expect("http client")
}

/// Downloads `url` (capped at MAX_BYTES). Returns the bytes, content type and final URL.
pub(crate) async fn fetch(client: &reqwest::Client, url: &reqwest::Url) -> Result<(Vec<u8>, String, reqwest::Url), String> {
    let mut resp = client.get(url.clone()).send().await.map_err(|e| format!("Couldn't download that link: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("That link returned {}.", resp.status()));
    }
    if resp.content_length().is_some_and(|n| n as usize > MAX_BYTES) {
        return Err("That file is too big (over 50 MB).".into());
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let final_url = resp.url().clone();
    let mut bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("Download failed: {e}"))? {
        bytes.extend_from_slice(&chunk);
        if bytes.len() > MAX_BYTES {
            return Err("That file is too big (over 50 MB).".into());
        }
    }
    Ok((bytes, content_type, final_url))
}

/// The preview image a page advertises (`og:image`, else `twitter:image`).
fn page_image(html: &str) -> Option<String> {
    for key in ["og:image:secure_url", "og:image", "twitter:image"] {
        let mut from = 0;
        while let Some(pos) = html[from..].find(key).map(|p| p + from) {
            from = pos + key.len();
            // The surrounding <meta ...> tag.
            let start = html[..pos].rfind('<')?;
            let end = pos + html[pos..].find('>')?;
            let tag = &html[start..end];
            if !tag.to_ascii_lowercase().starts_with("<meta") {
                continue;
            }
            // Make sure the key is the property/name (not part of another attribute).
            let quoted = [format!("\"{key}\""), format!("'{key}'")];
            if !quoted.iter().any(|q| tag.contains(q.as_str())) {
                continue;
            }
            if let Some(content) = attr(tag, "content") {
                return Some(content.replace("&amp;", "&"));
            }
        }
    }
    None
}

/// The value of `name="..."` (or single-quoted) in an HTML tag.
fn attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let at = lower.find(&format!("{name}="))? + name.len() + 1;
    let quote = tag[at..].chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &tag[at + 1..];
    Some(rest[..rest.find(quote)?].to_string())
}

/// Adds the image at `url`. Web pages (tweets, Reddit, Imgur...) use their preview image.
pub async fn add_url(app: &AppHandle, url: &str) -> Result<ImportResult, String> {
    let url = reqwest::Url::parse(url.trim()).map_err(|_| "That doesn't look like a link.".to_string())?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("Only http(s) links can be added.".into());
    }
    let client = client();
    if let Some(post) = crate::social::resolve(&client, &url).await? {
        return add_post(app, &client, post).await;
    }
    let (mut bytes, content_type, mut final_url) = fetch(&client, &url).await.map_err(|e| {
        // Sites that turn apps away: say what works instead of just the status code.
        let message = no_image_message(&url);
        if message.starts_with("That page") { e } else { message }
    })?;

    if extension_for(&bytes).is_none() && content_type.contains("html") {
        let html = String::from_utf8_lossy(&bytes);
        let image = page_image(&html).ok_or_else(|| no_image_message(&final_url))?;
        let mut image_url = final_url.join(&image).map_err(|_| "That page's image link is broken.".to_string())?;
        if image_url.host_str() == Some("i.imgur.com") {
            image_url.set_query(None); // `?fb` is a smaller copy made for link previews
        }
        (bytes, _, final_url) = fetch(&client, &image_url).await?;
    }
    add_bytes(app, Some(&name_hint(&final_url)), &bytes)
}

/// A filename for an image from `url`: the last part of its path.
fn name_hint(url: &reqwest::Url) -> String {
    url.path_segments()
        .and_then(|mut s| s.next_back().map(str::to_owned))
        .filter(|s| !s.is_empty())
        .map(|s| crate::thumbs::percent_decode_str(&s))
        .unwrap_or_else(|| format!("image from {}", url.host_str().unwrap_or("the web")))
}

/// Why a page had no image to add: sites that only show posts to their app or signed-in
/// visitors get a hint about what works instead.
fn no_image_message(url: &reqwest::Url) -> String {
    let host = url.host_str().unwrap_or_default();
    if host.ends_with("reddit.com") {
        "Reddit wouldn't show memeity that post. Copy or drag the picture itself instead.".into()
    } else if host.ends_with("instagram.com") || host.ends_with("facebook.com") || host.ends_with("tiktok.com") {
        "That site only shows posts to signed-in visitors. Copy or drag the picture itself instead.".into()
    } else {
        "That page doesn't have an image memeity can find.".into()
    }
}

/// Adds every picture in a social post, named after the post.
async fn add_post(app: &AppHandle, client: &reqwest::Client, post: crate::social::Post) -> Result<ImportResult, String> {
    let mut result = ImportResult::default();
    let mut first_error = None;
    for image in &post.images {
        let added = fetch(client, image).await.and_then(|(bytes, _, final_url)| {
            if final_url.host_str() == Some("i.imgur.com") && final_url.path() == "/removed.png" {
                return Err("That Imgur image has been removed.".to_string());
            }
            let stem = post.name.clone().unwrap_or_else(|| clean_stem(&name_hint(&final_url), &pasted_name()));
            save(app, &stem, &bytes)
        });
        match added {
            Ok(r) => {
                result.added.extend(r.added);
                result.duplicates.extend(r.duplicates);
            }
            Err(e) => {
                log::warn!("couldn't add {image}: {e}");
                first_error.get_or_insert(e);
            }
        }
    }
    if result.added.is_empty() && result.duplicates.is_empty() {
        return Err(first_error.unwrap_or_else(|| "That post doesn't have any pictures.".into()));
    }
    Ok(result)
}

// ---------- commands ----------

/// Raw image bytes in the request body (from a drop or a paste); the original filename,
/// if any, comes percent-encoded in the `x-filename` header.
#[tauri::command(async)]
pub fn import_bytes(app: AppHandle, request: tauri::ipc::Request<'_>) -> Result<ImportResult, String> {
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("Expected raw image bytes.".into());
    };
    let name = request
        .headers()
        .get("x-filename")
        .and_then(|v| v.to_str().ok())
        .map(crate::thumbs::percent_decode_str);
    let result = add_bytes(&app, name.as_deref(), bytes)?;
    finish(&app, &result);
    Ok(result)
}

#[tauri::command]
pub async fn import_url(app: AppHandle, url: String) -> Result<ImportResult, String> {
    let result = add_url(&app, &url).await?;
    finish(&app, &result);
    Ok(result)
}

/// Ctrl+V on Linux: WebKitGTK's paste event carries no images or files, so the pane asks
/// for whatever is on the clipboard instead: files (copied in a file manager) or an image.
/// Nothing usable there (text, say) adds nothing. `pasted_text`: only if the clipboard
/// still holds that text, i.e. nothing new has been copied since that paste (the pane asks
/// again only after a pasted link failed to download, which can take a while).
#[tauri::command(async)]
pub fn import_clipboard(app: AppHandle, pasted_text: Option<String>) -> Result<ImportResult, String> {
    let mut clipboard = arboard::Clipboard::new().map_err(|e| format!("Couldn't read the clipboard: {e}"))?;
    if let Some(pasted) = pasted_text
        && clipboard.get_text().map(|t| t.trim().to_string()).ok() != Some(pasted.trim().to_string())
    {
        return Ok(ImportResult::default());
    }
    let mut result = ImportResult::default();
    let mut failure = None;
    // An empty list (only http:// or other non-local URIs) falls through to the image.
    if let Some(files) = clipboard.get().file_list().ok().filter(|f| !f.is_empty()) {
        for file in files {
            match read_capped(&file).and_then(|bytes| add_bytes(&app, file.file_name().and_then(|n| n.to_str()), &bytes)) {
                Ok(r) => {
                    result.added.extend(r.added);
                    result.duplicates.extend(r.duplicates);
                }
                Err(e) => failure = Some(e),
            }
        }
    } else {
        match clipboard.get_image() {
            Ok(pixels) => {
                use image::ImageEncoder;
                if pixels.bytes.len() != pixels.width * pixels.height * 4 {
                    return Err("The image on the clipboard is damaged.".into());
                }
                let mut png = Vec::new();
                image::codecs::png::PngEncoder::new(&mut png)
                    .write_image(&pixels.bytes, pixels.width as u32, pixels.height as u32, image::ExtendedColorType::Rgba8)
                    .map_err(|e| format!("Couldn't read the image on the clipboard: {e}"))?;
                result = add_bytes(&app, None, &png)?;
            }
            // An image that's there but won't decode (huge, damaged). Anything else means there's
            // no image: apps that only offer text answer an image request in all sorts of ways
            // (nothing, or "incorrect type received").
            Err(e @ arboard::Error::ConversionFailure) => {
                return Err(format!("Couldn't read the image on the clipboard: {e}"));
            }
            Err(_) => {}
        }
    }
    finish(&app, &result);
    match failure {
        Some(e) if result.added.is_empty() && result.duplicates.is_empty() => Err(e),
        _ => Ok(result),
    }
}

/// Reads a file copied in a file manager, refusing anything that isn't a regular file
/// or is over the size limit before reading it (a video, `/dev/zero`).
fn read_capped(path: &Path) -> Result<Vec<u8>, String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let meta = std::fs::metadata(path).map_err(|e| format!("Couldn't read {name}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{name} isn't a file."));
    }
    if meta.len() > MAX_BYTES as u64 {
        return Err("That file is too big (over 50 MB).".into());
    }
    std::fs::read(path).map_err(|e| format!("Couldn't read {name}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_page_preview_images() {
        let html = r#"<html><head><meta property="og:title" content="x">
            <meta property="og:image" content="https://i.example.com/a.jpg?x=1&amp;y=2" /></head>"#;
        assert_eq!(page_image(html).as_deref(), Some("https://i.example.com/a.jpg?x=1&y=2"));
        let tw = r#"<meta name='twitter:image' content='/img/b.png'>"#;
        assert_eq!(page_image(tw).as_deref(), Some("/img/b.png"));
        assert_eq!(page_image("<p>og:image is cool</p>"), None);
    }

    #[test]
    fn names_are_clean_and_unique() {
        assert_eq!(clean_stem("C:\\Downloads\\this is fine.PNG", "x"), "this is fine");
        assert_eq!(clean_stem("what?.jpg", "x"), "what_");
        assert_eq!(clean_stem("", "pasted"), "pasted");
        let root = std::env::temp_dir().join(format!("memeity-import-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("cat.png"), b"x").unwrap();
        assert_eq!(free_path(&root, "cat", "png"), root.join("cat (2).png"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_formats_from_bytes() {
        let mut png = Vec::new();
        image::RgbaImage::new(1, 1)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert_eq!(extension_for(&png), Some("png"));
        assert_eq!(extension_for(b"GIF89a...."), Some("gif"));
        assert_eq!(extension_for(b"<html>"), None);
    }
}
