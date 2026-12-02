//! Smart search and tags, as the running app does them: the on-device model, the background
//! pass that embeds every meme, searching by meaning, tag suggestions, and automatic tags.
//! (The maths is in `semantic.rs`; the model itself in `embed.rs`.)
//!
//! It's all opt-in (`Config::smart`): nothing downloads or runs until it's switched on, by
//! the first-run wizard or Settings. Each meme is embedded once, ever, across all devices: the
//! embedding goes in its sidecar, like OCR text, and syncs.

use crate::index::Index;
use crate::semantic::{self, Embedding, Sensitivity, TagModel, Vectors};
use crate::sidecar::{self, CLIP_ENGINE};
use crate::{config, library_rel, sync, tags, update_config, AppState};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{Mutex, RwLock};
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager};

#[cfg(feature = "semantic")]
use crate::embed::{ImageEncoder, TextEncoder};
#[cfg(not(feature = "semantic"))]
use stub::{ImageEncoder, TextEncoder};

/// Shown where the feature can't run (builds for targets ONNX Runtime doesn't support).
const UNAVAILABLE: &str = "Smart search isn't available in this build of memeity.";
/// Upload the new sidecars every this many embedded memes.
const BATCH: usize = 25;
/// The prompt a tag's picture is compared with, to tell "this is a cat" from "this is a picture".
const GENERIC: &str = "a meme";

#[cfg(not(feature = "semantic"))]
mod stub {
    use std::path::Path;
    pub struct ImageEncoder;
    pub struct TextEncoder;
    impl ImageEncoder {
        pub fn new(_: &Path) -> Result<Self, String> {
            Err(super::UNAVAILABLE.into())
        }
        pub fn embed(&mut self, _: &Path) -> Result<Vec<f32>, String> {
            Err(super::UNAVAILABLE.into())
        }
    }
    impl TextEncoder {
        pub fn new(_: &Path) -> Result<Self, String> {
            Err(super::UNAVAILABLE.into())
        }
        pub fn embed(&mut self, _: &str) -> Result<Vec<f32>, String> {
            Err(super::UNAVAILABLE.into())
        }
    }
}

// ---------- state & status ----------

#[derive(Clone, Serialize)]
pub struct SmartStatus {
    /// "off" | "preparing" (downloading the model) | "embedding" | "ready" | "unavailable"
    pub state: &'static str,
    pub done: usize,
    pub total: usize,
    /// How much of the model has downloaded (0-100), while preparing.
    pub download_pct: Option<u32>,
    pub message: Option<String>,
    /// Memes that can be searched by meaning.
    pub embedded: usize,
}

impl Default for SmartStatus {
    fn default() -> Self {
        SmartStatus { state: "off", done: 0, total: 0, download_pct: None, message: None, embedded: 0 }
    }
}

#[derive(Default)]
pub struct State {
    pub status: Mutex<SmartStatus>,
    /// Every embedded meme, for searching (kept in step with the index).
    vectors: RwLock<Vectors>,
    /// The text model: loaded on first use (a search, or a tag name), then kept.
    text: Mutex<Option<TextEncoder>>,
    /// The last query and what it means: paging through results asks again with the same one.
    last_query: Mutex<Option<(String, Vec<f32>)>>,
    /// What each tag name (and `GENERIC`) means, by the words embedded.
    words: Mutex<HashMap<String, Vec<f32>>>,
}

fn smart(app: &AppHandle) -> config::Smart {
    config(app).smart
}

/// Smart search is switched on (and this build can run it).
pub fn enabled(app: &AppHandle) -> bool {
    cfg!(feature = "semantic") && smart(app).enabled
}

fn set_status(app: &AppHandle, f: impl FnOnce(&mut SmartStatus)) {
    f(&mut app.state::<AppState>().smart.status.lock().unwrap());
    let _ = app.emit("smart-status", ());
}

fn with_index<T>(app: &AppHandle, f: impl FnOnce(&Index) -> rusqlite::Result<T>) -> Option<T> {
    let state = app.state::<AppState>();
    let guard = state.index.lock().unwrap();
    f(guard.as_ref()?).map_err(|e| log::warn!("smart search index: {e}")).ok()
}

fn model_dir(app: &AppHandle) -> Option<PathBuf> {
    #[cfg(feature = "semantic")]
    return app.path().app_data_dir().ok().map(|d| d.join(crate::models::CLIP_DIR));
    #[cfg(not(feature = "semantic"))]
    {
        let _ = app;
        None
    }
}

fn models_present(app: &AppHandle) -> bool {
    #[cfg(feature = "semantic")]
    return model_dir(app).is_some_and(|dir| crate::models::all_present(&dir, &crate::models::CLIP_FILES));
    #[cfg(not(feature = "semantic"))]
    {
        let _ = app;
        false
    }
}

/// Downloads the model if it isn't here yet, reporting progress. Returns its folder.
fn ensure_models(app: &AppHandle) -> Result<PathBuf, String> {
    #[cfg(feature = "semantic")]
    {
        use crate::models;
        let dir = model_dir(app).ok_or("No app data folder.")?;
        if !models::all_present(&dir, &models::CLIP_FILES) {
            let message = format!("Downloading the search model ({})…", models::CLIP_DOWNLOAD_SIZE);
            set_status(app, |s| {
                *s = SmartStatus { state: "preparing", download_pct: Some(0), message: Some(message), ..Default::default() }
            });
            let mut last = 0;
            models::ensure_all(&dir, &models::CLIP_FILES, &mut |done, total| {
                let pct = (done * 100 / total.max(1)).min(100) as u32;
                if pct != last {
                    last = pct;
                    set_status(app, |s| s.download_pct = Some(pct));
                }
            })?;
        }
        Ok(dir)
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = app;
        Err(UNAVAILABLE.into())
    }
}

/// Runs `f` with the text model, loading it first if needed. None if it isn't downloaded yet
/// (searching never downloads: that's the worker's job) or can't load.
fn with_text<T>(app: &AppHandle, f: impl FnOnce(&mut TextEncoder) -> Result<T, String>) -> Option<T> {
    let state = app.state::<AppState>();
    let mut guard = state.smart.text.lock().unwrap();
    if guard.is_none() {
        if !models_present(app) {
            return None;
        }
        match TextEncoder::new(&model_dir(app)?) {
            Ok(encoder) => *guard = Some(encoder),
            Err(e) => {
                log::warn!("smart search: {e}");
                return None;
            }
        }
    }
    f(guard.as_mut().expect("loaded above")).map_err(|e| log::warn!("smart search: {e}")).ok()
}

/// Reads every embedding from the index into memory, for searching.
pub fn reload_vectors(app: &AppHandle) {
    let rows = with_index(app, |idx| idx.embeddings(CLIP_ENGINE)).unwrap_or_default();
    let all: HashMap<String, Embedding> =
        rows.into_iter().filter_map(|(rel, bytes)| Some((rel, Embedding::from_bytes(&bytes)?))).collect();
    let embedded = all.len();
    app.state::<AppState>().smart.vectors.write().unwrap().replace(all);
    set_status(app, |s| s.embedded = embedded);
}

/// At startup: if it's on, load what's already embedded and warm up the text model, off the
/// main thread, so the first search by meaning is as fast as any other.
pub fn init(app: &AppHandle) {
    if !enabled(app) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        reload_vectors(&app);
        set_status(&app, |s| s.state = "ready");
        with_text(&app, |_| Ok(()));
    });
}

// ---------- searching by meaning ----------

/// How much each meme's meaning matches `query`, for the ones that match (see
/// `semantic::query_bonuses`). Empty if smart search is off, still downloading, or the query
/// is too short to mean anything.
pub fn query_bonuses(app: &AppHandle, query: &str) -> HashMap<String, u32> {
    let query = query.trim();
    if !enabled(app) || query.chars().count() < 2 || query.len() > 200 {
        return HashMap::new();
    }
    let state = app.state::<AppState>();
    if state.smart.vectors.read().unwrap().len() == 0 {
        return HashMap::new();
    }
    let cached = state.smart.last_query.lock().unwrap().as_ref().filter(|(q, _)| q == query).map(|(_, v)| v.clone());
    let Some(vec) = cached.or_else(|| {
        let v = with_text(app, |t| t.embed(query))?;
        *state.smart.last_query.lock().unwrap() = Some((query.to_string(), v.clone()));
        Some(v)
    }) else {
        return HashMap::new();
    };
    semantic::query_bonuses(&state.smart.vectors.read().unwrap(), &vec)
}

// ---------- tag suggestions ----------

/// What a tag's name means: `normalize`d names are `some-thing`, which reads as "some thing".
fn name_words(name: &str) -> String {
    name.replace(['-', '_'], " ")
}

/// Runs `f` with everything tag suggestions are worked out from.
fn with_tag_model<T>(app: &AppHandle, f: impl FnOnce(&TagModel) -> T) -> Option<T> {
    let state = app.state::<AppState>();
    let live = tags::names(app);
    // Only the tags you chose: ones memeity applied itself would vouch for themselves.
    let tags_by_rel: HashMap<String, Vec<String>> = with_index(app, |idx| idx.hand_tags_by_rel())?
        .into_iter()
        .map(|(rel, ids)| (rel, ids.into_iter().filter(|id| live.contains_key(id)).collect::<Vec<_>>()))
        .filter(|(_, ids)| !ids.is_empty())
        .collect();

    // What the names mean (needs the text model; without it, suggestions go by look only).
    let mut names: HashMap<String, Vec<f32>> = HashMap::new();
    let mut generic: Vec<f32> = Vec::new();
    {
        let mut cache = state.smart.words.lock().unwrap();
        let missing: Vec<String> =
            live.values().map(|n| name_words(n)).chain([GENERIC.to_string()]).filter(|w| !cache.contains_key(w)).collect();
        if !missing.is_empty() {
            with_text(app, |t| {
                for w in missing {
                    let v = t.embed(&w)?;
                    cache.insert(w, v);
                }
                Ok(())
            });
        }
        if let Some(g) = cache.get(GENERIC) {
            generic = g.clone();
            for (id, name) in &live {
                if let Some(v) = cache.get(&name_words(name)) {
                    names.insert(id.clone(), v.clone());
                }
            }
        }
    }
    if generic.is_empty() {
        names.clear(); // can't judge names without the "a meme" baseline
        generic = vec![0.0; semantic::DIM];
    }
    let vectors = state.smart.vectors.read().unwrap();
    Some(f(&TagModel { vectors: &vectors, tags_by_rel: &tags_by_rel, names: &names, generic: &generic }))
}

#[derive(Serialize)]
pub struct TagSuggestion {
    /// Tag id.
    pub tag: String,
    pub name: String,
    /// 0-1.
    pub confidence: f32,
    /// "similar" (memes you tagged look like this) | "name" (the tag's name describes it)
    pub basis: &'static str,
    /// How many of the asked-about memes it's suggested for.
    pub memes: usize,
}

/// Tags worth suggesting for these memes (in the tag picker): the ones suggested for at
/// least half of them.
#[tauri::command(async)]
pub fn suggest_tags(app: AppHandle, paths: Vec<String>) -> Vec<TagSuggestion> {
    let prefs = smart(&app);
    if !enabled(&app) || prefs.tags == "off" || paths.is_empty() {
        return Vec::new();
    }
    let Some((_, root)) = crate::sync_target(&app) else { return Vec::new() };
    let (suggest_at, _) = Sensitivity::parse(&prefs.sensitivity).bars();
    let live = tags::names(&app);

    // Each meme: its relative path, and the tags it has or has dismissed.
    let mut targets: Vec<(String, HashSet<String>)> = Vec::new();
    for path in &paths {
        let Ok((_, rel)) = library_rel(&app, Path::new(path)) else { continue };
        let Some(md5) = with_index(&app, |idx| idx.lookup(&rel)).flatten().map(|e| e.md5) else { continue };
        let sc = sidecar::read(&root, &md5).unwrap_or_default();
        targets.push((rel, sc.tags.into_iter().chain(sc.dismissed_tags).collect()));
    }
    if targets.is_empty() {
        return Vec::new();
    }
    let found = with_tag_model(&app, |model| {
        // tag -> (memes it's suggested for, total confidence, best confidence, its basis)
        let mut votes: HashMap<String, (usize, f32, f32, semantic::Basis)> = HashMap::new();
        for (rel, skip) in &targets {
            for s in model.suggest(rel, skip, suggest_at) {
                let v = votes.entry(s.tag).or_insert((0, 0.0, 0.0, s.basis));
                v.0 += 1;
                v.1 += s.confidence;
                if s.confidence > v.2 {
                    (v.2, v.3) = (s.confidence, s.basis);
                }
            }
        }
        votes
    })
    .unwrap_or_default();
    let mut out: Vec<TagSuggestion> = found
        .into_iter()
        .filter(|(_, (n, ..))| n * 2 >= targets.len())
        .filter_map(|(tag, (n, total, _, basis))| {
            Some(TagSuggestion {
                name: live.get(&tag)?.clone(),
                tag,
                confidence: total / n as f32,
                basis: if basis == semantic::Basis::Name { "name" } else { "similar" },
                memes: n,
            })
        })
        .collect();
    out.sort_by(|a, b| b.memes.cmp(&a.memes).then(b.confidence.total_cmp(&a.confidence)));
    out.truncate(5);
    out
}

/// "Not this one": these memes are never suggested this tag again.
#[tauri::command(async)]
pub fn dismiss_suggestion(app: AppHandle, paths: Vec<String>, tag: String) -> Result<(), String> {
    let (_, root) = crate::sync_target(&app).ok_or("memeity isn't set up yet.")?;
    let mut seen = HashSet::new();
    for path in &paths {
        let (_, rel) = library_rel(&app, Path::new(path))?;
        let Some(md5) = with_index(&app, |idx| idx.lookup(&rel)).flatten().map(|e| e.md5) else { continue };
        if !seen.insert(md5.clone()) {
            continue;
        }
        let mut sc = sidecar::read(&root, &md5).unwrap_or_default();
        if !sc.dismissed_tags.contains(&tag) {
            sc.dismissed_tags.push(tag.clone());
            sidecar::write(&root, &md5, &sc).map_err(|e| format!("Couldn't save: {e}"))?;
        }
    }
    sync::trigger(&app);
    Ok(())
}

// ---------- the background pass ----------

/// What the text worker keeps between passes.
#[derive(Default)]
pub struct Worker {
    images: Option<ImageEncoder>,
    /// Memes whose picture couldn't be read, so one bad file isn't retried every pass.
    failed: HashSet<String>,
}

/// Embeds every meme that doesn't have an embedding yet: from its sidecar if another device
/// made one, otherwise by running the model. Lowest priority, like the duplicate finder: it
/// stops as soon as anything else needs the worker, and the next pass carries on.
pub fn pass(app: &AppHandle, root: &Path, rx: &Receiver<()>, worker: &mut Worker, waiting: &HashMap<String, Instant>) {
    if !enabled(app) {
        worker.images = None;
        if app.state::<AppState>().smart.status.lock().unwrap().state != "off" {
            set_status(app, |s| *s = SmartStatus::default());
        }
        return;
    }
    let Some(missing) = with_index(app, |idx| idx.missing_embeddings(CLIP_ENGINE)) else { return };

    // One per picture, not per file: copies share an embedding.
    let mut todo: Vec<(String, String)> = Vec::new();
    let mut seen = HashSet::new();
    let mut adopted = false;
    for (rel, md5) in missing {
        if !seen.insert(md5.clone()) {
            continue;
        }
        let sc = sidecar::read(root, &md5);
        // Another device already worked it out.
        if let Some(emb) = sc.as_ref().and_then(|s| s.clip.as_ref()).filter(|c| c.engine == CLIP_ENGINE).and_then(|c| Embedding::from_base64(&c.v)) {
            with_index(app, |idx| idx.set_embedding(&md5, CLIP_ENGINE, &emb.to_bytes()));
            adopted = true;
            continue;
        }
        // Just arrived from Drive with no sidecar yet: the device that added it is on it.
        if sc.is_none() && waiting.contains_key(&rel) {
            continue;
        }
        if !worker.failed.contains(&rel) {
            todo.push((rel, md5));
        }
    }
    if adopted || todo.is_empty() {
        // Also picks up renames and deletions (the embeddings are by path in memory).
        reload_vectors(app);
    }
    if adopted {
        let _ = app.emit("library-changed", ());
    }
    if todo.is_empty() {
        set_status(app, |s| {
            s.state = "ready";
            s.done = 0;
            s.total = 0;
            s.download_pct = None;
            s.message = None;
        });
        return;
    }

    if worker.images.is_none() {
        let loaded = ensure_models(app).and_then(|dir| ImageEncoder::new(&dir));
        match loaded {
            Ok(e) => worker.images = Some(e),
            Err(message) => {
                log::warn!("smart search: {message}");
                set_status(app, |s| {
                    *s = SmartStatus { state: "unavailable", message: Some(message), embedded: s.embedded, ..Default::default() }
                });
                return;
            }
        }
    }
    let encoder = worker.images.as_mut().expect("loaded above");
    let total = todo.len();
    set_status(app, |s| {
        s.state = "embedding";
        s.done = 0;
        s.total = total;
        s.download_pct = None;
        s.message = None;
    });

    let mut fresh: Vec<(String, String, Embedding)> = Vec::new();
    let mut interrupted = false;
    for (n, (rel, md5)) in todo.into_iter().enumerate() {
        if rx.try_recv().is_ok() {
            interrupted = true; // something changed: that goes first, we resume after
            break;
        }
        let path = rel.split('/').fold(root.to_path_buf(), |p, part| p.join(part));
        if !path.exists() {
            continue;
        }
        let embedded = encoder.embed(&path).and_then(|v| Embedding::from_unit(&v).ok_or_else(|| "wrong size".to_string()));
        match embedded {
            Ok(emb) => {
                // Share it: into the sidecar (which syncs), and into this device's index.
                let mut sc = sidecar::read(root, &md5).unwrap_or_default();
                sc.clip = Some(sidecar::Clip { engine: CLIP_ENGINE.to_string(), v: emb.to_base64() });
                if let Err(e) = sidecar::write(root, &md5, &sc) {
                    log::warn!("couldn't write sidecar for {rel}: {e}");
                }
                with_index(app, |idx| idx.set_embedding(&md5, CLIP_ENGINE, &emb.to_bytes()));
                app.state::<AppState>().smart.vectors.write().unwrap().set(&rel, emb.clone());
                fresh.push((rel, md5, emb));
            }
            Err(e) => {
                log::warn!("couldn't embed {rel}: {e}");
                worker.failed.insert(rel);
            }
        }
        let done = n + 1;
        set_status(app, |s| {
            s.done = done;
            s.embedded = s.embedded.max(done);
        });
        if done % BATCH == 0 {
            sync::trigger(app); // upload the new sidecars
            let _ = app.emit("library-changed", ());
        }
    }

    if !enabled(app) {
        // Switched off mid-pass (that's what interrupted it): don't load it all back in.
        set_status(app, |s| *s = SmartStatus::default());
        sync::trigger(app); // the sidecars written so far
        return;
    }
    let applied = auto_tag(app, root, &fresh);
    reload_vectors(app);
    set_status(app, |s| {
        s.state = "ready";
        s.done = 0;
        s.total = 0;
    });
    let _ = app.emit("library-changed", ());
    if applied > 0 {
        let _ = app.emit("tags-changed", ());
    }
    sync::trigger(app);
    if interrupted {
        crate::textindex::trigger(app);
    }
}

// ---------- automatic tags ----------

/// Tags the memes just embedded, in "auto" mode, with the tags that have earned it (see
/// `semantic::Trust`). Only memes added since automatic tagging was switched on: turning it
/// on doesn't tag the whole library you already had. Returns how many tags it added.
fn auto_tag(app: &AppHandle, root: &Path, fresh: &[(String, String, Embedding)]) -> usize {
    let prefs = smart(app);
    if prefs.tags != "auto" || fresh.is_empty() {
        return 0;
    }
    let since = match prefs.auto_since {
        Some(t) => t,
        None => {
            // Set to "auto" some other way (an older config): from now on.
            let now = crate::now_ms();
            update_config(app, |c| c.smart.auto_since = Some(now));
            now
        }
    };
    let fresh: Vec<&(String, String, Embedding)> = fresh.iter().filter(|(rel, ..)| added_ms(root, rel) >= Some(since)).collect();
    if fresh.is_empty() {
        return 0;
    }
    let (_, apply_at) = Sensitivity::parse(&prefs.sensitivity).bars();
    let to_add: Vec<(String, Vec<String>)> = with_tag_model(app, |model| {
        let trust = model.trust(apply_at);
        let earned: HashSet<&String> = trust.iter().filter(|(_, t)| t.earned()).map(|(tag, _)| tag).collect();
        if earned.is_empty() {
            return Vec::new();
        }
        fresh
            .iter()
            .filter_map(|&(rel, md5, emb)| {
                let sc = sidecar::read(root, md5).unwrap_or_default();
                let skip: HashSet<&String> = sc.tags.iter().chain(&sc.dismissed_tags).collect();
                let add: Vec<String> = model
                    .scores(emb, rel)
                    .into_values()
                    .filter(|s| s.confidence >= apply_at && earned.contains(&s.tag) && !skip.contains(&s.tag))
                    .map(|s| s.tag)
                    .collect();
                (!add.is_empty()).then(|| (md5.clone(), add))
            })
            .collect()
    })
    .unwrap_or_default();

    let mut applied = 0;
    for (md5, add) in to_add {
        let mut sc = sidecar::read(root, &md5).unwrap_or_default();
        for tag in add {
            if !sc.tags.contains(&tag) {
                sc.tags.push(tag.clone());
                sc.auto_tags.push(tag);
                applied += 1;
            }
        }
        if sidecar::write(root, &md5, &sc).is_ok() {
            with_index(app, |idx| idx.set_meme_tags(&md5, &sc.tags, &sc.auto_tags));
        }
    }
    applied
}

/// When a meme came into the library: its file's modified time (memeity keeps Drive's on
/// download, so a meme you've had for ages stays old on every device).
fn added_ms(root: &Path, rel: &str) -> Option<i64> {
    let path = rel.split('/').fold(root.to_path_buf(), |p, part| p.join(part));
    let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok()?;
    Some(modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_millis() as i64)
}

#[derive(Serialize)]
pub struct AutoTagReport {
    pub name: String,
    pub hits: u32,
    pub guesses: u32,
    pub earned: bool,
}

/// For Settings: how each of your tags does at guessing the memes you've tagged by hand, and
/// so which may be applied automatically.
#[tauri::command(async)]
pub fn auto_tag_report(app: AppHandle) -> Vec<AutoTagReport> {
    if !enabled(&app) {
        return Vec::new();
    }
    let (_, apply_at) = Sensitivity::parse(&smart(&app).sensitivity).bars();
    let live = tags::names(&app);
    let mut out: Vec<AutoTagReport> = with_tag_model(&app, |model| {
        let trust = model.trust(apply_at);
        live.iter()
            .map(|(id, name)| {
                let t = trust.get(id).copied().unwrap_or_default();
                AutoTagReport { name: name.clone(), hits: t.hits, guesses: t.guesses, earned: t.earned() }
            })
            .collect()
    })
    .unwrap_or_default();
    out.sort_by(|a, b| b.earned.cmp(&a.earned).then(b.hits.cmp(&a.hits)).then(a.name.cmp(&b.name)));
    out
}

/// Takes back every tag memeity applied by itself (the ones you haven't touched since), and
/// never suggests them for those memes again. Returns how many it removed.
#[tauri::command(async)]
pub fn undo_auto_tags(app: AppHandle) -> Result<usize, String> {
    let (_, root) = crate::sync_target(&app).ok_or("memeity isn't set up yet.")?;
    let mut removed = 0;
    let entries = std::fs::read_dir(root.join(sidecar::META_DIR)).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(md5) = name.strip_suffix(".json").filter(|m| m.len() == 32 && m.chars().all(|c| c.is_ascii_hexdigit())) else {
            continue; // tag files and anything else in there
        };
        let Some(mut sc) = sidecar::read(&root, md5) else { continue };
        if sc.auto_tags.is_empty() {
            continue;
        }
        let auto = std::mem::take(&mut sc.auto_tags);
        sc.tags.retain(|t| !auto.contains(t));
        for tag in auto {
            removed += 1;
            if !sc.dismissed_tags.contains(&tag) {
                sc.dismissed_tags.push(tag);
            }
        }
        sidecar::write(&root, md5, &sc).map_err(|e| format!("Couldn't save: {e}"))?;
        with_index(&app, |idx| idx.set_meme_tags(md5, &sc.tags, &sc.auto_tags));
    }
    if removed > 0 {
        tags::changed(&app);
        let _ = app.emit("library-changed", ());
    }
    Ok(removed)
}

// ---------- settings ----------

/// Smart search's preferences and progress, for the UI.
#[derive(Serialize)]
pub struct SmartInfo {
    /// False in builds that can't run it at all.
    pub available: bool,
    pub enabled: bool,
    /// "off" | "suggest" | "auto"
    pub tags: String,
    /// "careful" | "balanced" | "eager"
    pub sensitivity: String,
    pub status: SmartStatus,
    pub download_size: &'static str,
    /// The model is on this device already (so turning it on is instant).
    pub downloaded: bool,
    /// Tags memeity applied by itself that are still on memes (so they can be taken back,
    /// even with smart search off).
    pub auto_tagged: usize,
}

fn info(app: &AppHandle) -> SmartInfo {
    let prefs = smart(app);
    SmartInfo {
        available: cfg!(feature = "semantic"),
        enabled: enabled(app),
        tags: prefs.tags,
        sensitivity: prefs.sensitivity,
        status: app.state::<AppState>().smart.status.lock().unwrap().clone(),
        #[cfg(feature = "semantic")]
        download_size: crate::models::CLIP_DOWNLOAD_SIZE,
        #[cfg(not(feature = "semantic"))]
        download_size: "",
        downloaded: models_present(app),
        auto_tagged: with_index(app, |idx| idx.auto_tag_count()).unwrap_or(0),
    }
}

#[tauri::command]
pub fn get_smart(app: AppHandle) -> SmartInfo {
    info(&app)
}

/// Changes any of the preferences. Turning it on starts the model download and the
/// background pass; turning it off stops using the model (what's been embedded is kept).
#[tauri::command]
pub fn set_smart(app: AppHandle, enabled: Option<bool>, tags: Option<String>, sensitivity: Option<String>) -> Result<SmartInfo, String> {
    if let Some(tags) = &tags
        && !["off", "suggest", "auto"].contains(&tags.as_str())
    {
        return Err("Unknown tag mode.".into());
    }
    if let Some(s) = &sensitivity
        && !["careful", "balanced", "eager"].contains(&s.as_str())
    {
        return Err("Unknown sensitivity.".into());
    }
    if enabled == Some(true) && !cfg!(feature = "semantic") {
        return Err(UNAVAILABLE.into());
    }
    let was = smart(&app).enabled;
    update_config(&app, |c| {
        if let Some(on) = enabled {
            c.smart.enabled = on;
        }
        if let Some(t) = tags {
            if t == "auto" && c.smart.tags != "auto" {
                c.smart.auto_since = Some(crate::now_ms()); // only memes added from now on
            }
            c.smart.tags = t;
        }
        if let Some(s) = sensitivity {
            c.smart.sensitivity = s;
        }
    });
    let now = smart(&app).enabled;
    if now && !was {
        set_status(&app, |s| *s = SmartStatus { state: "preparing", ..Default::default() });
        init(&app);
        crate::textindex::trigger(&app); // download, then embed
    } else if !now && was {
        turn_off(&app);
    } else if now && enabled.is_none() {
        // Tag mode or sensitivity changed: suggestions and trust follow on their own.
        let _ = app.emit("tags-changed", ());
    }
    Ok(info(&app))
}

/// Stops using the model and frees what it holds in memory. Embeddings stay on disk.
fn turn_off(app: &AppHandle) {
    let state = app.state::<AppState>();
    *state.smart.text.lock().unwrap() = None;
    *state.smart.last_query.lock().unwrap() = None;
    state.smart.vectors.write().unwrap().replace(HashMap::new());
    set_status(app, |s| *s = SmartStatus::default());
    let _ = app.emit("library-changed", ());
    crate::textindex::trigger(app); // the worker lets go of its copy
}

/// Turns smart search off and deletes the downloaded model and every embedding on this device
/// (other devices' and the sidecars' are untouched, so turning it on again is quick).
#[tauri::command(async)]
pub fn remove_smart_data(app: AppHandle) -> Result<SmartInfo, String> {
    update_config(&app, |c| c.smart.enabled = false);
    turn_off(&app);
    with_index(&app, |idx| idx.clear_embeddings());
    app.state::<AppState>().smart.words.lock().unwrap().clear();
    if let Some(dir) = model_dir(&app) {
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Couldn't delete the model: {e}")),
        }
    }
    Ok(info(&app))
}
