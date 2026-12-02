//! Semantic search and tag suggestions: the maths on top of CLIP embeddings.
//! (`embed.rs` makes the embeddings; this file only compares them, so it's plain Rust.)
//!
//! Every constant here was tuned on a real 150-meme library (see the notes by each one).
//! The honest summary of that exercise:
//! - **Search** is good for things you can *see* ("formula 1", "seal", "sleeping cat") and
//!   weak for moods ("angry", "crying"). The cutoff is per query, not a fixed similarity,
//!   because a nonsense query scores as high as "crying" in absolute terms.
//! - **Tag suggestions** from your own tagged memes are right about 3 times in 4: CLIP
//!   judges *looks*, so a tag that's about a franchise or a joke (not a look) gets guessed
//!   by art style. Hence: suggestions you confirm are the default, and automatic tagging
//!   only trusts a tag once it has proven itself against memes you already tagged.

use base64::Engine as _;
use std::collections::{HashMap, HashSet};

/// Numbers per embedding (CLIP ViT-B/32).
pub const DIM: usize = 512;
/// Unit-vector components are stored as `round(x * 127)`. Components do reach ~0.8 in real
/// libraries, so anything larger than 127 would clip; this doesn't, and the error it adds
/// to a similarity is under 0.01 (the gaps that matter are 0.02-0.08).
const SCALE: f32 = 127.0;

// ---------- embeddings ----------

/// One meme's embedding, quantized to a signed byte per number: 512 bytes, so 10,000 memes
/// are 5 MB in memory, and comparing two is an integer dot product.
#[derive(Clone, PartialEq)]
pub struct Embedding([i8; DIM]);

impl Embedding {
    /// Quantizes a unit vector (what `embed.rs` returns). None if it isn't `DIM` long.
    pub fn from_unit(v: &[f32]) -> Option<Self> {
        let v: &[f32; DIM] = v.try_into().ok()?;
        let mut out = [0i8; DIM];
        for (o, x) in out.iter_mut().zip(v) {
            *o = (x * SCALE).round().clamp(-127.0, 127.0) as i8;
        }
        Some(Embedding(out))
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let bytes: &[u8; DIM] = bytes.try_into().ok()?;
        Some(Embedding(bytes.map(|b| b as i8)))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.iter().map(|&b| b as u8).collect()
    }

    /// For the sidecar (see `sidecar::Clip`).
    pub fn to_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(self.to_bytes())
    }

    pub fn from_base64(s: &str) -> Option<Self> {
        Self::from_bytes(&base64::engine::general_purpose::STANDARD.decode(s).ok()?)
    }

    /// Similarity with another meme: 1 = the same picture, ~0.5 = unrelated memes.
    pub fn similarity(&self, other: &Embedding) -> f32 {
        let dot: i32 = self.0.iter().zip(&other.0).map(|(&a, &b)| a as i32 * b as i32).sum();
        dot as f32 / (SCALE * SCALE)
    }

    /// Similarity with a text embedding (an exact `f32` unit vector): ~0.2-0.3, where
    /// 0.3 is a very good match.
    pub fn similarity_to_text(&self, text: &[f32]) -> f32 {
        let dot: f32 = self.0.iter().zip(text).map(|(&a, &b)| a as f32 * b).sum();
        dot / SCALE
    }
}

/// Every embedded meme on this device, by library-relative path, for searching.
#[derive(Default)]
pub struct Vectors {
    by_rel: HashMap<String, Embedding>,
}

impl Vectors {
    pub fn replace(&mut self, all: HashMap<String, Embedding>) {
        self.by_rel = all;
    }

    pub fn set(&mut self, rel: &str, e: Embedding) {
        self.by_rel.insert(rel.to_string(), e);
    }

    pub fn get(&self, rel: &str) -> Option<&Embedding> {
        self.by_rel.get(rel)
    }

    pub fn len(&self) -> usize {
        self.by_rel.len()
    }

}

// ---------- search ----------

/// A match must stand out from how the *rest of the library* scores for the same query,
/// measured in robust standard deviations (median and MAD, so a query that fits a quarter of
/// the library doesn't drown its own matches). A fixed similarity can't work: nonsense scores
/// as high as "crying" in absolute terms. Real queries on a 152-meme library: "formula 1" 6.5,
/// "seal" 5.4, "cat" 4.2, "car" 3.7; nonsense ("asdfgh qwerty") 2.2, vague moods 2.1-2.4.
///
/// The bar rises with the library: the more memes, the better the best of them will look by
/// pure chance (about sqrt(2 ln n) deviations), and a bar that ignores that would find
/// "matches" for everything in a big library. Small libraries are capped by what's possible
/// at all (the best z any meme can reach is about (n-1)/sqrt(n)).
fn min_z(n: usize) -> f32 {
    let n = n as f32;
    let chance = 0.95 * (2.0 * n.ln()).sqrt();
    chance.max(2.0).min(0.85 * (n - 1.0) / n.sqrt())
}
/// At this z a match gets the full bonus.
const TOP_Z: f32 = 6.0;
/// Most memes a query brings in by meaning alone.
const MAX_RESULTS: usize = 40;
/// Below this many embedded memes there's nothing to compare against.
const MIN_LIBRARY: usize = 8;
/// Search score for a meaning match: from just-passing (`BASE`) to a perfect one (+`SPAN`).
/// Filename and image-text matches score 100-300, so a strong meaning match ranks with a
/// decent text match, a weak one below it, and one that's also a text match above both.
const BONUS_BASE: u32 = 60;
const BONUS_SPAN: u32 = 100;

/// How much each meme's meaning matches the query (`text`: the query's embedding), for the
/// memes that match at all.
pub fn query_bonuses(vectors: &Vectors, text: &[f32]) -> HashMap<String, u32> {
    let n = vectors.len();
    if n < MIN_LIBRARY {
        return HashMap::new();
    }
    let sims: Vec<(&String, f32)> = vectors.by_rel.iter().map(|(rel, e)| (rel, e.similarity_to_text(text))).collect();
    let median_of = |mut v: Vec<f32>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let median = median_of(sims.iter().map(|&(_, s)| s).collect());
    // 1.4826 turns the median absolute deviation into a standard deviation, for bell-shaped data.
    let spread = 1.4826 * median_of(sims.iter().map(|&(_, s)| (s - median).abs()).collect());
    if spread < 1e-6 {
        return HashMap::new();
    }
    let bar = min_z(n);
    let mut found: Vec<(&String, f32)> =
        sims.iter().map(|&(rel, s)| (rel, (s - median) / spread)).filter(|&(_, z)| z >= bar).collect();
    found.sort_by(|a, b| b.1.total_cmp(&a.1));
    found
        .into_iter()
        .take(MAX_RESULTS)
        .map(|(rel, z)| {
            let strength = ((z - bar) / (TOP_Z - bar)).clamp(0.0, 1.0);
            (rel.clone(), BONUS_BASE + (BONUS_SPAN as f32 * strength) as u32)
        })
        .collect()
}

// ---------- tag suggestions ----------

/// How eagerly memeity suggests and applies tags (Settings, and the first-run wizard).
/// Each gives the confidence needed to *suggest* a tag and to *apply* one by itself.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sensitivity {
    Careful,
    Balanced,
    Eager,
}

impl Sensitivity {
    pub fn parse(s: &str) -> Sensitivity {
        match s {
            "careful" => Sensitivity::Careful,
            "eager" => Sensitivity::Eager,
            _ => Sensitivity::Balanced,
        }
    }

    /// (suggest at, apply at). In the real-library test, suggestions at 0.5 were right
    /// ~70% of the time and at 0.7 ~77%; applying needs far more (and a trusted tag, below).
    pub fn bars(self) -> (f32, f32) {
        match self {
            Sensitivity::Careful => (0.7, 0.9),
            Sensitivity::Balanced => (0.5, 0.8),
            Sensitivity::Eager => (0.4, 0.7),
        }
    }
}

/// Why a tag is suggested.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Basis {
    /// Memes you tagged with it look like this one.
    Similar,
    /// The tag's name describes this picture (CLIP reads the name as a prompt).
    Name,
}

#[derive(Clone, Debug)]
pub struct Suggestion {
    pub tag: String,
    /// 0-1.
    pub confidence: f32,
    pub basis: Basis,
}

/// The memes that vote: this many nearest tagged ones.
const NEIGHBORS: usize = 5;
/// A neighbor's vote counts for how much more similar than this it is. (Unrelated memes sit
/// around 0.5-0.6; the same template or art style is 0.75+.)
const VOTE_FLOOR: f32 = 0.6;
/// A tag needs a neighbor at least this similar, and two of them voting, to be suggested by
/// look. (Same-tag nearest neighbors averaged 0.67-0.81, other tags' 0.62-0.74.)
const NEAREST_MIN: f32 = 0.70;
const MIN_VOTES: usize = 2;
/// CLIP's own temperature for turning similarities into probabilities.
const LOGIT_SCALE: f32 = 100.0;
/// Memes checked when working out which tags can be trusted (keeps it quick in a big library).
const TRUST_SAMPLE: usize = 300;
/// A tag is applied automatically only after guessing this many of your tagged memes right,
/// with at most about one miss (a smoothed precision of 85%).
const TRUST_MIN_HITS: u32 = 5;
const TRUST_MIN_PRECISION: f32 = 0.85;

/// How a tag has fared guessing the memes you already tagged.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Trust {
    /// Memes it confidently guessed that really had the tag.
    pub hits: u32,
    /// Memes it confidently guessed at all.
    pub guesses: u32,
}

impl Trust {
    /// Whether memeity may apply this tag without asking.
    pub fn earned(&self) -> bool {
        self.hits >= TRUST_MIN_HITS && (self.hits + 1) as f32 / (self.guesses + 2) as f32 >= TRUST_MIN_PRECISION
    }
}

/// Everything tag suggestions are worked out from.
pub struct TagModel<'a> {
    pub vectors: &'a Vectors,
    /// Tag ids on each meme, by library-relative path (only memes with tags).
    pub tags_by_rel: &'a HashMap<String, Vec<String>>,
    /// Each tag's name as CLIP text embedding, by tag id.
    pub names: &'a HashMap<String, Vec<f32>>,
    /// A plain "a meme": what a picture is compared with, to tell "this is a cat" from
    /// "this is some picture".
    pub generic: &'a [f32],
}

impl TagModel<'_> {
    /// How well each tag fits `target` (a meme at `own_rel`, ignored as its own neighbor).
    pub fn scores(&self, target: &Embedding, own_rel: &str) -> HashMap<String, Suggestion> {
        let mut out: HashMap<String, Suggestion> = HashMap::new();
        let mut put = |s: Suggestion| {
            if out.get(&s.tag).is_none_or(|old| old.confidence < s.confidence) {
                out.insert(s.tag.clone(), s);
            }
        };

        // 1. By look: the tags of the memes nearest to this one among those you've tagged.
        let mut near: Vec<(f32, &Vec<String>)> = self
            .tags_by_rel
            .iter()
            .filter(|(rel, _)| rel.as_str() != own_rel)
            .filter_map(|(rel, tags)| Some((target.similarity(self.vectors.get(rel)?), tags)))
            .collect();
        near.sort_by(|a, b| b.0.total_cmp(&a.0));
        near.truncate(NEIGHBORS);
        let weight = |sim: f32| (sim - VOTE_FLOOR).max(0.0);
        let total: f32 = near.iter().map(|&(sim, _)| weight(sim)).sum();
        if total > 1e-6 {
            let mut votes: HashMap<&String, (f32, f32, usize)> = HashMap::new(); // weight, best sim, count
            for &(sim, tags) in &near {
                for tag in tags {
                    let v = votes.entry(tag).or_insert((0.0, 0.0, 0));
                    v.0 += weight(sim);
                    v.1 = v.1.max(sim);
                    v.2 += (sim >= NEAREST_MIN) as usize;
                }
            }
            for (tag, (w, best, count)) in votes {
                if best >= NEAREST_MIN && count >= MIN_VOTES {
                    put(Suggestion { tag: tag.clone(), confidence: w / total, basis: Basis::Similar });
                }
            }
        }

        // 2. By name: which tag's name (or none: "a meme") this picture is closest to.
        if !self.names.is_empty() {
            let mut logits: Vec<(Option<&String>, f32)> =
                self.names.iter().map(|(id, v)| (Some(id), LOGIT_SCALE * target.similarity_to_text(v))).collect();
            logits.push((None, LOGIT_SCALE * target.similarity_to_text(self.generic)));
            let top = logits.iter().map(|l| l.1).fold(f32::MIN, f32::max);
            let sum: f32 = logits.iter().map(|l| (l.1 - top).exp()).sum();
            for (id, logit) in logits {
                if let Some(tag) = id {
                    put(Suggestion { tag: tag.clone(), confidence: (logit - top).exp() / sum, basis: Basis::Name });
                }
            }
        }
        out
    }

    /// Tags worth suggesting for the meme at `rel`: confident enough, not already on it,
    /// not in `skip` (dismissed). Best first.
    pub fn suggest(&self, rel: &str, skip: &HashSet<String>, bar: f32) -> Vec<Suggestion> {
        let Some(target) = self.vectors.get(rel) else { return Vec::new() };
        let mut found: Vec<Suggestion> = self
            .scores(target, rel)
            .into_values()
            .filter(|s| s.confidence >= bar && !skip.contains(&s.tag))
            .collect();
        found.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        found
    }

    /// How each tag does at guessing memes you've already tagged (each one judged as if it
    /// were new), at the confidence `bar`. Only tags that guessed anything are listed.
    pub fn trust(&self, bar: f32) -> HashMap<String, Trust> {
        let mut rels: Vec<&String> = self.tags_by_rel.keys().filter(|r| self.vectors.get(r).is_some()).collect();
        rels.sort(); // a fixed sample: the same answer every time
        let step = rels.len().div_ceil(TRUST_SAMPLE).max(1);
        let mut out: HashMap<String, Trust> = HashMap::new();
        for rel in rels.into_iter().step_by(step) {
            let target = self.vectors.get(rel).expect("filtered above");
            let truth = &self.tags_by_rel[rel];
            for s in self.scores(target, rel).into_values().filter(|s| s.confidence >= bar) {
                let t = out.entry(s.tag.clone()).or_default();
                t.guesses += 1;
                t.hits += truth.contains(&s.tag) as u32;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible pseudo-random stream (no test dependency on `rand`).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn unit(mut v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        v
    }

    /// A random direction.
    fn random(rng: &mut Lcg) -> Vec<f32> {
        unit((0..DIM).map(|_| rng.next()).collect())
    }

    /// `base` nudged a little: a different meme of the same kind.
    fn near(base: &[f32], rng: &mut Lcg, amount: f32) -> Vec<f32> {
        unit(base.iter().map(|x| x + amount * rng.next() / (DIM as f32).sqrt()).collect())
    }

    fn emb(v: &[f32]) -> Embedding {
        Embedding::from_unit(v).unwrap()
    }

    #[test]
    fn embeddings_round_trip_and_compare() {
        let mut rng = Lcg(1);
        let (a, b) = (random(&mut rng), random(&mut rng));
        let (ea, eb) = (emb(&a), emb(&b));
        assert!((ea.similarity(&ea) - 1.0).abs() < 0.02, "a meme matches itself");
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((ea.similarity(&eb) - exact).abs() < 0.02, "quantizing barely changes similarity");
        assert!((ea.similarity_to_text(&b) - exact).abs() < 0.01);
        assert!(Embedding::from_base64(&ea.to_base64()) == Some(ea.clone()), "sidecar form round-trips");
        assert!(Embedding::from_bytes(&ea.to_bytes()) == Some(ea));
        assert!(Embedding::from_unit(&[0.0; 3]).is_none() && Embedding::from_base64("AAAA").is_none());
    }

    /// A library of unrelated memes, plus a few that match `topic`.
    fn library(rng: &mut Lcg, topic: &[f32], matching: usize, total: usize) -> Vectors {
        let mut v = Vectors::default();
        for i in 0..total {
            let e = if i < matching { near(topic, rng, 1.2) } else { random(rng) };
            v.set(&format!("m{i}.png"), emb(&e));
        }
        v
    }

    #[test]
    fn a_query_finds_what_stands_out() {
        let mut rng = Lcg(7);
        let topic = random(&mut rng);
        let v = library(&mut rng, &topic, 3, 150);
        let found = query_bonuses(&v, &topic);
        let mut rels: Vec<&String> = found.keys().collect();
        rels.sort();
        assert_eq!(rels, ["m0.png", "m1.png", "m2.png"], "exactly the three that match");
        assert!(found.values().all(|&b| (BONUS_BASE..=BONUS_BASE + BONUS_SPAN).contains(&b)));
    }

    #[test]
    fn nonsense_rarely_matches_and_never_floods() {
        // A query that has nothing to do with the library can still get lucky: the bar only
        // makes that rare, and a lucky one finds a handful, never a crowd.
        let mut rng = Lcg(99);
        let topic = random(&mut rng);
        let v = library(&mut rng, &topic, 3, 150);
        let (mut lucky, mut most) = (0, 0);
        for _ in 0..100 {
            let found = query_bonuses(&v, &random(&mut rng));
            lucky += !found.is_empty() as usize;
            most = most.max(found.len());
        }
        assert!(lucky <= 30, "{lucky} of 100 nonsense queries matched something");
        assert!(most <= 5, "a lucky query found {most}");
    }

    #[test]
    fn the_bar_rises_with_the_library() {
        assert!(min_z(1000) > min_z(150) && min_z(150) > min_z(30), "{} {} {}", min_z(30), min_z(150), min_z(1000));
        assert!(min_z(150) > 2.8 && min_z(150) < 3.2, "tuned on a 152-meme library: {}", min_z(150));
        assert!(min_z(MIN_LIBRARY) < 2.2, "a tiny library can still reach it: {}", min_z(MIN_LIBRARY));
    }

    #[test]
    fn a_query_that_fits_a_third_of_the_library_still_finds_it() {
        // The mean and standard deviation would be dragged toward the matches; the median and
        // MAD aren't.
        let mut rng = Lcg(5);
        let topic = random(&mut rng);
        let v = library(&mut rng, &topic, 200, 600);
        assert_eq!(query_bonuses(&v, &topic).len(), MAX_RESULTS);
    }

    #[test]
    fn closer_matches_score_higher() {
        let mut rng = Lcg(11);
        let topic = random(&mut rng);
        // Memes with a given similarity to the topic (like real ones: 0.15-0.3), the rest random.
        let at = |sim: f32, rng: &mut Lcg| {
            let other = random(rng);
            emb(&unit((0..DIM).map(|i| sim * topic[i] + (1.0 - sim * sim).sqrt() * other[i]).collect()))
        };
        let mut v = Vectors::default();
        v.set("close.png", at(0.30, &mut rng));
        v.set("far.png", at(0.18, &mut rng));
        for i in 0..150 {
            v.set(&format!("x{i}.png"), emb(&random(&mut rng)));
        }
        let found = query_bonuses(&v, &topic);
        assert!(found.contains_key("far.png"), "a weaker match still counts: {found:?}");
        assert!(found["close.png"] > found["far.png"], "{found:?}");
    }

    #[test]
    fn tiny_libraries_search_by_a_scaled_bar() {
        let mut rng = Lcg(3);
        let topic = random(&mut rng);
        assert!(query_bonuses(&library(&mut rng, &topic, 1, MIN_LIBRARY - 1), &topic).is_empty(), "too few to compare");
        let found = query_bonuses(&library(&mut rng, &topic, 1, 12), &topic);
        assert!(found.contains_key("m0.png"), "in 12 memes, one clear match still counts");
    }

    // ---------- tags ----------

    /// Tagged memes: `kinds[k]` memes near a random direction, tagged `k`.
    struct World {
        vectors: Vectors,
        tags_by_rel: HashMap<String, Vec<String>>,
        centers: Vec<Vec<f32>>,
    }

    fn world(rng: &mut Lcg, per_kind: &[usize]) -> World {
        let mut w = World { vectors: Vectors::default(), tags_by_rel: HashMap::new(), centers: Vec::new() };
        for (k, &n) in per_kind.iter().enumerate() {
            let center = random(rng);
            for i in 0..n {
                let rel = format!("k{k}-{i}.png");
                w.vectors.set(&rel, emb(&near(&center, rng, 0.8)));
                w.tags_by_rel.insert(rel, vec![format!("tag{k}")]);
            }
            w.centers.push(center);
        }
        w
    }

    fn model<'a>(w: &'a World, names: &'a HashMap<String, Vec<f32>>, generic: &'a [f32]) -> TagModel<'a> {
        TagModel { vectors: &w.vectors, tags_by_rel: &w.tags_by_rel, names, generic }
    }

    #[test]
    fn suggests_the_tag_of_look_alike_memes() {
        let mut rng = Lcg(21);
        let mut w = world(&mut rng, &[6, 6]);
        let generic = random(&mut rng);
        // A new, untagged meme that looks like kind 0.
        w.vectors.set("new.png", emb(&near(&w.centers[0], &mut rng, 0.8)));
        let names = HashMap::new();
        let m = model(&w, &names, &generic);
        let found = m.suggest("new.png", &HashSet::new(), 0.5);
        assert_eq!(found.first().map(|s| s.tag.as_str()), Some("tag0"));
        assert_eq!(found[0].basis, Basis::Similar);
        assert!(found.iter().all(|s| s.tag != "tag1"), "not the other kind's tag");

        // Dismissed suggestions never come back; a meme with no embedding gets none.
        assert!(m.suggest("new.png", &HashSet::from(["tag0".to_string()]), 0.5).is_empty());
        assert!(m.suggest("ghost.png", &HashSet::new(), 0.5).is_empty());
    }

    #[test]
    fn a_lone_example_or_a_distant_one_isnt_enough() {
        let mut rng = Lcg(5);
        let mut w = world(&mut rng, &[1]);
        let generic = random(&mut rng);
        w.vectors.set("new.png", emb(&near(&w.centers[0], &mut rng, 0.3)));
        let names = HashMap::new();
        assert!(model(&w, &names, &generic).suggest("new.png", &HashSet::new(), 0.1).is_empty(), "one example can't vote twice");

        // Plenty of examples, but nothing like the new meme.
        let mut w = world(&mut rng, &[8]);
        w.vectors.set("new.png", emb(&random(&mut rng)));
        assert!(model(&w, &names, &generic).suggest("new.png", &HashSet::new(), 0.1).is_empty());
    }

    #[test]
    fn a_meme_is_never_its_own_neighbor() {
        let mut rng = Lcg(9);
        let w = world(&mut rng, &[6]);
        let generic = random(&mut rng);
        let names = HashMap::new();
        let rel = "k0-0.png";
        let scores = model(&w, &names, &generic).scores(w.vectors.get(rel).unwrap(), rel);
        // Without itself, the other five still vote for its tag, but it isn't a runaway 1.0 from a self-match.
        assert!(scores["tag0"].confidence <= 1.0);
        let only_self: HashMap<String, Vec<String>> = HashMap::from([(rel.to_string(), vec!["tag0".to_string()])]);
        let alone = TagModel { vectors: &w.vectors, tags_by_rel: &only_self, names: &names, generic: &generic };
        assert!(alone.scores(w.vectors.get(rel).unwrap(), rel).is_empty());
    }

    #[test]
    fn a_tags_name_can_suggest_it_with_no_examples() {
        let mut rng = Lcg(33);
        let generic = random(&mut rng);
        let (cat, dog) = (random(&mut rng), random(&mut rng));
        let names = HashMap::from([("cat".to_string(), cat.clone()), ("dog".to_string(), dog)]);
        // Real picture-to-text similarities are ~0.3 for a good match and ~0.2 for "a meme": a
        // picture that's a little of "cat", a little of "a meme", and mostly itself.
        let own = random(&mut rng);
        let picture = unit((0..DIM).map(|i| 0.30 * cat[i] + 0.20 * generic[i] + 0.93 * own[i]).collect());
        let mut w = World { vectors: Vectors::default(), tags_by_rel: HashMap::new(), centers: Vec::new() };
        w.vectors.set("pic.png", emb(&picture));
        let found = model(&w, &names, &generic).suggest("pic.png", &HashSet::new(), 0.5);
        assert_eq!(found.first().map(|s| (s.tag.as_str(), s.basis)), Some(("cat", Basis::Name)));
        assert!(found.iter().all(|s| s.tag != "dog"));

        // A picture that's closer to a plain "a meme" than to "cat" suggests nothing.
        let vague = unit((0..DIM).map(|i| 0.15 * cat[i] + 0.20 * generic[i] + 0.97 * own[i]).collect());
        w.vectors.set("vague.png", emb(&vague));
        assert!(model(&w, &names, &generic).suggest("vague.png", &HashSet::new(), 0.5).is_empty());
    }

    #[test]
    fn trust_is_earned_against_your_own_tagged_memes() {
        let mut rng = Lcg(77);
        let generic = random(&mut rng);
        let names = HashMap::new();

        // Two clean kinds: each tag guesses its own memes right, so both are trusted.
        let w = world(&mut rng, &[10, 10]);
        let trust = model(&w, &names, &generic).trust(0.8);
        assert!(trust["tag0"].earned() && trust["tag1"].earned(), "{trust:?}");

        // Same look, but the tags are assigned at random: guesses are wrong, nothing is trusted.
        let mut w = world(&mut rng, &[20]);
        for (i, tags) in w.tags_by_rel.values_mut().enumerate() {
            *tags = vec![format!("tag{}", i % 2)];
        }
        let trust = model(&w, &names, &generic).trust(0.8);
        assert!(trust.values().all(|t| !t.earned()), "{trust:?}");
    }

    #[test]
    fn trust_needs_enough_proof() {
        assert!(!Trust { hits: 4, guesses: 4 }.earned(), "four hits isn't enough yet");
        assert!(Trust { hits: 5, guesses: 5 }.earned());
        assert!(Trust { hits: 12, guesses: 13 }.earned(), "one miss in 13 is fine");
        assert!(!Trust { hits: 5, guesses: 8 }.earned(), "three misses in 8 is not");
        assert!(!Trust::default().earned());
    }

    /// Developer tool: runs the real search and tagging code on a dump made by
    /// `embed::tests::dump_library`, and prints what it would do.
    /// `MEMEITY_DUMP=… cargo test real_library_report -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_library_report() {
        let dump: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var("MEMEITY_DUMP").unwrap()).unwrap()).unwrap();
        let vec_of = |v: &serde_json::Value| -> Vec<f32> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect() };
        let mut vectors = Vectors::default();
        let mut tags_by_rel: HashMap<String, Vec<String>> = HashMap::new();
        let mut ocr: HashMap<String, String> = HashMap::new();
        for m in dump["memes"].as_array().unwrap() {
            let rel = m["rel"].as_str().unwrap().to_string();
            vectors.set(&rel, emb(&vec_of(&m["emb"])));
            let tags: Vec<String> = m["tags"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect();
            if !tags.is_empty() {
                tags_by_rel.insert(rel.clone(), tags);
            }
            ocr.insert(rel, m["ocr"].as_str().unwrap().replace('\n', " "));
        }
        let queries = dump["queries"].as_object().unwrap();
        println!("library: {} memes, bar z >= {:.2}", vectors.len(), min_z(vectors.len()));
        for q in ["cat", "dog", "car", "formula 1", "seal", "money", "sleeping", "food", "wojak", "happy", "anime", "angry", "crying", "asdfgh qwerty"] {
            let found = query_bonuses(&vectors, &vec_of(&queries[q]));
            let mut best: Vec<(&String, &u32)> = found.iter().collect();
            best.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = best.iter().take(3).map(|(r, b)| format!("{b}:{}", &r[..r.len().min(22)])).collect();
            println!("  {q:14} {:2} results  {}", found.len(), top.join("  "));
        }

        // Tags: each tag's name as a prompt, like the app will do.
        let tag_names: Vec<String> = dump["tags"].as_object().unwrap().values().map(|v| v.as_str().unwrap().to_string()).collect();
        let names: HashMap<String, Vec<f32>> = tag_names.iter().map(|n| (n.clone(), vec_of(&queries[n.as_str()]))).collect();
        // Tags are by name here (the dump has names, not ids).
        let generic = vec_of(&queries["a meme"]);
        let model = TagModel { vectors: &vectors, tags_by_rel: &tags_by_rel, names: &names, generic: &generic };
        for sens in [Sensitivity::Careful, Sensitivity::Balanced, Sensitivity::Eager] {
            let (suggest_at, apply_at) = sens.bars();
            let (mut right, mut shown) = (0, 0);
            for (rel, truth) in &tags_by_rel {
                for s in model.suggest(rel, &HashSet::new(), suggest_at) {
                    shown += 1;
                    right += truth.contains(&s.tag) as usize;
                }
            }
            let trust = model.trust(apply_at);
            let mut t: Vec<String> = trust.iter().map(|(k, v)| format!("{k} {}/{}{}", v.hits, v.guesses, if v.earned() { " EARNED" } else { "" })).collect();
            t.sort();
            println!("{sens:?}: suggesting on tagged memes: {right}/{shown} right | trust at {apply_at}: {}", t.join(", "));
        }
    }

    #[test]
    fn sensitivity_parses_and_orders_its_bars() {
        assert_eq!(Sensitivity::parse("careful"), Sensitivity::Careful);
        assert_eq!(Sensitivity::parse("anything else"), Sensitivity::Balanced);
        let (cs, ca) = Sensitivity::Careful.bars();
        let (es, ea) = Sensitivity::Eager.bars();
        assert!(cs > es && ca > ea, "careful asks for more");
        assert!(ca > cs && ea > es, "applying asks for more than suggesting");
    }
}
