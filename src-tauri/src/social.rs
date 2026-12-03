//! Links to posts on social sites: the pictures in the post, at full size, named after the
//! post. (Any other page falls back to its preview image, see `import::add_url`.)
//!
//! - **X / Twitter**: X's own embed service (what embedded tweets on websites use), with no
//!   account or third party involved.
//! - **Reddit**: the post's public JSON. Reddit refuses some networks outright: then the
//!   page's preview image is the fallback, if Reddit lets us see that.
//! - **Bluesky**: its public API.
//! - **Imgur**: single-image pages go straight to the image file.
//!
//! Every post's pictures come back in order, so a gallery adds all of them.

use reqwest::Url;
use serde_json::Value;

/// What a post holds: its pictures (in order) and a name for them.
#[derive(Debug, PartialEq)]
pub struct Post {
    pub images: Vec<Url>,
    /// The post's title or text, cleaned up to be a filename.
    pub name: Option<String>,
}

/// A post on a site memeity knows how to read.
#[derive(Debug, PartialEq)]
enum Site {
    /// Tweet id, and which photo (1-based) if the link pointed at one.
    X { id: String, photo: Option<usize> },
    /// Post id (base 36), or a share link to follow first.
    Reddit { id: Option<String> },
    Bluesky { actor: String, rkey: String },
    /// Imgur single image id.
    Imgur { id: String },
}

const VIDEO: &str = "That post is a video: memeity can only save pictures and GIFs.";
const NO_IMAGES: &str = "That post doesn't have any pictures.";

fn host(url: &Url) -> String {
    let h = url.host_str().unwrap_or_default().to_ascii_lowercase();
    for prefix in ["www.", "mobile.", "m.", "old.", "new."] {
        if let Some(rest) = h.strip_prefix(prefix) {
            return rest.to_string();
        }
    }
    h
}

fn segments(url: &Url) -> Vec<&str> {
    url.path_segments().map(|s| s.filter(|p| !p.is_empty()).collect()).unwrap_or_default()
}

fn recognize(url: &Url) -> Option<Site> {
    let h = host(url);
    let seg = segments(url);
    match h.as_str() {
        "x.com" | "twitter.com" | "fxtwitter.com" | "vxtwitter.com" | "fixupx.com" | "fixvx.com" => {
            // /<user>/status/<id>[/photo/<n>], or /i/web/status/<id>
            let at = seg.iter().position(|s| *s == "status" || *s == "statuses")?;
            let id = seg.get(at + 1).filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))?;
            let photo = match (seg.get(at + 2), seg.get(at + 3)) {
                (Some(&"photo"), Some(n)) => n.parse().ok().filter(|n| *n >= 1),
                _ => None,
            };
            Some(Site::X { id: id.to_string(), photo })
        }
        "reddit.com" => {
            if let Some(at) = seg.iter().position(|s| *s == "comments") {
                return Some(Site::Reddit { id: Some(seg.get(at + 1)?.to_string()) });
            }
            // /r/<sub>/s/<code>: a share link, which redirects to the post.
            (seg.len() == 4 && seg[0] == "r" && seg[2] == "s").then_some(Site::Reddit { id: None })
        }
        "redd.it" => Some(Site::Reddit { id: Some(seg.first()?.to_string()) }),
        "bsky.app" => {
            // /profile/<handle or did>/post/<rkey>
            match seg.as_slice() {
                ["profile", actor, "post", rkey, ..] => Some(Site::Bluesky { actor: actor.to_string(), rkey: rkey.to_string() }),
                _ => None,
            }
        }
        "imgur.com" => match seg.as_slice() {
            // imgur.com/<id> is one image; /a/ and /gallery/ are albums (their preview is used).
            [id] if id.len() >= 5 && id.chars().all(|c| c.is_ascii_alphanumeric()) => Some(Site::Imgur { id: id.to_string() }),
            _ => None,
        },
        _ => None,
    }
}

/// A post's text as a filename: links dropped, whitespace collapsed, cut at a word near
/// 60 characters.
fn name_from(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().filter(|w| !w.starts_with("http://") && !w.starts_with("https://")).collect();
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && out.chars().count() + 1 + w.chars().count() > 60 {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
    }
    let out: String = out.chars().take(80).collect();
    let out = crate::sync::sanitize(&out);
    (!out.is_empty()).then_some(out)
}

fn url_of(v: &Value) -> Option<Url> {
    // Reddit's JSON escapes & in URLs unless asked not to; undo it either way.
    Url::parse(&v.as_str()?.replace("&amp;", "&")).ok()
}

// ---------- X ----------

/// X's embed service wants a token derived from the tweet id (what its own embed script
/// computes: the id / 1e15 * pi, in base 36, without zeros or the point).
fn x_token(id: &str) -> String {
    let n = id.parse::<f64>().unwrap_or(0.0) / 1e15 * std::f64::consts::PI;
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let (mut int, mut frac) = (n.trunc() as u64, n.fract());
    let mut s = Vec::new();
    loop {
        s.push(DIGITS[(int % 36) as usize]);
        int /= 36;
        if int == 0 {
            break;
        }
    }
    s.reverse();
    for _ in 0..12 {
        frac *= 36.0;
        let d = frac.trunc() as usize;
        s.push(DIGITS[d.min(35)]);
        frac -= d as f64;
    }
    s.into_iter().map(char::from).filter(|c| *c != '0').collect()
}

fn parse_x(v: &Value, photo: Option<usize>) -> Result<Post, String> {
    let media = v["mediaDetails"].as_array().cloned().unwrap_or_default();
    let mut images: Vec<Url> = media
        .iter()
        .filter(|m| m["type"] == "photo")
        .filter_map(|m| {
            let mut url = url_of(&m["media_url_https"])?;
            url.set_query(Some("name=orig")); // full size, not the 1200px default
            Some(url)
        })
        .collect();
    if let Some(n) = photo
        && n <= images.len()
    {
        images = vec![images.swap_remove(n - 1)];
    }
    if images.is_empty() {
        return Err(if media.is_empty() { NO_IMAGES.into() } else { VIDEO.into() });
    }
    Ok(Post { images, name: v["text"].as_str().and_then(name_from) })
}

// ---------- Reddit ----------

fn parse_reddit(v: &Value) -> Result<Post, String> {
    let mut post = &v[0]["data"]["children"][0]["data"];
    if post.is_null() {
        return Err("Couldn't read that Reddit post.".into());
    }
    // A crosspost: the pictures are in the original.
    if let Some(original) = post["crosspost_parent_list"].get(0) {
        post = original;
    }
    let name = post["title"].as_str().and_then(name_from);

    // A gallery: in the order the poster chose.
    if let Some(items) = post["gallery_data"]["items"].as_array() {
        let images: Vec<Url> = items
            .iter()
            .filter_map(|item| {
                let meta = &post["media_metadata"][item["media_id"].as_str()?]["s"];
                url_of(&meta["gif"]).or_else(|| url_of(&meta["u"]))
            })
            .collect();
        return if images.is_empty() { Err(NO_IMAGES.into()) } else { Ok(Post { images, name }) };
    }
    if post["is_video"] == true {
        return Err(VIDEO.into());
    }
    // A picture post links straight to it.
    let direct = url_of(&post["url_overridden_by_dest"]).or_else(|| url_of(&post["url"])).filter(|u| {
        let path = u.path().to_ascii_lowercase();
        [".jpg", ".jpeg", ".png", ".gif", ".webp"].iter().any(|ext| path.ends_with(ext))
    });
    if let Some(url) = direct {
        return Ok(Post { images: vec![url], name });
    }
    // Otherwise its preview, if it has one.
    match url_of(&post["preview"]["images"][0]["source"]["url"]) {
        Some(url) => Ok(Post { images: vec![url], name }),
        None => Err(NO_IMAGES.into()),
    }
}

// ---------- Bluesky ----------

fn parse_bluesky(v: &Value) -> Result<Post, String> {
    let post = &v["thread"]["post"];
    let embed = &post["embed"];
    let kind = embed["$type"].as_str().unwrap_or_default();
    // Pictures, or pictures alongside a quoted post.
    let images = if kind.starts_with("app.bsky.embed.recordWithMedia") { &embed["media"]["images"] } else { &embed["images"] };
    let images: Vec<Url> = images.as_array().map(|a| a.iter().filter_map(|i| url_of(&i["fullsize"])).collect()).unwrap_or_default();
    if images.is_empty() {
        let video = kind.contains("video") || embed["media"]["$type"].as_str().is_some_and(|k| k.contains("video"));
        return Err(if video { VIDEO.into() } else { NO_IMAGES.into() });
    }
    Ok(Post { images, name: post["record"]["text"].as_str().and_then(name_from) })
}

// ---------- fetching ----------

async fn json(client: &reqwest::Client, url: Url) -> Result<Value, String> {
    let (bytes, _, _) = crate::import::fetch(client, &url).await?;
    serde_json::from_slice(&bytes).map_err(|_| "That site sent back something memeity couldn't read.".to_string())
}

/// The pictures in the post at `url`, if it's on a site memeity knows. `Ok(None)`: not one
/// of those, or the site wouldn't say, so the page's preview image is the next best thing.
pub async fn resolve(client: &reqwest::Client, url: &Url) -> Result<Option<Post>, String> {
    let Some(site) = recognize(url) else { return Ok(None) };
    let result = match site {
        Site::X { id, photo } => {
            let api = Url::parse_with_params(
                "https://cdn.syndication.twimg.com/tweet-result",
                [("id", id.as_str()), ("token", x_token(&id).as_str()), ("lang", "en")],
            )
            .expect("valid url");
            json(client, api).await.and_then(|v| parse_x(&v, photo))
        }
        Site::Reddit { id } => {
            let id = match id {
                Some(id) => Some(id),
                // A share link: where it redirects to says which post.
                None => client
                    .head(url.clone())
                    .send()
                    .await
                    .ok()
                    .and_then(|r| match recognize(r.url()) {
                        Some(Site::Reddit { id }) => id,
                        _ => None,
                    }),
            };
            let Some(id) = id else { return Ok(None) };
            let api = Url::parse(&format!("https://www.reddit.com/comments/{id}.json?raw_json=1")).expect("valid url");
            json(client, api).await.and_then(|v| parse_reddit(&v))
        }
        Site::Bluesky { actor, rkey } => {
            let api = Url::parse_with_params(
                "https://public.api.bsky.app/xrpc/app.bsky.feed.getPostThread",
                [("uri", format!("at://{actor}/app.bsky.feed.post/{rkey}").as_str()), ("depth", "0"), ("parentHeight", "0")],
            )
            .expect("valid url");
            json(client, api).await.and_then(|v| parse_bluesky(&v))
        }
        Site::Imgur { id } => {
            // Imgur serves the image whatever extension is asked for; the bytes say what it is.
            return Ok(Some(Post { images: vec![Url::parse(&format!("https://i.imgur.com/{id}.png")).expect("valid url")], name: None }));
        }
    };
    match result {
        Ok(post) => Ok(Some(post)),
        // A video or an empty post is the answer: no preview image would do better.
        Err(e) if e == VIDEO || e == NO_IMAGES => Err(e),
        Err(e) => {
            log::info!("couldn't read {} as a post ({e}): trying its preview image", url.host_str().unwrap_or_default());
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn site(url: &str) -> Option<Site> {
        recognize(&Url::parse(url).unwrap())
    }

    #[test]
    fn recognizes_post_links() {
        let x = |id: &str, photo| Some(Site::X { id: id.into(), photo });
        assert_eq!(site("https://x.com/someone/status/1349129669258448897"), x("1349129669258448897", None));
        assert_eq!(site("https://twitter.com/someone/status/123?s=20&t=abc"), x("123", None));
        assert_eq!(site("https://mobile.twitter.com/someone/status/123/photo/2"), x("123", Some(2)));
        assert_eq!(site("https://fxtwitter.com/i/web/status/123"), x("123", None));
        assert_eq!(site("https://x.com/someone"), None);

        let reddit = |id: Option<&str>| Some(Site::Reddit { id: id.map(Into::into) });
        assert_eq!(site("https://www.reddit.com/r/memes/comments/1ckeihf/when_the/"), reddit(Some("1ckeihf")));
        assert_eq!(site("https://old.reddit.com/r/memes/comments/1ckeihf"), reddit(Some("1ckeihf")));
        assert_eq!(site("https://redd.it/1ckeihf"), reddit(Some("1ckeihf")));
        assert_eq!(site("https://www.reddit.com/r/memes/s/AbCdEf123"), reddit(None));
        assert_eq!(site("https://www.reddit.com/r/memes/"), None);

        assert_eq!(
            site("https://bsky.app/profile/bsky.app/post/3n2m24be4e223"),
            Some(Site::Bluesky { actor: "bsky.app".into(), rkey: "3n2m24be4e223".into() })
        );
        assert_eq!(site("https://imgur.com/AbCdEfG"), Some(Site::Imgur { id: "AbCdEfG".into() }));
        assert_eq!(site("https://imgur.com/a/AbCdEfG"), None, "albums use the page's preview");
        assert_eq!(site("https://example.com/status/123"), None);
    }

    #[test]
    fn x_tokens_match_the_embed_script() {
        // Worked out with the embed script's own formula (in JavaScript, by hand).
        assert!(x_token("1349129669258448897").starts_with("39qeyy97t9"), "{}", x_token("1349129669258448897"));
        assert!(x_token("20").chars().all(|c| c.is_ascii_alphanumeric() && c != '0'));
    }

    #[test]
    fn post_text_becomes_a_tidy_name() {
        assert_eq!(name_from("when the code\nworks https://t.co/abc").as_deref(), Some("when the code works"));
        assert_eq!(name_from("a/b: c?").as_deref(), Some("a_b_ c_"));
        assert_eq!(name_from("https://t.co/abc"), None);
        let long = "word ".repeat(30);
        assert!(name_from(&long).unwrap().len() <= 60);
    }

    #[test]
    fn reads_tweets() {
        let v = json!({
            "text": "me at 3am https://t.co/x",
            "mediaDetails": [
                {"type": "photo", "media_url_https": "https://pbs.twimg.com/media/A.jpg"},
                {"type": "photo", "media_url_https": "https://pbs.twimg.com/media/B.jpg"}
            ]
        });
        let post = parse_x(&v, None).unwrap();
        assert_eq!(post.images[0].as_str(), "https://pbs.twimg.com/media/A.jpg?name=orig");
        assert_eq!((post.images.len(), post.name.as_deref()), (2, Some("me at 3am")));
        assert_eq!(parse_x(&v, Some(2)).unwrap().images[0].as_str(), "https://pbs.twimg.com/media/B.jpg?name=orig");

        let video = json!({"mediaDetails": [{"type": "animated_gif", "media_url_https": "https://pbs.twimg.com/x.jpg"}]});
        assert_eq!(parse_x(&video, None).unwrap_err(), VIDEO);
        assert_eq!(parse_x(&json!({"text": "words only"}), None).unwrap_err(), NO_IMAGES);
    }

    fn reddit(data: Value) -> Value {
        json!([{"data": {"children": [{"data": data}]}}])
    }

    #[test]
    fn reads_reddit_posts() {
        let picture = reddit(json!({"title": "Me irl", "url_overridden_by_dest": "https://i.redd.it/abc.jpeg"}));
        assert_eq!(parse_reddit(&picture).unwrap(), Post { images: vec![Url::parse("https://i.redd.it/abc.jpeg").unwrap()], name: Some("Me irl".into()) });

        let gallery = reddit(json!({
            "title": "two",
            "url": "https://www.reddit.com/gallery/abc",
            "gallery_data": {"items": [{"media_id": "b"}, {"media_id": "a"}]},
            "media_metadata": {
                "a": {"s": {"u": "https://preview.redd.it/a.jpg?width=1&amp;s=x"}},
                "b": {"s": {"gif": "https://i.redd.it/b.gif", "u": "https://preview.redd.it/b.jpg"}}
            }
        }));
        let urls: Vec<String> = parse_reddit(&gallery).unwrap().images.iter().map(|u| u.to_string()).collect();
        assert_eq!(urls, ["https://i.redd.it/b.gif", "https://preview.redd.it/a.jpg?width=1&s=x"], "in order, GIFs as GIFs");

        let crosspost = reddit(json!({"title": "x", "crosspost_parent_list": [{"title": "original", "url": "https://i.redd.it/o.png"}]}));
        assert_eq!(parse_reddit(&crosspost).unwrap().name.as_deref(), Some("original"));

        let link = reddit(json!({"title": "t", "url": "https://example.com/article", "preview": {"images": [{"source": {"url": "https://preview.redd.it/p.jpg"}}]}}));
        assert_eq!(parse_reddit(&link).unwrap().images[0].as_str(), "https://preview.redd.it/p.jpg");

        assert_eq!(parse_reddit(&reddit(json!({"title": "v", "is_video": true}))).unwrap_err(), VIDEO);
        assert_eq!(parse_reddit(&reddit(json!({"title": "text post", "url": "https://www.reddit.com/r/x/comments/1"}))).unwrap_err(), NO_IMAGES);
    }

    #[test]
    fn reads_bluesky_posts() {
        let v = json!({"thread": {"post": {
            "record": {"text": "look at him"},
            "embed": {"$type": "app.bsky.embed.images#view", "images": [{"fullsize": "https://cdn.bsky.app/img/feed_fullsize/plain/did:plc:x/abc"}]}
        }}});
        let post = parse_bluesky(&v).unwrap();
        assert_eq!((post.images.len(), post.name.as_deref()), (1, Some("look at him")));

        let quote = json!({"thread": {"post": {"record": {}, "embed": {
            "$type": "app.bsky.embed.recordWithMedia#view",
            "media": {"$type": "app.bsky.embed.images#view", "images": [{"fullsize": "https://cdn.bsky.app/a"}, {"fullsize": "https://cdn.bsky.app/b"}]}
        }}}});
        assert_eq!(parse_bluesky(&quote).unwrap().images.len(), 2);

        let video = json!({"thread": {"post": {"record": {}, "embed": {"$type": "app.bsky.embed.video#view"}}}});
        assert_eq!(parse_bluesky(&video).unwrap_err(), VIDEO);
    }

    /// Developer check against the live sites: `cargo test live_posts -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn live_posts() {
        let client = crate::import::client();
        for url in [
            "https://x.com/someone/status/1349129669258448897",
            "https://bsky.app/profile/bsky.app/post/3n2m24be4e223",
            "https://www.reddit.com/r/memes/comments/1ckeihf/",
        ] {
            let found = tauri::async_runtime::block_on(resolve(&client, &Url::parse(url).unwrap()));
            println!("{url}\n  -> {found:?}");
        }
    }
}
