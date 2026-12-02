<script lang="ts">
  // First-run setup, one question at a time, before the tour. Devices that have been using
  // memeity since before a question existed ("smart") are only asked the new ones.
  // Every answer is saved as it's given, so leaving halfway keeps what you chose.
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";
  import { fade, fly } from "svelte/transition";
  import logo from "./assets/logo.png";
  import { applyTheme, DEFAULT_CHOICE, swatchesOf, THEMES, themeById, variantOf, type Theme, type ThemeChoice } from "./themes";

  type SmartStatus = {
    state: "off" | "preparing" | "embedding" | "ready" | "unavailable";
    done: number;
    total: number;
    download_pct: number | null;
    message: string | null;
    embedded: number;
  };
  type TagMode = "off" | "suggest" | "auto";
  type Sensitivity = "careful" | "balanced" | "eager";
  type SmartInfo = {
    available: boolean;
    enabled: boolean;
    tags: TagMode;
    sensitivity: Sensitivity;
    status: SmartStatus;
    download_size: string;
    downloaded: boolean;
  };
  /** The parts of the pane's status the wizard asks about. */
  type Status = {
    primary_action: "paste" | "copy";
    autostart: boolean;
    wayland: boolean;
    theme: ThemeChoice | null;
  };

  let {
    variant,
    status,
    onStatus,
    onDone,
  }: {
    /** "full": a new device, every question. "smart": only what's new since the last wizard. */
    variant: "full" | "smart";
    status: Status;
    /** The pane's status after an answer changed it (the backend hands back the new one). */
    onStatus: (next: Status) => void;
    /** Finished or skipped (the answers are already saved). */
    onDone: () => void;
  } = $props();

  const isMac = navigator.userAgent.includes("Mac");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ms = (n: number) => (reduceMotion ? 0 : n);

  // ---------- what's been chosen ----------

  let smart = $state<SmartInfo | null>(null);
  let error = $state<string | null>(null);

  onMount(() => {
    const load = () => invoke<SmartInfo>("get_smart").then((s) => (smart = s)).catch(() => {});
    load();
    const unlisten = listen("smart-status", load);
    return () => void unlisten.then((f) => f());
  });

  const canSmart = $derived(smart?.available ?? false);
  const smartOn = $derived(smart?.enabled ?? false);
  const tagMode = $derived(smart?.tags ?? "suggest");

  // ---------- the steps ----------

  type StepId = "welcome" | "enter" | "login" | "theme" | "smart" | "tags" | "sensitivity" | "done";

  /** This device's steps: the questions it can answer, and only the follow-ups that apply. */
  const steps = $derived(
    (
      [
        "welcome",
        ...(variant === "full" && !status.wayland ? ["enter"] : []),
        ...(variant === "full" ? ["login", "theme"] : []),
        ...(canSmart ? ["smart"] : []),
        ...(canSmart && smartOn ? ["tags"] : []),
        ...(canSmart && smartOn && tagMode !== "off" ? ["sensitivity"] : []),
        "done",
      ] as StepId[]
    ),
  );
  /** The steps that ask something: progress dots. */
  const asks: StepId[] = $derived(steps.filter((s) => s !== "welcome" && s !== "done"));

  let index = $state(0);
  let dir = $state(1);
  const current = $derived(steps[Math.min(index, steps.length - 1)]);

  function go(delta: number) {
    dir = delta;
    index = Math.min(steps.length - 1, Math.max(0, index + delta));
  }

  // ---------- options ----------

  type Opt = { id: string; title: string; body: string; badge?: string };

  const ENTER: Opt[] = [
    { id: "paste", title: "Paste into the app", body: "Enter drops the meme straight into the chat you were just in.", badge: "Recommended" },
    { id: "copy", title: "Copy to clipboard", body: "Enter copies it, and you paste it yourself." },
  ];
  const LOGIN: Opt[] = [
    {
      id: "yes",
      title: "Yes, start quietly",
      body: `memeity waits in the ${isMac ? "menu bar" : "tray"}, so your shortcut always works.`,
      badge: "Recommended",
    },
    { id: "no", title: "No, I'll open it myself", body: "Your shortcut only works while memeity is running." },
  ];
  const SMART: Opt[] = $derived([
    {
      id: "on",
      title: "Turn it on",
      body: `Downloads a model once (${smart?.download_size ?? "about 155 MB"}), then looks at each meme in the background. It all runs on this device.`,
      badge: "Recommended",
    },
    { id: "off", title: "Not now", body: "Search stays as it is: names, words in the picture, and tags." },
  ]);
  const TAGS: Opt[] = [
    {
      id: "suggest",
      title: "Suggest tags",
      body: "When you tag a meme, memeity offers tags it thinks fit. You decide: nothing is added without a click.",
      badge: "Recommended",
    },
    {
      id: "auto",
      title: "Tag new memes automatically",
      body: "Suggestions, plus: when it's very sure, memeity tags new memes itself. It only does that for tags that have proven they guess right on memes you tagged. At first that may be none.",
    },
    { id: "off", title: "No tag help", body: "memeity won't suggest or add tags." },
  ];
  const SENSITIVITY: Opt[] = [
    { id: "careful", title: "Careful", body: "Only when it's very sure. Fewer suggestions, and fewer wrong ones." },
    { id: "balanced", title: "Balanced", body: "A good middle: most suggestions are right.", badge: "Recommended" },
    { id: "eager", title: "Eager", body: "Suggests more, and is wrong more often." },
  ];

  const HEADINGS: Record<string, string> = {
    enter: "What should Enter do?",
    login: "Start memeity when you log in?",
    theme: "How should it look?",
    smart: "Search by what a meme shows?",
    tags: "Should memeity help with tags?",
    sensitivity: "How readily should it tag?",
  };
  const DESCRIPTIONS = $derived<Record<string, string>>({
    enter: "Shift+Enter does the other one. You can change this in Settings.",
    login: "You can change this in Settings.",
    theme: "Pick one to try it. More themes, accents and light or dark are in Settings.",
    smart:
      "Find “sleeping cat” or “formula 1” even when those words aren't in the name or the picture. memeity never uploads your memes for this.",
    tags: "memeity can learn from the memes you've already tagged. It judges how a meme looks, so tags for a character or a thing work best.",
    sensitivity: "How sure memeity must be before it suggests a tag" + (tagMode === "auto" ? " or adds one" : "") + ".",
  });

  /** The option currently chosen for a step. */
  const chosen = (id: StepId): string | undefined =>
    ({
      enter: status.primary_action,
      login: status.autostart ? "yes" : "no",
      smart: smartOn ? "on" : "off",
      tags: tagMode,
      sensitivity: smart?.sensitivity,
    })[id as "enter"];

  const OPTS = $derived<Record<string, Opt[]>>({ enter: ENTER, login: LOGIN, smart: SMART, tags: TAGS, sensitivity: SENSITIVITY });

  async function attempt<T>(run: () => Promise<T>): Promise<T | undefined> {
    error = null;
    try {
      return await run();
    } catch (e) {
      error = String(e);
    }
  }

  async function choose(step: StepId, id: string) {
    if (chosen(step) === id) return;
    if (step === "enter") {
      const next = await attempt(() => invoke<Status>("set_primary_action", { action: id }));
      if (next) onStatus(next);
    } else if (step === "login") {
      const next = await attempt(() => invoke<Status>("set_autostart", { enabled: id === "yes" }));
      if (next) onStatus(next);
    } else if (step === "smart") {
      smart = (await attempt(() => invoke<SmartInfo>("set_smart", { enabled: id === "on" }))) ?? smart;
    } else if (step === "tags") {
      smart = (await attempt(() => invoke<SmartInfo>("set_smart", { tags: id }))) ?? smart;
    } else if (step === "sensitivity") {
      smart = (await attempt(() => invoke<SmartInfo>("set_smart", { sensitivity: id }))) ?? smart;
    }
  }

  // The theme step.
  const themeChoice = $derived(status.theme ?? DEFAULT_CHOICE);
  const activeTheme = $derived(themeById(themeChoice.theme));
  async function pickTheme(t: Theme) {
    if (t.id === activeTheme.id) return;
    const next: ThemeChoice = { theme: t.id, variant: t.defaultVariant, accent: null };
    applyTheme(next);
    const saved = await attempt(() => invoke<Status>("set_theme", next));
    if (saved) onStatus(saved);
  }

  // ---------- finishing ----------

  const finish = () => onDone();

  function next() {
    if (current === "done") finish();
    else go(1);
  }

  let root: HTMLDivElement | undefined = $state();

  /** Capture phase: the pane's own shortcuts never fire under the wizard. */
  function onKeydown(e: KeyboardEvent) {
    if (e.key === "Tab") return; // move between the buttons
    e.stopImmediatePropagation();
    if (e.ctrlKey || e.metaKey || e.altKey) {
      e.preventDefault();
      return;
    }
    const opts = OPTS[current];
    switch (e.key) {
      case "Enter":
        // Enter on a focused button is that button's click.
        if (document.activeElement instanceof HTMLButtonElement && root?.contains(document.activeElement)) return;
        e.preventDefault();
        next();
        break;
      case "ArrowRight":
        e.preventDefault();
        next();
        break;
      case "ArrowLeft":
        e.preventDefault();
        go(-1);
        break;
      case "ArrowDown":
      case "ArrowUp": {
        if (!opts) break;
        e.preventDefault();
        const at = opts.findIndex((o) => o.id === chosen(current));
        const to = (at + (e.key === "ArrowDown" ? 1 : opts.length - 1)) % opts.length;
        choose(current, opts[to].id);
        break;
      }
      case "Escape":
        e.preventDefault();
        finish();
        break;
      default:
        if (opts && /^[1-9]$/.test(e.key) && opts[+e.key - 1]) {
          e.preventDefault();
          choose(current, opts[+e.key - 1].id);
        }
    }
  }

  onMount(() => {
    window.addEventListener("keydown", onKeydown, true);
    return () => window.removeEventListener("keydown", onKeydown, true);
  });

  /** What the "done" step lists. */
  const summary = $derived.by(() => {
    const rows: [string, string][] = [];
    if (variant === "full") {
      if (!status.wayland) rows.push(["Enter", status.primary_action === "paste" ? "pastes into the app" : "copies to the clipboard"]);
      rows.push(["Launch at login", status.autostart ? "on" : "off"]);
      rows.push(["Theme", activeTheme.name]);
    }
    if (canSmart) {
      rows.push(["Search by meaning", smartOn ? "on" : "off"]);
      if (smartOn) {
        const tagLabel = { off: "no help", suggest: "suggestions", auto: "automatic" }[tagMode];
        rows.push(["Tags", tagMode === "off" ? tagLabel : `${tagLabel}, ${smart?.sensitivity}`]);
      }
    }
    return rows;
  });
  const smartStatus = $derived(smart?.status);
</script>

<div class="wizard" bind:this={root} role="dialog" aria-label="Set up memeity" transition:fade={{ duration: ms(150) }}>
  <div class="top">
    {#if asks.includes(current)}
      <div class="dots" transition:fade={{ duration: ms(150) }} aria-label="Step {asks.indexOf(current) + 1} of {asks.length}">
        {#each asks as s (s)}
          <i class:on={s === current} class:past={steps.indexOf(s) < index}></i>
        {/each}
      </div>
    {/if}
    {#if current !== "done"}
      <button class="skip" onclick={finish}>Skip setup</button>
    {/if}
  </div>

  <div class="stage">
    {#key current}
      <section in:fly={{ x: dir * 28, duration: ms(220) }} out:fade={{ duration: ms(90) }}>
        {#if current === "welcome"}
          <img src={logo} alt="" class="logo" width="56" height="56" />
          {#if variant === "full"}
            <h1>Welcome to memeity</h1>
            <p class="lead">Your memes, searchable and one keypress from any chat. A few quick questions first.</p>
            <button class="btn primary big" onclick={next}>Get started <kbd>↵</kbd></button>
            <p class="small">Takes about a minute. Everything can be changed later in Settings.</p>
          {:else}
            <h1>memeity got smarter</h1>
            <p class="lead">
              It can now find memes by what they <em>show</em>, and help you tag them. It's optional, and it all runs on this
              device.
            </p>
            <button class="btn primary big" onclick={next}>Take a look <kbd>↵</kbd></button>
            <p class="small">Your memes, tags and settings are untouched.</p>
          {/if}
        {:else if current === "done"}
          <h1 class="done"><span class="tick" aria-hidden="true">✓</span> You're all set</h1>
          {#if summary.length}
            <dl class="summary">
              {#each summary as [k, v] (k)}
                <dt>{k}</dt>
                <dd>{v}</dd>
              {/each}
            </dl>
          {/if}
          {#if smartOn && smartStatus?.state === "preparing"}
            <p class="small">
              Downloading the search model{smartStatus.download_pct !== null ? `: ${smartStatus.download_pct}%` : ""}. You can start using
              memeity now; it finishes in the background.
            </p>
            {#if smartStatus.download_pct !== null}
              <div class="bar"><i style:width="{smartStatus.download_pct}%"></i></div>
            {/if}
          {:else if smartOn && smartStatus?.state === "embedding"}
            <p class="small">Looking at your memes… {smartStatus.done} of {smartStatus.total}. Search by meaning improves as it goes.</p>
          {:else if smartOn && smartStatus?.state === "unavailable"}
            <p class="small warn">{smartStatus.message}</p>
          {/if}
          <button class="btn primary big" onclick={next}>
            {variant === "full" ? "Show me around" : "Done"} <kbd>↵</kbd>
          </button>
          <p class="small">Change any of this in Settings{canSmart ? ", including Smart Search" : ""}.</p>
        {:else}
          <div class="ask" class:wide={current === "theme"}>
            <div class="what">
              <h1>{HEADINGS[current]}</h1>
              <p>{DESCRIPTIONS[current]}</p>
            </div>
            <div class="options" role="radiogroup" aria-label={HEADINGS[current]}>
              {#if current === "theme"}
                <div class="themes">
                  {#each THEMES as t (t.id)}
                    {@const sw = swatchesOf(t, variantOf(t, t.id === activeTheme.id ? themeChoice.variant : t.defaultVariant), null)}
                    <button
                      class="theme"
                      class:on={t.id === activeTheme.id}
                      role="radio"
                      aria-checked={t.id === activeTheme.id}
                      onclick={() => pickTheme(t)}
                    >
                      <span class="swatch" style:background={sw[0]} style:color={sw[1]}>
                        <b>Aa</b>
                        <i style:background={sw[2]}></i>
                      </span>
                      <span class="tname">{t.name}</span>
                    </button>
                  {/each}
                </div>
              {:else}
                {#each OPTS[current] as o, n (o.id)}
                  <button
                    class="opt"
                    class:on={chosen(current) === o.id}
                    role="radio"
                    aria-checked={chosen(current) === o.id}
                    onclick={() => choose(current, o.id)}
                  >
                    <span class="radio" aria-hidden="true"></span>
                    <span class="text">
                      <span class="title">
                        {o.title}
                        {#if o.badge}<span class="badge">{o.badge}</span>{/if}
                      </span>
                      <span class="body">{o.body}</span>
                      {#if current === "smart" && o.id === "on" && smartOn && smartStatus?.state === "preparing"}
                        <span class="body strong">
                          Downloading… {smartStatus.download_pct ?? 0}%
                        </span>
                        <span class="bar"><i style:width="{smartStatus.download_pct ?? 0}%"></i></span>
                      {/if}
                    </span>
                    <kbd class="n">{n + 1}</kbd>
                  </button>
                {/each}
              {/if}
              {#if current === "smart" && smartStatus?.state === "unavailable"}
                <p class="small warn">{smartStatus.message}</p>
              {/if}
              {#if error}<p class="small warn">{error}</p>{/if}
            </div>
          </div>
        {/if}
      </section>
    {/key}
  </div>

  {#if current !== "welcome" && current !== "done"}
    <div class="nav">
      <button class="btn ghost" onclick={() => go(-1)}>Back <kbd>←</kbd></button>
      <span class="spacer"></span>
      <button class="btn primary" onclick={next}>Next <kbd>↵</kbd></button>
    </div>
  {/if}
</div>

<style>
  .wizard {
    position: fixed;
    inset: 0;
    z-index: 110; /* above the tour's dimming and the pane's menus */
    display: flex;
    flex-direction: column;
    background: var(--bg);
    color: var(--fg);
  }

  .top {
    position: relative;
    display: flex;
    flex: none;
    align-items: center;
    justify-content: flex-end;
    height: 40px;
    padding: 0 12px;
  }

  .dots {
    position: absolute;
    left: 50%;
    display: flex;
    gap: 6px;
    transform: translateX(-50%);
  }

  .dots i {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: var(--muted);
    transition: width 250ms ease, background 250ms ease;
  }

  .dots i.past {
    background: var(--fg);
    opacity: 0.55;
  }

  .dots i.on {
    width: 20px;
    background: var(--primary);
  }

  .skip {
    border: none;
    background: none;
    color: var(--muted-fg);
    font-size: 12px;
    cursor: pointer;
  }

  .skip:hover {
    color: var(--fg);
  }

  .stage {
    position: relative;
    display: grid;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }

  section {
    grid-area: 1 / 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 0;
    padding: 0 32px;
    overflow-y: auto;
    text-align: center;
  }

  .logo {
    margin-bottom: 14px;
    border-radius: 12px;
  }

  h1 {
    margin: 0;
    font-size: 24px;
    font-weight: 650;
    letter-spacing: -0.02em;
  }

  .lead {
    max-width: 420px;
    margin: 10px 0 22px;
    color: var(--muted-fg);
    font-size: 14px;
    line-height: 1.5;
  }

  .small {
    max-width: 420px;
    margin: 12px 0 0;
    color: var(--muted-fg);
    font-size: 12px;
    line-height: 1.5;
  }

  .warn {
    color: var(--destructive, #f87171);
  }

  .done {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .tick {
    display: grid;
    place-items: center;
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: var(--primary);
    color: var(--primary-fg);
    font-size: 16px;
  }

  .summary {
    display: grid;
    grid-template-columns: auto auto;
    gap: 6px 18px;
    margin: 18px 0 22px;
    font-size: 13px;
    text-align: left;
  }

  .summary dt {
    color: var(--muted-fg);
  }

  .summary dd {
    margin: 0;
    font-weight: 500;
  }

  /* A question: what and why on the left, the choices on the right. */
  .ask {
    display: grid;
    grid-template-columns: 190px minmax(0, 1fr);
    align-items: center;
    gap: 28px;
    width: 100%;
    max-width: 660px;
    text-align: left;
  }

  .ask.wide {
    grid-template-columns: 170px minmax(0, 1fr);
    max-width: 700px;
  }

  .what h1 {
    font-size: 19px;
    line-height: 1.2;
  }

  .what p {
    margin: 8px 0 0;
    color: var(--muted-fg);
    font-size: 13px;
    line-height: 1.5;
  }

  .options {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .opt {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    padding: 11px 12px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: none;
    color: inherit;
    text-align: left;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease;
  }

  .opt:hover {
    border-color: var(--border-strong);
  }

  .opt.on {
    border-color: var(--primary);
    background: color-mix(in srgb, var(--primary) 8%, transparent);
  }

  .radio {
    flex: none;
    width: 14px;
    height: 14px;
    margin-top: 2px;
    border: 1.5px solid var(--border-strong);
    border-radius: 50%;
    transition: border 120ms ease;
  }

  .opt.on .radio {
    border: 4.5px solid var(--primary);
  }

  .text {
    display: flex;
    flex: 1;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }

  .title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13.5px;
    font-weight: 600;
  }

  .badge {
    padding: 1px 7px;
    border-radius: 999px;
    background: var(--muted);
    color: var(--muted-fg);
    font-size: 10.5px;
    font-weight: 500;
  }

  .body {
    color: var(--muted-fg);
    font-size: 12px;
    line-height: 1.45;
  }

  .body.strong {
    margin-top: 4px;
    color: var(--fg);
    font-weight: 500;
  }

  /* The finish screen's download bar sits between the note above and the button below. */
  section > .bar {
    margin: 10px 0 0;
  }

  .small + .btn.big,
  .bar + .btn.big {
    margin-top: 20px;
  }

  .bar {
    display: block;
    width: 100%;
    max-width: 320px;
    height: 4px;
    margin-top: 6px;
    border-radius: 999px;
    background: var(--muted);
    overflow: hidden;
  }

  .bar i {
    display: block;
    height: 100%;
    background: var(--primary);
    transition: width 200ms ease;
  }

  .n {
    flex: none;
    align-self: center;
    opacity: 0.55;
  }

  /* Themes: a small grid of previews. */
  .themes {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(104px, 1fr));
    gap: 8px;
    max-height: 290px;
    padding: 2px;
    overflow-y: auto;
  }

  .theme {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 5px;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: none;
    color: inherit;
    text-align: left;
    cursor: pointer;
  }

  .theme:hover {
    border-color: var(--border-strong);
  }

  .theme.on {
    border-color: var(--primary);
    box-shadow: 0 0 0 1px var(--primary);
  }

  .swatch {
    position: relative;
    display: block;
    height: 40px;
    border-radius: 5px;
    box-shadow: inset 0 0 0 1px rgb(127 127 127 / 0.25);
  }

  .swatch b {
    position: absolute;
    top: 6px;
    left: 8px;
    font-size: 14px;
    font-weight: 600;
  }

  .swatch i {
    position: absolute;
    right: 8px;
    bottom: 8px;
    width: 22px;
    height: 9px;
    border-radius: 999px;
  }

  .tname {
    padding: 0 2px 1px;
    font-size: 11.5px;
    font-weight: 500;
  }

  .nav {
    display: flex;
    flex: none;
    align-items: center;
    gap: 8px;
    padding: 10px 16px 14px;
  }

  .spacer {
    flex: 1;
  }

  .btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    height: 32px;
    padding: 0 14px;
    border: 1px solid transparent;
    border-radius: 8px;
    background: none;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: background 120ms ease, color 120ms ease;
  }

  .btn.big {
    height: 38px;
    padding: 0 20px;
    font-size: 14px;
  }

  .btn.ghost {
    color: var(--muted-fg);
  }

  .btn.ghost:hover {
    background: var(--accent);
    color: var(--fg);
  }

  .btn.primary {
    background: var(--primary);
    color: var(--primary-fg);
  }

  .btn.primary:hover {
    background: color-mix(in srgb, var(--primary) 88%, transparent);
  }

  .btn kbd {
    opacity: 0.7;
  }

  .btn.primary kbd {
    border-color: color-mix(in srgb, var(--primary-fg) 20%, transparent);
    background: color-mix(in srgb, var(--primary-fg) 10%, transparent);
    color: inherit;
  }

  .opt:focus-visible,
  .theme:focus-visible,
  .btn:focus-visible,
  .skip:focus-visible {
    outline: 2px solid var(--ring, var(--primary));
    outline-offset: 2px;
  }
</style>
