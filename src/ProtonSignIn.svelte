<script lang="ts">
  // Proton Drive sign-in (beta). The credentials go straight to the backend, which hands
  // them to rclone once to create memeity's Proton remote; memeity itself never logs or
  // stores the password. Used by the setup pane and Settings > Account & Sync.
  import { invoke } from "@tauri-apps/api/core";

  let { onSignedIn, compact = false }: { onSignedIn: (status: unknown) => void; compact?: boolean } = $props();

  let email = $state("");
  let password = $state("");
  let twoFactor = $state("");
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function submit(e: Event) {
    e.preventDefault();
    if (busy) return;
    busy = true;
    error = null;
    try {
      const status = await invoke("proton_sign_in", {
        email,
        password,
        twoFactor: twoFactor.trim() || null,
      });
      onSignedIn(status);
    } catch (err) {
      error = String(err);
    } finally {
      // Don't keep the password (or the one-time code) around in the page.
      password = "";
      twoFactor = "";
      busy = false;
    }
  }
</script>

<form class="proton" class:compact onsubmit={submit}>
  <label>
    <span>Proton email</span>
    <input type="email" autocomplete="username" bind:value={email} required disabled={busy} />
  </label>
  <label>
    <span>Password</span>
    <input type="password" autocomplete="current-password" bind:value={password} required disabled={busy} />
  </label>
  <label>
    <span>2FA code <em>(if you use two-factor)</em></span>
    <input
      type="text"
      inputmode="numeric"
      autocomplete="one-time-code"
      maxlength="8"
      bind:value={twoFactor}
      disabled={busy}
    />
  </label>
  <button class="submit" type="submit" disabled={busy || !email || !password}>
    {busy ? "Signing in…" : "Sign in to Proton Drive"}
  </button>
  {#if error}<p class="err" role="alert">{error}</p>{/if}
  <p class="note">
    Beta: memeity syncs through a bundled copy of rclone. Your password goes to rclone once to sign in; rclone
    keeps its own sign-in session on this device.
  </p>
</form>

<style>
  .proton {
    display: flex;
    flex-direction: column;
    gap: 10px;
    width: 100%;
    max-width: 340px;
    margin: 0 auto;
    text-align: left;
  }

  .proton.compact {
    max-width: none;
    margin: 0;
  }

  label {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    color: var(--muted-fg);
  }

  em {
    font-style: normal;
    opacity: 0.8;
  }

  input {
    height: 32px;
    padding: 0 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--bg);
    color: var(--fg);
    font-size: 13px;
  }

  input:focus {
    outline: none;
    border-color: var(--ring);
  }

  .submit {
    height: 36px;
    margin-top: 4px;
    border: 0;
    border-radius: 6px;
    background: var(--primary);
    color: var(--primary-fg);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }

  .submit:disabled {
    opacity: 0.6;
    cursor: default;
  }

  .err {
    margin: 0;
    color: var(--destructive);
    font-size: 12px;
    user-select: text;
  }

  .note {
    margin: 0;
    font-size: 11px;
    color: var(--muted-fg);
  }
</style>
