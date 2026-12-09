#!/usr/bin/env node
// Downloads rclone into src-tauri/binaries/rclone-<target triple>[.exe], where Tauri
// expects the Proton Drive sidecar (bundle.externalBin in tauri.conf.json).
//
//   node scripts/fetch-rclone.mjs                  # for this machine's Rust target
//   node scripts/fetch-rclone.mjs x86_64-apple-darwin aarch64-apple-darwin
//
// RCLONE_VERSION=v1.xx.y pins a release; by default it takes rclone's current one.
// Needs `unzip` on Linux; macOS and Windows use the built-in `tar`.

import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, "src-tauri", "binaries");

// Rust target triple -> rclone's os-arch.
const PLATFORMS = {
  "x86_64-pc-windows-msvc": "windows-amd64",
  "aarch64-pc-windows-msvc": "windows-arm64",
  "x86_64-apple-darwin": "osx-amd64",
  "aarch64-apple-darwin": "osx-arm64",
  "x86_64-unknown-linux-gnu": "linux-amd64",
  "aarch64-unknown-linux-gnu": "linux-arm64",
};

function hostTriple() {
  const out = execFileSync("rustc", ["-vV"], { encoding: "utf8" });
  return out.match(/^host: (.+)$/m)[1].trim();
}

async function fetchOne(triple) {
  const platform = PLATFORMS[triple];
  if (!platform) throw new Error(`No rclone build known for ${triple}`);
  const windows = triple.includes("windows");
  const dest = join(outDir, `rclone-${triple}${windows ? ".exe" : ""}`);
  if (existsSync(dest) && !process.env.RCLONE_FORCE) {
    console.log(`rclone for ${triple} already at ${dest}`);
    return;
  }
  const version = process.env.RCLONE_VERSION;
  const url = version
    ? `https://downloads.rclone.org/${version}/rclone-${version}-${platform}.zip`
    : `https://downloads.rclone.org/rclone-current-${platform}.zip`;
  console.log(`Downloading ${url}`);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`${url}: HTTP ${resp.status}`);

  const work = mkdtempSync(join(tmpdir(), "rclone-"));
  try {
    const zip = join(work, "rclone.zip");
    writeFileSync(zip, Buffer.from(await resp.arrayBuffer()));
    if (process.platform === "linux") execFileSync("unzip", ["-q", zip, "-d", work]);
    else execFileSync("tar", ["-xf", zip, "-C", work]);
    const folder = readdirSync(work).find((n) => n.startsWith("rclone-") && !n.endsWith(".zip"));
    if (!folder) throw new Error("rclone archive had an unexpected layout");
    mkdirSync(outDir, { recursive: true });
    renameSync(join(work, folder, windows ? "rclone.exe" : "rclone"), dest);
    if (!windows) chmodSync(dest, 0o755);
    console.log(`rclone for ${triple} -> ${dest}`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

const triples = process.argv.slice(2);
for (const triple of triples.length ? triples : [hostTriple()]) {
  await fetchOne(triple);
}
