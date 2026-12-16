// Augment the wasm-pack-generated pkg/ with the WASI tool runner so the npm
// package ships both the browser library and the wbtools_oss tools, plus the
// licenses and the third-party notices (target/THIRD-PARTY-NOTICES.txt, from
// scripts/third_party_notices.py).
import { copyFileSync, readFileSync, writeFileSync } from "node:fs";
const PKG = "crates/whitebox-wasm/pkg";
copyFileSync("target/wasm32-wasip1/release/whitebox.wasm", `${PKG}/whitebox-cli.wasm`);
copyFileSync("crates/whitebox-wasm/tools.mjs", `${PKG}/tools.mjs`);
copyFileSync("crates/whitebox-wasm/tools.d.ts", `${PKG}/tools.d.ts`);
copyFileSync("LICENSE-MIT", `${PKG}/LICENSE-MIT`);
copyFileSync("LICENSE-APACHE", `${PKG}/LICENSE-APACHE`);
copyFileSync("target/THIRD-PARTY-NOTICES.txt", `${PKG}/THIRD-PARTY-NOTICES.txt`);
const p = JSON.parse(readFileSync(`${PKG}/package.json`, "utf8"));
// wasm-pack copies Cargo's bare https repository URL; normalize it to the
// git+https form so `npm publish` no longer auto-corrects package.json.
if (p.repository?.url && !p.repository.url.startsWith("git+")) {
  p.repository.url = `git+${p.repository.url.replace(/\/$/, "").replace(/(\.git)?$/, ".git")}`;
}
p.dependencies = { ...(p.dependencies || {}), "@bjorn3/browser_wasi_shim": "^0.4.2" };
const extra = [
  "whitebox-cli.wasm", "tools.mjs", "tools.d.ts",
  "LICENSE-MIT", "LICENSE-APACHE", "THIRD-PARTY-NOTICES.txt",
];
p.files = [...new Set([...(p.files || []), ...extra])];
p.exports = {
  ".": { types: "./whitebox_wasm.d.ts", default: "./whitebox_wasm.js" },
  "./tools": { types: "./tools.d.ts", default: "./tools.mjs" },
};
writeFileSync(`${PKG}/package.json`, JSON.stringify(p, null, 2) + "\n");
console.log("finalized pkg: + whitebox-cli.wasm, tools.mjs, licenses + notices, browser_wasi_shim dep, ./tools export");
