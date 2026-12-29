// What only the public demo can get wrong: privacy in the browser, closed addresses, and an interrupted request.
//
//   node tools/check-demo.mjs CHROME ADDRESS RECORDING.wav LANGUAGE
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { startChrome } from "./chrome.mjs";
import { readTexts } from "./page-server.mjs";

const [chromePath, address, recording, language] = process.argv.slice(2);
const EN = (await readTexts()).en;
const chrome = await startChrome(chromePath, []);
try {
  const { evaluate } = await chrome.open(address);
  const until = (what) => evaluate(`(async () => {
    const end = Date.now() + 180_000;
    while (Date.now() < end) { if (${what}) return; await new Promise((done) => setTimeout(done, 50)); }
    throw new Error("Timeout: " + ${JSON.stringify(what)} + "; status: " + document.querySelector("#status").textContent); })()`);
  const state = (name) => until(`document.querySelector("#app").dataset.state === "${name}"`);
  const status = () => evaluate(`document.querySelector("#status").textContent`);
  const text = () => evaluate(`document.querySelector("#text").value`);
  const openFile = () => evaluate(`{ const all = new DataTransfer();
    all.items.add(new File([Uint8Array.from(atob("${readFileSync(recording).toString("base64")}"), (c) => c.charCodeAt(0))], "speech.wav"));
    const input = document.querySelector("#file"); input.files = all.files; input.dispatchEvent(new Event("change")); }`);

  await state("ready");
  await evaluate(`{ window.asked = []; window.confirm = (question) => { window.asked.push(question); return true; };
    const menu = document.querySelector("#page-language"); menu.value = "en"; menu.onchange({ target: menu });
    document.querySelector("[data-language=${language}]").click(); }`);

  // The privacy page and the others exist, and belong to the code that runs.
  const documents = await evaluate(`[...document.querySelectorAll("a[href*='/blob/']")].map(({ href }) => href)`);
  assert.ok(documents.some((link) => /\/blob\/[0-9a-f]{40}\/docs\/privacy\.md$/.test(link)), String(documents));
  for (const link of documents) assert.equal((await fetch(link)).status, 200, link);

  // The visitor is told where the voice goes, and can stop waiting. The recording is kept for another attempt.
  await openFile();
  await state("waiting");
  assert.deepEqual(await evaluate(`window.asked`), [EN.consent_demo]);
  await evaluate(`document.querySelector("#record").click()`);
  await state("ready");
  assert.deepEqual([await status(), await text()], [EN.stopped_waiting, ""]);
  await evaluate(`document.querySelector("#again").click()`);
  await state("waiting");
  await state("ready");
  assert.equal(await status(), EN.done);
  assert.ok((await text()).length > 20);

  // Gradio can keep a history of recordings and texts in the browser. Here, nothing stays.
  const kept = await evaluate(`(async () => ({ local: Object.keys(localStorage), session: Object.keys(sessionStorage), cookies: document.cookie,
    databases: (await indexedDB.databases()).map(({ name }) => name) }))()`);
  assert.deepEqual(kept, { local: ["page-language"], session: [], cookies: "", databases: [] });
  const hosts = await evaluate(`[...new Set(performance.getEntriesByType("resource").map(({ name }) => new URL(name).origin))].filter((name) => name !== "null")`);
  assert.deepEqual(hosts, [new URL(address).origin]);

  for (const [method, path] of [["POST", "gradio_api/upload"], ["GET", "gradio_api/runs"], ["GET", "monitoring"], ["GET", "docs"]]) {
    assert.equal((await fetch(address + path, { method })).status, 404, path);
  }
  const { run_history: history } = await (await fetch(`${address}config`)).json();
  assert.equal(history, false);
  console.log("PASS");
} finally {
  await chrome.close();
}
