// The public demo in a frame of another site, as Hugging Face shows it, in Safari or Firefox.
//
//   node tools/check-demo-frame.mjs safari|firefox DEMO PICTURES
//
// DEMO is the address of tools/prepared_demo.py on localhost. The frame around it comes from 127.0.0.1, which is another
// site for a browser. Safari gives such a frame no cookies, so the demo has to work without any.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join } from "node:path";
import { readTexts, toneWav } from "./page-server.mjs";
import { startBrowser } from "./webdriver.mjs";

const [browser, demo, pictures] = process.argv.slice(2);
const EN = (await readTexts()).en;
const outside = createServer((_, response) => {
  response.setHeader("Content-Type", "text/html");
  response.end(`<!DOCTYPE html><body style="margin:0"><iframe src="${demo}" allow="microphone" style="border:0;width:100%;height:700px"></iframe>`);
});
await new Promise((done) => outside.listen(8124, "127.0.0.1", done));

for (const path of ["", "style.css", "app.js", "gradio.js", "api/settings", "config"]) {
  const response = await fetch(demo + path);
  assert.deepEqual([response.status, response.headers.get("set-cookie")], [200, null], path);
}

const { ask, close } = await startBrowser(browser);
try {
  await ask("POST", "/url", { url: "http://127.0.0.1:8124/" });
  await ask("POST", "/frame", { id: await ask("POST", "/element", { using: "css selector", value: "iframe" }) });
  const { value, error } = await ask("POST", "/execute/async", { args: [toneWav(2).toString("base64")], script: `
    const [content, done] = arguments, $ = (id) => document.getElementById(id);
    const until = async (what, name) => { for (let i = 0; i < 400; i++) { if (what()) return; await new Promise((next) => setTimeout(next, 50)); }
      throw new Error("Timeout: " + name + "; status: " + $("status")?.textContent + "; state: " + $("app")?.dataset.state); };
    (async () => {
      await until(() => $("app")?.dataset.state === "ready", "start");
      window.confirm = () => true;
      $("page-language").value = "en"; $("page-language").onchange({ target: $("page-language") });
      const all = new DataTransfer();
      all.items.add(new File([Uint8Array.from(atob(content), (c) => c.charCodeAt(0))], "tone.wav"));
      $("file").files = all.files; $("file").dispatchEvent(new Event("change", { bubbles: true }));
      await until(() => $("text").value, "answer");
      await until(() => $("app").dataset.state === "ready", "end");
      return { framed: window.top !== window, site: location.hostname, text: $("text").value, status: $("status").textContent,
        style: getComputedStyle(document.body).backgroundColor, cookies: document.cookie };
    })().then((value) => done({ value }), (error) => done({ error: String(error) }));` });
  await ask("POST", "/frame", { id: null }); // Firefox takes no picture from inside a foreign frame
  writeFileSync(join(pictures, `${browser}-frame.png`), Buffer.from(await ask("GET", "/screenshot"), "base64"));
  assert.equal(error, undefined);
  assert.deepEqual(value, { framed: true, site: "localhost", text: "Evet.", status: EN.done, style: "rgb(9, 12, 21)", cookies: "" });
  console.log("PASS");
} finally {
  await close();
  outside.closeAllConnections();
  outside.close();
}
