// Uses the product like a person: opens the page in a real Chrome, presses the button, speaks and reads the text.
//
//   node tools/check-app.mjs CHROME RECORDING.wav [ADDRESS LANGUAGE [EXPECTED]] [--picture FILE.png]
//
// Chrome's fake microphone plays the recording. ADDRESS is a running `polyglotspeech serve`. Without it, this script
// serves the page with prepared answers, which needs no model. EXPECTED is a regular expression for the text.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { resolve } from "node:path";
import { startChrome } from "./chrome.mjs";

const args = process.argv.slice(2);
const at = args.indexOf("--picture");
const picture = at < 0 ? undefined : args.splice(at, 2)[1];
const [chromePath, recording, givenAddress, language = "tr", expected = "."] = args;
const wav = readFileSync(recording);
const seconds = (wav.length - 44) / wav.readUInt32LE(28);

const ANSWER = { text: "Evet.", speech_found: true, warnings: [], uncertain: false, audio_seconds: 2, processing_seconds: 0.4 };
const prepared = [
  { ...ANSWER, warnings: ["short_speech"], uncertain: true },
  { ...ANSWER, text: "", speech_found: false },
  { error: "The server is busy. Please try again." },
];
const received = [];
const web = new URL("../src/polyglotspeech/web/", import.meta.url);
const TYPES = { html: "text/html", js: "text/javascript", css: "text/css" };
const server = createServer(async (request, response) => {
  const path = new URL(request.url, "http://localhost").pathname;
  if (path === "/api/languages") { response.end(JSON.stringify([{ code: "pl", name: "Polish" }, { code: "tr", name: "Turkish" }])); return; }
  if (path === "/api/transcribe") {
    const parts = [];
    for await (const part of request) parts.push(part);
    received.push({ url: request.url, type: request.headers["content-type"], body: Buffer.concat(parts) });
    response.end(JSON.stringify(prepared[received.length - 1]));
    return;
  }
  const name = path === "/" ? "index.html" : path.slice(1);
  response.setHeader("Content-Type", `${TYPES[name.split(".").pop()]}; charset=utf-8`);
  response.end(readFileSync(new URL(name, web)));
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const address = givenAddress ?? `http://localhost:${server.address().port}/`;

const chrome = await startChrome(chromePath, ["--use-fake-device-for-media-stream", "--auto-accept-camera-and-microphone-capture",
  `--use-file-for-fake-audio-capture=${resolve(recording)}%noloop`, "--autoplay-policy=no-user-gesture-required"]);
try {
  const page = await chrome.open(address);
  const until = (what, ms = 10_000) => page.evaluate(`(async () => {
    const end = Date.now() + ${ms};
    while (Date.now() < end) { if (${what}) return; await new Promise((done) => setTimeout(done, 50)); }
    throw new Error("Timeout: " + ${JSON.stringify(what)} + "; status: " + document.querySelector("#status")?.textContent); })()`);
  const speak = async (time) => {
    await until(`document.querySelector("#record")?.disabled === false`);
    await page.evaluate(`document.querySelector("#language").value = ${JSON.stringify(language)}; document.querySelector("#record").click()`);
    await until(`document.querySelector("#record").textContent === "Stop"`);
    await new Promise((done) => setTimeout(done, time * 1000));
    await page.evaluate(`document.querySelector("#record").click()`);
    await until(`!document.querySelector("#record").disabled`, 180_000);
    return page.evaluate(`({ status: document.querySelector("#status").textContent, shown: !document.querySelector("#result").hidden,
      text: document.querySelector("#text").value, player: document.querySelector("#playback").src.startsWith("blob:"),
      warnings: [...document.querySelectorAll("#warnings li")].map((item) => item.textContent), time: document.querySelector("#time").textContent })`);
  };
  const first = await speak(givenAddress ? seconds + 1 : 1);
  console.log(JSON.stringify(first));
  assert.ok(first.shown && first.player, first.status);
  if (picture) writeFileSync(picture, await page.picture());
  if (givenAddress) {
    assert.match(first.text, new RegExp(expected));
  } else {
    assert.equal(first.text, "Evet.");
    assert.equal(first.warnings.length, 2);
    const { url, type, body } = received[0];
    assert.equal(url, "/api/transcribe?language=tr");
    assert.equal(type, "audio/wav");
    assert.equal(body.toString("latin1", 0, 4), "RIFF");
    assert.equal(body.readUInt32LE(40), body.length - 44);
    const length = (body.length - 44) / body.readUInt32LE(28);
    assert.ok(length > 1.2 && length < 3, `${length} s were sent`); // one second and what was said while stopping
    assert.ok(body.subarray(44).some((value) => value !== 0), "the recording is silent");
    const silent = await speak(0.3);
    assert.ok(!silent.shown && silent.text === "" && silent.status.startsWith("No speech was heard"), silent.status);
    const busy = await speak(0.3);
    assert.ok(!busy.shown && busy.status.startsWith("The server is busy"), busy.status);
  }
  console.log("PASS");
} finally {
  await chrome.close();
  server.close();
}
