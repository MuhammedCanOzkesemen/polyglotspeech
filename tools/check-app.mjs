// Uses the product like a person: opens the page in a real Chrome, presses the button, speaks and reads the text.
//
//   node tools/check-app.mjs CHROME RECORDING.wav [ADDRESS LANGUAGE [EXPECTED]] [--picture FILE.png]
//
// Chrome's fake microphone plays the recording. ADDRESS is a running `polyglotspeech serve`. Without it, this script
// serves the page with prepared answers, which needs no model. EXPECTED is a regular expression for the text.
// --picture also writes the page on a phone and in the dark, as FILE-phone.png and FILE-dark.png.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startChrome } from "./chrome.mjs";

const args = process.argv.slice(2);
const at = args.indexOf("--picture");
const picture = at < 0 ? undefined : args.splice(at, 2)[1];
const [chromePath, recording, givenAddress, language = "tr", expected = "."] = args;
const wav = readFileSync(recording);
const seconds = (wav.length - 44) / wav.readUInt32LE(28);
const web = new URL("../src/polyglotspeech/web/", import.meta.url);
const file = (name) => readFileSync(new URL(name, web));
const { TEXTS } = await import(`data:text/javascript;base64,${file("texts.js").toString("base64")}`);
const EN = TEXTS.en;

// ---- What needs no browser

const holes = (text) => (text.match(/\{\w+\}/g) ?? []).sort().join();
for (const [code, words] of Object.entries(TEXTS)) {
  assert.deepEqual(Object.keys(words), Object.keys(EN), `${code} has other texts than English`);
  for (const [key, text] of Object.entries(words)) {
    assert.ok(text.trim(), `${code}.${key} is empty`);
    assert.equal(holes(text), holes(EN[key]), `${code}.${key} has other values than English`);
  }
}
const light = (colour) => colour.replace(/^#(.)(.)(.)$/, "#$1$1$2$2$3$3").match(/[0-9a-f]{2}/gi).map((part) => parseInt(part, 16) / 255)
  .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4))
  .reduce((sum, value, i) => sum + value * [0.2126, 0.7152, 0.0722][i], 0);
const [day, night] = file("style.css").toString().match(/:root \{[^}]*\}/g).map((rule) =>
  Object.fromEntries([...rule.matchAll(/--([\w-]+): (#[0-9a-f]+)/gi)].map(([, name, colour]) => [name, colour])));
const PAIRS = [["ink", "paper", 4.5], ["ink", "sheet", 4.5], ["soft", "paper", 4.5], ["soft", "sheet", 4.5], ["stop", "sheet", 4.5],
  ["on-accent", "accent", 4.5], ["on-stop", "stop", 4.5], ["note", "note-paper", 4.5], ["edge", "sheet", 3], ["edge", "paper", 3]];
for (const colours of [day, night]) {
  for (const [front, back, least] of PAIRS) {
    const [more, less] = [light(colours[front]), light(colours[back])].sort((a, b) => b - a);
    const contrast = (more + 0.05) / (less + 0.05);
    assert.ok(contrast >= least, `${front} on ${back}: contrast ${contrast.toFixed(2)}`);
  }
}

// ---- A server with prepared answers. The first part of the address chooses the longest recording

const ANSWER = { text: "Evet.", speech_found: true, warnings: [], uncertain: false, model: "a model", audio_seconds: 2,
  speech_seconds: 0.8, stage_seconds: { read: 0.01, detect_speech: 0.02, transcribe: 0.4, check: 0.001 } };
const NEVER = Symbol("no answer");
const prepared = {
  59: [{ ...ANSWER, warnings: ["short_speech"], uncertain: true }, { ...ANSWER, text: "", speech_found: false },
    { error: "The server is busy.", code: "busy" }, { ...ANSWER, text: "Włącz światło." }, NEVER, { ...ANSWER, text: "Trzeci." }],
  21: [ANSWER],
  58: [ANSWER, ANSWER, ANSWER],
};
// The third attempt fails, and nobody may notice it.
const LIVE = { languages: ["pl"], every_seconds: 0.5, until_seconds: 4 };
const liveAnswers = [{ text: "" }, { text: "Dzień" }, { error: "The server is busy.", code: "busy" }, { text: "Dzień dobry <b>" }];
const liveReceived = []; // { size, before }: before = other attempts that had no answer yet
let liveOpen = 0;
const received = [];
const TYPES = { html: "text/html", js: "text/javascript", css: "text/css" };
const server = createServer(async (request, response) => {
  const [, longest, path] = /^\/(\d+)(\/.*)$/.exec(new URL(request.url, "http://localhost").pathname);
  if (path === "/api/settings") { response.end(JSON.stringify({ languages: ["pl", "tr"], max_seconds: Number(longest), live: longest === "58" ? LIVE : null })); return; }
  if (path === "/api/transcribe") {
    const parts = [];
    for await (const part of request) parts.push(part);
    received.push({ url: request.url, type: request.headers["content-type"], body: Buffer.concat(parts) });
    const answer = prepared[longest].shift();
    if (answer !== NEVER) response.end(JSON.stringify(answer));
    return;
  }
  if (path === "/api/live") {
    const parts = [], before = liveOpen++;
    for await (const part of request) parts.push(part);
    liveReceived.push({ url: request.url, before, seconds: (Buffer.concat(parts).length - 44) / Buffer.concat(parts).readUInt32LE(28) });
    await new Promise((done) => setTimeout(done, 700)); // slower than the interval
    liveOpen--;
    response.end(JSON.stringify(liveAnswers.length > 1 ? liveAnswers.shift() : liveAnswers[0]));
    return;
  }
  const name = path === "/" ? "index.html" : path.slice(1);
  response.setHeader("Content-Type", `${TYPES[name.split(".").pop()]}; charset=utf-8`);
  response.end(file(name));
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const own = (longest) => `http://localhost:${server.address().port}/${longest}/`;

// ---- The browser

const downloads = mkdtempSync(join(tmpdir(), "polyglotspeech-downloads-"));
const chrome = await startChrome(chromePath, ["--use-fake-device-for-media-stream", "--auto-accept-camera-and-microphone-capture",
  `--use-file-for-fake-audio-capture=${resolve(recording)}%noloop`, "--autoplay-policy=no-user-gesture-required"]);

async function open(address) {
  const { evaluate, picture: photo, command } = await chrome.open(address);
  const until = (what, ms = 10_000) => evaluate(`(async () => {
    const end = Date.now() + ${ms};
    while (Date.now() < end) { if (${what}) return; await new Promise((done) => setTimeout(done, 50)); }
    throw new Error("Timeout: " + ${JSON.stringify(what)} + "; status: " + document.querySelector("#status")?.textContent); })()`);
  const state = (name, ms) => until(`document.querySelector("#app")?.dataset.state === "${name}"`, ms);
  const click = (id) => evaluate(`document.querySelector("#${id}").click()`);
  const pageLanguage = (code) => evaluate(`{ const menu = document.querySelector("#page-language"); menu.value = "${code}"; menu.onchange({ target: menu }); }`);
  const look = () => evaluate(`({ status: document.querySelector("#status").textContent, shown: !document.querySelector("#result").hidden,
    text: document.querySelector("#text").value, player: document.querySelector("#playback").src.startsWith("blob:"),
    again: !document.querySelector("#again").hidden, how: document.querySelector("#how").textContent,
    warnings: [...document.querySelectorAll("#warnings li")].map((item) => item.textContent),
    earlier: [...document.querySelectorAll("#texts span")].map((item) => item.textContent) })`);
  const record = async () => { await state("ready"); await click("record"); await state("recording"); };
  const speak = async (time) => {
    await record();
    await new Promise((done) => setTimeout(done, time * 1000));
    await click("record");
    await state("ready", 180_000);
    return look();
  };
  const size = (width, height) => command("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  const dark = (yes) => command("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: yes ? "dark" : "light" }] });
  const front = () => command("Page.bringToFront");
  await state("ready");
  await pageLanguage("en");
  return { front, evaluate, photo, until, state, click, pageLanguage, look, record, speak, size, dark };
}

async function takePictures(page) {
  const save = async (suffix) => page.evaluate(`scrollTo(0, 0)`).then(async () => writeFileSync(picture.replace(/(\.png)?$/, `${suffix}.png`), await page.photo()));
  await page.dark(false);
  await page.front();
  await page.until(`document.querySelector("#playback").duration > 0`);
  await page.size(1280, 1000); await save("");
  await page.size(375, 812); await save("-phone");
  await page.dark(true);
  await page.size(1280, 1000); await save("-dark");
  await page.dark(false);
}

/** The whole path, with everything that must not be lost. */
async function wholePath() {
  const page = await open(own(59));
  for (const code of Object.keys(TEXTS)) {
    await page.pageLanguage(code);
    const found = await page.evaluate(`({ lang: document.documentElement.lang, start: document.querySelector("#record").textContent,
      speech: [...document.querySelectorAll("#language span")].map((item) => item.textContent) })`);
    assert.deepEqual(found, { lang: code, start: TEXTS[code].start, speech: [TEXTS[code].speech_pl, TEXTS[code].speech_tr] });
  }
  await page.pageLanguage("en");
  await page.evaluate(`document.querySelector("#language input[value=tr]").click()`);

  await page.evaluate(`{
    const media = navigator.mediaDevices, ask = media.getUserMedia.bind(media);
    media.getUserMedia = async (wishes) => {
      window.microphoneFrom = performance.now();
      const stream = await ask(wishes), [track] = stream.getTracks(), stop = track.stop.bind(track);
      track.stop = () => { window.microphoneTo = performance.now(); stop(); };
      return stream;
    };
  }`);
  const first = await page.speak(1);
  assert.ok(first.shown && first.player, first.status);
  await page.front(); // Chrome reads no sound for a page in the background
  await page.until(`document.querySelector("#playback").duration > 1`);
  assert.equal(first.text, "Evet.");
  assert.equal(first.status, EN.done);
  assert.deepEqual(first.warnings, [EN.warning_short_speech, EN.uncertain]);
  assert.match(first.how, /a model.*0\.8 s of 2\.0 s.*0\.40 s/);
  const { url, type, body } = received.find((request) => request.url.startsWith("/59/"));
  assert.equal(url, "/59/api/transcribe?language=tr");
  assert.equal(type, "audio/wav");
  assert.equal(body.toString("latin1", 0, 4), "RIFF");
  assert.equal(body.readUInt32LE(40), body.length - 44);
  const length = (body.length - 44) / body.readUInt32LE(28);
  const listened = await page.evaluate(`(microphoneTo - microphoneFrom) / 1000`); // a busy machine keeps the microphone open longer
  assert.ok(length > 1.2 && length < listened + 0.1, `${length} s were sent, the microphone was open for ${listened} s`); // nothing is doubled
  assert.ok(body.subarray(44).some((value) => value !== 0), "the recording is silent");

  // A corrected text survives a silent recording, a busy server and a new text.
  await page.evaluate(`{ const text = document.querySelector("#text"); text.value = "Evet, geldim."; text.dispatchEvent(new Event("input")); }`);
  const silent = await page.speak(0.3);
  assert.deepEqual([silent.status, silent.text, silent.again], [EN.no_speech, "Evet, geldim.", false]);
  const busy = await page.speak(0.3);
  assert.deepEqual([busy.status, busy.text, busy.again], [EN.error_busy, "Evet, geldim.", true]);
  await page.click("again");
  await page.until(`document.querySelector("#text").value === "Włącz światło."`);
  assert.deepEqual((await page.look()).earlier, ["Evet, geldim."]);
  assert.equal(received.filter((request) => request.url.startsWith("/59/")).at(-1).body.length, received.filter((request) => request.url.startsWith("/59/")).at(-2).body.length);
  await page.evaluate(`document.querySelector("#texts button").click()`);
  const opened = await page.look();
  assert.deepEqual([opened.text, opened.earlier, opened.player], ["Evet, geldim.", ["Włącz światło."], true]);

  await chrome.command("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads });
  await page.click("download");
  let saved;
  for (let i = 0; i < 100 && !saved; i++) {
    await new Promise((done) => setTimeout(done, 50));
    saved = readdirSync(downloads).find((name) => /^polyglotspeech-[\d-]+\.txt$/.test(name));
  }
  assert.equal(readFileSync(join(downloads, saved), "utf8"), "Evet, geldim.\n");

  // Nobody has to wait for a server that does not answer.
  await page.record();
  await page.click("record");
  await page.state("waiting");
  await page.click("cancel");
  await page.state("ready", 1000);
  const stopped = await page.look();
  assert.deepEqual([stopped.status, stopped.again, stopped.text], [EN.stopped_waiting, true, "Evet, geldim."]);
  await page.click("again");
  await page.until(`document.querySelector("#text").value === "Trzeci."`);
  assert.equal((await page.look()).earlier.length, 2);

  // No language is too long for a small screen, with everything visible.
  for (const [width, height] of [[320, 700], [375, 812], [1280, 900]]) {
    await page.size(width, height);
    for (const code of Object.keys(TEXTS)) {
      await page.pageLanguage(code);
      const wide = await page.evaluate(`document.documentElement.scrollWidth`);
      assert.ok(wide <= width, `${code} needs ${wide} of ${width} pixels`);
    }
  }
  await page.pageLanguage("pl");
  if (picture) await takePictures(page);
  await page.pageLanguage("en");

  await page.click("delete");
  assert.equal((await page.look()).earlier.length, 2); // it asks first
  await page.click("delete");
  const deleted = await page.look();
  assert.deepEqual([deleted.earlier, deleted.text], [[], "Trzeci."]);
}

/** The recording ends at the limit, with a warning before and a message after it. */
async function limit() {
  const page = await open(own(21));
  await page.record();
  await page.until(`document.querySelector("#status").textContent === ${JSON.stringify(EN.seconds_left.replace("{seconds}", 10))}`, 15_000);
  assert.match(await page.evaluate(`document.querySelector("#clock").textContent`), /^0:1\d \/ 0:21$/);
  await page.state("ready", 20_000);
  assert.equal((await page.look()).status, EN.done_limit.replace("{seconds}", 21));
}

/** Text while somebody speaks: only in its language, one attempt at a time, and never instead of the final text. */
async function liveText() {
  const page = await open(own(58));
  const seen = () => page.evaluate(`({ shown: !document.querySelector("#live").hidden, text: document.querySelector("#live-text").textContent,
    note: document.querySelector("#live-note").textContent, lang: document.querySelector("#live-text").lang })`);
  await page.record();
  await page.until(`document.querySelector("#live-text").textContent === "Dzień"`);
  assert.deepEqual(await seen(), { shown: true, text: "Dzień", note: EN.live, lang: "pl" });
  await page.until(`document.querySelector("#live-text").textContent === "Dzień dobry <b>"`);
  await page.until(`document.querySelector("#live-note").textContent === ${JSON.stringify(EN.live_ended)}`);
  const attempts = liveReceived.length;
  assert.ok(liveReceived.every(({ before }) => before === 0), "two attempts at the same time");
  assert.ok(liveReceived.every(({ url }) => url === "/58/api/live?language=pl"));
  liveReceived.forEach(({ seconds }, i) => assert.ok(seconds - (liveReceived[i - 1]?.seconds ?? 0) >= LIVE.every_seconds - 0.01, "too little new sound"));
  assert.ok(liveReceived.at(-1).seconds <= LIVE.until_seconds + 0.2, "too much sound");
  await new Promise((done) => setTimeout(done, 700));
  await page.click("record");
  await page.state("ready");
  assert.equal(liveReceived.length, attempts, "an attempt after the end");
  assert.equal((await seen()).shown, false);
  assert.equal((await page.look()).text, "Evet.");

  // The end does not wait for an attempt that is still running.
  await page.record();
  await page.until(`document.querySelector("#clock").textContent.startsWith("0:01")`);
  await page.click("record");
  await page.state("ready");
  assert.equal((await seen()).shown, false);

  const before = liveReceived.length;
  await page.evaluate(`document.querySelector("#language input[value=tr]").click()`);
  await page.speak(1);
  assert.equal(liveReceived.length, before, "live text in a language without it");
}

/** Microphones that are forbidden, missing, or silent. */
async function microphones() {
  const page = await open(own(59));
  for (const [name, key] of [["NotAllowedError", "not_allowed"], ["NotFoundError", "no_microphone"], ["NotReadableError", "microphone_failed"]]) {
    await page.evaluate(`navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("no", "${name}"); }`);
    await page.click("record");
    await page.until(`document.querySelector("#status").textContent === ${JSON.stringify(EN[key])}`);
    await page.state("ready");
  }
  await page.evaluate(`navigator.mediaDevices.getUserMedia = async () => new AudioContext().createMediaStreamDestination().stream`);
  await page.record();
  await page.until(`document.querySelector("#status").textContent === ${JSON.stringify(EN.quiet)}`);
}

try {
  if (givenAddress) {
    const page = await open(givenAddress);
    await page.evaluate(`document.querySelector("#language input[value=${language}]").click()`);
    await page.evaluate(`{ window.liveTexts = []; new MutationObserver(() => liveTexts.push(document.querySelector("#live-text").textContent))
      .observe(document.querySelector("#live-text"), { childList: true }); }`);
    const first = await page.speak(seconds + 1);
    const { live } = await page.evaluate(`fetch("api/settings").then((answer) => answer.json())`);
    const liveTexts = await page.evaluate(`liveTexts`);
    console.log(JSON.stringify({ liveTexts }));
    assert.equal(liveTexts.length > 0, Boolean(live?.languages.includes(language)), "live text");
    console.log(JSON.stringify(first));
    assert.ok(first.shown && first.player, first.status);
    if (picture) await takePictures(page);
    assert.match(first.text, new RegExp(expected));
  } else {
    await Promise.all([wholePath(), limit(), microphones(), liveText()]);
  }
  console.log("PASS");
} finally {
  await chrome.close();
  server.closeAllConnections();
  server.close();
  rmSync(downloads, { recursive: true, force: true });
}
