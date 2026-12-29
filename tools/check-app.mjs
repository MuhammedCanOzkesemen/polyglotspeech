// Uses the product like a person: opens the page in a real Chrome, presses the button, speaks and reads the text.
//
//   node tools/check-app.mjs CHROME RECORDING.wav [ADDRESS LANGUAGE [EXPECTED]] [--picture FILE.png] [--files FOLDER]
//
// Chrome's fake microphone plays the recording. ADDRESS is a running `polyglotspeech serve`. Without it, this script
// serves the page with prepared answers, which needs no model. The text has to contain EXPECTED.
// --picture also writes the page on a phone and in the light theme, as FILE-phone.png and FILE-light.png.
// --files opens every file of the folder on the page as well: the same speech as WAV, MP3 and M4A.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startChrome } from "./chrome.mjs";
import { ANSWER, NEVER, readTexts, readWeb, servePage, toneWav } from "./page-server.mjs";

const args = process.argv.slice(2);
const option = (name) => { const at = args.indexOf(name); return at < 0 ? undefined : args.splice(at, 2)[1]; };
const picture = option("--picture"), folder = option("--files");
const [chromePath, recording, givenAddress, language = "tr", expected = ""] = args;
const wav = readFileSync(recording);
const seconds = (wav.length - 44) / wav.readUInt32LE(28);
const TEXTS = await readTexts(), EN = TEXTS.en;

// ---- What needs no browser

const holes = (text) => (text.match(/\{\w+\}/g) ?? []).sort().join();
for (const [code, words] of Object.entries(TEXTS)) {
  assert.deepEqual(Object.keys(words), Object.keys(EN), `${code} has other texts than English`);
  for (const [key, text] of Object.entries(words)) {
    assert.ok(text.trim(), `${code}.${key} is empty`);
    assert.equal(holes(text), holes(EN[key]), `${code}.${key} has other values than English`);
  }
}
const light = (colour) => colour.match(/[0-9a-f]{2}/gi).map((part) => parseInt(part, 16) / 255)
  .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4))
  .reduce((sum, value, i) => sum + value * [0.2126, 0.7152, 0.0722][i], 0);
const themes = readWeb("style.css").toString().match(/^html(\.light)? \{[^}]*--bg[^}]*\}/gm).map((rule) =>
  Object.fromEntries([...rule.matchAll(/--([\w-]+): (#[0-9a-f]{6})\b/gi)].map(([, name, colour]) => [name, colour])));
assert.equal(themes.length, 2);
const WHITE = "#ffffff", CHOSEN = "#315dca", STOP = "#d3374b"; // the same in both themes
const pairs = (theme) => [["ink", "bg"], ["ink", "panel"], ["muted", "bg"], ["muted", "panel"], ["accent", "bg"], ["accent", "panel"], ["inv", "button"]]
  .map((names) => names.map((name) => theme[name])).concat([[WHITE, CHOSEN], [WHITE, STOP]]);
for (const [front, back] of themes.flatMap(pairs)) {
  const [more, less] = [light(front), light(back)].sort((a, b) => b - a);
  const contrast = (more + 0.05) / (less + 0.05);
  assert.ok(contrast >= 4.5, `${front} on ${back}: contrast ${contrast.toFixed(2)}`);
}

// ---- A server with prepared answers. The first part of the address chooses them and the longest recording

const { server, received, address: own } = await servePage({
  59: [{ ...ANSWER, warnings: ["short_speech"], uncertain: true }, { ...ANSWER, text: "", speech_found: false },
    { error: "The server is busy.", code: "busy" }, { ...ANSWER, text: "Włącz światło." }, NEVER, { ...ANSWER, text: "Trzeci." }],
  21: [ANSWER],
  58: [ANSWER, ANSWER, { error: "The recording is damaged", code: "unusable" }],
});
const sent = (longest) => received.filter(({ url }) => url.startsWith(`/${longest}/`));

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
  const speakIn = (code) => evaluate(`document.querySelector("[data-language=${code}]").click()`);
  const pageLanguage = (code) => evaluate(`{ const menu = document.querySelector("#page-language"); menu.value = "${code}"; menu.onchange({ target: menu }); }`);
  const status = (text, ms) => until(`document.querySelector("#status").textContent === ${JSON.stringify(text)}`, ms);
  const look = () => evaluate(`({ status: document.querySelector("#status").textContent, text: document.querySelector("#text").value,
    player: !document.querySelector("#playback").hidden && document.querySelector("#audio").src.startsWith("blob:"),
    again: !document.querySelector("#again").hidden, model: document.querySelector("#model").textContent,
    facts: document.querySelector("#stats").innerText, warnings: document.querySelector("#warnings").textContent.split("\\n").filter(Boolean),
    entries: document.querySelectorAll("#history option").length, asked: window.asked.length })`);
  /** The questions of the browser would stop this script, so the page gets the answer at once. */
  const answer = (yes) => evaluate(`window.asked ??= []; window.confirm = (question) => { window.asked.push(question); return ${yes}; }; true`);
  const record = async () => { await state("ready"); await click("record"); await state("recording"); };
  const speak = async (time) => {
    await record();
    await new Promise((done) => setTimeout(done, time * 1000));
    await click("record");
    await state("ready", 180_000);
    return look();
  };
  /** Chooses files, as [name, content] pairs. */
  const choose = async (...files) => {
    await state("ready");
    await evaluate(`{ const all = new DataTransfer();
      for (const [name, content] of ${JSON.stringify(files.map(([name, content]) => [name, content.toString("base64")]))})
        all.items.add(new File([Uint8Array.from(atob(content), (c) => c.charCodeAt(0))], name));
      const input = document.querySelector("#file"); input.files = all.files; input.dispatchEvent(new Event("change")); }`);
    await state("ready", 180_000);
    return look();
  };
  const size = (width, height) => command("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  const front = () => command("Page.bringToFront");
  const lessMotion = (yes) => command("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: yes ? "reduce" : "no-preference" }] });
  await lessMotion(false); // some test machines ask for it
  await state("ready");
  await pageLanguage("en");
  await answer(true);
  return { front, lessMotion, evaluate, photo, until, state, status, click, speakIn, pageLanguage, look, answer, record, speak, choose, size };
}

async function takePictures(page) {
  const save = async (suffix) => {
    await page.evaluate(`scrollTo(0, 0); new Promise((done) => setTimeout(done, 500))`); // the wave rests while the page moves
    writeFileSync(picture.replace(/(\.png)?$/, `${suffix}.png`), await page.photo());
  };
  await page.front();
  await page.evaluate(`document.activeElement.blur()`);
  await page.until(`document.querySelector("#audio").duration > 0`);
  await page.size(1280, 900); await save("");
  await page.click("theme"); await save("-light"); await page.click("theme");
  await page.size(390, 844); await save("-phone");
}

/** The whole path, with everything that must not be lost. */
async function wholePath() {
  const page = await open(own(59));
  for (const code of Object.keys(TEXTS)) {
    await page.pageLanguage(code);
    const found = await page.evaluate(`({ lang: document.documentElement.lang, record: document.querySelector("#record").textContent,
      speech: [...document.querySelectorAll("[data-language]")].map((item) => item.textContent),
      empty: [...document.querySelectorAll("button, a, select, h1, h2, h3, summary")].filter((item) => !(item.textContent.trim() || item.ariaLabel)).map((item) => item.id) })`);
    const words = TEXTS[code];
    assert.deepEqual(found, { lang: code, record: words.record, speech: [words.speech_pl, words.speech_en, words.speech_tr], empty: [] });
  }
  await page.pageLanguage("en");
  assert.equal((await page.look()).status, EN.online);
  assert.equal((await page.look()).model, "Polish  ·  A Model v1.0");
  await page.speakIn("tr");

  // Without a yes, nothing is recorded. After it, nobody is asked again.
  await page.answer(false);
  await page.click("record");
  assert.deepEqual([(await page.look()).asked, await page.evaluate(`document.querySelector("#app").dataset.state`)], [1, "ready"]);
  await page.answer(true);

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
  await page.front(); // Chrome reads no sound for a page in the background
  await page.until(`document.querySelector("#audio").duration > 1`);
  assert.deepEqual([first.text, first.player, first.status], ["Evet.", true, EN.done]);
  assert.deepEqual(first.warnings, [EN.warning_short_speech, EN.uncertain]);
  await page.evaluate(`document.querySelector("#metrics").open = true`);
  assert.match((await page.look()).facts, /owner\/a-model-v1\.0[^]*A device[^]*0\.80 s[^]*0\.40 s/);
  const [{ url, type, body }] = sent(59);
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
  assert.deepEqual([silent.status, silent.text, silent.again, silent.entries, silent.asked], [EN.no_speech, "", false, 2, 2]);
  const busy = await page.speak(0.3);
  assert.deepEqual([busy.status, busy.again, busy.entries], [EN.error_busy, true, 3]);
  assert.equal(await page.evaluate(`document.activeElement.id`), "record"); // for the next press of the space bar
  await page.speakIn("pl"); // the same recording, in another language
  await page.click("again");
  await page.until(`document.querySelector("#text").value === "Włącz światło."`);
  await page.state("ready");
  assert.equal((await page.look()).entries, 3);
  assert.deepEqual(sent(59).slice(-2).map((request) => request.url.slice(-2)), ["tr", "pl"]);
  assert.ok(sent(59).at(-1).body.equals(sent(59).at(-2).body));
  const choose = (index) => page.evaluate(`{ const menu = document.querySelector("#history"); menu.value = ${index}; menu.onchange({ target: menu }); }`);
  await choose(0);
  const opened = await page.look();
  assert.deepEqual([opened.text, opened.player, opened.warnings.length], ["Evet, geldim.", true, 2]);
  assert.equal(await page.evaluate(`document.querySelector("[aria-pressed=true]").dataset.language`), "tr");

  await chrome.command("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads });
  await page.click("save");
  let saved;
  for (let i = 0; i < 100 && !saved; i++) {
    await new Promise((done) => setTimeout(done, 50));
    saved = readdirSync(downloads).find((name) => name === "PolyglotSpeech-tr.txt");
  }
  assert.equal(readFileSync(join(downloads, saved), "utf8"), "Evet, geldim.\n");

  // Nobody has to wait for a server that does not answer.
  await page.record();
  await page.click("record");
  await page.state("waiting");
  await page.until(`document.querySelector("#waited").textContent === " 1 s"`);
  await page.click("record");
  await page.state("ready", 1000);
  const stopped = await page.look();
  assert.deepEqual([stopped.status, stopped.again], [EN.stopped_waiting, true]);
  await page.click("again");
  await page.until(`document.querySelector("#text").value === "Trzeci."`);
  await page.state("ready");

  // No language is too long for a small screen, with everything visible.
  await page.evaluate(`document.querySelectorAll("details").forEach((item) => { item.open = true; })`);
  for (const [width, height] of [[320, 700], [375, 812], [768, 1024], [1280, 900], [1920, 1080]]) {
    await page.size(width, height);
    for (const code of Object.keys(TEXTS)) {
      await page.pageLanguage(code);
      const wide = await page.evaluate(`document.documentElement.scrollWidth`);
      assert.ok(wide <= width, `${code} needs ${wide} of ${width} pixels`);
      const cut = await page.evaluate(`[...document.querySelectorAll("button, select, summary, .card *")].filter((item) => item.clientWidth
        && item.scrollWidth > item.clientWidth + 1).map((item) => item.id + item.className + ": " + item.textContent)`);
      assert.deepEqual(cut, [], `cut off in ${code} at ${width} pixels`);
    }
  }
  await page.pageLanguage("pl");
  if (picture) await takePictures(page);
  await page.pageLanguage("en");

  // The wave: 15% faster than the 11.5 s of the first design, still for people who want less motion.
  await page.size(1280, 900);
  assert.equal(await page.evaluate(`document.querySelector("#wave").getAnimations()[0].effect.getTiming().duration`), 10_000);

  // Deleting asks first, and only takes the entry in the editor.
  const before = (await page.look()).entries;
  await page.answer(false);
  await page.click("remove");
  assert.equal((await page.look()).entries, before);
  await page.answer(true);
  await page.click("remove");
  const deleted = await page.look();
  assert.deepEqual([deleted.entries, deleted.text], [before - 1, "Włącz światło."]);
}

/** The recording ends at the limit, with a warning before and a message after it. */
async function limit() {
  const page = await open(own(21));
  await page.record();
  await page.status(EN.seconds_left.replace("{seconds}", 10), 15_000);
  assert.match(await page.evaluate(`document.querySelector(".timer").textContent`), /^00:1\d\s+\/ 00:21$/);
  await page.state("ready", 20_000);
  assert.equal((await page.look()).status, EN.done_limit.replace("{seconds}", 21));
}

/** The wave follows the voice. Alone, after the other checks: it rests on purpose while another page is in front. */
async function wave() {
  const page = await open(own(21));
  await page.front();
  await page.until(`!document.hidden`);
  await page.record();
  const height = () => page.evaluate(`document.querySelector("#wave").style.transform`);
  const rests = async (why) => { await new Promise((done) => setTimeout(done, 300)); assert.equal(await height(), "", `the wave moves ${why}`); };
  await page.lessMotion(true);
  await rests("for somebody who prefers less motion");
  await page.lessMotion(false);
  await page.until(`document.querySelector("#wave").style.transform.startsWith("scaleY(")`); // also on a modest computer, where it rests before
  while ((await page.evaluate(`document.querySelector("#motion").ariaLabel`)) === EN.resume_animation) await page.click("motion");
  await page.click("motion");
  await rests("although it was stopped");
  await page.click("record");
  await page.state("ready", 20_000);
}

/** Files that can be used, and those that cannot. */
async function files() {
  const page = await open(own(58));
  await page.evaluate(`{ const button = document.querySelector("[data-language=pl]"); button.click(); }`);
  for (const [chosen, key] of [
    [[["notes.txt", Buffer.from("text")]], "wrong_file"], [[["a.wav", toneWav(1)], ["b.wav", toneWav(1)]], "wrong_file"],
    [[["empty.wav", Buffer.alloc(0)]], "wrong_file"], [[["broken.mp3", Buffer.from("ID3 and nothing that is sound")]], "unreadable"],
    [[["page.wav", Buffer.from("<html>not a sound</html>")]], "unreadable"], [[["long.wav", toneWav(62, 8000)]], "too_long"],
    [[["longer.wav", toneWav(300, 8000)]], "too_long"],
  ]) {
    const found = await page.choose(...chosen);
    assert.deepEqual([found.status, found.entries, found.asked], [EN[key].replace("{limit}", "00:58"), 0, 0], chosen[0][0]);
  }
  // A WAV file arrives with its own rate, and two channels become one.
  const stereo = toneWav(2, 44_100, 2);
  const found = await page.choose(["Two channels.WAV", stereo]);
  assert.deepEqual([found.text, found.status, found.player, found.asked], ["Evet.", EN.done, true, 1]);
  const { body } = sent(58)[0];
  assert.deepEqual([body.readUInt16LE(22), body.readUInt32LE(24), body.readUInt32LE(40) / 2], [1, 44_100, 88_200]);
  for (let i = 0; i < 88_200; i += 997) {
    const middle = (stereo.readInt16LE(44 + 4 * i) + stereo.readInt16LE(46 + 4 * i)) / 2;
    assert.ok(Math.abs(body.readInt16LE(44 + 2 * i) - middle) <= 2, `value ${i}`);
  }
  assert.equal((await page.choose(["limit.wav", toneWav(58, 8000)])).status, EN.done);
  const refused = await page.choose(["refused.wav", toneWav(1)]);
  assert.deepEqual([refused.status, refused.again, refused.player], [EN.error_unusable, false, true]); // another attempt would not help

  // The sample is marked, and nothing of it is sent.
  await page.click("sample");
  await page.state("sample");
  await page.state("ready", 15_000);
  const sample = await page.look();
  assert.ok(await page.evaluate(`document.querySelector("#text").scrollHeight <= document.querySelector("#text").clientHeight`), "the text is cut off");
  await page.size(320, 700);
  await page.evaluate(`dispatchEvent(new Event("resize"))`); // Chrome keeps it back while another page is in front
  await page.until(`document.querySelector("#text").scrollHeight <= document.querySelector("#text").clientHeight`); // a phone is turned
  assert.match(sample.text, /^Jutro o dziewiątej .* prezentację\.$/);
  assert.deepEqual([sample.model, sample.player, sent(58).length], [`Polish  ·  ${EN.example}`, false, 3]);
}

/** Microphones that are forbidden, missing, or silent. */
async function microphones() {
  const page = await open(own(59));
  for (const [name, key] of [["NotAllowedError", "not_allowed"], ["NotFoundError", "no_microphone"], ["NotReadableError", "microphone_failed"]]) {
    await page.evaluate(`navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("no", "${name}"); }`);
    await page.click("record");
    await page.status(EN[key]);
    await page.state("ready");
  }
  await page.evaluate(`navigator.mediaDevices.getUserMedia = async () => new AudioContext().createMediaStreamDestination().stream`);
  await page.record();
  await page.status(EN.quiet);
}

/** A server that has no model for a language, and none at all. */
async function servers() {
  const some = await open(own(40)); // only Turkish
  const found = await some.evaluate(`[...document.querySelectorAll("[data-language]")].map((item) => [item.disabled, item.title, item.ariaPressed])`);
  assert.deepEqual(found, [[true, EN.not_served, "false"], [true, EN.not_served, "false"], [false, "", "true"]]);
  const none = await open(own(0)); // recording and listening still work
  assert.equal((await none.look()).status, EN.offline);
  const heard = await none.speak(0.5);
  assert.deepEqual([heard.status, heard.player, heard.again, heard.asked, sent(0).length], [EN.local, true, false, 0, 0]);
}

/** A real server: the microphone, then the same speech from files. */
async function realProduct() {
  const page = await open(givenAddress);
  await page.speakIn(language);
  await page.size(1280, 900);
  await page.speak(seconds + 1);
  await page.evaluate(`document.querySelector("#metrics").open = true`);
  const first = await page.look();
  console.log(JSON.stringify(first));
  assert.ok(first.player, first.status);
  await page.evaluate(`document.querySelector("#metrics").open = false`);
  if (picture) await takePictures(page);
  assert.ok(first.text && first.text.includes(expected), first.text);
  if (!folder) return;
  const direct = await (await fetch(`${givenAddress}api/transcribe?language=${language}`,
    { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav })).json();
  console.log(`without the page: ${direct.text}`);
  for (const name of readdirSync(folder)) {
    const opened = await page.choose([name, readFileSync(join(folder, name))]);
    console.log(`${name}: ${opened.text}`);
    assert.ok(opened.text && opened.text.includes(expected), `${name}: ${opened.text}`);
    if (name.endsWith(".wav")) assert.equal(opened.text, direct.text, "the page changes the text of a WAV file");
  }
}

try {
  await (givenAddress ? realProduct() : Promise.all([wholePath(), limit(), files(), microphones(), servers()]));
  if (!givenAddress) await wave();
  console.log("PASS");
} finally {
  await chrome.close();
  server.closeAllConnections();
  server.close();
  rmSync(downloads, { recursive: true, force: true });
}
