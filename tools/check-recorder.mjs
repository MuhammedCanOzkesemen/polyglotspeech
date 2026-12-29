// Tests recorder.html in a real Chrome with an empty profile and Chrome's own fake microphones.
//
//   node tools/check-recorder.mjs PATH_TO_CHROME [ADDRESS]
//
// 1. Opened as a file: the microphones have no names, and one of them has to work.
// 2. From localhost with a remembered permission: one and two microphones have to work.
// ADDRESS is a running copy of the page, for example of start-recorder.ps1. Without it, this script serves the page.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const page = fileURLToPath(new URL("recorder.html", import.meta.url));
const server = createServer((_, response) => {
  response.setHeader("Content-Type", "text/html; charset=utf-8");
  response.end(readFileSync(page));
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const address = process.argv[3] ?? `http://localhost:${server.address().port}/`;

const profile = mkdtempSync(join(tmpdir(), "recorder-"));
const chrome = spawn(process.argv[2], ["--headless=new", `--user-data-dir=${profile}`, "--remote-debugging-port=0", "--no-first-run",
  "--use-fake-device-for-media-stream", "--auto-accept-camera-and-microphone-capture", "--autoplay-policy=no-user-gesture-required"]);
const endpoint = await new Promise((done, failed) => {
  let text = "";
  setTimeout(() => failed(new Error(`Chrome did not start: ${text}`)), 20_000).unref();
  chrome.on("error", failed);
  chrome.stderr.on("data", (data) => { text += data; const found = /ws:\/\/\S+/.exec(text); if (found) done(found[0]); });
});
const socket = new WebSocket(endpoint);
await new Promise((done) => { socket.onopen = done; });
const waiting = new Map();
socket.onmessage = ({ data }) => { // events have no id, and nobody waits for them
  const answer = JSON.parse(data), done = waiting.get(answer.id);
  waiting.delete(answer.id);
  if (typeof done === "function") done(answer);
};
let last = 0;
const send = (method, params = {}, sessionId = undefined) => new Promise((done) => {
  waiting.set(++last, done);
  socket.send(JSON.stringify({ id: last, method, params, sessionId }));
});

// Runs in the page: a folder in memory, because a test cannot answer the dialog for a real one.
// The beeps of the fake microphones are "too loud", which is fine. "NO SIGNAL" would fail.
const PREPARE = `
  window.files = new Map();
  window.showDirectoryPicker = async () => ({ getFileHandle: async (name, options) => {
    if (!files.has(name) && !options?.create) throw new DOMException("none", "NotFoundError");
    return { getFile: async () => new File([files.get(name)], name), createWritable: async () => {
      let content; return { write: async (value) => { content = value; }, close: async () => { files.set(name, new Blob([content])); } }; } };
  } });
  window.pause = (ms) => new Promise((done) => setTimeout(done, ms));
  window.until = async (what, test) => { for (let i = 0; i < 100; i++) { if (test()) return; await pause(50); } throw new Error("Timeout: " + what + "; audio " + context?.state + "; " + $("message").textContent + $("setupMessage").textContent); };
  window.names = (id) => [...$(id).options].map((option) => option.text);
  window.begin = async (headset, laptop, pass = "normal") => {
    $("headset").selectedIndex = headset; $("laptop").selectedIndex = laptop; $("pass").value = pass; $("begin").click();
    await until("begin", () => !$("work").hidden || $("setupMessage").textContent);
    return $("work").hidden ? $("setupMessage").textContent : "started: " + $("level").textContent;
  };
  window.record = async () => {
    $("record").click(); await until("start", () => recording && !busy); await pause(1200);
    $("record").click(); await until("saved", () => /saved/i.test($("message").textContent) && !busy);
    const result = $("level").textContent + " " + $("message").textContent;
    $("setupAgain").click(); await until("setup", () => !$("setup").hidden);
    return result;
  };
  $("folder").click(); await until("folder", () => !$("microphones").disabled);
  $("microphones").click(); await until("microphones", () => !$("begin").disabled);`;

async function run(url, code) {
  const { result: { targetId } } = await send("Target.createTarget", { url: "about:blank" });
  const { result: { sessionId } } = await send("Target.attachToTarget", { targetId, flatten: true });
  await send("Page.navigate", { url }, sessionId);
  for (let i = 0; i < 100; i++) {
    const { result } = await send("Runtime.evaluate", { expression: "document.readyState + location.href" }, sessionId);
    if (result.result.value?.startsWith("complete") && !result.result.value.endsWith("about:blank")) break;
    await new Promise((done) => setTimeout(done, 50));
  }
  const expression = `(async () => { ${PREPARE} ${code} })()`;
  const { result } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
  assert.ok(!result.exceptionDetails, result.exceptionDetails?.exception?.description);
  return result.result.value;
}

// A phone that heard the same: 2 s of waiting, then the recordings of the laptop at their times.
const PHONE = `(async () => {
  session.takes = session.takes.filter((take) => take.device === "laptop");
  const heard = Float32Array.from({ length: 16000 * 30 }, () => (Math.random() - 0.5) * 0.002);
  for (const take of session.takes) {
    const samples = await readAudio(new File([files.get(take.file)], take.file));
    heard.set(samples.map((value) => value / 5), Math.round((2 + take.start) * 16000));
  }
  return addPhone(new File([toWav(heard, 16000)], "phone.wav"));
})()`;
// Two seconds of noise at -60 dBFS with one second of a louder "voice" in it, measured by the page.
const QUALITY = `(async () => {
  const rate = 48000;
  const level = (dbfs) => (Math.random() - 0.5) * Math.sqrt(12) * 10 ** (dbfs / 20);
  const signal = (voice, change = (x) => x) => change(Float32Array.from({ length: 2 * rate },
    (_, i) => level(-60) + (i > rate / 2 && i < 1.5 * rate ? voice(i) : 0)));
  const test = async (samples) => measure(new Blob([toWav(samples, rate)]));
  const cut = (x) => { x.fill(0, 30000, 40000); return x; };
  return {
    clean: await test(signal(() => level(-20))), noisy: await test(signal(() => level(-54))),
    narrow: await test(signal((i) => 0.1 * Math.sin(i / 48))), loud: await test(signal((i) => 2 * Math.sin(i / 48))),
    cut: await test(signal(() => level(-20), cut)),
    ...await (async () => { // the same words: in one copy only the pauses are zero, in the other one a part of the words
      const words = (i) => (Math.floor(i / 9600) % 3 ? level(-25) : 0);
      const heard = await test(signal(words));
      const gate = (x) => x.map((value, i) => (i > rate / 2 && i < 1.5 * rate && words(i) ? value : 0));
      const drop = (x) => { x.fill(0, 40000, 47000); return x; };
      const late = (x) => { const y = new Float32Array(x.length); y.set(x.subarray(0, x.length - 7200), 7200); return y; };
      return { gated: lostSpeech(await test(signal(words, (x) => late(gate(x)))), heard),
        dropped: lostSpeech(await test(signal(words, (x) => late(drop(x)))), heard), two: median([1, 5]) };
    })(),
  };
})()`;
const TAKES = `session.takes.map((take) => take.file)`;
try {
  const file = await run(pathToFileURL(page).href, `return {
    names: names("laptop"), notice: $("setupMessage").textContent,
    both: await begin(1, 1), nothing: await begin(0, 0),
    one: await begin(1, 0), saved: await record(), takes: ${TAKES} };`);
  assert.deepEqual(file.names, ["(none)", "Standard microphone of Windows"]);
  assert.match(file.notice, /start-recorder/);
  assert.match(file.both, /same microphone/);
  assert.match(file.nothing, /at least one/);
  assert.match(file.one, /^started: headset: Fake/); // the open microphone tells its name
  assert.match(file.saved, /headset: 1\.\d s, -\d+ dBFS( TOO LOUD)? Saved/);
  assert.deepEqual(file.takes, ["pl-sentence-01.headset.wav"]);
  console.log("PASS opened as a file, one microphone:", file.one, "|", file.saved);

  // The same as "Allow while visiting the site" in the dialog.
  await send("Browser.grantPermissions", { origin: new URL(address).origin, permissions: ["audioCapture"] });
  const local = await run(address, `return {
    names: names("headset"), notice: $("setupMessage").textContent, same: await begin(1, 1),
    two: await begin(1, 2), saved: await record(), takes: ${TAKES}, quality: await ${QUALITY},
    report: await (async () => { $("check").click(); await until("report", () => !/Measuring/.test($("quality").textContent));
      return $("quality").textContent; })(),
    next: await begin(1, 2), progress: $("progress").textContent, second: await record(),
    laptop: await begin(0, 2, "processed"), processed: await record(), all: ${TAKES},
    alone: await begin(0, 2), third: await record(), phone: await ${PHONE} };`);
  assert.deepEqual(local.names, ["(none)", "Fake Audio Input 1", "Fake Audio Input 2"]);
  assert.equal(local.notice, "");
  assert.match(local.same, /same microphone/);
  assert.equal(local.two, "started: headset: Fake Audio Input 1 | laptop: Fake Audio Input 2");
  assert.match(local.saved, /headset: 1\.\d s, -\d+ dBFS( TOO LOUD)? \| laptop: 1\.\d s, -\d+ dBFS( TOO LOUD)? Saved/);
  assert.deepEqual(local.takes, ["pl-sentence-01.headset.wav", "pl-sentence-01.laptop.wav"]);
  assert.match(local.progress, /^2 of/);
  const near = (value, expected, what) => assert.ok(Math.abs(value - expected) < 2, `${what}: ${value} instead of ${expected}`);
  const { clean, noisy, narrow, loud, cut } = local.quality;
  near(clean.noise, -60, "noise"); near(clean.speech, -20, "speech"); near(clean.gap, 40, "distance");
  assert.ok(clean.high > 30 && clean.loud === 0 && clean.silent === 0, JSON.stringify(clean));
  assert.ok(noisy.gap < 10, JSON.stringify(noisy));
  assert.ok(narrow.gap > 30 && narrow.high < 6, JSON.stringify(narrow));
  assert.ok(loud.loud > 10000, JSON.stringify(loud));
  assert.ok(Math.abs(cut.silent - 10000 / 48000) < 0.04, `without signal: ${cut.silent}`); // whole steps of 20 ms
  assert.equal(local.quality.two, 3);
  assert.equal(local.quality.gated, 0);
  assert.ok(local.quality.dropped > 0.05, `dropped: ${local.quality.dropped}`);
  assert.match(local.report, /^headset: 1 recordings\n  speech -\d+ dBFS, noise -\d+ dBFS, distance \d+ dB/);
  assert.match(local.report, /\nlaptop: 1 recordings\n/);
  assert.match(local.report, /pl-sentence-01, laptop: .*samples too loud/);
  assert.doesNotMatch(local.report, /SPEECH LOST/); // both fakes are silent between the beeps
  console.log(local.report);
  assert.equal(local.laptop, "started: laptop-processed: Fake Audio Input 2");
  assert.equal(local.all.at(-1), "pl-sentence-01.laptop-processed.wav");
  assert.equal(local.alone, "started: laptop: Fake Audio Input 2");
  assert.match(local.phone, /^(\d) of \1 recordings were found/);
  console.log("PASS from", address, "two microphones:", local.two, "|", local.saved, "| phone:", local.phone);
} finally {
  await Promise.race([send("Browser.close"), new Promise((done) => setTimeout(done, 3000))]);
  socket.close();
  server.close();
  server.closeAllConnections();
  await new Promise((done) => setTimeout(done, 1000)); // Chrome writes to its profile until the end
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }); } catch { console.log("Left behind:", profile); }
}
