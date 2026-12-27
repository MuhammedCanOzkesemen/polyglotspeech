// Uses the page in Safari, Safari on a simulated iPhone, or Firefox, with prepared answers instead of a model.
//
//   node tools/check-browsers.mjs safari|iphone|firefox FOLDER PICTURES
//
// The browser is driven through its own WebDriver, so no package is needed. FOLDER holds a tone of 300 Hz as WAV, MP3
// and M4A; PICTURES is a folder for screenshots. What Chrome shows is checked in check-app.mjs; this finds what other browsers do differently.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { extname, join } from "node:path";
import { ANSWER, readTexts, servePage } from "./page-server.mjs";

const [browser, folder, pictures] = process.argv.slice(2);
const empty = []; // pictures without the page
const PORT = 4567;
const DRIVERS = {
  safari: ["safaridriver", ["-p", PORT], { browserName: "Safari" }],
  iphone: ["safaridriver", ["-p", PORT], { browserName: "Safari", platformName: "iOS", "safari:useSimulator": true, "safari:deviceType": "iPhone" }],
  firefox: ["geckodriver", ["--port", PORT], { browserName: "firefox", "moz:firefoxOptions": { args: ["-headless"],
    prefs: { "media.navigator.streams.fake": true, "media.navigator.permission.disabled": true, "media.autoplay.default": 0 } } }],
};
const HAS_MICROPHONE = browser === "firefox"; // Safari has none that a script may use
const EN = (await readTexts()).en;
const files = readdirSync(folder).sort();
const { server, received, address } = await servePage({ 59: Array.from({ length: files.length + 1 }, () => ANSWER) });

const [program, options, capabilities] = DRIVERS[browser];
const driver = spawn(program, options.map(String), { stdio: "inherit" });
let session = "";
async function ask(method, path, body) {
  const response = await fetch(`http://127.0.0.1:${PORT}/session${session}${path}`,
    { method, body: body && JSON.stringify(body), headers: { "Content-Type": "application/json" } });
  const { value } = await response.json();
  if (value?.error) throw new Error(`${path || "session"}: ${value.error}: ${value.message}`);
  return value;
}

/** Runs code in the page. It may wait; what it returns comes back. */
async function run(code, ...values) {
  const { value, error } = await ask("POST", "/execute/async", { args: values, script: `
    const done = arguments[arguments.length - 1], values = [...arguments].slice(0, -1);
    const $ = (id) => document.getElementById(id);
    const until = async (what, name) => { for (let i = 0; i < 400; i++) { if (what()) return; await new Promise((next) => setTimeout(next, 50)); }
      throw new Error("Timeout: " + name + "; status: " + $("status")?.textContent + "; state: " + $("app")?.dataset.state); };
    const state = (name) => until(() => $("app")?.dataset.state === name, name);
    (async () => { ${code} })().then((value) => done({ value }), (error) => done({ error: String(error) }));` });
  if (error) throw new Error(error);
  return value;
}
const LOOK = `return { status: $("status").textContent, text: $("text").value, player: !$("playback").hidden, seconds: $("audio").duration };`;
const CHOOSE = `const [name, content] = values, all = new DataTransfer();
  all.items.add(new File([Uint8Array.from(atob(content), (c) => c.charCodeAt(0))], name));
  $("file").files = all.files; $("file").dispatchEvent(new Event("change", { bubbles: true }));
  await new Promise((next) => setTimeout(next, 100)); await state("ready"); await until(() => $("audio").duration > 0 || values[2], "player");`;

/** A picture of what is on the screen. A page that works but shows nothing makes a small file. */
async function show(name, wait) {
  await run(`await new Promise((next) => setTimeout(next, values[0]));`, wait);
  const file = join(pictures, `${browser}-${name}.png`);
  if (browser === "iphone") execFileSync("xcrun", ["simctl", "io", "booted", "screenshot", file]); // the whole screen, as a person sees it
  else writeFileSync(file, Buffer.from(await ask("GET", "/screenshot"), "base64"));
  const image = readFileSync(file);
  console.log(`${name}: a picture of ${image.length} bytes`);
  if (image.length < 45_000) empty.push(name);
}

/** How much of the sound is the tone of 300 Hz, from 0 to 1. */
function toneShare(wav) {
  const rate = wav.readUInt32LE(24), values = new Int16Array(wav.buffer.slice(wav.byteOffset + 44, wav.byteOffset + 44 + 2 * rate)); // a second
  let sin = 0, cos = 0, all = 0;
  values.forEach((value, i) => { const at = (i / rate) * 2 * Math.PI * 300; sin += value * Math.sin(at); cos += value * Math.cos(at); all += value * value; });
  return (2 * (sin ** 2 + cos ** 2)) / values.length / all;
}

try {
  for (let i = 0; ; i++) { // until the driver listens
    try { await fetch(`http://127.0.0.1:${PORT}/status`); break; } catch (error) { if (i > 120) throw error; await new Promise((done) => setTimeout(done, 500)); }
  }
  let made;
  for (let i = 1; !made; i++) { // the first Safari of a new simulator can need longer than the driver waits
    try { made = await ask("POST", "", { capabilities: { alwaysMatch: capabilities } }); } catch (error) { console.log(`attempt ${i}: ${error.message}`); if (i === 4) throw error; }
  }
  session = `/${made.sessionId}`;
  console.log(`${made.capabilities.browserName} ${made.capabilities.browserVersion}, ${made.capabilities.platformName}`);
  await ask("POST", "/timeouts", { script: 60_000 });
  await ask("POST", "/url", { url: address(59) });
  await run(`await state("ready");`);
  await show("start", 1000);
  console.log(await run("return [navigator.hardwareConcurrency, navigator.deviceMemory, innerWidth, innerHeight, $(\"motion\").ariaLabel].join(\", \");"));
  await run(`window.asked = 0; window.confirm = () => { window.asked++; return true; };
    $("page-language").value = "en"; $("page-language").onchange({ target: $("page-language") });`);

  for (const name of files) {
    const found = await run(`${CHOOSE} ${LOOK}`, name, readFileSync(join(folder, name)).toString("base64"));
    assert.deepEqual([found.text, found.status, found.player], ["Evet.", EN.done, true], name);
    const { body } = received.at(-1), rate = body.readUInt32LE(24), seconds = body.readUInt32LE(40) / 2 / rate;
    console.log(`${name}: ${seconds.toFixed(2)} s at ${rate} Hz, ${(100 * toneShare(body)).toFixed(0)}% of it the tone`);
    assert.equal(body.readUInt16LE(22), 1);
    if (extname(name) !== ".wav") assert.equal(rate, 16_000);
    assert.ok(Math.abs(seconds - 2) < 0.2 && toneShare(body) > 0.9, name);
  }
  await show("text", 1000);
  const broken = await run(`${CHOOSE} ${LOOK}`, "broken.m4a", Buffer.from("0000ftypM4A nothing").toString("base64"), true);
  assert.equal(broken.status, EN.unreadable);
  assert.equal(await run(`return window.asked;`), 1);

  if (HAS_MICROPHONE) {
    const heard = await run(`$("record").click(); await state("recording"); await new Promise((next) => setTimeout(next, 1000));
      $("record").click(); await state("ready"); await until(() => $("audio").duration > 0, "player"); ${LOOK}`);
    assert.deepEqual([heard.text, heard.status], ["Evet.", EN.done]);
    assert.ok(heard.seconds > 1.2 && heard.seconds < 4, `${heard.seconds} s`);
    console.log(`microphone: ${heard.seconds.toFixed(2)} s`);
  } else {
    const asked = await run(`navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("no", "NotAllowedError"); };
      $("record").click(); await until(() => $("status").textContent === values[0], "message"); return Boolean(window.AudioWorkletNode);`, EN.not_allowed);
    assert.ok(asked, "no AudioWorklet");
  }

  const [width, wide, policy] = await run(`document.querySelectorAll("details").forEach((item) => { item.open = true; });
    const found = []; for (const code of ["pl", "en", "tr"]) { $("page-language").value = code; $("page-language").onchange({ target: $("page-language") });
      found.push(document.documentElement.scrollWidth); }
    return [innerWidth, Math.max(...found), getComputedStyle(document.body).backgroundColor];`);
  assert.ok(wide <= width, `the page needs ${wide} of ${width} pixels`);
  assert.equal(policy, "rgb(9, 12, 21)", "the style is missing");
  await run(`document.querySelectorAll("details").forEach((item) => { item.open = false; }); scrollTo(0, 0);`);
  await show("top", 1000);
  await show("later", 4000);
  assert.deepEqual(empty, []);
  console.log(`PASS at ${width} pixels`);
} finally {
  if (session) await ask("DELETE", "").catch(() => {});
  driver.kill();
  server.closeAllConnections();
  server.close();
}
