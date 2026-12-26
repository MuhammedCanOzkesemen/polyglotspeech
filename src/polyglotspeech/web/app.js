import { TEXTS } from "./texts.js";

const $ = (id) => document.getElementById(id);
const STEADY_SECONDS = 0.2; // a browser can pause for 0.4 s after the first block, and lose a first word
const TAIL_SECONDS = 0.3; // people press the button during their last word
const WARN_SECONDS = 10; // before the limit
const QUIET_SECONDS = 3, QUIET_PEAK = 0.01; // speech of a quiet laptop has peaks of about 0.04
const PATIENCE_MS = 5000; // for the first sound of a microphone
const BAR_SECONDS = 0.05, BAR_WIDTH = 5; // of the level; the width in pixels
const RECORDINGS_KEPT = 10; // of earlier texts; a minute can be 6 MB

let words = TEXTS.en;
let status = ["loading", {}]; // said again when the language of the page changes
let maxSeconds = 59;
let live; // { languages, every_seconds, until_seconds } if the server shows text while somebody speaks
let microphone; // while recording: { stream, context, blocks, samples, ... }
let unsent; // the last recording, while it has no answer: { recording, language, limited }
let waiting; // ends the waiting for an answer
let entries = []; // { text, language, made, address, answer, corrected, saved }, newest first. Only in memory
let shown; // the entry in the editor

const say = (key, values = {}) => { status = [key, values]; $("status").textContent = t(key, values); };
const t = (key, values = {}) => words[key].replace(/\{(\w+)\}/g, (_, name) => values[name]);
const number = (value, digits = 1) => value.toLocaleString($("page-language").value, { minimumFractionDigits: digits, maximumFractionDigits: digits });
const element = (tag, properties = {}, ...children) => {
  const made = Object.assign(document.createElement(tag), properties);
  made.append(...children);
  return made;
};
const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

function enter(state) {
  $("app").dataset.state = state;
  $("record").disabled = !["ready", "recording"].includes(state);
  $("record").textContent = t(["recording", "stopping"].includes(state) ? "stop" : "start");
  $("cancel").hidden = state !== "waiting";
  $("again").hidden = state !== "ready" || !unsent;
  $("clock").classList.remove("ending");
  if (["opening", "ready"].includes(state)) $("live").hidden = true;
  if (state === "ready") {
    $("clock").textContent = `0:00 / ${clock(maxSeconds)}`;
    if (document.activeElement === document.body) $("record").focus({ preventScroll: true }); // a disabled button loses it
  }
}

// ---- Language of the page

function speakLanguage(code) {
  words = TEXTS[code];
  document.documentElement.lang = code;
  $("page-language").value = code;
  for (const item of document.querySelectorAll("[data-text]")) item.textContent = t(item.dataset.text);
  for (const item of document.querySelectorAll("[data-label]")) item.setAttribute("aria-label", t(item.dataset.label));
  for (const item of document.querySelectorAll("#language input")) item.nextElementSibling.textContent = languageName(item.value);
  $("record").textContent = t(["recording", "stopping"].includes($("app").dataset.state) ? "stop" : "start");
  say(...status);
  noteLive();
  show(shown);
}

const languageName = (code) => words[`speech_${code}`] ?? code;

function preferredLanguage() {
  let chosen;
  try { chosen = localStorage.getItem("page-language"); } catch { /* the browser forbids it */ }
  return [chosen, ...navigator.languages.map((name) => name.slice(0, 2))].find((code) => code in TEXTS) ?? "en";
}

// ---- Recording

function toWav(blocks, length, rate) {
  const view = new DataView(new ArrayBuffer(44 + length * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + length * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, length * 2, true);
  let at = 44;
  for (const block of blocks) {
    for (const value of block) { view.setInt16(at, Math.round(Math.max(-1, Math.min(1, value)) * 32767), true); at += 2; }
  }
  return new Blob([view.buffer], { type: "audio/wav" });
}

async function start() {
  enter("opening");
  say("opening");
  let stream, context;
  try {
    // Without the processing of the browser, as in every test with our own microphones.
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false,
      noiseSuppression: false, autoGainControl: false } });
    context = new AudioContext();
    await context.audioWorklet.addModule("capture.js");
    const node = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
    microphone = { stream, context, blocks: [], samples: 0, loudest: 0, peak: 0, bars: [] };
    node.port.onmessage = ({ data }) => hear(data);
    context.createMediaStreamSource(stream).connect(node);
    await context.resume();
    stream.getTracks()[0].onended = () => stop("microphone_lost");
    const mine = microphone;
    setTimeout(() => { if (microphone === mine && !mine.steady) release("microphone_failed"); }, PATIENCE_MS);
  } catch (error) {
    microphone ??= { stream, context };
    await release({ NotAllowedError: "not_allowed", NotFoundError: "no_microphone" }[error.name] ?? "microphone_failed");
  }
}

/** Gives the microphone back. With a message, also the button. */
async function release(message) {
  const { stream, context } = microphone;
  microphone = undefined;
  for (const track of stream?.getTracks() ?? []) { track.onended = null; track.stop(); }
  await context?.close();
  if (message) { say(message); enter("ready"); }
}

function hear(block) {
  if (!microphone) return;
  microphone.blocks.push(block);
  microphone.samples += block.length;
  const seconds = microphone.samples / microphone.context.sampleRate;
  if (!microphone.steady && seconds >= STEADY_SECONDS) {
    microphone.steady = true;
    enter("recording");
    say("speak_now");
  }
  for (const value of block) microphone.peak = Math.max(microphone.peak, Math.abs(value));
  if (seconds < microphone.bars.length * BAR_SECONDS) return;
  microphone.bars.push(microphone.peak);
  microphone.loudest = Math.max(microphone.loudest, microphone.peak);
  microphone.peak = 0;
  if ($("app").dataset.state !== "recording") return;
  draw(microphone.bars);
  $("clock").textContent = `${clock(seconds)} / ${clock(maxSeconds)}`;
  if (!microphone.quiet && seconds > QUIET_SECONDS && microphone.loudest < QUIET_PEAK) { microphone.quiet = true; say("quiet"); }
  if (!microphone.ending && maxSeconds > 2 * WARN_SECONDS && seconds >= maxSeconds - WARN_SECONDS) {
    microphone.ending = true;
    $("clock").classList.add("ending");
    say("seconds_left", { seconds: WARN_SECONDS });
  }
  if (seconds >= maxSeconds) stop("limit_transcribing", true);
  else if (live?.languages.includes(spokenLanguage())) followLive(seconds);
}

const spokenLanguage = () => document.querySelector("#language input:checked").value;

// ---- Text while somebody speaks. It is only shown: the final text is made from the whole recording

/** One attempt at a time, each with all of the sound so far, as it was measured (docs/live-text.md). */
function followLive(seconds) {
  if (seconds > live.until_seconds) { microphone.liveEnded = true; noteLive(); return; }
  if (!microphone.asking && seconds - (microphone.asked ?? 0) >= live.every_seconds) askLive(microphone, seconds);
}

async function askLive(mine, seconds) {
  const language = spokenLanguage();
  mine.asked = seconds;
  mine.asking = new AbortController();
  try {
    const response = await fetch(`api/live?language=${language}`, { method: "POST", headers: { "Content-Type": "audio/wav" },
      body: toWav(mine.blocks, mine.samples, mine.context.sampleRate), signal: mine.asking.signal });
    const { text } = await response.json();
    if (!text || microphone !== mine || $("app").dataset.state !== "recording" || language !== spokenLanguage()) return;
    $("live-text").textContent = text;
    $("live-text").lang = language;
    $("live").hidden = false;
    noteLive();
  } catch { /* nobody needs it: the final text follows */ } finally {
    mine.asking = undefined;
  }
}

function noteLive() {
  $("live-note").textContent = t(microphone?.liveEnded ? "live_ended" : "live");
}

/** The loudness of the last seconds, from -60 to 0 dB. */
function draw(bars) {
  const canvas = $("level"), pen = canvas.getContext("2d");
  canvas.width = canvas.clientWidth * devicePixelRatio;
  canvas.height = canvas.clientHeight * devicePixelRatio;
  pen.scale(devicePixelRatio, devicePixelRatio);
  pen.fillStyle = getComputedStyle(canvas).color;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  bars.slice(-Math.floor(width / BAR_WIDTH)).forEach((peak, place) => {
    const size = Math.max(3, height * Math.min(1, 1 + Math.log10(Math.max(peak, 1e-6)) / 3));
    pen.fillRect(place * BAR_WIDTH, (height - size) / 2, BAR_WIDTH - 2, size);
  });
}

async function stop(message = "transcribing", limited = false) {
  if ($("app").dataset.state !== "recording") return; // it is stopping already
  enter("stopping");
  microphone.asking?.abort();
  if (!limited) await new Promise((done) => setTimeout(done, TAIL_SECONDS * 1000));
  const { context, blocks, samples } = microphone;
  const recording = toWav(blocks, samples, context.sampleRate);
  const language = spokenLanguage();
  await release();
  unsent = { recording, language, limited };
  await transcribe(message);
}

// ---- Transcription

async function transcribe(message = "transcribing") {
  const { recording, language, limited } = unsent;
  const seconds = Math.round(maxSeconds);
  enter("waiting");
  say(message, { seconds });
  const started = performance.now();
  const wait = () => { $("clock").textContent = t("waited", { seconds: Math.floor((performance.now() - started) / 1000) }); };
  wait();
  const timer = setInterval(wait, 1000);
  waiting = new AbortController();
  try {
    const response = await fetch(`api/transcribe?language=${language}`,
      { method: "POST", headers: { "Content-Type": "audio/wav" }, body: recording, signal: waiting.signal });
    const answer = await response.json();
    if (answer.error) {
      const known = `error_${answer.code}` in words ? answer.code : "other";
      if (!["busy", "failed"].includes(known)) unsent = undefined; // another attempt would not help
      say(`error_${known}`);
      return;
    }
    unsent = undefined;
    if (!answer.speech_found) { say("no_speech"); return; }
    keep({ text: answer.text, language, made: new Date(), address: URL.createObjectURL(recording), answer });
    say(limited ? "done_limit" : "done", { seconds });
  } catch {
    say(waiting.signal.aborted ? "stopped_waiting" : "unreachable");
  } finally {
    clearInterval(timer);
    enter("ready");
  }
}

// ---- Texts

/** Shows a new text. The one before, with its corrections, moves to the earlier ones. */
function keep(entry) {
  entries.unshift(entry);
  for (const old of entries.slice(RECORDINGS_KEPT)) forget(old);
  show(entry);
  $("result").scrollIntoView({ block: "nearest" });
}

function forget(entry) {
  if (entry.address) URL.revokeObjectURL(entry.address);
  entry.address = undefined;
}

function show(entry) {
  const changed = entry !== shown;
  shown = entry;
  $("result").hidden = !entry;
  if (entry) {
    const { answer, language, made } = entry;
    const notes = answer.warnings.map((warning) => words[`warning_${warning}`] ?? warning);
    if (answer.uncertain) notes.push(t("uncertain"));
    $("warnings").replaceChildren(...notes.map((note) => element("li", { textContent: note })));
    $("origin").textContent = `${languageName(language)}, ${made.toLocaleTimeString(document.documentElement.lang, { hour: "2-digit", minute: "2-digit" })}`;
    const facts = [[t("model"), answer.model ?? "?"],
      [t("speech"), t("speech_of", { speech: number(answer.speech_seconds), audio: number(answer.audio_seconds) })],
      ...Object.entries(answer.stage_seconds).map(([stage, seconds]) => [words[`stage_${stage}`] ?? stage, `${number(seconds, 2)} s`])];
    $("how").replaceChildren(...facts.flatMap(([name, value]) => [element("dt", { textContent: name }), element("dd", { textContent: value })]));
    if (changed) {
      $("text").value = entry.text;
      $("text").lang = language;
      $("playback").hidden = !entry.address;
      if (entry.address) $("playback").src = entry.address; else $("playback").removeAttribute("src");
    }
  }
  const others = entries.filter((other) => other !== entry);
  $("earlier").hidden = !others.length;
  $("delete").textContent = t("delete_all");
  delete $("delete").dataset.sure;
  $("texts").replaceChildren(...others.map((other) => element("li", {},
    element("span", { textContent: other.text || t("empty_text"), lang: other.text ? other.language : "" }),
    element("button", { type: "button", className: "plain", textContent: t("open"), onclick: () => { show(other); $("text").focus(); } }))));
}

$("text").oninput = () => { shown.text = $("text").value; shown.corrected = true; shown.saved = false; };

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(shown.text);
    shown.saved = true;
    say("copied");
  } catch {
    $("text").select();
    say("copy_by_hand");
  }
};

$("download").onclick = () => {
  const { text, made } = shown;
  const two = (value) => String(value).padStart(2, "0");
  const name = `${made.getFullYear()}-${two(made.getMonth() + 1)}-${two(made.getDate())}-${two(made.getHours())}${two(made.getMinutes())}${two(made.getSeconds())}`;
  const address = URL.createObjectURL(new Blob([`${text}\n`], { type: "text/plain;charset=utf-8" }));
  element("a", { href: address, download: `polyglotspeech-${name}.txt` }).click();
  setTimeout(() => URL.revokeObjectURL(address), 10_000);
  shown.saved = true;
  say("downloaded");
};

$("delete").onclick = () => {
  if (!$("delete").dataset.sure) { $("delete").dataset.sure = "yes"; $("delete").textContent = t("delete_sure"); return; }
  entries.filter((entry) => entry !== shown).forEach(forget);
  entries = [shown];
  show(shown);
  say("deleted");
};
$("delete").onblur = () => { delete $("delete").dataset.sure; $("delete").textContent = t("delete_all"); };

$("language").onchange = () => { $("live").hidden = true; };
$("record").onclick = () => (microphone ? stop() : start());
$("cancel").onclick = () => waiting.abort();
$("again").onclick = () => transcribe();
$("page-language").onchange = ({ target }) => {
  speakLanguage(target.value);
  try { localStorage.setItem("page-language", target.value); } catch { /* it is only remembered until the page is closed */ }
};
// The browser asks before it closes the page only if a correction would be lost.
addEventListener("beforeunload", (event) => { if (entries.some(({ corrected, saved }) => corrected && !saved)) event.preventDefault(); });

speakLanguage(preferredLanguage());
try {
  const settings = await (await fetch("api/settings")).json();
  maxSeconds = settings.max_seconds;
  live = settings.live;
  $("language").append(...settings.languages.map((code, place) => element("label", {},
    element("input", { type: "radio", name: "language", value: code, checked: place === 0 }), element("span", { textContent: languageName(code) }))));
  if (navigator.mediaDevices && window.AudioWorkletNode) {
    enter("ready");
    say("ready");
  } else {
    say("old_browser");
  }
} catch {
  say("reload");
}
