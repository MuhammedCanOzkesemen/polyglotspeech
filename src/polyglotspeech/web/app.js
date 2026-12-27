import { FileProblem, readFile, toWav } from "./audio.js";
import { icon } from "./icons.js";
import { SAMPLES, TEXTS } from "./texts.js";
import { createWave } from "./wave.js";

const $ = (id) => document.getElementById(id);
const LONGEST_SECONDS = 59; // the server can only allow less
const STEADY_SECONDS = 0.2; // a browser can pause for 0.4 s after the first block, and lose a first word
const TAIL_SECONDS = 0.3; // people press the button during their last word
const WARN_SECONDS = 10; // before the limit
const QUIET_SECONDS = 3, QUIET_PEAK = 0.01; // speech of a quiet laptop has peaks of about 0.04
const PATIENCE_MS = 5000; // for the first sound of a microphone
const KEPT_BYTES = 65_000_000; // of recordings on this page; a minute can be 6 MB
const SAMPLE_WORD_SECONDS = 0.35;
const STEPS = ["mic", "chip", "text"];
const STACK = ["Python", "PyTorch", "Transformers", "Silero VAD", "CTranslate2", "Docker", "GitHub Actions"];
// Word error rates in percent on FLEURS validation, from docs/robustness-result.md. A test compares them.
const RESULTS = [["pl", "Cohere Transcribe 2.0", 2.76, 5.09], ["en", "Cohere Transcribe 2.0", 4.05, 4.73], ["tr", "Bitig Large v1.0", 5.9, 7.31]];

let words = TEXTS.en;
let status = ["loading", {}]; // said again when the language of the page changes
let settings; // of the server, or nothing if there is none
let maxSeconds = LONGEST_SECONDS;
let speech = "pl"; // the language that is spoken
let agreed = false; // that sound goes to the server. Asked once, and forgotten with the page
let seconds = 0; // on the clock
let microphone; // while recording: { stream, context, blocks, samples, ... }
let waiting; // ends the waiting for an answer
let writing; // the timer of the sample
let byKeyboard = false; // how the button was pressed the last time
let step = 0; // the open one under "How it works"
// Oldest first, only in memory: { text, language, status, recording, address, seconds, rate, answer, response, sample, corrected, saved }
let entries = [];
let shown; // the entry in the editor

const t = (key, values = {}) => words[key].replace(/\{(\w+)\}/g, (_, name) => values[name]);
const say = (key, values = {}) => { status = [key, values]; $("status").textContent = t(key, values); };
const pageLanguage = () => $("page-language").value;
const number = (value, digits = 2) => value.toLocaleString(pageLanguage(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (value) => (value / 100).toLocaleString(pageLanguage(), { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const clock = (value) => [value / 60, value % 60].map((part) => String(Math.floor(part)).padStart(2, "0")).join(":");
const element = (tag, properties = {}, ...children) => {
  const made = Object.assign(document.createElement(tag), properties);
  made.append(...children);
  return made;
};

const state = () => $("app").dataset.state;
const isReady = () => state() === "ready";
const isLight = () => document.documentElement.classList.contains("light");
const isServed = (language) => settings?.languages.includes(language) ?? false;
/** "owner/bitig-large-v1.0" is shown as "Bitig Large v1.0". */
const modelName = (id) => id.split("/").pop().split("-").map((part) => (/^v\d/.test(part) ? part : part[0].toUpperCase() + part.slice(1))).join(" ");

const wave = createWave($("wave"), { recording: () => state() === "recording", light: isLight, settled: markSection });

function enter(name) {
  $("app").dataset.state = name;
  refresh();
  wave.sync();
  // A disabled button loses the focus. Somebody with a mouse does not need it back, and would only see a ring.
  if (name === "ready" && byKeyboard && document.activeElement === document.body) $("record").focus({ preventScroll: true });
}

/** Everything that depends on the state, the entry and the language of the page. */
function refresh() {
  const ready = isReady(), now = state();
  const [sign, label] = { recording: ["stop", "stop"], stopping: ["stop", "stop"], waiting: ["stop", "cancel"] }[now] ?? ["mic", "record"];
  $("record").replaceChildren(icon(sign), t(label));
  $("record").classList.toggle("on", now === "recording");
  $("record").disabled = !["ready", "recording", "waiting"].includes(now);
  $("upload").disabled = !ready;
  $("sample").replaceChildren(icon(now === "sample" ? "stop" : "play"), t(now === "sample" ? "stop" : "sample"));
  $("sample").disabled = !ready && now !== "sample";
  for (const button of document.querySelectorAll("[data-language]")) {
    const missing = Boolean(settings) && !isServed(button.dataset.language);
    button.disabled = !ready || missing;
    button.title = missing ? t("not_served") : "";
    button.setAttribute("aria-pressed", String(button.dataset.language === speech));
  }
  $("time").textContent = clock(seconds);
  $("limit").textContent = ` / ${clock(maxSeconds)}`;
  $("history").disabled = $("text").readOnly = !ready;
  $("remove").hidden = !shown || !ready;
  $("again").hidden = !ready || !shown?.recording || Boolean(shown.answer) || shown.refused || !isServed(speech);
  $("copy").disabled = $("save").disabled = !shown?.text.trim();
  const count = shown?.text.match(/\S+/g)?.length ?? 0;
  $("count").textContent = `${count} ${t(`words_${new Intl.PluralRules(pageLanguage()).select(count)}`)}`;
  $("model").textContent = [t(`speech_${shown?.language ?? speech}`), source()].filter(Boolean).join("  ·  ");
}

/** Where the text comes from. Before the first one: the model that the server has for the language. */
function source() {
  if (shown?.sample) return t("example");
  if (shown?.answer) return shown.answer.model && modelName(shown.answer.model);
  if (shown?.recording) return "WAV";
  return settings?.models[speech] && modelName(settings.models[speech]);
}

// ---- Language, theme and the parts below the editor

function remembered(name) {
  try { return localStorage.getItem(name); } catch { return null; } // the browser forbids it
}

function remember(name, value) {
  try { localStorage.setItem(name, value); } catch { /* it is only remembered until the page is closed */ }
}

function speakLanguage(code) {
  words = TEXTS[code];
  document.documentElement.lang = code;
  $("page-language").value = code;
  for (const item of document.querySelectorAll("[data-text]")) item.textContent = t(item.dataset.text);
  for (const item of document.querySelectorAll("[data-label]")) item.ariaLabel = t(item.dataset.label);
  for (const item of document.querySelectorAll("[data-percent]")) item.textContent = percent(Number(item.dataset.percent));
  $("remove").title = t("remove");
  $("text").placeholder = t("placeholder");
  $("results").replaceChildren(...RESULTS.map(([language, model, ours, reference], i) => element("div", { className: "card" },
    element("h3", { textContent: t(`speech_${language}`) }), element("strong", { textContent: percent(ours) }), element("p", { textContent: model }),
    element("div", { className: "track" }, element("div", { className: `result${i}` })),
    element("div", { className: "track alt" }, element("div", { className: `ref${i}` })),
    element("p", { textContent: `Whisper large-v3 · ${percent(reference)}` }))));
  $("steps").replaceChildren(...STEPS.flatMap((name, i) => {
    const button = element("button", { type: "button", onclick: () => explain(i) }, icon(name), t(`step_${i}`));
    button.setAttribute("aria-controls", "explain");
    const arrow = element("span", { className: "arrow", textContent: "→" });
    arrow.ariaHidden = "true";
    return i ? [arrow, button] : [button];
  }));
  explain(step);
  showMotion();
  say(...status);
  describe();
  listEntries();
  refresh();
}

function explain(chosen) {
  step = chosen;
  document.querySelectorAll("#steps button").forEach((button, i) => button.setAttribute("aria-pressed", String(i === step)));
  $("explain").textContent = t(`about_${step}`);
}

function showMotion() {
  $("motion").title = $("motion").ariaLabel = t(wave.paused ? "resume_animation" : "pause_animation");
  $("motion").replaceChildren(icon(wave.paused ? "play" : "pause"));
}

function useTheme(light) {
  document.documentElement.classList.toggle("light", light);
  $("theme").replaceChildren(icon(light ? "moon" : "sun"));
  wave.paint();
}

/** Marks in the menu which part of the page is read. */
function markSection() {
  const reached = (id) => $(id).getBoundingClientRect().top < innerHeight * 0.55;
  const part = reached("how") ? 2 : reached("bench") ? 1 : 0;
  document.querySelectorAll("nav a").forEach((link, i) => link.classList.toggle("active", i === part));
}

// ---- Recording

/** Sound only leaves the page after a yes. Without a server it stays here, and nobody is asked. */
function mayUse() {
  agreed ||= isServed(speech) && confirm(t("consent"));
  return agreed || !isServed(speech);
}

function hasRoom() {
  if (entries.reduce((sum, { recording }) => sum + (recording?.size ?? 0), 0) < KEPT_BYTES) return true;
  say("full");
  return false;
}

async function start() {
  if (!navigator.mediaDevices || !window.AudioWorkletNode) { say("old_browser"); return; }
  if (!hasRoom() || !mayUse()) return;
  $("audio").pause();
  seconds = 0;
  enter("opening");
  say("opening");
  const context = new AudioContext(); // before anything that waits: a phone only allows it right after the touch
  const running = context.resume();
  let stream;
  try {
    // Without the processing of the browser, as in every test with our own microphones.
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false,
      noiseSuppression: false, autoGainControl: false } });
    const mine = microphone = { stream, context, blocks: [], samples: 0, loudest: 0, level: 0 };
    setTimeout(() => { if (microphone === mine && !mine.steady) release("microphone_failed"); }, PATIENCE_MS);
    await context.audioWorklet.addModule("capture.js");
    if (microphone !== mine) return;
    const node = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
    node.port.onmessage = ({ data }) => { if (microphone === mine) hear(data); };
    context.createMediaStreamSource(stream).connect(node);
    stream.getTracks()[0].onended = () => stop("microphone_lost");
    await running;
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
  await context.close().catch(() => {}); // it can be closed already
  if (message) { say(message); enter("ready"); }
}

function hear(block) {
  microphone.blocks.push(block);
  microphone.samples += block.length;
  const heard = microphone.samples / microphone.context.sampleRate;
  if (!microphone.steady && heard >= STEADY_SECONDS) {
    microphone.steady = true;
    enter("recording");
    say("listen");
  }
  let power = 0;
  for (const value of block) {
    power += value * value;
    microphone.loudest = Math.max(microphone.loudest, Math.abs(value));
  }
  microphone.level = 0.6 * microphone.level + 0.4 * Math.min(1, Math.sqrt(power / block.length) * 11);
  if (state() !== "recording") return;
  wave.follow(microphone.level);
  if (Math.floor(heard) !== Math.floor(seconds)) $("time").textContent = clock(heard);
  seconds = heard;
  if (!microphone.quiet && heard > QUIET_SECONDS && microphone.loudest < QUIET_PEAK) { microphone.quiet = true; say("quiet"); }
  if (!microphone.ending && maxSeconds > 2 * WARN_SECONDS && heard >= maxSeconds - WARN_SECONDS) {
    microphone.ending = true;
    say("seconds_left", { seconds: WARN_SECONDS });
  }
  if (heard >= maxSeconds) stop("limit_transcribing", true);
}

async function stop(message = "transcribing", limited = false) {
  if (state() !== "recording") return; // it is stopping already
  enter("stopping");
  if (!limited) await new Promise((done) => setTimeout(done, TAIL_SECONDS * 1000));
  if (!microphone) return; // the page was left
  const { context: { sampleRate: rate }, blocks, samples } = microphone;
  await release();
  await use({ blocks, samples, rate }, { limited }, message);
}

async function openFile(files) {
  if (!isReady() || !files.length || !hasRoom()) return;
  $("audio").pause();
  enter("preparing");
  say("preparing");
  try {
    const sound = await readFile(files, maxSeconds);
    mayUse();
    await use(sound);
  } catch (error) {
    if (!(error instanceof FileProblem)) throw error;
    say(error.message, { limit: clock(maxSeconds) });
  } finally {
    enter("ready");
  }
}

// ---- Transcription

/** Keeps a recording, and sends it if there is a server and a yes. */
async function use(sound, properties = {}, message = "transcribing") {
  const recording = toWav(sound);
  keep({ text: "", language: speech, status: ["local"], recording, address: URL.createObjectURL(recording),
    seconds: sound.samples / sound.rate, rate: sound.rate, ...properties });
  if (agreed && isServed(speech)) await transcribe(message);
  else { say("local"); enter("ready"); }
  $("playback").scrollIntoView({ block: "nearest" });
}

async function transcribe(message = "transcribing") {
  const entry = shown, limit = { seconds: Math.round(maxSeconds) };
  entry.language = speech; // after a wrong choice, it can be sent again in another language
  enter("waiting");
  say(message, limit);
  const started = performance.now(), passed = () => (performance.now() - started) / 1000;
  const timer = setInterval(() => { $("waited").textContent = ` ${Math.floor(passed())} s`; }, 1000);
  waiting = new AbortController();
  try {
    const response = await fetch(`api/transcribe?language=${speech}`,
      { method: "POST", headers: { "Content-Type": "audio/wav" }, body: entry.recording, signal: waiting.signal });
    const answer = await response.json();
    if (answer.error) {
      const known = `error_${answer.code}` in words ? answer.code : "other";
      entry.refused = !["busy", "failed"].includes(known); // another attempt would not help
      entry.status = [`error_${known}`];
    } else {
      Object.assign(entry, { answer, text: answer.text, response: passed() });
      entry.status = !answer.speech_found ? ["no_speech"] : entry.limited ? ["done_limit", limit] : ["done"];
    }
  } catch {
    entry.status = [waiting.signal.aborted ? "stopped_waiting" : "unreachable"];
  } finally {
    clearInterval(timer);
    $("waited").textContent = "";
    show(entry);
    say(...entry.status);
    enter("ready");
  }
}

// ---- Texts

/** The entry before, with its corrections, stays in the list of the session. */
function keep(entry) {
  entries.push(entry);
  show(entry);
}

/** A long text makes its field higher, up to the limit in the style, so that it can be read at once. */
function fit() {
  const field = $("text");
  field.style.height = "";
  if (field.scrollHeight > field.clientHeight) field.style.height = `${field.scrollHeight}px`;
}

function show(entry) {
  shown = entry;
  seconds = entry?.seconds ?? 0;
  $("text").value = entry?.text ?? "";
  $("text").lang = entry?.language ?? "";
  fit();
  $("audio").pause();
  $("playback").hidden = !entry?.address;
  if (entry?.address) $("audio").src = $("wav").href = entry.address;
  else { $("audio").removeAttribute("src"); $("wav").removeAttribute("href"); }
  $("metrics").open = false;
  describe();
  listEntries();
  refresh();
}

/** The notes and the facts about the recording. */
function describe() {
  const { answer, response, seconds: length, rate, recording } = shown ?? {};
  const notes = (answer?.warnings ?? []).map((warning) => words[`warning_${warning}`] ?? warning);
  if (answer?.uncertain) notes.push(t("uncertain"));
  $("warnings").textContent = notes.join("\n");
  $("metrics").hidden = !recording;
  if (!recording) return;
  const facts = [[t("duration"), `${number(length)} s`], [t("format"), `WAV · ${number(rate / 1000, rate % 1000 ? 1 : 0)} kHz`]];
  if (answer) {
    facts.push([t("model"), answer.model ?? t("unknown")], [t("response"), `${number(response)} s`], [t("device"), settings.device ?? t("unknown")],
      [t("speech"), `${number(answer.speech_seconds)} s`],
      ...Object.entries(answer.stage_seconds).map(([stage, value]) => [words[`stage_${stage}`] ?? stage, `${number(value)} s`]));
  }
  $("stats").replaceChildren(...facts.map(([name, value]) => element("div", {}, element("small", { textContent: name }), element("b", { textContent: value }))));
}

function listEntries() {
  $("history").hidden = entries.length < 2;
  $("history").replaceChildren(...entries.map((entry, i) => new Option(`${t("session")} ${i + 1} · ${t(`speech_${entry.language}`)}`, i)));
  $("history").value = entries.indexOf(shown);
}

$("text").oninput = () => {
  if (!shown) {
    shown = { language: speech, status: ["done"] };
    entries.push(shown);
    listEntries();
  }
  Object.assign(shown, { text: $("text").value, corrected: true, saved: false });
  fit();
  refresh();
};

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

$("save").onclick = () => {
  const address = URL.createObjectURL(new Blob([`${shown.text}\n`], { type: "text/plain;charset=utf-8" }));
  element("a", { href: address, download: `PolyglotSpeech-${shown.language}.txt` }).click();
  setTimeout(() => URL.revokeObjectURL(address), 10_000);
  shown.saved = true;
  say("downloaded");
};

$("remove").onclick = () => {
  if (!confirm(t("confirm_remove"))) return;
  const old = shown;
  entries = entries.filter((entry) => entry !== old);
  show(entries.at(-1));
  if (old.address) URL.revokeObjectURL(old.address);
  if (shown) say(...shown.status); else greet();
};

$("history").onchange = ({ target }) => {
  const entry = entries[target.value];
  if (!settings || isServed(entry.language)) speech = entry.language;
  show(entry);
  say(...entry.status);
};

// ---- The sample: words that nobody said, marked as such

function endSample() {
  clearInterval(writing);
  shown.seconds = seconds;
  enter("ready");
}

$("sample").onclick = () => {
  if (state() === "sample") { endSample(); return; }
  $("audio").pause();
  keep({ text: "", language: speech, sample: true, status: ["example"] });
  enter("sample");
  say("example");
  if ($("text").getBoundingClientRect().bottom > innerHeight) $("text").scrollIntoView({ block: "center" });
  const all = SAMPLES[speech].split(" ");
  let said = 0;
  const next = () => {
    shown.text = $("text").value = all.slice(0, ++said).join(" ");
    fit();
    seconds = said * SAMPLE_WORD_SECONDS;
    refresh();
    if (said === all.length) endSample();
  };
  writing = setInterval(next, SAMPLE_WORD_SECONDS * 1000);
  next();
};

// ---- The other controls

$("record").onclick = ({ detail }) => {
  byKeyboard = detail === 0;
  ({ ready: start, recording: () => stop(), waiting: () => waiting.abort() })[state()]?.();
};
$("again").onclick = () => { if (mayUse()) transcribe(); };
$("upload").onclick = () => $("file").click();
$("file").onchange = ({ target }) => {
  const files = [...target.files];
  target.value = ""; // the same file can be chosen again
  openFile(files);
};
for (const kind of ["dragover", "dragleave", "drop"]) {
  addEventListener(kind, (event) => {
    if (!event.dataTransfer?.types.includes("Files")) return;
    event.preventDefault();
    document.documentElement.classList.toggle("drop", kind === "dragover");
    if (kind === "drop") openFile([...event.dataTransfer.files]);
  });
}
for (const button of document.querySelectorAll("[data-language]")) {
  button.onclick = () => {
    speech = button.dataset.language;
    refresh();
    greet();
  };
}
$("page-language").onchange = ({ target }) => {
  speakLanguage(target.value);
  remember("page-language", target.value);
};
$("theme").onclick = () => {
  useTheme(!isLight());
  remember("theme", isLight() ? "light" : "dark");
};
$("motion").onclick = () => { wave.toggle(); showMotion(); };
wave.watch(showMotion);
let width = innerWidth;
addEventListener("resize", () => { // a phone was turned. Its address bar only changes the height, while somebody scrolls
  if (innerWidth !== width) { width = innerWidth; fit(); }
}, { passive: true });

// A phone takes the microphone away from a page in the background. On a computer, people read from another window.
document.addEventListener("visibilitychange", () => { if (document.hidden && matchMedia("(pointer: coarse)").matches) stop(); });
addEventListener("pagehide", () => {
  if (microphone) release(settings ? "online" : "offline");
  if (state() === "sample") endSample();
});
// The browser asks before it closes the page only if a correction would be lost.
addEventListener("beforeunload", (event) => { if (entries.some(({ corrected, saved }) => corrected && !saved)) event.preventDefault(); });

// ---- The start

const greet = () => say(settings ? "online" : "offline");

for (const item of document.querySelectorAll("[data-icon]")) item.prepend(icon(item.dataset.icon));
$("stack").replaceChildren(...STACK.map((name) => element("span", { textContent: name })));
useTheme(remembered("theme") === "light");
speakLanguage([remembered("page-language"), ...navigator.languages.map((name) => name.slice(0, 2))].find((code) => code in TEXTS) ?? "en");
wave.paint();
try {
  settings = await (await fetch("api/settings")).json();
  maxSeconds = Math.min(LONGEST_SECONDS, settings.max_seconds);
  if (!isServed(speech)) [speech] = settings.languages;
} catch {
  settings = undefined; // recording and listening still work
}
greet();
enter("ready");
