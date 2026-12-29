const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 59; // the server accepts 60
const STEADY_SECONDS = 0.2; // a browser can pause for 0.4 s after the first block, and lose a first word
const TAIL_SECONDS = 0.3; // people press the button during their last word
const MESSAGES = {
  no_text: "Speech was heard, but no words were recognised. Please try again.",
  unconfirmed: "A short sound was heard, but no clear words. Please say it again.",
  short_speech: "Very short. Is this what you said?",
  repetition: "The text repeats itself. Some of it may be invented.",
  too_few_words: "Some words may be missing.",
  too_many_words: "Some words may be invented.",
  other_alphabet: "Is the right language selected?",
};
let microphone; // while recording: { stream, context, blocks, samples }
let address; // of the last recording, for the player

function say(message) { $("status").textContent = message; }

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
  // Without the processing of the browser, as in every test with our own microphones.
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false,
    noiseSuppression: false, autoGainControl: false } });
  const context = new AudioContext();
  try {
    await context.audioWorklet.addModule("capture.js");
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    await context.close();
    throw error;
  }
  const node = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
  microphone = { stream, context, blocks: [], samples: 0 };
  node.port.onmessage = ({ data }) => hear(data);
  context.createMediaStreamSource(stream).connect(node);
}

function hear(block) {
  if (!microphone) return;
  microphone.blocks.push(block);
  microphone.samples += block.length;
  const { sampleRate } = microphone.context;
  if (!microphone.steady && microphone.samples >= STEADY_SECONDS * sampleRate) {
    microphone.steady = true;
    $("record").disabled = false;
    $("record").textContent = "Stop";
    $("record").classList.add("recording");
    say("Speak now.");
  }
  const peak = block.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
  $("level").value = Math.max(peak, $("level").value * 0.95);
  if (microphone.samples >= MAX_SECONDS * sampleRate) stop();
}

async function stop() {
  if ($("record").disabled) return; // it is stopping already
  $("record").disabled = true;
  await new Promise((done) => setTimeout(done, TAIL_SECONDS * 1000));
  const { stream, context, blocks, samples } = microphone;
  microphone = undefined;
  stream.getTracks().forEach((track) => track.stop());
  $("record").classList.remove("recording");
  $("level").value = 0;
  const recording = toWav(blocks, samples, context.sampleRate);
  await context.close();
  if (address) URL.revokeObjectURL(address);
  address = URL.createObjectURL(recording);
  $("playback").src = address;
  await transcribe(recording);
  ready();
}

async function transcribe(recording) {
  say("Transcribing…");
  let answer;
  try {
    const response = await fetch(`api/transcribe?language=${$("language").value}`,
      { method: "POST", headers: { "Content-Type": "audio/wav" }, body: recording });
    answer = await response.json();
  } catch {
    say("The server does not answer. Please try again.");
    return;
  }
  if (answer.error) { say(answer.error); return; }
  if (!answer.speech_found) {
    say("No speech was heard, so nothing was written. Please try again, closer to the microphone.");
    return;
  }
  const notes = answer.warnings.map((warning) => MESSAGES[warning] ?? warning);
  if (answer.uncertain) notes.push("This text is uncertain. Please read it carefully.");
  $("warnings").replaceChildren(...notes.map((note) => Object.assign(document.createElement("li"), { textContent: note })));
  $("text").value = answer.text;
  $("text").lang = $("language").value;
  $("time").textContent = `${answer.audio_seconds} s of audio, transcribed in ${answer.processing_seconds} s`;
  $("result").hidden = false;
  $("result").scrollIntoView({ block: "nearest" });
  say("Done. Please check the text.");
}

function ready() {
  $("record").disabled = false;
  $("record").textContent = "Start speaking";
}

$("record").onclick = async () => {
  if (microphone) { await stop(); return; }
  $("record").disabled = true;
  $("result").hidden = true;
  $("text").value = "";
  $("playback").removeAttribute("src");
  say("Opening the microphone…");
  try {
    await start();
  } catch (error) {
    ready();
    say(error.name === "NotAllowedError" ? "Please allow the microphone for this page." : `The microphone does not work: ${error.message}`);
  }
};

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("text").value);
    say("Copied.");
  } catch {
    $("text").select();
    say("Please copy the marked text with Ctrl+C.");
  }
};

try {
  const languages = await (await fetch("api/languages")).json();
  $("language").append(...languages.map(({ code, name }) => new Option(name, code)));
  if (navigator.mediaDevices && window.AudioWorkletNode) {
    ready();
    say("Press the button and speak.");
  } else {
    say("The microphone needs a current browser and a secure address (https or localhost).");
  }
} catch {
  say("The server does not answer. Please reload the page.");
}
