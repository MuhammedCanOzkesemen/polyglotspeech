// Sound of the microphone and of files, always as the same thing: { blocks, samples, rate } in mono.
const FILE_BYTES = 30_000_000;
const PATIENCE_MS = 3000; // for the length of a file, before it is decoded
const FILE_RATE = 16_000; // of the models. MP3 and M4A are decoded to it
const RATES = [8_000, 96_000]; // what the server reads

export class FileProblem extends Error {} // its message is the key of a text

export function toWav({ blocks, samples, rate }) {
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  let at = 44;
  for (const block of blocks) {
    for (const value of block) { view.setInt16(at, Math.round(Math.max(-1, Math.min(1, value)) * 32767), true); at += 2; }
  }
  return new Blob([view.buffer], { type: "audio/wav" });
}

/** The length that the browser reads from the start of a file, or NaN. It does not decode the file. */
function announcedSeconds(file) {
  const address = URL.createObjectURL(file), player = new Audio();
  return new Promise((done) => {
    setTimeout(() => done(NaN), PATIENCE_MS); // some phones load nothing before a touch
    player.onloadedmetadata = () => done(player.duration);
    player.onerror = () => done(NaN);
    player.preload = "metadata";
    player.src = address;
  }).finally(() => { player.removeAttribute("src"); URL.revokeObjectURL(address); });
}

/** WAV keeps its own rate, so the server gets every value as it was. Its header has the rate at byte 24. */
function rateOf(content) {
  const view = new DataView(content), name = (at) => String.fromCharCode(...new Uint8Array(content, at, 4));
  if (view.byteLength < 44 || name(0) !== "RIFF" || name(12) !== "fmt ") return FILE_RATE;
  const rate = view.getUint32(24, true);
  return rate >= RATES[0] && rate <= RATES[1] ? rate : FILE_RATE;
}

function isKnown(content) {
  const start = new Uint8Array(content, 0, Math.min(12, content.byteLength)), text = String.fromCharCode(...start);
  return (text.startsWith("RIFF") && text.endsWith("WAVE")) || text.slice(4, 8) === "ftyp" || text.startsWith("ID3")
    || (start[0] === 0xff && (start[1] & 0xe0) === 0xe0); // MP3 without tags
}

/**
 * Reads one WAV, MP3 or M4A in the browser. Only its sound goes on: names, places and pictures in the file do not.
 * @throws {FileProblem}
 */
export async function readFile(files, maxSeconds) {
  const [file] = files;
  if (files.length !== 1 || !file.size || file.size > FILE_BYTES || !/\.(mp3|wav|m4a)$/i.test(file.name)) throw new FileProblem("wrong_file");
  // Hours of quiet speech fit into 30 MB and would need gigabytes when decoded. The announced length is not
  // exact for every MP3, so near the limit the decoded sound decides.
  if (await announcedSeconds(file) > 1.5 * maxSeconds) throw new FileProblem("too_long");
  let sound;
  try {
    const content = await file.arrayBuffer();
    if (!isKnown(content)) throw new Error("another format");
    sound = await new OfflineAudioContext(1, 1, rateOf(content)).decodeAudioData(content);
  } catch {
    throw new FileProblem("unreadable");
  }
  if (sound.duration > maxSeconds) throw new FileProblem("too_long");
  if (!sound.length) throw new FileProblem("unreadable");
  const mono = new Float32Array(sound.length), channels = sound.numberOfChannels;
  for (let c = 0; c < channels; c++) sound.getChannelData(c).forEach((value, i) => { mono[i] += value / channels; });
  return { blocks: [mono], samples: mono.length, rate: sound.sampleRate };
}
