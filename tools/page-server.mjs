// Serves the page with prepared answers instead of models, for the checks in real browsers.
import { readFileSync } from "node:fs";
import { createServer } from "node:http";

const web = new URL("../src/polyglotspeech/web/", import.meta.url);
const TYPES = { html: "text/html", js: "text/javascript", css: "text/css" };
const MODELS = { pl: "owner/a-model-v1.0", en: "owner/a-model-v1.0", tr: "owner/a-model-v1.0" };

/** The same policy as the real server, so that a check finds what it would block. */
const POLICY = [...readFileSync(new URL("server.py", web), "utf8").matchAll(/"((?:default-src|media-src)[^"]*)"/g)].map(([, part]) => part).join("");

export const readWeb = (name) => readFileSync(new URL(name, web));
export const readTexts = async () => (await import(`data:text/javascript;base64,${readWeb("texts.js").toString("base64")}`)).TEXTS;

export const ANSWER = { text: "Evet.", speech_found: true, warnings: [], uncertain: false, model: "owner/a-model-v1.0", audio_seconds: 2,
  speech_seconds: 0.8, stage_seconds: { read: 0.01, detect_speech: 0.02, transcribe: 0.4, check: 0.001 } };
export const NEVER = Symbol("no answer");

/**
 * The address is /LONGEST/, where LONGEST is the longest recording in seconds and a key of `prepared`.
 * /40/ has only a model for Turkish, and /0/ has no server behind the page.
 */
export async function servePage(prepared) {
  const received = [];
  const server = createServer(async (request, response) => {
    const [, longest, path] = /^\/(\d+)(\/.*)$/.exec(new URL(request.url, "http://localhost").pathname) ?? [undefined, "0", "/none"];
    if (path.startsWith("/api/") && longest === "0") { request.socket.destroy(); return; }
    if (path === "/api/settings") {
      response.end(JSON.stringify({ languages: longest === "40" ? ["tr"] : Object.keys(MODELS), max_seconds: Number(longest), models: MODELS, device: "A device" }));
      return;
    }
    if (path === "/api/transcribe") {
      const parts = [];
      for await (const part of request) parts.push(part);
      received.push({ url: request.url, type: request.headers["content-type"], body: Buffer.concat(parts) });
      const answer = prepared[longest].shift();
      if (answer !== NEVER) response.end(JSON.stringify(answer));
      return;
    }
    const name = path === "/" ? "index.html" : path.slice(1);
    if (!/^\w+\.(html|js|css)$/.test(name)) { response.statusCode = 404; response.end(); return; }
    response.setHeader("Content-Type", `${TYPES[name.split(".").pop()]}; charset=utf-8`);
    response.setHeader("Content-Security-Policy", POLICY);
    response.end(readWeb(name));
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  return { server, received, address: (longest) => `http://localhost:${server.address().port}/${longest}/` };
}

/** A quiet tone as a WAV file. The channels are different, so that a lost one is noticed. */
export function toneWav(seconds, rate = 16_000, channels = 1) {
  const values = seconds * rate, made = Buffer.alloc(44 + values * channels * 2);
  made.write("RIFF", 0); made.writeUInt32LE(made.length - 8, 4); made.write("WAVEfmt ", 8);
  made.writeUInt32LE(16, 16); made.writeUInt16LE(1, 20); made.writeUInt16LE(channels, 22);
  made.writeUInt32LE(rate, 24); made.writeUInt32LE(rate * channels * 2, 28); made.writeUInt16LE(channels * 2, 32); made.writeUInt16LE(16, 34);
  made.write("data", 36); made.writeUInt32LE(made.length - 44, 40);
  for (let i = 0; i < values; i++) {
    for (let c = 0; c < channels; c++) made.writeInt16LE(Math.round(8000 * Math.sin((i / rate) * 2 * Math.PI * 300 * (c + 1))), 44 + 2 * (i * channels + c));
  }
  return made;
}
