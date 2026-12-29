// Visitors who wait for the processor must not hold up a visitor with GPU time.
//
//   node tools/check-demo-queue.mjs CHROME ADDRESS RECORDING.wav LANGUAGE
//
// ADDRESS is a demo started with `tools/prepared_demo.py FOLDER refused`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { startChrome } from "./chrome.mjs";
import { toneWav } from "./page-server.mjs";

const [chromePath, address, recording, language] = process.argv.slice(2);
const chrome = await startChrome(chromePath, []);
try {
  const { evaluate } = await chrome.open(address);
  const result = await evaluate(`(async () => {
    const { transcribe } = await import("${address}connection.js");
    const ask = (sound) => transcribe(new Blob([Uint8Array.from(atob(sound), (c) => c.charCodeAt(0))]), "${language}", new AbortController().signal);
    let waiting = 4;
    const speech = "${readFileSync(recording).toString("base64")}";
    const others = Array.from({ length: waiting }, () => ask(speech).then((answer) => { waiting -= 1; return answer.device; }));
    await new Promise((done) => setTimeout(done, 1000));
    const { text } = await ask("${toneWav(0.5).toString("base64")}");
    return { text, waiting, devices: await Promise.all(others) };
  })()`);
  console.log(JSON.stringify(result));
  assert.equal(result.text, "GPU");
  assert.ok(result.waiting >= 2, "the visitor with GPU time had to wait for the processor");
  assert.deepEqual(result.devices, Array(4).fill("CPU"));
  console.log("PASS");
} finally {
  await chrome.close();
}
