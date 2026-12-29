// Starts a real Chrome with an empty profile and speaks its debugging protocol. No package is needed.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export async function startChrome(path, flags) {
  const profile = mkdtempSync(join(tmpdir(), "polyglotspeech-"));
  const chrome = spawn(path, ["--headless=new", `--user-data-dir=${profile}`, "--remote-debugging-port=0", "--no-first-run", ...flags]);
  const endpoint = await new Promise((done, failed) => {
    let text = "";
    setTimeout(() => failed(new Error(`Chrome did not start: ${text}`)), 60_000).unref();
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

  /** Opens a page. The result runs code in it: `await evaluate("document.title")`. */
  async function open(url) {
    const { result: { targetId } } = await send("Target.createTarget", { url: "about:blank" });
    const { result: { sessionId } } = await send("Target.attachToTarget", { targetId, flatten: true });
    await send("Page.navigate", { url }, sessionId);
    for (let i = 0; i < 200; i++) { // code that runs during the navigation would get no answer
      const { result } = await send("Runtime.evaluate", { expression: "document.readyState + location.href" }, sessionId);
      if (result?.result.value === `complete${url}`) break;
      await new Promise((done) => setTimeout(done, 50));
    }
    const evaluate = async (expression) => {
      const { result } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
      if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
      return result.result.value;
    };
    const picture = async () => Buffer.from((await send("Page.captureScreenshot", { format: "png" }, sessionId)).result.data, "base64");
    const command = (method, params) => send(method, params, sessionId);
    return { evaluate, picture, command };
  }

  async function close() {
    const gone = new Promise((done) => chrome.on("exit", done));
    await send("Browser.close");
    await gone;
    rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
  return { open, close, command: send };
}
