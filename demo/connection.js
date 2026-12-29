// How the page reaches the models in the public demo. ZeroGPU counts the free time of a visitor with
// the help of Gradio's own library, so the page has to use it. It replaces web/connection.js.
import { Client } from "./gradio.js";

export const CONSENT = "consent_demo";

export const readSettings = async () => (await fetch("api/settings")).json();

let client;

function toBase64(recording) {
  return new Promise((done, failed) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result.split(",")[1]);
    reader.onerror = () => failed(reader.error);
    reader.readAsDataURL(recording);
  });
}

export async function transcribe(recording, language, signal) {
  const sound = await toBase64(recording);
  client ??= await Client.connect(new URL(".", location.href).href, { events: ["data", "status"] });
  signal.throwIfAborted();
  const job = client.submit("/transcribe", [sound, language]);
  const stopped = new Promise((_, failed) => signal.addEventListener("abort", () => { job.cancel(); failed(signal.reason); }));
  const answered = (async () => {
    for await (const event of job) {
      if (event.type === "data") return event.data[0];
      if (event.type === "status" && event.stage === "error") {
        if (event.broken || event.session_not_found) client = undefined; // the demo was started again
        return { error: "Gradio could not run it", code: "busy" };
      }
    }
    throw new Error("The connection ended without an answer");
  })();
  return Promise.race([answered, stopped]);
}
