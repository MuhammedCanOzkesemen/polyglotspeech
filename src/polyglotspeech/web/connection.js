// How the page reaches its server. The public demo has its own version of this file (demo/connection.js).

/** The question before the first recording is sent, as a key of texts.js. */
export const CONSENT = "consent";

export const readSettings = async () => (await fetch("api/settings")).json();

/** The answer, or `{ error, code }`. Fails if there is no connection, or if `signal` ends the waiting. */
export async function transcribe(recording, language, signal) {
  const response = await fetch(`api/transcribe?language=${language}`,
    { method: "POST", headers: { "Content-Type": "audio/wav" }, body: recording, signal });
  return response.json();
}
