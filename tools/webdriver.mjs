// Drives a real browser through its own WebDriver, so no package is needed.
import { spawn } from "node:child_process";

const PORT = 4567;
const DRIVERS = {
  safari: ["safaridriver", ["-p", PORT], { browserName: "Safari" }],
  iphone: ["safaridriver", ["-p", PORT], { browserName: "Safari", platformName: "iOS", "safari:useSimulator": true, "safari:deviceType": "iPhone" }],
  firefox: ["geckodriver", ["--port", PORT], { browserName: "firefox", "moz:firefoxOptions": { args: ["-headless"],
    prefs: { "media.navigator.streams.fake": true, "media.navigator.permission.disabled": true, "media.autoplay.default": 0 } } }],
};

/** Starts safari, iphone or firefox. `ask` sends one command to it. */
export async function startBrowser(browser) {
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
  async function close() {
    if (session) await ask("DELETE", "").catch(() => {});
    driver.kill();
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
  } catch (error) {
    await close();
    throw error;
  }
  return { ask, close };
}
