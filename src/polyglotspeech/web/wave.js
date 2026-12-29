// The wave behind the title. It is painted once per size and theme. After that the browser only scales the
// finished picture, which costs a phone almost nothing. It stands still while the page scrolls, while it is not
// visible, for people who prefer less motion, and on modest devices until somebody starts it. While recording it
// also follows the voice on modest devices, up to ten times in a second: it shows that the microphone works.
const PERIOD_MS = 10_000; // of one breath; 15% faster than the 11.5 s of the first design
const COLOURS = ["#1b43f000", "#215eff", "#0cacff", "#74eeff", "#3663ff", "#a778ff", "#804eff", "#196aff", "#0169fc00"];
const SETTLE_MS = 190; // without a scroll event before the wave moves again
const MOMENT = 0.1; // of the curves in the picture
const { sin, cos, abs, PI } = Math;

const modest = (navigator.hardwareConcurrency || 4) <= 4 || (navigator.deviceMemory || 8) <= 4 || !!navigator.connection?.saveData;

/** `recording` and `light` tell the state of the page; `settled` is called when scrolling ends. */
export function createWave(canvas, { recording, light, settled }) {
  const pen = canvas.getContext("2d");
  const lessMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let less = lessMotion.matches; // kept, because Chrome sends no "change" when `matches` was read just before it
  let paused = less || modest;
  let stopped = false; // by the person, with the button
  let width = 0, height = 0, paintedLight;
  let scrolling = false, visible = true, settling, resizing, breath;
  let scale = 1, lastLevel = 0;

  const isStill = () => paused && (stopped || less);

  function curve(x, line, layer) {
    const v = x * 2 * PI, edge = sin(PI * x) ** 1.2;
    const a = sin(v * 2.35 - MOMENT * 0.85 + line * 0.82 + layer * 2.8);
    const b = cos(v * 3.1 + MOMENT * 0.67 + line * 1.7 + layer * 1.5);
    const c = sin(v * 1.65 + MOMENT + line * 2.3), d = line * cos(v * 3 - MOMENT * 0.36 + layer);
    return height * (0.5 + 0.94 * edge * (0.3 * a + 0.12 * b + 0.08 * c + 0.085 * d) * (layer ? 0.72 : 1));
  }

  function draw() {
    const white = light();
    pen.clearRect(0, 0, width, height);
    pen.globalCompositeOperation = white ? "source-over" : "lighter";
    const colours = pen.createLinearGradient(0, 0, width, 0);
    COLOURS.forEach((colour, i) => colours.addColorStop(i / (COLOURS.length - 1), colour));
    pen.strokeStyle = colours;
    pen.fillStyle = colours;
    for (const layer of [0, 1]) {
      for (let i = 0; i < 55; i += modest ? 3 : 2) {
        const line = i / 27 - 1;
        pen.globalAlpha = 0.56 * (layer ? 0.72 : 1) * (0.47 + abs(line) ** 3 * 0.53);
        pen.lineWidth = i === 0 || i === 54 ? 1.55 : 0.88;
        pen.beginPath();
        for (let x = 0; x <= width; x += 6) pen.lineTo(x, curve(x / width, line, layer));
        pen.stroke();
      }
    }
    pen.globalAlpha = white ? 0.55 : 0.88;
    for (let i = 0; i < Math.min(430, width * 0.6); i++) {
      const x = (i * 0.618034 + MOMENT * 0.012) % 1, line = sin(i * 739.8), size = 0.7 + 1.1 * sin(i * 77) ** 8;
      pen.fillRect(x * width, curve(x, line, 0) + sin(i * 182.2 + MOMENT) * cos(i) ** 8 * height * 0.19, size, size);
    }
    pen.globalAlpha = 1;
    pen.globalCompositeOperation = "source-over";
  }

  /** Paints again, but only if the size or the theme is another one. */
  function paint() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || !pen || (w === width && h === height && paintedLight === light())) return;
    width = w;
    height = h;
    paintedLight = light();
    const density = Math.min(devicePixelRatio || 1, modest ? 1 : 1.4, 1800 / width);
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    pen.setTransform(density, 0, 0, density, 0, 0);
    draw();
  }

  /** Moves or rests, as the state of the page asks for. */
  function sync() {
    breath ??= canvas.animate([{ transform: "scale(1,1)" }, { transform: "scale(1.035,.85)" }, { transform: "scale(1,1)" }],
      { iterations: Infinity, duration: PERIOD_MS, easing: "ease-in-out" });
    if (recording()) breath.cancel();
    else if (scrolling || !visible || document.hidden || paused) breath.pause();
    else if (breath.playState !== "running") breath.play();
    if (!recording() || isStill()) {
      canvas.style.transform = "";
      scale = 0.3; // where the next recording begins
    }
  }

  /** While recording, the height follows the voice: `level` from 0 to 1. */
  function follow(level) {
    if (scrolling || !visible || isStill() || document.hidden || !recording()) return;
    const now = performance.now();
    if (now - lastLevel < (modest ? 100 : 60)) return;
    lastLevel = now;
    scale = 0.55 * scale + 0.45 * (0.22 + level * 1.06);
    canvas.style.transform = `scaleY(${scale.toFixed(2)})`;
  }

  addEventListener("scroll", () => {
    if (!scrolling) { scrolling = true; sync(); }
    clearTimeout(settling);
    settling = setTimeout(() => { scrolling = false; paint(); settled(); sync(); }, SETTLE_MS);
  }, { passive: true });
  addEventListener("resize", () => {
    clearTimeout(resizing);
    resizing = setTimeout(() => { if (!scrolling) paint(); }, 180);
  }, { passive: true });
  document.addEventListener("visibilitychange", sync);
  addEventListener("pageshow", sync);
  new IntersectionObserver(([item]) => { visible = item.isIntersecting; sync(); }).observe(canvas);

  return {
    paint, sync, follow,
    get paused() { return paused; },
    toggle() { paused = !paused; stopped = paused; sync(); },
    /** Calls `changed` when the person changes the wish for less motion in the system. */
    watch(changed) { lessMotion.addEventListener("change", () => { less = lessMotion.matches; paused = less || modest; sync(); changed(); }); },
  };
}
