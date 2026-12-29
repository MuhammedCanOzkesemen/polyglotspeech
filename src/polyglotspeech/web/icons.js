// The icons of the page: one path each, on a grid of 24 by 24.
const PATHS = {
  pause: "M8 5v14M16 5v14",
  play: "M6 4l13 8-13 8z",
  stop: "M5 5h14v14H5z",
  mic: "M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 10v2a7 7 0 0 0 14 0v-2 M12 19v3 M9 22h6",
  upload: "M12 16V3m-5 5 5-5 5 5 M4 15v5h16v-5",
  save: "M12 3v12m-5-5 5 5 5-5 M4 16v5h16v-5",
  copy: "M9 9h12v12H9z M15 6V3H3v12h3",
  delete: "M3 6h18M6 6l1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7",
  again: "M20 11a8 8 0 1 0-2.3 6.3M20 4v7h-7",
  text: "M5 4h14M5 9h14M5 14h10M5 19h7",
  chip: "M5 5h14v14H5z M9 9h6v6H9z M2 9h3m-3 6h3m14-6h3m-3 6h3M9 2v3m6-3v3M9 19v3m6-3v3",
  down: "M6 9l6 6 6-6",
  globe: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M2 12h20 M12 2q-9 10 0 20 9-10 0-20",
  sun: "M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  moon: "M20 15A9 9 0 0 1 9 3a9 9 0 1 0 11 12z",
  git: "M9 22v-4c-4 1-4-2-6-2m12 6v-4c0-2-1-2-1-2 4-.5 7-2 7-7 0-1-.5-2-1.6-3 .3-1 .4-2.6-.1-3.8-1 0-2.8.7-4 1.6a15 15 0 0 0-6.6 0c-1.2-.9-3-1.6-4-1.6C3 3.4 3 5 3.4 6 2.5 7 2 8 2 9c0 5 3 6.5 7 7 0 0-1 0-1 2",
};
const FILLED = ["play", "stop"];

const NAMESPACE = "http://www.w3.org/2000/svg";
const part = (name, attributes) => {
  const made = document.createElementNS(NAMESPACE, name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
};

/** A new icon. It takes the colour of the text next to it, and screen readers skip it. */
export function icon(name) {
  const made = part("svg", { "aria-hidden": "true", viewBox: "0 0 24 24", fill: FILLED.includes(name) ? "currentColor" : "none",
    stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round" });
  made.append(part("path", { d: PATHS[name] }));
  return made;
}
