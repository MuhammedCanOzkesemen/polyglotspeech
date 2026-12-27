// A second calculation of the table of the Nano training, from the private rows, and its causes.
//
//     node scripts/nano_result_analysis.mjs ROWS.jsonl OUT.json
//
// On purpose it shares no code with nano_evaluation.py: own word errors, own random numbers.
// It needs nothing but Node.js. ROWS.jsonl holds texts under CC BY-NC-SA 4.0 and stays private;
// OUT.json has numbers only. Everything after `criteria` was thought of after the run and decides
// nothing.

import fs from "node:fs";

const [source, target] = process.argv.slice(2);
const rows = fs.readFileSync(source, "utf8").trim().split("\n").map((line) => JSON.parse(line));
const SYSTEMS = ["start", "trained", "2B"];
const SOUND_CLASSES = ["cough", "sigh", "throat", "sneeze", "laughter", "sniff"]; // 25 of each
const HEARD_SECONDS = 0.06; // the detector alone takes 0.01 s, with the model it is 0.09 or more
const DRAWS = 10_000;

const split = (text) => text.split(/\s+/).filter(Boolean);
const round = (value, digits = 2) => Number(value.toFixed(digits));
const sum = (values) => values.reduce((total, value) => total + value, 0);

function wrongWords(said, written) {
  const [a, b] = [split(said), split(written)];
  let last = [...Array(b.length + 1).keys()];
  a.forEach((word, i) => {
    const next = [i + 1];
    b.forEach((other, j) => {
      next.push(Math.min(last[j + 1] + 1, next[j] + 1, last[j] + (word === other ? 0 : 1)));
    });
    last = next;
  });
  return last[b.length];
}

// xorshift, fixed start
let state = 88172645463325252n;
function random() {
  const mask = (1n << 64n) - 1n;
  state ^= (state << 13n) & mask;
  state ^= state >> 7n;
  state ^= (state << 17n) & mask;
  return Number(state >> 11n) / 2 ** 53;
}

const quantiles = (values) => {
  const sorted = values.sort((x, y) => x - y);
  return [0.025, 0.975].map((q) => round(sorted[Math.floor(q * (sorted.length - 1))]));
};

/** Errors before and after, and 95% intervals drawn over speakers. */
function difference(members, errors = (row, system) => wrongWords(row.said, row[system].text)) {
  const groups = new Map();
  let [better, worse] = [0, 0];
  for (const row of members) {
    const [before, after] = [errors(row, "start"), errors(row, "trained")];
    better += after < before;
    worse += after > before;
    const group = groups.get(row.group) ?? [0, 0, 0];
    [before, after, split(row.said).length].forEach((value, place) => (group[place] += value));
    groups.set(row.group, group);
  }
  const table = [...groups.values()];
  const [before, after, words] = [0, 1, 2].map((place) => sum(table.map((g) => g[place])));
  const [points, fewer] = [[], []];
  for (let draw = 0; draw < DRAWS; draw++) {
    const drawn = [0, 0, 0];
    for (let n = 0; n < table.length; n++) {
      table[Math.floor(random() * table.length)].forEach((value, i) => (drawn[i] += value));
    }
    points.push((100 * (drawn[1] - drawn[0])) / drawn[2]);
    fewer.push(100 * (1 - drawn[1] / drawn[0]));
  }
  return {
    recordings: members.length,
    words,
    wrong: [before, after],
    wer: [round((100 * before) / words), round((100 * after) / words)],
    points: round((100 * (after - before)) / words),
    points_interval: quantiles(points),
    fewer_percent: round(100 * (1 - after / before), 1),
    fewer_interval: quantiles(fewer),
    recordings_better: better,
    recordings_worse: worse,
  };
}

const of = (name) => rows.filter((row) => row.set === name);
const commands = of("commands");
const sounds = of("sounds");
const judged = rows.filter((row) => row.set !== "earlier commands");
const length = (row) => split(row.said).length;
const median = (values) => {
  const sorted = values.sort((x, y) => x - y);
  const half = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(half)] : (sorted[half - 1] + sorted[half]) / 2;
};
const both = (count) => ["start", "trained"].map(count);

// Digits that a model wrote in the commands, as the words that were said. The key is the place of
// the command in the set. Only equal numbers are replaced, for all three systems alike.
const FM = [["101,3", "sto jeden i trzy"], ["101 i 3", "sto jeden i trzy"]];
FM.push(["101 3", "sto jeden trzy"]);
const TV = [["tvn24", "tvn dwadzieścia cztery"], ["24", "dwadzieścia cztery"]];
const [TWENTY_TWO, YEAR] = [
  ["22", "dwudziestego drugiego"],
  ["2017", "dwa tysiące siedemnastego"],
];
const SPOKEN = {
  1: [["21", "dwudziestego pierwszego"], YEAR],
  85: [TWENTY_TWO],
  100: [["10", "dziesiątego"]],
  154: [["15", "piętnastego"]],
  187: [["103", "sto trzy"]],
  196: [["5", "pięć"]],
  219: FM,
  254: [["1", "pierwszego"], YEAR],
  296: [TWENTY_TWO],
  365: [["14", "czternastego"], YEAR],
  381: [["22", "dwudziestej drugiej"]],
  389: [["5", "piątego"]],
  415: FM,
  454: [["7", "siódmego"]],
  468: [["24", "dwudziesty czwarty"]],
  480: [["2", "drugiego"]],
  512: FM,
  575: [["1", "jeden"]],
  605: [["20", "dwudziestego"]],
  720: [["27", "dwudziesty siódmy"]],
  721: [["5", "pięć"]],
  733: [["22", "dwudziestej drugiej"]],
  872: [TWENTY_TWO],
  888: [["15", "piętnastej"], ["5", "piątego"]],
  894: TV,
  906: [["30", "trzydzieści"]],
  974: FM,
  1008: [["21", "dwudziestego pierwszego"], ["10", "dziesiątej"]],
  1055: TV,
  1158: [["15", "piętnastej"]],
  1217: [["1", "pierwszego"]],
  1231: FM,
  1248: FM,
  1351: [["25", "dwudziestym piątym"]],
  1352: [["23", "dwudziestego trzeciego"]],
  1368: FM,
  1371: [["23", "dwudziesty trzeci"]],
  1473: TV,
  1492: [["29", "dwudziestego dziewiątego"]],
  1528: [TWENTY_TWO],
  1530: [["25", "dwudziestego piątego"], ["17", "siedemnastą"]],
  1538: [["14", "czternastego"]],
  1597: [["5", "piątego"]],
  1608: [["3", "trzeciego"]],
  1704: [["10", "dziesiątej"], ["11", "jedenastej"]],
  1727: [["630", "szósta trzydzieści"], ["6 30", "szósta trzydzieści"]],
  1732: [["10", "dziesięć"]],
  1766: [["5 30", "piątej trzydzieści"]],
  1804: FM,
  1834: [["4", "czwartego"], ["2", "drugiej"]],
  1844: [["20", "dwudziestego"]],
  1860: [["6", "szóstego"], ["11", "jedenastej"]],
};
const place = new Map(commands.map((row, number) => [row, number]));
const spoken = (row, system) => {
  let text = ` ${row[system].text} `;
  for (const [digits, words] of SPOKEN[place.get(row)] ?? []) {
    text = text.split(` ${digits} `).join(` ${words} `);
  }
  return wrongWords(row.said, text);
};
const plain = (row, system) => wrongWords(row.said, row[system].text);
const lengths = { "1 to 3 words": [1, 3], "4 to 5 words": [4, 5], "6 or more words": [6, 999] };
const newLoop = (row) => row.trained.loop && !row.start.loop;
const short = commands.filter((row) => row.short);
const repaired = short.filter((row) => plain(row, "trained") < plain(row, "start"));

const result = {
  criteria: {
    commands: difference(commands),
    "short commands": difference(short),
    "nothing written": both((s) => short.filter((row) => !row[s].text).length),
    ...Object.fromEntries(
      ["sentences", "books", "telephone", "English"].map((name) => [name, difference(of(name))]),
    ),
    "text for sounds": both((s) => sounds.filter((row) => row[s].text).length),
    "new loops": judged.filter(newLoop).length,
    "median seconds": both((s) => round(median(judged.map((row) => row[s].seconds)), 3)),
  },
  commands_by_length: Object.fromEntries(
    Object.entries(lengths).map(([name, [least, most]]) => {
      const members = commands.filter((row) => length(row) >= least && length(row) <= most);
      const totals = (errors) => SYSTEMS.map((s) => sum(members.map((row) => errors(row, s))));
      const wrong = { wrong: totals(plain), wrong_numbers_as_words: totals(spoken) };
      return [name, { recordings: members.length, ...wrong }];
    }),
  ),
  numbers: {
    commands_with_digits: SYSTEMS.map((s) => commands.filter((r) => /\d/.test(r[s].text)).length),
    wrong: SYSTEMS.map((s) => sum(commands.map((row) => plain(row, s)))),
    wrong_numbers_as_words: SYSTEMS.map((s) => sum(commands.map((row) => spoken(row, s)))),
    difference_numbers_as_words: difference(commands, spoken),
  },
  short_commands: {
    better: repaired.length,
    better_and_equal_to_2B: repaired.filter((r) => r.trained.text === r["2B"].text).length,
    speakers_better: new Set(repaired.map((row) => row.group)).size,
    exactly_right: SYSTEMS.map((s) => short.filter((row) => plain(row, s) === 0).length),
  },
  sounds: {
    heard_by_the_model: sounds.filter((row) => row.trained.seconds > HEARD_SECONDS).length,
    text_disappeared: sounds.filter((row) => row.start.text && !row.trained.text).length,
    by_class: Object.fromEntries(
      [...SOUND_CLASSES, "empty room"].map((name, number) => {
        const members = sounds.slice(25 * number, name === "empty room" ? undefined : 25 * number + 25);
        const heard = members.filter((row) => row.trained.seconds > HEARD_SECONDS).length;
        const text = both((s) => members.filter((row) => row[s].text).length);
        return [name, { recordings: members.length, heard, text, new_loops: members.filter(newLoop).length }];
      }),
    ),
  },
  loops_in_speech: {
    recordings: judged.length - sounds.length,
    loops: both((s) => judged.filter((row) => row.set !== "sounds" && row[s].loop).length),
    new: judged.filter((row) => row.set !== "sounds" && newLoop(row)).length,
  },
};
fs.writeFileSync(target, JSON.stringify(result, null, 1) + "\n");
