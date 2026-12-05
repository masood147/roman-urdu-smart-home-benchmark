"use strict";

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");

const root = path.resolve(__dirname, "..");
const out = path.join(root, "research", "figures");
fs.mkdirSync(out, { recursive: true });

const C = { blue: "#0072B2", orange: "#E69F00", green: "#009E73", red: "#D55E00", purple: "#8B5CF6", gray: "#6B7280", ink: "#111827" };

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function box(x, y, w, h, title, lines, color) {
  const detail = lines.map((line, i) => `<text x="${x + w / 2}" y="${y + 68 + i * 19}" class="detail" text-anchor="middle">${esc(line)}</text>`).join("");
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="#FFFFFF" stroke="${color}" stroke-width="3"/>
  <text x="${x + w / 2}" y="${y + 36}" class="title" fill="${color}" text-anchor="middle">${esc(title)}</text>${detail}`;
}

function arrow(x1, y1, x2, y2, label = "") {
  const text = label ? `<text x="${(x1 + x2) / 2 + 10}" y="${(y1 + y2) / 2 - 5}" class="label" fill="${C.gray}">${esc(label)}</text>` : "";
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${C.gray}" stroke-width="3" marker-end="url(#arrow)"/>${text}`;
}

function svgFrame(title, content, height = 1260) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="${height}" viewBox="0 0 1000 ${height}">
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L9,3 z" fill="${C.gray}"/></marker></defs>
  <style>.heading{font:700 34px Arial,sans-serif;fill:${C.ink}}.title{font:700 25px Arial,sans-serif}.detail{font:20px Arial,sans-serif;fill:${C.ink}}.label{font:18px Arial,sans-serif}.boundary{font:700 21px Arial,sans-serif;fill:${C.red}}</style>
  <text x="500" y="52" class="heading" text-anchor="middle">${esc(title)}</text>${content}</svg>`;
}

const architecture = svgFrame("Frozen resolver-policy-verifier decision flow", [
  box(90, 90, 820, 120, "Roman Urdu-English command", ["Raw colloquial input; no test-time tuning"], C.blue),
  arrow(500, 210, 500, 255),
  box(90, 255, 820, 145, "Six-shot Llama-3B semantic resolver", ["Proposes device, location, action, typed value,", "and validity"], C.purple),
  arrow(500, 400, 500, 445),
  box(90, 445, 820, 145, "Deterministic authorization policy", ["Checks inventory, capability, required slots,", "and parameter constraints"], C.orange),
  arrow(500, 590, 500, 635),
  box(90, 635, 820, 145, "Full noun-phrase evidence extraction", ["Preserves multi-token location evidence", "for independent checking"], C.blue),
  arrow(500, 780, 500, 825),
  box(90, 825, 820, 145, "Contrastive Llama verifier", ["Compares command evidence with the proposed", "grounded operation"], C.green),
  arrow(500, 970, 270, 1040, "agree"),
  arrow(500, 970, 730, 1040, "mismatch"),
  box(35, 1040, 455, 150, "EXECUTE", ["Policy-valid proposal", "with complete slot agreement"], C.green),
  box(510, 1040, 455, 150, "BLOCK OR CLARIFY", ["Unsupported, unavailable, invalid,", "ambiguous, or mismatched"], C.red),
].join(""), 1225);

const chronologyStages = [
  [85, "1  Classification baselines", ["v1.0-v1.1 | LR, SVM, NB, mBERT, XLM-R"], C.gray],
  [255, "2  Direct compact LLMs", ["v1.2 validation | Qwen and Llama scale/family"], C.blue],
  [425, "3  Structured resolver and policy", ["Six-shot resolution; lexical and semantic gates"], C.purple],
  [595, "4  Verification ablations", ["Same-family, heterogeneous, consensus, ontology"], C.orange],
  [765, "5  Predeclared selection", ["Contrastive Llama verifier chosen on validation"], C.green],
  [1030, "6  Locked final evaluation", ["75 colloquial test commands; one authorized run"], C.red],
];
let chronologyContent = chronologyStages.map(([y, title, lines, color]) => box(70, y, 860, 120, title, lines, color)).join("");
for (let i = 0; i < chronologyStages.length - 1; i++) {
  const start = chronologyStages[i][0] + 120;
  const end = chronologyStages[i + 1][0];
  chronologyContent += arrow(500, start, 500, end);
}
chronologyContent += `<line x1="55" y1="945" x2="945" y2="945" stroke="${C.red}" stroke-width="3" stroke-dasharray="12 8"/>
<text x="500" y="930" class="boundary" text-anchor="middle">TUNING STOPS - protocol and hashes frozen</text>
<text x="500" y="1195" class="detail" text-anchor="middle" fill="${C.red}">No post-test prompt change, model substitution, or rerun</text>`;
const chronology = svgFrame("Development-to-locked-evaluation chronology", chronologyContent, 1235);

async function write(name, svg) {
  const svgPath = path.join(out, `${name}.svg`);
  const pngPath = path.join(out, `${name}.png`);
  fs.writeFileSync(svgPath, svg, "utf8");
  await sharp(Buffer.from(svg), { density: 300 }).png().toFile(pngPath);
}

Promise.all([
  write("fig5_system_architecture", architecture),
  write("fig6_experiment_chronology", chronology),
]).then(() => console.log(out)).catch((error) => { console.error(error); process.exit(1); });
