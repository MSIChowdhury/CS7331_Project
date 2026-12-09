// BMQ 10-minute talk (academic-pptx plan, 2026-12-08). Every number comes from the report's own sources:
//   teaser ms:      experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_results.json (X3h frame ms)
//   stage shares:   experiments/phase_b/2026-11-0*/summary/summary.json (FP4 group, FP16* vs FP4)
//   break-even:     experiments/phase_b/2026-11-16-fp4-breakeven (confirm-*.json, shapes-*.json, prediction.json)
//   accuracy:       results/tables/final_results_accuracy.tex;  control: report Table 5 / Section 7
//   X4 CUTLASS:     experiments/phase_b/2026-12-07-open/open_results.json
// Data was dumped once with the report's render helpers into slides/data.json.
// Build: NODE_PATH=~/.npm-global/lib/node_modules node slides/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const SKILL = fs.readdirSync(path.join(process.env.HOME, ".claude/skills/synced"))
  .map(d => path.join(process.env.HOME, ".claude/skills/synced", d, "pptx/scripts/apply_theme.js")).find(fs.existsSync);
const { applyTheme } = require(SKILL);

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "data.json"), "utf8"));
const OUT = path.join(HERE, "BMQ_talk.pptx");

const NAVY = "1F4E79", BLUE = "2E75B6", ALERT = "C55A11", BODY = "2D2D2D", MUTED = "6B6B6B";
const TINT = "DEEAF6", ALERT_TINT = "FBE5D6", G1 = "D9D9D9", G2 = "A6A6A6", G3 = "7F7F7F", WHITE = "FFFFFF";
const FONT = "Calibri";
const THEME = {
  name: "BMQ academic", headFontFace: FONT, bodyFontFace: FONT,
  colors: { dk1: "000000", lt1: "FFFFFF", dk2: NAVY, lt2: "F2F2F2", accent1: NAVY, accent2: BLUE, accent3: ALERT,
            accent4: G3, accent5: G2, accent6: G1, hlink: BLUE, folHlink: NAVY },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.author = "MD Sameer Iqbal Chowdhury";
pres.title = "Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection Pipelines on Blackwell GPUs";

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.22, w: 9.0, h: 0.85, fontFace: FONT,
    fontSize: 24, bold: true, color: NAVY, valign: "top", align: "left", margin: 0 }, text: "" } }],
  slideNumber: { x: 9.1, y: 5.22, w: 0.45, h: 0.3, fontFace: FONT, fontSize: 11, color: MUTED, align: "right" },
});
pres.defineSlideMaster({ title: "TITLE_WHITE", background: { color: WHITE }, objects: [] });

// ---------- helpers ----------
let shapeId = 0;
const nm = p => `${p}-${++shapeId}`;
function txt(s, text, o) {
  s.addText(text, { isTextBox: true, fontFace: FONT, color: BODY, margin: 0, valign: "top", objectName: nm("text"), ...o });
}
function box(s, x, y, w, h, text, o = {}) {
  const { fill = TINT, line = BLUE, lw = 1, color = BODY, size = 16, bold = false, dash, radius = 0.06, align = "center" } = o;
  s.addText(text, {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: radius, x, y, w, h, fill: { color: fill },
    line: { color: line, width: lw, dashType: dash || "solid" }, fontFace: FONT, fontSize: size, bold, color, align,
    valign: "middle", margin: 3, objectName: nm("box"),
  });
}
function rect(s, x, y, w, h, fill, o = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: fill, transparency: o.tr || 0 },
    line: o.line ? { color: o.line, width: o.lw || 1, dashType: o.dash || "solid" } : { type: "none" }, objectName: nm("rect") });
}
function arrow(s, x1, y1, x2, y2, o = {}) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
    h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || G3, width: o.w || 1.5, dashType: o.dash || "solid", endArrowType: o.noHead ? undefined : "triangle" },
    objectName: nm("arrow") });
}
function line(s, x1, y1, x2, y2, o = {}) { arrow(s, x1, y1, x2, y2, { ...o, noHead: true }); }
function dot(s, cx, cy, r, fill, o = {}) {
  s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r,
    fill: o.hollow ? { color: WHITE } : { color: fill }, line: { color: o.lineColor || fill, width: 1 }, objectName: nm("dot") });
}
function foot(s, text) { txt(s, text, { x: 0.5, y: 5.2, w: 8.5, h: 0.32, fontSize: 12, color: MUTED, valign: "bottom" }); }
function slide(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
const CONFIGS = [["pointpillars_kitti", "PointPillars / KITTI"], ["second_kitti", "SECOND / KITTI"],
                 ["pointpillars_nuscenes", "PointPillars / nuScenes"], ["dsvt_kitti", "DSVT / KITTI"]];
const AXIS_LBL = { fontFace: FONT, fontSize: 13, color: MUTED };

// ---------- 0. Title (white, black text, no accents) ----------
{
  const s = pres.addSlide({ masterName: "TITLE_WHITE" });
  txt(s, "Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection Pipelines on Blackwell GPUs",
      { x: 0.7, y: 1.05, w: 8.6, h: 1.6, fontSize: 30, bold: true, color: "000000", valign: "bottom" });
  txt(s, "Does a 4-bit backbone make a LiDAR detector faster?", { x: 0.7, y: 2.8, w: 8.6, h: 0.45, fontSize: 20, italic: true, color: "000000" });
  txt(s, [{ text: "MD Sameer Iqbal Chowdhury", options: { bold: true, breakLine: true } },
          { text: "Department of Computer Science, Texas State University", options: { breakLine: true } },
          { text: "CS7331 Final Presentation  ·  December 2026" }],
      { x: 0.7, y: 3.55, w: 8.6, h: 1.0, fontSize: 16, color: "000000", paraSpaceAfter: 2 });
  s.addNotes("Title. One sentence: we ask whether running the backbone in fewer bits makes the whole LiDAR detector faster on a Blackwell GPU.");
}

// ---------- 1. Motivation: pipeline ----------
{
  const s = slide("Blackwell multiplies FP4 about 3× faster than FP16, so a 4-bit backbone should speed up a 100 ms LiDAR frame",
    "Situation. A detector has four stages. New GPUs multiply 4-bit numbers about 3 times faster than 16-bit, and Point4bit showed 4-bit LiDAR detectors keep most accuracy. Nobody measured whether the whole frame gets faster. ~50 s.");
  const y = 2.05, h = 0.95;
  const stages = [["LiDAR\npoint cloud", 0.5, 1.2], ["Preprocess\n(pillars / voxels)", 2.0, 1.65], ["Encoder\n(features on a grid)", 3.95, 1.65],
                  ["Backbone\n(CNN / transformer)", 5.9, 1.65], ["Head + NMS\n(boxes)", 7.85, 1.65]];
  stages.forEach(([t, x, w], i) => {
    const hi = i === 3;
    box(s, x, y, w, h, t, { fill: i === 0 ? WHITE : hi ? ALERT_TINT : TINT, line: hi ? ALERT : i === 0 ? G2 : BLUE,
      lw: hi ? 2.25 : 1, size: 15, bold: hi, dash: i === 0 ? "dash" : undefined });
    if (i) arrow(s, stages[i - 1][1] + stages[i - 1][2] + 0.02, y + h / 2, x - 0.03, y + h / 2);
  });
  // frame bracket over the four stages
  line(s, 2.0, 1.72, 9.5, 1.72, { color: NAVY, w: 1.25 });
  line(s, 2.0, 1.72, 2.0, 1.9, { color: NAVY, w: 1.25 }); line(s, 9.5, 1.72, 9.5, 1.9, { color: NAVY, w: 1.25 });
  txt(s, "one frame: at most 100 ms at 10 Hz", { x: 2.0, y: 1.33, w: 7.5, h: 0.34, fontSize: 16, color: NAVY, align: "center", bold: true });
  // callout under backbone
  arrow(s, 6.72, 3.55, 6.72, 3.05, { color: ALERT, w: 1.5 });
  box(s, 5.3, 3.6, 4.2, 0.85, "FP16 → FP4: multiplies ≈ 3× faster [1]\nso the frame should get faster?", { fill: WHITE, line: ALERT, size: 16, color: BODY });
  txt(s, [{ text: "4-bit LiDAR detectors keep most of their accuracy [2]", options: { bullet: true, breakLine: true } },
          { text: "Untested: does the whole frame get faster?", options: { bullet: true, bold: true } }],
      { x: 0.5, y: 3.55, w: 4.5, h: 1.2, fontSize: 18, paraSpaceAfter: 6 });
  foot(s, "[1] NVIDIA, RTX Blackwell Architecture, 2025   [2] Wang et al., Point4bit, NeurIPS 2025   [3] OpenPCDet, 2020");
}

// ---------- 2. Two obstacles + RQs ----------
{
  const s = slide("Two things can block the gain: Amdahl's law and the cost of converting data to FP4",
    "Complication. Left: only the backbone shrinks, so the frame shrinks by much less. Right: before an FP4 layer multiplies, its input must be packed into 4-bit values and scales, a separate memory pass. Then the three research questions. ~50 s.");
  txt(s, "1   Amdahl's law [4]", { x: 0.5, y: 1.2, w: 4.3, h: 0.36, fontSize: 20, bold: true, color: BLUE });
  // FP16 frame bar
  const bx = 0.5, other = 2.2, bb = 1.8;
  txt(s, "FP16", { x: bx, y: 1.68, w: 1.0, h: 0.3, fontSize: 14, color: MUTED });
  rect(s, bx, 1.98, other, 0.42, G1); rect(s, bx + other, 1.98, bb, 0.42, BLUE);
  txt(s, "other stages", { x: bx, y: 1.98, w: other, h: 0.42, fontSize: 14, align: "center", valign: "middle" });
  txt(s, "backbone", { x: bx + other, y: 1.98, w: bb, h: 0.42, fontSize: 14, align: "center", valign: "middle", color: WHITE });
  txt(s, "FP4, backbone 3× faster", { x: bx, y: 2.55, w: 3.2, h: 0.3, fontSize: 14, color: MUTED });
  rect(s, bx, 2.85, other, 0.42, G1); rect(s, bx + other, 2.85, bb / 3, 0.42, BLUE);
  rect(s, bx + other + bb / 3, 2.85, bb * 2 / 3, 0.42, WHITE, { line: ALERT, dash: "dash", lw: 1.25 });
  txt(s, "saved", { x: bx + other + bb / 3, y: 2.85, w: bb * 2 / 3, h: 0.42, fontSize: 14, color: ALERT, align: "center", valign: "middle" });
  txt(s, "frame speedup  S = 1 / ((1 − f) + f / s)", { x: bx, y: 3.38, w: 4.3, h: 0.3, fontSize: 15, italic: true });
  // packing toll
  txt(s, "2   Packing toll [5]", { x: 5.2, y: 1.2, w: 4.3, h: 0.36, fontSize: 20, bold: true, color: BLUE });
  box(s, 5.2, 1.95, 1.2, 0.85, "FP32\nactivations", { fill: WHITE, line: G2, size: 14 });
  box(s, 6.75, 1.95, 1.25, 0.85, "pack\n(4-bit + scales)", { fill: ALERT_TINT, line: ALERT, lw: 1.75, size: 14, bold: true });
  box(s, 8.35, 1.95, 1.15, 0.85, "FP4\nmultiply", { fill: TINT, line: BLUE, size: 14 });
  arrow(s, 6.42, 2.37, 6.72, 2.37); arrow(s, 8.02, 2.37, 8.32, 2.37);
  txt(s, "extra pass through memory before every layer", { x: 5.2, y: 2.92, w: 4.3, h: 0.3, fontSize: 14, color: ALERT, align: "center" });
  txt(s, "16 values share one 8-bit scale", { x: 5.2, y: 3.25, w: 4.3, h: 0.3, fontSize: 14, color: MUTED, align: "center" });
  // research questions
  const rq = [["RQ1", "Does a low-precision backbone speed up the detector, and does the bottleneck move?"],
              ["RQ2", "What limits the speedup, and can we remove it?"],
              ["RQ3", "With precision fixed, can per-frame control save more time?"]];
  rq.forEach(([k, q], i) => {
    const x = 0.5 + i * 3.05;
    box(s, x, 3.85, 2.85, 1.2, "", { fill: TINT, line: TINT });
    txt(s, [{ text: k + "  ", options: { bold: true, color: NAVY } }, { text: q }], { x: x + 0.12, y: 3.92, w: 2.62, h: 1.08, fontSize: 15, valign: "middle" });
  });
  foot(s, "[4] Amdahl, AFIPS 1967   [5] NVIDIA Research, \"Pushing Intelligence to 4-bit\"");
}

// ---------- 3. Study design ----------
{
  const s = slide("We measured four detectors at five precisions and wrote every prediction down before measuring",
    "Method. Four OpenPCDet detectors: PointPillars on KITTI is the reference; the others change the backbone density, the backbone type, or the dataset. Five backbone precisions. Each stage's cost = frame time minus frame time with that stage replaced by its saved output. Predictions logged first; failures reported. ~40 s.");
  const gx = 0.5, gy = 1.35, nameW = 2.75, cw = 0.6, rh = 0.66;
  const precs = ["FP16", "BF16", "FP8", "INT8", "FP4"];
  precs.forEach((p, j) => txt(s, p, { x: gx + nameW + j * cw, y: gy, w: cw, h: 0.32, fontSize: 14, bold: true, align: "center", color: p === "FP4" ? ALERT : NAVY }));
  const rows = [["PointPillars / KITTI [6][9]", "reference: dense 2D CNN"], ["SECOND / KITTI [7]", "sparse 3D CNN"],
                ["PointPillars / nuScenes [10]", "different dataset"], ["DSVT / KITTI [8]", "sparse transformer"]];
  rows.forEach(([n, tag], i) => {
    const y = gy + 0.4 + i * rh;
    rect(s, gx, y, nameW + 5 * cw, rh - 0.08, i % 2 ? WHITE : "F2F2F2");
    txt(s, [{ text: n, options: { bold: true, breakLine: true } }, { text: tag, options: { color: MUTED, fontSize: 12 } }],
        { x: gx + 0.08, y: y + 0.03, w: nameW - 0.1, h: rh - 0.12, fontSize: 14, valign: "middle" });
    precs.forEach((p, j) => dot(s, gx + nameW + j * cw + cw / 2, y + (rh - 0.08) / 2, 0.09, p === "FP4" ? ALERT : BLUE));
  });
  txt(s, "20 detector × precision cells, 200 frames each; accuracy on full validation sets",
      { x: gx, y: gy + 0.45 + 4 * rh, w: nameW + 5 * cw, h: 0.5, fontSize: 13, color: MUTED });
  // protocol flow
  const fx = 6.55, fw = 2.95;
  const steps = [["1  Write prediction first", "dated log, failures reported"], ["2  Time every stage", "warm-up 10, time 100, median"],
                 ["3  Final check", "3 days × 3 sessions, clock locked; sign must hold every day"]];
  steps.forEach(([a, b], i) => {
    const y = 1.35 + i * 1.15;
    box(s, fx, y, fw, 0.9, "", { fill: i === 0 ? ALERT_TINT : TINT, line: i === 0 ? ALERT : BLUE });
    txt(s, [{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { fontSize: 13, color: MUTED } }],
        { x: fx + 0.12, y: y + 0.05, w: fw - 0.24, h: 0.8, fontSize: 15, valign: "middle" });
    if (i) arrow(s, fx + fw / 2, y - 0.24, fx + fw / 2, y - 0.02);
  });
  txt(s, "RTX 5080 · CUDA 12.8 · one GPU", { x: fx, y: 4.72, w: fw, h: 0.3, fontSize: 11, color: MUTED });
  foot(s, "[6] Lang et al. 2019  [7] Yan et al. 2018  [8] Wang et al. 2023  [9] Geiger et al. 2012  [10] Caesar et al. 2020");
}

// ---------- 4a. The rule in one picture (toll vs saving) ----------
{
  const s = slide("The rule in one picture: converting to FP4 is a fixed toll per value, and the saving grows with layer width",
    "The core idea, in plain words, ~40 s. Think of a toll road. Before an FP4 layer can multiply, every input value must be converted, packed, into 4-bit numbers: a fixed toll per value, about 4.6 bytes of memory traffic. What FP4 saves is multiplication time, and the number of multiplications per input value grows with how many output channels the layer has, its width. Narrow layer: the toll is bigger than the saving, FP4 loses. Wide layer: the saving wins. The crossing point is the break-even width, about 355 channels by the formula, 436 to 859 measured. LiDAR layers have 16 to 256 channels, left of the crossing. Language-model layers have thousands, right of it, which is why FP4 works there. Batching more frames does not help: it adds more values to convert and more work in the same proportion.");
  const X0 = 0.8, W = 5.2, Y0 = 4.35, H = 2.75, NMAX = 1024;
  const px = n => X0 + n / NMAX * W, toll = 0.9, slope = toll / 355, py = v => Y0 - v / 2.2 * H;
  rect(s, px(16), Y0 - H, px(256) - px(16), H, ALERT_TINT);
  txt(s, "LiDAR layers\n16–256 channels", { x: px(16) + 0.04, y: Y0 - H + 0.05, w: 1.4, h: 0.5, fontSize: 13, bold: true, color: ALERT });
  line(s, X0, Y0, X0 + W, Y0, { color: G2, w: 1 }); line(s, X0, Y0 - H, X0, Y0, { color: G2, w: 1 });
  line(s, X0, py(toll), X0 + W, py(toll), { color: ALERT, w: 3 });
  line(s, X0, py(0), px(2.2 / slope), py(2.2), { color: BLUE, w: 3 });
  dot(s, px(355), py(toll), 0.09, NAVY);
  line(s, px(355), py(toll) + 0.1, px(355), Y0, { color: NAVY, w: 1, dash: "dash" });
  txt(s, "break-even\n≈ 355 (formula), 436–859 measured", { x: px(355) - 0.2, y: Y0 + 0.05, w: 2.6, h: 0.45, fontSize: 12, color: NAVY, bold: true });
  txt(s, "toll: pack each input value (fixed)", { x: px(640), y: py(toll) + 0.06, w: 2.4, h: 0.28, fontSize: 13, color: ALERT, bold: true });
  txt(s, "saving: multiplications avoided\n(grow with width)", { x: px(300), y: py(2.15), w: 1.9, h: 0.5, align: "right", fontSize: 13, color: BLUE, bold: true });
  txt(s, "FP4 loses", { x: px(30), y: py(toll) + 0.15, w: 1.2, h: 0.3, fontSize: 14, bold: true, color: ALERT });
  txt(s, "FP4 wins", { x: px(700), y: py(toll) - 0.45, w: 1.2, h: 0.3, fontSize: 14, bold: true, color: BLUE });
  txt(s, "layer width (output channels) →", { x: X0, y: Y0 + 0.5, w: W, h: 0.28, fontSize: 13, color: MUTED, align: "right" });
  txt(s, "time per input value ↑", { x: X0 - 0.3, y: Y0 - H - 0.32, w: 2.5, h: 0.28, fontSize: 13, color: MUTED });
  box(s, 6.4, 1.35, 3.1, 1.25, "Like a toll road: a fixed toll per car is worth paying only if the trip is long enough",
      { fill: WHITE, line: G2, size: 15 });
  txt(s, [{ text: "Narrow LiDAR layers: toll > saving", options: { bullet: true, breakLine: true } },
          { text: "Wide language-model layers (thousands of channels): saving > toll [5]", options: { bullet: true, breakLine: true } },
          { text: "More frames per batch can't help: toll and saving grow together", options: { bullet: true } }],
      { x: 6.4, y: 2.8, w: 3.1, h: 2.2, fontSize: 15, paraSpaceAfter: 6 });
  foot(s, "Break-even N∞ = b / (2B (1/P16 − 1/P4)): b bytes per packed value, B bandwidth, P throughput   [5] NVIDIA Research");
}

// ---------- 5. RQ2 break-even ----------
{
  const s = slide("The evidence: FP4 wins only above ~440–860 channels, and almost every real LiDAR layer sits where it loses",
    "Now the evidence for the rule, ~60 s. Each dot is a real backbone layer: FP4 (pack + multiply) speedup over FP16. Grey line: our model t = c + max(bytes/B, flops/P), fitted per kernel. Packing moves a fixed 4.56 bytes per input value, while the multiply savings grow with output width N. Break-even 436-859 channels. LiDAR layers sit in the shaded band where FP4 loses. ~75 s.");
  const X0 = 1.0, W = 5.0, Y1 = 1.45, H = 3.05; // plot box
  const px = n => X0 + (Math.log2(n) - 4) / 8 * W, py = v => Y1 + H - (Math.log2(v) + 3) / 5 * H;
  rect(s, px(16), Y1, px(256) - px(16), H, ALERT_TINT);
  txt(s, "LiDAR backbone layers\n16–256 channels", { x: px(16) + 0.05, y: Y1 + 0.05, w: 2.3, h: 0.5, fontSize: 13, color: ALERT, bold: true });
  rect(s, px(436), Y1, px(859) - px(436), H, "EDEDED");
  txt(s, "break-even\n436–859", { x: px(436) - 0.15, y: Y1 + 0.05, w: px(859) - px(436) + 0.3, h: 0.45, fontSize: 12, color: BODY, align: "center" });
  [16, 32, 64, 128, 256, 512, 1024, 2048, 4096].forEach(n => txt(s, String(n), { x: px(n) - 0.3, y: Y1 + H + 0.04, w: 0.6, h: 0.24, ...AXIS_LBL, align: "center" }));
  [[0.125, "⅛×"], [0.25, "¼×"], [0.5, "½×"], [1, "1×"], [2, "2×"], [4, "4×"]].forEach(([v, l]) =>
    txt(s, l, { x: X0 - 0.5, y: py(v) - 0.12, w: 0.42, h: 0.24, ...AXIS_LBL, align: "right" }));
  line(s, X0, Y1 + H, X0 + W, Y1 + H, { color: G2, w: 1 }); line(s, X0, Y1, X0, Y1 + H, { color: G2, w: 1 });
  line(s, X0, py(1), X0 + W, py(1), { color: BODY, w: 1, dash: "dash" });
  txt(s, "FP4 faster ↑", { x: X0 + W - 1.3, y: py(1) - 0.3, w: 1.25, h: 0.24, fontSize: 12, color: MUTED, align: "right" });
  txt(s, "FP16 faster ↓", { x: X0 + W - 1.3, y: py(1) + 0.05, w: 1.25, h: 0.24, fontSize: 12, color: MUTED, align: "right" });
  const m = D.model1152.filter(([n, v]) => n >= 16 && n <= 4096 && v <= 4);
  for (let i = 1; i < m.length; i++) line(s, px(m[i - 1][0]), py(m[i - 1][1]), px(m[i][0]), py(m[i][1]), { color: G3, w: 2 });
  const seen = new Set();
  Object.values(D.lidar_pts).flat().forEach(([n, v]) => {
    const k = n + ":" + v.toFixed(2); if (seen.has(k) || v < 0.125) return; seen.add(k);
    dot(s, px(n), py(v), 0.045, BLUE);
  });
  D.held.filter(h => h[1] === 1152).forEach(([n, , v]) => dot(s, px(n), py(v), 0.06, NAVY, { hollow: true, lineColor: NAVY }));
  txt(s, "GEMM output width N (channels, log scale)", { x: X0, y: Y1 + H + 0.3, w: W, h: 0.26, fontSize: 13, color: MUTED, align: "center" });
  // legend + interpretation
  dot(s, 6.45, 1.6, 0.06, BLUE); txt(s, "real LiDAR layer", { x: 6.6, y: 1.47, w: 2.6, h: 0.26, fontSize: 14 });
  dot(s, 6.45, 1.92, 0.07, NAVY, { hollow: true }); txt(s, "new test shape (K = 1152)", { x: 6.6, y: 1.79, w: 2.9, h: 0.26, fontSize: 14 });
  line(s, 6.35, 2.24, 6.55, 2.24, { color: G3, w: 2 }); txt(s, "our model", { x: 6.6, y: 2.11, w: 2.6, h: 0.26, fontSize: 14 });
  txt(s, [{ text: "FP4 multiply alone: 2.7–3.4× faster", options: { bullet: true, breakLine: true } },
          { text: "Packing: 30–37% of FP4 backbone GPU time", options: { bullet: true, breakLine: true } },
          { text: "95–100% of each detector's multiply time is on layers where FP4 loses", options: { bullet: true, breakLine: true } },
          { text: "Model picked the winner on 30/30 new shapes", options: { bullet: true } }],
      { x: 6.35, y: 2.55, w: 3.15, h: 2.3, fontSize: 16, paraSpaceAfter: 6 });
  foot(s, "Model: t = c + max(bytes/B, flops/P), roofline-style [11]; sign right on 30/30 new shapes   [11] Williams et al., CACM 2009");
}

// ---------- 5b. The rule is general ----------
{
  const s = slide("The rule is not a quirk of our setup: it moves with the GPU, and it holds for 43 detectors and for INT8 and FP8",
    "Three checks, ~70 s. Left: we have one GPU, so we made it behave like a different one. Halving its memory speed should make the toll twice as expensive, so the break-even width should roughly double. The model, rescaled before measuring, said x2.27; we measured x2.40 on deep layers. Middle: are our four detectors special? We built all 43 LiDAR detectors in OpenPCDet: 96% of their 1,399 layers have 256 channels or fewer, 93% by weight. Right: INT8 and FP8 also need a conversion pass, and they too break even far above LiDAR widths. Honest part: the model's exact times were off by up to a third, and it overshot the shift on shallow layers, so it is a guide to the break-even width, not a stopwatch.");
  const top = 1.3;
  // panel 1: memory halved
  txt(s, "1  Halve the memory speed", { x: 0.5, y: top, w: 2.9, h: 0.3, fontSize: 15, bold: true, color: NAVY });
  const base = 4.15, sc = 1.8 / 1051;
  [["normal", 439, BLUE], ["half memory\nbandwidth", 1051, ALERT]].forEach(([l, v, c], i) => {
    const x = 0.75 + i * 1.3;
    rect(s, x, base - v * sc, 0.8, v * sc, c);
    txt(s, String(v), { x: x - 0.1, y: base - v * sc - 0.28, w: 1.0, h: 0.26, fontSize: 14, bold: true, align: "center" });
    txt(s, l, { x: x - 0.3, y: base + 0.04, w: 1.4, h: 0.45, fontSize: 12, align: "center", color: MUTED });
  });
  line(s, 0.6, base, 3.2, base, { color: G2, w: 1 });
  txt(s, "break-even width (channels)", { x: 0.5, y: top + 0.32, w: 2.9, h: 0.26, fontSize: 12, color: MUTED });
  txt(s, "×2.40 measured\n×2.27 predicted", { x: 0.5, y: base + 0.5, w: 2.9, h: 0.45, fontSize: 14, bold: true, color: ALERT, align: "center" });
  // panel 2: census
  txt(s, "2  All 43 LiDAR detectors [3]", { x: 3.6, y: top, w: 2.9, h: 0.3, fontSize: 15, bold: true, color: NAVY });
  txt(s, "96%", { x: 3.6, y: 1.8, w: 2.9, h: 0.8, fontSize: 48, bold: true, color: ALERT, align: "center" });
  txt(s, "of 1,399 layers have ≤ 256 channels", { x: 3.6, y: 2.6, w: 2.9, h: 0.3, fontSize: 14, align: "center" });
  rect(s, 3.75, 3.05, 2.6 * 0.964, 0.38, ALERT); rect(s, 3.75 + 2.6 * 0.964, 3.05, 2.6 * 0.036, 0.38, G2);
  txt(s, [{ text: "93% by weight", options: { bullet: true, breakLine: true } },
          { text: "35 of 43 have no layer wider than 256", options: { bullet: true } }],
      { x: 3.65, y: 3.6, w: 2.9, h: 0.9, fontSize: 14, paraSpaceAfter: 4 });
  // panel 3: formats on a log number line
  txt(s, "3  INT8 and FP8 too", { x: 6.7, y: top, w: 2.8, h: 0.3, fontSize: 15, bold: true, color: NAVY });
  const LX = 7.35, LW = 2.15, lx = n => LX + (Math.log2(n) - 4) / 6 * LW; // 16..1024
  rect(s, lx(16), 1.75, lx(256) - lx(16), 2.2, ALERT_TINT);
  txt(s, "LiDAR", { x: lx(16), y: 1.77, w: lx(256) - lx(16), h: 0.26, fontSize: 12, bold: true, color: ALERT, align: "center" });
  [["FP4", 436, 859], ["INT8", 391, 469], ["FP8", 281, 758]].forEach(([f, a, b], i) => {
    const y = 2.2 + i * 0.55;
    rect(s, lx(a), y, lx(b) - lx(a), 0.3, i ? NAVY : BLUE);
    txt(s, f, { x: lx(a) - 0.75, y, w: 0.7, h: 0.3, fontSize: 13, bold: true, align: "right", valign: "middle" });
  });
  line(s, LX, 3.95, LX + LW, 3.95, { color: G2, w: 1 });
  [16, 64, 256, 1024].forEach(n => txt(s, String(n), { x: lx(n) - 0.3, y: 3.98, w: 0.6, h: 0.24, ...AXIS_LBL, fontSize: 11, align: "center" }));
  txt(s, "break-even ranges (channels): all above LiDAR widths", { x: 6.7, y: 4.25, w: 2.8, h: 0.45, fontSize: 12, color: MUTED });
  foot(s, "Honest limits: exact times off by up to 33%; shallow layers shifted ×1.74, not the predicted ×5.05. A guide, not a stopwatch");
}

// ---------- 4. RQ1 stage shares ----------
{
  const s = slide("RQ1: below break-even the backbone cannot get fast enough, so no precision moves the bottleneck, and FP4 is 9–24% slower",
    "So what happens to the whole frame? Each pair is matched FP16 and FP4 on the same code. Orange outline = the dominant stage. It is the same stage in both bars on every detector. FP4 frames are slower (numbers above bars, ms). To move the bottleneck, the backbone would need to be 1.5-12x faster; the rule says that even with free packing it can get at most 1.13-1.23x faster, because the multiplies are only about a fifth of the backbone. Same result for BF16, FP8, INT8 (report Fig. 2). ~75 s.");
  const STAGE = [["preprocess", "Preprocess", G1, BODY], ["encode", "Encoder", G2, BODY], ["backbone", "Backbone", BLUE, WHITE], ["head_nms", "Head + NMS", NAVY, WHITE]];
  const px = 0.95, py0 = 4.35, ph = 2.65, bw = 0.5, gw = 1.38;
  line(s, px - 0.05, py0, px + 4 * gw, py0, { color: G2, w: 1 });
  [0, 50, 100].forEach(v => txt(s, `${v}%`, { x: px - 0.55, y: py0 - v / 100 * ph - 0.12, w: 0.45, h: 0.24, ...AXIS_LBL, align: "right" }));
  CONFIGS.forEach(([c, name], g) => {
    const cell = D.stage[c];
    ["FP16*", "FP4"].forEach((k, b) => {
      const x = px + g * gw + 0.12 + b * (bw + 0.1);
      let top = py0;
      const sh = cell[k].share, dom = Object.keys(sh).reduce((a, z) => sh[z] > sh[a] ? z : a);
      const tot = Object.values(sh).reduce((a, z) => a + Math.max(z, 0), 0);
      STAGE.forEach(([st, , col, tc]) => {
        const hgt = Math.max(sh[st], 0) / tot * ph;
        rect(s, x, top - hgt, bw, hgt, col, { line: WHITE, lw: 0.5 });
        if (st === dom) {
          rect(s, x - 0.03, top - hgt - 0.03, bw + 0.06, hgt + 0.06, WHITE, { tr: 100, line: ALERT, lw: 2.5 });
          if (hgt > 0.3) txt(s, `${Math.round(sh[st])}`, { x, y: top - hgt / 2 - 0.13, w: bw, h: 0.26, fontSize: 13, bold: true, color: tc, align: "center" });
        }
        top -= hgt;
      });
      txt(s, cell[k].ms.toFixed(1), { x: x - 0.1, y: py0 - ph - 0.3, w: bw + 0.2, h: 0.26, fontSize: 13, align: "center", color: k === "FP4" ? ALERT : BODY, bold: k === "FP4" });
      txt(s, k, { x: x - 0.1, y: py0 + 0.04, w: bw + 0.2, h: 0.24, fontSize: 12, align: "center", color: MUTED });
    });
    txt(s, name.replace(" / ", "\n"), { x: px + g * gw, y: py0 + 0.3, w: gw, h: 0.48, fontSize: 12, bold: true, align: "center" });
  });
  txt(s, "frame ms", { x: px + 4 * gw - 0.6, y: py0 - ph - 0.55, w: 0.8, h: 0.24, fontSize: 12, color: MUTED, align: "right" });
  // legend
  STAGE.slice().reverse().forEach(([, lbl, col], i) => {
    rect(s, 6.75, 1.35 + i * 0.32, 0.25, 0.22, col);
    txt(s, lbl, { x: 7.08, y: 1.33 + i * 0.32, w: 2.0, h: 0.26, fontSize: 14 });
  });
  rect(s, 6.75, 2.67, 0.25, 0.22, WHITE, { line: ALERT, lw: 2.5 });
  txt(s, "dominant stage", { x: 7.08, y: 2.65, w: 2.2, h: 0.26, fontSize: 14, color: ALERT });
  txt(s, [{ text: "Same dominant stage in both bars, on all 4 detectors", options: { bullet: true, breakLine: true } },
          { text: "Moving it needs a 1.5–12× faster backbone", options: { bullet: true, breakLine: true } },
          { text: "Even free packing: ≤ 1.23×", options: { bullet: true, breakLine: true, bold: true, color: ALERT } },
          { text: "BF16, FP8, INT8: frame changes ≤ 11%", options: { bullet: true } }],
      { x: 6.75, y: 3.05, w: 2.75, h: 2.05, fontSize: 14, paraSpaceAfter: 4 });
  foot(s, "Our measurements: 200 frames per detector; FP16* = matched FP16 on the same code as FP4 (report Fig. 2)");
}

// ---------- 6. Packed convolution dataflow ----------
{
  const s = slide("RQ2: to test the rule, we removed the toll: our convolution converts once and keeps the data in FP4 between layers",
    "If the toll is the problem, removing it should let FP4 win. Top: original FP4. Every layer writes FP32, packs it again, and multiplies; each thick grey arrow is a full trip through GPU memory. Bottom: our packed chain. Pack the chain input once; each 3x3 convolution reads packed groups of 16 values plus their scale by address, multiplies on FP4 tensor cores, and packs its output in the epilogue. Only the last writes FP32. Every conv matched an FP32 reference on >= 99.9% of outputs. ~55 s.");
  txt(s, "Before: separate packing pass at every layer", { x: 0.5, y: 1.2, w: 9, h: 0.32, fontSize: 16, bold: true, color: MUTED });
  const r1 = 1.65, bh = 0.62;
  const seq = [["FP32", "w"], ["pack", "p"], ["conv 1", "c"], ["FP32", "w"], ["pack", "p"], ["conv 2", "c"], ["FP32", "w"], ["pack", "p"], ["conv 3", "c"], ["FP32", "w"]];
  const sw = 0.72, gap = 0.2;
  seq.forEach(([t, k], i) => {
    const x = 0.5 + i * (sw + gap);
    box(s, x, r1, sw, bh, t, k === "p" ? { fill: ALERT_TINT, line: ALERT, size: 13, bold: true }
      : k === "c" ? { fill: TINT, line: BLUE, size: 13 } : { fill: WHITE, line: G2, size: 13 });
    if (i) arrow(s, x - gap + 0.01, r1 + bh / 2, x - 0.02, r1 + bh / 2, { color: k === "w" || seq[i - 1][0] === "FP32" ? G3 : G3, w: (k === "w" || seq[i - 1][1] === "w") ? 3 : 1.25 });
  });
  txt(s, "thick arrow = full FP32 round trip through memory", { x: 0.5, y: r1 + bh + 0.05, w: 9, h: 0.26, fontSize: 12, color: MUTED });
  txt(s, "Ours: packed chain (3×3 conv + BN + ReLU)", { x: 0.5, y: 2.68, w: 9, h: 0.32, fontSize: 16, bold: true, color: NAVY });
  const r2 = 3.2;
  const seq2 = [["FP32 in", "w", 0.9], ["pack once", "p", 1.05], ["conv 1", "c", 1.0], ["conv 2", "c", 1.0], ["conv 3", "c", 1.0], ["FP32 out", "w", 0.95]];
  let x = 0.5; const xs = [];
  seq2.forEach(([t, k, w], i) => {
    xs.push(x);
    box(s, x, r2, w, bh, t, k === "p" ? { fill: ALERT_TINT, line: ALERT, size: 13, bold: true } : k === "c" ? { fill: TINT, line: BLUE, size: 13, lw: 1.5 } : { fill: WHITE, line: G2, size: 13 });
    if (i) {
      arrow(s, xs[i - 1] + seq2[i - 1][2] + 0.01, r2 + bh / 2, x - 0.02, r2 + bh / 2, { color: i >= 3 && i <= 4 ? BLUE : G3, w: i >= 3 && i <= 4 ? 1.75 : 1.25 });
      if (i === 3 || i === 4) txt(s, "FP4", { x: x - 0.4, y: r2 + 0.04, w: 0.4, h: 0.22, fontSize: 11, bold: true, color: BLUE, align: "center" });
    }
    x += w + 0.38;
  });
  txt(s, "each conv: load packed 16-value groups + scale by address → FP4 tensor cores → bias, ReLU, pack output in the epilogue",
      { x: 0.5, y: r2 + bh + 0.08, w: 6.6, h: 0.5, fontSize: 13, color: BODY });
  box(s, 7.2, 3.15, 2.3, 1.45, "", { fill: WHITE, line: ALERT, lw: 1.5 });
  txt(s, [{ text: "Largest DSVT layer", options: { bold: true, breakLine: true, color: ALERT } },
          { text: "reads 11.5 MB", options: { breakLine: true, fontSize: 20, bold: true } },
          { text: "instead of 2.9 GB for the expanded input", options: { fontSize: 13 } }],
      { x: 7.32, y: 3.2, w: 2.06, h: 1.35, fontSize: 14, align: "left", valign: "middle" });
  txt(s, "Checked before timing: every conv matched FP32 on ≥ 99.9% of outputs", { x: 0.5, y: 4.62, w: 9, h: 0.3, fontSize: 13, color: MUTED });
  foot(s, "Our kernel; our stack had no FP4 convolution for this GPU. CUTLASS [12] added one later (backup A)   [12] NVIDIA, 2025");
}

// ---------- 7. Headline result ----------
{
  const s = slide("With the toll removed FP4 wins, up to 15.5% faster than the original, but FP16 in the same code gets most of that and INT8 stays fastest",
    "The rule passed its test: with the toll gone, FP4 beats the original. But the twist: Bars: frame time change vs the production FP16 detector; left = faster. Light blue: FP16 on our same code, still 16-bit, already most of the gain. Blue: our packed FP4. Orange: TensorRT INT8, fastest everywhere. Grey: FP4 with fused packing, still slower. Every sign held in all 9 sessions over 3 days. ~90 s.");
  const series = [["fp4_f3", "FP4, fused packing"], ["fp16_best", "FP16, same code as ours"], ["fp4_implicit", "FP4 packed (ours)"], ["int8_best", "INT8 TensorRT"]];
  const labels = CONFIGS.map(([, n]) => n).reverse();
  const data = series.map(([k, n]) => ({ name: n, labels,
    values: CONFIGS.map(([c]) => +(100 * (D.teaser[c][k] / D.teaser[c].production_fp16 - 1)).toFixed(1)).reverse() }));
  s.addChart(pres.charts.BAR, data, {
    x: 0.4, y: 1.2, w: 5.9, h: 3.95, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 45,
    chartColors: [G2, "9DC3E6", BLUE, ALERT], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: BODY,
    showValue: true, dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: BODY, dataLabelFormatCode: "+0.0;−0.0", dataLabelPosition: "outEnd",
    catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: BODY, catAxisLabelPos: "low",
    valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: MUTED, valAxisMinVal: -25, valAxisMaxVal: 15, valAxisMajorUnit: 5,
    valAxisLabelFormatCode: "+0;−0;0", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValAxisTitle: true, valAxisTitle: "frame time vs production FP16 (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });
  txt(s, [{ text: "Ours: 1.6–15.5% faster than production FP16", options: { bullet: true, breakLine: true, bold: true, color: BLUE } },
          { text: "Same-code FP16 already gives half or more of it", options: { bullet: true, breakLine: true } },
          { text: "INT8 TensorRT is faster than ours by 0.19–1.04 ms", options: { bullet: true, breakLine: true, bold: true, color: ALERT } },
          { text: "Energy follows time", options: { bullet: true } }],
      { x: 6.55, y: 1.35, w: 2.95, h: 3.3, fontSize: 17, paraSpaceAfter: 8 });
  foot(s, "Our measurements: 3 days × 3 sessions × 100 frames; every sign held in all 9 sessions (backup C)");
}

// ---------- 8. Accuracy (skippable) ----------
{
  const s = slide("INT8 is also more accurate: within 0.34 points of the original, while FP4 loses 0.3–1.3 points and 5.8 on SECOND",
    "SKIP IF SHORT ON TIME. Why FP4 loses accuracy: in our packed layout 16 channels of one pixel share one scale; one large channel sets the scale and small channels round to zero. Channel equalization plus block fine-tuning on 1000 training frames recovers most of it on the CNN detectors, but INT8 with the same recipe stays closer to the original. ~45 s.");
  txt(s, "Why: 16 channels of one pixel share one scale", { x: 0.5, y: 1.25, w: 4.2, h: 0.3, fontSize: 15, bold: true, color: NAVY });
  const hs = [0.35, 0.12, 0.5, 0.08, 2.0, 0.3, 0.1, 0.42, 0.06, 0.25, 0.15, 0.38, 0.09, 0.2, 0.47, 0.11];
  const base = 3.85, bw2 = 0.2, step = 0.25, thr = 0.17, K = 0.9;
  hs.forEach((h, i) => {
    const x = 0.6 + i * step, big = h === 2.0, zero = h < thr;
    rect(s, x, base - h * K, bw2, h * K, big ? ALERT : zero ? G1 : BLUE);
    if (zero) txt(s, "0", { x: x - 0.02, y: base + 0.03, w: bw2 + 0.04, h: 0.22, fontSize: 11, color: MUTED, align: "center" });
  });
  line(s, 0.55, base - 2.0 * K, 4.6, base - 2.0 * K, { color: ALERT, w: 1, dash: "dash" });
  txt(s, "← largest channel sets the scale", { x: 1.95, y: base - 2.0 * K + 0.05, w: 2.6, h: 0.26, fontSize: 12, color: ALERT });
  txt(s, "grey: small channels round to zero", { x: 0.5, y: base + 0.27, w: 4.2, h: 0.26, fontSize: 12, color: MUTED });
  txt(s, "Fix: equalize channels [13], then fine-tune each block [14] on 1000 training frames",
      { x: 0.5, y: 4.4, w: 4.3, h: 0.6, fontSize: 14 });
  // native chart
  const acc = { int8: [-0.26, -0.05, -0.05, 0.34], fp4: [-0.69, -5.79, -1.33, -0.34] };
  const labs = CONFIGS.map(([, n]) => n.replace(" / ", "\n"));
  s.addChart(pres.charts.BAR, [{ name: "INT8 TensorRT (fine-tuned)", labels: labs, values: acc.int8 },
                               { name: "FP4 packed (fine-tuned, 4 seeds)", labels: labs, values: acc.fp4 }], {
    x: 4.95, y: 1.2, w: 4.6, h: 3.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [ALERT, BLUE],
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: BODY,
    showValue: true, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: BODY, dataLabelFormatCode: "+0.00;−0.00", dataLabelPosition: "outEnd",
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: BODY, catAxisLabelPos: "low",
    valAxisMinVal: -7, valAxisMaxVal: 1, valAxisMajorUnit: 1, valAxisLabelFontSize: 11, valAxisLabelColor: MUTED, valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValAxisTitle: true, valAxisTitle: "accuracy vs production FP16 (points)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });
  foot(s, "Car AP R11 (KITTI) / mAP (nuScenes), full validation sets   [13] Nagel et al., ICCV 2019   [14] Li et al., BRECQ, ICLR 2021");
}

// ---------- 9. RQ3 control ----------
{
  const s = slide("RQ3: with the precision fixed, controllers that adjust NMS on every frame never beat the best fixed setting",
    "After every frame a controller picks the next setting: NMS on CPU or GPU and a score threshold. Rule, binned tabular Q-learning, and kernel TQL (k nearest stored transitions, Gaussian weights, no neural network). Even a hindsight oracle gains at most 0.09 ms, because NMS is under 9.6% of the frame. The learners lose time to their own decisions. No unsafe action in 25 runs. ~60 s.");
  // loop diagram
  const B = [["Frame t", 0.5, 1.45, 1.75], ["Stage times\n+ dominant stage", 2.75, 1.45, 1.9], ["Controller\nrule · binned TQL · kernel TQL [15][16]", 2.75, 3.15, 1.9], ["Setting for t+1\nNMS CPU/GPU, threshold", 0.5, 3.15, 1.75]];
  B.forEach(([t, x, y, w], i) => box(s, x, y, w, 1.0, t, { fill: i === 2 ? TINT : WHITE, line: i === 2 ? BLUE : G2, size: 13, bold: i === 2, lw: i === 2 ? 1.5 : 1 }));
  arrow(s, 2.27, 1.95, 2.73, 1.95); arrow(s, 3.7, 2.47, 3.7, 3.13); arrow(s, 2.73, 3.65, 2.27, 3.65); arrow(s, 1.37, 3.13, 1.37, 2.47);
  txt(s, "state", { x: 3.78, y: 2.65, w: 0.7, h: 0.26, fontSize: 12, color: MUTED });
  txt(s, "action", { x: 0.65, y: 2.65, w: 0.7, h: 0.26, fontSize: 12, color: MUTED });
  txt(s, "NMS ≤ 9.6% of the frame:\nlittle to control", { x: 0.5, y: 4.3, w: 4.2, h: 0.6, fontSize: 15, bold: true, color: ALERT });
  // manual bar chart: change vs best fixed setting
  const rows = [["Oracle (hindsight)", -0.089, NAVY], ["Rule", 0.0, G2], ["Binned TQL", 0.116, BLUE], ["Kernel TQL", 0.376, ALERT]];
  const zx = 6.75, sc = 4.0, ry = 1.75;
  txt(s, "time vs best fixed setting (ms), PointPillars / KITTI", { x: 5.0, y: 1.2, w: 4.5, h: 0.3, fontSize: 13, color: MUTED, align: "center" });
  line(s, zx, ry - 0.1, zx, ry + 4 * 0.6 - 0.1, { color: BODY, w: 1 });
  rows.forEach(([n, v, c], i) => {
    const y = ry + i * 0.6;
    txt(s, n, { x: 4.9, y: y + 0.03, w: v < 0 ? 1.35 : 1.78, h: 0.32, fontSize: 13, align: "right", valign: "middle" });
    if (v) rect(s, v < 0 ? zx + v * sc : zx, y + 0.04, Math.abs(v) * sc, 0.3, c);
    const lbl = v === 0 ? "0 (never acts)" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(3) + (v < 0 ? " best case" : " worst");
    txt(s, lbl, { x: v < 0 ? zx + 0.05 : zx + Math.abs(v) * sc + 0.07, y: y + 0.03, w: 1.5, h: 0.32, fontSize: 13, bold: v > 0.3, valign: "middle", color: v < 0 ? NAVY : BODY });
  });
  txt(s, "← faster      slower →", { x: zx - 1.0, y: ry + 2.35, w: 2.0, h: 0.26, fontSize: 12, color: MUTED, align: "center" });
  txt(s, "0 unsafe actions, 0 missed deadlines (25 runs; 3 other detectors without retraining)", { x: 5.0, y: 4.3, w: 4.5, h: 0.6, fontSize: 13 });
  foot(s, "Our measurements, 500 test frames × 5 seeds   [15] Watkins & Dayan 1992   [16] Ormoneit & Sen 2002");
}

// ---------- 10. Conclusions ----------
{
  const s = slide("Conclusions: low bits pay off only above a break-even layer width, and LiDAR layers are below it",
    "Wrap up, ~30 s: one rule explains all three answers. Check your layer widths against the break-even width before porting to FP4; build a same-code FP16 baseline before crediting fewer bits; ask what an oracle could save before building a controller. Leave this slide up for Q&A. Invite: 'I'd welcome questions or feedback.'");
  const rows = [["Rule", "FP4 pays off only above ~440–860 channels; the width moves with the GPU, and 96% of layers in 43 LiDAR detectors are below it"],
                ["RQ1", "The bottleneck does not migrate: no precision changes the dominant stage"],
                ["RQ2", "Data movement, not arithmetic, limits FP4; our packed convolution makes FP4 up to 16% faster, but same-code FP16 and INT8 TensorRT match or beat it"],
                ["RQ3", "Per-frame control of the later stages never beats the best fixed setting"]];
  rows.forEach(([k, t], i) => {
    const y = 1.25 + i * 0.86;
    box(s, 0.5, y, 0.95, 0.72, k, { fill: i ? NAVY : ALERT, line: i ? NAVY : ALERT, color: WHITE, size: 18, bold: true });
    arrow(s, 1.48, y + 0.36, 1.75, y + 0.36, { color: NAVY });
    txt(s, t, { x: 1.85, y, w: 5.8, h: 0.72, fontSize: 16, valign: "middle", bold: !i });
  });
  s.addImage({ path: path.join(HERE, "qr.png"), x: 7.95, y: 1.4, w: 1.5, h: 1.5, altText: "QR code linking to the project repository" });
  txt(s, "Code, raw data and the dated prediction log", { x: 7.75, y: 2.95, w: 1.9, h: 0.5, fontSize: 12, color: MUTED, align: "center" });
  txt(s, "github.com/MSIChowdhury/CS7331_Project", { x: 0.5, y: 4.85, w: 9, h: 0.3, fontSize: 14, color: BLUE, hyperlink: { url: "https://github.com/MSIChowdhury/CS7331_Project" } });
}

// ---------- References ----------
const REFS = [
  "NVIDIA. 2025. NVIDIA RTX Blackwell GPU Architecture, Version 1.1. Whitepaper.",
  "Jianyu Wang, Yu Wang, Shengjie Zhao, and Sifan Zhou. 2025. Point4bit: Post Training 4-bit Quantization for Point Cloud 3D Detection. In NeurIPS.",
  "OpenPCDet Development Team. 2020. OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds. github.com/open-mmlab/OpenPCDet.",
  "Gene M. Amdahl. 1967. Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities. In AFIPS Spring Joint Computer Conference. 483–485.",
  "NVIDIA Research. [n. d.]. Pushing Intelligence to 4-bit. research.nvidia.com/labs/eai/blogs/pushing-intelligence-to-4-bit/. Accessed November 2026.",
  "Alex H. Lang, Sourabh Vora, Holger Caesar, Lubing Zhou, Jiong Yang, and Oscar Beijbom. 2019. PointPillars: Fast Encoders for Object Detection from Point Clouds. In CVPR. 12697–12705.",
  "Yan Yan, Yuxing Mao, and Bo Li. 2018. SECOND: Sparsely Embedded Convolutional Detection. Sensors 18, 10 (2018), 3337.",
  "Haiyang Wang, Chen Shi, Shaoshuai Shi, Meng Lei, Sen Wang, Di He, Bernt Schiele, and Liwei Wang. 2023. DSVT: Dynamic Sparse Voxel Transformer with Rotated Sets. In CVPR.",
  "Andreas Geiger, Philip Lenz, and Raquel Urtasun. 2012. Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite. In CVPR. 3354–3361.",
  "Holger Caesar, Varun Bankiti, Alex H. Lang, Sourabh Vora, Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan, and Oscar Beijbom. 2020. nuScenes: A Multimodal Dataset for Autonomous Driving. In CVPR.",
  "Samuel Williams, Andrew Waterman, and David Patterson. 2009. Roofline: An Insightful Visual Performance Model for Multicore Architectures. Commun. ACM 52, 4 (2009), 65–76.",
  "NVIDIA. 2025. CUTLASS: CUDA Templates for Linear Algebra Subroutines. github.com/NVIDIA/cutlass.",
  "Markus Nagel, Mart van Baalen, Tijmen Blankevoort, and Max Welling. 2019. Data-Free Quantization Through Weight Equalization and Bias Correction. In ICCV. 1325–1334.",
  "Yuhang Li, Ruihao Gong, Xu Tan, Yang Yang, Peng Hu, Qi Zhang, Fengwei Yu, Wei Wang, and Shi Gu. 2021. BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction. In ICLR.",
  "Christopher J. C. H. Watkins and Peter Dayan. 1992. Q-learning. Machine Learning 8, 3–4 (1992), 279–292.",
  "Dirk Ormoneit and Śaunak Sen. 2002. Kernel-Based Reinforcement Learning. Machine Learning 49, 2–3 (2002), 161–178.",
];
[[0, 8], [8, 16]].forEach(([a, b], p) => {
  const s = slide(`References (${p + 1}/2)`);
  txt(s, REFS.slice(a, b).map((r, i) => ({ text: `[${a + i + 1}]  ${r}`, options: { breakLine: i < b - a - 1 } })),
      { x: 0.5, y: 1.1, w: 9.0, h: 4.05, fontSize: 12, paraSpaceAfter: 5, valign: "top" });
});

// ---------- Backup slides ----------
function backup(tag, title, notes) { return slide(`Backup ${tag}: ${title}`, notes); }
{
  const s = backup("A", "CUTLASS FP4 with an FP4-output epilogue beats INT8 only on SECOND and DSVT, as predicted",
    "CUTLASS 4.9's block-scaled FP4 convolution is 2.3-3.4x faster than ours alone, but writes FP16, so chains need a packing pass. We ported an FP4-output epilogue for sm_120. Predicted from the epilogue budget: win on SECOND and DSVT only. Our pre-registered 3-of-4 claim failed.");
  const x4 = [[0.451, 0.371], [0.355, 0.452], [0.532, 0.425], [1.098, 1.549]];
  const labs = CONFIGS.map(([, n]) => n.replace(" / ", "\n"));
  s.addChart(pres.charts.BAR, [{ name: "CUTLASS FP4 chain, FP4 output (port)", labels: labs, values: x4.map(r => r[0]) },
                               { name: "INT8 TensorRT chain", labels: labs, values: x4.map(r => r[1]) }], {
    x: 0.4, y: 1.2, w: 5.9, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [BLUE, ALERT],
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: BODY,
    showValue: true, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: BODY, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd",
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: BODY, valAxisLabelFontSize: 11, valAxisLabelColor: MUTED,
    valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, valAxisMinVal: 0,
    showValAxisTitle: true, valAxisTitle: "chain time per frame (ms)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });
  txt(s, [{ text: "Port wins on 2 of 4: prediction of 3 of 4 failed", options: { bullet: true, breakLine: true } },
          { text: "Our epilogue-cost bound was right on all 4", options: { bullet: true, breakLine: true } },
          { text: "Chains are 2–13% of the frame: estimate level with INT8 on PointPillars, ahead on SECOND and DSVT", options: { bullet: true } }],
      { x: 6.55, y: 1.35, w: 2.95, h: 3.6, fontSize: 16, paraSpaceAfter: 8 });
  foot(s, "Our measurements; CUTLASS 4.9 sm_120 block-scaled implicit-GEMM fprop [12]");
}
{
  const s = backup("B", "production DSVT runs plain PyTorch, so best FP16 is the fairer DSVT baseline",
    "DSVT's 15.5% gain over production is partly because production DSVT is plain PyTorch (cuDNN). Against best FP16 (TensorRT FP16 chains), packed FP4 is 2.6% faster, and INT8 is faster still.");
  const v = [["Production FP16 (PyTorch)", 24.32, G2], ["Best FP16 (TensorRT chains)", 21.09, "9DC3E6"], ["Packed FP4 (ours)", 20.54, BLUE], ["Best INT8 (TensorRT)", 19.50, ALERT]];
  const x0 = 3.6, sc = 0.2;
  v.forEach(([n, ms, c], i) => {
    const y = 1.5 + i * 0.75;
    txt(s, n, { x: 0.5, y, w: 3.0, h: 0.5, fontSize: 15, align: "right", valign: "middle" });
    rect(s, x0, y + 0.05, ms * sc, 0.4, c);
    txt(s, ms.toFixed(2) + " ms", { x: x0 + ms * sc + 0.08, y, w: 1.0, h: 0.5, fontSize: 15, bold: i === 3, valign: "middle" });
  });
  txt(s, "DSVT / KITTI frame time; vs best FP16, packed FP4 is 2.6% faster", { x: 0.5, y: 4.55, w: 9, h: 0.35, fontSize: 15, color: NAVY, bold: true });
  foot(s, "Our measurements, 3 days × 3 sessions × 100 frames   [8] Wang et al., DSVT, CVPR 2023");
}
{
  const s = backup("C", "every difference keeps its sign in all nine sessions, even the 0.02–0.07 ms gap on PointPillars/KITTI",
    "Each bar spans the nine session means (3 days x 3 sessions). Left panel: packed FP4 minus best FP16 is negative everywhere (ours faster). Right: packed FP4 minus best INT8 is positive everywhere (INT8 faster).");
  const a = [[-0.07, -0.02], [-0.24, -0.21], [-0.32, -0.10], [-0.60, -0.53]], b = [[0.18, 0.23], [0.19, 0.22], [0.08, 0.32], [0.99, 1.07]];
  const panel = (rng, x0, W, title, col, lo, hi) => {
    txt(s, title, { x: x0 - 0.3, y: 1.25, w: W + 1.0, h: 0.32, fontSize: 15, bold: true, color: col, align: "center" });
    const px = v => x0 + 0.1 + (v - lo) / (hi - lo) * W;
    line(s, px(0), 1.65, px(0), 4.35, { color: BODY, w: 1 });
    txt(s, "0", { x: px(0) - 0.3, y: 4.38, w: 0.6, h: 0.24, ...AXIS_LBL, align: "center" });
    rng.forEach(([l, h], i) => {
      const y = 1.85 + i * 0.6;
      rect(s, px(l), y, Math.max(px(h) - px(l), 0.05), 0.28, col);
      txt(s, `${l.toFixed(2)} to ${h.toFixed(2)}`, { x: Math.max(px(h), px(0)) + 0.06, y: y - 0.02, w: 1.2, h: 0.32, fontSize: 12, valign: "middle" });
    });
  };
  CONFIGS.forEach(([, n], i) => txt(s, n, { x: 0.3, y: 1.83 + i * 0.6, w: 2.1, h: 0.32, fontSize: 13, align: "right", valign: "middle" }));
  panel(a, 2.45, 2.2, "packed FP4 − best FP16 (ms)", BLUE, -0.7, 0);
  panel(b, 6.3, 2.0, "packed FP4 − best INT8 (ms)", ALERT, -0.1, 1.2);
  txt(s, "← packed FP4 faster", { x: 2.55, y: 4.38, w: 2.0, h: 0.24, fontSize: 12, color: BLUE });
  txt(s, "best INT8 faster →", { x: 6.75, y: 4.38, w: 2.0, h: 0.24, fontSize: 12, color: ALERT });
  foot(s, "Range over 9 sessions (3 days × 3 sessions × 100 frames), GPU clock locked; our measurements");
}
{
  const s = backup("D", "INT8 wins by mature kernels, not format: our FP4 kernel keeps the tensor cores only 12–23% busy",
    "Nsight Compute on the backbone chain convolutions. Our kernel waits on dependencies and shared memory. Same design in INT8 favours the format it was tuned for; TensorRT INT8's mature kernels give it the lead.");
  const r = [["Our packed FP4", 12, 23, BLUE], ["CUTLASS 4.9 FP4", 24, 69, "9DC3E6"], ["TensorRT INT8", 45, 86, ALERT]];
  const x0 = 3.3, sc = 0.06;
  line(s, x0, 1.4, x0, 3.75, { color: BODY, w: 1 });
  r.forEach(([n, lo, hi, c], i) => {
    const y = 1.55 + i * 0.75;
    txt(s, n, { x: 0.5, y, w: 2.7, h: 0.45, fontSize: 15, align: "right", valign: "middle" });
    rect(s, x0 + lo * sc, y + 0.05, (hi - lo) * sc, 0.35, c);
    txt(s, `${lo}–${hi}%`, { x: x0 + hi * sc + 0.08, y, w: 1.0, h: 0.45, fontSize: 15, bold: true, valign: "middle" });
  });
  [0, 25, 50, 75, 100].forEach(v => txt(s, `${v}%`, { x: x0 + v * sc - 0.3, y: 3.8, w: 0.6, h: 0.24, ...AXIS_LBL, align: "center" }));
  txt(s, "tensor-core busy (range over the 4 detectors' chains)", { x: x0, y: 4.05, w: 6.0, h: 0.28, fontSize: 13, color: MUTED });
  txt(s, "Same design in INT8 was 1.10–1.43× slower than our FP4; TensorRT INT8 was 1.9–2.5× faster than our INT8",
      { x: 0.5, y: 4.45, w: 9, h: 0.6, fontSize: 14 });
  foot(s, "Nsight Compute; roofline view in report Fig. 6 [11]");
}
{
  const s = backup("E", "energy follows time: packed FP4 uses 0.74–1.00× the energy per frame of production FP16",
    "GPU (NVML) plus CPU (RAPL), idle-subtracted. SECOND is the exception: same energy despite a 5% shorter frame. Best INT8 used 0.65-0.97x.");
  const e = [0.88, 1.00, 0.98, 0.74];
  const labs = CONFIGS.map(([, n]) => n.replace(" / ", "\n"));
  s.addChart(pres.charts.BAR, [{ name: "Packed FP4 / production FP16 energy", labels: labs, values: e }], {
    x: 0.4, y: 1.2, w: 5.9, h: 3.9, barDir: "col", chartColors: [BLUE], showLegend: false, barGapWidthPct: 70,
    showValue: true, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: BODY, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd",
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: BODY, valAxisMinVal: 0, valAxisMaxVal: 1.2, valAxisMajorUnit: 0.2,
    valAxisLabelFontSize: 11, valAxisLabelColor: MUTED, valAxisLabelFontFace: "+mn-lt", valAxisLabelFormatCode: "0.0",
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValAxisTitle: true, valAxisTitle: "energy per frame / production FP16", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });
  txt(s, [{ text: "Best INT8: 0.65–0.97×", options: { bullet: true, breakLine: true } },
          { text: "SECOND: same energy despite a 5% shorter frame", options: { bullet: true, breakLine: true } },
          { text: "Unfused FP4 used up to 1.5× matched FP16", options: { bullet: true } }],
      { x: 6.55, y: 1.35, w: 2.95, h: 3.0, fontSize: 16, paraSpaceAfter: 8 });
  foot(s, "GPU (NVML) + CPU (RAPL), idle power subtracted; our measurements");
}
{
  const s = backup("F", "the learners are slower because their decision time outweighs a gain of at most 1.3% of a frame",
    "Across 11 detector-precision cases the hindsight oracle saves at most 1.33% (95% upper 1.67%). Re-measuring FP16 dropped its gain from 0.36% to 0.07%. A per-frame point budget has more to gain (oracle 1.5-2.5 ms) but learners lose 0.3-1.4 ms: point count does not show which frames hold objects.");
  const items = [["NMS setting", "oracle saves ≤ 1.33% of a frame", "TQL loses up to 0.38 ms, mostly decision time"],
                 ["Point budget", "oracle saves 1.5–2.5 ms", "learners lose 0.3–1.4 ms: point count does not show which frames hold objects"],
                 ["Learned predictor", "features cost 1.1 ms per frame", "saved ≤ 8% of what the oracle could"]];
  txt(s, "What could be gained", { x: 2.95, y: 1.2, w: 3.0, h: 0.3, fontSize: 15, bold: true, color: NAVY, align: "center" });
  txt(s, "What the learners got", { x: 6.2, y: 1.2, w: 3.3, h: 0.3, fontSize: 15, bold: true, color: ALERT, align: "center" });
  items.forEach(([a, b, c], i) => {
    const y = 1.6 + i * 1.1;
    box(s, 0.5, y, 2.2, 0.9, a, { fill: NAVY, line: NAVY, color: WHITE, size: 15, bold: true });
    box(s, 2.95, y, 3.0, 0.9, b, { fill: TINT, line: BLUE, size: 14 });
    arrow(s, 5.97, y + 0.45, 6.18, y + 0.45);
    box(s, 6.2, y, 3.3, 0.9, c, { fill: ALERT_TINT, line: ALERT, size: 14 });
  });
  foot(s, "Our measurements, 5 seeds, held-out test frames   [15] Watkins & Dayan 1992   [16] Ormoneit & Sen 2002");
}

{
  const s = backup("G", "how good is the model? It gets the break-even width and its direction right, not exact times",
    "If asked about the model's accuracy. Left: what held, mostly pre-declared tests. Right: what failed, also pre-declared and reported. The packer runs at 77% of a plain copy, so a perfect FP32 packer lowers the break-even width by at most 23%. A packer that reads FP16 at copy speed could, by the formula, reach about 150 channels; ours reached 265.");
  const held = ["Winner right on 30/30 new shapes", "Break-even within 1.5× of prediction", "Half memory: ×2.40 vs ×2.27 (deep layers)", "CUTLASS reaches 69–108% of the model's FP4 limit"];
  const failed = ["Times off by 16–33% (limit 25%)", "Shallow layers: ×1.74 vs ×5.05 predicted", "INT8: 9 of 33 winners wrong", "Fused-packing model failed"];
  txt(s, "Held", { x: 0.5, y: 1.25, w: 4.3, h: 0.32, fontSize: 17, bold: true, color: BLUE });
  txt(s, "Failed", { x: 5.2, y: 1.25, w: 4.3, h: 0.32, fontSize: 17, bold: true, color: ALERT });
  held.forEach((t, i) => box(s, 0.5, 1.65 + i * 0.62, 4.3, 0.52, t, { fill: TINT, line: BLUE, size: 14, align: "left" }));
  failed.forEach((t, i) => box(s, 5.2, 1.65 + i * 0.62, 4.3, 0.52, t, { fill: ALERT_TINT, line: ALERT, size: 14, align: "left" }));
  txt(s, "Packer runs at 77% of a plain copy: a perfect one lowers the break-even width by ≤ 23%. Only a packer that reads FP16 at copy speed could reach ~150 channels (ours: 265)",
      { x: 0.5, y: 4.2, w: 9.0, h: 0.6, fontSize: 14 });
  foot(s, "Our measurements; every test written down before measuring (dated log in the repository)");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
