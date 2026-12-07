// ClinReady final presentation (PowerPoint, 16:9) with speaker notes.
//   npm install pptxgenjs react react-dom react-icons sharp   (once, in any folder on NODE_PATH)
//   node report/build_deck.js <output.pptx> <path-to-pptx-skill-apply_theme.js>
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");

const OUT = process.argv[2] || "ClinReady_Presentation.pptx";
const APPLY_THEME = process.argv[3];

const THEME = {
  name: "ClinReady",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A33", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "EAF4F4",
    accent1: "0E8C8C", accent2: "FF7A59", accent3: "F2B134", accent4: "2BA84A",
    accent5: "D64545", accent6: "6A5ACD", hlink: "0E8C8C", folHlink: "6A5ACD",
  },
};
const HEX = THEME.colors;

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.author = "Gaurav Kulkarni";
  pres.title = "ClinReady - AI-Readiness Gateway for Clinical Trial Documents";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "Title Dark",
    background: { color: HEX.dk2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.5, fontSize: 60, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 1.6, fontSize: 24, color: C.background2, valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Content",
    background: { color: HEX.lt1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 36, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "ClinReady · AAI-590 Capstone · Gaurav Kulkarni", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: "7A8A93", margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "7A8A93", align: "right" },
  });

  const notes = (s, t) => s.addNotes(t);
  const card = (s, x, y, w, h, fill = HEX.lt2, name = "card") =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
  const circleIcon = async (s, Comp, x, y, d, bg, fg = HEX.lt1) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg } });
    s.addImage({ data: await icon(Comp, fg), x: x + d * 0.22, y: y + d * 0.22, w: d * 0.56, h: d * 0.56 });
  };
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: "4A5A63", valAxisLabelColor: "4A5A63",
    dataLabelColor: "1B2A33", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11,
    legendFontSize: 12, valGridLine: { color: "E3E8EA", size: 0.75 }, catGridLine: { style: "none" } };

  // ------------------------------------------------------------------ 1. title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "Title Dark", sectionTitle: "Opening" });
  s.addText("ClinReady", { placeholder: "title" });
  s.addText([
    { text: "Is this clinical document ready for AI?", options: { breakLine: true, bold: true } },
    { text: "A friendly bouncer for your vector database", options: { italic: true } },
  ], { placeholder: "body" });
  s.addText("Gaurav Kulkarni  ·  AAI-590 Capstone  ·  M.S. Applied Artificial Intelligence, University of San Diego",
    { x: 0.8, y: 6.5, w: 11.7, h: 0.4, fontSize: 14, color: "B9D3D8", isTextBox: true, margin: 0 });
  await circleIcon(s, fa.FaUserShield, 0.8, 0.8, 1.1, HEX.accent2);
  notes(s, "Hi everyone, I'm Gaurav Kulkarni, and this is my AAI-590 capstone: ClinReady. ClinReady answers one simple question: is this clinical trial document actually ready for AI? You can think of it as a friendly bouncer standing at the door of your vector database.");

  // ------------------------------------------------------------------ 2. problem
  pres.addSection({ title: "Problem" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Problem" });
  s.addText("Garbage in, hallucination out", { placeholder: "title" });
  s.addText("Pharma teams want to chat with their trial documents using RAG, but nobody checks whether a document is fit to be embedded, and every team re-embeds the same PDFs.",
    { x: 0.6, y: 1.4, w: 12.1, h: 0.9, fontSize: 18, color: C.text1, isTextBox: true, margin: 0 });
  const stats = [
    { n: "60%", t: "of AI projects without AI-ready data will be abandoned", src: "Gartner, 2025", ic: fa.FaTriangleExclamation, col: HEX.accent5 },
    { n: "16%", t: "of a typical trial document is repeated headers, footers and page numbers", src: "median, our corpus", ic: fa.FaBroom, col: HEX.accent3 },
    { n: "4 of 46", t: "downloaded documents were image-only scans with no readable text at all", src: "ClinicalTrials.gov sample", ic: fa.FaFileCircleXmark, col: HEX.accent2 },
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 2.6, 3.8, 3.9, HEX.lt2, `stat${i}`);
    await circleIcon(s, stats[i].ic, x + 0.35, 2.9, 0.8, stats[i].col);
    s.addText(stats[i].n, { x: x + 0.35, y: 3.85, w: 3.2, h: 1.0, fontSize: 54, bold: true, color: C.text2, isTextBox: true, margin: 0 });
    s.addText(stats[i].t, { x: x + 0.35, y: 4.9, w: 3.2, h: 1.0, fontSize: 15, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
    s.addText(stats[i].src, { x: x + 0.35, y: 5.95, w: 3.2, h: 0.35, fontSize: 11, italic: true, color: "6B7B84", isTextBox: true, margin: 0 });
  }
  notes(s, "Here's the problem. Pharma teams want to chat with their trial documents using retrieval-augmented generation, but nobody checks whether a document is fit to be embedded. Gartner expects sixty percent of AI projects without AI-ready data to be abandoned. In my own sample, sixteen percent of a typical document is just repeated headers, footers and page numbers, and four out of forty-six downloads were image-only scans with no readable text at all. Garbage in, hallucination out.");

  // ------------------------------------------------------------------ 3. solution diagram
  pres.addSection({ title: "Solution" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Solution" });
  s.addText("Meet ClinReady: one gate, three judges", { placeholder: "title" });
  const step = async (x, y, w, label, sub, Comp, col) => {
    card(s, x, y, w, 1.45, HEX.lt2, label);
    await circleIcon(s, Comp, x + 0.2, y + 0.3, 0.8, col);
    s.addText([{ text: label, options: { bold: true, breakLine: true, fontSize: 16 } }, { text: sub, options: { fontSize: 12, color: "4A5A63" } }],
      { x: x + 1.1, y: y + 0.15, w: w - 1.2, h: 1.15, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  };
  const arrow = (x, y, w = 0.4) => s.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h: 0.35, fill: { color: "9FB4BA" }, line: { color: "9FB4BA" } });
  await step(0.6, 1.75, 2.75, "Upload", "PDF, Word, PPT, TXT", fa.FaFileArrowUp, HEX.accent1);
  arrow(3.45, 2.3);
  await step(3.95, 1.75, 2.85, "Dedup + clean", "same file? reuse it", fa.FaClone, HEX.accent6);
  arrow(6.9, 2.3);
  // three judges
  const judges = [["Rules", "9 data-quality checks", fa.FaListCheck, HEX.accent1], ["LLM judge", "reads it like a reviewer", fa.FaRobot, HEX.accent2], ["Neural model", "fine-tuned DistilBERT", fa.FaBrain, HEX.accent6]];
  card(s, 7.4, 1.5, 5.3, 2.2, "F6FAFA", "judges");
  s.addText("3 independent judges", { x: 7.6, y: 1.55, w: 5, h: 0.4, fontSize: 13, bold: true, color: "4A5A63", isTextBox: true, margin: 0 });
  for (let i = 0; i < 3; i++) {
    const x = 7.6 + i * 1.72;
    await circleIcon(s, judges[i][2], x + 0.4, 2.05, 0.75, judges[i][3]);
    s.addText([{ text: judges[i][0], options: { bold: true, breakLine: true } }, { text: judges[i][1], options: { fontSize: 11, color: "4A5A63" } }],
      { x, y: 2.85, w: 1.6, h: 1.1, fontSize: 14, align: "center", color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  }
  s.addShape(pres.shapes.DOWN_ARROW, { x: 9.85, y: 3.95, w: 0.4, h: 0.6, fill: { color: "9FB4BA" }, line: { color: "9FB4BA" } });
  // scoring + outcomes
  card(s, 7.4, 4.75, 5.3, 0.85, HEX.dk2, "score");
  s.addText("AI-Readiness Score (0-100) + hard rules", { x: 7.6, y: 4.75, w: 5, h: 0.85, fontSize: 16, bold: true, color: C.background1, isTextBox: true, margin: 0, valign: "middle", align: "center" });
  const outs = [["Approve", "embed once, share", fa.FaCircleCheck, HEX.accent4], ["Review", "human in the loop", fa.FaUserCheck, HEX.accent3], ["Reject", "not AI-ready", fa.FaCircleXmark, HEX.accent5]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 2.25;
    card(s, x, 4.75, 2.05, 1.65, HEX.lt2, outs[i][0]);
    await circleIcon(s, outs[i][2], x + 0.65, 4.85, 0.7, outs[i][3]);
    s.addText([{ text: outs[i][0], options: { bold: true, breakLine: true } }, { text: outs[i][1], options: { fontSize: 11, color: "4A5A63" } }],
      { x: x + 0.1, y: 5.6, w: 1.85, h: 0.75, fontSize: 14, align: "center", color: C.text1, isTextBox: true, margin: 0 });
  }
  s.addShape(pres.shapes.LEFT_ARROW, { x: 7.0, y: 5.0, w: 0.35, h: 0.35, fill: { color: "9FB4BA" }, line: { color: "9FB4BA" } });
  s.addText("Approved documents land once in a shared vector database behind a RAG assistant, with every agent step, LLM call and cent of cost visible.",
    { x: 7.4, y: 5.8, w: 5.3, h: 0.8, fontSize: 13, italic: true, color: "4A5A63", isTextBox: true, margin: 0 });
  notes(s, "So I built ClinReady, a team of AI agents with one gate and three judges. When a document is uploaded, ClinReady first checks whether it has seen that file before, even in another format, and cleans it. Then three independent judges score it: nine classic data-quality rules, an LLM that reads it like a reviewer, and a neural model that I fine-tuned myself. Their verdicts become one AI-Readiness Score. Good documents are embedded once and shared with every team, borderline ones go to a human reviewer, and bad ones are rejected.");

  // ------------------------------------------------------------------ 4. data
  pres.addSection({ title: "Data and model" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Data and model" });
  s.addText("Real trial documents, broken on purpose", { placeholder: "title" });
  const facts = [["46", "documents"], ["31", "clinical trials"], ["1,627", "pages"], ["496k", "words"]];
  for (let i = 0; i < 4; i++) {
    card(s, 0.6, 1.55 + i * 1.25, 3.4, 1.05, HEX.lt2, `fact${i}`);
    s.addText([{ text: facts[i][0] + " ", options: { fontSize: 32, bold: true, color: HEX.dk2 } }, { text: facts[i][1], options: { fontSize: 15, color: HEX.dk1 } }],
      { x: 0.85, y: 1.55 + i * 1.25, w: 3.1, h: 1.05, isTextBox: true, margin: 0, valign: "middle" });
  }
  s.addText("Source: ClinicalTrials.gov API (protocols, SAPs, consent forms + registry records)",
    { x: 0.6, y: 6.4, w: 3.5, h: 0.5, fontSize: 10, italic: true, color: "6B7B84", isTextBox: true, margin: 0 });
  s.addText("No one labels bad chunks for you, so I made them: every clean chunk got an evil twin", { x: 4.5, y: 1.5, w: 8.2, h: 0.75, fontSize: 17, bold: true, color: C.text2, isTextBox: true, margin: 0 });
  const twins = [
    ["clean", "The primary endpoint is PASI 75 at Week 16.", HEX.accent4],
    ["OCR noise", "Th3 pr!mary endp0int is PAS! 7~ at Wcek 16.", HEX.accent2],
    ["shuffled", "at Week 16. PASI 75 is the primary endpoint", HEX.accent6],
    ["PHI", "Patient: Maria G.,  DOB 04/12/1961,  MRN 0048392", HEX.accent5],
    ["fragment", "…mary endpoint is the propor…", HEX.accent3],
  ];
  for (let i = 0; i < 5; i++) {
    const y = 2.4 + i * 0.78;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.5, y, w: 1.6, h: 0.6, rectRadius: 0.1, fill: { color: twins[i][2] }, line: { color: twins[i][2] } });
    s.addText(twins[i][0], { x: 4.5, y, w: 1.6, h: 0.6, fontSize: 14, bold: true, align: "center", valign: "middle", color: C.background1, isTextBox: true, margin: 0 });
    s.addText(twins[i][1], { x: 6.3, y, w: 6.4, h: 0.6, fontSize: 15, fontFace: "Courier New", color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  }
  card(s, 4.5, 6.35, 8.2, 0.55, "FFF4E5", "gotcha");
  s.addText("3,774 labelled chunks, split by document.  EDA caught a cheat: fragments were 40% shorter, so I made every twin the same length.",
    { x: 4.65, y: 6.35, w: 8.0, h: 0.55, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  notes(s, "The data is real: forty-six protocols, analysis plans and consent forms from ClinicalTrials.gov, covering thirty-one trials and over sixteen hundred pages. The challenge is that nobody labels bad chunks of text, so I created them. Every clean chunk got an evil twin: OCR noise, shuffled sentences, fake patient identifiers, or a broken fragment. That gave me about three thousand eight hundred labelled chunks. And a fun twist: my exploratory analysis caught the first dataset cheating. Fragments were forty percent shorter, so I made every twin the same length.");

  // ------------------------------------------------------------------ 5. training sweep
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Data and model" });
  s.addText("11 training runs, 2 GPUs, 1 winner", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Best validation macro-F1", labels: ["MiniLM-L6", "MiniLM-L12", "DistilBioBERT", "TinyBioBERT", "DistilBERT"], values: [0.515, 0.713, 0.750, 0.758, 0.760] }], {
    x: 0.6, y: 1.5, w: 7.4, h: 5.2, barDir: "bar", chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", valAxisMinVal: 0.4, valAxisMaxVal: 0.85, valAxisLabelFormatCode: "0.00", showLegend: false,
    showTitle: true, title: "Best validation macro-F1 per backbone", titleFontSize: 14, titleColor: "1B2A33", barGapWidthPct: 60, ...chartText,
  });
  const wins = [
    ["DistilBERT wins", "0.760 val · 0.777 test macro-F1", fa.FaTrophy, HEX.accent3],
    ["TinyBioBERT: nearly tied", "5× smaller (14M vs 66M parameters)", fa.FaFeather, HEX.accent1],
    ["53 seconds on a Colab T4", "vs ~8 hours estimated on my 2 GB laptop GPU", fa.FaBolt, HEX.accent2],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.6 + i * 1.7;
    card(s, 8.4, y, 4.3, 1.45, HEX.lt2, wins[i][0]);
    await circleIcon(s, wins[i][2], 8.6, y + 0.3, 0.8, wins[i][3]);
    s.addText([{ text: wins[i][0], options: { bold: true, breakLine: true, fontSize: 16 } }, { text: wins[i][1], options: { fontSize: 13, color: "4A5A63" } }],
      { x: 9.55, y: y + 0.1, w: 3.05, h: 1.25, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  }
  notes(s, "Next, training. I fine-tuned five transformer models in eleven training runs: the small ones on my laptop, the bigger ones on a free Colab GPU. DistilBERT won, with a validation score of 0.76. But the tiny biomedical model, five times smaller, was practically tied. And training the winner took just fifty-three seconds on Colab, compared with an estimated eight hours on my laptop.");

  // ------------------------------------------------------------------ 6. per-class
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Does the neural judge beat the rules? Mostly, yes", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Rules", labels: ["clean", "OCR noise", "shuffled", "PHI", "fragment"], values: [0.745, 0.864, 0.0, 0.995, 0.625] },
    { name: "TF-IDF + LR", labels: ["clean", "OCR noise", "shuffled", "PHI", "fragment"], values: [0.765, 0.905, 0.034, 0.967, 0.044] },
    { name: "DistilBERT", labels: ["clean", "OCR noise", "shuffled", "PHI", "fragment"], values: [0.876, 0.991, 0.086, 0.981, 0.949] },
  ], {
    x: 0.6, y: 1.5, w: 8.2, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: ["9FB4BA", HEX.accent3, HEX.accent1],
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t",
    showTitle: true, title: "Test F1 per defect type (868 unseen chunks)", titleFontSize: 14, titleColor: "1B2A33", barGapWidthPct: 50, ...chartText,
  });
  card(s, 9.2, 1.6, 3.5, 2.35, HEX.dk2, "macro");
  s.addText([{ text: "0.65 → 0.78", options: { fontSize: 40, bold: true, breakLine: true } }, { text: "macro-F1: rules → fine-tuned model", options: { fontSize: 14 } }],
    { x: 9.4, y: 1.7, w: 3.15, h: 2.15, color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
  card(s, 9.2, 4.2, 3.5, 2.45, "FDECEC", "nemesis");
  await circleIcon(s, fa.FaShuffle, 9.4, 4.4, 0.7, HEX.accent5);
  s.addText([{ text: "Our nemesis: shuffled text", options: { bold: true, breakLine: true, fontSize: 15 } }, { text: "F1 0.09. Each sentence still reads fine on its own, so the model shrugs.", options: { fontSize: 13 } }],
    { x: 9.4, y: 5.15, w: 3.15, h: 1.45, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  notes(s, "So, does the neural judge beat the rules? Mostly, yes. On eight hundred and sixty-eight chunks it had never seen, the macro-F1 score goes from 0.65 for hand-written rules to 0.78. It's almost perfect on OCR noise and patient identifiers, and it's the only approach that really catches broken fragments. Its nemesis is shuffled text: each sentence still reads fine on its own, so the model just shrugs.");

  // ------------------------------------------------------------------ 7. gate
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Does the gate keep junk out?", { placeholder: "title" });
  const gate = [["0.80", "precision"], ["0.75", "recall"], ["12 / 16", "bad documents blocked"]];
  for (let i = 0; i < 3; i++) {
    card(s, 0.6, 1.55 + i * 1.5, 3.6, 1.3, i === 2 ? HEX.dk2 : HEX.lt2, `gate${i}`);
    s.addText([{ text: gate[i][0], options: { fontSize: 40, bold: true, breakLine: true } }, { text: gate[i][1], options: { fontSize: 14 } }],
      { x: 0.85, y: 1.55 + i * 1.5, w: 3.2, h: 1.3, color: i === 2 ? HEX.lt1 : HEX.dk2, isTextBox: true, margin: 0, valign: "middle" });
  }
  s.addText("31 files from 7 documents the model never saw · recall 0.69 → 0.75 thanks to the neural judge",
    { x: 0.6, y: 6.1, w: 3.6, h: 0.6, fontSize: 11, italic: true, color: "6B7B84", isTextBox: true, margin: 0 });
  s.addChart(pres.charts.BAR, [{ name: "Kept out of the vector DB", labels: ["OCR noise", "PHI", "Layout lost", "Scanned", "Shuffled", "Missing sections", "Truncated"], values: [1, 1, 1, 1, 1, 0.25, 0] }], {
    x: 4.6, y: 1.5, w: 8.1, h: 4.6, barDir: "col", chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0%", valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisLabelFormatCode: "0%", showLegend: false,
    showTitle: true, title: "Share of degraded documents kept out, by defect", titleFontSize: 14, titleColor: "1B2A33", barGapWidthPct: 55, ...chartText,
  });
  s.addText("You can't spot what isn't there: missing and truncated content still slips past chunk-level checks.",
    { x: 4.6, y: 6.2, w: 8.1, h: 0.6, fontSize: 14, italic: true, color: C.text2, isTextBox: true, margin: 0 });
  notes(s, "At the document level, on files the model never saw, the gate catches bad documents with eighty percent precision and seventy-five percent recall, and keeps twelve of sixteen damaged files out of the vector database. OCR noise, patient data, lost layouts and scans are always caught. The weak spot is missing content: the text that's left is perfectly clean, and you can't spot what isn't there.");

  // ------------------------------------------------------------------ 8. RAG
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Does gating make RAG answers better?", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Gated", labels: ["Context precision", "Context recall", "Answer correctness"], values: [0.286, 0.171, 0.081] },
    { name: "Ungated", labels: ["Context precision", "Context recall", "Answer correctness"], values: [0.238, 0.143, 0.066] },
  ], {
    x: 0.6, y: 1.5, w: 7.8, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent1, "9FB4BA"], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.35, valAxisLabelFormatCode: "0.00",
    showLegend: true, legendPos: "t", showTitle: true, title: "35 registry questions, same files, with vs without the gate", titleFontSize: 14, titleColor: "1B2A33", barGapWidthPct: 60, ...chartText,
  });
  const rag = [["+20%", "more relevant passages retrieved (0.24 → 0.29)", fa.FaMagnifyingGlassPlus, HEX.accent1],
               ["25% fewer chunks", "1,576 instead of 2,088 to store and search", fa.FaDatabase, HEX.accent6],
               ["Honest caveat", "small pilot, answers without an LLM; real LLM answers are next", fa.FaFlask, HEX.accent3]];
  for (let i = 0; i < 3; i++) {
    const y = 1.6 + i * 1.7;
    card(s, 8.8, y, 3.9, 1.45, HEX.lt2, rag[i][0]);
    await circleIcon(s, rag[i][2], 9.0, y + 0.3, 0.8, rag[i][3]);
    s.addText([{ text: rag[i][0], options: { bold: true, breakLine: true, fontSize: 16 } }, { text: rag[i][1], options: { fontSize: 12, color: "4A5A63" } }],
      { x: 9.95, y: y + 0.1, w: 2.65, h: 1.25, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  }
  notes(s, "And the big question: does gating actually make RAG better? I built two knowledge bases from the same files, one with the gate and one without. The gated one retrieved about twenty percent more relevant passages while storing a quarter fewer chunks. It's a small pilot, so the gains are modest, but they point in the right direction.");

  // ------------------------------------------------------------------ 9. lessons
  pres.addSection({ title: "Wrap-up" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Wrap-up" });
  s.addText("What I learned and what's next", { placeholder: "title" });
  const learn = [["EDA saves you from yourself", "It caught my model cheating on chunk length before it fooled me.", fa.FaMagnifyingGlass, HEX.accent2],
                 ["Small and domain-specific is enough", "A 14M biomedical model matched a 66M general one.", fa.FaFeather, HEX.accent1],
                 ["Some defects need the big picture", "Shuffled or missing content needs document-level judges.", fa.FaPuzzlePiece, HEX.accent6]];
  for (let i = 0; i < 3; i++) {
    const y = 1.55 + i * 1.65;
    card(s, 0.6, y, 6.6, 1.45, HEX.lt2, learn[i][0]);
    await circleIcon(s, learn[i][2], 0.8, y + 0.3, 0.85, learn[i][3]);
    s.addText([{ text: learn[i][0], options: { bold: true, breakLine: true, fontSize: 17 } }, { text: learn[i][1], options: { fontSize: 14, color: "4A5A63" } }],
      { x: 1.85, y: y + 0.1, w: 5.2, h: 1.25, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  }
  card(s, 7.6, 1.55, 5.1, 4.75, HEX.dk2, "next_steps");
  s.addImage({ data: await icon(fa.FaRocket, HEX.accent3), x: 7.9, y: 1.8, w: 0.6, h: 0.6 });
  s.addText("Next steps", { x: 8.65, y: 1.8, w: 3.8, h: 0.6, fontSize: 22, bold: true, color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
  s.addText([
    { text: "Run the LLM judge with open-source models and compare cost", options: { bullet: true, breakLine: true } },
    { text: "Document-level coherence checks for shuffled or missing content", options: { bullet: true, breakLine: true } },
    { text: "Normalise text before deduplication", options: { bullet: true, breakLine: true } },
    { text: "Learn from real reviewer decisions; add OCR and eTMF connectors", options: { bullet: true } },
  ], { x: 7.9, y: 2.65, w: 4.6, h: 3.5, fontSize: 17, color: C.background1, paraSpaceAfter: 16, isTextBox: true, margin: 0, valign: "top" });
  notes(s, "Three lessons. Exploratory analysis saves you from yourself. A small domain-specific model can match a big general one. And some defects need the big picture, not chunk-by-chunk checks. Next, I'd add an open-source LLM judge, document-level coherence checks, and learning from real reviewer decisions.");

  // ------------------------------------------------------------------ 10. demo
  pres.addSection({ title: "Demo" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Demo" });
  s.addText("Live demo: ClinReady in action", { placeholder: "title" });
  const demo = [["1", "Upload a document", "PDF, Word, PowerPoint or text", fa.FaFileArrowUp],
                ["2", "Watch the agents work", "each step and decision, live", fa.FaPersonRunning],
                ["3", "Open the trace & dashboards", "quality, cost, latency per agent", fa.FaChartColumn],
                ["4", "Ask the RAG assistant", "answers with cited sources", fa.FaComments]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.6, 2.85, 2.55, HEX.lt2, `demo${i}`);
    await circleIcon(s, demo[i][3], x + 0.95, 1.85, 0.95, HEX.accent1);
    s.addText([{ text: demo[i][0] + ". " + demo[i][1], options: { bold: true, breakLine: true, fontSize: 16 } }, { text: demo[i][2], options: { fontSize: 13, color: "4A5A63" } }],
      { x: x + 0.2, y: 2.95, w: 2.45, h: 1.4, align: "center", color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  }
  const thr = [["~4 s", "per document (T4 GPU)"], ["2.4 ms", "per chunk classification"], ["$0", "offline mode, no API key"], ["26", "automated tests passing"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.1;
    card(s, x, 4.5, 2.85, 1.7, HEX.dk2, `thr${i}`);
    s.addText([{ text: thr[i][0], options: { fontSize: 34, bold: true, breakLine: true } }, { text: thr[i][1], options: { fontSize: 13 } }],
      { x: x + 0.2, y: 4.5, w: 2.45, h: 1.7, align: "center", color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
  }
  notes(s, "Now, let's move on to the demo and see ClinReady in action.");

  // ------------------------------------------------------------------ 11. thanks (after the demo)
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "Title Dark", sectionTitle: "Close" });
  s.addText("Thank you!", { placeholder: "title" });
  s.addText([
    { text: "Clean documents in, trustworthy answers out.", options: { breakLine: true, italic: true } },
    { text: "github.com/USD-Applied-AI/Final_Capstone_Project", options: { fontSize: 18 } },
  ], { placeholder: "body" });
  await circleIcon(s, fa.FaGithub, 0.8, 0.8, 1.1, HEX.accent1);
  notes(s, "[After the demo] That's ClinReady: clean documents in, trustworthy answers out. The code, notebooks and report are on GitHub. Thank you!");

  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
