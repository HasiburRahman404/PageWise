// PageWise web page: ask /api/chat, show answers as cards with page tabs, show evidence on click.
const $ = (id) => document.getElementById(id);
const thread = $("thread"), form = $("composer"), input = $("q"), send = $("send");
const TYPE_NAMES = { text: "Text", table: "Table", figure: "Figure", formula: "Formula" };
const TAG = { table: "#0F8C7E", figure: "#D9821E", calc: "#6E4BD8", premise: "#2451D6", none: "#8A99B4" };

// Examples: one of each kind of content the hiring team tests
const TILES = [
  ["Table A.1.1", TAG.table, "Which algorithms are slow to scale to big data?"],
  ["Figure 7.1.1", TAG.figure, "Loan tree: income above 40k, debt ratio 0.5. Approve?"],
  ["Calculation", TAG.calc, "House-price model: 70 m², 5 years old. Price?"],
  ["False idea", TAG.premise, "Does ridge regression set weights to exactly zero?"],
];
const EXAMPLES = TILES.concat([
  ["Only in a figure", TAG.figure, "In the early stopping figure, at about which epoch is the stop line?"],
  ["Calculation", TAG.calc, "In the medical test example, if the disease affects 10% of people, what fraction of positive results are true cases?"],
  ["Not in the book", TAG.none, "How does the BERT model work?"],
]);

let history = [];
function load(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } }
function save(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage blocked: still works */ } }
function esc(t) { return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function el(tag, cls, html) { const n = document.createElement(tag); if (cls) n.className = cls; if (html !== undefined) n.innerHTML = html; return n; }

function tableHtml(markdown) {
  const rows = markdown.trim().split("\n").filter((l) => l.startsWith("|") && !/^\|[-\s|]+\|$/.test(l));
  const cells = (l) => l.slice(1, -1).split("|").map((c) => esc(c.trim()));
  const [head, ...body] = rows.map(cells);
  return `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    body.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

// ---------- Evidence drawer ----------
function openEvidence(source, assets) {
  const asset = assets.find((a) => source.label && a.label === source.label);
  const colors = { text: "var(--t-text)", table: "var(--t-table)", figure: "var(--t-figure)", formula: "var(--t-formula)" };
  $("ev-kind").textContent = TYPE_NAMES[source.type] || "Source";
  $("ev-kind").style.setProperty("--c", colors[source.type]);
  $("ev-title").textContent = source.label || `Section ${source.section}`;
  $("ev-where").textContent = `Section ${source.section}, PDF page ${source.page}`;
  if (asset?.type === "figure") $("ev-body").innerHTML = `<img src="${esc(asset.url)}" alt="${esc(source.label)}, from the book">`;
  else if (asset?.type === "table") $("ev-body").innerHTML = tableHtml(asset.markdown);
  else $("ev-body").innerHTML = `<p class="ev-text">This part of the answer comes from the book's text in section ${esc(source.section)}, on PDF page ${source.page}.</p>`;
  $("evidence").classList.add("open"); $("evidence").setAttribute("aria-hidden", "false");
  $("scrim").hidden = false; $("ev-close").focus();
}
function closeEvidence() {
  $("evidence").classList.remove("open"); $("evidence").setAttribute("aria-hidden", "true");
  $("scrim").hidden = !$("sidebar").classList.contains("open");
}

// ---------- Chat ----------
function addQuestion(text) { $("welcome")?.remove(); const q = el("div", "q"); q.append(el("p", "", esc(text))); thread.append(q); }

function addAnswer(entry) {
  const card = el("article", "card");
  const d = entry.data;
  if (entry.error) {
    card.classList.add("error");
    card.innerHTML = `<div class="notice"><span class="icon">!</span><div><h3>Could not answer</h3><p>${esc(entry.error)}</p></div></div>`;
  } else if (d.sources.length === 0 && /^i don't know/i.test(d.answer)) {
    // Show the exact answer the API gives ("I don't know. The book does not cover this.")
    card.innerHTML = `<div class="notice"><span class="icon">i</span><div><h3>${esc(d.answer)}</h3>
      <p>PageWise answers only from <em>Machine Learning Essentials</em>, so it will not guess.
      Try a topic from the contents on the left.</p></div></div>`;
  } else {
    let text = d.answer;
    if (d.working) text = text.replace("Working: " + d.working, "").replace(d.working, "").trim();
    const tabs = el("div", "tabs");
    d.sources.forEach((s) => {
      const t = el("button", `tab ${s.type}`, esc(s.label || `Section ${s.section.split(" ")[0]}`) + ` · p${s.page}`);
      t.title = `Show the evidence: section ${s.section}, PDF page ${s.page}`;
      t.onclick = () => openEvidence(s, d.assets || []);
      tabs.append(t);
    });
    card.append(tabs);
    card.append(el("div", "body", text.split(/\n+/).filter(Boolean).map((p) => `<p>${esc(p)}</p>`).join("")));
    if (d.working) card.append(el("div", "working", `<p>Calculated in Python</p><pre>${esc(d.working)}</pre>`));
    const first = d.sources[0];
    const foot = el("div", "card-foot", `<span class="where">${first ? `From section ${esc(first.section)}, PDF page ${first.page}` : ""}</span>` +
      (d.latency_ms ? `<span>${(d.latency_ms / 1000).toFixed(1)} s, ${(d.usage.input_tokens || 0) + (d.usage.output_tokens || 0)} tokens</span>` : ""));
    const copy = el("button", "link", "Copy");
    copy.onclick = async () => { try { await navigator.clipboard.writeText(d.answer); copy.textContent = "Copied"; } catch { copy.textContent = "Copy failed"; } };
    foot.append(copy);
    card.append(foot);
  }
  thread.append(card);
  (thread.querySelector(".q:last-of-type") || card).scrollIntoView({ behavior: "smooth", block: "start" });
}

async function ask(question) {
  question = question.trim();
  if (!question || send.disabled) return;
  closeSidebar();
  send.disabled = true;
  addQuestion(question);
  const wait = el("div", "card thinking", `<span class="bars" aria-hidden="true"><i></i><i></i><i></i></span> Searching the book and checking the pages…`);
  thread.append(wait); wait.scrollIntoView({ behavior: "smooth", block: "end" });
  let entry;
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    const body = await res.json();
    entry = res.ok ? { question, data: body } : { question, error: typeof body.detail === "string" ? body.detail : "The question could not be read." };
  } catch {
    entry = { question, error: "Cannot reach the PageWise server. Check that it is running, then ask again." };
  }
  wait.remove();
  addAnswer(entry);
  if (!entry.error) { history.push(entry); save("pagewise-chat", history.slice(-30)); }
  send.disabled = false; input.focus();
}

// ---------- Sidebar: examples + contents ----------
function exampleButton([tag, color, question], cls) {
  const b = el("button", cls, `<small>${esc(tag)}</small><span>${esc(question)}</span>`);
  b.title = question;
  b.style.setProperty("--tag", color);
  b.onclick = () => ask(question);
  return b;
}
EXAMPLES.forEach((ex) => { const li = el("li"); li.append(exampleButton(ex, "example")); $("examples").append(li); });
TILES.forEach((ex) => $("tiles")?.append(exampleButton(ex, "tile")));

async function loadContents() {
  try {
    const res = await fetch("/api/outline");
    if (!res.ok) throw new Error();
    const { chapters } = await res.json();
    $("toc").innerHTML = "";
    chapters.forEach((ch) => {
      const box = el("details");
      box.append(el("summary", "", `<span class="num">${esc(ch.number)}</span><span>${esc(ch.title)}</span>`));
      const list = el("ul");
      const name = ch.number === "A" ? "the appendix" : `chapter ${ch.number}`;
      const sum = el("li", "summary-row");
      const sb = el("button", "", `<span>Summary of this chapter</span>`);
      sb.onclick = () => ask(`What does ${name} (${ch.title}) cover?`);
      sum.append(sb); list.append(sum);
      ch.sections.forEach((s) => {
        const li = el("li");
        const b = el("button", "", `<span>${esc(s.number)} ${esc(s.title)}</span><span class="pg">p${s.page}</span>`);
        b.onclick = () => ask(`Explain section ${s.number} ${s.title}.`);
        li.append(b); list.append(li);
      });
      box.append(list); $("toc").append(box);
    });
  } catch {
    $("toc").innerHTML = `<p class="side-hint">The contents are not available yet. Build the index, then reload.</p>`;
  }
}

async function loadStatus() {
  try {
    const h = await (await fetch("/health")).json();
    const ready = h.index_ready && h.llm_key_set;
    $("status-dot").className = `status-dot ${ready ? "ok" : "bad"}`;
    $("status-text").title = `${h.chunks} passages indexed, answering with ${h.llm_model}`;
    $("status-text").textContent = ready ? `Ready, ${h.chunks} passages indexed`
      : (!h.index_ready ? "The book index is not built yet" : "No LLM key set in .env");
  } catch { $("status-dot").className = "status-dot bad"; $("status-text").textContent = "Server not reachable"; }
}

// ---------- Small controls ----------
function closeSidebar() { $("sidebar").classList.remove("open"); $("menu").setAttribute("aria-expanded", "false"); $("scrim").hidden = !$("evidence").classList.contains("open"); }
$("menu").onclick = () => { $("sidebar").classList.add("open"); $("menu").setAttribute("aria-expanded", "true"); $("scrim").hidden = false; };
$("scrim").onclick = () => { closeEvidence(); closeSidebar(); };
$("ev-close").onclick = closeEvidence;
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeEvidence(); closeSidebar(); } });
form.addEventListener("submit", (e) => { e.preventDefault(); const q = input.value; input.value = ""; input.style.height = "auto"; ask(q); });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = input.scrollHeight + "px"; });
function setDark(on) { document.documentElement.dataset.theme = on ? "dark" : ""; $("night").setAttribute("aria-pressed", String(on)); $("night").textContent = on ? "Light mode" : "Dark mode"; save("pagewise-dark", on); }
$("night").onclick = () => setDark(document.documentElement.dataset.theme !== "dark");
$("clear").onclick = () => { history = []; save("pagewise-chat", []); location.reload(); };

setDark(load("pagewise-dark", false));
history = load("pagewise-chat", []);
history.forEach((entry) => { addQuestion(entry.question); addAnswer(entry); });
loadContents();
loadStatus();
