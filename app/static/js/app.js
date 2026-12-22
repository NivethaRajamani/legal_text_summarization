(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => Number(n).toLocaleString();
  const pct = (x) => `${Math.round(x * 100)}%`;
  let lastResult = null;

  /* ---------- theme ---------- */
  const root = document.documentElement;
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    $("#theme-toggle").textContent = t === "dark" ? "Light mode" : "Dark mode";
    try { localStorage.setItem("precis-theme", t); } catch (_) {}
  }
  let saved = null;
  try { saved = localStorage.getItem("precis-theme"); } catch (_) {}
  setTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("#theme-toggle").addEventListener("click", () => setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark"));

  /* ---------- toast + api ---------- */
  let toastTimer;
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 2600);
  }
  async function api(path, opts) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (_) {}
    if (!res.ok) {
      let detail = body && body.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
      throw new Error(detail || `Request failed (${res.status}).`);
    }
    return body;
  }

  /* ---------- model status ---------- */
  async function loadModelInfo() {
    const pill = $("#model-pill");
    try {
      const info = await api("/api/model-info");
      pill.textContent = `${info.model.split(/[\\/]/).pop()} on ${info.device}`;
      pill.title = `Pretrained, not fine-tuned. ${info.parameters_millions}M parameters, ${info.dtype}.`;
      pill.className = "pill live";
    } catch (e) {
      pill.textContent = "Model not loaded"; pill.className = "pill down"; pill.title = e.message;
    }
  }

  /* ---------- tabs ---------- */
  function showTab(name) {
    for (const id of ["summary", "inspect"]) {
      const on = id === name;
      $(`#tab-${id}`).setAttribute("aria-selected", on);
      $(`#panel-${id}`).hidden = !on;
    }
  }
  $("#tab-summary").addEventListener("click", () => showTab("summary"));
  $("#tab-inspect").addEventListener("click", () => showTab("inspect"));
  $(".tabs").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { showTab("inspect"); $("#tab-inspect").focus(); }
    if (e.key === "ArrowLeft") { showTab("summary"); $("#tab-summary").focus(); }
  });

  /* ---------- source pane ---------- */
  const source = $("#source");
  const updateCount = () => {
    const words = source.value.trim() ? source.value.trim().split(/\s+/).length : 0;
    $("#src-count").textContent = `${fmt(words)} words`;
  };
  source.addEventListener("input", updateCount);
  function backToEditing() {
    $("#source-view").hidden = true; source.hidden = false;
    $("#btn-back-edit").hidden = true; $("#view-note").hidden = true;
  }
  $("#btn-back-edit").addEventListener("click", backToEditing);

  $("#btn-sample").addEventListener("click", async () => {
    try { source.value = (await api("/api/sample")).text; backToEditing(); updateCount(); toast("Sample contract loaded."); }
    catch (e) { toast(e.message); }
  });
  $("#btn-clear").addEventListener("click", () => { source.value = ""; backToEditing(); updateCount(); resetResult(); });
  $("#btn-upload").addEventListener("click", () => $("#file").click());
  $("#file").addEventListener("change", (e) => {
    const f = e.target.files[0]; if (!f) return;
    if (f.size > 1_000_000) { toast("That file is over 1 MB. Use a smaller .txt file."); e.target.value = ""; return; }
    const r = new FileReader();
    r.onload = () => { source.value = r.result; backToEditing(); updateCount(); toast(`Loaded ${f.name}.`); };
    r.onerror = () => toast("The file could not be read as text.");
    r.readAsText(f, "utf-8"); e.target.value = "";
  });

  /* ---------- options ---------- */
  const longMode = () => document.querySelector('input[name="long_mode"]:checked').value;
  const hints = {
    truncate: "Fastest and scored best in testing, but clauses past the first 1,024 tokens are not covered.",
    chunk: "Summarises every section, then merges. Slower, compresses more, and can drop detail.",
  };
  document.querySelectorAll('input[name="long_mode"]').forEach((r) => r.addEventListener("change", () => ($("#long-hint").textContent = hints[longMode()])));
  const comp = $("#compression");
  comp.addEventListener("input", () => ($("#comp-out").textContent = comp.value === "0" ? "automatic" : `about ${comp.value}% of the source`));

  /* ---------- result states ---------- */
  function resetResult() {
    lastResult = null;
    for (const id of ["#result", "#loading", "#error"]) $(id).hidden = true;
    $("#empty").hidden = false; $("#btn-copy").disabled = true; $("#btn-download").disabled = true;
  }

  function markFacts(text, g) {
    const badNums = new Set(g.ungrounded_numbers), badTerms = new Set(g.ungrounded_terms);
    const re = /(\$?\d[\d,]*(?:\.\d+)?%?)|([A-Za-z][A-Za-z&'\-]*)/g;
    let out = "", last = 0, m;
    while ((m = re.exec(text))) {
      out += esc(text.slice(last, m.index)); last = m.index + m[0].length;
      if (m[1]) {
        const norm = m[1].replace(/[$%,]/g, "");
        out += badNums.has(norm)
          ? `<span class="fact bad" title="Not found in the source">${esc(m[1])}</span>`
          : `<span class="fact ok" data-num="${esc(norm)}" tabindex="0" role="button" title="Found in the source. Click to locate.">${esc(m[1])}</span>`;
      } else {
        out += badTerms.has(m[2].toLowerCase()) ? `<span class="term bad" title="Not found in the source">${esc(m[2])}</span>` : esc(m[2]);
      }
    }
    return out + esc(text.slice(last));
  }

  function locate(norm) {
    const src = source.value, re = /\d[\d,]*(?:\.\d+)?/g;
    let html = "", last = 0, m, count = 0;
    while ((m = re.exec(src))) {
      if (m[0].replace(/,/g, "") === norm) {
        html += esc(src.slice(last, m.index)) + `<mark${count === 0 ? ' id="first-hit"' : ""}>${esc(m[0])}</mark>`;
        last = m.index + m[0].length; count++;
      }
    }
    if (!count) { toast("That number was not found in the source."); return; }
    $("#source-view").innerHTML = html + esc(src.slice(last));
    source.hidden = true; $("#source-view").hidden = false;
    $("#btn-back-edit").hidden = false; $("#view-note").hidden = false;
    $("#view-note").textContent = `${count} match${count > 1 ? "es" : ""} for ${norm}`;
    $("#first-hit").scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }
  $("#summary").addEventListener("click", (e) => { const f = e.target.closest(".fact.ok"); if (f) locate(f.dataset.num); });
  $("#summary").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { const f = e.target.closest(".fact.ok"); if (f) { e.preventDefault(); locate(f.dataset.num); } } });

  function setMeter(barId, txtId, score, n, bad) {
    const bar = $(barId);
    bar.style.width = `${Math.round(score * 100)}%`;
    bar.className = bad === 0 ? "ok" : (barId === "#m-term" ? "warn" : "bad");
    $(txtId).textContent = n === 0 ? "none in summary" : `${n - bad} of ${n} found in source`;
  }

  function render(r) {
    lastResult = r;
    $("#empty").hidden = true; $("#loading").hidden = true; $("#error").hidden = true; $("#result").hidden = false;
    $("#summary").innerHTML = markFacts(r.summary, r.grounding);

    const w = $("#warning");
    w.hidden = !r.warning; $("#warning-text").textContent = r.warning || "";
    $("#btn-whole").hidden = !(r.warning && /Only the first/.test(r.warning) && longMode() === "truncate");

    $("#st-src").textContent = `${fmt(r.source_tokens)} tokens`;
    $("#st-sum").textContent = `${fmt(r.summary_tokens)} tokens`;
    $("#st-comp").textContent = `${(r.compression * 100).toFixed(1)}%`;
    $("#st-route").textContent = r.route;
    $("#st-time").textContent = r.elapsed_ms >= 1000 ? `${(r.elapsed_ms / 1000).toFixed(1)} s` : `${r.elapsed_ms} ms`;

    const g = r.grounding;
    setMeter("#m-num", "#m-num-txt", g.num_score, g.n_numbers, g.ungrounded_numbers.length);
    setMeter("#m-term", "#m-term-txt", g.term_score, g.n_terms, g.ungrounded_terms.length);
    const notes = [];
    if (r.guard_applied) notes.push("The guard keeps only sentences whose numbers appear in the source, so the number check is expected to be complete.");
    else notes.push("The guard is off, so unsupported numbers stay in the summary and are marked in red.");
    if (g.ungrounded_terms.length) notes.push(`Names not found in the source: ${g.ungrounded_terms.join(", ")}. Check these by hand.`);
    notes.push("This confirms facts are present in the source, not that they are used correctly.");
    $("#verify-note").textContent = notes.join(" ");

    const removed = $("#removed"); removed.hidden = !r.dropped_sentences.length;
    $("#removed-list").innerHTML = r.dropped_sentences.map((s) => `<li>${esc(s)}</li>`).join("");
    $("#btn-copy").disabled = false; $("#btn-download").disabled = false;
  }

  /* ---------- summarise ---------- */
  async function run() {
    const text = source.value.trim();
    if (text.length < 20) { toast("Add at least a sentence or two of text first."); source.focus(); return; }
    const btn = $("#btn-run"); btn.disabled = true; btn.textContent = "Summarising";
    $("#empty").hidden = true; $("#result").hidden = true; $("#error").hidden = true; $("#loading").hidden = false;
    $("#loading-title").textContent = longMode() === "chunk" ? "Summarising each section, then merging" : "Reading the document";
    const body = { text, long_mode: longMode(), guard: $("#guard").checked };
    if (comp.value !== "0") body.compression = Number(comp.value) / 100;
    try {
      render(await api("/api/summarize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }));
    } catch (e) {
      $("#loading").hidden = true; const box = $("#error"); box.hidden = false;
      box.textContent = `The document could not be summarised. ${e.message} Check that the server is running, or try a shorter document.`;
      $("#empty").hidden = true;
    } finally { btn.disabled = false; btn.textContent = "Summarise"; }
  }
  $("#btn-run").addEventListener("click", run);
  $("#btn-whole").addEventListener("click", () => { document.querySelector('input[name="long_mode"][value="chunk"]').checked = true; $("#long-hint").textContent = hints.chunk; run(); });
  source.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run(); });

  $("#btn-copy").addEventListener("click", async () => {
    if (!lastResult) return;
    try { await navigator.clipboard.writeText(lastResult.summary); toast("Summary copied."); } catch (_) { toast("Copy failed. Select the text and copy it manually."); }
  });
  $("#btn-download").addEventListener("click", () => {
    if (!lastResult) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lastResult.summary], { type: "text/plain;charset=utf-8" }));
    a.download = "summary.txt"; a.click(); URL.revokeObjectURL(a.href);
  });

  /* ---------- pipeline inspector ---------- */
  function tokChips(tokens, ids) { return `<div class="toks">${tokens.map((t, i) => `<span class="tok" title="token id ${ids[i]}">${esc(t)}<small>${ids[i]}</small></span>`).join("")}</div>`; }
  function kv(pairs) { return `<dl class="kv">${pairs.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>`; }

  function renderInspect(d) {
    const t = d.tokenisation, a = d.architecture, e = d.encoder, stages = [];
    stages.push(`<h3>Clean the text</h3><p class="why">Whitespace and line breaks are normalised. Numbering, defined terms and amounts are left untouched.</p><div class="doc" style="font-size:15px;white-space:pre-wrap">${esc(d.cleaned_preview)}${d.cleaned_preview.length >= 400 ? "&hellip;" : ""}</div>`);
    stages.push(`<h3>Split into tokens</h3><p class="why">A byte-level BPE tokeniser turns text into sub-word pieces, each with a numeric id. BART reads at most ${fmt(t.window)} tokens.</p>${kv([["Tokens in document", fmt(t.total_tokens)], ["Model window", fmt(t.window)], ["Truncated", t.truncated ? "yes" : "no"]])}<p class="hint" style="margin:12px 0 6px">First ${t.tokens.length} tokens</p>${tokChips(t.tokens, t.ids)}`);
    stages.push(`<h3>Model architecture</h3><p class="why">An encoder-decoder transformer. Learned positional embeddings tell the model word order, since attention alone has no sense of position. The weights are pretrained (transfer learning) and not fine-tuned.</p>${kv([["Hidden size", a.d_model], ["Encoder layers", a.encoder_layers], ["Decoder layers", a.decoder_layers], ["Attention heads", a.attention_heads], ["Max positions", a.max_positions], ["Position table", a.positional_embedding_table ? a.positional_embedding_table.join(" x ") : "n/a"], ["Parameters", `${a.parameters_millions}M`], ["Device", a.device]])}`);

    let heat = `<p class="hint">Attention weights were not returned by this model build.</p>`;
    if (e.heatmap) {
      const n = e.heatmap.length, mx = Math.max(...e.heatmap.flat());
      let cells = `<span></span>` + e.heatmap_tokens.map((x) => `<span class="h-col">${esc(x)}</span>`).join("");
      e.heatmap.forEach((row, i) => {
        cells += `<span class="h-lab">${esc(e.heatmap_tokens[i])}</span>`;
        cells += row.map((v) => `<span class="h-cell" style="opacity:${Math.max(.05, Math.sqrt(v / mx)).toFixed(2)}" title="${v.toFixed(3)}"></span>`).join("");
      });
      heat = `<p class="hint" style="margin:12px 0 8px">Layer 1, averaged over ${a.attention_heads} heads, first ${n} tokens. Darker means the row token attends more to the column token.</p><div class="heat" style="grid-template-columns:auto repeat(${n},20px)">${cells}</div>`;
    }
    stages.push(`<h3>Encoder: multi-head self-attention</h3><p class="why">Every token attends to every other token, in ${a.attention_heads} heads that each look at a different kind of relationship. The result is one context-aware vector per token.</p>${kv([["Encoder output", e.output_shape.join(" x ")], ["Attention tensor", e.attention_shape ? e.attention_shape.join(" x ") : "n/a"]])}${heat}`);

    const steps = d.decoder.steps.map((s) => `<div class="step"><b>Step ${s.step}</b><div class="cands">${s.candidates.map((c, i) => `<div class="cand${i === 0 ? " top" : ""}"><code>${esc(c.token)}</code><div class="bt"><i style="width:${Math.round(c.prob * 100)}%"></i></div><span>${c.prob.toFixed(3)}</span></div>`).join("")}</div></div>`).join("");
    stages.push(`<h3>Decoder: choosing the first words</h3><p class="why">The decoder cross-attends to the encoder output and scores every word in its vocabulary. This shows the top three candidates for the first ${d.decoder.steps.length} steps of a greedy pass. The real summary uses beam search, which keeps several candidates alive.</p><div class="steps">${steps}</div>`);
    stages.push(`<h3>Generate and check</h3><p class="why">Beam search writes the full summary, then the faithfulness guard removes sentences with numbers that are not in the source. Run it from the Summarise tab to see the checked result.</p><button class="ghost" type="button" id="go-summarise">Go to Summarise</button>`);

    const ol = $("#stages"); ol.innerHTML = stages.map((s) => `<li class="stage">${s}</li>`).join("");
    ol.hidden = false; $("#inspect-empty").hidden = true;
    $("#go-summarise").addEventListener("click", () => showTab("summary"));
  }

  $("#btn-inspect").addEventListener("click", async () => {
    const text = source.value.trim(), err = $("#inspect-error"); err.hidden = true;
    if (text.length < 20) { err.hidden = false; err.textContent = "There is no document to inspect. Add text in the Summarise tab first."; return; }
    const btn = $("#btn-inspect"); btn.disabled = true; btn.textContent = "Inspecting";
    try { renderInspect(await api("/api/dry-run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, steps: 8 }) })); }
    catch (e) { err.hidden = false; err.textContent = `The pipeline could not be inspected. ${e.message}`; }
    finally { btn.disabled = false; btn.textContent = "Inspect pipeline"; }
  });

  updateCount(); loadModelInfo();
})();
