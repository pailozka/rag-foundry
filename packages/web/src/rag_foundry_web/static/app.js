(() => {
  const form = document.getElementById("query-form");
  const queryInput = document.getElementById("query-input");
  const submitBtn = document.getElementById("submit-btn");
  const corpusSelect = document.getElementById("corpus-select");
  const healthBadge = document.getElementById("health-badge");
  const bucketFilters = document.getElementById("bucket-filters");
  const topKInput = document.getElementById("top-k-input");
  const rerankToggle = document.getElementById("rerank-toggle");
  const verifyToggle = document.getElementById("verify-toggle");
  const verifyWrap = document.getElementById("verify-wrap");
  const modeButtons = document.querySelectorAll(".mode-btn");
  const themeToggle = document.getElementById("theme-toggle");

  const phaseBar = document.getElementById("phase-bar");
  const phaseText = document.getElementById("phase-text");
  const draftBanner = document.getElementById("draft-banner");
  const degradedBanner = document.getElementById("degraded-banner");
  const answerCard = document.getElementById("answer-card");
  const confidencePill = document.getElementById("confidence-pill");
  const confidenceReason = document.getElementById("confidence-reason");
  const answerBody = document.getElementById("answer-body");
  const gapsBox = document.getElementById("gaps-box");
  const gapsList = document.getElementById("gaps-list");
  const citationsBox = document.getElementById("citations-box");
  const citationsList = document.getElementById("citations-list");
  const nextQBox = document.getElementById("next-q-box");
  const nextQBtn = document.getElementById("next-q-btn");
  const sourcesCard = document.getElementById("sources-card");
  const sourcesCount = document.getElementById("sources-count");
  const sourcesList = document.getElementById("sources-list");

  let mode = "chat";
  let corporaCatalog = [];

  themeToggle.addEventListener("click", () => {
    document.body.classList.toggle("dark");
  });

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = btn.dataset.mode;
      modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      submitBtn.textContent = mode === "chat" ? "Ask" : "Search";
      verifyWrap.classList.toggle("hidden", mode !== "chat");
    });
  });

  function renderBuckets(corpusName) {
    const entry = corporaCatalog.find((c) => c.name === corpusName);
    bucketFilters.innerHTML = "";
    if (!entry || !entry.buckets.length) return;
    entry.buckets.forEach((bucket) => {
      const label = document.createElement("label");
      label.className = "inline-ctrl";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = bucket;
      cb.className = "bucket-cb";
      const span = document.createElement("span");
      span.textContent = bucket;
      label.append(cb, span);
      bucketFilters.append(label);
    });
  }

  async function refreshHealth() {
    const corpus = corpusSelect.value || "";
    try {
      const res = await fetch(`/health?corpus=${encodeURIComponent(corpus)}`);
      const data = await res.json();
      const idx = data.index || {};
      if (idx.chroma_ready && idx.bm25_ready) {
        healthBadge.textContent = `ready (${idx.chunk_count} chunks)`;
        healthBadge.className = "badge badge-ok";
      } else {
        healthBadge.textContent = "index not built";
        healthBadge.className = "badge badge-warn";
      }
    } catch {
      healthBadge.textContent = "offline";
      healthBadge.className = "badge badge-bad";
    }
  }

  async function initCorpora() {
    try {
      const res = await fetch("/api/corpora");
      corporaCatalog = await res.json();
      if (!corpusSelect.value && corporaCatalog.length) {
        corpusSelect.value = corporaCatalog[0].name;
      }
      renderBuckets(corpusSelect.value);
    } catch {
      corporaCatalog = [];
    }
    await refreshHealth();
  }

  corpusSelect.addEventListener("change", () => {
    renderBuckets(corpusSelect.value);
    refreshHealth();
  });

  function selectedBuckets() {
    const checked = Array.from(document.querySelectorAll(".bucket-cb:checked")).map((c) => c.value);
    return checked.length ? checked : null;
  }

  function clearOutputs() {
    phaseBar.classList.add("hidden");
    draftBanner.classList.add("hidden");
    degradedBanner.classList.add("hidden");
    answerCard.classList.add("hidden");
    gapsBox.classList.add("hidden");
    citationsBox.classList.add("hidden");
    nextQBox.classList.add("hidden");
    sourcesCard.classList.add("hidden");
    answerBody.textContent = "";
    confidenceReason.textContent = "";
    gapsList.innerHTML = "";
    citationsList.innerHTML = "";
    sourcesList.innerHTML = "";
  }

  function renderSources(hits) {
    sourcesCount.textContent = String(hits.length);
    sourcesList.innerHTML = "";
    hits.forEach((hit, idx) => {
      const item = document.createElement("div");
      item.className = "source-item";

      const meta = document.createElement("div");
      meta.className = "source-meta";
      const title = document.createElement("span");
      title.textContent = `[${idx + 1}] ${hit.doc_id || "unknown"} | ${hit.heading_path || "(root)"} | score=${hit.score}`;
      meta.append(title);

      if (hit.is_draft === true) {
        const draftTag = document.createElement("span");
        draftTag.className = "badge badge-warn";
        draftTag.textContent = "DRAFT";
        meta.append(draftTag);
      }

      const body = document.createElement("pre");
      body.className = "source-text";
      body.textContent = hit.text || "";

      item.append(meta, body);
      sourcesList.append(item);
    });
    sourcesCard.classList.remove("hidden");
  }

  function applyFinalPayload(payload) {
    answerCard.classList.remove("hidden");
    answerBody.textContent = payload.answer || "";
    confidenceReason.textContent = payload.confidence_reason || "";

    const conf = (payload.confidence || "medium").toLowerCase();
    confidencePill.textContent = conf;
    confidencePill.className =
      conf === "high"
        ? "badge badge-ok"
        : conf === "low"
          ? "badge badge-bad"
          : "badge badge-warn";

    draftBanner.classList.toggle("hidden", !payload.draft_sources_used);
    degradedBanner.classList.toggle("hidden", !payload.degraded);

    gapsList.innerHTML = "";
    if (Array.isArray(payload.gaps) && payload.gaps.length) {
      payload.gaps.forEach((gap) => {
        const li = document.createElement("li");
        li.textContent = gap;
        gapsList.append(li);
      });
      gapsBox.classList.remove("hidden");
    } else {
      gapsBox.classList.add("hidden");
    }

    citationsList.innerHTML = "";
    if (Array.isArray(payload.citations) && payload.citations.length) {
      payload.citations.forEach((cit) => {
        const li = document.createElement("li");
        li.textContent = `${cit.doc_id || "unknown"} — ${cit.claim || ""}`;
        citationsList.append(li);
      });
      citationsBox.classList.remove("hidden");
    } else {
      citationsBox.classList.add("hidden");
    }

    if (payload.suggested_next_question) {
      nextQBtn.textContent = payload.suggested_next_question;
      nextQBox.classList.remove("hidden");
    } else {
      nextQBox.classList.add("hidden");
    }

    if (Array.isArray(payload.sources)) {
      renderSources(payload.sources);
    }
  }

  nextQBtn.addEventListener("click", () => {
    queryInput.value = nextQBtn.textContent || "";
    form.requestSubmit();
  });

  async function runStreamChat(body) {
    phaseBar.classList.remove("hidden");
    phaseText.textContent = "Retrieving passages…";
    answerCard.classList.remove("hidden");

    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const rawFrame = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        let eventName = "message";
        const dataLines = [];
        for (const line of rawFrame.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) continue;
        const payload = JSON.parse(dataLines.join("\n"));

        if (eventName === "status") {
          if (payload.phase === "retrieved") {
            phaseText.textContent = `Retrieved ${payload.passages} passages from ${payload.documents} documents`;
          } else if (payload.phase === "synthesizing") {
            phaseText.textContent = "Synthesizing grounded answer…";
          } else if (payload.phase === "verifying") {
            phaseText.textContent = `Verifying ${payload.claims} specific claim(s)…`;
          }
        } else if (eventName === "delta") {
          answerBody.textContent += payload.text || "";
        } else if (eventName === "done" || eventName === "degraded") {
          phaseText.textContent = eventName === "degraded" ? "Degraded fallback" : "Complete";
          applyFinalPayload(payload);
        }
      }
    }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query) return;

    clearOutputs();
    submitBtn.disabled = true;

    const payload = {
      query,
      corpus: corpusSelect.value || null,
      top_k: parseInt(topKInput.value, 10) || 10,
      buckets: selectedBuckets(),
      rerank: rerankToggle.checked,
    };

    try {
      if (mode === "search") {
        phaseBar.classList.remove("hidden");
        phaseText.textContent = "Searching…";
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        phaseText.textContent = `Found ${data.hits.length} passages`;
        renderSources(data.hits || []);
      } else {
        await runStreamChat({ ...payload, verify: verifyToggle.checked });
      }
    } catch (err) {
      phaseBar.classList.remove("hidden");
      phaseText.textContent = `Request error: ${err}`;
    } finally {
      submitBtn.disabled = false;
    }
  });

  initCorpora();
})();
