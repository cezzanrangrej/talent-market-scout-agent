(() => {
  const CURRENCY_SYMBOLS = {
    USD: "$",
    GBP: "£",
    EUR: "€",
    CAD: "CA$",
    AUD: "A$",
    INR: "₹",
  };

  function getOrCreateUserId() {
    try {
      const key = "scout_user_id";
      let uid = window.localStorage.getItem(key);
      if (!uid) {
        uid = `user-${Math.random().toString(36).slice(2, 10)}`;
        window.localStorage.setItem(key, uid);
      }
      return uid;
    } catch (_) {
      return "default";
    }
  }

  const state = {
    userId: getOrCreateUserId(),
    countryLabel: "India",
    mockMode: false,
    preferredCurrency: "",
    activeThreadId: null,
    activeController: null,
    steps: [],
    lastResult: null,
  };

  const el = (id) => document.getElementById(id);

  const screens = {
    intake: el("screen-intake"),
    clarify: el("screen-clarify"),
    progress: el("screen-progress"),
    brief: el("screen-brief"),
  };

  function showScreen(name) {
    Object.entries(screens).forEach(([key, node]) => {
      node.classList.toggle("hidden", key !== name);
    });
  }

  function updateHeaderLabel(overrideLabel = null) {
    const btn = el("datasource-toggle");
    if (overrideLabel) {
      btn.textContent = overrideLabel;
      return;
    }
    const modeText = state.mockMode ? "Mock mode" : "Live mode";
    btn.textContent = `Data source: Adzuna ${state.countryLabel} · ${modeText}`;
  }

  function formatCurrency(amount, currency) {
    if (amount === null || amount === undefined || Number.isNaN(Number(amount))) {
      return "Withheld";
    }
    const code = (currency || "USD").toUpperCase();
    const sym = CURRENCY_SYMBOLS[code] || `${code} `;
    return `${sym}${Math.round(Number(amount)).toLocaleString("en-US")}`;
  }

  function initDefaultSteps() {
    state.steps = [
      { id: "intake", title: "Read your request", subtitle: null, status: "running" },
      { id: "plan", title: "Planned the search", subtitle: null, status: "waiting" },
      { id: "fetch_0", title: "Fetch postings", subtitle: null, status: "waiting" },
      { id: "analyze", title: "Analyse postings", subtitle: null, status: "waiting" },
      { id: "brief", title: "Write the brief", subtitle: null, status: "waiting" },
    ];
    renderProgressSteps();
  }

  function upsertStep(stepUpdate) {
    const idx = state.steps.findIndex((s) => s.id === stepUpdate.id);
    if (idx >= 0) {
      state.steps[idx] = { ...state.steps[idx], ...stepUpdate };
    } else {
      // Insert retry/broaden or reject steps right before "analyze"
      const analyzeIdx = state.steps.findIndex((s) => s.id === "analyze");
      if (analyzeIdx >= 0) {
        state.steps.splice(analyzeIdx, 0, stepUpdate);
      } else {
        state.steps.push(stepUpdate);
      }
    }
    renderProgressSteps();
  }

  function renderProgressSteps() {
    const container = el("progress-steps");
    container.replaceChildren();

    const statusTextMap = {
      done: "Done",
      running: "Running",
      waiting: "Waiting",
    };
    const statusClassMap = {
      done: "status-done",
      running: "status-running",
      waiting: "status-waiting",
    };

    state.steps.forEach((step) => {
      const row = document.createElement("div");
      row.className = "progress-row";

      const left = document.createElement("div");
      left.className = "step-text";

      const title = document.createElement("div");
      title.className = `step-title is-${step.status}`;
      title.textContent = step.title;
      left.appendChild(title);

      if (step.subtitle) {
        const sub = document.createElement("div");
        sub.className = "step-subtitle";
        sub.textContent = step.subtitle;
        left.appendChild(sub);
      }

      const right = document.createElement("div");
      right.className = `step-status ${statusClassMap[step.status] || "status-waiting"}`;
      right.textContent = statusTextMap[step.status] || "Waiting";

      row.appendChild(left);
      row.appendChild(right);
      container.appendChild(row);
    });
  }

  function renderBrief(result) {
    state.lastResult = result;
    if (result.data_source_label) {
      updateHeaderLabel(result.data_source_label);
    }
    if (result.user_preferences && typeof result.user_preferences.preferred_currency !== "undefined") {
      const savedCur = result.user_preferences.preferred_currency || "";
      state.preferredCurrency = savedCur;
      const sel = el("currency-pref-select");
      if (sel) sel.value = savedCur;
    }

    const analytics = result.analytics || {};
    const salary = analytics.salary || {};
    const volume = analytics.volume || {};
    const confidence = analytics.confidence || {};
    const brief = result.brief || {};
    const samplePostings = analytics.sample_postings || [];

    el("brief-title").textContent = result.display_title || result.raw_query || "Talent Market Brief";

    const isOutOfScope = Boolean(result.out_of_scope);
    const isPrefUpdate = Boolean(result.brief_json && result.brief_json.preference_updated);
    el("kpi-grid").classList.toggle("hidden", isOutOfScope);
    el("skills-card").classList.toggle("hidden", isOutOfScope);
    el("postings-card").classList.toggle("hidden", isOutOfScope);
    el("caveats-card").classList.toggle("hidden", isOutOfScope);
    el("out-of-scope-card").classList.toggle("hidden", !isOutOfScope);

    // Broadening / out-of-scope notice banner
    const broadenBanner = el("broaden-banner");
    const retryCount = Number(result.retry_count || 0);
    if (isPrefUpdate) {
      el("brief-title").textContent = "Preferences updated";
      broadenBanner.textContent = result.off_topic_reason || "Saved preference in long-term memory.";
      broadenBanner.classList.remove("hidden");
    } else if (isOutOfScope) {
      const reason = result.off_topic_reason || "This input is not a job-market or hiring query.";
      broadenBanner.textContent = `Out of scope: ${reason} No job-board search was executed.`;
      broadenBanner.classList.remove("hidden");
    } else if (retryCount > 0) {
      const detail = result.broaden_summary || "Search filters and geographic scope were expanded";
      broadenBanner.textContent =
        `Search was broadened ${retryCount} time(s). ${detail}. Read the figures with that in mind.`;
      broadenBanner.classList.remove("hidden");
    } else {
      broadenBanner.classList.add("hidden");
    }

    const tipsList = el("out-of-scope-examples");
    tipsList.replaceChildren();
    if (isOutOfScope) {
      (brief.recommended_actions || []).forEach((tip) => {
        const li = document.createElement("li");
        li.textContent = tip;
        tipsList.appendChild(li);
      });
    }

    // Fetch errors banner
    const errorBanner = el("error-banner");
    const fetchErrors = result.fetch_errors || [];
    if (fetchErrors.length > 0) {
      errorBanner.textContent = `Data fetch notice: ${fetchErrors[0]}`;
      errorBanner.classList.remove("hidden");
    } else {
      errorBanner.classList.add("hidden");
    }

    // 3 KPI cards
    const dedupedCount = Number(volume.deduped_count || 0);
    const withSalary = Number(salary.total_with_salary || 0);
    el("kpi-postings").textContent = dedupedCount.toLocaleString("en-US");

    el("kpi-median").textContent = formatCurrency(salary.median, salary.currency);
    const fxTag = salary.native_currency
      ? ` · converted from ${salary.native_currency}`
      : "";
    el("kpi-median-caption").textContent = `from ${withSalary} of ${dedupedCount} postings with salary${fxTag}`;

    const topCompanies = volume.top_companies || [];
    if (topCompanies.length > 0) {
      const topCo = topCompanies[0];
      el("kpi-company").textContent = topCo.name || "—";
      const cCount = Number(topCo.count || 0);
      el("kpi-company-caption").textContent = `${cCount} ${cCount === 1 ? "posting" : "postings"}`;
    } else {
      el("kpi-company").textContent = "—";
      el("kpi-company-caption").textContent = "No employer breakdown";
    }

    // Summary
    el("brief-summary").textContent =
      brief.executive_summary || "No summary available for this query.";

    // Top skills
    const skillsBox = el("brief-skills");
    skillsBox.replaceChildren();
    const topSkills = (volume.top_skills || []).slice(0, 6);
    if (topSkills.length === 0) {
      const empty = document.createElement("div");
      empty.className = "posting-plain";
      empty.textContent = "No recurring technical skills met the extraction threshold.";
      skillsBox.appendChild(empty);
    } else {
      topSkills.forEach((sk) => {
        const row = document.createElement("div");
        row.className = "skill-row";

        const name = document.createElement("span");
        name.className = "skill-name";
        name.textContent = sk.name;

        const count = document.createElement("span");
        count.className = "skill-count";
        count.textContent = `${sk.count} of ${dedupedCount} postings`;

        row.appendChild(name);
        row.appendChild(count);
        skillsBox.appendChild(row);
      });
    }

    // Source postings
    const postingsBox = el("brief-postings");
    postingsBox.replaceChildren();
    if (samplePostings.length === 0) {
      const none = document.createElement("div");
      none.className = "posting-plain";
      none.textContent = "No matching source postings returned for this search.";
      postingsBox.appendChild(none);
    } else {
      samplePostings.slice(0, 5).forEach((post) => {
        const label = `${post.title || "Untitled role"} · ${post.company || "Unknown company"} · ${post.location || "Unspecified"}`;
        const url = typeof post.redirect_url === "string" ? post.redirect_url.trim() : "";
        if (url.startsWith("https://") || url.startsWith("http://")) {
          const link = document.createElement("a");
          link.className = "posting-link";
          link.href = url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = label;
          postingsBox.appendChild(link);
        } else {
          const span = document.createElement("div");
          span.className = "posting-plain";
          span.textContent = label;
          postingsBox.appendChild(span);
        }
      });
    }

    // What this data can't tell you
    const caveatsList = el("brief-caveats");
    caveatsList.replaceChildren();
    const coreCaveats = [
      "One job board only (Adzuna), so this is a sample of the market.",
      "Salary figures cover only postings that list one.",
      "A posting is not the same as an open seat.",
    ];
    const dynamicWarnings = (confidence.warnings || []).filter(Boolean);
    const allCaveats = [...coreCaveats];
    dynamicWarnings.forEach((w) => {
      if (!allCaveats.some((c) => c.toLowerCase() === String(w).toLowerCase())) {
        allCaveats.push(String(w));
      }
    });
    if (confidence.level) {
      const scoreTxt = typeof confidence.score === "number" ? ` (${confidence.score.toFixed(2)}/1.00)` : "";
      allCaveats.push(`Overall sample confidence: ${String(confidence.level).toUpperCase()}${scoreTxt}.`);
    }
    allCaveats.forEach((txt) => {
      const li = document.createElement("li");
      li.textContent = txt;
      caveatsList.appendChild(li);
    });

    // Footer thread & trace drawer
    el("brief-thread-footer").textContent =
      `Thread: ${result.thread_id || ""} · Outlook: ${brief.hiring_outlook || "N/A"}`;

    const metaGrid = el("trace-meta-grid");
    metaGrid.replaceChildren();
    const metaPairs = [
      ["Requested query", result.raw_query || "—"],
      ["Clarification", result.user_clarification || "None"],
      ["Effective location", result.effective_location || "—"],
      ["Reported vs. predicted pay", `${salary.reported_count || 0} reported / ${salary.predicted_count || 0} predicted`],
      ["P25 – P75 (IQR)", `${formatCurrency(salary.p25, salary.currency)} – ${formatCurrency(salary.p75, salary.currency)}`],
      ["Remote share", `${((Number(volume.remote_share || 0)) * 100).toFixed(1)}% (${volume.remote_count || 0}/${dedupedCount})`],
      [
        "Freshness (<=7d / 8-14d / 15-30d / >30d)",
        `${volume.recency_7d || 0} / ${volume.recency_14d || 0} / ${volume.recency_15_30d || 0} / ${volume.recency_30d_plus || 0}`,
      ],
      ["Total Adzuna count", Number(volume.total_api_count || 0).toLocaleString("en-US")],
    ];
    metaPairs.forEach(([k, v]) => {
      const div = document.createElement("div");
      const strong = document.createElement("strong");
      strong.textContent = `${k}: `;
      div.appendChild(strong);
      div.appendChild(document.createTextNode(String(v)));
      metaGrid.appendChild(div);
    });

    const extraBox = el("extra-brief-sections");
    extraBox.replaceChildren();
    const actions = brief.recommended_actions || [];
    if (actions.length > 0) {
      const heading = document.createElement("strong");
      heading.textContent = "Recommended actions:";
      extraBox.appendChild(heading);
      const ul = document.createElement("ul");
      ul.className = "caveat-list";
      ul.style.marginTop = "6px";
      actions.forEach((act) => {
        const li = document.createElement("li");
        li.textContent = act;
        ul.appendChild(li);
      });
      extraBox.appendChild(ul);
    }

    const traceList = el("trace-list");
    traceList.replaceChildren();
    (result.trace || []).forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      traceList.appendChild(li);
    });

    showScreen("brief");
  }

  async function consumeSseStream(response) {
    if (!response.ok) {
      let errMsg = `Request failed (HTTP ${response.status})`;
      try {
        const body = await response.json();
        if (body && body.detail) errMsg = String(body.detail);
      } catch (_) {}
      throw new Error(errMsg);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        if (!block.trim()) continue;
        let eventName = "message";
        const dataLines = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) continue;
        const payload = JSON.parse(dataLines.join("\n"));

        if (eventName === "started") {
          state.activeThreadId = payload.thread_id;
          el("scouting-heading").textContent = `Scouting ${payload.query || "roles"}`;
        } else if (eventName === "meta") {
          if (payload.scouting_label) {
            el("scouting-heading").textContent = `Scouting ${payload.scouting_label}`;
          }
          if (payload.data_source_label) {
            updateHeaderLabel(payload.data_source_label);
          }
        } else if (eventName === "step") {
          upsertStep(payload);
        } else if (eventName === "interrupt") {
          el("clarify-raw-query").textContent = payload.raw_query || "";
          el("clarify-headline").textContent = payload.headline || "Please clarify your request";
          el("clarify-detail").textContent = payload.detail || payload.question || "";
          el("clarify-thread-id").textContent = payload.thread_id || state.activeThreadId || "";
          el("clarify-input").value = "";
          el("clarify-error").classList.add("hidden");
          showScreen("clarify");
          el("clarify-input").focus();
          return;
        } else if (eventName === "complete") {
          renderBrief(payload);
          return;
        } else if (eventName === "error") {
          throw new Error(payload.message || "Unexpected error during run.");
        }
      }
    }
  }

  async function startRun(queryText) {
    const query = queryText.trim();
    const errEl = el("intake-error");
    if (!query) {
      errEl.textContent = "Please describe the role you want to scout.";
      errEl.classList.remove("hidden");
      el("query-input").focus();
      return;
    }
    errEl.classList.add("hidden");

    if (state.activeController) {
      state.activeController.abort();
    }
    state.activeController = new AbortController();
    state.activeThreadId = null;

    el("scouting-heading").textContent = `Scouting ${query}`;
    initDefaultSteps();
    showScreen("progress");

    try {
      const resp = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mock_mode: state.mockMode,
          user_id: state.userId,
        }),
        signal: state.activeController.signal,
      });
      await consumeSseStream(resp);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      errEl.textContent = err.message || "Failed to start scouting run.";
      errEl.classList.remove("hidden");
      showScreen("intake");
    }
  }

  async function resumeRun(answerText) {
    const answer = answerText.trim();
    const errEl = el("clarify-error");
    if (!answer) {
      errEl.textContent = "Please enter a clarification before continuing.";
      errEl.classList.remove("hidden");
      el("clarify-input").focus();
      return;
    }
    if (!state.activeThreadId) {
      resetToIntake();
      return;
    }
    errEl.classList.add("hidden");

    if (state.activeController) {
      state.activeController.abort();
    }
    state.activeController = new AbortController();

    el("scouting-heading").textContent = `Scouting ${answer}`;
    initDefaultSteps();
    showScreen("progress");

    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(state.activeThreadId)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer }),
        signal: state.activeController.signal,
      });
      await consumeSseStream(resp);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      errEl.textContent = err.message || "Failed to resume scouting run.";
      errEl.classList.remove("hidden");
      showScreen("clarify");
    }
  }

  function resetToIntake() {
    if (state.activeController) {
      state.activeController.abort();
      state.activeController = null;
    }
    state.activeThreadId = null;
    state.steps = [];
    updateHeaderLabel();
    el("intake-error").classList.add("hidden");
    el("clarify-error").classList.add("hidden");
    showScreen("intake");
    el("query-input").focus();
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  el("intake-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    startRun(el("query-input").value);
  });

  el("query-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      startRun(el("query-input").value);
    }
  });

  document.querySelectorAll(".chip[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const example = btn.getAttribute("data-example") || "";
      el("query-input").value = example;
      startRun(example);
    });
  });

  el("clarify-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    resumeRun(el("clarify-input").value);
  });

  el("start-over-btn").addEventListener("click", resetToIntake);
  el("new-search-btn").addEventListener("click", resetToIntake);
  el("brand-home").addEventListener("click", resetToIntake);

  el("datasource-toggle").addEventListener("click", () => {
    state.mockMode = !state.mockMode;
    updateHeaderLabel();
  });

  el("currency-pref-select").addEventListener("change", (ev) => {
    const selected = ev.target.value || "";
    state.preferredCurrency = selected;
    fetch("/api/preferences", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: state.userId,
        preferred_currency: selected || null,
      }),
    }).catch(() => {});
  });

  el("download-json-btn").addEventListener("click", () => {
    if (!state.lastResult) return;
    const slug = (state.lastResult.display_title || "market_brief")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "");
    triggerDownload(
      `${slug || "market_brief"}.json`,
      JSON.stringify(state.lastResult.brief_json || {}, null, 2),
      "application/json"
    );
  });

  el("download-md-btn").addEventListener("click", () => {
    if (!state.lastResult) return;
    const slug = (state.lastResult.display_title || "market_brief")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "");
    triggerDownload(
      `${slug || "market_brief"}.md`,
      state.lastResult.brief_markdown || "",
      "text/markdown"
    );
  });

  fetch("/api/config")
    .then((r) => (r.ok ? r.json() : null))
    .then((cfg) => {
      if (!cfg) return;
      const urlParams = new URLSearchParams(window.location.search);
      state.countryLabel = cfg.country_label || "US";
      state.mockMode = urlParams.get("mock") === "1" ? true : Boolean(cfg.mock_default);
      updateHeaderLabel();
    })
    .catch(() => {
      updateHeaderLabel();
    });

  fetch(`/api/preferences?user_id=${encodeURIComponent(state.userId)}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data || !data.preferences) return;
      const savedCur = data.preferences.preferred_currency || "";
      state.preferredCurrency = savedCur;
      const sel = el("currency-pref-select");
      if (sel) sel.value = savedCur;
    })
    .catch(() => {});
})();
