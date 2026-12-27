/* ==========================================================================
   MERCATOR — Custom UI Components & 60fps Cached Controller
   Zero native OS popups · AbortController debounced loading bar
   ========================================================================== */

(() => {
  "use strict";

  const CLUSTER_COLORS = [
    "#94A3B8", // Cool Steel Slate
    "#38BDF8", // Muted Ice Cyan
    "#A78BFA", // Soft Slate Violet
    "#34D399", // Muted Emerald
    "#FBBF24", // Warm Ochre
    "#F472B6", // Muted Rose
    "#2DD4BF", // Soft Teal
    "#FB923C", // Muted Amber
    "#818CF8", // Soft Periwinkle
    "#A3E635", // Soft Olive
  ];

  const VARIANT_COLORS = {
    abnvol_16h: "#94A3B8",
    dcim_16h: "#10B981",
    dcim_12h_fast: "#38BDF8",
    dcim_24h_slow: "#A78BFA",
    dcim_16h_consensus: "#F59E0B",
    baseline_16h: "#F472B6",
  };

  const TOKEN_MAP = {
    dcim: "DCIM",
    abnvol: "AbnVol",
    spy: "SPY",
    baseline: "Baseline",
    benchmark: "Benchmark",
    fast: "Fast",
    slow: "Slow",
    consensus: "Consensus",
  };

  const MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
  ];

  function variantLabel(code) {
    if (!code) return "";
    const raw = String(code);
    if (raw.toLowerCase().startsWith("benchmark_")) {
      return `${raw.slice(10).toUpperCase()} Benchmark`;
    }
    return raw
      .split("_")
      .map((part) => {
        const low = part.toLowerCase();
        if (TOKEN_MAP[low]) return TOKEN_MAP[low];
        if (/^\d+h$/i.test(part)) return part.toLowerCase();
        return part.charAt(0).toUpperCase() + part.slice(1);
      })
      .join(" ");
  }

  function macroPresentation(sig) {
    const ctx = sig?.macro_context || "NONE";
    if (ctx === "AGREE") {
      return {
        label: "Macro Tailwind",
        cls: "tag-up",
        barColor: "var(--up)",
        effect: "Reinforces signal confidence",
      };
    }
    if (ctx === "CONFLICT" || ctx === "CONTRADICT") {
      return {
        label: sig?.macro_veto ? "Macro Veto" : "Macro Headwind",
        cls: "tag-down",
        barColor: "var(--down)",
        effect: sig?.macro_veto
          ? "Opposes weak signal — gated to NEUTRAL"
          : "Opposes signal — reduces confidence",
      };
    }
    return {
      label: "No Macro Overlap",
      cls: "tag-neutral",
      barColor: "var(--muted)",
      effect: "Driven purely by company news",
    };
  }

  function formatDatePretty(iso) {
    if (!iso) return "";
    const d = new Date(iso.replace(" UTC", "Z").replace(" ", "T"));
    if (Number.isNaN(d.getTime())) return iso.slice(0, 16);
    return (
      d.toLocaleString("en-US", {
        month: "short",
        day: "numeric",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        timeZone: "UTC",
      }) + " UTC"
    );
  }

  const state = {
    activeTab: "pipeline",
    allTickers: [],
    tradeTickers: [],
    selectedDocHash: null,
    selectedVariant: "dcim_16h",
    selectedDualTicker: null,
    currentTrace: null,
    traceCache: new Map(),
    wizardStep: 0,
    clusterDates: [],
    clusterDatesSet: new Set(),
    clusterDatesPromise: null,
    clusterDateIdx: -1,
    clusterDate: null,
    calYear: 2025,
    calMonth: 0,
    clusterMethod: "tsne",
    clusterData: null,
    clusterPlotReady: false,
    clusterCache: new Map(),
    clusterReqId: 0,
    clusterAbort: null,
    clusterDebounce: null,
    selectedClusterId: null,
    clusterTickerFilter: "",
    backtestLoaded: false,
    backtestPlotReady: false,
    backtestEquity: null,
    backtestChartMode: "return",
    backtestView: "overview",
    tradeVariant: "",
    tradeOutcome: "all",
    tradesOffset: 0,
    tradesLimit: 18,
    tradesTotal: 0,
  };

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function fmtSigned(n, suffix = "") {
    const v = Number(n || 0);
    return `${v > 0 ? "+" : ""}${v.toFixed(2)}${suffix}`;
  }

  async function fetchJson(url, signal = undefined) {
    const res = await fetch(url, signal ? { signal } : undefined);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function palette() {
    const inv = document.documentElement.dataset.theme === "inverted";
    return {
      bg: inv ? "#f5f6f8" : "#111216",
      plot: inv ? "#ffffff" : "#09090b",
      text: inv ? "#09090b" : "#ffffff",
      muted: inv ? "#687082" : "#767d8e",
      grid: inv ? "#e5e8ef" : "#1b1e26",
      noise: inv ? "rgba(104, 112, 130, 0.28)" : "rgba(148, 163, 184, 0.26)",
      bench: inv ? "#09090b" : "#ffffff",
    };
  }

  function sentClass(v) {
    if (v > 0.05) return "tag-up";
    if (v < -0.05) return "tag-down";
    return "tag-neutral";
  }

  // ------------------------------------------------------------------------
  // Custom Design-System Popovers (Close All / Autocomplete / Dropdown / Cal)
  // ------------------------------------------------------------------------

  function closeAllPopovers(except = null) {
    document.querySelectorAll(".ac-menu.open").forEach((el) => {
      if (el !== except) el.classList.remove("open");
    });
    document.querySelectorAll(".dd-wrap.open").forEach((el) => {
      if (el !== except) {
        el.classList.remove("open");
        el.querySelector(".dd-menu")?.classList.remove("open");
      }
    });
    const calWrap = document.querySelector(".cal-wrap");
    const calPop = document.getElementById("cal-popover");
    if (calPop && calPop !== except) {
      calWrap?.classList.remove("open");
      calPop.classList.remove("open");
    }
  }

  function attachTickerAutocomplete(inputId, menuId, getListFn, onSelectFn) {
    const input = document.getElementById(inputId);
    const menu = document.getElementById(menuId);
    if (!input || !menu) return;

    let activeIdx = -1;
    let currentMatches = [];

    function renderMenu() {
      const q = input.value.trim().toUpperCase();
      const source = getListFn();
      if (!q || source.length === 0) {
        menu.classList.remove("open");
        currentMatches = [];
        activeIdx = -1;
        return;
      }
      const prefix = source.filter((t) => t.startsWith(q));
      const contains = source.filter((t) => !t.startsWith(q) && t.includes(q));
      currentMatches = [...prefix, ...contains].slice(0, 7);

      if (
        currentMatches.length === 0 ||
        (currentMatches.length === 1 && currentMatches[0] === q)
      ) {
        menu.classList.remove("open");
        activeIdx = -1;
        return;
      }

      activeIdx = 0;
      menu.innerHTML = currentMatches
        .map(
          (tk, i) =>
            `<button type="button" class="ac-item ${
              i === 0 ? "active" : ""
            }" data-tk="${esc(tk)}">${esc(tk)}</button>`
        )
        .join("");
      menu.querySelectorAll(".ac-item").forEach((btn) => {
        btn.addEventListener("mousedown", (ev) => {
          ev.preventDefault();
          choose(btn.dataset.tk);
        });
      });
      closeAllPopovers(menu);
      menu.classList.add("open");
    }

    function choose(val) {
      input.value = val;
      menu.classList.remove("open");
      onSelectFn(val);
    }

    input.addEventListener("input", renderMenu);
    input.addEventListener("focus", renderMenu);
    input.addEventListener("blur", () => {
      setTimeout(() => menu.classList.remove("open"), 120);
    });
    input.addEventListener("keydown", (ev) => {
      if (!menu.classList.contains("open") || currentMatches.length === 0) return;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        activeIdx = (activeIdx + 1) % currentMatches.length;
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
      } else if (ev.key === "Enter" && activeIdx >= 0) {
        ev.preventDefault();
        choose(currentMatches[activeIdx]);
        return;
      } else if (ev.key === "Escape") {
        menu.classList.remove("open");
        return;
      } else {
        return;
      }
      menu.querySelectorAll(".ac-item").forEach((b, i) => {
        b.classList.toggle("active", i === activeIdx);
      });
    });
  }

  function wireCustomDropdown(wrapEl, options, selectedVal, onChange, alignRight = false) {
    if (!wrapEl) return;
    const trigger = wrapEl.querySelector(".dd-trigger");
    const textEl = wrapEl.querySelector(".dd-text");
    const menu = wrapEl.querySelector(".dd-menu");
    if (alignRight) menu.classList.add("align-right");

    const cur = options.find((o) => o.value === selectedVal) || options[0];
    if (cur) textEl.textContent = cur.label;

    menu.innerHTML = options
      .map(
        (opt) => `
      <button type="button" class="dd-opt ${
        opt.value === selectedVal ? "selected" : ""
      }" data-val="${esc(opt.value)}">
        <span>${esc(opt.label)}</span>
        ${opt.value === selectedVal ? "<span>&#10003;</span>" : ""}
      </button>`
      )
      .join("");

    menu.querySelectorAll(".dd-opt").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const val = btn.dataset.val;
        wrapEl.classList.remove("open");
        menu.classList.remove("open");
        onChange(val);
      });
    });

    if (!wrapEl.dataset.bound) {
      wrapEl.dataset.bound = "1";
      trigger.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const willOpen = !wrapEl.classList.contains("open");
        closeAllPopovers(willOpen ? wrapEl : null);
        wrapEl.classList.toggle("open", willOpen);
        menu.classList.toggle("open", willOpen);
      });
    }
  }

  function renderCalendarPopover() {
    const pop = document.getElementById("cal-popover");
    if (!pop) return;
    const year = state.calYear;
    const month = state.calMonth;

    const firstDay = new Date(Date.UTC(year, month, 1)).getUTCDay();
    const daysInMonth = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
    const minYM = state.clusterDates[0]?.slice(0, 7) || "1900-01";
    const maxYM =
      state.clusterDates[state.clusterDates.length - 1]?.slice(0, 7) || "2999-12";
    const curYM = `${year}-${String(month + 1).padStart(2, "0")}`;

    let cells = "";
    for (let i = 0; i < firstDay; i++) {
      cells += `<span></span>`;
    }
    for (let d = 1; d <= daysInMonth; d++) {
      const iso = `${year}-${String(month + 1).padStart(2, "0")}-${String(d).padStart(
        2,
        "0"
      )}`;
      const available = state.clusterDatesSet.has(iso);
      const selected = iso === state.clusterDate;
      cells += `<button type="button" class="cal-day ${
        selected ? "selected" : ""
      }" data-iso="${iso}" ${available ? "" : "disabled"}>${d}</button>`;
    }

    pop.innerHTML = `
      <div class="cal-head">
        <button type="button" class="cal-nav" id="cal-prev-m" aria-label="Previous month" ${
          curYM <= minYM ? "disabled" : ""
        }><svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M15 6l-6 6 6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" /></svg></button>
        <span class="cal-month">${MONTH_NAMES[month]} ${year}</span>
        <button type="button" class="cal-nav" id="cal-next-m" aria-label="Next month" ${
          curYM >= maxYM ? "disabled" : ""
        }><svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M9 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" /></svg></button>
      </div>
      <div class="cal-weekdays">
        <span>Su</span><span>Mo</span><span>Tu</span><span>We</span><span>Th</span><span>Fr</span><span>Sa</span>
      </div>
      <div class="cal-days">${cells}</div>
    `;

    pop.querySelector("#cal-prev-m")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (state.calMonth === 0) {
        state.calMonth = 11;
        state.calYear -= 1;
      } else {
        state.calMonth -= 1;
      }
      renderCalendarPopover();
    });
    pop.querySelector("#cal-next-m")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (state.calMonth === 11) {
        state.calMonth = 0;
        state.calYear += 1;
      } else {
        state.calMonth += 1;
      }
      renderCalendarPopover();
    });
    pop.querySelectorAll(".cal-day:not(:disabled)").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        closeAllPopovers();
        requestClusterMap(btn.dataset.iso, true);
      });
    });
  }

  // ------------------------------------------------------------------------
  // Tab & Theme Switching
  // ------------------------------------------------------------------------

  function switchTab(tab) {
    if (state.activeTab === tab) return;
    closeAllPopovers();
    state.activeTab = tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tab}`);
    });
    if (tab === "clusters") {
      ensureClustersLoaded().then(() => {
        if (state.clusterPlotReady) {
          requestAnimationFrame(() =>
            Plotly.Plots.resize(document.getElementById("cluster-scatter-plot"))
          );
        }
      });
    }
    if (tab === "backtest") {
      ensureBacktestLoaded().then(() => {
        if (state.backtestPlotReady && state.backtestView === "overview") {
          requestAnimationFrame(() =>
            Plotly.Plots.resize(document.getElementById("backtest-equity-plot"))
          );
        }
      });
    }
  }

  function syncThemeAssets(theme) {
    const assetSrc =
      theme === "inverted"
        ? "/static/logo-light.png"
        : "/assets/agh_analytica_mercator_logo.png";
    const logo = document.getElementById("brand-logo");
    if (logo && logo.getAttribute("src") !== assetSrc) {
      logo.setAttribute("src", assetSrc);
      logo.style.display = "";
    }
    const fav = document.getElementById("favicon");
    if (fav && fav.getAttribute("href") !== assetSrc) {
      fav.setAttribute("href", assetSrc);
    }
  }

  function toggleTheme() {
    const root = document.documentElement;
    const next = root.dataset.theme === "inverted" ? "dark" : "inverted";
    root.dataset.theme = next;
    syncThemeAssets(next);
    try {
      localStorage.setItem("mercator_theme", next);
    } catch {
      // Ignore storage errors in private browsing
    }
    const t = palette();

    if (state.clusterPlotReady) {
      const el = document.getElementById("cluster-scatter-plot");
      Plotly.relayout(el, {
        paper_bgcolor: t.bg,
        plot_bgcolor: t.plot,
        "font.color": t.text,
        "xaxis.gridcolor": t.grid,
        "yaxis.gridcolor": t.grid,
      });
      renderClusterScatter();
    }
    if (state.backtestPlotReady && state.backtestEquity) {
      const el = document.getElementById("backtest-equity-plot");
      Plotly.relayout(el, {
        paper_bgcolor: t.bg,
        plot_bgcolor: t.plot,
        "font.color": t.text,
        "xaxis.gridcolor": t.grid,
        "yaxis.gridcolor": t.grid,
        "yaxis.zerolinecolor": t.muted,
      });
      state.backtestEquity.series.forEach((s, idx) => {
        if (s.is_benchmark) {
          Plotly.restyle(el, { "line.color": t.bench }, [idx]);
        }
      });
    }
  }

  // ------------------------------------------------------------------------
  // Tab 1: Interactive 4-Step Pipeline Walkthrough
  // ------------------------------------------------------------------------

  async function initPipeline() {
    const overview = await fetchJson("/api/overview");
    state.allTickers = overview.tickers || [];

    if (overview.variants.includes("dcim_16h")) {
      state.selectedVariant = "dcim_16h";
    } else if (overview.variants.length > 0) {
      state.selectedVariant = overview.variants[0];
    }

    const items = await loadArticleList();
    const firstHash =
      overview.featured_events[0]?.doc_hash || items[0]?.doc_hash || null;
    if (firstHash) await selectArticle(firstHash);

    setTimeout(() => {
      ensureClustersLoaded(true);
      ensureBacktestLoaded();
    }, 350);
  }

  async function loadArticleList() {
    const raw = document.getElementById("article-search").value.trim();
    const isExactTicker = /^[A-Za-z.]{1,6}$/.test(raw);
    const params = new URLSearchParams({
      query: isExactTicker ? "" : raw,
      ticker: isExactTicker ? raw.toUpperCase() : "",
      signal_only: "true",
      limit: "50",
    });

    let res = await fetchJson(`/api/articles?${params.toString()}`);
    if (res.items.length === 0 && isExactTicker) {
      const fallback = new URLSearchParams({
        query: raw,
        signal_only: "true",
        limit: "50",
      });
      res = await fetchJson(`/api/articles?${fallback.toString()}`);
    }

    const list = document.getElementById("article-list");
    list.innerHTML = "";

    if (res.items.length === 0) {
      list.innerHTML = `<div class="muted" style="padding:12px;">No matches.</div>`;
      return [];
    }

    res.items.forEach((art) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "feed-item" + (art.doc_hash === state.selectedDocHash ? " selected" : "");
      btn.dataset.hash = art.doc_hash;
      const sigCls =
        art.top_signal === "UP"
          ? "up-text"
          : art.top_signal === "DOWN"
          ? "down-text"
          : "muted";
      btn.innerHTML = `
        <div class="feed-top">
          <span>${esc(art.tickers.slice(0, 3).join(" "))}</span>
          <span class="${sigCls}">${esc(art.top_signal || "")}</span>
        </div>
        <div class="feed-title">${esc(art.title)}</div>
      `;
      btn.addEventListener("click", () => selectArticle(art.doc_hash, true));
      list.appendChild(btn);
    });
    return res.items;
  }

  async function selectArticle(docHash, resetStep = false) {
    state.selectedDocHash = docHash;
    if (resetStep) state.wizardStep = 0;

    document.querySelectorAll(".feed-item").forEach((el) => {
      el.classList.toggle("selected", el.dataset.hash === docHash);
    });

    let trace = state.traceCache.get(docHash);
    if (!trace) {
      trace = await fetchJson(`/api/articles/${encodeURIComponent(docHash)}/trace`);
      state.traceCache.set(docHash, trace);
    }
    state.currentTrace = trace;
    state.selectedDualTicker = null;
    if (
      trace.available_variants.length > 0 &&
      !trace.available_variants.includes(state.selectedVariant)
    ) {
      state.selectedVariant = trace.available_variants.includes("dcim_16h")
        ? "dcim_16h"
        : trace.available_variants[0];
    }
    renderWizard();
  }

  function setWizardStep(stepIdx) {
    const next = Math.max(0, Math.min(3, stepIdx));
    if (next === state.wizardStep) return;
    state.wizardStep = next;
    renderWizard();
  }

  function renderWizard() {
    const trace = state.currentTrace;
    const stage = document.getElementById("wizard-stage");
    const step = state.wizardStep;

    document.querySelectorAll(".wiz-step").forEach((btn) => {
      const idx = Number(btn.dataset.step);
      btn.classList.toggle("active", idx === step);
      btn.classList.toggle("done", idx < step);
    });

    document.getElementById("wiz-counter").textContent = `${step + 1} / 4`;
    document.getElementById("wiz-prev").disabled = step === 0;
    const nextBtn = document.getElementById("wiz-next");
    nextBtn.textContent = step < 3 ? "Next" : "Clusters";
    nextBtn.disabled = !trace;

    if (!trace) {
      stage.innerHTML = `<div class="empty-msg">Select a headline to begin.</div>`;
      return;
    }

    const variantSignals = trace.signals.filter(
      (s) => s.variant === state.selectedVariant
    );
    const signalTickers = Array.from(
      new Set(variantSignals.map((s) => s.instrument))
    );
    const activeTicker =
      (state.selectedDualTicker &&
        signalTickers.includes(state.selectedDualTicker) &&
        state.selectedDualTicker) ||
      signalTickers[0] ||
      trace.affected_instruments[0] ||
      "";

    if (step === 0) {
      const shown = trace.affected_instruments.slice(0, 8);
      const extra = trace.affected_instruments.length - shown.length;
      const tickerPreview =
        shown
          .map((tk) => `<span class="tag tag-neutral">${esc(tk)}</span>`)
          .join("") +
        (extra > 0 ? `<span class="tag tag-accent">+${extra}</span>` : "");

      stage.innerHTML = `
        <div class="step-anim">
          <div class="step-head">
            <div class="step-kicker">Step 01 &middot; Market News Headline</div>
          </div>
          <div class="step-body">
            <div class="hero-meta-row">
              <span class="tag tag-accent">${esc(trace.source)}</span>
              <span class="hero-meta">${esc(formatDatePretty(trace.date))}</span>
            </div>
            <h1 class="hero-headline">${esc(trace.title)}</h1>
            ${
              tickerPreview
                ? `<div class="hero-summary-strip">${tickerPreview}</div>`
                : ""
            }
          </div>
        </div>
      `;
      return;
    }

    if (step === 1) {
      stage.innerHTML = `
        <div class="step-anim">
          <div class="step-head">
            <div class="step-kicker">Step 02 &middot; LLM Event Extraction &amp; Sentiment</div>
          </div>
          <div class="step-body">
            <div class="wiz-topics-grid">
              ${trace.topics
                .map(
                  (t) => `
                <div class="wiz-topic-card">
                  <h2 class="wiz-topic-title">${esc(t.topic_name)}</h2>
                  <p class="wiz-topic-desc">${esc(t.topic_description)}</p>
                  <div class="chip-row">
                    ${
                      t.impacts.length > 0
                        ? t.impacts
                            .slice(0, 10)
                            .map(
                              (imp) =>
                                `<span class="tag ${sentClass(imp.sentiment)}">${esc(
                                  imp.instrument
                                )} ${fmtSigned(imp.sentiment)}</span>`
                            )
                            .join("") +
                          (t.impacts.length > 10
                            ? `<span class="tag tag-neutral">+${t.impacts.length - 10}</span>`
                            : "")
                        : `<span class="tag tag-neutral">Macro Narrative</span>`
                    }
                  </div>
                </div>`
                )
                .join("")}
            </div>
          </div>
        </div>
      `;
      return;
    }

    if (step === 2) {
      const crossVariant = trace.signals.filter(
        (s) => s.instrument === activeTicker
      );
      const activeSig =
        variantSignals.find((s) => s.instrument === activeTicker) ||
        crossVariant[0] ||
        null;
      const macro = macroPresentation(activeSig);
      const macroNarrative =
        activeSig?.macro_summary ||
        "No overlapping macro cluster directly affects this ticker in the 24h window.";
      const strength = activeSig?.macro_strength;

      const tickerPills =
        signalTickers.length > 1
          ? `<div class="ticker-switch">
              ${signalTickers
                .map(
                  (tk) =>
                    `<button type="button" class="tk-pill ${
                      tk === activeTicker ? "active" : ""
                    }" data-dualtk="${esc(tk)}">${esc(tk)}</button>`
                )
                .join("")}
            </div>`
          : "";

      stage.innerHTML = `
        <div class="step-anim">
          <div class="step-head">
            <div class="step-kicker">Step 03 &middot; Dual-Path Scoring</div>
            ${tickerPills}
          </div>
          <div class="step-body">
            <div class="dual-split">
            <div class="dual-box">
              <div>
                <h2 class="dual-title">Upper Path${
                  activeTicker ? ` &middot; ${esc(activeTicker)}` : ""
                }</h2>
                <p class="dual-sub">Company-specific severity across models (-1 to +1)</p>
                ${
                  crossVariant.length > 0
                    ? `<div class="sev-bars">
                        ${crossVariant
                          .map((row) => {
                            const mag = Math.min(
                              50,
                              Math.round(Math.abs(row.instrument_severity) * 50)
                            );
                            const isPos = row.instrument_severity >= 0;
                            const leftPct = isPos ? 50 : 50 - mag;
                            const col =
                              row.instrument_severity > 0
                                ? "var(--up)"
                                : row.instrument_severity < 0
                                ? "var(--down)"
                                : "var(--muted)";
                            return `
                              <div class="sev-row">
                                <span class="muted">${esc(variantLabel(row.variant))}</span>
                                <div class="sev-div-track">
                                  <span class="sev-zero"></span>
                                  <div class="sev-div-fill" style="left:${leftPct}%;width:${mag}%;background:${col};"></div>
                                </div>
                                <span class="${
                                  row.instrument_severity > 0
                                    ? "up-text"
                                    : row.instrument_severity < 0
                                    ? "down-text"
                                    : "muted"
                                }" style="text-align:right;">${fmtSigned(row.instrument_severity)}</span>
                              </div>`;
                          })
                          .join("")}
                      </div>`
                    : `<p class="muted">No severity scores emitted.</p>`
                }
              </div>
            </div>

            <div class="dual-box">
              <div>
                <h2 class="dual-title">Lower Path &middot; Macro Climate</h2>
                <p class="dual-sub">${esc(macro.effect)}</p>
                <span class="tag ${macro.cls}">${esc(macro.label)}</span>
                <p class="macro-quote">${esc(macroNarrative)}</p>
                ${
                  strength !== null && strength !== undefined
                    ? `<div class="macro-meter-row">
                        <span>Conviction</span>
                        <div class="macro-meter">
                          <div class="macro-meter-fill" style="width:${strength}%;background:${macro.barColor};"></div>
                        </div>
                        <span>${strength}%</span>
                      </div>`
                    : ""
                }
              </div>
              ${
                trace.cluster_date
                  ? `<button class="cta-btn" id="jump-cluster-btn" type="button">
                      View Map
                    </button>`
                  : ""
              }
            </div>
          </div>
          </div>
        </div>
      `;

      stage.querySelectorAll("[data-dualtk]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.selectedDualTicker = btn.dataset.dualtk;
          renderWizard();
        });
      });

      const jumpBtn = document.getElementById("jump-cluster-btn");
      if (jumpBtn && trace.cluster_date) {
        jumpBtn.addEventListener("click", () =>
          jumpToClusterDate(trace.cluster_date, activeTicker)
        );
      }
      return;
    }

    stage.innerHTML = `
      <div class="step-anim">
        <div class="step-head">
          <div class="step-kicker">Step 04 &middot; Final Trading Signal</div>
          ${
            trace.available_variants.length > 0
              ? `<div class="dd-wrap" id="trace-variant-dd">
                  <button class="dd-trigger" type="button">
                    <span class="dd-text"></span>
                    <span class="dd-caret"></span>
                  </button>
                  <div class="dd-menu"></div>
                </div>`
              : ""
          }
        </div>
        <div class="step-body">
        ${
          variantSignals.length > 0
            ? `<div class="verdict-row${variantSignals.length === 1 ? " single" : ""}">
                ${variantSignals
                  .map((sig) => {
                    const side =
                      sig.signal === "UP"
                        ? "up"
                        : sig.signal === "DOWN"
                        ? "down"
                        : "";
                    const badgeCls =
                      sig.signal === "UP"
                        ? "tag-up"
                        : sig.signal === "DOWN"
                        ? "tag-down"
                        : "tag-neutral";
                    const fillCol =
                      sig.signal === "UP"
                        ? "var(--up)"
                        : sig.signal === "DOWN"
                        ? "var(--down)"
                        : "var(--muted)";
                    const confPct = Math.round(sig.confidence * 100);
                    const macro = macroPresentation(sig);
                    const cleanNote =
                      sig.macro_summary ||
                      `Aggregated from ${sig.n_topics} market event${
                        sig.n_topics === 1 ? "" : "s"
                      } with no conflicting macro trend.`;
                    return `
                      <div class="verdict-tile ${side}">
                        <div class="verdict-head">
                          <span class="verdict-sym">${esc(sig.instrument)}</span>
                          <span class="tag ${badgeCls}">${esc(sig.signal)}</span>
                        </div>
                        <div class="conf-row">
                          <span class="muted">Confidence</span>
                          <div class="conf-track">
                            <div class="conf-fill" style="width:${confPct}%;background:${fillCol};"></div>
                          </div>
                          <strong>${confPct}%</strong>
                        </div>
                        <div class="verdict-facts">
                          <span>Severity ${fmtSigned(sig.instrument_severity)}</span>
                          <span>&middot;</span>
                          <span>${esc(macro.label)}</span>
                        </div>
                        <p class="verdict-why">${esc(cleanNote)}</p>
                      </div>`;
                  })
                  .join("")}
              </div>`
            : `<p class="muted">No directional signal triggered.</p>`
        }
        </div>
      </div>
    `;

    const ddEl = document.getElementById("trace-variant-dd");
    if (ddEl && trace.available_variants.length > 0) {
      const opts = trace.available_variants.map((v) => ({
        value: v,
        label: variantLabel(v),
      }));
      wireCustomDropdown(
        ddEl,
        opts,
        state.selectedVariant,
        (val) => {
          state.selectedVariant = val;
          renderWizard();
        },
        true
      );
    }
  }

  // ------------------------------------------------------------------------
  // Tab 2: HDBSCAN Cluster Map (Custom Calendar + AbortController Load Bar)
  // ------------------------------------------------------------------------

  function setClusterLoading(isLoading) {
    document
      .getElementById("cluster-load-bar")
      ?.classList.toggle("active", isLoading);
    document
      .getElementById("cluster-map-wrap")
      ?.classList.toggle("loading", isLoading);
  }

  async function fetchClusterData(dateStr, method, signal = undefined) {
    const key = `${dateStr}|${method}`;
    if (state.clusterCache.has(key)) {
      return state.clusterCache.get(key);
    }
    const data = await fetchJson(
      `/api/clusters?date=${encodeURIComponent(dateStr)}&method=${encodeURIComponent(
        method
      )}`,
      signal
    );
    state.clusterCache.set(key, data);
    return data;
  }

  function prefetchAdjacentDates(idx) {
    const neighbors = [idx - 1, idx + 1].filter(
      (i) => i >= 0 && i < state.clusterDates.length
    );
    neighbors.forEach((i) => {
      const d = state.clusterDates[i];
      const key = `${d}|${state.clusterMethod}`;
      if (!state.clusterCache.has(key)) {
        fetchClusterData(d, state.clusterMethod).catch(() => {});
      }
    });
  }

  async function ensureClustersLoaded(backgroundOnly = false) {
    if (state.clusterDates.length === 0) {
      if (!state.clusterDatesPromise) {
        state.clusterDatesPromise = (async () => {
          const resp = await fetchJson("/api/clusters/dates");
          state.clusterDates = resp.dates;
          state.clusterDatesSet = new Set(resp.dates);

          const initialDate =
            state.clusterDate ||
            resp.featured_dates[0]?.date ||
            resp.dates[resp.dates.length - 1];
          if (initialDate) {
            await loadClusterMap(initialDate);
          }
        })().catch((err) => {
          state.clusterDatesPromise = null;
          throw err;
        });
      }
      await state.clusterDatesPromise;
    } else if (!backgroundOnly && state.clusterPlotReady) {
      Plotly.Plots.resize(document.getElementById("cluster-scatter-plot"));
    }
  }

  async function jumpToClusterDate(dateStr, highlightTicker = "") {
    state.clusterTickerFilter = highlightTicker ? highlightTicker.toUpperCase() : "";
    const input = document.getElementById("cluster-ticker-search");
    if (input) input.value = state.clusterTickerFilter;

    switchTab("clusters");
    await ensureClustersLoaded();
    if (state.clusterDates.length > 0) {
      const target = state.clusterDatesSet.has(dateStr)
        ? dateStr
        : state.clusterDates[state.clusterDates.length - 1];
      if (target) requestClusterMap(target, true);
    }
  }

  function updateDateControls(dateStr) {
    state.clusterDate = dateStr;
    state.clusterDateIdx = state.clusterDates.indexOf(dateStr);
    const lbl = document.getElementById("cluster-date-label");
    if (lbl) lbl.textContent = dateStr || "—";
    if (dateStr && dateStr.length >= 7) {
      state.calYear = Number(dateStr.slice(0, 4));
      state.calMonth = Number(dateStr.slice(5, 7)) - 1;
    }
    document.getElementById("date-prev").disabled = state.clusterDateIdx <= 0;
    document.getElementById("date-next").disabled =
      state.clusterDateIdx < 0 ||
      state.clusterDateIdx >= state.clusterDates.length - 1;
  }

  function requestClusterMap(dateStr, immediate = false) {
    updateDateControls(dateStr);
    clearTimeout(state.clusterDebounce);
    const cached = state.clusterCache.has(`${dateStr}|${state.clusterMethod}`);
    if (cached || immediate) {
      loadClusterMap(dateStr);
    } else {
      setClusterLoading(true);
      state.clusterDebounce = setTimeout(() => loadClusterMap(dateStr), 110);
    }
  }

  async function loadClusterMap(dateStr) {
    if (state.clusterAbort) {
      state.clusterAbort.abort();
    }
    const controller = new AbortController();
    state.clusterAbort = controller;
    const reqId = ++state.clusterReqId;

    updateDateControls(dateStr);
    state.selectedClusterId = null;
    updateClusterResetVisibility();

    const cached = state.clusterCache.has(`${dateStr}|${state.clusterMethod}`);
    if (!cached) setClusterLoading(true);

    try {
      const data = await fetchClusterData(
        dateStr,
        state.clusterMethod,
        controller.signal
      );
      if (reqId !== state.clusterReqId) return;
      state.clusterData = data;
      renderClusterTopicDropdown();
      renderClusterScatter();
      selectDefaultClusterPoint();
      prefetchAdjacentDates(state.clusterDateIdx);
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("Cluster load failed:", err);
    } finally {
      if (reqId === state.clusterReqId) {
        setClusterLoading(false);
        state.clusterAbort = null;
      }
    }
  }

  function pointMatchesTicker(pt, query) {
    if (!query) return true;
    const q = query.toUpperCase();
    return pt.tickers.some((tk) => tk.toUpperCase().startsWith(q));
  }

  function updateClusterResetVisibility() {
    const show =
      state.selectedClusterId !== null || Boolean(state.clusterTickerFilter);
    document
      .getElementById("cluster-reset-btn")
      .classList.toggle("is-hidden", !show);
  }

  function selectDefaultClusterPoint() {
    const data = state.clusterData;
    if (!data || data.points.length === 0) return;
    if (state.clusterTickerFilter) {
      const hit = data.points.find((p) =>
        pointMatchesTicker(p, state.clusterTickerFilter)
      );
      if (hit) {
        renderPointInspector(hit);
        return;
      }
      const body = document.getElementById("point-inspector-body");
      body.innerHTML = `
        <div class="detail-top">
          <span class="tag tag-neutral" style="align-self:flex-start;">No Match</span>
          <h3 class="detail-title">No ${esc(state.clusterTickerFilter)} topics on ${esc(
        data.date
      )}</h3>
          <p class="detail-desc">Try another date or clear the ticker filter to inspect all macro clusters.</p>
        </div>
        <button class="cta-btn" id="clear-ticker-empty-btn" type="button">
          Clear
        </button>
      `;
      document
        .getElementById("clear-ticker-empty-btn")
        ?.addEventListener("click", () => {
          document.getElementById("cluster-reset-btn")?.click();
        });
      return;
    }
    const pick = data.points.find((p) => p.cluster_id >= 0) || data.points[0];
    renderPointInspector(pick);
  }

  function computeClusterTraces() {
    const data = state.clusterData;
    const t = palette();
    const tickerQ = state.clusterTickerFilter;
    const traces = [];

    const noise = data.points.filter((p) => p.cluster_id === -1);
    if (noise.length > 0) {
      traces.push({
        type: "scatter",
        mode: "markers",
        name: "Noise",
        x: noise.map((p) => p.x),
        y: noise.map((p) => p.y),
        text: noise.map(
          (p) => `<b>${esc(p.topic_name)}</b><br>${esc(p.tickers.join(", "))}`
        ),
        customdata: noise.map((p) => p.topic_id),
        hovertemplate: "%{text}<extra></extra>",
        marker: {
          size: noise.map((p) => (tickerQ && pointMatchesTicker(p, tickerQ) ? 16 : 9)),
          color: noise.map((p) =>
            tickerQ && pointMatchesTicker(p, tickerQ) ? t.text : t.noise
          ),
          opacity: noise.map((p) => {
            if (tickerQ) return pointMatchesTicker(p, tickerQ) ? 0.98 : 0.08;
            return state.selectedClusterId === null ? 0.65 : 0.12;
          }),
        },
      });
    }

    data.clusters.forEach((c, idx) => {
      const pts = data.points.filter((p) => p.cluster_id === c.cluster_id);
      const col = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
      const clusterDim =
        state.selectedClusterId !== null && state.selectedClusterId !== c.cluster_id;

      traces.push({
        type: "scatter",
        mode: "markers",
        name: c.representative_topic,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        text: pts.map(
          (p) => `<b>${esc(p.topic_name)}</b><br>${esc(p.tickers.join(", "))}`
        ),
        customdata: pts.map((p) => p.topic_id),
        hovertemplate: "%{text}<extra></extra>",
        marker: {
          size: pts.map((p) => {
            if (tickerQ) return pointMatchesTicker(p, tickerQ) ? 20 : 8;
            return clusterDim ? 10 : 16;
          }),
          color: col,
          opacity: pts.map((p) => {
            if (tickerQ) return pointMatchesTicker(p, tickerQ) ? 1.0 : 0.1;
            return clusterDim ? 0.14 : 0.96;
          }),
          line: { width: clusterDim ? 0 : 1.5, color: t.plot },
        },
      });
    });

    return traces;
  }

  function renderClusterScatter() {
    const data = state.clusterData;
    const el = document.getElementById("cluster-scatter-plot");
    if (!data || data.points.length === 0) return;

    const t = palette();
    const traces = computeClusterTraces();
    const layout = {
      paper_bgcolor: t.bg,
      plot_bgcolor: t.plot,
      font: { color: t.text, family: "JetBrains Mono, SF Mono, monospace", size: 12 },
      margin: { t: 14, r: 14, b: 14, l: 14 },
      hovermode: "closest",
      xaxis: { showticklabels: false, gridcolor: t.grid, zeroline: false },
      yaxis: { showticklabels: false, gridcolor: t.grid, zeroline: false },
      showlegend: false,
    };

    Plotly.react(el, traces, layout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    });

    if (!state.clusterPlotReady) {
      state.clusterPlotReady = true;
      el.on("plotly_click", (evt) => {
        const tid = evt.points?.[0]?.customdata;
        const pt = state.clusterData?.points.find((p) => p.topic_id === tid);
        if (pt) renderPointInspector(pt);
      });
    }
  }

  function renderPointInspector(pt) {
    const body = document.getElementById("point-inspector-body");
    const tickers = pt.tickers
      .slice(0, 6)
      .map((tk) => `<span class="tag tag-neutral">${esc(tk)}</span>`)
      .join("");

    body.innerHTML = `
      <div class="detail-top">
        <span class="tag ${pt.cluster_id >= 0 ? "tag-accent" : "tag-neutral"}" style="align-self:flex-start;">
          ${esc(pt.cluster_id >= 0 ? pt.cluster_label.replace(/^C\d+:\s*/, "") : "Isolated")}
        </span>
        <h3 class="detail-title">${esc(pt.topic_name)}</h3>
        <p class="detail-desc">${esc(pt.topic_description)}</p>
        <div class="chip-row">
          <span class="tag ${sentClass(pt.avg_sentiment)}">${fmtSigned(pt.avg_sentiment)}</span>
          ${tickers}
        </div>
      </div>
      <button class="cta-btn" id="open-trace-btn" type="button">
        Inspect
      </button>
    `;

    document.getElementById("open-trace-btn").addEventListener("click", async () => {
      switchTab("pipeline");
      await selectArticle(pt.doc_hash, true);
    });
  }

  function renderClusterTopicDropdown() {
    const data = state.clusterData;
    const wrapEl = document.getElementById("cluster-topic-dd");
    if (!wrapEl) return;

    const trigger = wrapEl.querySelector(".dd-trigger");
    const textEl = wrapEl.querySelector(".dd-text");
    const menu = wrapEl.querySelector(".dd-menu");
    const clusters = data?.clusters || [];
    const totalTopics = data?.total_topics ?? data?.points?.length ?? 0;

    const activeIdx = clusters.findIndex(
      (c) => c.cluster_id === state.selectedClusterId
    );
    if (activeIdx >= 0) {
      const activeCluster = clusters[activeIdx];
      const col = CLUSTER_COLORS[activeIdx % CLUSTER_COLORS.length];
      textEl.innerHTML = `<span class="legend-dot" style="background:${col};"></span><span class="dd-opt-label">${esc(
        activeCluster.representative_topic
      )}</span>`;
    } else {
      textEl.textContent =
        totalTopics > 0 ? `All Topics (${totalTopics})` : "All Topics";
    }

    const itemsHtml = [
      `<button type="button" class="dd-opt ${
        state.selectedClusterId === null ? "selected" : ""
      }" data-cid="">
        <span class="dd-opt-left">
          <span class="dd-opt-label">All Topics</span>
        </span>
        <span class="dd-opt-meta">
          ${totalTopics > 0 ? `<span>${totalTopics}</span>` : ""}
          ${state.selectedClusterId === null ? "<span>&#10003;</span>" : ""}
        </span>
      </button>`,
      ...clusters.map((c, idx) => {
        const col = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
        const selected = state.selectedClusterId === c.cluster_id;
        return `
          <button type="button" class="dd-opt ${
            selected ? "selected" : ""
          }" data-cid="${c.cluster_id}">
            <span class="dd-opt-left">
              <span class="legend-dot" style="background:${col};"></span>
              <span class="dd-opt-label">${esc(c.representative_topic)}</span>
            </span>
            <span class="dd-opt-meta">
              <span>${c.n_topics}</span>
              ${selected ? "<span>&#10003;</span>" : ""}
            </span>
          </button>`;
      }),
    ];

    menu.innerHTML = itemsHtml.join("");
    menu.querySelectorAll(".dd-opt").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const raw = btn.dataset.cid;
        state.selectedClusterId = raw === "" ? null : Number(raw);
        wrapEl.classList.remove("open");
        menu.classList.remove("open");
        updateClusterResetVisibility();
        renderClusterTopicDropdown();
        renderClusterScatter();
      });
    });

    if (!wrapEl.dataset.bound) {
      wrapEl.dataset.bound = "1";
      trigger.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const willOpen = !wrapEl.classList.contains("open");
        closeAllPopovers(willOpen ? wrapEl : null);
        wrapEl.classList.toggle("open", willOpen);
        menu.classList.toggle("open", willOpen);
      });
    }
  }

  // ------------------------------------------------------------------------
  // Tab 3: Backtest (Overview & Custom-Dropdown Trades)
  // ------------------------------------------------------------------------

  async function ensureBacktestLoaded() {
    if (state.backtestLoaded) {
      if (state.backtestPlotReady && state.backtestView === "overview") {
        Plotly.Plots.resize(document.getElementById("backtest-equity-plot"));
      }
      return;
    }
    state.backtestLoaded = true;

    const [summary, equity] = await Promise.all([
      fetchJson("/api/backtest/summary"),
      fetchJson("/api/backtest/equity"),
    ]);
    state.backtestEquity = equity;
    renderBacktestSummary(summary);
    renderBacktestEquity();
    await loadTrades(true);
  }

  function renderBacktestSummary(summary) {
    const strats = summary.metrics.filter((m) => !m.is_benchmark);
    const best = strats[0];

    document.getElementById("bkpi-best").textContent = best
      ? variantLabel(best.variant)
      : "—";
    const bestEl = document.getElementById("bkpi-best-ret");
    bestEl.textContent = best ? fmtSigned(best.total_return_pct, "%") : "—";
    bestEl.className = best && best.total_return_pct >= 0 ? "up-text" : "down-text";

    document.getElementById("bkpi-spy-ret").textContent =
      summary.benchmark_return_pct !== null
        ? fmtSigned(summary.benchmark_return_pct, "%")
        : "—";

    const tbody = document.getElementById("metrics-tbody");
    tbody.innerHTML = "";
    summary.metrics.forEach((m) => {
      const tr = document.createElement("tr");
      if (m.is_benchmark) tr.className = "bench-row";
      tr.innerHTML = `
        <td>${esc(variantLabel(m.variant))}</td>
        <td class="num ${m.total_return_pct >= 0 ? "up-text" : "down-text"}">${fmtSigned(m.total_return_pct, "%")}</td>
        <td class="num">${m.sharpe.toFixed(2)}</td>
        <td class="num down-text">${m.max_drawdown_pct.toFixed(1)}%</td>
        <td class="num">${m.win_rate.toFixed(0)}%</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderBacktestEquity() {
    const eq = state.backtestEquity;
    const el = document.getElementById("backtest-equity-plot");
    if (!eq || eq.series.length === 0) return;

    const t = palette();
    const isDD = state.backtestChartMode === "drawdown";
    const traces = eq.series.map((s, idx) => ({
      type: "scatter",
      mode: "lines",
      name: variantLabel(s.variant),
      x: s.dates,
      y: isDD ? s.drawdown_pct : s.return_pct,
      line: {
        color: s.is_benchmark
          ? t.bench
          : VARIANT_COLORS[s.variant] || CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
        width: s.is_benchmark ? 3 : 2.3,
        dash: s.is_benchmark ? "dash" : "solid",
      },
      hovertemplate: `<b>${esc(variantLabel(s.variant))}</b> %{y:+.2f}%<extra></extra>`,
    }));

    Plotly.react(
      el,
      traces,
      {
        paper_bgcolor: t.bg,
        plot_bgcolor: t.plot,
        font: { color: t.text, family: "JetBrains Mono, SF Mono, monospace", size: 12 },
        margin: { t: 18, r: 16, b: 52, l: 52 },
        hovermode: "x unified",
        xaxis: { gridcolor: t.grid },
        yaxis: { ticksuffix: "%", gridcolor: t.grid, zerolinecolor: t.muted },
        legend: { orientation: "h", y: -0.16 },
      },
      { responsive: true, displayModeBar: false }
    );
    state.backtestPlotReady = true;
  }

  async function loadTrades(populate = false) {
    const params = new URLSearchParams({
      variant: state.tradeVariant,
      symbol: document.getElementById("trade-symbol").value.trim(),
      outcome: state.tradeOutcome,
      sort_by: "exit_date",
      limit: String(state.tradesLimit),
      offset: String(state.tradesOffset),
    });
    const res = await fetchJson(`/api/backtest/trades?${params.toString()}`);
    state.tradesTotal = res.total;

    if (populate) {
      state.tradeTickers = res.symbols || [];
      const ddWrap = document.getElementById("trade-variant-dd");
      const opts = [
        { value: "", label: "All Models" },
        ...res.variants.map((v) => ({ value: v, label: variantLabel(v) })),
      ];
      const refreshDd = () => {
        wireCustomDropdown(ddWrap, opts, state.tradeVariant, (val) => {
          state.tradeVariant = val;
          state.tradesOffset = 0;
          refreshDd();
          loadTrades(false);
        });
      };
      refreshDd();
    }

    const tbody = document.getElementById("trades-tbody");
    tbody.innerHTML = "";
    res.items.forEach((row) => {
      const tr = document.createElement("tr");
      const isFlat = Math.abs(row.return_pct) < 0.005 && Math.abs(row.pnl) < 0.5;
      const cls = isFlat ? "muted" : row.pnl > 0 ? "up-text" : "down-text";
      const tagCls = isFlat
        ? "tag-neutral"
        : row.return_pct > 0
        ? "tag-up"
        : "tag-down";
      const pnlRound = Math.round(Math.abs(row.pnl)).toLocaleString("en-US");
      const pnlText = isFlat
        ? "$0"
        : `${row.pnl > 0 ? "+" : "-"}$${pnlRound}`;
      tr.innerHTML = `
        <td><strong>${esc(row.symbol)}</strong></td>
        <td class="muted">${esc(variantLabel(row.variant))}</td>
        <td class="mono muted">${esc(row.entry_date)} &rarr; ${esc(row.exit_date)}</td>
        <td class="num"><span class="tag ret-pill ${tagCls}">${fmtSigned(row.return_pct, "%")}</span></td>
        <td class="num ${cls}">${pnlText}</td>
      `;
      tbody.appendChild(tr);
    });

    const page = Math.floor(state.tradesOffset / state.tradesLimit) + 1;
    const totalPages = Math.max(1, Math.ceil(res.total / state.tradesLimit));
    document.getElementById("trades-page-info").textContent = `${page} / ${totalPages}`;
    document.getElementById("trades-prev").disabled = state.tradesOffset <= 0;
    document.getElementById("trades-next").disabled =
      state.tradesOffset + state.tradesLimit >= res.total;
  }

  // ------------------------------------------------------------------------
  // Event Wiring
  // ------------------------------------------------------------------------

  function bindEvents() {
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTab === "clusters" && state.clusterPlotReady) {
          Plotly.Plots.resize(document.getElementById("cluster-scatter-plot"));
        }
        if (
          state.activeTab === "backtest" &&
          state.backtestPlotReady &&
          state.backtestView === "overview"
        ) {
          Plotly.Plots.resize(document.getElementById("backtest-equity-plot"));
        }
      }, 90);
    });

    document.addEventListener("click", () => closeAllPopovers());
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeAllPopovers();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.getElementById("theme-toggle").addEventListener("click", toggleTheme);

    // Custom ticker autocompletes on all 3 tabs
    attachTickerAutocomplete(
      "article-search",
      "ac-pipeline",
      () => state.allTickers,
      () => loadArticleList()
    );
    attachTickerAutocomplete(
      "cluster-ticker-search",
      "ac-cluster",
      () => state.allTickers,
      (val) => {
        state.clusterTickerFilter = val.toUpperCase();
        updateClusterResetVisibility();
        renderClusterScatter();
        selectDefaultClusterPoint();
      }
    );
    attachTickerAutocomplete(
      "trade-symbol",
      "ac-trade",
      () => state.tradeTickers,
      () => {
        state.tradesOffset = 0;
        loadTrades(false);
      }
    );

    let artTimer = null;
    document.getElementById("article-search").addEventListener("input", () => {
      clearTimeout(artTimer);
      artTimer = setTimeout(loadArticleList, 160);
    });

    document.querySelectorAll(".wiz-step").forEach((btn) => {
      btn.addEventListener("click", () => setWizardStep(Number(btn.dataset.step)));
    });
    document.getElementById("wiz-prev").addEventListener("click", () => {
      setWizardStep(state.wizardStep - 1);
    });
    document.getElementById("wiz-next").addEventListener("click", () => {
      if (state.wizardStep < 3) {
        setWizardStep(state.wizardStep + 1);
      } else if (state.currentTrace?.cluster_date) {
        const ticker = state.currentTrace.affected_instruments[0] || "";
        jumpToClusterDate(state.currentTrace.cluster_date, ticker);
      }
    });

    document.addEventListener("keydown", (ev) => {
      if (state.activeTab !== "pipeline") return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.key === "ArrowRight" && state.wizardStep < 3) {
        setWizardStep(state.wizardStep + 1);
      } else if (ev.key === "ArrowLeft" && state.wizardStep > 0) {
        setWizardStep(state.wizardStep - 1);
      }
    });

    // Custom Calendar Trigger
    document.getElementById("cluster-date-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      const wrap = document.querySelector(".cal-wrap");
      const pop = document.getElementById("cal-popover");
      const willOpen = !pop.classList.contains("open");
      closeAllPopovers(willOpen ? pop : null);
      if (willOpen) {
        renderCalendarPopover();
        wrap.classList.add("open");
        pop.classList.add("open");
      }
    });

    document.getElementById("date-prev").addEventListener("click", () => {
      if (state.clusterDateIdx > 0) {
        requestClusterMap(state.clusterDates[state.clusterDateIdx - 1]);
      }
    });
    document.getElementById("date-next").addEventListener("click", () => {
      if (
        state.clusterDateIdx >= 0 &&
        state.clusterDateIdx < state.clusterDates.length - 1
      ) {
        requestClusterMap(state.clusterDates[state.clusterDateIdx + 1]);
      }
    });

    document
      .getElementById("cluster-ticker-search")
      .addEventListener("input", (ev) => {
        state.clusterTickerFilter = ev.target.value.trim().toUpperCase();
        updateClusterResetVisibility();
        renderClusterScatter();
        selectDefaultClusterPoint();
      });

    document.querySelectorAll("[data-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("[data-method]")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.clusterMethod = btn.dataset.method;
        if (state.clusterDate) requestClusterMap(state.clusterDate, true);
      });
    });

    document.getElementById("cluster-reset-btn").addEventListener("click", () => {
      state.selectedClusterId = null;
      state.clusterTickerFilter = "";
      document.getElementById("cluster-ticker-search").value = "";
      updateClusterResetVisibility();
      renderClusterTopicDropdown();
      renderClusterScatter();
      selectDefaultClusterPoint();
    });

    document.querySelectorAll("[data-btview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("[data-btview]")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.backtestView = btn.dataset.btview;
        const isOverview = state.backtestView === "overview";
        document
          .getElementById("bt-overview-view")
          .classList.toggle("active", isOverview);
        document
          .getElementById("bt-trades-view")
          .classList.toggle("active", !isOverview);
      });
    });

    document.querySelectorAll("[data-chart]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("[data-chart]")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.backtestChartMode = btn.dataset.chart;
        renderBacktestEquity();
      });
    });

    document.querySelectorAll("[data-outcome]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("[data-outcome]")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.tradeOutcome = btn.dataset.outcome;
        state.tradesOffset = 0;
        loadTrades(false);
      });
    });

    let tradeTimer = null;
    document.getElementById("trade-symbol").addEventListener("input", () => {
      clearTimeout(tradeTimer);
      tradeTimer = setTimeout(() => {
        state.tradesOffset = 0;
        loadTrades(false);
      }, 150);
    });

    document.getElementById("trades-prev").addEventListener("click", () => {
      state.tradesOffset = Math.max(0, state.tradesOffset - state.tradesLimit);
      loadTrades(false);
    });
    document.getElementById("trades-next").addEventListener("click", () => {
      if (state.tradesOffset + state.tradesLimit < state.tradesTotal) {
        state.tradesOffset += state.tradesLimit;
        loadTrades(false);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    try {
      const saved = localStorage.getItem("mercator_theme");
      if (saved === "inverted" || saved === "dark") {
        document.documentElement.dataset.theme = saved;
      }
    } catch {
      // Ignore storage errors
    }
    syncThemeAssets(document.documentElement.dataset.theme || "dark");
    bindEvents();
    initPipeline().catch((err) => console.error(err));
  });
})();
