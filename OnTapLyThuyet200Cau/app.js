(function () {
  "use strict";

  const STORAGE_KEY = "ml_quiz_200_v1";
  const THEME_KEY = "ml_quiz_theme_v1";
  const LETTERS = ["A", "B", "C", "D"];
  const LEVEL_META = {
    nhan_biet: { label: "Nhận biết", hard: false },
    thong_hieu: { label: "Thông hiểu", hard: false },
    van_dung_thap: { label: "Vận dụng thấp", hard: false },
    van_dung_cao: { label: "Vận dụng cao", hard: true },
  };

  function fisherYates(arr) {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = out[i];
      out[i] = out[j];
      out[j] = tmp;
    }
    return out;
  }

  function createFreshSession(bank, keepOrdered) {
    const ids = bank.map((q) => q.id);
    const order = keepOrdered ? ids : fisherYates(ids);
    const optionOrders = {};
    for (const q of bank) {
      optionOrders[q.id] = keepOrdered ? [0, 1, 2, 3] : fisherYates([0, 1, 2, 3]);
    }
    return {
      version: 1,
      order,
      optionOrders,
      answers: {},
      currentQuestionId: order[0] || null,
    };
  }

  function validateAndMigrateSession(raw, bank) {
    if (!raw || !Array.isArray(raw.order) || typeof raw.optionOrders !== "object" || typeof raw.answers !== "object") {
      return null;
    }
    const idSet = new Set(bank.map((q) => q.id));
    if (raw.order.length !== bank.length) return null;
    for (const id of raw.order) {
      if (!idSet.has(id)) return null;
      const perm = raw.optionOrders[id];
      if (!Array.isArray(perm) || perm.length !== 4) return null;
    }
    return {
      version: 1,
      order: raw.order,
      optionOrders: raw.optionOrders,
      answers: raw.answers,
      currentQuestionId: idSet.has(raw.currentQuestionId) ? raw.currentQuestionId : raw.order[0],
    };
  }

  function initApp() {
    const bank = Array.isArray(window.ML_QUIZ_BANK) ? window.ML_QUIZ_BANK : [];
    const errorBanner = document.getElementById("error-banner");
    const questionStage = document.getElementById("question-stage");

    if (bank.length === 0) {
      if (errorBanner) errorBanner.hidden = false;
      if (questionStage) questionStage.hidden = true;
      return;
    }

    const byId = new Map(bank.map((q) => [q.id, q]));

    let state = null;
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        state = validateAndMigrateSession(JSON.parse(saved), bank);
      }
    } catch (_) {
      state = null;
    }
    if (!state) {
      state = createFreshSession(bank, true);
    }

    let filters = { week: "all", level: "all", status: "all" };
    try {
      const params = new URLSearchParams(window.location.search);
      const w = params.get("week");
      const l = params.get("level");
      const s = params.get("status");
      if (w) filters.week = w;
      if (l && (l === "all" || LEVEL_META[l])) filters.level = l;
      if (s && ["all", "unanswered", "wrong", "correct"].includes(s)) filters.status = s;
    } catch (_) {
      // ignore URL parsing error in strict file environments
    }

    let lastBackup = null;
    let undoTimer = null;

    const el = {
      statDone: document.getElementById("stat-done"),
      statCorrect: document.getElementById("stat-correct"),
      statWrong: document.getElementById("stat-wrong"),
      btnTheme: document.getElementById("btn-theme"),
      btnReshuffle: document.getElementById("btn-reshuffle"),
      filterWeek: document.getElementById("filter-week"),
      filterLevel: document.getElementById("filter-level"),
      filterStatus: document.getElementById("filter-status"),
      filterSummary: document.getElementById("filter-summary"),
      undoBanner: document.getElementById("undo-banner"),
      btnUndo: document.getElementById("btn-undo"),
      questionStage: document.getElementById("question-stage"),
      emptyState: document.getElementById("empty-state"),
      btnClearFilters: document.getElementById("btn-clear-filters"),
      counter: document.getElementById("question-counter"),
      tagWeek: document.getElementById("tag-week"),
      tagTopic: document.getElementById("tag-topic"),
      tagLevel: document.getElementById("tag-level"),
      stem: document.getElementById("question-stem"),
      optionsList: document.getElementById("options-list"),
      expWell: document.getElementById("explanation-well"),
      expVerdict: document.getElementById("explanation-verdict"),
      expAnswer: document.getElementById("explanation-answer"),
      expBody: document.getElementById("explanation-body"),
      btnPrev: document.getElementById("btn-prev"),
      btnNext: document.getElementById("btn-next"),
      navGrid: document.getElementById("nav-grid"),
      railCountNote: document.getElementById("rail-count-note"),
      railDetails: document.getElementById("rail-details"),
      lvNbOk: document.getElementById("lv-nb-ok"),
      lvNbTot: document.getElementById("lv-nb-tot"),
      lvThOk: document.getElementById("lv-th-ok"),
      lvThTot: document.getElementById("lv-th-tot"),
      lvVdtOk: document.getElementById("lv-vdt-ok"),
      lvVdtTot: document.getElementById("lv-vdt-tot"),
      lvVdcOk: document.getElementById("lv-vdc-ok"),
      lvVdcTot: document.getElementById("lv-vdc-tot"),
    };

    if (window.matchMedia("(max-width: 60rem)").matches && el.railDetails) {
      el.railDetails.open = false;
    }

    function getEffectiveMode() {
      const explicit = document.documentElement.dataset.mode;
      if (explicit === "dark" || explicit === "light") return explicit;
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }

    function updateThemeButton() {
      if (!el.btnTheme) return;
      const isDark = getEffectiveMode() === "dark";
      el.btnTheme.textContent = isDark ? "Chế độ sáng" : "Chế độ tối";
      el.btnTheme.setAttribute("aria-pressed", isDark ? "true" : "false");
    }

    if (el.btnTheme) {
      el.btnTheme.addEventListener("click", () => {
        const next = getEffectiveMode() === "dark" ? "light" : "dark";
        document.documentElement.dataset.mode = next;
        try {
          localStorage.setItem(THEME_KEY, next);
        } catch (_) {
          // ignore storage failure
        }
        updateThemeButton();
      });
      if (window.matchMedia) {
        const mq = window.matchMedia("(prefers-color-scheme: dark)");
        if (mq.addEventListener) mq.addEventListener("change", updateThemeButton);
      }
      updateThemeButton();
    }

    el.filterWeek.value = filters.week;
    el.filterLevel.value = filters.level;
    el.filterStatus.value = filters.status;

    function saveState() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
      } catch (_) {
        // storage disabled
      }
    }

    function syncUrl() {
      try {
        const params = new URLSearchParams();
        if (filters.week !== "all") params.set("week", filters.week);
        if (filters.level !== "all") params.set("level", filters.level);
        if (filters.status !== "all") params.set("status", filters.status);
        const qs = params.toString();
        const targetUrl = qs ? "?" + qs : window.location.pathname;
        window.history.replaceState(null, "", targetUrl);
      } catch (_) {
        // file:// replaceState may be restricted in some contexts
      }
    }

    function getFilteredIds() {
      return state.order.filter((id) => {
        const q = byId.get(id);
        if (!q) return false;
        if (filters.week !== "all" && String(q.week) !== filters.week) return false;
        if (filters.level !== "all" && q.level !== filters.level) return false;
        const chosenOrig = state.answers[id];
        if (filters.status === "unanswered" && chosenOrig !== undefined) return false;
        if (filters.status === "correct" && chosenOrig !== q.answer) return false;
        if (filters.status === "wrong" && (chosenOrig === undefined || chosenOrig === q.answer)) return false;
        return true;
      });
    }

    function hideUndo() {
      el.undoBanner.hidden = true;
      lastBackup = null;
      if (undoTimer) {
        clearTimeout(undoTimer);
        undoTimer = null;
      }
    }

    function updateStats() {
      let done = 0;
      let correct = 0;
      let wrong = 0;
      const lvlCounts = {
        nhan_biet: { ok: 0, tot: 0 },
        thong_hieu: { ok: 0, tot: 0 },
        van_dung_thap: { ok: 0, tot: 0 },
        van_dung_cao: { ok: 0, tot: 0 },
      };

      for (const q of bank) {
        if (lvlCounts[q.level]) lvlCounts[q.level].tot += 1;
        const ans = state.answers[q.id];
        if (ans !== undefined) {
          done += 1;
          if (ans === q.answer) {
            correct += 1;
            if (lvlCounts[q.level]) lvlCounts[q.level].ok += 1;
          } else {
            wrong += 1;
          }
        }
      }

      el.statDone.textContent = `${done}/${bank.length}`;
      el.statCorrect.textContent = String(correct);
      el.statWrong.textContent = String(wrong);

      el.lvNbOk.textContent = String(lvlCounts.nhan_biet.ok);
      el.lvNbTot.textContent = String(lvlCounts.nhan_biet.tot);
      el.lvThOk.textContent = String(lvlCounts.thong_hieu.ok);
      el.lvThTot.textContent = String(lvlCounts.thong_hieu.tot);
      el.lvVdtOk.textContent = String(lvlCounts.van_dung_thap.ok);
      el.lvVdtTot.textContent = String(lvlCounts.van_dung_thap.tot);
      el.lvVdcOk.textContent = String(lvlCounts.van_dung_cao.ok);
      el.lvVdcTot.textContent = String(lvlCounts.van_dung_cao.tot);
    }

    function selectAnswer(origOptionIdx) {
      const filtered = getFilteredIds();
      if (!filtered.includes(state.currentQuestionId)) return;
      const qId = state.currentQuestionId;
      if (state.answers[qId] !== undefined) return;
      state.answers[qId] = origOptionIdx;
      hideUndo();
      saveState();
      render();
    }

    function render() {
      updateStats();
      const filtered = getFilteredIds();
      el.filterSummary.textContent = `Đang hiển thị ${filtered.length} / ${bank.length} câu`;
      el.railCountNote.textContent = `${filtered.length} câu khớp bộ lọc`;

      if (filtered.length === 0) {
        el.questionStage.hidden = true;
        el.emptyState.hidden = false;
        el.navGrid.innerHTML = "";
        return;
      }

      el.questionStage.hidden = false;
      el.emptyState.hidden = true;

      let pos = filtered.indexOf(state.currentQuestionId);
      if (pos === -1) {
        pos = 0;
        state.currentQuestionId = filtered[0];
        saveState();
      }

      const q = byId.get(state.currentQuestionId);
      const optOrder = state.optionOrders[q.id] || [0, 1, 2, 3];
      const chosenOrig = state.answers[q.id];
      const isAnswered = chosenOrig !== undefined;

      el.counter.textContent = `Câu ${pos + 1} / ${filtered.length} (Mã #${q.id})`;
      el.tagWeek.textContent = `Tuần ${q.week}`;
      el.tagTopic.textContent = q.topic;

      const meta = LEVEL_META[q.level] || { label: q.level, hard: false };
      el.tagLevel.textContent = meta.label;
      el.tagLevel.className = meta.hard ? "tag tag--level tag--level-hard" : "tag tag--level";

      el.stem.textContent = q.question;

      // Render 4 options
      el.optionsList.innerHTML = "";
      let correctLetter = "A";
      optOrder.forEach((origIdx, dispIdx) => {
        const letter = LETTERS[dispIdx];
        if (origIdx === q.answer) correctLetter = letter;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "option-btn";
        btn.disabled = isAnswered;

        const keySpan = document.createElement("span");
        keySpan.className = "option-key";
        keySpan.textContent = letter;

        const textSpan = document.createElement("span");
        textSpan.className = "option-text";
        textSpan.textContent = q.options[origIdx];

        const stateSpan = document.createElement("span");
        stateSpan.className = "option-state";

        if (isAnswered) {
          if (origIdx === q.answer) {
            btn.classList.add("is-correct");
            stateSpan.textContent = origIdx === chosenOrig ? "Bạn chọn đúng" : "Đáp án đúng";
          } else if (origIdx === chosenOrig) {
            btn.classList.add("is-wrong");
            stateSpan.textContent = "Bạn chọn sai";
          }
        }

        btn.appendChild(keySpan);
        btn.appendChild(textSpan);
        btn.appendChild(stateSpan);
        btn.addEventListener("click", () => selectAnswer(origIdx));
        el.optionsList.appendChild(btn);
      });

      // Explanation panel
      if (isAnswered) {
        const isRight = chosenOrig === q.answer;
        el.expWell.hidden = false;
        el.expWell.className = isRight ? "explanation-well is-right" : "explanation-well is-wrong";
        el.expVerdict.textContent = isRight ? "Chính xác" : "Chưa đúng";
        el.expAnswer.textContent = `Đáp án đúng: ${correctLetter}`;
        el.expBody.textContent = q.explanation;
      } else {
        el.expWell.hidden = true;
      }

      el.btnPrev.disabled = pos <= 0;
      el.btnNext.disabled = pos >= filtered.length - 1;

      // Render navigator grid
      const frag = document.createDocumentFragment();
      filtered.forEach((qId, idx) => {
        const qItem = byId.get(qId);
        const ans = state.answers[qId];
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "nav-cell";
        cell.textContent = String(idx + 1);
        cell.title = `Câu ${idx + 1} (Tuần ${qItem.week})`;

        if (qId === state.currentQuestionId) {
          cell.classList.add("is-current");
          cell.setAttribute("aria-current", "true");
        } else if (ans !== undefined) {
          cell.classList.add(ans === qItem.answer ? "is-done-ok" : "is-done-bad");
        }

        cell.addEventListener("click", () => {
          state.currentQuestionId = qId;
          saveState();
          render();
        });
        frag.appendChild(cell);
      });
      el.navGrid.innerHTML = "";
      el.navGrid.appendChild(frag);
    }

    // Event bindings
    el.btnPrev.addEventListener("click", () => {
      const filtered = getFilteredIds();
      const pos = filtered.indexOf(state.currentQuestionId);
      if (pos > 0) {
        state.currentQuestionId = filtered[pos - 1];
        saveState();
        render();
      }
    });

    el.btnNext.addEventListener("click", () => {
      const filtered = getFilteredIds();
      const pos = filtered.indexOf(state.currentQuestionId);
      if (pos >= 0 && pos < filtered.length - 1) {
        state.currentQuestionId = filtered[pos + 1];
        saveState();
        render();
      }
    });

    el.btnReshuffle.addEventListener("click", () => {
      lastBackup = JSON.parse(JSON.stringify(state));
      state = createFreshSession(bank, false);
      saveState();
      render();
      el.undoBanner.hidden = false;
      if (undoTimer) clearTimeout(undoTimer);
      undoTimer = setTimeout(() => {
        el.undoBanner.hidden = true;
        lastBackup = null;
      }, 10000);
    });

    el.btnUndo.addEventListener("click", () => {
      if (!lastBackup) return;
      state = lastBackup;
      hideUndo();
      saveState();
      render();
    });

    function onFilterChange() {
      filters.week = el.filterWeek.value;
      filters.level = el.filterLevel.value;
      filters.status = el.filterStatus.value;
      syncUrl();
      const filtered = getFilteredIds();
      if (filtered.length > 0 && !filtered.includes(state.currentQuestionId)) {
        state.currentQuestionId = filtered[0];
        saveState();
      }
      render();
    }

    el.filterWeek.addEventListener("change", onFilterChange);
    el.filterLevel.addEventListener("change", onFilterChange);
    el.filterStatus.addEventListener("change", onFilterChange);

    el.btnClearFilters.addEventListener("click", () => {
      el.filterWeek.value = "all";
      el.filterLevel.value = "all";
      el.filterStatus.value = "all";
      onFilterChange();
    });

    document.addEventListener("keydown", (ev) => {
      const activeTag = document.activeElement ? document.activeElement.tagName.toLowerCase() : "";
      if (activeTag === "select" || activeTag === "input" || activeTag === "textarea") return;

      const filtered = getFilteredIds();
      if (filtered.length === 0) return;

      const key = ev.key.toLowerCase();
      const letterMap = { "1": 0, "2": 1, "3": 2, "4": 3, a: 0, b: 1, c: 2, d: 3 };
      if (Object.prototype.hasOwnProperty.call(letterMap, key)) {
        const dispIdx = letterMap[key];
        const q = byId.get(state.currentQuestionId);
        if (q && state.answers[q.id] === undefined) {
          const optOrder = state.optionOrders[q.id] || [0, 1, 2, 3];
          selectAnswer(optOrder[dispIdx]);
        }
        return;
      }

      if (ev.key === "ArrowRight") {
        const pos = filtered.indexOf(state.currentQuestionId);
        if (pos >= 0 && pos < filtered.length - 1) {
          state.currentQuestionId = filtered[pos + 1];
          saveState();
          render();
        }
      } else if (ev.key === "ArrowLeft") {
        const pos = filtered.indexOf(state.currentQuestionId);
        if (pos > 0) {
          state.currentQuestionId = filtered[pos - 1];
          saveState();
          render();
        }
      }
    });

    render();
  }

  if (typeof window !== "undefined" && typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initApp);
    } else {
      initApp();
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { fisherYates, createFreshSession, validateAndMigrateSession };
  }
})();
