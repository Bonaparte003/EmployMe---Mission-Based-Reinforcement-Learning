const BAR_COLORS = {
  skill:      "#2ea878",
  soft:       "#4894dc",
  motivation: "#e88c40",
  readiness:  "#8470d2",
  dropout:    "#dc5454",
};

function $(id) { return document.getElementById(id); }

export function createUI() {
  let sendControl = null;

  const replayBtn = $("replay-btn");
  if (replayBtn) {
    replayBtn.disabled = true;
    replayBtn.addEventListener("click", () => { if (sendControl) sendControl("replay"); });
  }

  // Movement help modal
  const helpBtn = $("help-btn");
  const helpModal = $("help-modal");
  const helpCloseBtn = $("help-close-btn");
  if (helpBtn && helpModal) {
    const open = () => {
      helpModal.classList.add("open");
      helpModal.setAttribute("aria-hidden", "false");
    };
    const close = () => {
      helpModal.classList.remove("open");
      helpModal.setAttribute("aria-hidden", "true");
    };
    helpBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      open();
    });
    helpModal.addEventListener("click", () => close());
    if (helpCloseBtn) {
      helpCloseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        close();
      });
    }
    const card = helpModal.querySelector(".help-modal-card");
    if (card) card.addEventListener("click", (e) => e.stopPropagation());
  }

  // ── Focus profile bar rows (built once) ─────────────────────────────
  const barsEl = $("bars");
  const metrics = [
    ["Technical skill", "technical_skill", BAR_COLORS.skill],
    ["Soft skill",      "soft_skill",      BAR_COLORS.soft],
    ["Motivation",      "motivation",      BAR_COLORS.motivation],
    ["Job interview prep", "interview_readiness", BAR_COLORS.readiness],
    ["Dropout risk",    "dropout_risk",    BAR_COLORS.dropout],
  ];
  if (barsEl) {
    // Fill color is handled by CSS so the sidebar stays consistent with the reference.
    barsEl.innerHTML = metrics.map(([label, key]) => `
      <div class="bar-row" data-key="${key}">
        <span>${label}</span>
        <div class="track"><div class="fill" style="width:0%"></div></div>
        <span class="bar-pct">0%</span>
      </div>`).join("");
  }

  // ── Sparkline ────────────────────────────────────────────────────────
  function drawSparkline(values) {
    const canvas = $("sparkline");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.offsetWidth || canvas.width;
    const H = canvas.height;
    canvas.width = W;
    ctx.clearRect(0, 0, W, H);
    if (!values?.length) return;
    ctx.strokeStyle = "#4894dc";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = (i / Math.max(values.length - 1, 1)) * (W - 10) + 5;
      const y = H - 5 - Math.max(0, Math.min(1, v)) * (H - 10);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
    // dots
    values.forEach((v, i) => {
      const x = (i / Math.max(values.length - 1, 1)) * (W - 10) + 5;
      const y = H - 5 - Math.max(0, Math.min(1, v)) * (H - 10);
      ctx.fillStyle = "#4894dc";
      ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.beginPath(); ctx.arc(x, y, 1, 0, Math.PI * 2); ctx.fill();
    });
  }

  // ── Main update ──────────────────────────────────────────────────────
  function update(state) {
    const info = state.info || {};
    const decision = state.last_decision || {};

    // Week pill
    const wp = $("week-pill");
    if (wp) wp.textContent = `Week ${state.week} / ${state.max_weeks}`;

    // Status chip
    const sc = $("status-chip");
    if (sc) {
      sc.textContent = state.done ? "Episode finished" : "Live";
      sc.classList.toggle("done", !!state.done);
    }

    // Enable/disable replay
    if (replayBtn) replayBtn.disabled = !sendControl;

    // ── Decision fields ────────────────────────────────────────────────
    if ($("who"))  $("who").textContent  = decision.who  || "—";
    if ($("what")) $("what").textContent = decision.what || "—";
    if ($("why"))  $("why").textContent  = decision.why  || "—";

    // Last action + reward
    if ($("action")) $("action").textContent =
      (state.last_action || "Awaiting first action").replaceAll("_", " ");

    const reward = Number(state.last_reward || 0);
    const rewardEl = $("reward");
    if (rewardEl) {
      rewardEl.textContent = `${reward >= 0 ? "+" : ""}${reward.toFixed(2)}`;
      rewardEl.classList.remove("pos", "neg");
      rewardEl.classList.add(reward >= 0 ? "pos" : "neg");
    }

    // ── Slots ──────────────────────────────────────────────────────────
    const initT = Number(state.initial_training_slots ?? 0);
    const initC = Number(state.initial_coaching_slots ?? 0);
    const tsv = $("training-slots-val");
    const csv = $("coaching-slots-val");
    if (tsv) tsv.textContent = initT > 0 ? `${state.training_slots} / ${initT}` : `${state.training_slots}`;
    if (csv) csv.textContent = initC > 0 ? `${state.coaching_slots} / ${initC}` : `${state.coaching_slots}`;

    // ── KPIs ───────────────────────────────────────────────────────────
    const kpisEl = $("kpis");
    if (kpisEl) {
      const kpis = [
        {
          label: "Budget",
          value: Number(info.budget ?? state.budget ?? 0).toFixed(1),
          color: "#2ea878",
          icon: "wallet",
        },
        {
          label: "Employed",
          value: String(Math.round(info.employed ?? 0)),
          color: "#0f172a",
          icon: "user",
        },
        {
          label: "Businesses",
          value: String(Math.round(info.businesses ?? 0)),
          color: "#0f172a",
          icon: "building",
        },
        {
          label: "Dropouts",
          value: String(Math.round(info.dropouts ?? 0)),
          color: (info.dropouts > 0 ? "#dc5454" : "#0f172a"),
          icon: "warning",
        },
      ];

      const iconSvg = (type) => {
        const common = 'viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"';
        if (type === "wallet") {
          return `<svg ${common}><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v2"/><path d="M21 12h-6a2 2 0 0 0 0 4h6"/></svg>`;
        }
        if (type === "user") {
          return `<svg ${common}><circle cx="12" cy="8" r="4"/><path d="M20 21a8 8 0 0 0-16 0"/></svg>`;
        }
        if (type === "building") {
          return `<svg ${common}><path d="M3 21h18"/><path d="M5 21V7a2 2 0 0 1 2-2h3v16"/><path d="M15 21V3h4a2 2 0 0 1 2 2v16"/></svg>`;
        }
        // warning
        return `<svg ${common}><path d="M10.3 4.3 1.7 18.6A2 2 0 0 0 3.4 22h17.2a2 2 0 0 0 1.7-3.4L13.7 4.3a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`;
      };

      kpisEl.innerHTML = kpis.map((k) => `
        <div class="kpi">
          <div class="kpi-icon" aria-hidden="true">${iconSvg(k.icon)}</div>
          <div class="kpi-text">
            <span class="label">${k.label}</span>
            <strong style="color:${k.color}">${k.value}</strong>
          </div>
        </div>`).join("");
    }

    // ── Market sparkline ───────────────────────────────────────────────
    drawSparkline(state.market_demand || []);

    // ── HUD meters (topbar) ────────────────────────────────────────────
    const focusId = state.last_candidate_id >= 0 ? state.last_candidate_id : 0;
    const candidate = state.candidates?.[focusId];

    const hf = $("hud-focus");
    if (hf) hf.textContent = `Candidate ${focusId + 1}`;

    const focusTitleEl = $("focus-title");
    if (focusTitleEl) focusTitleEl.textContent = `FOCUS PROFILE · C${focusId + 1}`;

    if (candidate) {
      const pcts = {
        skill:      Math.round(Number(candidate.technical_skill     || 0) * 100),
        motivation: Math.round(Number(candidate.motivation          || 0) * 100),
        readiness:  Math.round(Number(candidate.interview_readiness || 0) * 100),
        dropout:    Math.round(Number(candidate.dropout_risk        || 0) * 100),
      };

      const hudDot = $("hud-dot");
      if (hudDot) hudDot.style.background = dotColor(candidate);

      const fills = {
        skill: $("hud-skill-fill"), motivation: $("hud-motivation-fill"),
        readiness: $("hud-readiness-fill"), dropout: $("hud-dropout-fill"),
      };
      const vals = {
        skill: $("hud-skill"), motivation: $("hud-motivation"),
        readiness: $("hud-readiness"), dropout: $("hud-dropout"),
      };
      for (const [k, el] of Object.entries(fills)) {
        if (el) { el.style.width = `${pcts[k]}%`; el.style.background = BAR_COLORS[k]; }
      }
      for (const [k, el] of Object.entries(vals)) {
        if (el) el.textContent = `${pcts[k]}%`;
      }

      // Focus bars in sidebar
      if (barsEl) {
        metrics.forEach(([, key]) => {
          const row = barsEl.querySelector(`[data-key="${key}"]`);
          if (!row) return;
          const v = Math.round(Number(candidate[key] || 0) * 100);
          const fill = row.querySelector(".fill");
          const pct  = row.querySelector(".bar-pct");
          if (fill) fill.style.width = `${v}%`;
          if (pct)  pct.textContent  = `${v}%`;
        });
      }
    }
  }

  function dotColor(c) {
    if (c.dropout_status === 1)    return BAR_COLORS.dropout;
    if (c.employment_status === 1) return "#2ea878";
    if (c.business_status === 1)   return "#30a8a8";
    return "#4894dc";
  }

  function setControlSender(sender) {
    sendControl = sender;
    if (replayBtn) replayBtn.disabled = !sender;
  }

  return { update, setControlSender };
}
