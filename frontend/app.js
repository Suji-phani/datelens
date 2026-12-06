import {
  renderAttributionChart,
  renderCommonFlagsChart,
  renderHealthyVsDrainingChart,
  renderLiftChart,
  renderPersonalizationRing,
  renderPulseTrendChart,
  renderQuadrantChart,
  renderStageBreakdownChart,
  renderSurvivalCurve,
} from "/static/charts.js";

const TOKEN_KEY = "datelens_token";

const STAGE_LABELS = {
  early_dates: "Early dates",
  seeing_regularly: "Seeing regularly",
  exclusive: "Exclusive",
  living_together: "Living together",
  no_contact: "No contact",
  talking_stage: "Talking stage (0 dates)",
  one_date: "1 date",
  two_dates: "2 dates",
  short_term: "Short-term (3–5 dates)",
  relationship: "Relationship (6+ dates)",
};

const state = {
  token: localStorage.getItem(TOKEN_KEY) || "",
  user: null,
  tab: "connections", // connections | person | patterns | how-it-works
  people: [],
  selectedPerson: null,
  modelWeights: null,
  blindSpots: [],
  insights: null,
  modelCard: null,
  authMode: "login", // login | register
  privacyBlur: false,
  sandboxPreview: null,
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function pct(val) {
  if (val === null || val === undefined) return "—";
  return `${Math.round(Number(val) * 100)}%`;
}

function stageLabel(code) {
  return STAGE_LABELS[code] || "Early dates";
}

function friendlyHorizon(surv) {
  if (!surv) return "Not enough dates yet";
  if (surv.median_capped) return "Likely 2+ years";
  const months = surv.median_days / 30.4;
  if (months < 3) return `Around ${Math.max(1, Math.round(months))}–3 months`;
  if (months < 12) return `Around ${Math.round(months)} months`;
  return `Around ${(months / 12).toFixed(1)} years`;
}

function sliderBadgeInfo(val, lo, hi) {
  const n = Number(val);
  if (n <= 1.5) return { text: `${n}/5 · ${lo}`, cls: "pill-rose" };
  if (n <= 2.5) return { text: `${n}/5 · Low`, cls: "pill-orange" };
  if (n < 3.5) return { text: `${n}/5 · Mixed`, cls: "pill-amber" };
  if (n < 4.5) return { text: `${n}/5 · Good`, cls: "pill-teal" };
  return { text: `${n}/5 · ${hi}`, cls: "pill-green" };
}

function renderSliderField(id, label, def, lo, hi) {
  const info = sliderBadgeInfo(def, lo, hi);
  return `
    <div class="field">
      <div class="field-label-row">
        <label for="${id}">${label}</label>
        <span class="pill ${info.cls}" id="${id}Val">${esc(info.text)}</span>
      </div>
      <div class="range-row">
        <input id="${id}" type="range" min="1" max="5" step="0.5" value="${def}" />
      </div>
      <div class="slider-ends"><span>1 · ${esc(lo)}</span><span>5 · ${esc(hi)}</span></div>
    </div>
  `;
}

function bindDynamicSlider(id, lo, hi) {
  const el = document.getElementById(id);
  const out = document.getElementById(`${id}Val`);
  el?.addEventListener("input", () => {
    const info = sliderBadgeInfo(el.value, lo, hi);
    out.textContent = info.text;
    out.className = `pill ${info.cls}`;
  });
}

function showToast(msg) {
  const el = document.getElementById("toastRoot");
  el.textContent = msg;
  el.className = "toast";
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    el.className = "hidden";
  }, 3200);
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) {
    headers["Authorization"] = `Bearer ${state.token}`;
  }
  const res = await fetch(path, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function setPrivacyBlur(active) {
  state.privacyBlur = Boolean(active);
  document.body.classList.toggle("privacy-blur", state.privacyBlur);
  document.getElementById("privacyBanner").classList.toggle("hidden", !state.privacyBlur);
  const btn = document.getElementById("privacyBlurBtn");
  if (btn) {
    btn.textContent = state.privacyBlur ? "Show Screen (Esc)" : "Hide Screen (Esc)";
  }
}

function tonePill(tone, text) {
  const valid = ["green", "teal", "amber", "orange", "rose", "neutral"].includes(tone)
    ? tone
    : "neutral";
  return `<span class="pill pill-${valid}">${esc(text)}</span>`;
}

function renderHeader() {
  const nav = document.getElementById("navLinks");
  const actions = document.getElementById("headerActions");

  if (!state.user) {
    nav.innerHTML = `
      <button type="button" class="nav-btn ${state.tab === "how-it-works" ? "active" : ""}" data-nav="how-it-works">
        How It Works
      </button>
    `;
    actions.innerHTML = `
      <button type="button" class="btn btn-ghost btn-sm" id="privacyBlurBtn">
        ${state.privacyBlur ? "Show Screen (Esc)" : "Hide Screen (Esc)"}
      </button>
    `;
  } else {
    nav.innerHTML = `
      <button type="button" class="nav-btn ${["connections", "person"].includes(state.tab) ? "active" : ""}" data-nav="connections">
        People
      </button>
      <button type="button" class="nav-btn ${state.tab === "patterns" ? "active" : ""}" data-nav="patterns">
        My Patterns
      </button>
      <button type="button" class="nav-btn ${state.tab === "how-it-works" ? "active" : ""}" data-nav="how-it-works">
        How It Works
      </button>
    `;
    actions.innerHTML = `
      <span class="pill pill-neutral sensitive-content">${esc(state.user.display_name)}</span>
      <button type="button" class="btn btn-ghost btn-sm" id="privacyBlurBtn">
        ${state.privacyBlur ? "Show Screen (Esc)" : "Hide Screen (Esc)"}
      </button>
      ${
        state.user.is_demo
          ? `<button type="button" class="btn btn-sm" id="resetDemoBtn">Reset Demo</button>`
          : ""
      }
      <button type="button" class="btn btn-ghost btn-sm" id="signOutBtn">Sign Out</button>
    `;
  }

  document.getElementById("privacyBlurBtn")?.addEventListener("click", () => {
    setPrivacyBlur(!state.privacyBlur);
  });

  nav.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.getAttribute("data-nav");
      state.tab = target;
      if (target === "connections") {
        state.selectedPerson = null;
        await loadDashboard();
      } else if (target === "patterns") {
        await loadInsights();
      } else if (target === "how-it-works") {
        await loadModelCard();
      }
      render();
    });
  });

  document.getElementById("resetDemoBtn")?.addEventListener("click", async () => {
    try {
      const data = await api("/api/auth/demo/reset", { method: "POST" });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem(TOKEN_KEY, state.token);
      state.selectedPerson = null;
      state.tab = "connections";
      await loadDashboard();
      showToast("Demo account reset.");
      render();
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("signOutBtn")?.addEventListener("click", () => {
    state.token = "";
    state.user = null;
    state.people = [];
    state.selectedPerson = null;
    localStorage.removeItem(TOKEN_KEY);
    state.tab = "connections";
    render();
  });
}

async function loadDashboard() {
  if (!state.token) return;
  const [meRes, peopleRes] = await Promise.all([api("/api/me"), api("/api/people")]);
  state.user = meRes.user;
  state.people = peopleRes.people;
  state.modelWeights = peopleRes.model_weights;
  state.blindSpots = peopleRes.blind_spots;
  setPrivacyBlur(state.user?.discreet_mode || state.privacyBlur);
}

async function loadPersonDetail(personId) {
  const res = await api(`/api/people/${personId}`);
  state.selectedPerson = res.person;
  state.tab = "person";
}

async function loadInsights() {
  const res = await api("/api/insights/me");
  state.insights = res;
  state.modelWeights = res.model_weights;
  state.blindSpots = res.blind_spots;
}

async function loadModelCard() {
  const res = await api("/api/model-card");
  state.modelCard = res;
}

function renderLanding() {
  return `
    <div class="hero-grid">
      <div class="card hero-card">
        <div>
          <span class="hero-eyebrow">
            <span class="hero-pulse-dot"></span>
            Not a dating app · Privacy-First Dating Intelligence
          </span>
          <h1 class="hero-title">
            Know if someone is <span class="hero-accent">truly right for you</span>—and how long it could last.
          </h1>
          <p class="hero-copy">
            Log calm 30-second reflections after dates. DateLens privately spots green flags,
            red flags, and hidden situationship patterns—personalized to your own dating history.
          </p>

          <div style="display:flex; flex-wrap:wrap; gap:10px; margin: 20px 0 8px;">
            <button type="button" class="btn btn-ink" id="exploreDemoBtn">
              Try Interactive Demo →
            </button>
            <button type="button" class="btn" id="openHowItWorksGuestBtn">
              See How It Works
            </button>
          </div>
        </div>

        <div class="trust-strip">
          <span>🔒 AES-128 Encrypted Notes</span>
          <span>⏳ 3-Date Signal Gate</span>
          <span>🧠 Trained on Real Dating Studies</span>
          <span>✨ 100% Free &amp; Private</span>
        </div>
      </div>

      <div class="card auth-card">
        <div class="tab-strip">
          <button type="button" class="tab-btn ${state.authMode === "login" ? "active" : ""}" data-auth-tab="login">Sign In</button>
          <button type="button" class="tab-btn ${state.authMode === "register" ? "active" : ""}" data-auth-tab="register">Create Free Account</button>
        </div>

        <form id="authForm">
          ${
            state.authMode === "register"
              ? `
            <div class="field">
              <label for="authName">Your First Name or Nickname</label>
              <input id="authName" type="text" required placeholder="e.g. Jordan" />
            </div>`
              : ""
          }
          <div class="field">
            <label for="authEmail">Email</label>
            <input id="authEmail" type="email" required placeholder="you@example.com" />
          </div>
          <div class="field">
            <label for="authPass">Password</label>
            <input id="authPass" type="password" required minlength="6" placeholder="At least 6 characters" />
          </div>
          ${
            state.authMode === "register"
              ? `
            <label class="checkbox-row">
              <input type="checkbox" id="authOptIn" />
              <span>Optional: Share anonymous score patterns (never your notes or names) to help DateLens get smarter over time.</span>
            </label>`
              : ""
          }
          <div id="authError" class="pill pill-rose hidden" style="margin-bottom:10px; white-space:normal;"></div>
          <button type="submit" class="btn btn-primary" style="width:100%;">
            ${state.authMode === "login" ? "Sign In" : "Start My Private Journal"}
          </button>
          <p class="muted" style="font-size:0.76rem; text-align:center; margin:12px 0 0;">
            Nicknames only · Press <span class="mono">Esc</span> anytime to blur screen
          </p>
        </form>
      </div>
    </div>

    <section class="bento-section">
      <div class="bento-heading">
        <h2>Inside your private journal</h2>
        <span class="muted" style="font-size:0.82rem;">Built for clarity, zero ML jargon, and total privacy</span>
      </div>

      <div class="bento-grid">
        <div class="bento-card">
          <div>
            ${tonePill("green", "Two Clear Answers")}
            <h3 class="card-title" style="margin-top:8px;">Separates Health from Longevity</h3>
            <p class="card-subtitle">Spots draining situationships early instead of confusing intense spark with a healthy match.</p>
          </div>
          <div class="bento-preview">
            <div class="bento-quad">
              <div class="bento-quad-cell" style="background:#C6DEF1; color:#275E88;">Healthy, Short Runway</div>
              <div class="bento-quad-cell" style="background:#C9E4DE; color:#226B5C;">★ Potential Match · 86%</div>
              <div class="bento-quad-cell" style="background:#F2C6DE; color:#993565;">Pass</div>
              <div class="bento-quad-cell" style="background:#F7D9C4; color:#9C4E26;">Situationship Risk</div>
            </div>
          </div>
        </div>

        <div class="bento-card">
          <div>
            ${tonePill("amber", "Local Flag Scanner")}
            <h3 class="card-title" style="margin-top:8px;">Instant Green &amp; Red Flag Detection</h3>
            <p class="card-subtitle">Personal names and handles are scrubbed automatically before scanning for consistency or boundary cues.</p>
          </div>
          <div class="bento-preview" style="display:grid; gap:7px;">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              ${tonePill("green", "Consistent Follow-Through")}
              <span class="mono muted" style="font-size:0.74rem;">Green Flag</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              ${tonePill("orange", "Hot-and-Cold / Mixed Signals")}
              <span class="mono muted" style="font-size:0.74rem;">Red Flag</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              ${tonePill("teal", "PII Hidden Before Scan")}
              <span class="mono muted" style="font-size:0.74rem;">[PERSON]</span>
            </div>
          </div>
        </div>

        <div class="bento-card">
          <div>
            ${tonePill("teal", "Personal Patterns")}
            <h3 class="card-title" style="margin-top:8px;">Learns What Actually Works for You</h3>
            <p class="card-subtitle">Compare your healthy vs. draining past experiences and track recurring flags across dates.</p>
          </div>
          <div class="bento-preview">
            <div class="bento-bar-row">
              <span style="font-weight:600;">Safety</span>
              <div class="bento-bar-track"><div class="bento-bar-fill" style="width:88%; background:#226B5C;"></div></div>
              <span class="mono" style="color:#226B5C; font-weight:700;">4.4</span>
            </div>
            <div class="bento-bar-row">
              <span style="font-weight:600;">Reliability</span>
              <div class="bento-bar-track"><div class="bento-bar-fill" style="width:80%; background:#275E88;"></div></div>
              <span class="mono" style="color:#275E88; font-weight:700;">4.0</span>
            </div>
            <div class="bento-bar-row">
              <span style="font-weight:600;">Fun &amp; Energy</span>
              <div class="bento-bar-track"><div class="bento-bar-fill" style="width:84%; background:#5C428F;"></div></div>
              <span class="mono" style="color:#5C428F; font-weight:700;">4.2</span>
            </div>
          </div>
        </div>

        <div class="bento-card">
          <div>
            ${tonePill("rose", "Private by Design")}
            <h3 class="card-title" style="margin-top:8px;">Encrypted Journal &amp; 3-Date Gate</h3>
            <p class="card-subtitle">Every reflection is encrypted at rest, and verdicts wait until Date 3 so one awkward evening never misleads you.</p>
          </div>
          <div class="bento-preview" style="display:grid; gap:6px;">
            <div style="display:flex; justify-content:space-between; font-size:0.75rem;">
              <span class="mono" style="color:var(--accent);">🔒 gAAAAABn7x…encrypted</span>
              <span class="mono muted">Fernet AES</span>
            </div>
            <div class="progress-track" style="height:8px;">
              <div class="progress-fill" style="width:66%;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:var(--text-muted);">
              <span>2 of 3 dates logged</span>
              <span>Unlocks on Date 3</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  `;
}

function wireLandingEvents() {
  document.querySelectorAll("[data-auth-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.authMode = btn.getAttribute("data-auth-tab");
      render();
    });
  });

  document.getElementById("exploreDemoBtn")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/auth/demo", { method: "POST" });
      state.token = res.token;
      state.user = res.user;
      localStorage.setItem(TOKEN_KEY, state.token);
      state.tab = "connections";
      await loadDashboard();
      render();
      showToast("Exploring Maya's sample journal");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("openHowItWorksGuestBtn")?.addEventListener("click", async () => {
    state.tab = "how-it-works";
    await loadModelCard();
    render();
  });

  document.getElementById("authForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("authError");
    errBox.classList.add("hidden");
    const email = document.getElementById("authEmail").value.trim();
    const password = document.getElementById("authPass").value;
    try {
      let res;
      if (state.authMode === "register") {
        const display_name = document.getElementById("authName").value.trim();
        const opt_in_global_learning = document.getElementById("authOptIn").checked;
        res = await api("/api/auth/register", {
          method: "POST",
          body: JSON.stringify({ email, display_name, password, opt_in_global_learning }),
        });
      } else {
        res = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({ email, password }),
        });
      }
      state.token = res.token;
      state.user = res.user;
      localStorage.setItem(TOKEN_KEY, state.token);
      state.tab = "connections";
      await loadDashboard();
      render();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });
}

function renderConnectionsDashboard() {
  const active = state.people.filter((p) => !p.is_retrospective && p.outcome_status === "active");
  const past = state.people.filter((p) => p.is_retrospective || p.outcome_status !== "active");
  const strength = Math.round((state.modelWeights?.personalization_strength || 0) * 100);
  const topSpot = state.blindSpots?.[0];

  const renderCard = (p, showQuickLog = false) => {
    const pred = p.prediction;
    const locked = pred.gate_locked;
    const surv12 = pred.sustainability?.surv_12m;
    const progressPct = Math.round((pred.signal_progress?.ratio || 0) * 100);

    return `
      <article class="card person-card sensitive-content" data-person-id="${p.id}">
        <div class="card-header">
          <div>
            <h3 class="card-title">${esc(p.nickname)}</h3>
            <p class="card-subtitle">${esc(p.met_context)} · ${esc(stageLabel(p.relationship_stage))} · ${p.date_count} date(s)</p>
          </div>
          ${tonePill(pred.verdict_tone, pred.verdict_label)}
        </div>

        ${
          locked
            ? `
          <div style="margin: 12px 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
              <span class="muted">Getting to know them</span>
              <span class="mono">${pred.signal_progress.logged} of ${pred.signal_progress.required} dates</span>
            </div>
            <div class="progress-track"><div class="progress-fill" style="width:${progressPct}%"></div></div>
            <p class="card-subtitle" style="margin-top:8px;">Flags &amp; tips are live; match outlook unlocks on Date 3.</p>
          </div>`
            : `
          <div class="person-metrics">
            <div class="mini-stat">
              <span>Healthy Fit</span>
              <strong>${pct(pred.health_score)}</strong>
            </div>
            <div class="mini-stat">
              <span>1-Year Outlook</span>
              <strong>${pct(surv12)}</strong>
            </div>
          </div>`
        }

        <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center; justify-content:space-between; margin-top:8px;">
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            ${tonePill("green", `${p.green_flag_count} Green`)}
            ${tonePill(p.red_flag_count > 0 ? "amber" : "neutral", `${p.red_flag_count} Red`)}
            ${p.safety_alert_count > 0 ? tonePill("rose", `${p.safety_alert_count} Safety`) : ""}
          </div>
          <div style="display:flex; gap:6px; align-items:center;">
            ${
              showQuickLog
                ? `<button type="button" class="btn btn-sm" data-quick-log="${p.id}">+ Log Date</button>`
                : ""
            }
            <span class="muted" style="font-size:0.8rem;">View →</span>
          </div>
        </div>
      </article>
    `;
  };

  const renderPastCard = (p) => {
    const durationText =
      p.outcome_duration_days != null
        ? `${Math.round(p.outcome_duration_days)} day(s)`
        : `${p.date_count} date(s)`;
    const healthBadge =
      p.outcome_healthy !== null && p.outcome_healthy !== undefined
        ? tonePill(p.outcome_healthy ? "green" : "rose", p.outcome_healthy ? "Healthy" : "Draining / Pass")
        : tonePill(p.prediction.verdict_tone, p.prediction.verdict_label);

    return `
      <article class="card person-card sensitive-content" data-person-id="${p.id}">
        <div class="card-header" style="margin-bottom:8px;">
          <div>
            <h3 class="card-title">${esc(p.nickname)}</h3>
            <p class="card-subtitle">${esc(stageLabel(p.relationship_stage))} · <span class="mono">${esc(durationText)}</span></p>
          </div>
          ${healthBadge}
        </div>
        ${
          p.outcome_reason
            ? `<p style="margin:6px 0 10px; font-size:0.85rem; color:var(--text-muted);">${esc(p.outcome_reason)}</p>`
            : `<p style="margin:6px 0 10px; font-size:0.85rem; color:var(--text-dim);">No ending note added.</p>`
        }
        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            ${tonePill("neutral", p.is_retrospective ? "Past experience" : "Tracked live")}
            ${p.outcome_status === "committed" ? tonePill("teal", "Committed") : ""}
          </div>
          <span class="muted" style="font-size:0.8rem;">View →</span>
        </div>
      </article>
    `;
  };

  return `
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px;">
      <div>
        <h1 style="margin:0; font-size:1.45rem; letter-spacing:-0.02em;">People</h1>
        <p class="card-subtitle">Track who you're seeing now and log past experiences to sharpen your patterns.</p>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:8px;">
        <button type="button" class="btn" id="addPastExpBtn">+ Add Past Experience</button>
        <button type="button" class="btn btn-primary" id="newPersonBtn">+ Add Someone New</button>
      </div>
    </div>

    <div class="grid-3" style="margin-bottom:16px;">
      <div class="kpi-box">
        <div class="kpi-label">Currently Seeing</div>
        <div class="kpi-value">${active.length}</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-label">Personalized to Your History</div>
        <div class="kpi-value" style="color:var(--accent);">${strength}%</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-label">Journal Privacy</div>
        <div class="kpi-value" style="font-size:0.98rem; margin-top:6px; color:var(--green);">Private &amp; Encrypted</div>
      </div>
    </div>

    ${
      topSpot
        ? `
      <div class="card-subtle sensitive-content" style="margin-bottom:16px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px;">
        <div>
          ${tonePill(topSpot.tone, `Your Pattern: ${topSpot.title}`)}
          <span style="margin-left:8px; font-size:0.86rem;" class="muted">${esc(topSpot.detail)}</span>
        </div>
        <button type="button" class="btn btn-sm" id="jumpPatternsBtn">See My Patterns</button>
      </div>`
        : ""
    }

    <h2 style="font-size:1rem; margin: 10px 0 10px; color:var(--text-muted);">Currently Seeing (${active.length})</h2>
    ${
      active.length
        ? `<div class="grid-2">${active.map((p) => renderCard(p, true)).join("")}</div>`
        : `<div class="card"><p class="muted" style="margin:0;">No one added yet. Tap <strong>+ Add Someone New</strong> to start your private journal.</p></div>`
    }

    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin: 26px 0 10px;">
      <h2 style="font-size:1rem; margin:0; color:var(--text-muted);">Past Dating History (${past.length})</h2>
      <button type="button" class="btn btn-sm" id="addPastExpSectionBtn">+ Add Past Experience</button>
    </div>
    ${
      past.length
        ? `<div class="grid-3">${past.map((p) => renderPastCard(p)).join("")}</div>`
        : `<div class="card-subtle"><p class="muted" style="margin:0; font-size:0.88rem;">No past experiences logged yet—add talking stages, 1-date fizzles, or past relationships to personalize your predictions immediately.</p></div>`
    }
  `;
}

function wireDashboardEvents() {
  document.getElementById("newPersonBtn")?.addEventListener("click", openNewPersonModal);
  document.getElementById("addPastExpBtn")?.addEventListener("click", openPastExperienceModal);
  document.getElementById("addPastExpSectionBtn")?.addEventListener("click", openPastExperienceModal);
  document.getElementById("jumpPatternsBtn")?.addEventListener("click", async () => {
    state.tab = "patterns";
    await loadInsights();
    render();
  });

  document.querySelectorAll("[data-quick-log]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const pid = Number(btn.getAttribute("data-quick-log"));
      const person = state.people.find((x) => x.id === pid);
      if (person) {
        openLogDateModal(person);
      }
    });
  });

  document.querySelectorAll("[data-person-id]").forEach((card) => {
    card.addEventListener("click", async () => {
      const pid = Number(card.getAttribute("data-person-id"));
      await loadPersonDetail(pid);
      render();
    });
  });
}

function renderPersonDetail() {
  const p = state.selectedPerson;
  if (!p) return "";
  const pred = p.prediction;
  const locked = pred.gate_locked;
  const surv = pred.sustainability;
  const entries = p.entries || [];
  const flags = p.flags || [];

  const safetyBanner = pred.safety_override_active
    ? `
    <div class="safety-alert-card sensitive-content">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <strong>Important Safety Check — Protect Your Boundaries</strong>
        ${tonePill("rose", "Safety Notice")}
      </div>
      <p style="margin:8px 0 0; font-size:0.9rem;">
        Your notes mention controlling, isolating, pressuring, or intimidating behavior.
        DateLens never recommends someone as a match while safety concerns are active.
      </p>
      <div class="safety-resource-grid">
        ${(pred.safety_resources || [])
          .map(
            (r) => `
          <div class="card-subtle">
            <strong style="font-size:0.84rem;">${esc(r.name)}</strong>
            <div style="font-size:0.8rem; color:var(--text-muted); margin-top:3px;">${esc(r.contact)}</div>
            <a href="${esc(r.url)}" target="_blank" rel="noopener" style="font-size:0.78rem;">Visit confidential support ↗</a>
          </div>`
          )
          .join("")}
      </div>
    </div>`
    : "";

  const personalDiffPts = Math.round((pred.personal_health_delta || 0) * 100);
  const personalNote =
    Math.abs(personalDiffPts) >= 1
      ? `Adjusted ${personalDiffPts > 0 ? "+" : ""}${personalDiffPts}% based on your past patterns`
      : "Aligned with your past patterns";

  const intelligenceSection = locked
    ? `
    <div class="card sensitive-content" style="margin-bottom:16px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Getting to Know Them (${pred.signal_progress.logged} of ${pred.signal_progress.required} dates logged)</h2>
          <p class="card-subtitle">We wait until Date 3 before giving a match or longevity read so one night never misleads you.</p>
        </div>
        ${tonePill("amber", "Unlocks on Date 3")}
      </div>
      <div class="progress-track" style="margin: 10px 0 14px;">
        <div class="progress-fill" style="width:${Math.round(pred.signal_progress.ratio * 100)}%"></div>
      </div>
      <p class="muted" style="font-size:0.88rem; margin:0;">
        Log ${Math.max(1, 3 - pred.signal_progress.logged)} more date(s) to unlock the full Match &amp; Timeline outlook.
        Your green flags, red flags, and next-date tips are already ready below.
      </p>
    </div>`
    : `
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Match &amp; Long-Term Picture</h2>
            <p class="card-subtitle">Signal confidence: ${esc(pred.confidence_level)}</p>
          </div>
          ${tonePill(pred.verdict_tone, pred.verdict_label)}
        </div>

        <div class="person-metrics" style="margin-top:6px;">
          <div class="mini-stat">
            <span>Healthy Fit Score</span>
            <strong>${pct(pred.health_score)}</strong>
            <div style="font-size:0.74rem; color:var(--text-muted); margin-top:2px;">${esc(personalNote)}</div>
          </div>
          <div class="mini-stat">
            <span>1-Year Outlook</span>
            <strong>${pct(surv?.surv_12m)}</strong>
            <div style="font-size:0.74rem; color:var(--text-muted); margin-top:2px;">${esc(friendlyHorizon(surv))}</div>
          </div>
        </div>

        <p style="font-size:0.88rem; color:var(--text-muted); margin: 8px 0 12px;">${esc(pred.verdict_summary)}</p>
        <div class="chart-wrap">
          ${renderQuadrantChart(pred.health_score, surv?.surv_12m || 0.5, pred.quadrant)}
        </div>
      </div>

      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">How Long Could This Last?</h2>
            <p class="card-subtitle">${esc(friendlyHorizon(surv))} · shaded band narrows as you log more dates</p>
          </div>
        </div>
        <div class="grid-4" style="margin-bottom:10px;">
          <div class="mini-stat"><span>3 Months</span><strong>${pct(surv?.surv_3m)}</strong></div>
          <div class="mini-stat"><span>6 Months</span><strong>${pct(surv?.surv_6m)}</strong></div>
          <div class="mini-stat"><span>1 Year</span><strong>${pct(surv?.surv_12m)}</strong></div>
          <div class="mini-stat"><span>2 Years</span><strong>${pct(surv?.surv_24m)}</strong></div>
        </div>
        <div class="chart-wrap">
          ${renderSurvivalCurve(surv?.curve || [], surv?.median_days, surv?.median_capped)}
        </div>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">What's Helping vs. Hurting</h2>
            <p class="card-subtitle">Top reasons behind your current fit score</p>
          </div>
        </div>
        <div class="chart-wrap">
          ${renderAttributionChart(pred.attributions || [])}
        </div>
      </div>

      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">How It's Trending Across Dates</h2>
            <p class="card-subtitle">Spot steady comfort vs. hot-and-cold swings</p>
          </div>
        </div>
        <div class="chart-wrap">
          ${renderPulseTrendChart(entries)}
        </div>
      </div>
    </div>`;

  const flagsHtml = flags.length
    ? flags
        .map((f) => {
          const pillTone = f.tier === "green" ? "green" : f.tier === "safety_alert" ? "rose" : "amber";
          const tierLabel = f.tier === "green" ? "Green Flag" : f.tier === "safety_alert" ? "Safety Flag" : "Red Flag";
          return `
            <div class="flag-item ${f.dismissed ? "dismissed" : ""}">
              <div>
                <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
                  ${tonePill(pillTone, tierLabel)}
                  <strong>${esc(f.label)}</strong>
                  ${f.dismissed ? tonePill("neutral", "Ignored by you") : ""}
                </div>
                ${f.evidence_quote ? `<p class="flag-quote">“${esc(f.evidence_quote)}”</p>` : ""}
              </div>
              <button type="button" class="btn btn-sm btn-ghost" data-toggle-flag="${f.id}">
                ${f.dismissed ? "Bring Back" : "Not a flag for me"}
              </button>
            </div>
          `;
        })
        .join("")
    : `<p class="muted" style="margin:0;">No flags noticed yet—write a short note on your next date check-in.</p>`;

  const entriesHtml = entries.length
    ? [...entries]
        .reverse()
        .map(
          (e) => `
          <div class="entry-item">
            <div class="entry-meta">
              <strong>Entry #${e.date_number} · ${esc(e.date_occurred_at)}</strong>
              <span>🔒 Private &amp; encrypted${e.redaction_count > 0 ? " · personal details hidden before scan" : ""}</span>
            </div>
            <div class="score-chips">
              <span class="score-chip">Fun &amp; Energy ${e.energy_score}/5</span>
              <span class="score-chip">Reliability ${e.consistency_score}/5</span>
              <span class="score-chip">Safety ${e.safety_score}/5</span>
              <span class="score-chip">Spark ${e.spark_score}/5</span>
              <span class="score-chip">Mutual Effort ${e.reciprocity_score}/5</span>
            </div>
            <p style="margin:0; font-size:0.9rem;">${e.note ? esc(e.note) : "<span class='muted'>No written note added.</span>"}</p>
          </div>
        `
        )
        .join("")
    : p.is_retrospective
      ? `
        <div class="entry-item" style="margin-bottom:0;">
          <div class="entry-meta">
            <strong>Past Experience Summary · ${esc(stageLabel(p.relationship_stage))}</strong>
            <span class="mono">${p.outcome_duration_days != null ? `${Math.round(p.outcome_duration_days)} day(s)` : ""}</span>
          </div>
          <p style="margin:0; font-size:0.9rem;">${p.outcome_reason ? esc(p.outcome_reason) : "<span class='muted'>No ending note recorded.</span>"}</p>
        </div>`
      : `<p class="muted" style="margin:0;">No journal notes yet — write a quick reflection above or tap <strong>+ Log a Date</strong> to include sliders.</p>`;

  const quickJournalBox = !p.is_retrospective
    ? `
      <form id="quickJournalForm" style="margin-bottom:16px;">
        <div class="field" style="margin-bottom:8px;">
          <label for="quickJournalNote">Write a quick journal note about ${esc(p.nickname)}</label>
          <textarea id="quickJournalNote" required placeholder="How are things feeling? Anything stand out, bother you, or feel really good?"></textarea>
        </div>
        <div id="quickJournalPreview" style="margin-bottom:8px;"></div>
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
          <button type="button" class="btn btn-sm" id="quickJournalPreviewBtn">Check Flags First</button>
          <button type="submit" class="btn btn-primary btn-sm">Save Journal Note</button>
          <span class="muted" style="font-size:0.76rem;">Want to adjust all 6 ratings too? Use <strong>+ Log a Date</strong> above.</span>
        </div>
      </form>
      <hr class="divider" />`
    : "";

  return `
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:16px;">
      <div style="display:flex; align-items:center; gap:10px;">
        <button type="button" class="btn btn-sm btn-ghost" id="backDashBtn">← All People</button>
        <div class="sensitive-content">
          <h1 style="margin:0; font-size:1.4rem;">${esc(p.nickname)}</h1>
          <span class="card-subtitle">${esc(p.met_context)} · ${esc(stageLabel(p.relationship_stage))}</span>
        </div>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:8px;">
        <button type="button" class="btn btn-primary" id="logDateBtn">+ Log a Date</button>
        <button type="button" class="btn" id="recordOutcomeBtn">Mark Outcome</button>
        <button type="button" class="btn btn-danger btn-sm" id="deletePersonBtn">Delete</button>
      </div>
    </div>

    ${safetyBanner}
    ${intelligenceSection}

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Green Flags &amp; Red Flags</h2>
            <p class="card-subtitle">Spotted from your notes—dismiss anything that doesn't bother you</p>
          </div>
        </div>
        ${flagsHtml}
      </div>

      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Things to Notice Next Time</h2>
            <p class="card-subtitle">Simple prompts for your next date</p>
          </div>
        </div>
        <ul style="margin:0; padding-left:18px; display:grid; gap:10px; font-size:0.9rem;">
          ${(pred.coaching_prompts || []).map((q) => `<li>${esc(q)}</li>`).join("")}
        </ul>
      </div>
    </div>

    <div class="card sensitive-content">
      <div class="card-header">
        <div>
          <h2 class="card-title">Private Date Journal</h2>
          <p class="card-subtitle">Encrypted at rest · only visible when you're signed in</p>
        </div>
      </div>
      ${quickJournalBox}
      ${entriesHtml}
    </div>
  `;
}

function wirePersonEvents() {
  const p = state.selectedPerson;
  if (!p) return;

  document.getElementById("backDashBtn")?.addEventListener("click", async () => {
    state.selectedPerson = null;
    state.tab = "connections";
    await loadDashboard();
    render();
  });

  document.getElementById("logDateBtn")?.addEventListener("click", () => openLogDateModal(p));
  document.getElementById("recordOutcomeBtn")?.addEventListener("click", () => openOutcomeModal(p));

  document.getElementById("quickJournalPreviewBtn")?.addEventListener("click", async () => {
    const note = document.getElementById("quickJournalNote").value.trim();
    if (!note) {
      showToast("Write a short note first to preview flags.");
      return;
    }
    try {
      const res = await api("/api/nlp/preview", {
        method: "POST",
        body: JSON.stringify({ person_nickname: p.nickname, note }),
      });
      document.getElementById("quickJournalPreview").innerHTML = renderPreviewBox(res.preview);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("quickJournalForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const note = document.getElementById("quickJournalNote").value.trim();
    if (!note) return;
    const prev = (p.entries && p.entries.length) ? p.entries[p.entries.length - 1] : null;
    try {
      const res = await api(`/api/people/${p.id}/entries`, {
        method: "POST",
        body: JSON.stringify({
          energy_score: prev ? prev.energy_score : 3.0,
          consistency_score: prev ? prev.consistency_score : 3.0,
          safety_score: prev ? prev.safety_score : 3.0,
          spark_score: prev ? prev.spark_score : 3.0,
          reciprocity_score: prev ? prev.reciprocity_score : 3.0,
          values_score: prev && prev.values_score != null ? prev.values_score : (p.values_alignment_initial || 3.0),
          note,
        }),
      });
      state.selectedPerson = res.person;
      render();
      showToast("Journal note saved & scanned for flags!");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("deletePersonBtn")?.addEventListener("click", async () => {
    if (!confirm(`Permanently delete "${p.nickname}" and all journal notes?`)) return;
    try {
      await api(`/api/people/${p.id}`, { method: "DELETE" });
      state.selectedPerson = null;
      state.tab = "connections";
      await loadDashboard();
      render();
      showToast("Deleted permanently.");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.querySelectorAll("[data-toggle-flag]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fid = Number(btn.getAttribute("data-toggle-flag"));
      try {
        const res = await api(`/api/flags/${fid}/toggle`, { method: "POST" });
        state.selectedPerson = res.person;
        state.modelWeights = res.model_weights;
        render();
        showToast(res.dismissed ? "Got it — DateLens updated to your preference." : "Flag restored.");
      } catch (err) {
        showToast(err.message);
      }
    });
  });
}

function renderPatternsView() {
  const mw = state.modelWeights || {};
  const strengthPct = Math.round((mw.personalization_strength || 0) * 100);
  const spots = state.blindSpots || [];
  const recs = state.insights?.history_records || [];
  const pa = state.insights?.pattern_analytics || {};
  const reasons = pa.ending_reasons || [];

  const reasonsHtml = reasons.length
    ? `
      <div style="margin-top:12px; padding-top:10px; border-top:1px solid var(--border);">
        <div class="muted" style="font-size:0.78rem; margin-bottom:7px; font-weight:600;">Most Common Endings</div>
        <div style="display:flex; flex-wrap:wrap; gap:6px;">
          ${reasons
            .map((r, i) => {
              const tones = ["rose", "orange", "amber", "teal", "neutral"];
              return tonePill(tones[i % tones.length], `${r.label} (${r.count})`);
            })
            .join("")}
        </div>
      </div>`
    : "";

  return `
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px;">
      <div>
        <h1 style="margin:0; font-size:1.45rem;">My Patterns</h1>
        <p class="card-subtitle">A visual snapshot of what energizes you, what drains you, and where things tend to drop off.</p>
      </div>
      <button type="button" class="btn btn-primary" id="patternsAddPastBtn">+ Add Past Experience</button>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Your Personalization</h2>
            <p class="card-subtitle">Grows sharper with each past or finished experience</p>
          </div>
        </div>
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:18px;">
          ${renderPersonalizationRing(strengthPct)}
          <div style="flex:1; min-width:160px; display:grid; gap:8px;">
            <div class="mini-stat"><span>Healthy Experiences</span><strong style="color:var(--green);">${pa.healthy_count ?? 0}</strong></div>
            <div class="mini-stat"><span>Draining / Ended</span><strong style="color:var(--rose);">${pa.draining_count ?? 0}</strong></div>
            <div class="mini-stat"><span>Total Saved Histories</span><strong>${recs.length}</strong></div>
          </div>
        </div>
      </div>

      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Healthy vs. Draining Snapshot</h2>
            <p class="card-subtitle">Average ratings (1–5) comparing what worked vs. what didn't</p>
          </div>
        </div>
        <div class="chart-wrap">
          ${renderHealthyVsDrainingChart(pa.healthy_vs_draining || [])}
        </div>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Where Things Usually End</h2>
            <p class="card-subtitle">Breakdown by stage reached &amp; common ending reasons</p>
          </div>
        </div>
        <div class="chart-wrap">
          ${renderStageBreakdownChart(pa.stage_breakdown || [])}
        </div>
        ${reasonsHtml}
      </div>

      <div class="card sensitive-content">
        <div class="card-header">
          <div>
            <h2 class="card-title">Most Common Green &amp; Red Flags</h2>
            <p class="card-subtitle">Signals that show up most often across your notes &amp; experiences</p>
          </div>
        </div>
        <div class="chart-wrap">
          ${renderCommonFlagsChart(pa.common_flags || [])}
        </div>
      </div>
    </div>

    <div class="card sensitive-content" style="margin-bottom:16px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Key Takeaways &amp; Blind Spots</h2>
          <p class="card-subtitle">Plain-English summary of your visual patterns above</p>
        </div>
      </div>
      <div class="grid-2">
        ${spots
          .map(
            (s) => `
          <div class="card-subtle">
            ${tonePill(s.tone, s.title)}
            <p style="margin:8px 0 0; font-size:0.86rem; color:var(--text-muted);">${esc(s.detail)}</p>
          </div>`
          )
          .join("")}
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Privacy &amp; Data Controls</h2>
          <p class="card-subtitle">You stay in complete control of your journal</p>
        </div>
      </div>
      <label class="checkbox-row">
        <input type="checkbox" id="optInToggle" ${state.user?.opt_in_global_learning ? "checked" : ""} />
        <span>Share <strong>anonymous number patterns only</strong> (never notes or names) when I mark a final outcome to help improve DateLens.</span>
      </label>
      <label class="checkbox-row">
        <input type="checkbox" id="discreetDefaultToggle" ${state.user?.discreet_mode ? "checked" : ""} />
        <span>Blur screen automatically when I open DateLens.</span>
      </label>
      <hr class="divider" />
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
        <span class="muted" style="font-size:0.8rem;">Permanently removes your account and every encrypted note.</span>
        <button type="button" class="btn btn-danger btn-sm" id="hardDeleteAccountBtn">Delete Account</button>
      </div>
    </div>
  `;
}

function wirePatternsEvents() {
  document.getElementById("patternsAddPastBtn")?.addEventListener("click", openPastExperienceModal);

  document.getElementById("optInToggle")?.addEventListener("change", async (e) => {
    try {
      const res = await api("/api/me/settings", {
        method: "PATCH",
        body: JSON.stringify({ opt_in_global_learning: e.target.checked }),
      });
      state.user = res.user;
      showToast(e.target.checked ? "Anonymous pattern sharing turned on." : "Anonymous sharing turned off.");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("discreetDefaultToggle")?.addEventListener("change", async (e) => {
    try {
      const res = await api("/api/me/settings", {
        method: "PATCH",
        body: JSON.stringify({ discreet_mode: e.target.checked }),
      });
      state.user = res.user;
      setPrivacyBlur(e.target.checked);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("hardDeleteAccountBtn")?.addEventListener("click", async () => {
    if (!confirm("Permanently delete your account and all notes? This cannot be undone.")) return;
    try {
      await api("/api/me", { method: "DELETE" });
      state.token = "";
      state.user = null;
      localStorage.removeItem(TOKEN_KEY);
      state.tab = "connections";
      render();
      showToast("Account deleted.");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function renderPreviewBox(pv) {
  return `
    <div class="card-subtle">
      <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
        <strong style="font-size:0.84rem;">How DateLens Reads Your Note Privately</strong>
        ${tonePill("teal", `${pv.redaction_count} personal detail(s) hidden`)}
      </div>
      <p class="mono" style="font-size:0.78rem; color:var(--accent); margin:0 0 10px;">${esc(pv.scrubbed_text)}</p>
      <strong style="font-size:0.84rem;">Flags Spotted (${(pv.flags || []).length})</strong>
      <div style="display:grid; gap:6px; margin-top:6px;">
        ${(pv.flags || [])
          .map(
            (f) => `
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:0.82rem;">
            <span>${tonePill(f.tier === "green" ? "green" : f.tier === "safety_alert" ? "rose" : "amber", f.label)}</span>
            <span class="muted" style="font-size:0.76rem;">${f.tier === "green" ? "Green flag" : f.tier === "safety_alert" ? "Safety flag" : "Red flag"}</span>
          </div>`
          )
          .join("") || `<span class="muted" style="font-size:0.82rem;">No flags triggered in this note.</span>`}
      </div>
    </div>
  `;
}

function renderHowItWorksView() {
  const mc = state.modelCard;
  if (!mc) return `<div class="card">Loading…</div>`;
  const m = mc.metrics;
  const hc = m.health_classifier;
  const sm = m.survival_model;
  const rb = m.real_benchmarks || {};
  const hcm = rb.stanford_hcmst || {};
  const col = rb.columbia_speed_dating || {};

  return `
    <div style="margin-bottom:16px;">
      <h1 style="margin:0; font-size:1.45rem;">How DateLens Works</h1>
      <p class="card-subtitle">Simple, private, and built to help you make calmer dating decisions.</p>
    </div>

    <div class="grid-3" style="margin-bottom:16px;">
      <div class="card">
        <div class="step-badge" style="background:var(--pastel-mint); color:var(--green);">1</div>
        <h3 class="card-title">30-Second Check-In</h3>
        <p class="card-subtitle" style="margin-top:6px;">
          After a date, slide 6 quick bars (fun, reliability, safety, spark, mutual effort, values) and jot down a sentence or two.
        </p>
      </div>
      <div class="card">
        <div class="step-badge" style="background:var(--pastel-lavender); color:var(--accent);">2</div>
        <h3 class="card-title">Private Flag Check</h3>
        <p class="card-subtitle" style="margin-top:6px;">
          Names, addresses, and handles are stripped automatically before scanning for green flags, red flags, or boundary warnings.
        </p>
      </div>
      <div class="card">
        <div class="step-badge" style="background:var(--pastel-blue); color:var(--teal);">3</div>
        <h3 class="card-title">Two Honest Answers</h3>
        <p class="card-subtitle" style="margin-top:6px;">
          After 3 dates, DateLens tells you both <strong>if they're healthy for you</strong> and <strong>how long it could last</strong>—calling out draining situationships early.
        </p>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:18px;">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Try the Private Flag Scanner</h2>
            <p class="card-subtitle">Type any example date note to see how personal details are hidden and flags are spotted</p>
          </div>
        </div>
        <form id="sandboxForm">
          <div class="field">
            <label for="sandboxAlias">Example Nickname</label>
            <input id="sandboxAlias" type="text" value="Marcus" />
          </div>
          <div class="field">
            <label for="sandboxNote">Example Date Note</label>
            <textarea id="sandboxNote">Met Marcus at 450 Boylston St (@marcus_k). He showed up 40 mins late without a real apology, brushed it off, then became super affectionate when I got quiet. Left feeling oddly anxious.</textarea>
          </div>
          <button type="submit" class="btn btn-primary">Test Private Scanner</button>
        </form>
        <div id="sandboxOutput" style="margin-top:14px;">
          ${
            state.sandboxPreview
              ? renderPreviewBox(state.sandboxPreview)
              : `<p class="muted" style="font-size:0.84rem; margin:0;">Tap the button above to preview how DateLens hides names/addresses and spots patterns.</p>`
          }
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Our Privacy &amp; Fairness Promise</h2>
            <p class="card-subtitle">Built into every screen from Day 1</p>
          </div>
        </div>
        <ul style="margin:0; padding-left:18px; display:grid; gap:9px; font-size:0.88rem; color:var(--text-muted);">
          <li><strong>Nicknames only:</strong> Never asks for real full names, photos, or social accounts.</li>
          <li><strong>Encrypted notes:</strong> Every journal entry is locked at rest—only readable in your account.</li>
          <li><strong>Never judges by demographics:</strong> Scores are based only on actions, consistency, safety, and shared goals—never race, gender, or income.</li>
          <li><strong>Waits for real signal:</strong> Verdicts stay locked until Date 3 so one off night doesn't mislead you.</li>
          <li><strong>Safety first:</strong> Serious boundary or control warnings automatically override positive match ratings and offer confidential support lines.</li>
          <li><strong>One-tap delete:</strong> Delete any person or your entire account permanently at any time.</li>
        </ul>
      </div>
    </div>

    <details class="tech-drawer">
      <summary>
        <span>For Recruiters &amp; Engineers: Real Dataset Benchmarks &amp; Technical ML Details</span>
        <span class="pill pill-neutral">Expand ▾</span>
      </summary>

      <p class="card-subtitle" style="margin-bottom:14px;">
        ${esc(m.dataset.methodology)} · Zero protected demographic features.
      </p>

      <div class="grid-2" style="margin-bottom:16px;">
        ${
          hcm.available
            ? `
          <div class="card-subtle">
            <div class="card-header">
              <div>
                <h3 class="card-title">Real Benchmark: Stanford HCMST</h3>
                <p class="card-subtitle">n=${hcm.n_couples_followed} cleaned couples (${hcm.clean_shape ? hcm.clean_shape[1] : 10} cols, ${hcm.n_breakups} breakups)</p>
              </div>
              ${tonePill("green", "Real Data")}
            </div>
            <div class="grid-3" style="margin-bottom:10px;">
              <div class="mini-stat"><span>All C-Index</span><strong>${hcm.all_couples_c_index.toFixed(4)}</strong></div>
              <div class="mini-stat"><span>Unmarried C-Idx</span><strong>${hcm.unmarried_cohort.c_index.toFixed(4)}</strong></div>
              <div class="mini-stat"><span>Unmarried 1y/2y</span><strong>${pct(hcm.unmarried_cohort.km_survival_1y)}/${pct(hcm.unmarried_cohort.km_survival_2y)}</strong></div>
            </div>
            <div style="display:grid; gap:5px;">
              ${(hcm.cox_hazard_ratios || [])
                .slice(0, 5)
                .map(
                  (r) => `
                <div style="display:flex; justify-content:space-between; font-size:0.81rem; padding:5px 9px; background:var(--bg-card); border-radius:7px;">
                  <span>${esc(r.feature)}</span>
                  <span class="mono">HR ${r.hazard_ratio.toFixed(3)}</span>
                </div>`
                )
                .join("")}
            </div>
          </div>`
            : ""
        }
        ${
          col.available
            ? `
          <div class="card-subtle">
            <div class="card-header">
              <div>
                <h3 class="card-title">Real Benchmark: Columbia Speed Dating</h3>
                <p class="card-subtitle">n=${col.n_interactions} cleaned dates (${col.clean_shape ? col.clean_shape[1] : 21} cols, wave-grouped leak-free split)</p>
              </div>
              ${tonePill("teal", "Real Data")}
            </div>
            <div class="grid-2" style="margin-bottom:10px;">
              <div class="mini-stat">
                <span>Mutual Match AUC</span>
                <strong>${col.mutual_match_task.roc_auc.toFixed(4)}</strong>
                <div style="font-size:0.72rem; color:var(--text-muted);">Brier ${col.mutual_match_task.brier_score.toFixed(3)} · ECE ${col.mutual_match_task.ece.toFixed(3)}</div>
              </div>
              <div class="mini-stat">
                <span>Self-Decision AUC</span>
                <strong>${col.self_decision_task.roc_auc.toFixed(4)}</strong>
                <div style="font-size:0.72rem; color:var(--text-muted);">Brier ${col.self_decision_task.brier_score.toFixed(3)} · ECE ${col.self_decision_task.ece.toFixed(3)}</div>
              </div>
            </div>
            <div style="display:grid; gap:5px;">
              ${(col.mutual_match_task.top_drivers || [])
                .slice(0, 5)
                .map(
                  (d) => `
                <div style="display:flex; justify-content:space-between; font-size:0.81rem; padding:5px 9px; background:var(--bg-card); border-radius:7px;">
                  <span>${esc(d.feature)}</span>
                  <span class="mono">${d.lr_coef >= 0 ? "+" : ""}${d.lr_coef.toFixed(3)}</span>
                </div>`
                )
                .join("")}
            </div>
          </div>`
            : ""
        }
      </div>

      <div class="kpi-strip" style="margin-bottom:16px;">
        <div class="kpi-box">
          <div class="kpi-label">Hybrid Journal ROC-AUC</div>
          <div class="kpi-value" style="color:var(--green);">${hc.roc_auc.toFixed(4)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Hybrid Brier / ECE</div>
          <div class="kpi-value">${hc.brier_score.toFixed(3)} / ${hc.ece.toFixed(3)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Hybrid Survival C-Index</div>
          <div class="kpi-value" style="color:var(--accent);">${sm.c_index.toFixed(4)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Opt-In Snapshots</div>
          <div class="kpi-value">${mc.opt_in_anonymized_snapshots_count}</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card-subtle">
          <h3 class="card-title" style="margin-bottom:6px;">Personalization Lift Curve (N=0 → 8)</h3>
          <div class="chart-wrap">${renderLiftChart(m.personalization_lift)}</div>
        </div>
        <div class="card-subtle">
          <h3 class="card-title" style="margin-bottom:8px;">Top Global Feature Importances (Mean |SHAP|)</h3>
          <div style="display:grid; gap:6px;">
            ${(m.global_feature_importance || [])
              .slice(0, 7)
              .map(
                (f) => `
              <div style="display:flex; justify-content:space-between; font-size:0.82rem; padding:5px 9px; background:var(--bg-card); border-radius:7px;">
                <span>${esc(f.label)}</span>
                <span class="mono" style="color:var(--teal);">${f.mean_abs_shap.toFixed(3)}</span>
              </div>`
              )
              .join("")}
          </div>
        </div>
      </div>
    </details>
  `;
}

function wireHowItWorksEvents() {
  document.getElementById("sandboxForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const person_nickname = document.getElementById("sandboxAlias").value.trim();
    const note = document.getElementById("sandboxNote").value;
    try {
      const res = await api("/api/nlp/preview", {
        method: "POST",
        body: JSON.stringify({ person_nickname, note }),
      });
      state.sandboxPreview = res.preview;
      document.getElementById("sandboxOutput").innerHTML = renderPreviewBox(res.preview);
    } catch (err) {
      showToast(err.message);
    }
  });
}

// --- Modals ---
function closeModal() {
  const root = document.getElementById("modalRoot");
  root.className = "hidden";
  root.innerHTML = "";
}

function openModal(innerHtml) {
  const root = document.getElementById("modalRoot");
  root.className = "modal-backdrop";
  root.innerHTML = `<div class="modal-panel">${innerHtml}</div>`;
  root.addEventListener(
    "click",
    (e) => {
      if (e.target === root) closeModal();
    },
    { once: true }
  );
}

function openNewPersonModal() {
  openModal(`
    <div class="card-header">
      <div>
        <h2 class="card-title">Add Someone New</h2>
        <p class="card-subtitle">Use a fun nickname—we never ask for real names or photos.</p>
      </div>
      <button type="button" class="btn btn-sm btn-ghost" id="closeModalBtn">✕</button>
    </div>
    <form id="newPersonForm">
      <div class="field">
        <label for="npNickname">Nickname</label>
        <input id="npNickname" type="text" required placeholder="e.g. Bookstore Tuesday" />
      </div>
      <div class="grid-2">
        <div class="field">
          <label for="npContext">How did you meet?</label>
          <select id="npContext">
            <option value="Online / Dating app">Online / Dating app</option>
            <option value="Through friends" selected>Through friends</option>
            <option value="Work or school">Work or school</option>
            <option value="In person / Hobby">In person / Hobby</option>
            <option value="Other">Other</option>
          </select>
        </div>
        <div class="field">
          <label for="npStage">Current stage</label>
          <select id="npStage">
            <option value="early_dates" selected>Early dates</option>
            <option value="seeing_regularly">Seeing regularly</option>
            <option value="exclusive">Exclusive</option>
            <option value="living_together">Living together</option>
            <option value="no_contact">No contact</option>
          </select>
        </div>
      </div>
      ${renderSliderField("npInterests", "Shared interests &amp; ambition fit", 3.5, "Very different", "Great match")}
      ${renderSliderField("npValues", "Core values &amp; relationship goals fit", 3.5, "Different pages", "Same page")}
      <button type="submit" class="btn btn-primary" style="width:100%;">Save &amp; Start Journaling</button>
    </form>
  `);
  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  const valSlider = document.getElementById("npValues");
  const intSlider = document.getElementById("npInterests");
  bindDynamicSlider("npInterests", "Very different", "Great match");
  bindDynamicSlider("npValues", "Different pages", "Same page");

  document.getElementById("newPersonForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/people", {
        method: "POST",
        body: JSON.stringify({
          nickname: document.getElementById("npNickname").value.trim(),
          met_context: document.getElementById("npContext").value,
          relationship_stage: document.getElementById("npStage").value,
          values_alignment_initial: Number(valSlider.value),
          interests_ambition_fit: Number(intSlider.value),
        }),
      });
      closeModal();
      state.selectedPerson = res.person;
      state.tab = "person";
      render();
      showToast("Added — log your first date check-in!");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function openPastExperienceModal() {
  openModal(`
    <div class="card-header">
      <div>
        <h2 class="card-title">Add a Past Dating Experience</h2>
        <p class="card-subtitle">Talking stage, 1 date, situationship, or relationship — no 3-date minimum.</p>
      </div>
      <button type="button" class="btn btn-sm btn-ghost" id="closeModalBtn">✕</button>
    </div>
    <form id="pastExpForm">
      <div class="field">
        <label for="retroName">Nickname (just for you)</label>
        <input id="retroName" type="text" required placeholder="e.g. Hinge Coffee Guy" />
      </div>
      <div class="grid-2">
        <div class="field">
          <label for="retroStage">How far did it go?</label>
          <select id="retroStage">
            <option value="talking_stage">Talking stage (0 dates)</option>
            <option value="one_date" selected>1 date</option>
            <option value="two_dates">2 dates</option>
            <option value="short_term">Short-term (3–5 dates)</option>
            <option value="relationship">Relationship (6+ dates)</option>
          </select>
        </div>
        <div class="field">
          <label for="retroDays">About how long? (days)</label>
          <input id="retroDays" type="number" min="1" max="3650" value="7" required />
        </div>
      </div>
      <div class="grid-2">
        <div class="field">
          <label for="retroEndedCat">How did it end?</label>
          <select id="retroEndedCat">
            <option value="Ghosted / slow fade">Ghosted / slow fade</option>
            <option value="Hot-and-cold">Hot-and-cold</option>
            <option value="Wanted casual / different goals">Wanted casual / different goals</option>
            <option value="No spark / low chemistry">No spark / low chemistry</option>
            <option value="One-sided effort">One-sided effort</option>
            <option value="Red flags / boundary issue">Red flags / boundary issue</option>
            <option value="Timing / life circumstances">Timing / life circumstances</option>
            <option value="Still together / worked out">Still together / worked out</option>
            <option value="Other">Other</option>
          </select>
        </div>
        <div class="field">
          <label for="retroHealthy">Looking back, was it healthy?</label>
          <select id="retroHealthy">
            <option value="0">No — draining or misaligned</option>
            <option value="1">Yes — healthy &amp; respectful</option>
          </select>
        </div>
      </div>
      ${renderSliderField("retroCons", "How reliable were they?", 2.5, "Flaky", "Very reliable")}
      ${renderSliderField("retroSafe", "How emotionally safe did you feel?", 2.5, "Anxious / guarded", "Calm & safe")}
      ${renderSliderField("retroSpark", "How strong was the chemistry?", 3.5, "Low spark", "Intense spark")}
      <div class="field">
        <label for="retroReason">Short extra note (optional)</label>
        <input id="retroReason" type="text" placeholder="e.g. Great texting for a week, then faded after first coffee" />
      </div>
      <button type="submit" class="btn btn-primary" style="width:100%;">Save Past Experience</button>
    </form>
  `);

  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  bindDynamicSlider("retroCons", "Flaky", "Very reliable");
  bindDynamicSlider("retroSafe", "Anxious / guarded", "Calm & safe");
  bindDynamicSlider("retroSpark", "Low spark", "Intense spark");

  const stageDefaultDays = {
    talking_stage: 10,
    one_date: 7,
    two_dates: 14,
    short_term: 45,
    relationship: 180,
  };
  document.getElementById("retroStage").addEventListener("change", (e) => {
    const daysEl = document.getElementById("retroDays");
    const suggested = stageDefaultDays[e.target.value];
    if (daysEl && suggested) {
      daysEl.value = suggested;
    }
  });

  document.getElementById("pastExpForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const healthy = Number(document.getElementById("retroHealthy").value);
    const stage_reached = document.getElementById("retroStage").value;
    const ended_category = document.getElementById("retroEndedCat").value;
    const payload = {
      items: [
        {
          nickname: document.getElementById("retroName").value.trim(),
          met_context: "Past experience",
          stage_reached,
          ended_category,
          outcome_healthy: healthy,
          duration_days: Number(document.getElementById("retroDays").value),
          outcome_reason: document.getElementById("retroReason").value.trim(),
          mean_energy: healthy ? 4.2 : 2.3,
          mean_consistency: Number(document.getElementById("retroCons").value),
          mean_safety: Number(document.getElementById("retroSafe").value),
          mean_spark: Number(document.getElementById("retroSpark").value),
          values_alignment: healthy ? 4.0 : 2.4,
          reciprocity_score: healthy ? 4.2 : 2.2,
        },
      ],
    };
    try {
      await api("/api/onboarding/retrospective", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      closeModal();
      if (state.tab === "patterns") {
        await loadInsights();
      } else {
        await loadDashboard();
      }
      render();
      showToast("Past experience saved — your patterns updated!");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function openLogDateModal(person) {
  const sliders = [
    ["ldEnergy", "Fun & Post-Date Energy", 3.5, "Drained", "Energized"],
    ["ldConsistency", "Follow-Through & Reliability", 3.5, "Flaky", "Very reliable"],
    ["ldSafety", "Trust & Emotional Safety", 3.5, "Guarded / anxious", "Calm & safe"],
    ["ldSpark", "Chemistry & Spark", 3.5, "Low spark", "Strong spark"],
    ["ldReciprocity", "Mutual Effort & Interest", 3.5, "One-sided", "Mutual"],
    ["ldValues", "Shared Interests & Values", person.values_alignment_initial || 3.5, "Different pages", "Aligned"],
  ];

  openModal(`
    <div class="card-header">
      <div>
        <h2 class="card-title">30-Second Date Check-In · ${esc(person.nickname)}</h2>
        <p class="card-subtitle">Your note is private, encrypted, and scrubbed of personal details before scanning.</p>
      </div>
      <button type="button" class="btn btn-sm btn-ghost" id="closeModalBtn">✕</button>
    </div>
    <form id="logDateForm">
      ${sliders
        .map(([id, label, def, lo, hi]) => renderSliderField(id, label, def, lo, hi))
        .join("")}
      <div class="field">
        <label for="ldNote">Quick Note (Optional)</label>
        <textarea id="ldNote" placeholder="Anything stand out—good or bad? How did you feel on the way home?"></textarea>
      </div>
      <div id="ldPreviewBox" style="margin-bottom:10px;"></div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button type="button" class="btn" id="ldPreviewBtn">Check Flags First</button>
        <button type="submit" class="btn btn-primary" style="flex:1;">Save Private Check-In</button>
      </div>
    </form>
  `);

  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  sliders.forEach(([id, , , lo, hi]) => bindDynamicSlider(id, lo, hi));

  document.getElementById("ldPreviewBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/nlp/preview", {
        method: "POST",
        body: JSON.stringify({
          person_nickname: person.nickname,
          note: document.getElementById("ldNote").value,
        }),
      });
      document.getElementById("ldPreviewBox").innerHTML = renderPreviewBox(res.preview);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("logDateForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api(`/api/people/${person.id}/entries`, {
        method: "POST",
        body: JSON.stringify({
          energy_score: Number(document.getElementById("ldEnergy").value),
          consistency_score: Number(document.getElementById("ldConsistency").value),
          safety_score: Number(document.getElementById("ldSafety").value),
          spark_score: Number(document.getElementById("ldSpark").value),
          reciprocity_score: Number(document.getElementById("ldReciprocity").value),
          values_score: Number(document.getElementById("ldValues").value),
          note: document.getElementById("ldNote").value,
        }),
      });
      closeModal();
      state.selectedPerson = res.person;
      state.tab = "person";
      render();
      showToast("Check-in saved privately!");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function openOutcomeModal(person) {
  openModal(`
    <div class="card-header">
      <div>
        <h2 class="card-title">Mark Outcome · ${esc(person.nickname)}</h2>
        <p class="card-subtitle">Helps DateLens learn what actually works best for you.</p>
      </div>
      <button type="button" class="btn btn-sm btn-ghost" id="closeModalBtn">✕</button>
    </div>
    <form id="outcomeForm">
      <div class="field">
        <label for="outStatus">What happened?</label>
        <select id="outStatus">
          <option value="ended">It ended / moved on</option>
          <option value="committed">Became a committed relationship</option>
        </select>
      </div>
      <div class="field">
        <label for="outHealthy">Overall, was this healthy for you?</label>
        <select id="outHealthy">
          <option value="0">No — draining or not the right fit</option>
          <option value="1">Yes — healthy and supportive</option>
        </select>
      </div>
      <div class="field">
        <label for="outDays">Total time seeing each other (days)</label>
        <input id="outDays" type="number" min="1" max="3650" value="45" required />
      </div>
      <div class="field">
        <label for="outReason">Short note on why</label>
        <input id="outReason" type="text" placeholder="e.g. Ended — inconsistent follow-through" />
      </div>
      <button type="submit" class="btn btn-primary" style="width:100%;">Save Outcome</button>
    </form>
  `);
  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  document.getElementById("outcomeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api(`/api/people/${person.id}/outcome`, {
        method: "POST",
        body: JSON.stringify({
          outcome_status: document.getElementById("outStatus").value,
          outcome_healthy: Number(document.getElementById("outHealthy").value),
          outcome_duration_days: Number(document.getElementById("outDays").value),
          outcome_reason: document.getElementById("outReason").value.trim(),
        }),
      });
      closeModal();
      state.selectedPerson = res.person;
      state.modelWeights = res.model_weights;
      state.blindSpots = res.blind_spots;
      render();
      showToast("Outcome saved and your patterns updated.");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function render() {
  renderHeader();
  const main = document.getElementById("mainView");

  if (!state.user) {
    if (state.tab === "how-it-works") {
      main.innerHTML = renderHowItWorksView();
      wireHowItWorksEvents();
    } else {
      main.innerHTML = renderLanding();
      wireLandingEvents();
    }
    return;
  }

  if (state.tab === "person" && state.selectedPerson) {
    main.innerHTML = renderPersonDetail();
    wirePersonEvents();
  } else if (state.tab === "patterns") {
    main.innerHTML = renderPatternsView();
    wirePatternsEvents();
  } else if (state.tab === "how-it-works") {
    main.innerHTML = renderHowItWorksView();
    wireHowItWorksEvents();
  } else {
    main.innerHTML = renderConnectionsDashboard();
    wireDashboardEvents();
  }
}

async function init() {
  document.getElementById("brandHomeBtn")?.addEventListener("click", async () => {
    state.selectedPerson = null;
    state.tab = "connections";
    if (state.user) {
      await loadDashboard();
    }
    render();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      const modal = document.getElementById("modalRoot");
      if (!modal.classList.contains("hidden")) {
        closeModal();
      } else {
        setPrivacyBlur(!state.privacyBlur);
      }
    }
  });

  if (state.token) {
    try {
      await loadDashboard();
    } catch {
      state.token = "";
      state.user = null;
      localStorage.removeItem(TOKEN_KEY);
    }
  }
  render();
}

init();
