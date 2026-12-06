/** Pure SVG chart builders harmonized to the Pastel Rainbow editorial theme. */

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const TONE_COLOR = {
  potential_match: "#226B5C",
  healthy_short_horizon: "#275E88",
  proceed_with_caution: "#8A6518",
  situationship_risk: "#9C4E26",
  pass: "#993565",
  locked: "#646072",
};

export function renderQuadrantChart(healthProb, surv12m, quadrant) {
  const w = 360;
  const h = 240;
  const pad = { top: 20, right: 20, bottom: 36, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xSplit = pad.left + 0.45 * pw; // 45% 12-month survival split
  const ySplit = pad.top + (1 - 0.58) * ph; // 58% health split

  const px = pad.left + Math.max(0.02, Math.min(0.98, surv12m)) * pw;
  const py = pad.top + (1 - Math.max(0.02, Math.min(0.98, healthProb))) * ph;
  const dotColor = TONE_COLOR[quadrant] || "#5C428F";

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Health vs Sustainability Quadrant">
    <rect x="${pad.left}" y="${pad.top}" width="${xSplit - pad.left}" height="${ySplit - pad.top}" fill="#C6DEF1" opacity="0.52" />
    <rect x="${xSplit}" y="${pad.top}" width="${pad.left + pw - xSplit}" height="${ySplit - pad.top}" fill="#C9E4DE" opacity="0.62" />
    <rect x="${pad.left}" y="${ySplit}" width="${xSplit - pad.left}" height="${pad.top + ph - ySplit}" fill="#F2C6DE" opacity="0.52" />
    <rect x="${xSplit}" y="${ySplit}" width="${pad.left + pw - xSplit}" height="${pad.top + ph - ySplit}" fill="#F7D9C4" opacity="0.58" />

    <rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="rgba(39,37,47,0.18)" stroke-width="1" />
    <line x1="${xSplit}" y1="${pad.top}" x2="${xSplit}" y2="${pad.top + ph}" stroke="rgba(39,37,47,0.24)" stroke-dasharray="4 4" />
    <line x1="${pad.left}" y1="${ySplit}" x2="${pad.left + pw}" y2="${ySplit}" stroke="rgba(39,37,47,0.24)" stroke-dasharray="4 4" />

    <text x="${pad.left + 6}" y="${pad.top + 14}" font-size="9.5" fill="#275E88" font-weight="700">Healthy, Short Runway</text>
    <text x="${pad.left + pw - 6}" y="${pad.top + 14}" text-anchor="end" font-size="9.5" fill="#226B5C" font-weight="700">Potential Match</text>
    <text x="${pad.left + 6}" y="${pad.top + ph - 8}" font-size="9.5" fill="#993565" font-weight="700">Pass</text>
    <text x="${pad.left + pw - 6}" y="${pad.top + ph - 8}" text-anchor="end" font-size="9.5" fill="#9C4E26" font-weight="700">Situationship Risk</text>

    <line x1="${px}" y1="${pad.top + ph}" x2="${px}" y2="${py}" stroke="${dotColor}" stroke-width="1.2" stroke-dasharray="2 3" opacity="0.65" />
    <line x1="${pad.left}" y1="${py}" x2="${px}" y2="${py}" stroke="${dotColor}" stroke-width="1.2" stroke-dasharray="2 3" opacity="0.65" />
    <circle cx="${px}" cy="${py}" r="11" fill="${dotColor}" opacity="0.18" />
    <circle cx="${px}" cy="${py}" r="5.5" fill="${dotColor}" stroke="#FFFFFF" stroke-width="2" />

    <text x="${pad.left + pw / 2}" y="${h - 8}" text-anchor="middle" font-size="10.5" fill="#646072">1-Year Outlook (${Math.round(surv12m * 100)}%)</text>
    <text x="14" y="${pad.top + ph / 2}" text-anchor="middle" font-size="10.5" fill="#646072" transform="rotate(-90 14 ${pad.top + ph / 2})">Health &amp; Fit (${Math.round(healthProb * 100)}%)</text>
  </svg>`;
}

export function renderSurvivalCurve(curvePoints, medianDays, medianCapped) {
  if (!curvePoints || !curvePoints.length) return "<p class='muted'>No survival curve available.</p>";
  const w = 380;
  const h = 230;
  const pad = { top: 18, right: 20, bottom: 34, left: 42 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const pts = [{ days: 0, label: "Now", survival_prob: 1.0, ci_low: 1.0, ci_high: 1.0 }, ...curvePoints];
  const maxDay = 730;
  const sx = (d) => pad.left + (d / maxDay) * pw;
  const sy = (p) => pad.top + (1 - Math.max(0, Math.min(1, p))) * ph;

  const mainPath = pts.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.days).toFixed(1)},${sy(pt.survival_prob).toFixed(1)}`).join(" ");
  const upper = pts.map((pt) => `${sx(pt.days).toFixed(1)},${sy(pt.ci_high).toFixed(1)}`);
  const lower = [...pts].reverse().map((pt) => `${sx(pt.days).toFixed(1)},${sy(pt.ci_low).toFixed(1)}`);
  const areaPoly = `${upper.join(" ")} ${lower.join(" ")}`;
  const halfY = sy(0.5);

  const horizonDots = curvePoints
    .filter((pt) => [90, 180, 365, 730].includes(pt.days))
    .map((pt) => {
      const x = sx(pt.days);
      const y = sy(pt.survival_prob);
      const pct = Math.round(pt.survival_prob * 100);
      return `
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.2" fill="#275E88" stroke="#FFFFFF" stroke-width="1.8" />
        <text x="${x.toFixed(1)}" y="${Math.max(pad.top + 10, y - 9).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="#27252F" font-weight="600" font-family="ui-monospace, monospace">${pct}%</text>
      `;
    })
    .join("");

  const xTicks = [
    { d: 0, t: "0" },
    { d: 90, t: "3m" },
    { d: 180, t: "6m" },
    { d: 365, t: "1y" },
    { d: 540, t: "18m" },
    { d: 730, t: "2y" },
  ]
    .map(
      (tk) => `
      <line x1="${sx(tk.d).toFixed(1)}" y1="${pad.top}" x2="${sx(tk.d).toFixed(1)}" y2="${pad.top + ph}" stroke="rgba(39,37,47,0.08)" />
      <text x="${sx(tk.d).toFixed(1)}" y="${h - 12}" text-anchor="middle" font-size="10" fill="#646072">${tk.t}</text>
    `
    )
    .join("");

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0]
    .map(
      (v) => `
      <line x1="${pad.left}" y1="${sy(v).toFixed(1)}" x2="${pad.left + pw}" y2="${sy(v).toFixed(1)}" stroke="rgba(39,37,47,0.08)" />
      <text x="${pad.left - 6}" y="${(sy(v) + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#646072">${Math.round(v * 100)}%</text>
    `
    )
    .join("");

  const medLabel = medianCapped ? "24+ mo" : `${(medianDays / 30.4).toFixed(1)} mo`;

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Cox Survival Sustainability Curve">
    ${yTicks}
    ${xTicks}
    <line x1="${pad.left}" y1="${halfY.toFixed(1)}" x2="${pad.left + pw}" y2="${halfY.toFixed(1)}" stroke="#8A6518" stroke-dasharray="4 3" opacity="0.55" />
    <polygon points="${areaPoly}" fill="#C6DEF1" opacity="0.65" />
    <path d="${mainPath}" fill="none" stroke="#275E88" stroke-width="2.5" stroke-linejoin="round" />
    ${horizonDots}
    <text x="${pad.left + pw}" y="${pad.top + 11}" text-anchor="end" font-size="9.5" fill="#8A6518" font-weight="600">Typical timeline: ${esc(medLabel)} (shaded = range)</text>
  </svg>`;
}

export function renderAttributionChart(attributions) {
  if (!attributions || !attributions.length) {
    return "<p class='muted'>No feature attributions available.</p>";
  }
  const items = attributions.slice(0, 7);
  const w = 400;
  const rowH = 29;
  const padTop = 14;
  const h = padTop + items.length * rowH + 18;
  const labelW = 165;
  const barAreaW = 170;
  const centerX = labelW + barAreaW / 2;

  const maxAbs = Math.max(0.5, ...items.map((a) => Math.abs(a.total_shap)));

  const rows = items
    .map((a, idx) => {
      const y = padTop + idx * rowH;
      const gW = (a.global_shap / maxAbs) * (barAreaW / 2);
      const tW = (a.total_shap / maxAbs) * (barAreaW / 2);
      const barX = tW >= 0 ? centerX : centerX + tW;
      const barWidth = Math.max(3, Math.abs(tW));
      const fill = a.total_shap >= 0 ? "#C9E4DE" : "#F2C6DE";
      const stroke = a.total_shap >= 0 ? "#226B5C" : "#993565";
      const valText = `${a.total_shap >= 0 ? "Helping" : "Hurting"} (${a.total_shap >= 0 ? "+" : ""}${a.total_shap.toFixed(1)})`;
      const shortLabel = a.label.length > 24 ? a.label.slice(0, 22) + "…" : a.label;

      return `
        <text x="${labelW - 8}" y="${y + 16}" text-anchor="end" font-size="10.2" fill="#27252F" font-weight="500">${esc(shortLabel)}</text>
        <rect x="${barX.toFixed(1)}" y="${y + 6}" width="${barWidth.toFixed(1)}" height="12" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1" />
        <line x1="${(centerX + gW).toFixed(1)}" y1="${y + 4}" x2="${(centerX + gW).toFixed(1)}" y2="${y + 20}" stroke="#27252F" stroke-width="1.3" opacity="0.6" />
        <text x="${labelW + barAreaW + 6}" y="${y + 16}" font-size="9.2" fill="#646072" font-family="ui-monospace, monospace">${esc(valText)}</text>
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="What is helping vs hurting">
    <line x1="${centerX}" y1="${padTop}" x2="${centerX}" y2="${h - 16}" stroke="rgba(39,37,47,0.22)" />
    ${rows}
    <text x="${centerX}" y="${h - 3}" text-anchor="middle" font-size="9" fill="#8A8698">Right = helping your fit · Left = hurting your fit</text>
  </svg>`;
}

export function renderPulseTrendChart(entries) {
  if (!entries || !entries.length) return "<p class='muted'>Log dates to view trajectory.</p>";
  const w = 380;
  const h = 190;
  const pad = { top: 24, right: 16, bottom: 30, left: 32 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const sorted = [...entries].sort((a, b) => a.date_number - b.date_number);
  const n = sorted.length;
  const sx = (i) => (n === 1 ? pad.left + pw / 2 : pad.left + (i / (n - 1)) * pw);
  const sy = (val) => pad.top + (1 - (Math.max(1, Math.min(5, val)) - 1) / 4) * ph;

  const series = [
    { key: "safety_score", label: "Safety", color: "#226B5C", fill: "#C9E4DE" },
    { key: "consistency_score", label: "Reliability", color: "#275E88", fill: "#C6DEF1" },
    { key: "energy_score", label: "Fun & Energy", color: "#5C428F", fill: "#DBCDF0" },
    { key: "spark_score", label: "Spark", color: "#9C4E26", fill: "#F7D9C4" },
  ];

  const grid = [1, 2, 3, 4, 5]
    .map(
      (v) => `
      <line x1="${pad.left}" y1="${sy(v).toFixed(1)}" x2="${pad.left + pw}" y2="${sy(v).toFixed(1)}" stroke="rgba(39,37,47,0.08)" />
      <text x="${pad.left - 6}" y="${(sy(v) + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#646072">${v}</text>
    `
    )
    .join("");

  const xLabels = sorted
    .map((e, i) => `<text x="${sx(i).toFixed(1)}" y="${h - 8}" text-anchor="middle" font-size="9.5" fill="#646072">D${e.date_number}</text>`)
    .join("");

  const lines = series
    .map((s) => {
      const path = sorted
        .map((e, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(e[s.key]).toFixed(1)}`)
        .join(" ");
      const dots = sorted
        .map((e, i) => `<circle cx="${sx(i).toFixed(1)}" cy="${sy(e[s.key]).toFixed(1)}" r="3.6" fill="${s.fill}" stroke="${s.color}" stroke-width="1.6" />`)
        .join("");
      return `${n > 1 ? `<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2" />` : ""}${dots}`;
    })
    .join("");

  const legend = series
    .map((s, idx) => {
      const lx = pad.left + idx * 84;
      return `<rect x="${lx}" y="6" width="9" height="9" rx="3" fill="${s.fill}" stroke="${s.color}" stroke-width="1.2" /><text x="${lx + 13}" y="13.5" font-size="9.5" fill="#646072">${s.label}</text>`;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Pulse Trajectory Across Dates">
    ${legend}
    ${grid}
    ${xLabels}
    ${lines}
  </svg>`;
}

export function renderLiftChart(liftRows) {
  if (!liftRows || !liftRows.length) return "";
  const w = 380;
  const h = 195;
  const pad = { top: 20, right: 20, bottom: 32, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const aucs = liftRows.map((r) => r.roc_auc);
  const minY = Math.max(0.5, Math.min(...aucs) - 0.015);
  const maxY = Math.min(1.0, Math.max(...aucs) + 0.015);

  const sx = (i) => pad.left + (i / Math.max(1, liftRows.length - 1)) * pw;
  const sy = (v) => pad.top + (1 - (v - minY) / Math.max(0.01, maxY - minY)) * ph;

  const path = liftRows
    .map((r, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(r.roc_auc).toFixed(1)}`)
    .join(" ");

  const dots = liftRows
    .map((r, i) => {
      const x = sx(i);
      const y = sy(r.roc_auc);
      return `
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.8" fill="#DBCDF0" stroke="#5C428F" stroke-width="1.8" />
        <text x="${x.toFixed(1)}" y="${(y - 9).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="#5C428F" font-weight="600" font-family="ui-monospace, monospace">${r.roc_auc.toFixed(3)}</text>
        <text x="${x.toFixed(1)}" y="${h - 10}" text-anchor="middle" font-size="9.5" fill="#646072">N=${r.n_histories}</text>
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Personalization Lift Curve">
    <rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="#FAF8F4" stroke="rgba(39,37,47,0.12)" />
    <path d="${path}" fill="none" stroke="#5C428F" stroke-width="2.5" />
    ${dots}
    <text x="${pad.left - 6}" y="${pad.top + 8}" text-anchor="end" font-size="9" fill="#646072">${maxY.toFixed(2)}</text>
    <text x="${pad.left - 6}" y="${pad.top + ph}" text-anchor="end" font-size="9" fill="#646072">${minY.toFixed(2)}</text>
    <text x="${pad.left + pw / 2}" y="${h - 1}" text-anchor="middle" font-size="9" fill="#8A8698">Logged User Histories (ROC-AUC on Held-Out Connections)</text>
  </svg>`;
}

export function renderPersonalizationRing(strengthPct) {
  const clamped = Math.max(0, Math.min(100, Math.round(Number(strengthPct) || 0)));
  const size = 126;
  const cx = size / 2;
  const cy = size / 2;
  const r = 48;
  const circ = 2 * Math.PI * r;
  const dash = (clamped / 100) * circ;

  return `
  <svg viewBox="0 0 ${size} ${size}" style="width:126px; height:126px; flex-shrink:0;" role="img" aria-label="Personalization ${clamped}%">
    <defs>
      <linearGradient id="dlRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#DBCDF0" />
        <stop offset="50%" stop-color="#C6DEF1" />
        <stop offset="100%" stop-color="#C9E4DE" />
      </linearGradient>
    </defs>
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#EFECE6" stroke-width="12" />
    <circle
      cx="${cx}"
      cy="${cy}"
      r="${r}"
      fill="none"
      stroke="url(#dlRingGrad)"
      stroke-width="12"
      stroke-linecap="round"
      stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}"
      transform="rotate(-90 ${cx} ${cy})"
    />
    <circle cx="${cx}" cy="${cy}" r="${r - 6}" fill="none" stroke="rgba(92,66,143,0.12)" stroke-width="1" />
    <text x="${cx}" y="${cy + 3}" text-anchor="middle" font-size="22" font-weight="700" fill="#27252F" font-family="ui-monospace, monospace">${clamped}%</text>
    <text x="${cx}" y="${cy + 19}" text-anchor="middle" font-size="9" fill="#646072">Personalized</text>
  </svg>`;
}

export function renderHealthyVsDrainingChart(rows) {
  if (!rows || !rows.length || rows.every((r) => r.healthy_avg === null && r.draining_avg === null)) {
    return `<p class="muted" style="margin:0; font-size:0.86rem;">Add a few past experiences (healthy or draining) to unlock your side-by-side comparison.</p>`;
  }

  const w = 390;
  const rowH = 44;
  const padTop = 26;
  const labelW = 122;
  const barMaxW = 218;
  const h = padTop + rows.length * rowH + 14;

  const scale = (v) => Math.max(4, (Math.max(0, Math.min(5, v)) / 5) * barMaxW);

  const legend = `
    <rect x="${labelW}" y="6" width="10" height="10" rx="3" fill="#C9E4DE" stroke="#226B5C" stroke-width="1" />
    <text x="${labelW + 14}" y="14" font-size="9.5" fill="#226B5C" font-weight="600">Healthy</text>
    <rect x="${labelW + 76}" y="6" width="10" height="10" rx="3" fill="#F2C6DE" stroke="#993565" stroke-width="1" />
    <text x="${labelW + 90}" y="14" font-size="9.5" fill="#993565" font-weight="600">Draining / Ended</text>
  `;

  const body = rows
    .map((r, i) => {
      const y = padTop + i * rowH;
      const hBar =
        r.healthy_avg !== null
          ? `<rect x="${labelW}" y="${y + 4}" width="${scale(r.healthy_avg).toFixed(1)}" height="12" rx="4" fill="#C9E4DE" stroke="#226B5C" stroke-width="1" />
             <text x="${(labelW + scale(r.healthy_avg) + 6).toFixed(1)}" y="${y + 13.5}" font-size="9.5" fill="#226B5C" font-weight="600" font-family="ui-monospace, monospace">${r.healthy_avg.toFixed(1)}</text>`
          : `<text x="${labelW}" y="${y + 13.5}" font-size="8.8" fill="#8A8698">No healthy logs yet</text>`;

      const dBar =
        r.draining_avg !== null
          ? `<rect x="${labelW}" y="${y + 20}" width="${scale(r.draining_avg).toFixed(1)}" height="12" rx="4" fill="#F2C6DE" stroke="#993565" stroke-width="1" />
             <text x="${(labelW + scale(r.draining_avg) + 6).toFixed(1)}" y="${y + 29.5}" font-size="9.5" fill="#993565" font-weight="600" font-family="ui-monospace, monospace">${r.draining_avg.toFixed(1)}</text>`
          : `<text x="${labelW}" y="${y + 29.5}" font-size="8.8" fill="#8A8698">No draining logs yet</text>`;

      return `
        <text x="${labelW - 10}" y="${y + 21}" text-anchor="end" font-size="10.2" fill="#27252F" font-weight="600">${esc(r.label)}</text>
        <line x1="${labelW}" y1="${y + 2}" x2="${labelW}" y2="${y + 34}" stroke="rgba(39,37,47,0.14)" />
        ${hBar}
        ${dBar}
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Healthy vs Draining Trait Averages">
    ${legend}
    ${body}
  </svg>`;
}

export function renderStageBreakdownChart(stages) {
  if (!stages || !stages.length || stages.every((s) => s.count === 0)) {
    return `<p class="muted" style="margin:0; font-size:0.86rem;">Log past experiences to see where connections usually stop.</p>`;
  }

  const palette = [
    { fill: "#FAEDCB", stroke: "#8A6518" },
    { fill: "#F7D9C4", stroke: "#9C4E26" },
    { fill: "#C6DEF1", stroke: "#275E88" },
    { fill: "#C9E4DE", stroke: "#226B5C" },
  ];

  const w = 380;
  const rowH = 34;
  const padTop = 8;
  const labelW = 128;
  const barMaxW = 200;
  const h = padTop + stages.length * rowH + 8;
  const maxCnt = Math.max(1, ...stages.map((s) => s.count));

  const rows = stages
    .map((s, idx) => {
      const y = padTop + idx * rowH;
      const bw = s.count > 0 ? Math.max(10, (s.count / maxCnt) * barMaxW) : 3;
      const c = palette[idx % palette.length];
      return `
        <text x="${labelW - 10}" y="${y + 18}" text-anchor="end" font-size="10.2" fill="#27252F" font-weight="500">${esc(s.label)}</text>
        <rect x="${labelW}" y="${y + 6}" width="${barMaxW}" height="16" rx="5" fill="#FAF8F4" stroke="rgba(39,37,47,0.06)" />
        ${s.count > 0 ? `<rect x="${labelW}" y="${y + 6}" width="${bw.toFixed(1)}" height="16" rx="5" fill="${c.fill}" stroke="${c.stroke}" stroke-width="1" />` : ""}
        <text x="${labelW + barMaxW + 8}" y="${y + 18}" font-size="10" fill="#646072" font-weight="600" font-family="ui-monospace, monospace">${s.count}</text>
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Where Past Experiences Ended">
    ${rows}
  </svg>`;
}

export function renderPersonalPrioritiesChart(priorities) {
  if (!priorities || !priorities.length) {
    return `<p class="muted" style="margin:0; font-size:0.86rem;">As you add more past experiences or override flags, your strongest personal priorities will appear here.</p>`;
  }

  const w = 390;
  const rowH = 34;
  const padTop = 8;
  const labelW = 158;
  const barMaxW = 152;
  const h = padTop + priorities.length * rowH + 10;
  const maxAbs = Math.max(0.05, ...priorities.map((p) => p.abs_weight));

  const rows = priorities
    .map((p, idx) => {
      const y = padTop + idx * rowH;
      const bw = Math.max(12, (p.abs_weight / maxAbs) * barMaxW);
      const isPos = p.weight_delta >= 0;
      const fill = isPos ? "#DBCDF0" : "#F7D9C4";
      const stroke = isPos ? "#5C428F" : "#9C4E26";
      const tag = isPos ? "Big green cue" : "Dealbreaker";
      const shortLbl = p.label.length > 22 ? p.label.slice(0, 20) + "…" : p.label;

      return `
        <text x="${labelW - 8}" y="${y + 18}" text-anchor="end" font-size="10" fill="#27252F" font-weight="500">${esc(shortLbl)}</text>
        <rect x="${labelW}" y="${y + 6}" width="${bw.toFixed(1)}" height="15" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="1" />
        <text x="${(labelW + bw + 6).toFixed(1)}" y="${y + 17.5}" font-size="9" fill="${stroke}" font-weight="600">${tag}</text>
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Personal Dating Priorities">
    ${rows}
  </svg>`;
}

export function renderCommonFlagsChart(flags) {
  if (!flags || !flags.length) {
    return `<p class="muted" style="margin:0; font-size:0.86rem;">Write a short note on a date or past experience to see your recurring green &amp; red flags here.</p>`;
  }

  const w = 400;
  const rowH = 34;
  const padTop = 26;
  const labelW = 172;
  const barMaxW = 176;
  const h = padTop + flags.length * rowH + 8;
  const maxCnt = Math.max(1, ...flags.map((f) => f.count));
  const hasSafety = flags.some((f) => f.tier === "safety_alert");

  const legend = `
    <rect x="${labelW}" y="6" width="10" height="10" rx="3" fill="#C9E4DE" stroke="#226B5C" stroke-width="1" />
    <text x="${labelW + 14}" y="14" font-size="9.5" fill="#226B5C" font-weight="600">Green Flag</text>
    <rect x="${labelW + 84}" y="6" width="10" height="10" rx="3" fill="#F7D9C4" stroke="#9C4E26" stroke-width="1" />
    <text x="${labelW + 98}" y="14" font-size="9.5" fill="#9C4E26" font-weight="600">Red Flag</text>
    ${
      hasSafety
        ? `<rect x="${labelW + 158}" y="6" width="10" height="10" rx="3" fill="#F2C6DE" stroke="#993565" stroke-width="1" />
           <text x="${labelW + 172}" y="14" font-size="9.5" fill="#993565" font-weight="600">Safety</text>`
        : ""
    }
  `;

  const rows = flags
    .map((f, idx) => {
      const y = padTop + idx * rowH;
      const bw = Math.max(14, (f.count / maxCnt) * barMaxW);
      const style =
        f.tier === "green"
          ? { fill: "#C9E4DE", stroke: "#226B5C" }
          : f.tier === "safety_alert"
            ? { fill: "#F2C6DE", stroke: "#993565" }
            : { fill: "#F7D9C4", stroke: "#9C4E26" };
      const shortLbl = f.label.length > 25 ? f.label.slice(0, 23) + "…" : f.label;
      const tip = `${f.label} — spotted ${f.count} time(s) across ${f.people_count} ${f.people_count === 1 ? "person" : "people"}`;

      return `
        <g>
          <title>${esc(tip)}</title>
          <text x="${labelW - 10}" y="${y + 18}" text-anchor="end" font-size="10" fill="#27252F" font-weight="500">${esc(shortLbl)}</text>
          <rect x="${labelW}" y="${y + 6}" width="${barMaxW}" height="16" rx="5" fill="#FAF8F4" stroke="rgba(39,37,47,0.06)" />
          <rect x="${labelW}" y="${y + 6}" width="${bw.toFixed(1)}" height="16" rx="5" fill="${style.fill}" stroke="${style.stroke}" stroke-width="1" />
          <text x="${labelW + barMaxW + 8}" y="${y + 18}" font-size="10" fill="${style.stroke}" font-weight="600" font-family="ui-monospace, monospace">${f.count}×</text>
        </g>
      `;
    })
    .join("");

  return `
  <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Most Common Green and Red Flags">
    ${legend}
    ${rows}
  </svg>`;
}
