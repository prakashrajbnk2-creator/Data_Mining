const state = {
  schema: null,
  insights: null,
  metrics: null,
  scenario: {},
  pinnedScenario: null,
  activePresetId: null,
  selectedFactor: null,
};

const GROUP_ORDER = [
  "When & Where",
  "Road & Weather",
  "Crash Dynamics",
  "Driver & Vehicle",
  "Additional Context",
];

function formatHourLabel(hour) {
  const h = Number(hour);
  const period = h >= 12 ? "PM" : "AM";
  const displayHour = h % 12 === 0 ? 12 : h % 12;
  let windowName = "Daytime";
  if (h <= 5) windowName = "Late Night";
  else if (h <= 9) windowName = "Morning Rush";
  else if (h <= 15) windowName = "Daytime";
  else if (h <= 19) windowName = "Evening Rush";
  else windowName = "Night";
  return `${displayHour}:00 ${period} · ${windowName}`;
}

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Request failed (${res.status}): ${text}`);
  }
  return res.json();
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function renderHero() {
  const summary = state.insights.summary;
  const best = state.metrics.best_metrics;
  document.getElementById("modelStatusText").textContent =
    `Model Ready · ${state.metrics.selected_model}`;

  const stats = [
    { value: summary.total_records.toLocaleString(), label: "Accident Records Mined" },
    { value: `${summary.baseline_severe_or_fatal_pct}%`, label: "Baseline Serious/Fatal Rate" },
    { value: `${(best.roc_auc_ovr * 100).toFixed(1)}%`, label: "Model Macro ROC-AUC" },
    { value: "0 MB", label: "Dataset Saved on Laptop" },
  ];
  document.getElementById("heroStats").innerHTML = stats
    .map(
      (s) => `
      <div class="hero-stat">
        <strong>${s.value}</strong>
        <span>${s.label}</span>
      </div>`
    )
    .join("");
}

function renderPresets() {
  const container = document.getElementById("presetGrid");
  container.innerHTML = state.schema.presets
    .map(
      (p) => `
      <button type="button" class="preset-btn ${state.activePresetId === p.id ? "active" : ""}" data-preset-id="${p.id}">
        <strong>${p.name}</strong>
        <span>${p.subtitle}</span>
      </button>`
    )
    .join("");

  container.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = state.schema.presets.find((p) => p.id === btn.dataset.presetId);
      if (!preset) return;
      state.activePresetId = preset.id;
      state.scenario = { ...preset.values };
      syncFormFromState();
      renderPresets();
      runPrediction();
    });
  });
}

function createFieldElement(field) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";

  const label = document.createElement("label");
  label.setAttribute("for", `field-${field.name}`);
  label.textContent = field.label;

  if (field.name === "Hour") {
    const pill = document.createElement("span");
    pill.className = "hour-pill";
    pill.id = "hourDisplayPill";
    pill.textContent = formatHourLabel(state.scenario.Hour ?? field.default);
    label.appendChild(pill);
  }
  wrapper.appendChild(label);

  let control;
  if (field.type === "numeric") {
    control = document.createElement("input");
    control.type = field.name === "Hour" ? "range" : "number";
    control.min = field.min;
    control.max = field.max;
    control.step = 1;
    control.value = state.scenario[field.name] ?? field.default;
  } else {
    control = document.createElement("select");
    field.options.forEach((opt) => {
      const optionEl = document.createElement("option");
      optionEl.value = opt;
      optionEl.textContent = opt;
      control.appendChild(optionEl);
    });
    control.value = state.scenario[field.name] ?? field.default;
  }

  control.id = `field-${field.name}`;
  control.name = field.name;

  const eventName = field.name === "Hour" ? "input" : "change";
  control.addEventListener(eventName, (e) => {
    const raw = e.target.value;
    state.scenario[field.name] = field.type === "numeric" ? Number(raw) : raw;
    state.activePresetId = null;
    if (field.name === "Hour") {
      document.getElementById("hourDisplayPill").textContent = formatHourLabel(raw);
    }
    renderPresets();
    runPrediction();
  });

  wrapper.appendChild(control);

  if (field.description) {
    const hint = document.createElement("span");
    hint.className = "field-hint";
    hint.textContent = field.description;
    wrapper.appendChild(hint);
  }

  return wrapper;
}

function renderScenarioForm() {
  const primaryContainer = document.getElementById("primaryGroupsContainer");
  const secondaryContainer = document.getElementById("secondaryGroupsContainer");
  primaryContainer.innerHTML = "";
  secondaryContainer.innerHTML = "";

  const editableFeatures = state.schema.features.filter(
    (f) => f.name !== "Time_of_day" && f.name !== "Is_weekend"
  );

  GROUP_ORDER.forEach((groupName) => {
    const primaryFields = editableFeatures.filter(
      (f) => f.group === groupName && f.primary
    );
    if (primaryFields.length > 0) {
      const card = document.createElement("div");
      card.className = "card";
      const heading = document.createElement("h3");
      heading.className = "group-card-title";
      heading.textContent = groupName;
      card.appendChild(heading);

      const grid = document.createElement("div");
      grid.className = "fields-grid";
      primaryFields.forEach((f) => grid.appendChild(createFieldElement(f)));
      card.appendChild(grid);
      primaryContainer.appendChild(card);
    }
  });

  const secondaryFields = editableFeatures.filter((f) => !f.primary);
  secondaryFields.forEach((f) => secondaryContainer.appendChild(createFieldElement(f)));
}

function syncFormFromState() {
  state.schema.features.forEach((f) => {
    const el = document.getElementById(`field-${f.name}`);
    if (!el) return;
    const val = state.scenario[f.name] ?? f.default;
    el.value = val;
    if (f.name === "Hour") {
      const pill = document.getElementById("hourDisplayPill");
      if (pill) pill.textContent = formatHourLabel(val);
    }
  });
}

let predictTimer = null;
function runPrediction() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(async () => {
    const data = await fetchJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario: state.scenario }),
    });
    renderPredictionResult(data);
  }, 60);
}

function renderPredictionResult(data) {
  document.getElementById("predictedLabel").textContent = data.predicted_severity;
  const badge = document.getElementById("riskBadge");
  badge.textContent = data.risk_assessment.tier;
  badge.className = `risk-badge ${data.risk_assessment.badge}`;
  document.getElementById("riskSummary").textContent = data.risk_assessment.summary;

  const severePct = data.severe_or_fatal_risk_pct;
  const baselinePct = data.baseline_severe_pct;
  document.getElementById("severeRiskValue").textContent = `${severePct.toFixed(1)}%`;

  const fill = document.getElementById("severeGaugeFill");
  fill.style.width = `${Math.min(100, severePct)}%`;
  const colorMap = {
    low: "#12805c",
    moderate: "#d97706",
    elevated: "#c94e0c",
    high: "#be1e2d",
  };
  fill.style.background = colorMap[data.risk_assessment.badge] || "#1f5eff";

  document.getElementById("baselineMarker").style.left = `${Math.min(98, baselinePct)}%`;
  const ratio = baselinePct > 0 ? (severePct / baselinePct).toFixed(2) : "1.00";
  document.getElementById("baselineComparisonText").textContent =
    `Historical baseline is ${baselinePct}% (this scenario is ${ratio}x baseline).`;

  const probMeta = [
    { key: "Slight Injury", cls: "prob-slight" },
    { key: "Serious Injury", cls: "prob-serious" },
    { key: "Fatal Injury", cls: "prob-fatal" },
  ];
  document.getElementById("probList").innerHTML = probMeta
    .map((item) => {
      const pct = data.probabilities_pct[item.key] ?? 0;
      return `
        <div>
          <div class="prob-row-head">
            <span>${item.key}</span>
            <span>${pct.toFixed(1)}%</span>
          </div>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill ${item.cls}" style="width: ${Math.min(100, pct)}%"></div>
          </div>
        </div>`;
    })
    .join("");

  const driversEl = document.getElementById("driversList");
  if (!data.top_drivers || data.top_drivers.length === 0) {
    driversEl.innerHTML = `<div class="driver-item">All conditions match the typical crash baseline. Change factors like lighting, collision type, or vehicles involved to see risk shifts.</div>`;
  } else {
    driversEl.innerHTML = data.top_drivers
      .map(
        (d) => `
        <div class="driver-item ${d.direction}">
          <strong>${d.delta_severe_pct > 0 ? "+" : ""}${d.delta_severe_pct.toFixed(1)}%</strong> · ${d.message}
        </div>`
      )
      .join("");
  }
}

function setupComparisonControls() {
  const pinBtn = document.getElementById("pinScenarioBtn");
  const compareBtn = document.getElementById("runCompareBtn");
  const box = document.getElementById("compareResultBox");

  pinBtn.addEventListener("click", () => {
    state.pinnedScenario = { ...state.scenario };
    compareBtn.disabled = false;
    pinBtn.textContent = "Scenario A Pinned";
    box.classList.remove("hidden");
    box.innerHTML = `<strong>Scenario A pinned.</strong> Now change any factors on the left and click <em>Compare Current vs Pinned</em>.`;
  });

  compareBtn.addEventListener("click", async () => {
    if (!state.pinnedScenario) return;
    const res = await fetchJSON("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_a: state.pinnedScenario,
        scenario_b: state.scenario,
      }),
    });
    const delta = res.risk_change_pct;
    const sign = delta > 0 ? "+" : "";
    const changesText =
      res.changed_fields.length > 0
        ? res.changed_fields
            .map((c) => `<li>${c.label}: <em>${c.scenario_a}</em> &rarr; <strong>${c.scenario_b}</strong></li>`)
            .join("")
        : "<li>No differences between pinned Scenario A and current settings.</li>";
    box.classList.remove("hidden");
    box.innerHTML = `
      <div><strong>Scenario A:</strong> ${res.scenario_a.predicted_severity} (${res.scenario_a.severe_or_fatal_risk_pct}% serious/fatal)</div>
      <div><strong>Current Scenario B:</strong> ${res.scenario_b.predicted_severity} (${res.scenario_b.severe_or_fatal_risk_pct}% serious/fatal)</div>
      <div style="margin-top:6px;"><strong>Net Risk Shift:</strong> ${sign}${delta.toFixed(2)} percentage points</div>
      <ul style="margin:6px 0 0; padding-left:18px;">${changesText}</ul>
    `;
  });
}

function renderInsightsTab() {
  document.getElementById("keyFindingsList").innerHTML = state.insights.key_findings
    .map((line) => `<li>${line}</li>`)
    .join("");

  const rankings = state.insights.factor_rankings;
  if (!state.selectedFactor && rankings.length > 0) {
    state.selectedFactor = rankings[0].feature;
  }

  const rankingsEl = document.getElementById("factorRankingsList");
  rankingsEl.innerHTML = rankings
    .map(
      (f) => `
      <button type="button" class="ranking-item ${state.selectedFactor === f.feature ? "active" : ""}" data-feature="${f.feature}">
        <div class="ranking-top">
          <span>${f.label}</span>
          <span>${f.association_score} / 100</span>
        </div>
        <div class="mini-bar-track">
          <div class="mini-bar-fill" style="width: ${Math.min(100, f.association_score)}%"></div>
        </div>
        <div class="muted small" style="margin-top:4px;">
          Cramér's V: ${f.cramers_v} · Mutual Info: ${f.mutual_info} · Model Imp: ${f.model_importance}
        </div>
      </button>`
    )
    .join("");

  rankingsEl.querySelectorAll(".ranking-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedFactor = btn.dataset.feature;
      renderInsightsTab();
    });
  });

  renderSelectedFactorBreakdown();

  const combosEl = document.getElementById("highRiskCombosGrid");
  combosEl.innerHTML = state.insights.high_risk_combinations
    .map(
      (c) => `
      <div class="combo-card">
        <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:6px;">
          <strong>${c.factor_a} + ${c.factor_b}</strong>
          <span class="lift-pill lift-high">${c.risk_lift}x baseline</span>
        </div>
        <div><strong>${c.value_a}</strong> &amp; <strong>${c.value_b}</strong></div>
        <div class="muted small" style="margin-top:4px;">
          ${c.severe_or_fatal_pct}% serious/fatal across ${c.records} recorded crashes
        </div>
      </div>`
    )
    .join("");
}

function renderSelectedFactorBreakdown() {
  const factorInfo = state.insights.factor_rankings.find(
    (f) => f.feature === state.selectedFactor
  );
  const rows = state.insights.factor_breakdowns[state.selectedFactor] || [];
  document.getElementById("selectedFactorTitle").textContent = factorInfo
    ? `${factorInfo.label} — Severity Breakdown`
    : "Factor Risk Breakdown";

  if (rows.length === 0) {
    document.getElementById("factorBreakdownTable").innerHTML =
      `<p class="muted">No categories met the minimum sample count threshold.</p>`;
    return;
  }

  document.getElementById("factorBreakdownTable").innerHTML = `
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>Crashes</th>
            <th>Serious/Fatal %</th>
            <th>Fatal %</th>
            <th>Risk Lift</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const liftCls =
                r.risk_lift >= 1.3 ? "lift-high" : r.risk_lift >= 1.0 ? "lift-mid" : "lift-low";
              return `
                <tr>
                  <td><strong>${r.value}</strong></td>
                  <td>${r.count.toLocaleString()} (${r.share_pct}%)</td>
                  <td>${r.severe_or_fatal_pct}%</td>
                  <td>${r.fatal_pct}%</td>
                  <td><span class="lift-pill ${liftCls}">${r.risk_lift}x</span></td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;
}

function renderPerformanceTab() {
  const comp = state.metrics.model_comparison;
  document.getElementById("modelComparisonTable").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Accuracy</th>
          <th>Balanced Accuracy</th>
          <th>Macro F1</th>
          <th>Weighted F1</th>
          <th>ROC-AUC (OvR)</th>
        </tr>
      </thead>
      <tbody>
        ${comp
          .map((m) => {
            const selected = m.model === state.metrics.selected_model;
            return `
              <tr>
                <td><strong>${m.model}</strong> ${selected ? '<span class="lift-pill lift-low">Selected</span>' : ""}</td>
                <td>${(m.accuracy * 100).toFixed(2)}%</td>
                <td>${(m.balanced_accuracy * 100).toFixed(2)}%</td>
                <td><strong>${m.macro_f1.toFixed(4)}</strong></td>
                <td>${m.weighted_f1.toFixed(4)}</td>
                <td>${m.roc_auc_ovr.toFixed(4)}</td>
              </tr>`;
          })
          .join("")}
      </tbody>
    </table>`;

  const best = state.metrics.best_metrics;
  document.getElementById("selectedModelSummary").textContent =
    `${state.metrics.selected_model} · Trained on ${state.metrics.train_records.toLocaleString()} records, evaluated on ${state.metrics.test_records.toLocaleString()} unseen records.`;

  document.getElementById("perClassTable").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Severity Class</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1-Score</th>
          <th>Support</th>
        </tr>
      </thead>
      <tbody>
        ${Object.entries(best.per_class)
          .map(
            ([cls, s]) => `
            <tr>
              <td><strong>${cls}</strong></td>
              <td>${(s.precision * 100).toFixed(1)}%</td>
              <td>${(s.recall * 100).toFixed(1)}%</td>
              <td>${s.f1.toFixed(3)}</td>
              <td>${s.support}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  const cm = best.confusion_matrix;
  document.getElementById("confusionMatrixTable").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Actual \\ Predicted</th>
          ${cm.labels.map((l) => `<th>${l}</th>`).join("")}
        </tr>
      </thead>
      <tbody>
        ${cm.matrix
          .map(
            (row, idx) => `
            <tr>
              <td><strong>${cm.labels[idx]}</strong></td>
              ${row.map((val) => `<td>${val}</td>`).join("")}
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  document.getElementById("runSampleChecksBtn").addEventListener("click", async () => {
    const res = await fetchJSON("/api/sample-checks");
    const grid = document.getElementById("sampleChecksGrid");
    grid.innerHTML = res.cases
      .map(
        (c) => `
        <div class="sample-card">
          <div class="sample-card-head">
            <strong>${c.title}</strong>
            <span class="match-tag ${c.correct ? "ok" : "miss"}">${c.correct ? "Exact Match" : "Close / Imbalanced"}</span>
          </div>
          <div class="small">
            <div>Actual outcome: <strong>${c.actual_severity}</strong></div>
            <div>Model predicted: <strong>${c.predicted_severity}</strong> (${c.severe_or_fatal_risk_pct}% serious/fatal risk)</div>
          </div>
          <button type="button" class="btn btn-secondary load-case-btn" data-case-id="${c.id}" style="margin-top:10px;">
            Inspect in Scenario Studio
          </button>
        </div>`
      )
      .join("");

    grid.querySelectorAll(".load-case-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const found = res.cases.find((x) => x.id === btn.dataset.caseId);
        if (!found) return;
        state.scenario = { ...found.values };
        state.activePresetId = null;
        syncFormFromState();
        renderPresets();
        runPrediction();
        document.querySelector('.tab[data-tab="studio"]').click();
      });
    });
  });
}

async function init() {
  setupTabs();
  const [schema, insights, metrics] = await Promise.all([
    fetchJSON("/api/schema"),
    fetchJSON("/api/insights"),
    fetchJSON("/api/metrics"),
  ]);
  state.schema = schema;
  state.insights = insights;
  state.metrics = metrics;

  const firstPreset = schema.presets[0];
  state.activePresetId = firstPreset ? firstPreset.id : null;
  state.scenario = firstPreset ? { ...firstPreset.values } : { ...schema.defaults };

  document.getElementById("resetDefaultBtn").addEventListener("click", () => {
    state.activePresetId = null;
    state.scenario = { ...state.schema.defaults };
    syncFormFromState();
    renderPresets();
    runPrediction();
  });

  renderHero();
  renderPresets();
  renderScenarioForm();
  setupComparisonControls();
  renderInsightsTab();
  renderPerformanceTab();
  runPrediction();
}

init().catch((err) => {
  console.error(err);
  document.getElementById("modelStatusText").textContent = "Model connection error";
});
