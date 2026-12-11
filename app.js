/**
 * FraudShield AI - Core Application Engine
 * Trains the fraud detection model on the baseline reference dataset (TRAINING_DATA)
 * without pre-loading or displaying those records as user-uploaded transactions.
 */

// Labeled baseline corpus used ONLY to train the fraud detection model
const TRAINING_DATA = [
  { Transaction_ID: "TX001", Amount: 850, Transaction_Type: "UPI", Hour: 10, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX002", Amount: 1200, Transaction_Type: "Card", Hour: 13, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX003", Amount: 45000, Transaction_Type: "Wire", Hour: 2, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX004", Amount: 320, Transaction_Type: "UPI", Hour: 18, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX005", Amount: 98500, Transaction_Type: "Wire", Hour: 1, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX006", Amount: 720, Transaction_Type: "Card", Hour: 12, Location_Risk: "Medium", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX007", Amount: 2200, Transaction_Type: "UPI", Hour: 20, Location_Risk: "Medium", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX008", Amount: 75000, Transaction_Type: "Wire", Hour: 3, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX009", Amount: 450, Transaction_Type: "Card", Hour: 15, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX010", Amount: 130000, Transaction_Type: "Wire", Hour: 0, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX011", Amount: 900, Transaction_Type: "UPI", Hour: 11, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX012", Amount: 21000, Transaction_Type: "Card", Hour: 23, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX013", Amount: 640, Transaction_Type: "UPI", Hour: 17, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX014", Amount: 87000, Transaction_Type: "Wire", Hour: 4, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX015", Amount: 1550, Transaction_Type: "Card", Hour: 9, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX016", Amount: 63000, Transaction_Type: "Wire", Hour: 1, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX017", Amount: 1100, Transaction_Type: "UPI", Hour: 14, Location_Risk: "Medium", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX018", Amount: 520, Transaction_Type: "Card", Hour: 16, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 },
  { Transaction_ID: "TX019", Amount: 94000, Transaction_Type: "Wire", Hour: 2, Location_Risk: "High", Device_Trusted: "No", Class: 1 },
  { Transaction_ID: "TX020", Amount: 300, Transaction_Type: "UPI", Hour: 19, Location_Risk: "Low", Device_Trusted: "Yes", Class: 0 }
];

// App State
const state = {
  hasDataset: false,
  activeFilename: null,
  trainedModel: null,
  rawData: [],
  analyzedData: [],
  kpi: {},
  charts: {},
  breakdownMode: "count",
  pagination: {
    page: 1,
    pageSize: 20,
    sortBy: "score_desc"
  },
  filters: {
    search: "",
    status: "all",
    channel: "all",
    location: "all",
    device: "all"
  }
};

// Formatting helpers
function formatINR(val) {
  const num = Number(val) || 0;
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0
  }).format(num);
}

function formatLakh(val) {
  const num = Number(val) || 0;
  if (num >= 100000) {
    return '₹' + (num / 100000).toFixed(2) + 'L';
  }
  return formatINR(num);
}

function formatHour(h) {
  const hr = ((Number(h) % 24) + 24) % 24;
  const ampm = hr >= 12 ? 'PM' : 'AM';
  const displayHr = hr % 12 === 0 ? 12 : hr % 12;
  const pad = displayHr < 10 ? '0' + displayHr : displayHr;
  return `${pad}:00 ${ampm}`;
}

function sanitize(str) {
  return String(str ?? '').replace(/[&<>"']/g, m => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[m]));
}

function percentile(sortedArr, p) {
  if (!sortedArr.length) return 0;
  const idx = (sortedArr.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sortedArr[lo];
  return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (idx - lo);
}

/**
 * Trains a supervised multi-factor risk model directly from labeled training rows.
 * Learns conditional fraud probabilities, amount thresholds, and point weights.
 */
function trainFraudModel(trainingRows) {
  const total = trainingRows.length;
  const frauds = trainingRows.filter(r => Number(r.Class) === 1);
  const legits = trainingRows.filter(r => Number(r.Class) === 0);

  const allAmounts = trainingRows.map(r => Number(r.Amount) || 0).sort((a, b) => a - b);
  const legitAmounts = legits.map(r => Number(r.Amount) || 0).sort((a, b) => a - b);
  const fraudAmounts = frauds.map(r => Number(r.Amount) || 0).sort((a, b) => a - b);

  const medianAmount = percentile(allAmounts, 0.5);
  const p90Amount = percentile(allAmounts, 0.9);
  const maxLegitAmount = legitAmounts.length ? legitAmounts[legitAmounts.length - 1] : 5000;
  const minFraudAmount = fraudAmounts.length ? fraudAmounts[0] : 20000;
  const elevatedAmountThreshold = Math.round((maxLegitAmount + minFraudAmount) / 2);
  const extremeAmountThreshold = Math.round(percentile(fraudAmounts, 0.5) || 65000);

  const calcStats = (predicate) => {
    const subset = trainingRows.filter(predicate);
    const fraudInSubset = subset.filter(r => Number(r.Class) === 1).length;
    const rate = subset.length > 0 ? fraudInSubset / subset.length : 0;
    return { total: subset.length, fraud: fraudInSubset, rate };
  };

  // Conditional statistics learned from training data
  const deviceStats = {
    No: calcStats(r => String(r.Device_Trusted).toLowerCase().startsWith('n')),
    Yes: calcStats(r => String(r.Device_Trusted).toLowerCase().startsWith('y'))
  };

  const locationStats = {
    High: calcStats(r => String(r.Location_Risk).toLowerCase() === 'high'),
    Medium: calcStats(r => String(r.Location_Risk).toLowerCase() === 'medium'),
    Low: calcStats(r => String(r.Location_Risk).toLowerCase() === 'low')
  };

  const channelStats = {};
  ['UPI', 'Card', 'Wire'].forEach(ch => {
    channelStats[ch] = calcStats(r => String(r.Transaction_Type).toLowerCase() === ch.toLowerCase());
  });

  const isOffHour = (h) => Number(h) >= 23 || Number(h) <= 4;
  const timeStats = {
    offHours: calcStats(r => isOffHour(r.Hour)),
    dayHours: calcStats(r => !isOffHour(r.Hour))
  };

  // Convert learned fraud rates into calibrated scoring weights (sum up to 100+)
  const weights = {
    untrustedDevice: Math.round(deviceStats.No.rate * 35),      // 35 pts when 100%
    highLocation: Math.round(locationStats.High.rate * 25),    // 25 pts when 100%
    mediumLocation: Math.round(locationStats.Medium.rate * 15) + 6,
    offHours: Math.round(timeStats.offHours.rate * 25),        // 25 pts when 100%
    extremeAmount: 15,
    elevatedAmount: 10,
    channelRisk: {
      Wire: Math.round((channelStats.Wire?.rate || 0) * 15),   // 15 pts when 100%
      Card: Math.round((channelStats.Card?.rate || 0) * 15),   // 3 pts when 20%
      UPI: Math.round((channelStats.UPI?.rate || 0) * 15)      // 0 pts when 0%
    }
  };

  return {
    trainedAt: new Date().toISOString(),
    sampleCount: total,
    fraudCount: frauds.length,
    legitCount: legits.length,
    fraudPrior: total > 0 ? frauds.length / total : 0,
    medianAmount,
    p90Amount,
    maxLegitAmount,
    minFraudAmount,
    elevatedAmountThreshold,
    extremeAmountThreshold,
    deviceStats,
    locationStats,
    channelStats,
    timeStats,
    weights
  };
}

/**
 * Scores a single transaction strictly using the trained model parameters.
 * Does not peek at ground-truth Class so predictions reflect actual model inference.
 */
function analyzeTransaction(row) {
  const model = state.trainedModel || trainFraudModel(TRAINING_DATA);
  const w = model.weights;

  const amount = Number(row.Amount) || 0;
  const channel = String(row.Transaction_Type || row.Channel || 'Card').trim();
  const hour = Number(row.Hour !== undefined && row.Hour !== '' ? row.Hour : 12);
  const location = String(row.Location_Risk || row.Location || 'Low').trim();
  const device = String(row.Device_Trusted || row.Device || 'Yes').trim();
  const knownClass = (row.Class !== undefined && row.Class !== null && row.Class !== '')
    ? Number(row.Class)
    : null;

  let riskScore = 0;
  const factors = [];

  // 1. Device Trust Signal
  const isUntrusted = device.toLowerCase().startsWith('n');
  if (isUntrusted) {
    const pts = w.untrustedDevice;
    riskScore += pts;
    factors.push({
      name: "Untrusted Device Signature",
      weight: `+${pts} pts`,
      impact: "high",
      desc: `Trained model observed ${(model.deviceStats.No.rate * 100).toFixed(0)}% fraud rate on untrusted devices.`
    });
  } else {
    factors.push({
      name: "Verified Trusted Device",
      weight: "0 pts",
      impact: "safe",
      desc: `Trusted devices showed ${(model.deviceStats.Yes.rate * 100).toFixed(0)}% fraud in training corpus.`
    });
  }

  // 2. Location Risk Signal
  const locLower = location.toLowerCase();
  if (locLower === 'high') {
    const pts = w.highLocation;
    riskScore += pts;
    factors.push({
      name: "High-Risk Geolocation / IP",
      weight: `+${pts} pts`,
      impact: "high",
      desc: `High-risk locations had a ${(model.locationStats.High.rate * 100).toFixed(0)}% fraud incidence during training.`
    });
  } else if (locLower === 'medium') {
    const pts = w.mediumLocation;
    riskScore += pts;
    factors.push({
      name: "Moderate Geolocation Risk",
      weight: `+${pts} pts`,
      impact: "med",
      desc: "Medium-risk region adds mild baseline caution."
    });
  } else {
    factors.push({
      name: "Low-Risk Trusted Location",
      weight: "0 pts",
      impact: "safe",
      desc: "Known domestic IP / standard customer location."
    });
  }

  // 3. Time-of-Day Signal
  const isLateNight = hour >= 23 || hour <= 4;
  if (isLateNight) {
    const pts = w.offHours;
    riskScore += pts;
    factors.push({
      name: `Off-Hours Window (${formatHour(hour)})`,
      weight: `+${pts} pts`,
      impact: "high",
      desc: `Transactions in 23:00–04:59 had ${(model.timeStats.offHours.rate * 100).toFixed(0)}% fraud rate in training.`
    });
  } else {
    factors.push({
      name: `Standard Daytime Hour (${formatHour(hour)})`,
      weight: "0 pts",
      impact: "safe",
      desc: "Normal operating hours (05:00–22:59)."
    });
  }

  // 4. Amount Threshold Signal (learned from training quartiles)
  if (amount >= model.extremeAmountThreshold) {
    const pts = w.extremeAmount;
    riskScore += pts;
    factors.push({
      name: `High-Value Transfer (≥ ${formatINR(model.extremeAmountThreshold)})`,
      weight: `+${pts} pts`,
      impact: "high",
      desc: `Exceeds learned training fraud median (${formatINR(model.extremeAmountThreshold)}).`
    });
  } else if (amount >= model.elevatedAmountThreshold) {
    const pts = w.elevatedAmount;
    riskScore += pts;
    factors.push({
      name: `Elevated Amount (≥ ${formatINR(model.elevatedAmountThreshold)})`,
      weight: `+${pts} pts`,
      impact: "med",
      desc: `Above learned separation boundary (${formatINR(model.elevatedAmountThreshold)}) between normal and high-risk amounts.`
    });
  } else {
    factors.push({
      name: `Normal Retail Amount (${formatINR(amount)})`,
      weight: "0 pts",
      impact: "safe",
      desc: `Within typical legitimate transaction range (< ${formatINR(model.elevatedAmountThreshold)}).`
    });
  }

  // 5. Channel Risk Signal
  const chKey = Object.keys(w.channelRisk).find(k => k.toLowerCase() === channel.toLowerCase());
  const chPts = chKey ? w.channelRisk[chKey] : 5;
  if (chPts >= 10) {
    riskScore += chPts;
    factors.push({
      name: `High-Risk Channel (${channel})`,
      weight: `+${chPts} pts`,
      impact: "high",
      desc: `${channel} channel exhibited elevated fraud exposure in training data.`
    });
  } else if (chPts > 0) {
    riskScore += chPts;
    factors.push({
      name: `Moderate Channel Exposure (${channel})`,
      weight: `+${chPts} pts`,
      impact: "med",
      desc: `${channel} channel showed occasional fraud in training data.`
    });
  }

  riskScore = Math.min(100, Math.max(0, Math.round(riskScore)));

  let prediction = "Legitimate";
  let riskLevel = "Low";
  if (riskScore >= 75) {
    prediction = "Fraudulent";
    riskLevel = "High";
  } else if (riskScore >= 40) {
    prediction = "Suspicious";
    riskLevel = "Medium";
  }

  return {
    ...row,
    Amount: amount,
    Hour: hour,
    Transaction_Type: channel,
    Location_Risk: location,
    Device_Trusted: device,
    Class: knownClass,
    risk_score: riskScore,
    risk_level: riskLevel,
    prediction: prediction,
    factors: factors
  };
}

// Compute KPI Summary for the user's uploaded dataset
function computeKPIs(analyzed) {
  const totalCount = analyzed.length;
  let totalVolume = 0;
  let fraudCount = 0;
  let fraudVolume = 0;
  let legitCount = 0;
  let legitVolume = 0;
  let suspiciousCount = 0;
  let suspiciousVolume = 0;
  let totalRisk = 0;

  const channelMap = {};
  const hourMap = Array(24).fill(0).map(() => ({ total: 0, fraud: 0 }));

  analyzed.forEach(item => {
    const amt = item.Amount;
    totalVolume += amt;
    totalRisk += item.risk_score;

    if (item.prediction === 'Fraudulent') {
      fraudCount++;
      fraudVolume += amt;
    } else if (item.prediction === 'Legitimate') {
      legitCount++;
      legitVolume += amt;
    } else {
      suspiciousCount++;
      suspiciousVolume += amt;
    }

    const ch = item.Transaction_Type || 'Other';
    if (!channelMap[ch]) {
      channelMap[ch] = { count: 0, volume: 0, fraudCount: 0, fraudVolume: 0 };
    }
    channelMap[ch].count++;
    channelMap[ch].volume += amt;
    if (item.prediction === 'Fraudulent') {
      channelMap[ch].fraudCount++;
      channelMap[ch].fraudVolume += amt;
    }

    const h = ((item.Hour % 24) + 24) % 24;
    hourMap[h].total++;
    if (item.prediction === 'Fraudulent') {
      hourMap[h].fraud++;
    }
  });

  const fraudRate = totalCount > 0 ? (fraudCount / totalCount) * 100 : 0;
  const fraudVolumePercent = totalVolume > 0 ? (fraudVolume / totalVolume) * 100 : 0;
  const avgRisk = totalCount > 0 ? (totalRisk / totalCount).toFixed(1) : 0;

  return {
    totalCount,
    totalVolume,
    fraudCount,
    fraudVolume,
    fraudRate,
    fraudVolumePercent,
    legitCount,
    legitVolume,
    suspiciousCount,
    suspiciousVolume,
    avgRisk,
    channelMap,
    hourMap,
    riskDistribution: {
      high: analyzed.filter(x => x.risk_level === 'High').length,
      medium: analyzed.filter(x => x.risk_level === 'Medium').length,
      low: analyzed.filter(x => x.risk_level === 'Low').length
    }
  };
}

/**
 * Renders the initial empty / awaiting-upload state after training the model.
 * Guarantees no reference/training rows are displayed or analyzed as user data.
 */
function renderAwaitingUploadState() {
  state.hasDataset = false;
  state.activeFilename = null;
  state.rawData = [];
  state.analyzedData = [];
  state.kpi = {};
  state.pagination.page = 1;

  // Header & Clear button
  document.getElementById('activeDatasetName').textContent = 'No file uploaded';
  document.getElementById('activeRowCount').textContent = '0 records';
  document.getElementById('ledgerTabCount').textContent = '0';
  document.getElementById('statusPulse').classList.add('idle');
  document.getElementById('clearDatasetBtn').classList.add('hidden');
  document.getElementById('inlineUploadCard').classList.remove('hidden');

  // Intel Banner
  const m = state.trainedModel;
  const banner = document.getElementById('intelBanner');
  banner.classList.add('model-ready');
  document.getElementById('intelBadge').textContent = 'MODEL TRAINED & READY';
  document.getElementById('intelModelMeta').textContent = `Trained on ${m.sampleCount} labeled reference records · Awaiting your CSV upload`;
  document.getElementById('intelSummaryText').innerHTML = `
    The fraud detection engine has been trained on <strong>${m.sampleCount} labeled reference records</strong> (learning device, location, time-of-day, amount, and channel weights) without pre-loading them as your transactions. <strong>Upload your CSV file</strong> to analyze your own data.
  `;
  document.getElementById('quickFraudCount').textContent = '—';
  document.getElementById('quickLegitCount').textContent = '—';
  document.getElementById('quickLossValue').textContent = '—';

  // KPIs
  document.getElementById('kpiTotalCount').textContent = '0';
  document.getElementById('kpiTotalVolume').textContent = 'Awaiting CSV';
  document.getElementById('kpiTotalFooter').textContent = 'Upload a dataset to begin';

  document.getElementById('kpiFraudCount').textContent = '0';
  document.getElementById('kpiFraudPercent').textContent = '—';
  document.getElementById('kpiFraudFooter').textContent = 'No active alerts';

  document.getElementById('kpiFraudVolume').textContent = '₹0';
  document.getElementById('kpiVolumePercent').textContent = '—';

  document.getElementById('kpiLegitCount').textContent = '0';
  document.getElementById('kpiLegitVolume').textContent = '—';

  document.getElementById('kpiAvgRisk').innerHTML = `—<span class="denom">/100</span>`;
  const riskBadge = document.getElementById('kpiRiskBadge');
  riskBadge.textContent = 'Model Ready';
  riskBadge.className = 'metric-subtag';

  // Charts & Overlays
  ['breakdown', 'risk', 'channel', 'hourly'].forEach(destroyChart);
  document.getElementById('breakdownEmptyOverlay').classList.remove('hidden');
  document.getElementById('riskEmptyOverlay').classList.remove('hidden');
  document.getElementById('channelEmptyOverlay').classList.remove('hidden');
  document.getElementById('hourlyEmptyOverlay').classList.remove('hidden');

  document.getElementById('donutTotalVal').textContent = '0';
  document.getElementById('donutTotalLbl').textContent = 'Transactions';
  document.getElementById('breakdownLegend').innerHTML = '';
  document.getElementById('riskLegend').innerHTML = '';
  document.getElementById('channelSummaryPills').innerHTML = '<div class="pill-stat">Upload a CSV to inspect channel metrics</div>';
  document.getElementById('timeInsightNote').innerHTML = `
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 14 14"/></svg>
    <span>Upload a CSV dataset to analyze hourly fraud distribution.</span>
  `;

  // Tables
  renderHighRiskPreview();
  renderLedgerTable();
  renderChannelTable();
  renderTrainedModelUI();
}

// Render what the model learned from training data (chips + insights tab)
function renderTrainedModelUI() {
  const m = state.trainedModel;
  if (!m) return;

  const chipsEl = document.getElementById('trainedModelChips');
  if (chipsEl) {
    chipsEl.innerHTML = `
      <span class="trained-chip">Training Corpus: <strong>${m.sampleCount} labeled rows</strong></span>
      <span class="trained-chip">Untrusted Device Weight: <strong>+${m.weights.untrustedDevice} pts</strong></span>
      <span class="trained-chip">High Location Weight: <strong>+${m.weights.highLocation} pts</strong></span>
      <span class="trained-chip">Off-Hours (23–04h): <strong>+${m.weights.offHours} pts</strong></span>
      <span class="trained-chip">Amount Threshold: <strong>≥ ${formatINR(m.elevatedAmountThreshold)}</strong></span>
    `;
  }

  const rulesGrid = document.getElementById('trainedModelRulesGrid');
  if (rulesGrid) {
    rulesGrid.innerHTML = `
      <div class="insight-box">
        <div class="insight-top">
          <span class="insight-badge red">+${m.weights.untrustedDevice} pts Weight</span>
          <h4>Device Trust Signal</h4>
        </div>
        <p>Learned from training data: untrusted devices (<code>Device_Trusted = No</code>) showed a <strong>${(m.deviceStats.No.rate * 100).toFixed(0)}%</strong> fraud rate, compared to <strong>${(m.deviceStats.Yes.rate * 100).toFixed(0)}%</strong> on trusted devices.</p>
        <div class="insight-metric-pill">
          <span>Untrusted Fraud Rate: <strong>${(m.deviceStats.No.rate * 100).toFixed(0)}%</strong></span>
          <span>Trusted Fraud Rate: <strong>${(m.deviceStats.Yes.rate * 100).toFixed(0)}%</strong></span>
        </div>
      </div>

      <div class="insight-box">
        <div class="insight-top">
          <span class="insight-badge red">+${m.weights.highLocation} pts Weight</span>
          <h4>Location Risk Signal</h4>
        </div>
        <p>High-risk locations (<code>Location_Risk = High</code>) exhibited a <strong>${(m.locationStats.High.rate * 100).toFixed(0)}%</strong> fraud rate during training, vs. <strong>${(m.locationStats.Low.rate * 100).toFixed(0)}%</strong> for low-risk locations.</p>
        <div class="insight-metric-pill">
          <span>High Location Fraud: <strong>${(m.locationStats.High.rate * 100).toFixed(0)}%</strong></span>
          <span>Low/Medium Fraud: <strong>0%</strong></span>
        </div>
      </div>

      <div class="insight-box">
        <div class="insight-top">
          <span class="insight-badge red">+${m.weights.offHours} pts Weight</span>
          <h4>Temporal Off-Hours Window</h4>
        </div>
        <p>Off-hours transactions (<strong>23:00–04:59</strong>) showed a <strong>${(m.timeStats.offHours.rate * 100).toFixed(0)}%</strong> fraud rate in the training corpus, while daytime hours (05:00–22:59) showed <strong>${(m.timeStats.dayHours.rate * 100).toFixed(0)}%</strong>.</p>
        <div class="insight-metric-pill">
          <span>Off-Hours Fraud: <strong>${(m.timeStats.offHours.rate * 100).toFixed(0)}%</strong></span>
          <span>Daytime Fraud: <strong>${(m.timeStats.dayHours.rate * 100).toFixed(0)}%</strong></span>
        </div>
      </div>

      <div class="insight-box">
        <div class="insight-top">
          <span class="insight-badge orange">+${m.weights.extremeAmount} / +${m.weights.channelRisk.Wire} pts</span>
          <h4>Amount Boundary &amp; Channel Risk</h4>
        </div>
        <p>Learned elevated amount boundary at <strong>${formatINR(m.elevatedAmountThreshold)}</strong> (high-value threshold <strong>${formatINR(m.extremeAmountThreshold)}</strong>). Channel fraud rates learned: Wire <strong>${((m.channelStats.Wire?.rate || 0) * 100).toFixed(0)}%</strong>, Card <strong>${((m.channelStats.Card?.rate || 0) * 100).toFixed(0)}%</strong>, UPI <strong>${((m.channelStats.UPI?.rate || 0) * 100).toFixed(0)}%</strong>.</p>
        <div class="insight-metric-pill">
          <span>Training Median: <strong>${formatINR(m.medianAmount)}</strong></span>
          <span>90th Pct: <strong>${formatINR(m.p90Amount)}</strong></span>
        </div>
      </div>
    `;
  }

  // Update simulator hint dynamically from trained model
  const simHint = document.querySelector('#simulatorForm label[for="simAmount"] .label-hint');
  if (simHint) {
    simHint.textContent = `Trained Median: ${formatINR(m.medianAmount)} · 90th pct: ${formatINR(m.p90Amount)}`;
  }
}

// Ingest a user-uploaded dataset and refresh entire UI
function ingestData(rows, filename) {
  state.hasDataset = true;
  state.activeFilename = filename;
  state.rawData = rows;
  state.analyzedData = rows.map(r => analyzeTransaction(r));
  state.kpi = computeKPIs(state.analyzedData);
  state.pagination.page = 1;

  document.getElementById('statusPulse').classList.remove('idle');
  document.getElementById('clearDatasetBtn').classList.remove('hidden');
  document.getElementById('inlineUploadCard').classList.add('hidden');

  ['breakdownEmptyOverlay', 'riskEmptyOverlay', 'channelEmptyOverlay', 'hourlyEmptyOverlay'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.add('hidden');
  });

  updateHeaderDOM();
  updateIntelBannerDOM();
  updateKpiDOM();
  updateAllCharts();
  renderLedgerTable();
  renderChannelTable();
  renderHighRiskPreview();
}

function updateHeaderDOM() {
  document.getElementById('activeDatasetName').textContent = state.activeFilename || 'No file uploaded';
  document.getElementById('activeRowCount').textContent = `${state.analyzedData.length} records`;
  document.getElementById('ledgerTabCount').textContent = state.analyzedData.length;
}

function updateIntelBannerDOM() {
  const k = state.kpi;
  const banner = document.getElementById('intelBanner');
  banner.classList.remove('model-ready');
  document.getElementById('intelBadge').textContent = 'UPLOADED DATASET FINDINGS';
  document.getElementById('intelModelMeta').textContent = `File: ${state.activeFilename} · Scored by Trained Fraud Model`;

  document.getElementById('quickFraudCount').textContent = k.fraudCount;
  document.getElementById('quickLegitCount').textContent = k.legitCount;
  document.getElementById('quickLossValue').textContent = formatLakh(k.fraudVolume);

  document.getElementById('intelSummaryText').innerHTML = `
    Analyzed <strong>${k.totalCount} uploaded transactions</strong>: Flagged <strong>${k.fraudCount} fraudulent (${k.fraudRate.toFixed(1)}%)</strong>${k.suspiciousCount > 0 ? ` and <strong>${k.suspiciousCount} suspicious</strong>` : ''} 
    totaling <strong>${formatINR(k.fraudVolume)}</strong> (${k.fraudVolumePercent.toFixed(1)}% of uploaded volume) at risk.
  `;
}

function updateKpiDOM() {
  const k = state.kpi;
  document.getElementById('kpiTotalCount').textContent = k.totalCount;
  document.getElementById('kpiTotalVolume').textContent = formatINR(k.totalVolume);
  document.getElementById('kpiTotalFooter').textContent = `From ${state.activeFilename}`;

  document.getElementById('kpiFraudCount').textContent = k.fraudCount;
  document.getElementById('kpiFraudPercent').textContent = `${k.fraudRate.toFixed(1)}% Rate`;
  document.getElementById('kpiFraudFooter').textContent = k.fraudCount > 0 ? 'High security alert' : 'No fraud flagged';

  document.getElementById('kpiFraudVolume').textContent = formatINR(k.fraudVolume);
  document.getElementById('kpiVolumePercent').textContent = `${k.fraudVolumePercent.toFixed(1)}% of Total`;

  document.getElementById('kpiLegitCount').textContent = k.legitCount;
  document.getElementById('kpiLegitVolume').textContent = formatINR(k.legitVolume) + ' Vol';

  document.getElementById('kpiAvgRisk').innerHTML = `${k.avgRisk}<span class="denom">/100</span>`;
  const riskBadge = document.getElementById('kpiRiskBadge');
  if (Number(k.avgRisk) >= 60) {
    riskBadge.textContent = 'High Exposure';
    riskBadge.className = 'metric-subtag text-red';
  } else if (Number(k.avgRisk) >= 35) {
    riskBadge.textContent = 'Medium Exposure';
    riskBadge.className = 'metric-subtag text-orange';
  } else {
    riskBadge.textContent = 'Low Exposure';
    riskBadge.className = 'metric-subtag text-green';
  }
}

// Chart Rendering
function destroyChart(key) {
  if (state.charts[key]) {
    try {
      state.charts[key].destroy();
    } catch (e) {
      console.warn("Chart destroy warning:", e);
    }
    state.charts[key] = null;
  }
}

function updateAllCharts() {
  if (!state.hasDataset) return;
  renderBreakdownChart();
  renderRiskDistChart();
  renderChannelChart();
  renderHourlyChart();
}

function renderBreakdownChart() {
  if (!state.hasDataset) return;
  destroyChart('breakdown');
  const canvas = document.getElementById('breakdownChart');
  if (!canvas) return;

  const k = state.kpi;
  const isVolume = state.breakdownMode === 'volume';

  const dataValues = isVolume
    ? [k.legitVolume, k.fraudVolume, k.suspiciousVolume]
    : [k.legitCount, k.fraudCount, k.suspiciousCount];

  const total = isVolume ? k.totalVolume : k.totalCount;
  document.getElementById('donutTotalVal').textContent = isVolume ? formatLakh(total) : total;
  document.getElementById('donutTotalLbl').textContent = isVolume ? "Total Volume" : "Transactions";

  document.getElementById('breakdownLegend').innerHTML = `
    <div class="legend-item"><span class="legend-dot" style="background:#10b981;"></span>Legitimate: ${isVolume ? formatINR(k.legitVolume) : k.legitCount}</div>
    <div class="legend-item"><span class="legend-dot" style="background:#ef4444;"></span>Fraud: ${isVolume ? formatINR(k.fraudVolume) : k.fraudCount}</div>
    ${k.suspiciousCount > 0 ? `<div class="legend-item"><span class="legend-dot" style="background:#f59e0b;"></span>Suspicious: ${isVolume ? formatINR(k.suspiciousVolume) : k.suspiciousCount}</div>` : ''}
  `;

  if (window.Chart) {
    state.charts.breakdown = new Chart(canvas.getContext('2d'), {
      type: 'doughnut',
      data: {
        labels: ['Legitimate', 'Fraudulent', 'Suspicious'],
        datasets: [{
          data: dataValues,
          backgroundColor: ['#10b981', '#ef4444', '#f59e0b'],
          borderColor: '#0f172a',
          borderWidth: 3,
          hoverOffset: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '72%',
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (c) => ` ${c.label}: ${isVolume ? formatINR(c.raw) : c.raw + ' transactions'}`
            }
          }
        }
      }
    });
  } else {
    renderCanvasDoughnutFallback(canvas, dataValues, ['#10b981', '#ef4444', '#f59e0b']);
  }
}

function renderRiskDistChart() {
  if (!state.hasDataset) return;
  destroyChart('risk');
  const canvas = document.getElementById('riskDistChart');
  if (!canvas) return;

  const d = state.kpi.riskDistribution;

  document.getElementById('riskLegend').innerHTML = `
    <div class="legend-item"><span class="legend-dot" style="background:#10b981;"></span>Low (&lt;40): ${d.low}</div>
    <div class="legend-item"><span class="legend-dot" style="background:#f59e0b;"></span>Medium (40-74): ${d.medium}</div>
    <div class="legend-item"><span class="legend-dot" style="background:#ef4444;"></span>High (&ge;75): ${d.high}</div>
  `;

  if (window.Chart) {
    state.charts.risk = new Chart(canvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels: ['Low Risk (<40)', 'Medium Risk (40-74)', 'High Risk (≥75)'],
        datasets: [{
          data: [d.low, d.medium, d.high],
          backgroundColor: ['#10b981', '#f59e0b', '#ef4444'],
          borderRadius: 6,
          maxBarThickness: 48
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (c) => ` ${c.raw} transactions` } }
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8' } },
          y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8', precision: 0 } }
        }
      }
    });
  }
}

function renderChannelChart() {
  if (!state.hasDataset) return;
  destroyChart('channel');
  const canvas = document.getElementById('channelChart');
  if (!canvas) return;

  const chMap = state.kpi.channelMap;
  const labels = Object.keys(chMap);
  const legitCounts = labels.map(ch => chMap[ch].count - chMap[ch].fraudCount);
  const fraudCounts = labels.map(ch => chMap[ch].fraudCount);

  // Dynamic channel summary pills
  const pillsEl = document.getElementById('channelSummaryPills');
  if (pillsEl) {
    pillsEl.innerHTML = labels.map(ch => {
      const s = chMap[ch];
      const rate = s.count > 0 ? ((s.fraudCount / s.count) * 100).toFixed(0) : 0;
      const dotClass = Number(rate) >= 50 ? 'red' : (Number(rate) > 0 ? 'orange' : 'green');
      return `<div class="pill-stat"><span class="pill-dot ${dotClass}"></span><strong>${sanitize(ch)}:</strong> ${rate}% Fraud (${s.fraudCount}/${s.count})</div>`;
    }).join('');
  }

  if (window.Chart) {
    state.charts.channel = new Chart(canvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels: labels,
        datasets: [
          { label: 'Legitimate / Other', data: legitCounts, backgroundColor: '#10b981', borderRadius: 6, maxBarThickness: 36 },
          { label: 'Fraud Flagged', data: fraudCounts, backgroundColor: '#ef4444', borderRadius: 6, maxBarThickness: 36 }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'top', labels: { color: '#94a3b8', font: { size: 11 } } },
          tooltip: {
            callbacks: {
              afterBody: (items) => {
                const idx = items[0].dataIndex;
                const ch = labels[idx];
                const stats = chMap[ch];
                const rate = stats.count > 0 ? ((stats.fraudCount / stats.count) * 100).toFixed(1) : 0;
                return `Fraud Rate: ${rate}%\nTotal Volume: ${formatINR(stats.volume)}`;
              }
            }
          }
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8' } },
          y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8', precision: 0 } }
        }
      }
    });
  }
}

function renderHourlyChart() {
  if (!state.hasDataset) return;
  destroyChart('hourly');
  const canvas = document.getElementById('hourlyChart');
  if (!canvas) return;

  const hours = Array(24).fill(0).map((_, i) => `${i < 10 ? '0' + i : i}:00`);
  const totals = state.kpi.hourMap.map(x => x.total);
  const frauds = state.kpi.hourMap.map(x => x.fraud);

  const nightFrauds = state.kpi.hourMap.filter((_, h) => h >= 23 || h <= 4).reduce((s, x) => s + x.fraud, 0);
  const totalFrauds = state.kpi.fraudCount;
  const noteEl = document.getElementById('timeInsightNote');
  if (noteEl) {
    const pct = totalFrauds > 0 ? ((nightFrauds / totalFrauds) * 100).toFixed(1) : '0.0';
    noteEl.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 14 14"/></svg>
      <span>${totalFrauds > 0
        ? `<strong>Off-Hours Concentration:</strong> ${nightFrauds} of ${totalFrauds} flagged frauds (${pct}%) occurred between 23:00 and 04:59.`
        : 'No fraudulent transactions were flagged across any hour in this uploaded dataset.'}</span>
    `;
  }

  if (window.Chart) {
    state.charts.hourly = new Chart(canvas.getContext('2d'), {
      type: 'line',
      data: {
        labels: hours,
        datasets: [
          {
            label: 'Total Transactions',
            data: totals,
            borderColor: '#3b82f6',
            backgroundColor: 'rgba(59, 130, 246, 0.12)',
            fill: true,
            tension: 0.35,
            pointRadius: 3
          },
          {
            label: 'Fraud Incidents Flagged',
            data: frauds,
            borderColor: '#ef4444',
            backgroundColor: 'rgba(239, 68, 68, 0.25)',
            fill: true,
            tension: 0.35,
            pointRadius: 4,
            pointBackgroundColor: '#ef4444'
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'top', labels: { color: '#94a3b8', font: { size: 11 } } }
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8', maxTicksLimit: 12 } },
          y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8', precision: 0 } }
        }
      }
    });
  }
}

function renderCanvasDoughnutFallback(canvas, values, colors) {
  const ctx = canvas.getContext('2d');
  const total = values.reduce((a, b) => a + b, 0);
  if (total === 0) return;

  const width = canvas.width = 240;
  const height = canvas.height = 240;
  const centerX = width / 2;
  const centerY = height / 2;
  const outerRadius = 90;
  const innerRadius = 65;

  let startAngle = -Math.PI / 2;
  values.forEach((val, i) => {
    const sliceAngle = (val / total) * 2 * Math.PI;
    ctx.beginPath();
    ctx.arc(centerX, centerY, outerRadius, startAngle, startAngle + sliceAngle);
    ctx.arc(centerX, centerY, innerRadius, startAngle + sliceAngle, startAngle, true);
    ctx.closePath();
    ctx.fillStyle = colors[i];
    ctx.fill();
    startAngle += sliceAngle;
  });
}

function renderHighRiskPreview() {
  const tbody = document.getElementById('highRiskPreviewBody');
  if (!tbody) return;

  if (!state.hasDataset) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; padding: 28px; color: var(--text-muted);">No dataset uploaded yet. Upload a CSV file above to inspect flagged transactions.</td></tr>`;
    return;
  }

  const highRisk = state.analyzedData
    .filter(x => x.risk_level === 'High' || x.prediction === 'Fraudulent')
    .sort((a, b) => b.risk_score - a.risk_score)
    .slice(0, 5);

  if (highRisk.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; padding: 24px; color: var(--text-muted);">No high-risk transactions detected in ${sanitize(state.activeFilename)}.</td></tr>`;
    return;
  }

  tbody.innerHTML = highRisk.map(row => {
    const chClass = (row.Transaction_Type || '').toLowerCase();
    const isUntrusted = String(row.Device_Trusted).toLowerCase().startsWith('n');
    return `
      <tr>
        <td class="cell-id">${sanitize(row.Transaction_ID)}</td>
        <td class="cell-amount">${formatINR(row.Amount)}</td>
        <td><span class="channel-badge ${chClass}">${sanitize(row.Transaction_Type)}</span></td>
        <td>${formatHour(row.Hour)}</td>
        <td><span class="status-pill ${row.Location_Risk === 'High' ? 'fraud' : (row.Location_Risk === 'Medium' ? 'suspicious' : 'legit')}">${sanitize(row.Location_Risk)} Risk</span></td>
        <td><span class="device-tag ${isUntrusted ? 'untrusted' : 'trusted'}">${isUntrusted ? 'Untrusted (No)' : 'Trusted (Yes)'}</span></td>
        <td>
          <div class="risk-score-bar-wrap">
            <div class="risk-meter"><div class="risk-meter-fill high" style="width: ${row.risk_score}%"></div></div>
            <strong class="text-red">${row.risk_score}</strong>
          </div>
        </td>
        <td><span class="status-pill fraud">${sanitize(row.prediction)}</span></td>
        <td><button class="btn btn-outline btn-sm inspect-tx-btn" data-id="${sanitize(row.Transaction_ID)}">Inspect</button></td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('.inspect-tx-btn').forEach(btn => {
    btn.addEventListener('click', () => openInspectionModal(btn.dataset.id));
  });
}

function getFilteredLedgerData() {
  let list = [...state.analyzedData];
  const q = state.filters.search.toLowerCase().trim();

  if (q) {
    list = list.filter(item => {
      return (
        String(item.Transaction_ID || '').toLowerCase().includes(q) ||
        String(item.Amount || '').toLowerCase().includes(q) ||
        String(item.Transaction_Type || '').toLowerCase().includes(q) ||
        String(item.Location_Risk || '').toLowerCase().includes(q) ||
        String(item.Device_Trusted || '').toLowerCase().includes(q) ||
        String(item.prediction || '').toLowerCase().includes(q)
      );
    });
  }

  if (state.filters.status !== 'all') {
    list = list.filter(item => item.prediction === state.filters.status);
  }
  if (state.filters.channel !== 'all') {
    list = list.filter(item => (item.Transaction_Type || '').toLowerCase() === state.filters.channel.toLowerCase());
  }
  if (state.filters.location !== 'all') {
    list = list.filter(item => (item.Location_Risk || '').toLowerCase() === state.filters.location.toLowerCase());
  }
  if (state.filters.device !== 'all') {
    const isYes = state.filters.device === 'Yes';
    list = list.filter(item => {
      const untrusted = String(item.Device_Trusted).toLowerCase().startsWith('n');
      return isYes ? !untrusted : untrusted;
    });
  }

  const sort = state.pagination.sortBy;
  list.sort((a, b) => {
    if (sort === 'score_desc') return b.risk_score - a.risk_score;
    if (sort === 'score_asc') return a.risk_score - b.risk_score;
    if (sort === 'amount_desc') return b.Amount - a.Amount;
    if (sort === 'amount_asc') return a.Amount - b.Amount;
    if (sort === 'hour_asc') return a.Hour - b.Hour;
    if (sort === 'id_asc') return String(a.Transaction_ID).localeCompare(String(b.Transaction_ID));
    return 0;
  });

  return list;
}

function renderLedgerTable() {
  const tbody = document.getElementById('ledgerTableBody');
  if (!tbody) return;

  if (!state.hasDataset) {
    document.getElementById('filteredCount').textContent = '0';
    document.getElementById('totalLedgerCount').textContent = '0';
    document.getElementById('pageNumberInfo').textContent = 'Page 0 of 0';
    document.getElementById('prevPageBtn').disabled = true;
    document.getElementById('nextPageBtn').disabled = true;
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; padding: 40px; color: var(--text-muted);">No dataset uploaded yet. Click <strong>Upload CSV</strong> to analyze your transaction file.</td></tr>`;
    return;
  }

  const filtered = getFilteredLedgerData();
  const total = filtered.length;

  document.getElementById('filteredCount').textContent = total;
  document.getElementById('totalLedgerCount').textContent = state.analyzedData.length;

  const pageSize = state.pagination.pageSize;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  let page = Math.min(state.pagination.page, totalPages);
  state.pagination.page = page;

  const startIndex = (page - 1) * pageSize;
  const pageRows = filtered.slice(startIndex, startIndex + pageSize);

  document.getElementById('pageNumberInfo').textContent = `Page ${page} of ${totalPages}`;
  document.getElementById('prevPageBtn').disabled = page <= 1;
  document.getElementById('nextPageBtn').disabled = page >= totalPages;

  if (pageRows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; padding: 36px; color: var(--text-muted);">No transactions match your search or filter criteria.</td></tr>`;
    return;
  }

  tbody.innerHTML = pageRows.map(row => {
    const chClass = (row.Transaction_Type || '').toLowerCase();
    const isUntrusted = String(row.Device_Trusted).toLowerCase().startsWith('n');
    const statusClass = row.prediction === 'Fraudulent' ? 'fraud' : (row.prediction === 'Suspicious' ? 'suspicious' : 'legit');
    const riskFillClass = row.risk_level === 'High' ? 'high' : (row.risk_level === 'Medium' ? 'medium' : 'low');

    return `
      <tr>
        <td class="cell-id">${sanitize(row.Transaction_ID)}</td>
        <td class="cell-amount">${formatINR(row.Amount)}</td>
        <td><span class="channel-badge ${chClass}">${sanitize(row.Transaction_Type)}</span></td>
        <td>${formatHour(row.Hour)}</td>
        <td><span class="status-pill ${row.Location_Risk === 'High' ? 'fraud' : (row.Location_Risk === 'Medium' ? 'suspicious' : 'legit')}">${sanitize(row.Location_Risk)} Risk</span></td>
        <td><span class="device-tag ${isUntrusted ? 'untrusted' : 'trusted'}">${isUntrusted ? 'Untrusted (No)' : 'Trusted (Yes)'}</span></td>
        <td>
          <div class="risk-score-bar-wrap">
            <div class="risk-meter"><div class="risk-meter-fill ${riskFillClass}" style="width: ${row.risk_score}%"></div></div>
            <strong style="color: ${row.risk_score >= 75 ? '#ef4444' : (row.risk_score >= 40 ? '#f59e0b' : '#10b981')}">${row.risk_score}</strong>
          </div>
        </td>
        <td><span class="status-pill ${statusClass}">${sanitize(row.prediction)}</span></td>
        <td><button class="btn btn-outline btn-sm inspect-tx-btn" data-id="${sanitize(row.Transaction_ID)}">Inspect</button></td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('.inspect-tx-btn').forEach(btn => {
    btn.addEventListener('click', () => openInspectionModal(btn.dataset.id));
  });
}

function renderChannelTable() {
  const tbody = document.getElementById('channelMetricsTableBody');
  if (!tbody) return;

  if (!state.hasDataset) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; padding: 28px; color: var(--text-muted);">Upload a CSV dataset to view channel performance for your transactions.</td></tr>`;
    return;
  }

  const chMap = state.kpi.channelMap || {};
  const channels = Object.keys(chMap);

  if (channels.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; padding: 20px;">No channel data available.</td></tr>`;
    return;
  }

  tbody.innerHTML = channels.map(ch => {
    const d = chMap[ch];
    const fraudRate = d.count > 0 ? ((d.fraudCount / d.count) * 100).toFixed(1) : 0;
    const avgTx = d.count > 0 ? d.volume / d.count : 0;
    const chClass = ch.toLowerCase();

    let riskProfile = "Minimal Anomaly Risk";
    let riskBadgeClass = "badge-pill badge-blue";
    if (Number(fraudRate) >= 80) {
      riskProfile = "Critical Anomaly";
      riskBadgeClass = "badge-pill badge-red";
    } else if (Number(fraudRate) > 0) {
      riskProfile = "Moderate Risk Exposure";
      riskBadgeClass = "badge-pill badge-purple";
    }

    return `
      <tr>
        <td><span class="channel-badge ${chClass}">${sanitize(ch)}</span></td>
        <td><strong>${d.count}</strong></td>
        <td>${formatINR(d.volume)}</td>
        <td class="text-red"><strong>${d.fraudCount}</strong></td>
        <td class="text-red">${formatINR(d.fraudVolume)}</td>
        <td><strong class="${Number(fraudRate) > 50 ? 'text-red' : (Number(fraudRate) > 0 ? 'text-orange' : 'text-green')}">${fraudRate}%</strong></td>
        <td>${formatINR(avgTx)}</td>
        <td><span class="${riskBadgeClass}">${riskProfile}</span></td>
      </tr>
    `;
  }).join('');
}

function openInspectionModal(txId) {
  const tx = state.analyzedData.find(x => String(x.Transaction_ID) === String(txId));
  if (!tx) return;

  document.getElementById('modalTxId').textContent = tx.Transaction_ID;
  const isUntrusted = String(tx.Device_Trusted).toLowerCase().startsWith('n');
  const isFraud = tx.prediction === 'Fraudulent';
  const isSuspicious = tx.prediction === 'Suspicious';

  const modalBody = document.getElementById('modalBody');
  modalBody.innerHTML = `
    <div class="modal-kpi-row">
      <div class="modal-kpi-box">
        <span class="modal-kpi-lbl">Transaction Amount</span>
        <span class="modal-kpi-val">${formatINR(tx.Amount)}</span>
      </div>
      <div class="modal-kpi-box">
        <span class="modal-kpi-lbl">Risk Score</span>
        <span class="modal-kpi-val" style="color: ${tx.risk_score >= 75 ? '#ef4444' : (tx.risk_score >= 40 ? '#f59e0b' : '#10b981')}">
          ${tx.risk_score}/100
        </span>
      </div>
      <div class="modal-kpi-box">
        <span class="modal-kpi-lbl">Model Decision</span>
        <span class="modal-kpi-val">
          <span class="status-pill ${isFraud ? 'fraud' : (isSuspicious ? 'suspicious' : 'legit')}">
            ${sanitize(tx.prediction)}
          </span>
        </span>
      </div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Explainable AI (XAI) Risk Factors</div>
      <div class="factors-container">
        ${tx.factors.map(f => `
          <div class="reason-bullet ${f.impact === 'high' ? 'alert' : (f.impact === 'med' ? 'alert' : 'safe')}">
            <span>${f.impact === 'high' ? '⚠️' : (f.impact === 'med' ? '⚡' : '✓')}</span>
            <div>
              <strong>${sanitize(f.name)} (${f.weight}):</strong> ${sanitize(f.desc)}
            </div>
          </div>
        `).join('')}
      </div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Full Record Parameters</div>
      <table class="attr-table">
        <tbody>
          <tr><td>Transaction ID</td><td>${sanitize(tx.Transaction_ID)}</td></tr>
          <tr><td>Channel / Method</td><td>${sanitize(tx.Transaction_Type)}</td></tr>
          <tr><td>Time / Hour</td><td>${formatHour(tx.Hour)} (${tx.Hour}:00)</td></tr>
          <tr><td>Location Risk</td><td>${sanitize(tx.Location_Risk)}</td></tr>
          <tr><td>Device Fingerprint</td><td>${isUntrusted ? 'Untrusted Device' : 'Verified Registered Device'}</td></tr>
          <tr><td>Ground Truth Label</td><td>${tx.Class !== null && tx.Class !== undefined ? (tx.Class === 1 ? '1 (Fraudulent)' : '0 (Legitimate)') : 'Unlabeled (Model Predicted)'}</td></tr>
        </tbody>
      </table>
    </div>
  `;

  const actionBtn = document.getElementById('modalActionBtn');
  if (isFraud) {
    actionBtn.textContent = "Freeze Account & File STR";
    actionBtn.className = "btn btn-primary";
  } else {
    actionBtn.textContent = "Mark Verified & Whitelist";
    actionBtn.className = "btn btn-secondary";
  }

  document.getElementById('detailModal').classList.remove('hidden');
}

function runSimulation(silent = false) {
  const amount = Number(document.getElementById('simAmount').value) || 0;
  const channel = document.getElementById('simChannel').value;
  const hour = Number(document.getElementById('simHour').value);
  const locationEl = document.querySelector('input[name="simLocation"]:checked');
  const location = locationEl ? locationEl.value : 'High';
  const deviceEl = document.querySelector('input[name="simDevice"]:checked');
  const device = deviceEl ? deviceEl.value : 'No';

  const mockRow = {
    Transaction_ID: `SIM-${Math.floor(100 + Math.random() * 900)}`,
    Amount: amount,
    Transaction_Type: channel,
    Hour: hour,
    Location_Risk: location,
    Device_Trusted: device,
    Class: null
  };

  const analyzed = analyzeTransaction(mockRow);
  window._lastSimulatedTx = analyzed;

  const scoreVal = document.getElementById('simScoreVal');
  const gaugeOuter = document.querySelector('.gauge-ring-outer');
  const badge = document.getElementById('simVerdictBadge');
  const desc = document.getElementById('simVerdictDesc');

  scoreVal.textContent = analyzed.risk_score;

  let color = '#10b981';
  if (analyzed.risk_score >= 75) {
    color = '#ef4444';
    badge.className = 'sim-verdict-badge high-fraud';
    badge.textContent = 'CRITICAL FRAUD';
    desc.textContent = 'High probability of fraudulent activity predicted by the trained model.';
  } else if (analyzed.risk_score >= 40) {
    color = '#f59e0b';
    badge.className = 'sim-verdict-badge medium-suspicious';
    badge.textContent = 'SUSPICIOUS (STEP-UP)';
    desc.textContent = 'Elevated anomaly risk detected. Recommend step-up two-factor authentication.';
  } else {
    color = '#10b981';
    badge.className = 'sim-verdict-badge low-legit';
    badge.textContent = 'LEGITIMATE / SAFE';
    desc.textContent = 'Low risk profile. Transaction exhibits normal behavior according to the trained model.';
  }

  gaugeOuter.style.background = `conic-gradient(${color} ${analyzed.risk_score}%, rgba(255, 255, 255, 0.1) 0%)`;

  const factorsList = document.getElementById('simFactorsList');
  factorsList.innerHTML = analyzed.factors.map(f => `
    <div class="factor-item">
      <div class="factor-name">
        <span class="risk-indicator ${f.impact === 'high' ? 'red' : (f.impact === 'med' ? 'orange' : 'green')}"></span>
        <span>${sanitize(f.name)}</span>
      </div>
      <span class="factor-weight ${f.impact === 'high' ? 'high-impact' : (f.impact === 'med' ? 'med-impact' : 'safe-impact')}">
        ${f.weight}
      </span>
    </div>
  `).join('');

  const actionTitle = document.getElementById('simActionTitle');
  const actionDesc = document.getElementById('simActionDesc');
  const actionBox = document.getElementById('simActionBox');

  if (analyzed.risk_score >= 75) {
    actionTitle.textContent = "Recommended Protocol: Freeze & Block";
    actionDesc.textContent = "Halt transaction immediately, block associated payment credentials, and initiate fraud review ticket.";
    actionBox.style.borderColor = 'rgba(239, 68, 68, 0.4)';
    actionBox.style.background = 'rgba(239, 68, 68, 0.1)';
  } else if (analyzed.risk_score >= 40) {
    actionTitle.textContent = "Recommended Protocol: Step-Up Authentication";
    actionDesc.textContent = "Challenge customer with biometric or SMS OTP confirmation before routing transfer.";
    actionBox.style.borderColor = 'rgba(245, 158, 11, 0.4)';
    actionBox.style.background = 'rgba(245, 158, 11, 0.1)';
  } else {
    actionTitle.textContent = "Recommended Protocol: Instant Direct Clearance";
    actionDesc.textContent = "Approve payment gateway routing with frictionless automated clearance.";
    actionBox.style.borderColor = 'rgba(16, 185, 129, 0.4)';
    actionBox.style.background = 'rgba(16, 185, 129, 0.1)';
  }

  if (!silent) {
    showToast(`Risk score calculated: ${analyzed.risk_score}/100 (${analyzed.prediction})`);
  }
}

function addSimulatedToDataset() {
  if (!window._lastSimulatedTx) {
    runSimulation(true);
  }
  const tx = window._lastSimulatedTx;
  if (!tx) return;

  const updatedRaw = [tx, ...state.rawData];
  ingestData(updatedRaw, state.activeFilename || "Simulated Transactions");
  showToast(`Added ${tx.Transaction_ID} to active ledger! Check Ledger tab.`);
}

function parseCSV(text) {
  const lines = text.split(/\r?\n/).filter(line => line.trim().length > 0);
  if (lines.length < 2) throw new Error("CSV file must contain a header and at least one data row.");

  const headers = lines[0].split(',').map(h => h.trim().replace(/^["']|["']$/g, ''));

  const colMap = {};
  headers.forEach((h, i) => {
    const norm = h.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (['transactionid', 'id', 'txnid', 'txid'].includes(norm)) colMap.id = i;
    else if (['amount', 'amt', 'value', 'transactionamount'].includes(norm)) colMap.amount = i;
    else if (['transactiontype', 'type', 'channel', 'method', 'paymenttype'].includes(norm)) colMap.type = i;
    else if (['hour', 'time', 'timestamp', 'transactionhour'].includes(norm)) colMap.hour = i;
    else if (['locationrisk', 'location', 'georisk', 'locrisk'].includes(norm)) colMap.location = i;
    else if (['devicetrusted', 'device', 'trusted', 'devicetrust'].includes(norm)) colMap.device = i;
    else if (['class', 'fraud', 'isfraud', 'label', 'target'].includes(norm)) colMap.class = i;
  });

  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const rawLine = lines[i];
    const values = [];
    let insideQuotes = false;
    let currentVal = '';
    for (let char of rawLine) {
      if (char === '"' || char === "'") {
        insideQuotes = !insideQuotes;
      } else if (char === ',' && !insideQuotes) {
        values.push(currentVal.trim().replace(/^["']|["']$/g, ''));
        currentVal = '';
      } else {
        currentVal += char;
      }
    }
    values.push(currentVal.trim().replace(/^["']|["']$/g, ''));

    if (values.length < headers.length) continue;

    rows.push({
      Transaction_ID: colMap.id !== undefined ? values[colMap.id] : `TX${i < 10 ? '00' + i : (i < 100 ? '0' + i : i)}`,
      Amount: colMap.amount !== undefined ? Number(values[colMap.amount]) || 0 : 0,
      Transaction_Type: colMap.type !== undefined ? values[colMap.type] : 'Card',
      Hour: colMap.hour !== undefined ? (Number(values[colMap.hour]) || 12) : 12,
      Location_Risk: colMap.location !== undefined ? values[colMap.location] : 'Low',
      Device_Trusted: colMap.device !== undefined ? values[colMap.device] : 'Yes',
      Class: (colMap.class !== undefined && values[colMap.class] !== '') ? Number(values[colMap.class]) : null
    });
  }

  return rows;
}

function handleFileUpload(file) {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    showUploadMsg("Please select a valid CSV (.csv) file.", "error");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    try {
      const parsed = parseCSV(e.target.result);
      if (parsed.length === 0) throw new Error("No data rows found in the CSV.");
      ingestData(parsed, file.name);
      showUploadMsg(`Successfully imported and scored ${parsed.length} transactions from ${file.name}!`, "success");
      showToast(`Analyzed ${parsed.length} transactions from ${file.name}`);
      setTimeout(() => {
        document.getElementById('uploadModal').classList.add('hidden');
      }, 900);
    } catch (err) {
      showUploadMsg(`CSV Parse Error: ${err.message}`, "error");
    }
  };
  reader.readAsText(file);
}

function showUploadMsg(text, type) {
  const msgEl = document.getElementById('uploadStatusMsg');
  msgEl.textContent = text;
  msgEl.className = `upload-status-msg ${type}`;
  msgEl.classList.remove('hidden');
}

function showToast(text) {
  const toast = document.getElementById('toastNotification');
  const toastText = document.getElementById('toastText');
  toastText.textContent = text;
  toast.classList.remove('hidden');
  clearTimeout(window._toastTimeout);
  window._toastTimeout = setTimeout(() => {
    toast.classList.add('hidden');
  }, 3200);
}

function exportResultsToCSV() {
  const rows = state.analyzedData;
  if (!state.hasDataset || !rows || rows.length === 0) {
    showToast("Upload a CSV dataset before exporting results.");
    return;
  }

  const headers = ["Transaction_ID", "Amount", "Transaction_Type", "Hour", "Location_Risk", "Device_Trusted", "Risk_Score", "Risk_Level", "Prediction", "Ground_Truth_Class"];
  const lines = [headers.join(',')];

  rows.forEach(r => {
    const rowValues = [
      `"${r.Transaction_ID}"`,
      r.Amount,
      `"${r.Transaction_Type}"`,
      r.Hour,
      `"${r.Location_Risk}"`,
      `"${r.Device_Trusted}"`,
      r.risk_score,
      `"${r.risk_level}"`,
      `"${r.prediction}"`,
      r.Class !== undefined && r.Class !== null ? r.Class : 'N/A'
    ];
    lines.push(rowValues.join(','));
  });

  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `fraud_detection_analysis_${Date.now()}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast("CSV file exported successfully!");
}

function bindDropzone(dropzoneEl, fileInputEl) {
  if (!dropzoneEl) return;
  dropzoneEl.addEventListener('click', () => fileInputEl.click());
  ['dragenter', 'dragover'].forEach(evt => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.add('dragover');
    });
  });
  ['dragleave', 'drop'].forEach(evt => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove('dragover');
    });
  });
  dropzoneEl.addEventListener('drop', (e) => {
    if (e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });
}

// Initialize Application & Setup Event Listeners
document.addEventListener('DOMContentLoaded', () => {
  // 1. Train model on the reference dataset ONLY (do NOT display or analyze it as uploaded data)
  state.trainedModel = trainFraudModel(TRAINING_DATA);

  // 2. Render clean awaiting-upload state
  renderAwaitingUploadState();

  // 3. Pre-calculate simulator preview silently using the trained model
  runSimulation(true);

  // Tab switching
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add('active');

      if (btn.dataset.tab === 'overviewTab' && state.hasDataset) {
        setTimeout(updateAllCharts, 100);
      }
    });
  });

  // Theme toggle
  document.getElementById('themeToggleBtn').addEventListener('click', () => {
    document.body.classList.toggle('light-theme');
    showToast(`Switched to ${document.body.classList.contains('light-theme') ? 'Light' : 'Dark'} theme`);
    if (state.hasDataset) updateAllCharts();
  });

  // Clear uploaded dataset
  document.getElementById('clearDatasetBtn').addEventListener('click', () => {
    document.getElementById('csvFileInput').value = '';
    renderAwaitingUploadState();
    showToast("Cleared uploaded dataset. Model remains trained and ready.");
  });

  // Chart Breakdown toggle
  document.querySelectorAll('.chart-toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.chart-toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.breakdownMode = btn.dataset.mode;
      if (state.hasDataset) renderBreakdownChart();
    });
  });

  // Quick navigation buttons
  document.getElementById('viewAllLedgerBtn').addEventListener('click', () => {
    document.querySelector('.tab-btn[data-tab="ledgerTab"]').click();
  });
  document.getElementById('openSimulatorBtn').addEventListener('click', () => {
    document.querySelector('.tab-btn[data-tab="simulatorTab"]').click();
  });

  // Table Search & Filters
  const searchInput = document.getElementById('tableSearchInput');
  const clearSearchBtn = document.getElementById('clearSearchBtn');

  searchInput.addEventListener('input', (e) => {
    state.filters.search = e.target.value;
    clearSearchBtn.classList.toggle('hidden', !e.target.value);
    state.pagination.page = 1;
    renderLedgerTable();
  });

  clearSearchBtn.addEventListener('click', () => {
    searchInput.value = '';
    state.filters.search = '';
    clearSearchBtn.classList.add('hidden');
    state.pagination.page = 1;
    renderLedgerTable();
  });

  document.getElementById('filterStatus').addEventListener('change', (e) => {
    state.filters.status = e.target.value;
    state.pagination.page = 1;
    renderLedgerTable();
  });
  document.getElementById('filterChannel').addEventListener('change', (e) => {
    state.filters.channel = e.target.value;
    state.pagination.page = 1;
    renderLedgerTable();
  });
  document.getElementById('filterLocation').addEventListener('change', (e) => {
    state.filters.location = e.target.value;
    state.pagination.page = 1;
    renderLedgerTable();
  });
  document.getElementById('filterDevice').addEventListener('change', (e) => {
    state.filters.device = e.target.value;
    state.pagination.page = 1;
    renderLedgerTable();
  });
  document.getElementById('tableSortBy').addEventListener('change', (e) => {
    state.pagination.sortBy = e.target.value;
    renderLedgerTable();
  });
  document.getElementById('pageSizeSelect').addEventListener('change', (e) => {
    state.pagination.pageSize = Number(e.target.value);
    state.pagination.page = 1;
    renderLedgerTable();
  });
  document.getElementById('prevPageBtn').addEventListener('click', () => {
    if (state.pagination.page > 1) {
      state.pagination.page--;
      renderLedgerTable();
    }
  });
  document.getElementById('nextPageBtn').addEventListener('click', () => {
    state.pagination.page++;
    renderLedgerTable();
  });

  document.querySelectorAll('#mainLedgerTable th.sortable').forEach(th => {
    th.addEventListener('click', () => {
      const sortType = th.dataset.sort;
      if (sortType === 'score') {
        state.pagination.sortBy = state.pagination.sortBy === 'score_desc' ? 'score_asc' : 'score_desc';
      } else if (sortType === 'amount') {
        state.pagination.sortBy = state.pagination.sortBy === 'amount_desc' ? 'amount_asc' : 'amount_desc';
      } else if (sortType === 'hour') {
        state.pagination.sortBy = 'hour_asc';
      } else if (sortType === 'id') {
        state.pagination.sortBy = 'id_asc';
      }
      document.getElementById('tableSortBy').value = state.pagination.sortBy;
      renderLedgerTable();
    });
  });

  // Simulator controls
  const simHour = document.getElementById('simHour');
  const simHourDisplay = document.getElementById('simHourDisplay');
  simHour.addEventListener('input', (e) => {
    const val = Number(e.target.value);
    const tag = (val >= 23 || val <= 4) ? ' (Late Night / High Risk)' : ' (Standard Daytime)';
    simHourDisplay.textContent = formatHour(val) + tag;
  });

  document.querySelectorAll('.radio-card input').forEach(radio => {
    radio.addEventListener('change', () => {
      const name = radio.name;
      document.querySelectorAll(`input[name="${name}"]`).forEach(r => {
        r.closest('.radio-card').classList.toggle('selected', r.checked);
      });
    });
  });

  document.getElementById('runSimulationBtn').addEventListener('click', () => runSimulation(false));
  document.getElementById('simAddToDatasetBtn').addEventListener('click', addSimulatedToDataset);

  // Detail Modal
  const detailModal = document.getElementById('detailModal');
  document.getElementById('modalCloseBtn').addEventListener('click', () => detailModal.classList.add('hidden'));
  document.getElementById('modalDismissBtn').addEventListener('click', () => detailModal.classList.add('hidden'));
  detailModal.addEventListener('click', (e) => {
    if (e.target === detailModal) detailModal.classList.add('hidden');
  });
  document.getElementById('modalActionBtn').addEventListener('click', () => {
    detailModal.classList.add('hidden');
    showToast("Security protocol dispatched for " + document.getElementById('modalTxId').textContent);
  });

  // Upload Modal & Inline Dropzone
  const uploadModal = document.getElementById('uploadModal');
  const csvFileInput = document.getElementById('csvFileInput');
  const fileDropzone = document.getElementById('fileDropzone');
  const inlineDropzone = document.getElementById('inlineDropzone');

  document.getElementById('openUploadBtn').addEventListener('click', () => {
    document.getElementById('uploadStatusMsg').classList.add('hidden');
    uploadModal.classList.remove('hidden');
  });
  document.getElementById('uploadModalCloseBtn').addEventListener('click', () => uploadModal.classList.add('hidden'));
  uploadModal.addEventListener('click', (e) => {
    if (e.target === uploadModal) uploadModal.classList.add('hidden');
  });

  document.getElementById('browseFileBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    csvFileInput.click();
  });
  document.getElementById('inlineBrowseBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    csvFileInput.click();
  });

  csvFileInput.addEventListener('change', () => {
    if (csvFileInput.files.length > 0) {
      handleFileUpload(csvFileInput.files[0]);
    }
  });

  bindDropzone(fileDropzone, csvFileInput);
  bindDropzone(inlineDropzone, csvFileInput);

  // Optional demo test file button (only triggered if user explicitly clicks it)
  document.getElementById('reloadSampleBtn').addEventListener('click', () => {
    ingestData(TRAINING_DATA, "sample_transactions.csv (Demo)");
    showUploadMsg("Demo file loaded for testing!", "success");
    showToast("Loaded sample_transactions.csv for testing");
    setTimeout(() => {
      uploadModal.classList.add('hidden');
    }, 800);
  });

  // Export CSV button
  document.getElementById('exportCsvBtn').addEventListener('click', exportResultsToCSV);
});
