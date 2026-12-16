# FraudShield AI — Transaction Fraud Detection & Risk Analytics

A client-side **Transaction Fraud Detection & Risk Analytics** dashboard built with vanilla HTML, CSS, and JavaScript. FraudShield AI trains a multi-factor scoring engine on an embedded labeled reference corpus on startup, scores user-uploaded CSV transaction datasets directly in the browser, and provides explainable risk breakdowns, interactive visualizations, and a real-time transaction simulator.

---

## Features

- **Pre-Trained Multi-Factor Risk Engine**
  - Trains automatically on load using the 20-record labeled `TRAINING_DATA` reference corpus in `app.js` without displaying training rows as user transactions.
  - Learns conditional fraud rates and point weights across five signals: **Device Trust**, **Location Risk**, **Time-of-Day (Off-Hours Window)**, **Transaction Amount Thresholds**, and **Payment Channel**.
- **CSV Upload & Flexible Column Mapping**
  - Supports drag-and-drop and file browsing for `.csv` files (plus a **Load Demo CSV for Testing** button inside the upload modal).
  - Automatically maps common column header variations (case- and punctuation-insensitive).
- **Overview & Visual Analytics**
  - **KPI Summary & Intelligence Banner**: Displays Total Analyzed count/volume (formatted in INR `₹`), Fraud Detected count/rate, At-Risk Volume, Legitimate transactions, and Average Risk Score (`/100`).
  - **4 Interactive Charts** (powered by Chart.js v4.4.1 with a built-in canvas doughnut fallback):
    1. *Fraud vs. Legitimate Distribution* (doughnut chart, toggleable **By Count** / **By Amount**).
    2. *Risk Score Distribution* (`Low < 40`, `Medium 40–74`, `High ≥ 75`).
    3. *Fraud Rate by Payment Channel* (Legitimate vs. Fraud Flagged per channel).
    4. *Time-of-Day Risk Pattern* (24-hour distribution highlighting off-hours `23:00–04:59` activity).
  - **High-Risk Flagged Preview**: Surfaces the top 5 highest-risk transactions for quick inspection.
- **Transaction Ledger**
  - Full searchable, filterable, sortable, and paginated table (`10`, `20`, or `50` rows per page).
  - Filter by **Status** (`Fraudulent`, `Legitimate`, `Suspicious`), **Channel** (`UPI`, `Card`, `Wire`), **Location Risk** (`High`, `Medium`, `Low`), and **Device Trust** (`Yes`, `No`).
  - **Export CSV**: Downloads the scored dataset (`fraud_detection_analysis_<timestamp>.csv`) including computed `Risk_Score`, `Risk_Level`, and `Prediction` columns.
- **Explainable AI (XAI) Inspection Modal**
  - Clicking **Inspect** on any transaction opens a modal detailing each contributing risk factor, point weight, full record attributes, and a recommended security action.
- **Real-Time Risk Simulator**
  - Test hypothetical transactions by adjusting **Amount**, **Channel**, **Hour (`00–23`)**, **Location Risk**, and **Device Trust**.
  - Generates an instant `0–100` risk gauge, verdict (`LEGITIMATE / SAFE`, `SUSPICIOUS (STEP-UP)`, or `CRITICAL FRAUD`), protocol recommendation, and an option to add the simulated transaction into the active ledger.
- **Model Training & Insights**
  - Inspects the learned feature weights and conditional fraud rates from the reference corpus alongside a per-channel performance breakdown for the uploaded dataset.
- **Dark & Light Themes**
  - Toggle between Dark (default) and Light themes from the header toolbar.

---

## Project Structure

```text
fraud_detection_app2/
├── index.html   # Main application layout, tabs, chart canvases, and modals
├── style.css    # Dark/light themes, glassmorphic cards, responsive layout
├── app.js       # Model training, CSV parser, scoring engine, charts, and UI logic
└── README.md    # Project documentation
```

---

## Getting Started

No build step, package installation, or backend server is required.

1. **Open directly in a browser**:
   - Double-click `index.html` or open it in any modern browser.
2. **Or serve locally with a static server** (recommended for clean local URLs):
   ```bash
   # Using Python
   python -m http.server 8080
   ```
   Then visit `http://localhost:8080` in your browser.

> **Note:** External Google Fonts (`Plus Jakarta Sans`, `Space Grotesk`, `JetBrains Mono`) and `Chart.js v4.4.1` are loaded via CDN in `index.html`. If offline, the app falls back to system fonts and includes a native `<canvas>` doughnut fallback for the primary breakdown chart.

---

## CSV Input Schema

The CSV parser (`parseCSV` in `app.js`) normalizes header names by stripping spaces, underscores, and symbols. Below are the supported fields, accepted header aliases, and defaults when omitted:

| Field | Accepted Header Aliases | Example Values | Default if Omitted |
| --- | --- | --- | --- |
| `Transaction_ID` | `transactionid`, `id`, `txnid`, `txid` | `TX001` | Auto-generated (`TX001`, `TX002`, ...) |
| `Amount` | `amount`, `amt`, `value`, `transactionamount` | `45000` | `0` |
| `Transaction_Type` | `transactiontype`, `type`, `channel`, `method`, `paymenttype` | `UPI`, `Card`, `Wire` | `Card` |
| `Hour` | `hour`, `time`, `timestamp`, `transactionhour` | `0`–`23` | `12` |
| `Location_Risk` | `locationrisk`, `location`, `georisk`, `locrisk` | `Low`, `Medium`, `High` | `Low` |
| `Device_Trusted` | `devicetrusted`, `device`, `trusted`, `devicetrust` | `Yes`, `No` | `Yes` |
| `Class` *(optional)* | `class`, `fraud`, `isfraud`, `label`, `target` | `0` (Legit), `1` (Fraud) | `null` (Unlabeled) |

### Sample CSV

```csv
Transaction_ID,Amount,Transaction_Type,Hour,Location_Risk,Device_Trusted
TX101,850,UPI,10,Low,Yes
TX102,48000,Wire,2,High,No
TX103,14500,Card,22,Medium,Yes
```

---

## How the Risk Scoring Model Works

1. **Training (`trainFraudModel`)**:
   - Evaluates the 20 baseline records in `TRAINING_DATA` to compute conditional fraud rates by device trust, location risk, payment channel, and off-hours window (`23:00–04:59`).
   - Computes learned amount boundaries: `elevatedAmountThreshold` (midpoint between max legitimate amount and min fraud amount) and `extremeAmountThreshold` (median fraud amount).
2. **Scoring (`analyzeTransaction`)**:
   - Sums learned weights across the 5 signals (clamped to `0–100`) without reading the `Class` column during inference:
     - **Risk Score `>= 75`**: `Fraudulent` (`High` risk)
     - **Risk Score `40–74`**: `Suspicious` (`Medium` risk)
     - **Risk Score `< 40`**: `Legitimate` (`Low` risk)
