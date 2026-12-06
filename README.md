# DateLens — Personal Dating Intelligence & Reflection Journal

**DateLens** is a privacy-first, multi-user personal dating intelligence web application (not a swipe app). Users log 30-second post-date pulse check-ins and encrypted written reflections; DateLens extracts behavioral green/red flags locally and produces **two separated ML predictions**:

1. **Emotional Health & Fit** (`CalibratedClassifierCV(HistGradientBoostingClassifier)` + `LogisticRegression` ensemble with exact log-odds Shapley explanations).
2. **Relationship Sustainability** (`Cox Proportional Hazards` survival model via `statsmodels.duration.hazard_regression.PHReg`, predicting survival probabilities across 3m, 6m, 1y, and 2y with uncertainty intervals).

Separating *Health/Fit* from *Longevity* solves the classic dating ML trap (**longevity ≠ healthy**), letting the model explicitly detect **Draining Situationship Risks** (high chemistry / intermittent warmth that keeps an unhealthy connection dragging on) alongside genuine **Potential Matches**.

---

## System Architecture

![DateLens System Architecture](docs/architecture.png)

<details>
<summary>View editable Mermaid diagram</summary>

```mermaid
flowchart TD
    UI["1. Web App (PWA) — People · My Patterns · How It Works"]
    API["2. Backend API — Starlette · JWT Auth · Fernet Encryption"]

    DB["Private Database — Encrypted Notes · Profiles · Personal Weights"]
    ANON["Opt-In Anonymized Table — Numbers Only (Zero Names or Text)"]
    NLP["Local NLP ($0) — PII Scrubber · Green / Red / Safety Flags"]

    DATA["Offline Training — Stanford HCMST + Columbia Speed Dating"]
    ML["Two-Layer ML Engine — Health Fit + Cox Survival + Personal Layer"]
    GATE["Trust Guardrails — 3-Date Gate · 4 Quadrants · Safety Override"]

    UI --> API
    API --> DB
    API --> NLP
    DB -.->|"Opt-in only"| ANON
    DB --> ML
    NLP --> ML
    DATA -.->|"Trained models"| ML
    ML --> GATE
    GATE -->|"Verdict · Charts · Tips"| UI
```

</details>

---

## Key Architecture & ML Design

### 1. Two-Axis Quadrant System + Hard 3-Date Signal Gate
- **Hard 3-Date Signal Gate:** Extracted behavioral flags, safety alerts, and next-date reflection prompts appear immediately from Date 1, while verdict quadrants and survival curves remain locked (`Gathering Signal: X/3 dates`) until 3 dates are logged.
- **4 Core Quadrants (+ Caution):**
  - `potential_match`: High Health & Fit ($\ge 58\%$) and strong 12-month sustainability ($\ge 45\%$)
  - `healthy_short_horizon`: Healthy dynamic ($\ge 58\%$) with shorter expected runway ($< 45\%$)
  - `proceed_with_caution`: Mixed signals ($42\% \le \text{Health} < 58\%$)
  - `situationship_risk`: Low Health ($< 42\%$) paired with high persistence ($\ge 40\%$ 12-month survival)
  - `pass`: Low Health ($< 42\%$) and low sustainability ($< 40\%$)

### 2. A+B Layered Cold-Start + Two-Layer Personalization
- **Global Model Prior ($f_{\text{global}}$):** Anchored to an empirical early-attrition survival shape (inspired by longitudinal dating attrition in Stanford HCMST) combined with psychology-grounded behavioral trajectories across 16 features (zero protected demographic attributes).
- **Per-User Personal Layer ($\Delta f_u$):**
  $$\hat{p}_{\text{personal}}(u, p) = \sigma\big(\text{logit}(p_{\text{global}}) + \Delta w_u^\top x_{\text{std}} + \Delta b_u\big)$$
  Regularized L2 residual updates adapt immediately from retrospective onboarding histories (down-weighted `0.6x` to mitigate hindsight bias) and closed live outcomes (`1.0x`), plus user flag-override toggles (*"Not a flag for me"*), surfacing personalized **Blind-Spot Insights**.

### 3. Zero-Cost Local NLP & Privacy / Safety Guardrails
- **Local PII Scrubbing (`ml/pii_scrubber.py`):** Deterministically redacts emails, phone numbers, `@handles`, URLs, street addresses, person aliases, and contextual org/location cues before NLP flag extraction.
- **Negation-Aware Behavioral Flag Extractor (`ml/nlp_extractor.py`):** Blends word/char TF-IDF semantic prototypes with behavioral pattern cues and sentence-local negation guards (e.g., *"never made me feel anxious"* suppresses false-positive red flags).
- **Two-Tier Safety Override:** Tier-2 safety signals (`controlling_behavior`, `isolation_tactics`, `coercion_boundary_violation`, `intimidation_threats`) block `potential_match` verdicts regardless of chemistry/sliders and calmly surface 24/7 support resources.
- **Encrypted Journal Storage & Strict Decoupling:** Date reflection prose is encrypted at rest using Fernet (`AES-128-CBC + HMAC-SHA256`). Global learning snapshots (`anonymized_feature_snapshots`) are written **only** when `opt_in_global_learning=True` and store zero user IDs, zero person IDs, and zero text.
- **Discreet Quick-Blur Mode:** Press `Esc` or click **Blur Screen** to mask sensitive views immediately.

---

## Evaluated Model Performance (`ml/artifacts/metrics.json`)

DateLens transparently separates **100% real public academic dataset benchmarks** from the **real-anchored hybrid 16-feature journal prior** (which bridges multi-date temporal features not logged in public surveys until opt-in user outcomes accumulate):

### 1. Real Public Dataset Benchmarks (Cleaned, Trimmed & Leak-Free)
*Cleaned via `python3 -m ml.clean_data` → `data/processed/columbia_clean.csv` (`8,037 × 21`, 174 cols dropped, `amb`/`amb_o` kept, typos clipped) and `data/processed/hcmst_clean.csv` (`2,544 × 10`, 377 cols dropped including `parental_approval`, `-1` refusals recoded to `NaN`, partner-deceased excluded). All imputation and scaling run strictly inside train-only splits:*

| Real Dataset | Task & Split | Metric | Verified Value |
|---|---|---|---|
| **Stanford HCMST** (`data/processed/hcmst_clean.csv`, Rosenfeld et al.) | Longitudinal breakup survival Waves 1–3 ($n=2{,}544$ followed couples, $354$ breakups) | All-Couples Cox PH C-index | **0.8864** |
| | Unmarried dating cohort ($n=905$, $306$ breakups) | Unmarried Cox PH C-index | **0.7739** |
| | | Kaplan-Meier 1y / 2y Survival | **76.2% / 64.5%** |
| **Columbia Speed Dating** (`data/processed/columbia_clean.csv`, Fisman et al.) | Mutual Match ($n=8{,}037$ dates, `GroupShuffleSplit` by `wave` — zero dyadic person leakage) | ROC-AUC / PR-AUC | **0.8484 / 0.5309** |
| | | Brier / 10-bin ECE | **0.1021 / 0.0274** |
| | Self-Only Decision (`dec`, journal analog without partner vote) | ROC-AUC / Brier | **0.8527 / 0.1556** |

### 2. DateLens 16-Feature Hybrid Journal Engine (Pre-Launch Prior)
*Trained on 35% real Columbia Speed Dating trait vectors + Stanford HCMST unmarried quality hazard anchor + simulated multi-date trajectory features ($n_{\text{train}}=2{,}560$, $n_{\text{test}}=640$):*

| Component | Metric | Verified Value |
|---|---|---|
| **Health/Fit Ensemble** | ROC-AUC / PR-AUC | **0.9802 / 0.9559** |
| | Brier Score / 10-bin ECE | **0.0524 / 0.0382** |
| **Sustainability (Cox PH)** | Harrell's C-index | **0.8469** |
| | IPCW Survival Brier (90d / 180d / 365d) | **0.1168 / 0.1097 / 0.1024** |
| **Personalization Lift** | Holdout ROC-AUC (`N=0 -> N=8` histories) | **0.9400 → 0.9681** |
| | Holdout Brier (`N=0 -> N=8` histories) | **0.0886 → 0.0650** |

---

## Quickstart (Local — \$0 API Cost)

```bash
cd /Users/sujita/.gemini/antigravity/scratch/datelens
./run.sh
```

Then open **http://127.0.0.1:8000** and click **Explore Interactive Demo (1-Click)** to inspect all four sample states (*Coffee Architect*, *Midnight Musician*, *Sunday Runner*, *Vague Texter*), or register a private account.

### Run ML Training & Automated Tests

```bash
# Retrain global models and regenerate ml/artifacts/metrics.json
python3 -m ml.train

# Run full unit + privacy + end-to-end API test suite
python3 -m pytest -v
```

---

## \$0/Month Production Deployment (Hugging Face Spaces + Supabase/Neon)

1. **Create a free Hugging Face Space** (Docker SDK — includes 16 GB RAM CPU free tier).
2. Push this repository (includes `Dockerfile`, pre-configured on port `7860`).
3. Set Space Secrets:
   - `DATELENS_SECRET_KEY`: random 48+ char JWT signing secret
   - `DATELENS_ENCRYPTION_KEY`: Fernet key (`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`)
   - `DATABASE_URL`: free **Neon** or **Supabase** PostgreSQL connection string (falls back to SQLite locally if omitted).
