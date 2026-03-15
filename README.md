# LBO Feasibility & Risk Analyzer

A dual-engine tool that combines a **deterministic LBO math model** with a **machine learning benchmark** trained on 760 real BDC (Business Development Company) deals to assess leveraged buyout feasibility. Built with a Streamlit dashboard for interactive scenario analysis.

**Course:** MISM 6200 – Introduction to Business Analytics | Northeastern University

---

## What It Does

The tool answers a simple question: **"Will this LBO work?"** — from two angles:

1. **Math Model**: Classical LBO waterfall (entry EBITDA → leverage → cash flows → exit equity → IRR/MOIC)
2. **AI Benchmark**: A Random Forest trained on real BDC portfolio data that predicts what MOIC deals with similar characteristics *actually* achieved historically

When the math says 2.5x but history says 0.9x for deals like yours, that's a red flag worth investigating.

## Key Features

- **AI Feasibility Curve**: Shows predicted MOIC across interest rates for your sector and deal size
- **Deal Viability Signal**: Green/Yellow/Red based on agreement between math and ML models
- **Interactive Inputs**: Adjust revenue, margins, leverage, growth, hold period in real time
- **Sector Intelligence**: Model trained across Software, Healthcare, Consumer, Services, Manufacturing, Energy, and Financials

## Dataset

**Source:** Public BDC (Business Development Company) filings  
**Size:** 760 deals across multiple BDCs (Ares, etc.)  
**Features:** Company, Sector, Lender, Entry Year, Interest Rate, Entry Cost ($M), Exit Fair Value ($M), Implied MOIC, Status  
**Time Range:** Primarily 2019–2024 vintages

## Methods

| Model | Purpose | Key Finding |
|-------|---------|-------------|
| Linear Regression | MOIC prediction baseline | R² ≈ 0.00 — no linear relationship |
| Random Forest (500 trees) | MOIC prediction | Low R² — exact MOIC is hard to predict |
| Logistic Regression | Distress classification | Decent accuracy for binary survival prediction |
| K-Means Clustering (k=4) | Deal archetype discovery | 4 distinct deal profiles identified |

The "money finding" is the distress classifier — predicting binary survival is more tractable than predicting exact returns, and more actionable for risk management.

## Project Structure

```
├── app/
│   └── app.py                       # Streamlit dashboard (main entry point)
├── src/
│   ├── python/
│   │   └── analysis_suite.py        # Full Python analysis pipeline
│   └── R/
│       └── pilot_1.R                # R-based analysis (feature engineering, modeling)
├── models/
│   ├── lbo_model.pkl                # Trained Random Forest model
│   └── sector_encoder.pkl           # LabelEncoder for sector mapping
├── data/
│   └── multi_bdc_data.csv           # 760 BDC deals
├── docs/
│   ├── final_curve_check.png        # Feasibility curve validation plot
│   └── Presentation.pptx            # Project presentation
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### Prerequisites

```bash
pip install streamlit pandas numpy matplotlib seaborn plotly scikit-learn joblib
```

### Launch the Dashboard

```bash
cd app/
streamlit run app.py
```

The sidebar lets you configure deal parameters (sector, revenue, margins, leverage, interest rate, growth, exit multiple, hold period) and the main panel shows the math model results, AI benchmark, and feasibility curve.

### Run the Analysis Pipeline (Optional)

To retrain models or reproduce the analysis:

```bash
# Python version
python src/python/analysis_suite.py

# R version
Rscript src/R/pilot_1.R
```

## Feasibility Curve

The AI feasibility curve shows how predicted MOIC declines as cost of debt increases — with a break-even line at 1.0x. The curve below is for Software deals:

![Feasibility Curve](docs/final_curve_check.png)

## Technical Notes

- The Streamlit app loads pre-trained `.pkl` models for instant predictions — no retraining needed
- The math model uses a simplified FCF assumption (50% EBITDA-to-FCF conversion) for tractability
- Deal size categories: Large (≥$300M), Mid (≥$100M), Small (≥$50M), Micro (<$50M)
- Distressed status includes: Distressed, Bankruptcy, Write-off, Restructuring, Restructured, Liquidation

## Built With

Python | Streamlit | scikit-learn | XGBoost | R | Plotly | Matplotlib
