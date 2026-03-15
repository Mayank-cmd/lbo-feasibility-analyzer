import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="LBO Feasibility & Risk Analyzer", layout="wide")


# --- 1. LOAD AI MODELS ---
@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/lbo_model.pkl')
        encoder = joblib.load('models/sector_encoder.pkl')
        return model, encoder
    except:
        return None, None


ai_model, ai_encoder = load_models()

# --- 2. INPUTS (SIDEBAR) ---
with st.sidebar:
    st.header("1. Deal Parameters")

    # Sector (Must match training data)
    sector_options = ['Software', 'Healthcare', 'Consumer', 'Services', 'Manufacturing', 'Energy', 'Financials']
    sector = st.selectbox("Industry Sector", sector_options)

    # Financials (The Math Inputs)
    col1, col2 = st.columns(2)
    revenue = col1.number_input("Revenue ($M)", value=100.0)
    margin = col2.number_input("EBITDA Margin (%)", value=25.0)

    # Structure
    entry_mult = st.number_input("Entry Multiple (x)", value=12.0)
    leverage = st.number_input("Debt / EBITDA (x)", value=4.5)
    interest_rate = st.slider("Cost of Debt (Interest %)", 5.0, 18.0, 10.5, 0.1)

    st.header("2. Growth Assumptions")
    rev_growth = st.slider("Annual Revenue Growth (%)", -5.0, 30.0, 5.0, 0.5)
    exit_mult = st.number_input("Exit Multiple (x)", value=entry_mult + 1.0)
    years = st.slider("Hold Period (Years)", 3, 7, 5)


# --- 3. CALCULATOR ENGINE (The Math) ---
def run_math_calculator():
    # Entry
    entry_ebitda = revenue * (margin / 100)
    purchase_price = entry_ebitda * entry_mult
    total_debt = entry_ebitda * leverage
    equity_check = purchase_price - total_debt

    # Operations (Simplified)
    exit_revenue = revenue * ((1 + rev_growth / 100) ** years)
    exit_ebitda = exit_revenue * (margin / 100)  # Assuming flat margin for simplicity

    # Exit
    exit_val = exit_ebitda * exit_mult
    # Simple Cash Flow for Debt Paydown (Approx 50% conversion)
    total_fcf = sum([entry_ebitda * ((1 + rev_growth / 100) ** i) * 0.5 for i in range(years)])
    total_interest = total_debt * (interest_rate / 100) * years
    debt_paydown = max(0, total_fcf - total_interest)
    exit_debt = max(0, total_debt - debt_paydown)

    exit_equity = exit_val - exit_debt

    # Returns
    moic = exit_equity / equity_check if equity_check > 0 else 0
    irr = (moic ** (1 / years) - 1) * 100 if moic > 0 else -100

    return moic, irr, equity_check, exit_equity, total_debt


math_moic, math_irr, equity_in, equity_out, total_debt = run_math_calculator()

# --- 4. AI PREDICTION ENGINE (The Reality Check) ---
ai_moic = 0.0
if ai_model:
    try:
        # A. Map Sector to Number
        try:
            sec_code = ai_encoder.transform([sector])[0]
        except:
            sec_code = 0

            # B. Calculate "Deal Size" (The missing link you asked about)
        # We tell the AI: "This is a $X Million Debt Deal"
        implied_deal_size = total_debt

        # C. Predict
        pred_input = pd.DataFrame([[sec_code, interest_rate, implied_deal_size]],
                                  columns=['Sector_Code', 'Interest_Rate', 'Entry_Cost_MM'])
        ai_moic = ai_model.predict(pred_input)[0]
    except Exception as e:
        st.error(f"AI Error: {e}")

# --- 5. DISPLAY RESULTS ---
st.title("LBO Feasibility & Risk Analyzer")

# Top Metrics
c1, c2, c3 = st.columns(3)
c1.metric("Math Model (IRR)", f"{math_irr:.1f}%", f"{math_moic:.2f}x MOIC")
c2.metric("AI Benchmark (MOIC)", f"{ai_moic:.2f}x", f"{ai_moic - math_moic:.2f}x Gap")

with c3:
    if math_moic > 2.0 and ai_moic > 1.8:
        st.success("✅ DEAL VIABLE")
    elif math_moic > 2.0 and ai_moic < 1.2:
        st.error("❌ HIGH RISK DETECTED")
        st.write("Math works, but History says this deal profile fails.")
    else:
        st.warning("⚠️ MARGINAL")

# Charts
st.markdown("---")
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("AI Feasibility Curve")
    st.caption(f"Showing predicted returns for **{sector}** deals of similar size (**${total_debt:.0f}M** debt).")

    if ai_model:
        # Generate Curve for current Deal Size
        x_rates = np.linspace(5, 18, 50)
        sec_code = ai_encoder.transform([sector])[0] if sector in ai_encoder.classes_ else 0

        # Create input dataframe for curve
        curve_input = pd.DataFrame({
            'Sector_Code': [sec_code] * 50,
            'Interest_Rate': x_rates,
            'Entry_Cost_MM': [total_debt] * 50
        })

        y_preds = ai_model.predict(curve_input)

        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(x=x_rates, y=y_preds, color='#ff4b4b', linewidth=3, ax=ax)
        ax.axhline(1.0, color='grey', linestyle='--', label="Break-Even")

        # Plot User's Position
        ax.scatter([interest_rate], [ai_moic], color='blue', s=150, zorder=5, label="Your Deal")

        ax.set_xlabel("Cost of Debt (%)")
        ax.set_ylabel("Predicted MOIC (x)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

with col_right:
    st.subheader("Deal Structure")
    fig_pie = go.Figure(go.Pie(
        labels=['Equity', 'Debt'],
        values=[equity_in, total_debt],
        hole=.4,
        marker_colors=['#2ecc71', '#e74c3c']
    ))
    fig_pie.update_layout(height=300, margin=dict(t=0, b=0, l=0, r=0))
    st.plotly_chart(fig_pie, use_container_width=True)

    st.info(f"Implied Debt Size: ${total_debt:.1f}M")