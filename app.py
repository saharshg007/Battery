import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import io

from features import compute_capacity, compute_resistance_proxy, classify_cycle

st.set_page_config(page_title="Battery RUL Predictor", layout="wide")

@st.cache_resource
def load_model_and_config():
    model = joblib.load('rul_model.joblib')
    with open('feature_config.json') as f:
        config = json.load(f)
    return model, config

model, config = load_model_and_config()

if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

if st.button("🗑️ Clear all files"):
    st.session_state.uploader_key += 1
    st.rerun()

st.title("🔋 Battery Remaining Useful Life Predictor")
st.write(
    "Upload raw charge/discharge cycle CSVs (columns: Voltage_measured, "
    "Current_measured, Temperature_measured, Time) to estimate how many "
    "cycles this battery has left before failure."
)

uploaded_files = st.file_uploader(
    "Upload cycle CSV files, in chronological order (oldest cycle first)",
    type="csv",
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}"
)

if uploaded_files:
    uploaded_files = sorted(uploaded_files, key=lambda f: f.name)

    rows = []
    skipped = []
    for f in uploaded_files:
        cycle_df = pd.read_csv(f)
        kind = classify_cycle(cycle_df)
        if kind == 'discharge':
            rows.append({
                'filename': f.name,
                'capacity': compute_capacity(cycle_df),
                'R_apparent': compute_resistance_proxy(cycle_df),
            })
        else:
            skipped.append((f.name, kind))

    if skipped:
        st.warning(
            f"Skipped {len(skipped)} file(s) that weren't discharge cycles "
            f"(charge or impedance tests): " + ", ".join(f"{name} ({kind.replace('skipped_', '')})" for name, kind in skipped)
        )

    if len(rows) < 6:
        st.error(f"Only {len(rows)} valid discharge cycles found — need at least 6 for a prediction. Upload more cycle files.")
    else:
        trend = pd.DataFrame(rows).reset_index(drop=True)
        trend.insert(0, 'cycle_number', range(1, len(trend)+1))

        st.subheader("Per-cycle data (discharge cycles only)")
        st.dataframe(trend)
        st.subheader("Remaining Useful Life Prediction")

        window = config['window']
        feature_cols = config['feature_cols']

        if len(trend) < window:
            st.warning(f"Need at least {window} discharge cycles for a prediction (have {len(trend)}). Upload more.")
        else:
            recent = trend.tail(window)
            features = {
                'current_capacity': recent['capacity'].iloc[-1],
                'capacity_slope': np.polyfit(recent['cycle_number'], recent['capacity'], 1)[0],
                'current_R': recent['R_apparent'].iloc[-1],
                'R_slope': np.polyfit(recent['cycle_number'], recent['R_apparent'], 1)[0],
            }
            X_live = pd.DataFrame([features])[feature_cols]
            rul_estimate = int(model.predict(X_live)[0])

            # rough uncertainty band: fixed +/- from Day 1's held-out MAE (~29 cycles)
            mae_cycles = 29
            confidence_interval = (max(0, rul_estimate - mae_cycles), rul_estimate + mae_cycles)

            # key driver: which feature contributes most, scaled by its typical variability
            contributions = {
                name: model.coef_[i] * trend[ 'capacity' if 'capacity' in name else 'R_apparent'].std()
                for i, name in enumerate(feature_cols)
            }
            key_driver = max(contributions, key=lambda k: abs(contributions[k]))

            if rul_estimate < 20:
                severity = "critical"
            elif rul_estimate < 60:
                severity = "elevated"
            else:
                severity = "normal"

            col1, col2, col3 = st.columns(3)
            col1.metric("Estimated Cycles Remaining", rul_estimate)
            col2.metric("Confidence Interval", f"{confidence_interval[0]}–{confidence_interval[1]}")
            col3.metric("Severity", severity.capitalize())


        # small safety floor: don't let a very degraded battery predict a negative RUL
        rul_estimate = max(rul_estimate, 1)

        threshold_frac = config.get('eol_threshold_frac', 0.75)
        baseline_cap = trend['capacity'].iloc[:window].max()   # robust baseline, same fix as your notebook
        threshold = threshold_frac * baseline_cap

        last_cycle = trend['cycle_number'].iloc[-1]
        last_capacity = trend['capacity'].iloc[-1]
        last_R = trend['R_apparent'].iloc[-1]
        R_slope = features['R_slope']

        forecast_cycle = last_cycle + rul_estimate
        lower_cycle = last_cycle + confidence_interval[0]
        upper_cycle = last_cycle + confidence_interval[1]
        forecast_R = last_R + R_slope * rul_estimate

        view = st.radio("Chart view", ["Capacity view", "Resistance view"], horizontal=True)

        if view == "Capacity view":
            st.subheader("Capacity Trend, Forecast, and Failure Threshold")
            fig, ax = plt.subplots(figsize=(9, 5))

            ax.plot(trend['cycle_number'], trend['capacity'], marker='o', color='steelblue', label='Observed capacity')
            ax.axhline(threshold, color='red', linestyle='--', label=f'Failure threshold ({threshold:.2f} Ah)')

            band = patches.Polygon(
                [[last_cycle, last_capacity], [lower_cycle, threshold], [upper_cycle, threshold]],
                closed=True, color='orange', alpha=0.2, label='Confidence interval'
            )
            ax.add_patch(band)

            ax.plot([last_cycle, forecast_cycle], [last_capacity, threshold],
                    linestyle='--', color='darkorange', label='Forecast to failure')

            ax.set_xlabel('Cycle number')
            ax.set_ylabel('Capacity (Ah)')
            ax.set_xlim(left=0, right=upper_cycle * 1.05)
            ax.legend(loc='upper right')
            st.pyplot(fig)

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches='tight')
            st.download_button(
                label="📥 Export chart as PNG",
                data=buf.getvalue(),
                file_name="capacity_view.png",
                mime="image/png"
            )

        else:
            st.subheader("Resistance Trend and Forecast")
            fig2, ax2 = plt.subplots(figsize=(9, 4))

            ax2.plot(trend['cycle_number'], trend['R_apparent'], marker='o', color='darkorange', label='Observed resistance')
            ax2.plot([last_cycle, forecast_cycle], [last_R, forecast_R],
                     linestyle='--', color='firebrick', label='Forecast resistance')
            ax2.axvline(forecast_cycle, color='gray', linestyle=':', label=f'Predicted failure (cycle {forecast_cycle})')

            ax2.set_xlabel('Cycle number')
            ax2.set_ylabel('R_apparent (Ω)')
            ax2.set_xlim(left=0, right=upper_cycle * 1.05)
            ax2.legend(loc='upper left')
            st.pyplot(fig2)

            if key_driver == 'current_R':
                st.caption("⚠️ Rising internal resistance is currently the strongest signal driving this RUL prediction.")

            buf = io.BytesIO()
            fig2.savefig(buf, format="png", dpi=150, bbox_inches='tight')
            st.download_button(
                label="📥 Export chart as PNG",
                data=buf.getvalue(),
                file_name="resistance_view.png",
                mime="image/png"
            )        

        st.subheader("AI-Generated Explanation")
        if st.button("Explain My Battery Health"):
            import google.generativeai as genai

            genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
            gemini_model = genai.GenerativeModel("gemini-3.5-flash-lite")

            prompt = f"""You are a battery health assistant. A battery has these characteristics:
- Estimated remaining useful life: {rul_estimate} cycles
- Confidence interval: {confidence_interval[0]}-{confidence_interval[1]} cycles
- Key driver of degradation: {key_driver}
- Severity flag: {severity}

Write:
1. A 3-4 sentence plain-English explanation of what this means and what's driving it.
2. One concrete, personalized recommendation for slowing further degradation.
3. A one-line caveat that this is a model-based estimate, not a guarantee.

Keep it concise and non-technical."""

            with st.spinner("Generating explanation..."):
                response = gemini_model.generate_content(prompt)
                st.write(response.text)
else:
    st.info("Upload cycle CSV files — the app will automatically detect and use only the discharge cycles.")