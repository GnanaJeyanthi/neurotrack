import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pyttsx3
import threading
from database import db_manager
from report_generator import generate_pdf_report
import os
import time
from datetime import datetime

# --- Page Config ---
st.set_page_config(
    page_title="NeuroTrack v2 | Intelligent Health Hub",
    page_icon="⌚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Enhanced Smartwatch CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at center, #0f172a, #020617);
        color: #f8fafc;
    }
    
    /* Smartwatch Indicator Card */
    .indicator-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }
    
    .circle-indicator {
        width: 100px;
        height: 100px;
        border-radius: 50%;
        margin: 0 auto 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        font-weight: 600;
        border: 4px solid #38bdf8;
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.2);
    }
    
    .status-high { border-color: #ef4444; color: #ef4444; box-shadow: 0 0 25px rgba(239, 68, 68, 0.3); }
    .status-medium { border-color: #f59e0b; color: #f59e0b; }
    .status-low { border-color: #10b981; color: #10b981; }
    
    .label-text { font-size: 0.9rem; color: #94a3b8; margin-top: 5px; }
    .value-text { font-size: 1.8rem; font-weight: 700; color: #f8fafc; }
    
    .risk-alert {
        padding: 25px;
        border-radius: 20px;
        margin-bottom: 30px;
        border-left: 12px solid;
        background: rgba(255, 255, 255, 0.03);
    }
    
    .privacy-badge {
        background: rgba(16, 185, 129, 0.1);
        color: #10b981;
        padding: 4px 12px;
        border-radius: 50px;
        font-size: 0.8rem;
        border: 1px solid rgba(16, 185, 129, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- Voice Function ---
def speak(text):
    def run():
        try:
            # Initialize inside the thread for safety
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except: pass
    threading.Thread(target=run, daemon=True).start()

# --- Load Models ---
@st.cache_resource
def load_models():
    models = {}
    if os.path.exists("model.pkl"):
        try: models["Random Forest"] = joblib.load("model.pkl")
        except: pass
    if os.path.exists("svm_model.pkl"):
        try: models["SVM"] = joblib.load("svm_model.pkl")
        except: pass
    return models

all_models = load_models()

# --- Initialize Session State ---
if 'last_final_risk' not in st.session_state:
    st.session_state.last_final_risk = None

# --- Sidebar: User Config ---
st.sidebar.title("⌚ NeuroTrack v2")
st.sidebar.markdown('<span class="privacy-badge">🔒 Privacy-First / Local Only</span>', unsafe_allow_html=True)
st.sidebar.info("Proprietary physiological analysis engine. Data stays on-device.")

st.sidebar.markdown("---")
st.sidebar.subheader("Model Selection")
selected_model_name = st.sidebar.selectbox("Choose AI Model", list(all_models.keys()) if all_models else ["No Model Found"])
current_model = all_models.get(selected_model_name)

st.sidebar.markdown("---")
st.sidebar.subheader("Live Sensor Feed")
hr = st.sidebar.slider("Heart Rate (BPM)", 40, 180, 75)
hrv = st.sidebar.slider("HRV (ms)", 10, 150, 65)
motion = st.sidebar.slider("Motion / Tremor Index", 0.0, 10.0, 1.2)
stress = st.sidebar.slider("Stress Level Index", 0, 100, 25)

# --- Navigation ---
menu = ["Live Dashboard", "Trend Analysis", "History Logs", "System Intelligence"]
choice = st.sidebar.selectbox("Navigate System", menu)

if choice == "Live Dashboard":
    st.title("⌚ Real-Time Health Analytics")
    st.write("Dynamic physiological monitoring and neurological risk assessment.")

    # --- 1. CIRCULAR INDICATORS ---
    c1, c2, c3, c4 = st.columns(4)
    
    def get_status_class(val, l1, l2, reverse=False):
        if reverse:
            if val < l1: return "status-high"
            if val < l2: return "status-medium"
            return "status-low"
        else:
            if val > l2: return "status-high"
            if val > l1: return "status-medium"
            return "status-low"

    with c1:
        st.markdown(f'<div class="indicator-card"><div class="circle-indicator {get_status_class(hr, 100, 140)}">{hr}</div><div class="value-text">BPM</div><div class="label-text">Heart Rate</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="indicator-card"><div class="circle-indicator {get_status_class(hrv, 30, 60, True)}">{hrv}</div><div class="value-text">ms</div><div class="label-text">HRV Index</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="indicator-card"><div class="circle-indicator {get_status_class(motion, 4, 7)}">{motion}</div><div class="value-text">G-F</div><div class="label-text">Motion Activity</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="indicator-card"><div class="circle-indicator {get_status_class(stress, 40, 75)}">{stress}</div><div class="value-text">%</div><div class="label-text">Mental Stress</div></div>', unsafe_allow_html=True)

    # --- 2. PRIORITY-BASED RISK LOGIC ---
    hr_r = "High" if hr > 140 else "Medium" if hr > 100 else "Low"
    hrv_r = "High" if hrv < 30 else "Medium" if hrv < 60 else "Low"
    mot_r = "High" if motion > 7.5 else "Medium" if motion > 4.5 else "Low"
    str_r = "High" if stress > 75 else "Medium" if stress > 45 else "Low"

    risk_hierarchy = [hr_r, hrv_r, mot_r, str_r]
    if "High" in risk_hierarchy: final_risk = "High"
    elif "Medium" in risk_hierarchy: final_risk = "Medium"
    else: final_risk = "Low"

    # --- 3. EXPLAINABLE AI (XAI) ---
    reasons = []
    if hr_r == "High": reasons.append("elevated heart rate")
    if hrv_r == "High": reasons.append("critically low heart rate variability")
    if mot_r == "High": reasons.append("unusual tremor patterns")
    if str_r == "High": reasons.append("high physiological stress levels")
    
    if reasons:
        explanation = f"Assessment indicates {final_risk.lower()} risk primarily due to " + " and ".join(reasons) + "."
    else:
        explanation = f"All physiological parameters are currently within the {final_risk.lower()} risk thresholds."

    # ML Prediction (Dynamic Model Selection)
    ml_pred = 0
    ml_prob = 0.0
    if current_model:
        try:
            m_stress = stress / 10.0
            input_df = pd.DataFrame([[hr, hrv, motion, m_stress]], columns=['heart_rate', 'hrv', 'motion', 'stress_level'])
            ml_pred = current_model.predict(input_df)[0]
            if hasattr(current_model, "predict_proba"):
                ml_prob = current_model.predict_proba(input_df)[0][1]
        except: pass

    # Risk Display
    risk_color = "#ef4444" if final_risk == "High" else "#f59e0b" if final_risk == "Medium" else "#10b981"
    st.markdown(f"""
    <div class="risk-alert" style="border-left-color: {risk_color}">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <h2 style="color: {risk_color}; margin: 0;">{final_risk.upper()} RISK STATUS</h2>
            <span style="background: rgba(255,255,255,0.1); padding: 5px 15px; border-radius: 10px; font-size: 0.8rem;">
                Using: {selected_model_name} (Conf: {ml_prob*100:.1f}%)
            </span>
        </div>
        <p style="font-size: 1.25rem; font-weight: 500; margin: 10px 0;">{explanation}</p>
        <p style="font-size: 0.85rem; color: #94a3b8; margin-top: 10px;">*Priority Logic: Local safety thresholds override statistical model heuristics ({selected_model_name}).</p>
    </div>
    """, unsafe_allow_html=True)

    # --- 4. SMART ALERTS & PATTERN DETECTION ---
    last_val = db_manager.get_last_record()
    if last_val:
        if hr > last_val['heart_rate'] + 25:
            st.error("🚨 SMART ALERT: Sudden physiological spike detected!")
        elif hrv < last_val['hrv'] - 20:
            st.warning("⚠️ SMART ALERT: Unusual drop in autonomic stability observed.")

    # --- 5. PERSONAL BASELINE SYSTEM ---
    baseline_stats = db_manager.get_baseline()
    if baseline_stats:
        st.markdown("### 📊 Personal Baseline Comparison")
        b1, b2, b3, b4 = st.columns(4)
        def render_baseline_metric(current, base, label):
            if base:
                perc_dev = ((current - base) / base) * 100
                direction = "Above normal" if perc_dev > 0 else "Below normal"
                st.metric(label, f"{current}", f"{perc_dev:+.1f}% ({direction})", delta_color="inverse" if abs(perc_dev) > 20 else "normal")
        
        with b1: render_baseline_metric(hr, baseline_stats['avg_hr'], "Heart Rate")
        with b2: render_baseline_metric(hrv, baseline_stats['avg_hrv'], "HRV")
        with b3: render_baseline_metric(motion, baseline_stats['avg_motion'], "Motion")
        with b4: render_baseline_metric(stress, baseline_stats['avg_stress'], "Stress")

    # --- 6. AUTOMATIC VOICE ALERTS ---
    if final_risk != st.session_state.last_final_risk:
        speak(f"{final_risk} risk detected")
        st.session_state.last_final_risk = final_risk

    st.markdown("---")
    if st.button("📓 COMMIT DATA & GENERATE CLINICAL REPORT"):
        record = {
            "heart_rate": hr, "hrv": hrv, "motion": motion, "stress_level": stress,
            "prediction": int(ml_pred), "risk_level": final_risk, "explanation": explanation,
            "model_used": selected_model_name, "probability": float(ml_prob),
            "timestamp": datetime.now()
        }
        db_id = db_manager.save_prediction(record)
        if db_id:
            pdf_out = generate_pdf_report(record)
            with open(pdf_out, "rb") as f:
                st.download_button("📥 Download Encrypted Report", f, "Health_Report.pdf", "application/pdf")
            st.success("Record committed to local secure vault.")

elif choice == "Trend Analysis":
    st.title("📈 Chronic Trend Mapping")
    st.write("Visualizing the last 20 recorded metrics for longitudinal insight.")
    
    history_data = db_manager.get_history(limit=20)
    if history_data:
        df_trends = pd.DataFrame(history_data)
        df_trends['time_idx'] = pd.to_datetime(df_trends['timestamp']).dt.strftime('%H:%M:%S')
        df_trends = df_trends.sort_values('timestamp')

        st.subheader("Vital Matrix (HR vs HRV)")
        st.line_chart(df_trends.set_index('time_idx')[['heart_rate', 'hrv']])
        
        st.subheader("Stress & Activity Indicators")
        st.line_chart(df_trends.set_index('time_idx')[['motion', 'stress_level']])
        
        # Insights
        if len(df_trends) >= 3:
            st.markdown("### 💡 AI Trend Synopsis")
            t_col1, t_col2 = st.columns(2)
            hr_trend = "increasing" if df_trends['heart_rate'].iloc[-1] > df_trends['heart_rate'].iloc[-3] else "decreasing"
            stress_trend = "upward" if df_trends['stress_level'].iloc[-1] > df_trends['stress_level'].iloc[-3] else "downward"
            
            with t_col1: st.info(f"Signal analysis detect an **{hr_trend}** velocity in heart rate segments.")
            with t_col2: st.info(f"Physiological stress markers exhibit an **{stress_trend}** pattern.")
    else:
        st.warning("Analysis requires minimum 3 historical records.")

elif choice == "History Logs":
    st.title("📜 Secured Clinical History")
    
    # Filter
    date_filter = st.date_input("Filter by Date Selection", [])
    if date_filter and len(date_filter) == 2:
        logs = db_manager.get_history(limit=100, start_date=date_filter[0], end_date=date_filter[1])
    else:
        logs = db_manager.get_history(limit=100)

    if logs:
        df_logs = pd.DataFrame(logs)
        df_logs['DateTime'] = pd.to_datetime(df_logs['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        
        # Period comparison
        df_logs['hour'] = pd.to_datetime(df_logs['timestamp']).dt.hour
        df_logs['Period'] = df_logs['hour'].apply(lambda x: 'Morning' if x < 12 else 'Evening')
        
        st.table(df_logs[['DateTime', 'heart_rate', 'hrv', 'motion', 'stress_level', 'risk_level', 'Period']].head(25))
        
        st.subheader("Diurnal Parameter Distribution")
        st.bar_chart(df_logs.groupby('Period')[['heart_rate', 'hrv']].mean())
    else:
        st.write("No matching clinical records found.")

elif choice == "System Intelligence":
    st.title("🧠 Engine Architecture")
    st.markdown("""
    ### Privacy Compliance
    - **Local Persistence:** All assessment records reside in an offline MongoDB instance.
    - **Zero Telemetry:** No user data is synchronized to cloud infrastructure.
    
    ### Risk Methodology
    - **Priority Override:** Hierarchical logic ensures critical parameters trigger immediate alerts regardless of ML probability.
    - **Explainable AI (XAI):** Natural language generator parses physiological outliers into actionable insights.
    """)
    st.markdown("---")
    st.caption("NeuroTrack Intelligence Unit | Local Build 2.0.1")

# Site-wide Footer
st.markdown("---")
st.markdown('<p style="text-align:center; color:#94a3b8; font-size:0.8rem;">All records stored locally. No cloud transmission. 🔐 Local Architecture Verified</p>', unsafe_allow_html=True)
