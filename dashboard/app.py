import streamlit as st
import os
import yaml
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import glob
import sys
import json

# Add parent directory to path so imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.graph import run_triage_agent

# --- Config ---
st.set_page_config(page_title="SatSentinel Dashboard", layout="wide", page_icon="🛰️")

def load_config(config_path="configs/config.yaml"):
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {"data": {"channels": ["P-1", "S-1", "E-1", "E-13", "A-1", "D-1"]}}

config = load_config()
channels = config['data']['channels']
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.title("🛰️ SatSentinel Anomaly Triage Dashboard")
st.markdown("Production-grade satellite telemetry anomaly detection system with an agentic triage layer.")

tab1, tab2, tab3, tab4 = st.tabs(["Live Telemetry", "Anomaly Explorer", "Model Performance", "Run Triage"])

# --- Tab 1: Live Telemetry ---
with tab1:
    st.header("Live Telemetry Explorer")
    selected_channel = st.selectbox("Select Channel", channels, key="t1_chan")
    
    # Load test data if available
    test_data_path = os.path.join(base_dir, "data", "test", f"{selected_channel}.npy")
    if os.path.exists(test_data_path):
        test_data = np.load(test_data_path)[:, 0]
        
        # Load labels to show true anomalies
        labels_path = os.path.join(base_dir, "data", "labeled_anomalies.csv")
        anomalies = []
        if os.path.exists(labels_path):
            df_labels = pd.read_csv(labels_path)
            row = df_labels[df_labels['chan_id'] == selected_channel]
            if not row.empty:
                anomalies = eval(row.iloc[0]['anomaly_sequences'])
        
        # Plot telemetry
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(y=test_data, mode='lines', name='Raw Telemetry', line=dict(color='#1f77b4')))
        
        for start, end in anomalies:
            fig1.add_vrect(x0=start, x1=end, fillcolor="red", opacity=0.2, layer="below", line_width=0, annotation_text="Anomaly")
            
        fig1.update_layout(title=f"{selected_channel} Telemetry", height=400, margin=dict(l=0, r=0, b=0, t=40))
        st.plotly_chart(fig1, use_container_width=True)
        
        # For a full live demo, we would show reconstruction error here, 
        # but running inference on the fly in streamlit is heavy without a cached model.
        st.info("Train the model and run `models/detect.py` to cache reconstruction errors for visualization here.")
    else:
        st.warning("Test data not found. Please run download_data.py")

# --- Tab 2: Anomaly Explorer ---
with tab2:
    st.header("Anomaly Reports Explorer")
    reports_dir = os.path.join(base_dir, "artifacts", "reports")
    
    if os.path.exists(reports_dir):
        report_files = glob.glob(os.path.join(reports_dir, "*.txt"))
        if report_files:
            # Parse reports for table
            report_data = []
            for rf in report_files:
                with open(rf, "r") as f:
                    content = f.read()
                    
                # Basic parsing
                chan = os.path.basename(rf).split("_")[0]
                severity = "UNKNOWN"
                ts = ""
                
                for line in content.split("\n"):
                    if line.startswith("Severity:"):
                        severity = line.split(":", 1)[1].strip()
                    elif line.startswith("Timestamp:"):
                        ts = line.split(":", 1)[1].strip()
                        
                report_data.append({"Channel": chan, "Timestamp": ts, "Severity": severity, "File": rf, "Content": content})
                
            df_reports = pd.DataFrame(report_data)
            
            # Display Table
            st.dataframe(df_reports[["Channel", "Timestamp", "Severity"]])
            
            st.subheader("View Report Detail")
            selected_report = st.selectbox("Select a report to view", df_reports["File"].tolist(), format_func=lambda x: os.path.basename(x))
            
            if selected_report:
                report_content = df_reports[df_reports["File"] == selected_report]["Content"].values[0]
                st.code(report_content, language="markdown")
                
        else:
            st.info("No triage reports found. Run the pipeline first.")
    else:
        st.info("Reports directory not found.")

# --- Tab 3: Model Performance ---
with tab3:
    st.header("Evaluation Metrics")
    eval_csv = os.path.join(base_dir, "artifacts", "results", "evaluation_report.csv")
    
    if os.path.exists(eval_csv):
        df_eval = pd.read_csv(eval_csv)
        st.dataframe(df_eval)
        
        # Bar chart
        fig_bar = go.Figure(data=[
            go.Bar(name='LSTM-AE', x=df_eval['channel'], y=df_eval['f1_lstm']),
            go.Bar(name='Z-Score', x=df_eval['channel'], y=df_eval['f1_zscore']),
            go.Bar(name='IForest', x=df_eval['channel'], y=df_eval['f1_iforest'])
        ])
        fig_bar.update_layout(barmode='group', title="F1 Score by Channel", yaxis_title="F1 Score")
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("Evaluation report not found. Run the pipeline first.")

# --- Tab 4: Run Triage ---
with tab4:
    st.header("Interactive Triage Agent Demo")
    st.markdown("Paste raw telemetry values to run the agent live.")
    
    demo_chan = st.selectbox("Demo Channel", channels, key="t4_chan")
    demo_values = st.text_area("Telemetry Values (comma separated)", "0.1, 0.12, 0.08, 0.9, 5.0, 4.8, 4.9, 0.1")
    
    if st.button("Run Triage Agent"):
        try:
            values_list = [float(x.strip()) for x in demo_values.split(",") if x.strip()]
            
            if not values_list:
                st.error("Please enter valid numerical values.")
            else:
                with st.spinner("Running Agentic Triage Layer (retrieving docs & querying LLM)..."):
                    # Mock reconstruction error calculation for demo
                    mean_val = np.mean(values_list)
                    mock_err = np.max(np.abs(np.array(values_list) - mean_val))
                    
                    result = run_triage_agent(
                        channel=demo_chan,
                        window=values_list,
                        reconstruction_error=mock_err,
                        error_threshold=1.0
                    )
                    
                    st.success("Triage Complete!")
                    st.code(result.get("triage_report", "No report generated."), language="markdown")
                    
        except Exception as e:
            st.error(f"Error parsing values or running agent: {e}")
