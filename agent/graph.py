import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
from datetime import datetime
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from openai import OpenAI
import yaml

from agent.knowledge_base import get_retriever
from agent.prompts import SYSTEM_PROMPT, USER_PROMPT

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# Define State Schema — all fields optional so partial initial state is valid
class GraphState(TypedDict, total=False):
    channel: str
    anomaly_window: List[float]
    reconstruction_error: float
    error_threshold: float
    retrieved_docs: List[str]
    doc_titles: List[str]
    preliminary_type: str
    stats: dict
    anomaly_classification: str
    severity: str
    recommended_actions: List[str]
    root_cause_hypothesis: str
    triage_report: str
    confidence: float

def analyze_signal(state: GraphState) -> GraphState:
    window = np.array(state["anomaly_window"])
    
    mean = np.mean(window)
    std = np.std(window)
    min_val = np.min(window)
    max_val = np.max(window)
    duration = len(window)
    
    # Linear trend
    x = np.arange(len(window))
    if len(window) > 1:
        slope, _ = np.polyfit(x, window, 1)
    else:
        slope = 0.0
        
    # Zero crossing rate for oscillation
    zero_crossings = np.where(np.diff(np.signbit(window - mean)))[0]
    zcr = len(zero_crossings) / len(window) if len(window) > 0 else 0
    
    # Preliminary classification
    preliminary_type = "UNKNOWN"
    if max_val > mean + 5 * std and std > 0:
        preliminary_type = "SPIKE"
    elif min_val < mean - 5 * std and std > 0:
        preliminary_type = "DROPOUT"
    elif abs(slope) > 0.05:
        preliminary_type = "DRIFT"
    elif std < 0.001:
        preliminary_type = "FREEZE"
    elif zcr > 0.1:
        preliminary_type = "OSCILLATION"
        
    stats = {
        "mean": mean,
        "std": std,
        "min_val": min_val,
        "max_val": max_val,
        "trend": slope,
        "duration": duration,
        "peak_error": state["reconstruction_error"]
    }
    
    return {"preliminary_type": preliminary_type, "stats": stats}

def retrieve_context(state: GraphState) -> GraphState:
    channel = state["channel"]
    prelim_type = state["preliminary_type"]
    
    query = f"SMAP telemetry channel {channel} {prelim_type} anomaly response procedure"
    
    try:
        retriever = get_retriever()
        docs = retriever.invoke(query)
        retrieved_docs = [doc.page_content for doc in docs]
        doc_titles = [doc.metadata.get("source", "Unknown") for doc in docs]
    except Exception as e:
        print(f"Warning: Retrieval failed ({e}). Proceeding without context.")
        retrieved_docs = []
        doc_titles = []
        
    return {"retrieved_docs": retrieved_docs, "doc_titles": doc_titles}

def classify_and_triage(state: GraphState) -> GraphState:
    config = load_config()
    model_name = config['agent']['llm_model']
    api_key = os.environ.get("OPENROUTER_API_KEY")
    
    if not api_key:
        print("WARNING: OPENROUTER_API_KEY not set. Generating mock LLM response.")
        return {
            "anomaly_classification": "MOCK_ANOMALY",
            "severity": "MEDIUM",
            "confidence": 0.5,
            "root_cause_hypothesis": "Mock hypothesis due to missing API key.",
            "recommended_actions": ["Set OPENROUTER_API_KEY"],
            "escalation_required": False
        }
        
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )
    
    docs_text = "\n\n".join([f"[{t}] {c}" for t, c in zip(state["doc_titles"], state["retrieved_docs"])])
    
    prompt = USER_PROMPT.format(
        channel=state["channel"],
        preliminary_type=state["preliminary_type"],
        mean=state["stats"]["mean"],
        std=state["stats"]["std"],
        min_val=state["stats"]["min_val"],
        max_val=state["stats"]["max_val"],
        trend=state["stats"]["trend"],
        duration=state["stats"]["duration"],
        peak_error=state["stats"]["peak_error"],
        docs=docs_text if docs_text else "No relevant documentation found."
    )
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        content = response.choices[0].message.content.strip()
        
        # Clean up in case the model returns markdown JSON block
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
            
        result = json.loads(content)
        
        return {
            "anomaly_classification": result.get("anomaly_classification", state["preliminary_type"]),
            "severity": result.get("severity", "UNKNOWN"),
            "confidence": result.get("confidence", 0.0),
            "root_cause_hypothesis": result.get("root_cause_hypothesis", ""),
            "recommended_actions": result.get("recommended_actions", []),
            "escalation_required": result.get("escalation_required", False)
        }
    except Exception as e:
        print(f"LLM Call failed: {e}")
        return {
            "anomaly_classification": "ERROR",
            "severity": "UNKNOWN",
            "confidence": 0.0,
            "root_cause_hypothesis": str(e),
            "recommended_actions": [],
            "escalation_required": True
        }

def generate_report(state: GraphState) -> GraphState:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_safe_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    actions_str = "\n".join([f"{i+1}. {a}" for i, a in enumerate(state["recommended_actions"])])
    titles_str = "\n".join([f"- {t}" for t in set(state["doc_titles"])]) if state["doc_titles"] else "None"
    
    report = f"""=== SATSENTINEL ANOMALY TRIAGE REPORT ===
Channel:          {state["channel"]}
Timestamp:        {timestamp}
Severity:         {state.get("severity", "UNKNOWN")}
Confidence:       {state.get("confidence", 0.0):.1%}

SIGNAL SUMMARY
Anomaly type:     {state.get("anomaly_classification", "UNKNOWN")}
Duration:         {state["stats"]["duration"]} steps
Peak error:       {state["stats"]["peak_error"]:.4f}

ROOT CAUSE HYPOTHESIS
{state.get("root_cause_hypothesis", "")}

RECOMMENDED ACTIONS
{actions_str}

ESCALATION REQUIRED: {"YES" if state.get("escalation_required", False) else "NO"}

REFERENCE DOCUMENTATION
{titles_str}
=========================================
"""
    
    # Save report
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(base_dir, "artifacts", "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    report_path = os.path.join(reports_dir, f"{state['channel']}_{file_safe_time}.txt")
    with open(report_path, "w") as f:
        f.write(report)
        
    return {"triage_report": report}

def build_graph():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("analyze_signal", analyze_signal)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("classify_and_triage", classify_and_triage)
    workflow.add_node("generate_report", generate_report)
    
    workflow.set_entry_point("analyze_signal")
    
    workflow.add_edge("analyze_signal", "retrieve_context")
    workflow.add_edge("retrieve_context", "classify_and_triage")
    workflow.add_edge("classify_and_triage", "generate_report")
    workflow.add_edge("generate_report", END)
    
    return workflow.compile()

def run_triage_agent(channel, window, reconstruction_error, error_threshold):
    app = build_graph()
    initial_state = {
        "channel": channel,
        "anomaly_window": window,
        "reconstruction_error": float(reconstruction_error),
        "error_threshold": float(error_threshold)
    }
    
    result = app.invoke(initial_state)
    return result
