from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn
import yaml
import os
import sys

# Add parent directory to path so imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.graph import run_triage_agent

app = FastAPI(title="SatSentinel Triage API")

class TriageRequest(BaseModel):
    channel: str
    values: List[float]

@app.post("/triage")
def triage_endpoint(req: TriageRequest):
    if not req.values:
        raise HTTPException(status_code=400, detail="Values array cannot be empty")
        
    try:
        # In a real scenario, reconstruction error would be passed in or calculated here.
        # For the demo API, we'll calculate basic stats
        import numpy as np
        window = np.array(req.values)
        mean = np.mean(window)
        # Mock reconstruction error for API demo
        mock_error = np.max(np.abs(window - mean)) if len(window) > 0 else 0.0
        
        result = run_triage_agent(
            channel=req.channel, 
            window=req.values,
            reconstruction_error=mock_error,
            error_threshold=1.0 # Mock threshold
        )
        
        return {
            "channel": req.channel,
            "anomaly_classification": result.get("anomaly_classification"),
            "severity": result.get("severity"),
            "confidence": result.get("confidence"),
            "root_cause_hypothesis": result.get("root_cause_hypothesis"),
            "recommended_actions": result.get("recommended_actions"),
            "escalation_required": result.get("escalation_required"),
            "triage_report": result.get("triage_report")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
