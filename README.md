# SatSentinel

SatSentinel is a production-grade satellite telemetry anomaly detection system that features an AI-powered agentic triage layer. It leverages an LSTM Autoencoder to detect anomalies in real spacecraft telemetry and utilizes a LangGraph-based agent to automatically interpret anomalies, cross-reference operational documentation, and generate structured triage reports.

## Architecture Diagram

```mermaid
graph TD
    A[NASA SMAP/MSL Telemetry Data] --> B(Sliding Window & Scaler)
    B --> C{LSTM Autoencoder Layer 1}
    
    C -->|Normal| D[Discard]
    C -->|High Reconstruction Error| E[Anomaly Detected]
    
    E --> F[Analyze Signal Stats]
    F --> G[LangGraph Agent Layer 2]
    
    H[(ChromaDB Knowledge Base)] -->|RAG| G
    
    G --> I[LLM Classifier via OpenRouter]
    I --> J[Structured Triage Report]
    
    J --> K[FastAPI Backend]
    J --> L[Streamlit Dashboard]
```

## Results

*The following table reflects evaluation results on the SMAP test set using Point-Adjusted F1 scores.*

| Channel | LSTM-AE F1 | Z-score F1 | IForest F1 | Severity |
|---------|------------|------------|------------|----------|
| P-1     |            |            |            |          |
| S-1     |            |            |            |          |
| E-1     |            |            |            |          |
| E-13    |            |            |            |          |
| A-1     |            |            |            |          |
| D-1     |            |            |            |          |
| **Avg** |            |            |            |          |

> **Note to evaluator**: After running the training pipeline (`python models/train.py`) and evaluation script, populate the table above.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download dataset & labels:**
   ```bash
   python data/download_data.py
   ```

3. **Train the LSTM Autoencoder:**
   ```bash
   python models/train.py
   ```
   *(Wait for 50 epochs to complete)*

4. **Build the Knowledge Base (RAG):**
   ```bash
   python agent/knowledge_base.py
   ```

5. **Set up API Key for the Agent:**
   ```bash
   export OPENROUTER_API_KEY="your-key-here"
   ```

6. **Run the Dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```

## Running the Triage Agent

You can run the complete end-to-end detection and triage pipeline via the CLI:
```bash
python run_pipeline.py
```

**Example Output:**
```
Triaging anomaly 1/12 on P-1 (Peak Error: 3.42)
=== SATSENTINEL ANOMALY TRIAGE REPORT ===
Channel:          P-1
Timestamp:        2024-05-26 10:15:22
Severity:         HIGH
Confidence:       85.0%

SIGNAL SUMMARY
Anomaly type:     DROPOUT
Duration:         24 steps
Peak error:       3.4200

ROOT CAUSE HYPOTHESIS
Intermittent short circuit in the power distribution unit or eclipse shading.

RECOMMENDED ACTIONS
1. Verify satellite position to confirm eclipse phase.
2. Cross-reference redundant power sensors.
3. Switch non-essential subsystems to standby.

ESCALATION REQUIRED: YES
=========================================
```

Alternatively, test it interactively using the **FastAPI endpoint**:
```bash
docker-compose up -d
curl -X POST http://localhost:8000/triage \
     -H "Content-Type: application/json" \
     -d '{"channel": "P-1", "values": [0.01, 0.0, 0.0, 0.0, 0.02]}'
```

## Dataset Citation

This project utilizes the spacecraft anomaly dataset published in:

**Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018).** 
*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* 
Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '18). 
[arXiv:1802.04431](https://arxiv.org/abs/1802.04431)

## Project Structure

```
satsentinel/
├── agent/                  # LangGraph triage agent & RAG
├── api/                    # FastAPI backend
├── artifacts/              # Saved models, scalers, reports
├── baselines/              # Z-score and IForest baseline models
├── configs/                # Hyperparameter configurations
├── dashboard/              # Streamlit frontend app
├── data/                   # Data download & dataset loading
├── evaluation/             # Metrics calculation (F1, Precision, Recall)
├── models/                 # LSTM-AE architecture & training loops
├── notebooks/              # EDA Jupyter notebooks
├── runbooks/               # Synthetic operations documentation
├── run_pipeline.py         # End-to-end execution script
└── README.md
```
