# Dialogue Stateful LLM Guardrail

This project implements a dialogue-aware guardrail middleware to detect jailbreak and prompt injection attempts in LLM-based systems.

## Key Features
- Dialogue-level risk analysis (multi-turn)
- Fine-tuned DistilBERT classifier for unsafe intent detection
- Allow / Warn / Block decision mechanism
- FastAPI-based API with Swagger UI
- Local LLM integration via Ollama

## Tech Stack
- Python
- FastAPI
- HuggingFace Transformers (DistilBERT)
- Ollama (LLM backend)

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload

Open Swagger UI at: http://127.0.0.1:8000/docs
