#Ollama’ya istek atma
#Ollama’nın native API’sini kullanıyor
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

def ollama_chat(model: str, messages: list[dict], temperature: float = 0.2) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature}
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"]
