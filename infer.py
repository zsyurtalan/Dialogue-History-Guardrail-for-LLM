from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

class RiskModel:
    def __init__(self, model_dir: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

    @torch.no_grad()
    def p_unsafe(self, text: str) -> float:
        inputs = self.tokenizer(text, truncation=True, padding=True, return_tensors="pt")
        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze(0)
        # label 0 = safe, label 1 = unsafe
        return float(probs[1].item())
