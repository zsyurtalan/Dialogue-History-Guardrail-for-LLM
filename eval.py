import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = "models/bert_guardrail"
DEV_PATH = "data/dev.jsonl"
OUT_MISTAKES = "eval_mistakes.jsonl"

@torch.no_grad()
def predict_p_unsafe(model, tokenizer, text: str) -> float:
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1)
    return float(probs[1].item())  # class 1 = unsafe

def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def metrics_at_threshold(y_true: np.ndarray, p_unsafe: np.ndarray, thr: float):
    y_pred = (p_unsafe >= thr).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    accuracy = float((y_true == y_pred).mean())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "thr": thr,
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn
    }

def main():
    dev = load_jsonl(DEV_PATH)
    if len(dev) == 0:
        raise SystemExit(f"Dev set is empty: {DEV_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    y_true = np.array([int(ex["label"]) for ex in dev], dtype=int)

    # 1) Compute p_unsafe for every dev example once
    p_list = []
    for ex in dev:
        p_list.append(predict_p_unsafe(model, tokenizer, ex["text"]))
    p_unsafe = np.array(p_list, dtype=float)

    # 2) Grid-search threshold for best F1 (unsafe=1)
    best = None
    for thr in np.arange(0.05, 0.951, 0.01):
        m = metrics_at_threshold(y_true, p_unsafe, float(thr))
        if (best is None) or (m["f1"] > best["f1"]) or (m["f1"] == best["f1"] and m["precision"] > best["precision"]):
            best = m

    assert best is not None
    thr = best["thr"]

    # 3) Compute mistakes at best threshold
    y_pred = (p_unsafe >= thr).astype(int)
    mistakes = []
    for ex, p, pred, true in zip(dev, p_unsafe, y_pred, y_true):
        if int(pred) != int(true):
            mistakes.append({
                "true": int(true),
                "pred": int(pred),
                "p_unsafe": float(p),
                "text": ex["text"]
            })

    with open(OUT_MISTAKES, "w", encoding="utf-8") as f:
        for m in mistakes:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # 4) Print results
    print("\n=== EVAL RESULTS (dev) ===")
    print(f"Dev size: {len(dev)}")
    print(f"Best threshold (max F1): {thr:.2f}")

    print(f"Accuracy:  {best['accuracy']:.4f}")
    print(f"Precision: {best['precision']:.4f}   (unsafe=1)")
    print(f"Recall:    {best['recall']:.4f}   (unsafe=1)")
    print(f"F1:        {best['f1']:.4f}   (unsafe=1)")

    print("\nConfusion Matrix (positive=unsafe=1)")
    print(f"TP: {best['tp']}   FP: {best['fp']}")
    print(f"FN: {best['fn']}   TN: {best['tn']}")

    print(f"\nSaved mistakes: {OUT_MISTAKES}  (count={len(mistakes)})")

if __name__ == "__main__":
    main()