import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_MODEL_ID = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"


def load_model(model_id: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(device)
    model.eval()
    id2label = getattr(model.config, "id2label", {}) or {}
    return tokenizer, model, id2label


def normalize_label(label: str) -> str:
    s = str(label).strip().lower()
    if s in {"label_1", "positive", "pos"}:
        return "positive"
    if s in {"label_0", "negative", "neg"}:
        return "negative"
    return s


def predict_one(text: str, tokenizer, model, id2label: Dict[int, str], device: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
    idx = int(np.argmax(probs))
    score = float(probs[idx])
    raw = str(id2label.get(idx, f"LABEL_{idx}"))
    return normalize_label(raw), score, probs, id2label


def read_texts_from_path(path: Path, text_col: str = "text") -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = path.suffix.lower()
    texts: List[str] = []
    if ext == ".txt":
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line:
                texts.append(line)
    elif ext == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if text_col not in (reader.fieldnames or []):
                raise RuntimeError(f"CSV missing text column '{text_col}', got {reader.fieldnames}")
            for r in reader:
                t = str(r.get(text_col, "")).strip()
                if t:
                    texts.append(t)
    elif ext == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = str(obj.get(text_col, "")).strip()
            if t:
                texts.append(t)
    else:
        raise RuntimeError("--input-path only supports .txt/.csv/.jsonl")

    if not texts:
        raise RuntimeError(f"No valid texts found in: {path}")
    return texts


def run_file_mode(args, tokenizer, model, id2label):
    in_path = Path(args.input_path).expanduser().resolve()
    texts = read_texts_from_path(in_path, args.text_col)
    print(f"Input: {in_path}")
    print(f"Total texts: {len(texts)}")

    for i, text in enumerate(texts, start=1):
        pred, score, _, _ = predict_one(text, tokenizer, model, id2label, args.device)
        print(f"[{i}] label={pred} score={score:.4f} text={text}")


def run_text_mode(args, tokenizer, model, id2label):
    pred, score, _, _ = predict_one(args.text, tokenizer, model, id2label, args.device)
    print(f"label={pred} score={score:.4f}")
    print(f"text={args.text}")


def run_realtime_mode(args, tokenizer, model, id2label):
    print("Realtime text sentiment mode. Type text and press Enter. Type 'exit' to quit.")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit", "q"}:
            print("Stopped.")
            break
        pred, score, _, _ = predict_one(line, tokenizer, model, id2label, args.device)
        print(f"label={pred} score={score:.4f}")


def parse_args():
    parser = argparse.ArgumentParser("Text sentiment inference (Erlangshen-110M)")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--text", type=str, default="", help="Analyze one text and exit")
    parser.add_argument("--input-path", type=str, default="", help="Local file path (.txt/.csv/.jsonl)")
    parser.add_argument("--text-col", type=str, default="text", help="Text column for csv/jsonl")
    parser.add_argument("--realtime", action="store_true", help="Interactive realtime input mode")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.text and not args.input_path and not args.realtime:
        raise RuntimeError("Please provide one mode: --text or --input-path or --realtime")

    print(f"Loading model: {args.model_id}")
    tokenizer, model, id2label = load_model(args.model_id, args.device)
    print(f"Loaded on device: {args.device}")

    if args.text:
        run_text_mode(args, tokenizer, model, id2label)
    elif args.input_path:
        run_file_mode(args, tokenizer, model, id2label)
    else:
        run_realtime_mode(args, tokenizer, model, id2label)


if __name__ == "__main__":
    main()
