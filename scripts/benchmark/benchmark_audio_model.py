import argparse
import ast
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ModelSpec:
    name: str
    backend: str  # "transformers" | "funasr" | "speechbrain_manual"
    model_id: str


DEFAULT_MODELS: List[ModelSpec] = [
    ModelSpec("emotion2vec_plus_base", "funasr", "iic/emotion2vec_plus_base"),
    ModelSpec("emotion2vec_plus_large", "funasr", "iic/emotion2vec_plus_large"),
    ModelSpec("sensevoice_small", "funasr", "iic/SenseVoiceSmall"),
    ModelSpec("superb_wav2vec2_er", "transformers", "superb/wav2vec2-base-superb-er"),
]


def resolve_hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Resolve a locally cached Hugging Face snapshot directory."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    snapshots_dir = repo_dir / "snapshots"
    if not refs_main.exists() or not snapshots_dir.exists():
        return None

    commit_hash = refs_main.read_text(encoding="utf-8").strip()
    if not commit_hash:
        return None

    snapshot_dir = snapshots_dir / commit_hash
    return snapshot_dir if snapshot_dir.exists() else None


def get_audio_files(audio_dir: Path) -> List[Path]:
    exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    files = [p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)


def read_audio_rows_from_csv(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Audio csv not found: {csv_path.resolve()}")
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError(f"CSV has no headers: {csv_path.resolve()}")
        path_col = None
        for col in ("wav_path", "audio_path", "path"):
            if col in reader.fieldnames:
                path_col = col
                break
        if path_col is None:
            raise RuntimeError(
                f"CSV must include one of columns: wav_path/audio_path/path, got: {reader.fieldnames}"
            )
        for row in reader:
            raw = (row.get(path_col) or "").strip()
            if not raw:
                continue
            ap = Path(raw)
            if not ap.is_absolute():
                ap = (csv_path.parent / ap).resolve()
            rows.append(
                {
                    "utt_id": (row.get("utt_id") or ap.stem).strip(),
                    "wav_path": str(ap),
                    "label_raw": (row.get("label_raw") or "").strip(),
                    "label_eval": (row.get("label_eval") or row.get("label") or "").strip(),
                    "split": (row.get("split") or "").strip(),
                    "dataset_name": (row.get("dataset_name") or "").strip(),
                }
            )
    return sorted(rows, key=lambda x: x["wav_path"])


def get_audio_duration_seconds(audio_path: Path) -> float:
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError("soundfile is required. Run: pip install soundfile") from e
    info = sf.info(str(audio_path))
    return float(info.duration)


def model_size_from_torch(model) -> Tuple[Optional[int], Optional[float]]:
    if model is None:
        return None, None
    total_params = 0
    total_bytes = 0
    for p in model.parameters():
        total_params += int(p.numel())
        total_bytes += int(p.numel() * p.element_size())
    mb = total_bytes / (1024 * 1024)
    return total_params, mb


def load_transformers_model(model_id: str):
    from transformers import pipeline

    clf = pipeline("audio-classification", model=model_id)
    params, mem_mb = model_size_from_torch(clf.model)
    return clf, params, mem_mb


def predict_transformers(clf, audio_path: Path) -> Tuple[str, float]:
    import soundfile as sf

    wav, sr = sf.read(str(audio_path))
    if getattr(wav, "ndim", 1) > 1:
        wav = np.mean(wav, axis=1)
    preds = clf({"raw": wav, "sampling_rate": sr})
    if not preds:
        return "unknown", 0.0
    best = max(preds, key=lambda x: float(x.get("score", 0.0)))
    return str(best.get("label", "unknown")), float(best.get("score", 0.0))


def load_funasr_model(model_id: str):
    from funasr import AutoModel

    # disable updates to avoid side effects in benchmark runs
    model = AutoModel(model=model_id, disable_update=True)
    params, mem_mb = model_size_from_torch(getattr(model, "model", None))
    return model, params, mem_mb


def load_speechbrain_manual_model(model_id: str):
    """Load a SpeechBrain SER checkpoint without depending on SpeechBrain runtime."""
    import torch
    from transformers import Wav2Vec2Model

    snapshot_dir = resolve_hf_snapshot_dir(model_id)
    if snapshot_dir is None:
        raise FileNotFoundError(
            f"No local snapshot found for {model_id}. "
            "Download the repo first with huggingface_hub.hf_hub_download or hf_hub_download."
        )

    wav2vec2_ckpt = snapshot_dir / "wav2vec2.ckpt"
    head_ckpt = snapshot_dir / "model.ckpt"
    label_file = snapshot_dir / "label_encoder.txt"
    if not wav2vec2_ckpt.exists() or not head_ckpt.exists() or not label_file.exists():
        raise FileNotFoundError(
            f"SpeechBrain manual backend requires wav2vec2.ckpt, model.ckpt, and label_encoder.txt in {snapshot_dir}"
        )

    base = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    state = torch.load(wav2vec2_ckpt, map_location="cpu")
    renamed = {k.replace("model.", "", 1): v for k, v in state.items() if k.startswith("model.")}
    missing, unexpected = base.load_state_dict(renamed, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Failed to restore wav2vec2 backbone cleanly: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    head_state = torch.load(head_ckpt, map_location="cpu")
    head_weight = head_state.get("0.w.weight")
    if head_weight is None:
        raise KeyError("Expected key '0.w.weight' in SpeechBrain model.ckpt")

    head = torch.nn.Linear(head_weight.shape[1], head_weight.shape[0], bias=False)
    head.weight.data.copy_(head_weight)

    label_map: Dict[int, str] = {}
    for raw_line in label_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if "=>" not in line or "starting_index" in line:
            continue
        left, right = [x.strip() for x in line.split("=>", 1)]
        left = left.strip("'\"")
        try:
            idx = int(right)
        except ValueError:
            continue
        label_map[idx] = left

    params = sum(int(p.numel()) for p in base.parameters()) + sum(int(p.numel()) for p in head.parameters())
    mem_bytes = sum(int(p.numel() * p.element_size()) for p in base.parameters()) + sum(
        int(p.numel() * p.element_size()) for p in head.parameters()
    )
    mem_mb = mem_bytes / (1024 * 1024)

    base.eval()
    head.eval()
    return {
        "backbone": base,
        "head": head,
        "label_map": label_map,
    }, params, mem_mb


def parse_funasr_result(output) -> Tuple[str, float]:
    if isinstance(output, list) and output:
        first = output[0]
    else:
        first = output

    if isinstance(first, dict):
        labels = first.get("labels")
        scores = first.get("scores")
        if isinstance(labels, list) and isinstance(scores, list) and labels and len(labels) == len(scores):
            best_idx = int(np.argmax(np.asarray(scores, dtype=float)))
            return str(labels[best_idx]), float(scores[best_idx])
        # Keep compatibility with different SER heads.
        for key in ("emotion", "label", "text"):
            if key in first:
                label = str(first[key])
                score = float(first.get("score", first.get("confidence", 0.0)))
                return label, score

    return str(first), 0.0


def predict_funasr(model, audio_path: Path) -> Tuple[str, float]:
    output = model.generate(input=str(audio_path))
    return parse_funasr_result(output)


def predict_speechbrain_manual(model_bundle, audio_path: Path) -> Tuple[str, float]:
    import torch
    import torchaudio

    waveform, sr = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    inputs = waveform.squeeze(0).unsqueeze(0)
    with torch.no_grad():
        outputs = model_bundle["backbone"](inputs)
        emb = outputs.last_hidden_state.mean(dim=1)
        logits = model_bundle["head"](emb)
        probs = logits.softmax(dim=-1)
        score, index = torch.max(probs, dim=-1)

    idx = int(index.item())
    label = model_bundle["label_map"].get(idx, str(idx))
    return label, float(score.item())


def normalize_label(label: str) -> str:
    s = str(label).strip().lower()
    mapping = {
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "angry": "angry",
    }
    return mapping.get(s, s)


def map_model_label(pred_raw: str, model_name: str, backend: str) -> Optional[str]:
    s = str(pred_raw).strip()
    sl = s.lower()
    name = model_name.lower()

    # transformers / SUPERB style labels
    abbrev_mapping = {
        "neu": "neutral",
        "neutral": "neutral",
        "calm": "neutral",
        "hap": "happy",
        "happy": "happy",
        "sad": "sad",
        "ang": "angry",
        "angry": "angry",
    }
    if sl in abbrev_mapping:
        return abbrev_mapping[sl]

    # emotion2vec labels often look like "中立/neutral"
    if "/" in s:
        tail = s.split("/")[-1].strip().lower()
        if tail in {"neutral", "happy", "sad", "angry"}:
            return tail
        if tail in {"disgusted", "fearful", "surprised", "other", "<unk>"}:
            return None

    # SenseVoice output includes tokens like <|NEUTRAL|>
    if "<|neutral|>" in sl:
        return "neutral"
    if "<|happy|>" in sl:
        return "happy"
    if "<|sad|>" in sl:
        return "sad"
    if "<|angry|>" in sl:
        return "angry"

    # Some outputs may be serialized dict strings if older runs leaked them
    if sl.startswith("{") and "'labels'" in sl and "'scores'" in sl:
        try:
            # best-effort only for compact dicts without ndarray payload
            cleaned = s.split("'feats':")[0].rstrip(", ") + "}"
            obj = ast.literal_eval(cleaned)
            labels = obj.get("labels", [])
            scores = obj.get("scores", [])
            if labels and scores and len(labels) == len(scores):
                best_idx = int(np.argmax(np.asarray(scores, dtype=float)))
                return map_model_label(str(labels[best_idx]), model_name, backend)
        except Exception:
            return None

    if name == "sensevoice_small":
        if "neutral" in sl:
            return "neutral"
        if "happy" in sl:
            return "happy"
        if "sad" in sl:
            return "sad"
        if "angry" in sl:
            return "angry"

    return None


def calc_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, object]:
    if not y_true:
        return {"accuracy": 0.0, "f1_macro": 0.0, "f1_per_class": {}}
    from sklearn.metrics import accuracy_score, f1_score

    labels = sorted(set(y_true) | set(y_pred))
    class_f1 = f1_score(y_true, y_pred, average=None, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_per_class": {label: round(float(score), 6) for label, score in zip(labels, class_f1)},
    }


def benchmark_one_model(
    spec: ModelSpec,
    audio_rows: List[Dict[str, str]],
    durations: Dict[str, float],
) -> Dict[str, object]:
    t_load0 = time.perf_counter()
    backend_error = ""
    model_obj = None
    params = None
    mem_mb = None

    try:
        if spec.backend == "transformers":
            model_obj, params, mem_mb = load_transformers_model(spec.model_id)
        elif spec.backend == "funasr":
            model_obj, params, mem_mb = load_funasr_model(spec.model_id)
        elif spec.backend == "speechbrain_manual":
            model_obj, params, mem_mb = load_speechbrain_manual_model(spec.model_id)
        else:
            raise ValueError(f"Unsupported backend: {spec.backend}")
    except Exception as e:
        backend_error = f"load_failed: {e}"
    load_seconds = time.perf_counter() - t_load0

    file_results = []
    infer_seconds_total = 0.0
    audio_seconds_total = 0.0
    y_true: List[str] = []
    y_pred: List[str] = []

    if not backend_error:
        for row in audio_rows:
            ap = Path(row["wav_path"])
            t0 = time.perf_counter()
            try:
                if spec.backend == "transformers":
                    label, score = predict_transformers(model_obj, ap)
                elif spec.backend == "speechbrain_manual":
                    label, score = predict_speechbrain_manual(model_obj, ap)
                else:
                    label, score = predict_funasr(model_obj, ap)
                err = ""
            except Exception as e:
                label, score = "error", 0.0
                err = str(e)
            t1 = time.perf_counter()
            infer_t = t1 - t0
            dur = durations[str(ap)]
            infer_seconds_total += infer_t
            audio_seconds_total += dur
            pred_eval = map_model_label(label, spec.name, spec.backend)
            label_true = normalize_label(row.get("label_eval", ""))
            if label_true and pred_eval:
                y_true.append(label_true)
                y_pred.append(pred_eval)
            file_results.append(
                {
                    "utt_id": row.get("utt_id", ap.stem),
                    "audio_path": str(ap),
                    "audio_seconds": round(dur, 4),
                    "infer_seconds": round(infer_t, 4),
                    "rtf": round(infer_t / max(dur, 1e-6), 4),
                    "label_true": label_true,
                    "label_raw": row.get("label_raw", ""),
                    "pred_raw": label,
                    "pred_eval": pred_eval,
                    "pred_score": round(float(score), 6),
                    "error": err,
                }
            )

    n = len(audio_rows)
    avg_infer = infer_seconds_total / max(n, 1)
    fps = n / max(infer_seconds_total, 1e-6)
    rtf = infer_seconds_total / max(audio_seconds_total, 1e-6)
    metrics = calc_metrics(y_true, y_pred)

    return {
        "model_name": spec.name,
        "backend": spec.backend,
        "model_id": spec.model_id,
        "status": "ok" if not backend_error else "failed",
        "error": backend_error,
        "load_seconds": round(load_seconds, 4),
        "param_count": params,
        "param_memory_mb": None if mem_mb is None else round(mem_mb, 3),
        "num_samples": n,
        "num_valid_predictions": len(y_true),
        "valid_prediction_rate": round(len(y_true) / max(n, 1), 6),
        "total_audio_seconds": round(audio_seconds_total, 4),
        "total_infer_seconds": round(infer_seconds_total, 4),
        "avg_infer_seconds_per_sample": round(avg_infer, 4),
        "files_per_second": round(fps, 4),
        "rtf_total": round(rtf, 4),
        "accuracy": round(metrics["accuracy"], 6),
        "f1_macro": round(metrics["f1_macro"], 6),
        "f1_per_class": metrics["f1_per_class"],
        "file_results": file_results,
    }


def write_csv(summary_rows: List[Dict[str, object]], save_csv: Path) -> None:
    save_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "model_name",
        "backend",
        "model_id",
        "status",
        "error",
        "param_count",
        "param_memory_mb",
        "load_seconds",
        "num_samples",
        "num_valid_predictions",
        "valid_prediction_rate",
        "total_audio_seconds",
        "total_infer_seconds",
        "avg_infer_seconds_per_sample",
        "files_per_second",
        "rtf_total",
        "accuracy",
        "f1_macro",
        "f1_per_class",
    ]
    with save_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: r.get(k, "") for k in keys})


def parse_model_specs(raw: str) -> List[ModelSpec]:
    """
    JSON format:
    [
      {"name":"xxx","backend":"transformers","model_id":"superb/wav2vec2-base-superb-er"},
      {"name":"yyy","backend":"funasr","model_id":"iic/emotion2vec_plus_base"}
    ]
    """
    if not raw.strip():
        return DEFAULT_MODELS
    data = json.loads(raw)
    specs = []
    for item in data:
        specs.append(ModelSpec(item["name"], item["backend"], item["model_id"]))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser("Benchmark multiple SER models on the same audio set.")
    parser.add_argument(
        "--audio-csv",
        type=str,
        default="datasets/emotiontalk/manifests/audio_emotiontalk_4class_test.csv",
        help="CSV that contains audio paths (column: wav_path/audio_path/path).",
    )
    parser.add_argument(
        "--max-csv-files",
        type=int,
        default=0,
        help="Maximum number of audio files loaded from --audio-csv. Set <=0 for no limit.",
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default="datasets/iemocap/raw/Session5/dialog/wav",
        help="Directory that contains benchmark audio files (used when --audio-csv is empty).",
    )
    parser.add_argument(
        "--models-json",
        type=str,
        default="",
        help="Optional JSON string to override model list.",
    )
    parser.add_argument("--out-dir", type=str, default="experiments/audio/benchmark")
    args = parser.parse_args()

    audio_csv = Path(args.audio_csv) if str(args.audio_csv).strip() else None
    audio_dir = Path(args.audio_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if audio_csv is not None:
        audio_rows = read_audio_rows_from_csv(audio_csv)
        if args.max_csv_files > 0:
            audio_rows = audio_rows[: args.max_csv_files]
        source_desc = f"csv={audio_csv.resolve()}"
    else:
        if not audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {audio_dir.resolve()}")
        audio_rows = [{"utt_id": p.stem, "wav_path": str(p), "label_raw": "", "label_eval": "", "split": "", "dataset_name": ""} for p in get_audio_files(audio_dir)]
        source_desc = f"audio_dir={audio_dir.resolve()}"
    if len(audio_rows) == 0:
        raise RuntimeError(f"No audio files found from {source_desc}")

    audio_files = [Path(r["wav_path"]) for r in audio_rows]
    missing_files = [p for p in audio_files if not p.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} audio files listed but not found, first one: {missing_files[0]}"
        )

    durations = {}
    for ap in audio_files:
        durations[str(ap)] = get_audio_duration_seconds(ap)

    specs = parse_model_specs(args.models_json)
    all_results = []
    for spec in specs:
        print(f"[Benchmark] {spec.name} ({spec.backend}) ...")
        res = benchmark_one_model(spec, audio_rows, durations)
        all_results.append(res)
        print(
            f"  status={res['status']}, files/s={res['files_per_second']}, "
            f"valid_rate={res['valid_prediction_rate']}, "
            f"acc={res['accuracy']}, f1={res['f1_macro']}"
        )

    summary_csv = out_dir / "emotiontalk_audio_benchmark_summary.csv"
    detail_json = out_dir / "emotiontalk_audio_benchmark_details.json"
    write_csv(all_results, summary_csv)
    detail_json.write_text(
        json.dumps(
            {
                "audio_source": source_desc,
                "num_audio_files": len(audio_rows),
                "models": [r["model_name"] for r in all_results],
                "results": all_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved summary: {summary_csv.resolve()}")
    print(f"Saved details: {detail_json.resolve()}")


if __name__ == "__main__":
    main()
