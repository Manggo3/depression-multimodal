import argparse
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
    backend: str  # "transformers" | "funasr"
    model_id: str


DEFAULT_MODELS: List[ModelSpec] = [
    ModelSpec("emotion2vec_plus_base", "funasr", "iic/emotion2vec_plus_base"),
    ModelSpec("emotion2vec_plus_large", "funasr", "iic/emotion2vec_plus_large"),
    ModelSpec("sensevoice_small", "funasr", "iic/SenseVoiceSmall"),
    ModelSpec("superb_wav2vec2_er", "transformers", "superb/wav2vec2-base-superb-er"),
]


def get_audio_files(audio_dir: Path) -> List[Path]:
    exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    files = [p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)


def get_audio_files_from_csv(csv_path: Path) -> List[Path]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Audio csv not found: {csv_path.resolve()}")
    files: List[Path] = []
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
            files.append(ap)
    return sorted(files)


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
    preds = clf(str(audio_path))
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


def parse_funasr_result(output) -> Tuple[str, float]:
    if isinstance(output, list) and output:
        first = output[0]
    else:
        first = output

    if isinstance(first, dict):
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


def benchmark_one_model(
    spec: ModelSpec,
    audio_files: List[Path],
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
        else:
            raise ValueError(f"Unsupported backend: {spec.backend}")
    except Exception as e:
        backend_error = f"load_failed: {e}"
    load_seconds = time.perf_counter() - t_load0

    file_results = []
    infer_seconds_total = 0.0
    audio_seconds_total = 0.0

    if not backend_error:
        for ap in audio_files:
            t0 = time.perf_counter()
            try:
                if spec.backend == "transformers":
                    label, score = predict_transformers(model_obj, ap)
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
            file_results.append(
                {
                    "audio_path": str(ap),
                    "audio_seconds": round(dur, 4),
                    "infer_seconds": round(infer_t, 4),
                    "rtf": round(infer_t / max(dur, 1e-6), 4),
                    "pred_label": label,
                    "pred_score": round(float(score), 6),
                    "error": err,
                }
            )

    avg_infer = infer_seconds_total / max(len(audio_files), 1)
    fps = len(audio_files) / max(infer_seconds_total, 1e-6)
    rtf = infer_seconds_total / max(audio_seconds_total, 1e-6)

    return {
        "model_name": spec.name,
        "backend": spec.backend,
        "model_id": spec.model_id,
        "status": "ok" if not backend_error else "failed",
        "error": backend_error,
        "load_seconds": round(load_seconds, 4),
        "param_count": params,
        "param_memory_mb": None if mem_mb is None else round(mem_mb, 3),
        "num_files": len(audio_files),
        "total_audio_seconds": round(audio_seconds_total, 4),
        "total_infer_seconds": round(infer_seconds_total, 4),
        "avg_infer_seconds_per_file": round(avg_infer, 4),
        "files_per_second": round(fps, 4),
        "rtf_total": round(rtf, 4),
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
        "num_files",
        "total_audio_seconds",
        "total_infer_seconds",
        "avg_infer_seconds_per_file",
        "files_per_second",
        "rtf_total",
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
        default="datasets/iemocap/manifests/audio_session5.csv",
        help="CSV that contains audio paths (column: wav_path/audio_path/path).",
    )
    parser.add_argument(
        "--max-csv-files",
        type=int,
        default=300,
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
        audio_files = get_audio_files_from_csv(audio_csv)
        if args.max_csv_files > 0:
            audio_files = audio_files[: args.max_csv_files]
        source_desc = f"csv={audio_csv.resolve()}"
    else:
        if not audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {audio_dir.resolve()}")
        audio_files = get_audio_files(audio_dir)
        source_desc = f"audio_dir={audio_dir.resolve()}"
    if len(audio_files) == 0:
        raise RuntimeError(f"No audio files found from {source_desc}")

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
        res = benchmark_one_model(spec, audio_files, durations)
        all_results.append(res)
        print(f"  status={res['status']}, infer={res['total_infer_seconds']}s, rtf={res['rtf_total']}")

    summary_csv = out_dir / "ser_benchmark_summary.csv"
    detail_json = out_dir / "ser_benchmark_details.json"
    write_csv(all_results, summary_csv)
    detail_json.write_text(
        json.dumps(
            {
                "audio_source": source_desc,
                "num_audio_files": len(audio_files),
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
