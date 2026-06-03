import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import httpx

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from huggingface_hub import HfApi


MODEL_SPECS = [
    {"name": "erlangshen_110m", "repo_id": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"},
    {"name": "erlangshen_330m", "repo_id": "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment"},
    {"name": "uer_jd_binary", "repo_id": "uer/roberta-base-finetuned-jd-binary-chinese"},
    {"name": "uer_dianping", "repo_id": "uer/roberta-base-finetuned-dianping-chinese"},
    {"name": "uer_jd_full", "repo_id": "uer/roberta-base-finetuned-jd-full-chinese"},
    {"name": "wjl110_emotion_classifier", "repo_id": "WJL110/emotion-classifier"},
    {"name": "johnson8187_chinese_emotion", "repo_id": "Johnson8187/Chinese-Emotion"},
]

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "vocab.txt",
    "merges.txt",
]
CONFIG_FILES = ["config.json", "generation_config.json"]
WEIGHT_PRIORITY = ["pytorch_model.bin", "model.safetensors", "tf_model.h5", "flax_model.msgpack"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Download text benchmark model files via direct HF resolve URLs.")
    parser.add_argument(
        "--out-root",
        type=str,
        default="datasets/hf_model_cache/text",
    )
    parser.add_argument("--model-name", type=str, default="", help="Optional single model name from MODEL_SPECS.")
    return parser.parse_args()


def choose_files(repo_id: str, api: HfApi) -> List[str]:
    info = api.model_info(repo_id)
    available = {s.rfilename for s in info.siblings}
    files: List[str] = []
    for f in CONFIG_FILES:
        if f in available:
            files.append(f)
    for f in TOKENIZER_FILES:
        if f in available and f not in files:
            files.append(f)
    for f in WEIGHT_PRIORITY:
        if f in available:
            files.append(f)
            break
    return files


def fetch_size(client: httpx.Client, url: str) -> int:
    r = client.get(url, headers={"Range": "bytes=0-0"})
    r.raise_for_status()
    cr = r.headers.get("content-range", "")
    if "/" not in cr:
        raise RuntimeError(f"Missing content-range for {url}")
    return int(cr.rsplit("/", 1)[-1])


def download_file(client: httpx.Client, url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = fetch_size(client, url)
    done = out_path.stat().st_size if out_path.exists() else 0
    if done == total:
        print(f"[SKIP] {out_path.name} already complete: {total}")
        return

    retries = 0
    while done < total:
        headers = {"Range": f"bytes={done}-"} if done > 0 else {}
        mode = "ab" if done > 0 else "wb"
        print(f"[GET] {out_path.name} {done}/{total}")
        try:
            with client.stream("GET", url, headers=headers) as r:
                r.raise_for_status()
                with out_path.open(mode) as f:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
            retries = 0
        except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ConnectError) as e:
            retries += 1
            if retries > 50:
                raise
            print(f"[RETRY] {out_path.name} err={type(e).__name__} retries={retries}")
            time.sleep(min(5 * retries, 30))
            if out_path.exists():
                done = out_path.stat().st_size
            continue

    print(f"[DONE] {out_path.name} {done} bytes")


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root).expanduser().resolve()
    api = HfApi()
    targets = MODEL_SPECS
    if args.model_name:
        targets = [x for x in MODEL_SPECS if x["name"] == args.model_name]
        if not targets:
            raise RuntimeError(f"Unknown model name: {args.model_name}")

    with httpx.Client(follow_redirects=True, timeout=None) as client:
        for spec in targets:
            repo_id = spec["repo_id"]
            model_dir = out_root / repo_id.replace("/", "__")
            files = choose_files(repo_id, api)
            if not files:
                raise RuntimeError(f"No downloadable files chosen for {repo_id}")
            meta = {"repo_id": repo_id, "files": files}
            (model_dir / "download_meta.json").parent.mkdir(parents=True, exist_ok=True)
            (model_dir / "download_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[MODEL] {repo_id} -> {model_dir}")
            for fname in files:
                url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
                download_file(client, url, model_dir / fname)


if __name__ == "__main__":
    main()
