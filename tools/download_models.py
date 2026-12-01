"""Explicit, inbound-only model preparation. The desktop app never downloads."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")


def main():
    from huggingface_hub import HfApi, snapshot_download
    spec = json.loads((ROOT / "config/models.json").read_text(encoding="utf-8"))
    lock_path = ROOT / "config/models.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    for role, item in spec.items():
        previous = lock.get(role, {})
        revision = previous["revision"] if previous.get("repo_id") == item["repo_id"] else "main"
        info = HfApi(token=False).model_info(item["repo_id"], revision=revision)
        names = {f.rfilename for f in info.siblings}
        if "model.safetensors" not in names:
            raise RuntimeError(f"No single safetensors weights: {item['repo_id']}")
        patterns = ["model.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken", "README.md", "LICENSE*"]
        destination = ROOT / "models" / role
        print(f"Downloading {role}: {item['repo_id']} @ {info.sha}", flush=True)
        snapshot_download(item["repo_id"], revision=info.sha, local_dir=destination,
                          allow_patterns=patterns, token=False, max_workers=4)
        files = {}
        for path in sorted(destination.iterdir()):
            if path.is_file():
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                files[path.name] = {"bytes": path.stat().st_size, "sha256": digest}
        lock[role] = {**item, "revision": info.sha, "files": files}
        lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Prepared locally. No training performed.", flush=True)


if __name__ == "__main__":
    main()
