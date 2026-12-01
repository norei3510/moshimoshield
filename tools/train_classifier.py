"""Fine-tune a Japanese BERT on warning windows with a plain PyTorch loop.

No Hugging Face ``Trainer`` and no ``accelerate``.  ``moshimoshield.engine``
is deliberately not imported because it forces offline Hugging Face settings.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import sys
import time

# The university server has TensorFlow installed; importing it crashes this process.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # package import (``python -m tools.train_classifier``)
    from tools.folds import (
        TARGETS,
        build_folds,
        call_records,
        load_manifest,
        load_windows,
        split_by_call,
        training_pool,
        training_windows,
        windows_for_call_ids,
    )
except ImportError:  # direct script execution
    from folds import (
        TARGETS,
        build_folds,
        call_records,
        load_manifest,
        load_windows,
        split_by_call,
        training_pool,
        training_windows,
        windows_for_call_ids,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode(tokenizer, texts, max_length: int):
    import torch

    chunks_ids = []
    chunks_mask = []
    batch = 64
    for start in range(0, len(texts), batch):
        encoded = tokenizer(
            texts[start : start + batch],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        chunks_ids.append(encoded["input_ids"])
        chunks_mask.append(encoded["attention_mask"])
    if not chunks_ids:
        return torch.empty((0, max_length), dtype=torch.long), torch.empty(
            (0, max_length), dtype=torch.long
        )
    return torch.cat(chunks_ids), torch.cat(chunks_mask)


def _loader(input_ids, attention_mask, labels, batch_size: int, shuffle: bool):
    from torch.utils.data import DataLoader, TensorDataset

    if labels is None:
        dataset = TensorDataset(input_ids, attention_mask)
    else:
        dataset = TensorDataset(input_ids, attention_mask, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _amp_context(use_fp16: bool):
    if not use_fp16:
        return nullcontext()
    import torch

    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _train_model(
    model,
    tokenizer,
    windows,
    args,
    device,
    use_fp16: bool,
    scaler,
):
    import torch
    from transformers import get_linear_schedule_with_warmup

    texts = [str(window.get("text", "")) for window in windows]
    labels = torch.tensor([TARGETS[window["label"]] for window in windows], dtype=torch.long)
    input_ids, attention_mask = _encode(tokenizer, texts, args.max_length)
    loader = _loader(input_ids, attention_mask, labels, args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    total_steps = max(1, total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    epoch_losses: list[float] = []
    global_step = 0
    model.train()
    for _epoch in range(args.epochs):
        total_loss = 0.0
        batch_count = 0
        for batch in loader:
            if args.max_steps and global_step >= args.max_steps:
                break
            input_ids_batch = batch[0].to(device)
            mask_batch = batch[1].to(device)
            label_batch = batch[2].to(device)
            optimizer.zero_grad(set_to_none=True)
            with _amp_context(use_fp16):
                outputs = model(
                    input_ids=input_ids_batch,
                    attention_mask=mask_batch,
                    labels=label_batch,
                )
                loss = outputs.loss
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach()) * len(label_batch)
            batch_count += len(label_batch)
            global_step += 1
        if batch_count:
            epoch_losses.append(total_loss / batch_count)
        if args.max_steps and global_step >= args.max_steps:
            break
    return epoch_losses, global_step


def _predict(model, tokenizer, windows, args, device, use_fp16: bool):
    import torch

    if not windows:
        return []
    texts = [str(window.get("text", "")) for window in windows]
    input_ids, attention_mask = _encode(tokenizer, texts, args.max_length)
    loader = _loader(input_ids, attention_mask, None, args.batch_size, shuffle=False)
    scores: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            with _amp_context(use_fp16):
                logits = model(
                    input_ids=batch[0].to(device),
                    attention_mask=batch[1].to(device),
                ).logits
            probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
            scores.extend(float(value) for value in probabilities.cpu())
    return scores


def _save_and_verify(model, tokenizer, output_dir: Path, args, device, use_fp16: bool, text: str) -> bool:
    import torch

    save_dir = output_dir / "model"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    reloaded = AutoModelForSequenceClassification.from_pretrained(save_dir)
    reloaded.to(device)
    reloaded.eval()
    reloaded_tokenizer = AutoTokenizer.from_pretrained(save_dir)
    reloaded_tokenizer.truncation_side = "left"
    encoded = reloaded_tokenizer(
        [text],
        padding="max_length",
        truncation=True,
        max_length=min(args.max_length, 32),
        return_tensors="pt",
    )
    with torch.no_grad():
        with _amp_context(use_fp16):
            logits = reloaded(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            ).logits
    if tuple(logits.shape) != (1, 2):
        raise RuntimeError(f"保存モデルの推論形状が不正です: {tuple(logits.shape)}")
    return True


def extra_label(path: str) -> str:
    """Name an extra window file by its folder: work/asr/phone/windows.jsonl -> phone."""
    return Path(path).parent.name


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _write_predictions(path: Path, windows, scores) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for window, score in zip(windows, scores):
            entry = dict(window)
            entry["score"] = float(score)
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return len(scores)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, help="window JSONL")
    parser.add_argument("--manifest", required=True, help="manifest-v0.json")
    parser.add_argument(
        "--model", default="tohoku-nlp/bert-base-japanese-v3", help="HF model id"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fold", choices=("0", "1", "2", "all"), required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--final", action="store_true", help="predict test windows after --fold all"
    )
    parser.add_argument(
        "--extra-train",
        nargs="*",
        default=[],
        help="add these dev window files, e.g. recognized text, to the training set",
    )
    parser.add_argument(
        "--extra-windows",
        nargs="*",
        default=[],
        help="also predict these window files for the held-out calls of --fold k",
    )
    args = parser.parse_args(argv)

    if args.final and args.fold != "all":
        parser.error("--final は --fold all と一緒に使ってください")
    if args.extra_windows and args.fold == "all":
        parser.error("--extra-windows は --fold 0,1,2 と一緒に使ってください")
    if not 0 < args.max_length:
        parser.error("--max-length は1以上にしてください")

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    started = time.perf_counter()
    _set_seed(args.seed)

    use_fp16 = bool(args.fp16)
    if use_fp16 and not torch.cuda.is_available():
        print("--fp16 にはCUDAが必要です", file=sys.stderr)
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        windows = load_windows(args.windows)
        manifest = load_manifest(args.manifest)
        splits = split_by_call(manifest)
    except (OSError, ValueError) as exc:
        print(f"読み込みエラー: {exc}", file=sys.stderr)
        return 1

    dev_windows = [w for w in windows if splits.get(w.get("call_id")) == "dev"]
    test_windows = [w for w in windows if splits.get(w.get("call_id")) == "test"]
    if not dev_windows:
        print("dev の窓がありません", file=sys.stderr)
        return 1

    extra_train = [
        window
        for path in args.extra_train
        for window in load_windows(path)
        if splits.get(window.get("call_id")) == "dev"
    ]

    if args.fold == "all":
        train_windows = training_windows(dev_windows + extra_train)
        predict_windows = test_windows if args.final else []
        if args.final and not test_windows:
            print("test の窓がありません", file=sys.stderr)
            return 1
    else:
        fold_index = int(args.fold)
        records = call_records(dev_windows)
        folds = build_folds(records, manifest)
        if fold_index >= len(folds):
            print(f"fold {fold_index} がありません", file=sys.stderr)
            return 1
        fold = folds[fold_index]
        train_windows = training_pool(dev_windows, extra_train, fold.train_call_ids)
        predict_windows = windows_for_call_ids(dev_windows, fold.valid_call_ids)
    if not train_windows:
        print("学習窓がありません", file=sys.stderr)
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Keep the newest utterances when a window exceeds max_length.
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model_commit = getattr(model.config, "_commit_hash", None)
    if model_commit is None:
        model_commit = tokenizer.init_kwargs.get("_commit_hash")

    scaler = None
    if use_fp16:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:  # older torch
            scaler = torch.cuda.amp.GradScaler(enabled=True)

    epoch_losses, steps = _train_model(
        model, tokenizer, train_windows, args, device, use_fp16, scaler
    )

    prediction_count = 0
    if predict_windows:
        scores = _predict(model, tokenizer, predict_windows, args, device, use_fp16)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prediction_count = _write_predictions(
            output_dir / "predictions.jsonl", predict_windows, scores
        )
        valid_ids = {window["call_id"] for window in predict_windows}
        for extra in args.extra_windows:
            rows = [w for w in load_windows(extra) if w.get("call_id") in valid_ids]
            extra_scores = (
                _predict(model, tokenizer, rows, args, device, use_fp16) if rows else []
            )
            _write_predictions(
                output_dir / f"predictions-{extra_label(extra)}.jsonl", rows, extra_scores
            )

    saved_model_verified = False
    if args.fold == "all":
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        verification_text = str(train_windows[0].get("text", ""))
        saved_model_verified = _save_and_verify(
            model,
            tokenizer,
            output_dir,
            args,
            device,
            use_fp16,
            verification_text,
        )

    max_gpu_memory_mb = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        max_gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    run = {
        "args": vars(args),
        "device": str(device),
        "train_windows": len(train_windows),
        "predict_windows": prediction_count,
        "epoch_losses": epoch_losses,
        "optimizer_steps": steps,
        "duration_seconds": time.perf_counter() - started,
        "max_gpu_memory_mb": max_gpu_memory_mb,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_commit": model_commit,
        "saved_model_verified": saved_model_verified,
        "seed": args.seed,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run.json", run)
    print(
        f"fold {args.fold}: 学習 {len(train_windows)} 窓, "
        f"予測 {prediction_count} 窓, 損失 {epoch_losses}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
