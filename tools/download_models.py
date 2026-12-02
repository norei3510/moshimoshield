"""Explicit, inbound-only preparation and verification for local models and runtime."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

SNAPSHOT_PATTERNS = [
    "model.safetensors",
    "*.json",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "README.md",
    "LICENSE*",
]
_CHUNK_BYTES = 1024 * 1024
_USER_AGENT = "moshimoshield-download-models"


def current_platform_tag() -> str:
    """Return a normalized platform identifier such as 'win-x64'."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows" and machine in ("amd64", "x86_64"):
        return "win-x64"
    return f"{system}-{machine}"


def select_roles(
    spec: dict[str, dict],
    *,
    with_nli: bool = False,
    only: Sequence[str] | None = None,
) -> list[str]:
    """Resolve target role names from config/models.json."""
    if only is not None:
        unknown = [role for role in only if role not in spec]
        if unknown:
            raise ValueError(f"Unknown role(s): {', '.join(unknown)}")
        return list(dict.fromkeys(only))
    return [
        role
        for role, item in spec.items()
        if item.get("default", True) or (with_nli and role == "classifier")
    ]


def sha256_file(path: Path) -> tuple[int, str]:
    """Return (byte_size, sha256_hex) for a regular file."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return path.stat().st_size, digest


def verify_file(
    path: Path,
    expected_bytes: int | None,
    expected_sha256: str | None,
) -> tuple[bool, str]:
    """Verify existence, byte size, and SHA-256 checksum of one file."""
    if not path.is_file():
        return False, f"missing file: {path}"
    actual_bytes, actual_sha256 = sha256_file(path)
    if expected_bytes is not None and actual_bytes != expected_bytes:
        return (
            False,
            f"size mismatch for {path.name}: expected {expected_bytes}, got {actual_bytes}",
        )
    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        return (
            False,
            f"sha256 mismatch for {path.name}: expected {expected_sha256}, got {actual_sha256}",
        )
    return True, "ok"


def _validate_relative_entry_path(raw_name: str) -> list[str]:
    """Validate an archive or lockfile relative path and return safe path parts."""
    if not raw_name or raw_name.startswith(("/", "\\")) or ":" in raw_name:
        raise ValueError(f"Unsafe relative path: {raw_name!r}")
    win_path = PureWindowsPath(raw_name)
    posix_path = PurePosixPath(raw_name)
    if win_path.drive or win_path.is_absolute() or posix_path.is_absolute():
        raise ValueError(f"Unsafe absolute path: {raw_name!r}")
    parts = [part for part in raw_name.replace("\\", "/").split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(f"Unsafe path traversal: {raw_name!r}")
    return parts


def verify_dir_files(dest: Path, expected_files: dict[str, dict]) -> tuple[bool, str]:
    """Verify every expected relative file under dest against its locked metadata."""
    if not dest.is_dir():
        return False, f"missing directory: {dest}"
    if not expected_files:
        return False, f"no locked files specified for {dest}"
    resolved_dest = dest.resolve()
    for rel_name, meta in expected_files.items():
        try:
            parts = _validate_relative_entry_path(rel_name)
        except ValueError as exc:
            return False, str(exc)
        target = resolved_dest.joinpath(*parts)
        try:
            resolved_target = target.resolve()
        except OSError as exc:
            return False, f"cannot resolve {target}: {exc}"
        if not resolved_target.is_relative_to(resolved_dest):
            return False, f"path escapes destination: {rel_name!r}"
        ok, reason = verify_file(
            resolved_target,
            meta.get("bytes"),
            meta.get("sha256"),
        )
        if not ok:
            return False, reason
    return True, "ok"


def collect_dir_hashes(dest: Path, *, recursive: bool = True) -> dict[str, dict]:
    """Collect byte size and SHA-256 digests for files inside dest, skipping .cache."""
    files: dict[str, dict] = {}
    if not dest.is_dir():
        return files
    candidates = sorted(dest.rglob("*")) if recursive else sorted(dest.iterdir())
    for path in candidates:
        if not path.is_file():
            continue
        rel_parts = path.relative_to(dest).parts
        if ".cache" in rel_parts:
            continue
        size, digest = sha256_file(path)
        files[path.relative_to(dest).as_posix()] = {
            "bytes": size,
            "sha256": digest,
        }
    return files


def safe_extract_zip(archive_path: Path, staging_dir: Path) -> None:
    """Safely extract archive_path into staging_dir, blocking path traversal and symlinks."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    resolved_staging = staging_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Refusing symlink in zip archive: {info.filename!r}")
            raw_name = info.filename
            if info.is_dir():
                cleaned = raw_name.rstrip("/\\")
                if not cleaned:
                    continue
                parts = _validate_relative_entry_path(cleaned)
                target_dir = resolved_staging.joinpath(*parts)
                if not target_dir.resolve().is_relative_to(resolved_staging):
                    raise ValueError(f"Zip directory escapes staging: {raw_name!r}")
                target_dir.mkdir(parents=True, exist_ok=True)
                continue
            parts = _validate_relative_entry_path(raw_name)
            target = resolved_staging.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.resolve().is_relative_to(resolved_staging):
                raise ValueError(f"Zip entry escapes staging: {raw_name!r}")
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_BYTES)


def replace_directory(staging_dir: Path, dest: Path) -> None:
    """Swap staging_dir into dest via a sibling backup directory."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            staging_dir.rename(dest)
        except PermissionError as exc:
            raise PermissionError(
                f"{dest} を配置できません。llama-server.exe が起動中の可能性があります。"
                f"アプリを終了してから再実行してください。({exc})"
            ) from exc
        return

    backup = dest.parent / f".{dest.name}.bak-{uuid.uuid4().hex[:8]}"
    try:
        dest.rename(backup)
    except PermissionError as exc:
        raise PermissionError(
            f"{dest} を更新できません。llama-server.exe が起動中の可能性があります。"
            f"アプリを終了してから再実行してください。({exc})"
        ) from exc

    try:
        staging_dir.rename(dest)
    except BaseException as exc:
        try:
            if not dest.exists() and backup.exists():
                backup.rename(dest)
        except OSError:
            pass
        if isinstance(exc, PermissionError):
            raise PermissionError(
                f"{dest} を更新できません。llama-server.exe が起動中の可能性があります。"
                f"アプリを終了してから再実行してください。({exc})"
            ) from exc
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if urllib.parse.urlparse(resolved).scheme.lower() != "https":
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Refusing non-HTTPS redirect to {resolved!r}",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_https_file(url: str, dest_path: Path, *, timeout: float = 120.0) -> None:
    """Stream-download an HTTPS resource to dest_path, rejecting non-HTTPS URLs and redirects."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS URLs are allowed: {url!r}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with opener.open(request, timeout=timeout) as response, dest_path.open("wb") as out:
        total_header = response.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else None
        downloaded = 0
        next_report = 8 * _CHUNK_BYTES
        while True:
            chunk = response.read(_CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                if total_bytes:
                    pct = downloaded * 100.0 / total_bytes
                    print(
                        f"  downloaded {downloaded / 1_048_576:.1f} / "
                        f"{total_bytes / 1_048_576:.1f} MiB ({pct:.0f}%)",
                        flush=True,
                    )
                else:
                    print(f"  downloaded {downloaded / 1_048_576:.1f} MiB", flush=True)
                next_report += 8 * _CHUNK_BYTES


def _default_hf_api_cls():
    from huggingface_hub import HfApi

    return HfApi


def _default_snapshot_download(*args, **kwargs):
    from huggingface_hub import snapshot_download

    return snapshot_download(*args, **kwargs)


def _default_hf_hub_download(*args, **kwargs):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(*args, **kwargs)


def _prepare_hf_snapshot(
    role: str,
    item: dict,
    lock: dict,
    root: Path,
    *,
    check: bool,
    force: bool,
    update_lock: bool,
    snapshot_download_fn: Callable,
    hf_api_cls: Callable,
) -> tuple[bool, str, bool]:
    dest = root / item.get("dest", f"models/{role}")
    lock_entry = lock.get(role, {})
    locked_files = lock_entry.get("files") if isinstance(lock_entry, dict) else None
    has_locked_files = bool(locked_files) and lock_entry.get("repo_id") == item["repo_id"]

    if not force and has_locked_files:
        ok, reason = verify_dir_files(dest, locked_files)
        if ok:
            if update_lock:
                lock[role] = {
                    "repo_id": item["repo_id"],
                    "license": item.get("license", ""),
                    "revision": lock_entry.get("revision", item.get("revision", "main")),
                    "files": collect_dir_hashes(dest, recursive=False),
                }
                return True, f"Verified and lock refreshed: {role}", True
            print(f"Up to date: {role} ({item['repo_id']} -> {dest})", flush=True)
            return True, "up_to_date", False
        if check:
            return False, f"{role}: {reason}", False
    elif check:
        return False, f"{role}: missing lock files entry or directory ({dest})", False

    pinned_rev = item.get("revision") or (
        lock_entry.get("revision") if lock_entry.get("repo_id") == item["repo_id"] else None
    )
    if pinned_rev and pinned_rev != "main" and not update_lock:
        resolved_sha = pinned_rev
    else:
        api_rev = pinned_rev or "main"
        info = hf_api_cls(token=False).model_info(item["repo_id"], revision=api_rev)
        names = {f.rfilename for f in info.siblings}
        if "model.safetensors" not in names:
            raise RuntimeError(f"No single safetensors weights: {item['repo_id']}")
        resolved_sha = info.sha

    print(f"Downloading {role}: {item['repo_id']} @ {resolved_sha}", flush=True)
    snapshot_download_fn(
        item["repo_id"],
        revision=resolved_sha,
        local_dir=dest,
        allow_patterns=SNAPSHOT_PATTERNS,
        token=False,
        max_workers=4,
    )

    if update_lock or not has_locked_files:
        lock[role] = {
            "repo_id": item["repo_id"],
            "license": item.get("license", ""),
            "revision": resolved_sha,
            "files": collect_dir_hashes(dest, recursive=False),
        }
        return True, f"Downloaded and locked: {role}", True

    ok, reason = verify_dir_files(dest, locked_files)
    if not ok:
        raise RuntimeError(f"Verification failed after downloading {role}: {reason}")
    print(f"Verified: {role} -> {dest}", flush=True)
    return True, "downloaded", False


def _prepare_hf_file(
    role: str,
    item: dict,
    lock: dict,
    root: Path,
    *,
    check: bool,
    force: bool,
    update_lock: bool,
    hf_hub_download_fn: Callable,
) -> tuple[bool, str, bool]:
    dest = root / item["dest"]
    lock_entry = lock.get(role, {})
    has_lock = (
        isinstance(lock_entry, dict)
        and lock_entry.get("repo_id") == item["repo_id"]
        and lock_entry.get("filename") == item["filename"]
        and bool(lock_entry.get("sha256"))
    )
    expected_bytes = lock_entry.get("bytes") if has_lock else None
    expected_sha256 = lock_entry.get("sha256") if has_lock else None

    if not force and has_lock:
        ok, reason = verify_file(dest, expected_bytes, expected_sha256)
        if ok:
            if update_lock:
                actual_bytes, actual_sha256 = sha256_file(dest)
                lock[role] = {
                    "kind": "hf_file",
                    "repo_id": item["repo_id"],
                    "license": item.get("license", ""),
                    "revision": item.get("revision") or lock_entry.get("revision", "main"),
                    "filename": item["filename"],
                    "bytes": actual_bytes,
                    "sha256": actual_sha256,
                }
                return True, f"Verified and lock refreshed: {role}", True
            print(f"Up to date: {role} ({item['filename']} -> {dest})", flush=True)
            return True, "up_to_date", False
        if check:
            return False, f"{role}: {reason}", False
    elif check:
        return False, f"{role}: missing lock entry or file ({dest})", False

    revision = item.get("revision") or (lock_entry.get("revision") if has_lock else None) or "main"
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {role}: {item['repo_id']}/{item['filename']} @ {revision}", flush=True)
    downloaded = Path(
        hf_hub_download_fn(
            repo_id=item["repo_id"],
            filename=item["filename"],
            revision=revision,
            local_dir=dest.parent,
            token=False,
            force_download=force,
        )
    )
    if downloaded.resolve() != dest.resolve():
        shutil.move(str(downloaded), str(dest))

    if has_lock and not update_lock:
        ok, reason = verify_file(dest, expected_bytes, expected_sha256)
        if not ok:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Verification failed after downloading {role}: {reason}")
        print(f"Verified: {role} -> {dest}", flush=True)
        return True, "downloaded", False

    actual_bytes, actual_sha256 = sha256_file(dest)
    lock[role] = {
        "kind": "hf_file",
        "repo_id": item["repo_id"],
        "license": item.get("license", ""),
        "revision": revision,
        "filename": item["filename"],
        "bytes": actual_bytes,
        "sha256": actual_sha256,
    }
    return True, f"Downloaded and locked: {role}", True


def _prepare_github_release_zip(
    role: str,
    item: dict,
    lock: dict,
    root: Path,
    *,
    check: bool,
    force: bool,
    update_lock: bool,
    download_url_fn: Callable[[str, Path], None],
    platform_fn: Callable[[], str],
) -> tuple[bool, str, bool]:
    required_platform = item.get("platform")
    active_platform = platform_fn()
    if required_platform and active_platform != required_platform:
        release_url = f"https://github.com/{item['repo']}/releases/tag/{item['tag']}"
        print(
            f"[SKIP] {role}: requires platform '{required_platform}' "
            f"(current: '{active_platform}'). Manual binary source: {release_url}",
            flush=True,
        )
        return True, f"skipped_platform ({active_platform})", False

    dest = root / item["dest"]
    verify_rel = item.get("verify_file")
    lock_entry = lock.get(role, {})
    has_lock = (
        isinstance(lock_entry, dict)
        and lock_entry.get("asset") == item["asset"]
        and bool(lock_entry.get("files"))
    )
    locked_files = lock_entry.get("files") if has_lock else None
    locked_archive = lock_entry.get("archive") if isinstance(lock_entry, dict) else None

    if not force and has_lock:
        verify_ok = True if not verify_rel else (dest / verify_rel).is_file()
        ok, reason = verify_dir_files(dest, locked_files) if verify_ok else (False, f"missing {verify_rel}")
        if ok:
            if update_lock:
                archive_meta = locked_archive or {}
                lock[role] = {
                    "kind": "github_release_zip",
                    "repo": item["repo"],
                    "tag": item["tag"],
                    "asset": item["asset"],
                    "license": item.get("license", ""),
                    "archive": archive_meta,
                    "files": collect_dir_hashes(dest, recursive=True),
                }
                return True, f"Verified and lock refreshed: {role}", True
            print(f"Up to date: {role} ({item['asset']} -> {dest})", flush=True)
            return True, "up_to_date", False
        if check:
            return False, f"{role}: {reason}", False
    elif check:
        return False, f"{role}: missing lock entry or directory ({dest})", False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip_path: Path | None = None
    staging_dir: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{role}-",
            suffix=".zip",
            delete=False,
        ) as handle:
            tmp_zip_path = Path(handle.name)

        print(f"Downloading {role}: {item['url']}", flush=True)
        download_url_fn(item["url"], tmp_zip_path)

        archive_bytes, archive_sha256 = sha256_file(tmp_zip_path)
        if locked_archive and not update_lock:
            ok, reason = verify_file(
                tmp_zip_path,
                locked_archive.get("bytes"),
                locked_archive.get("sha256"),
            )
            if not ok:
                raise RuntimeError(f"Archive verification failed for {role}: {reason}")

        staging_dir = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{role}-staging-"))
        safe_extract_zip(tmp_zip_path, staging_dir)

        if verify_rel and not (staging_dir / verify_rel).is_file():
            raise RuntimeError(f"Extracted archive for {role} is missing {verify_rel}")

        if locked_files and not update_lock:
            ok, reason = verify_dir_files(staging_dir, locked_files)
            if not ok:
                raise RuntimeError(f"Extracted files verification failed for {role}: {reason}")

        replace_directory(staging_dir, dest)
        staging_dir = None

        if update_lock or not has_lock:
            lock[role] = {
                "kind": "github_release_zip",
                "repo": item["repo"],
                "tag": item["tag"],
                "asset": item["asset"],
                "license": item.get("license", ""),
                "archive": {"bytes": archive_bytes, "sha256": archive_sha256},
                "files": collect_dir_hashes(dest, recursive=True),
            }
            return True, f"Downloaded and locked: {role}", True

        print(f"Verified and extracted: {role} -> {dest}", flush=True)
        return True, "downloaded", False
    finally:
        if tmp_zip_path is not None:
            tmp_zip_path.unlink(missing_ok=True)
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def prepare_models(
    root: Path = ROOT,
    *,
    with_nli: bool = False,
    only: Sequence[str] | None = None,
    check: bool = False,
    force: bool = False,
    update_lock: bool = False,
    snapshot_download_fn: Callable | None = None,
    hf_hub_download_fn: Callable | None = None,
    hf_api_cls: Callable | None = None,
    download_url_fn: Callable[[str, Path], None] | None = None,
    platform_fn: Callable[[], str] | None = None,
) -> tuple[int, list[str]]:
    """Prepare or verify configured models and runtime binaries under root."""
    root = Path(root)
    spec_path = root / "config" / "models.json"
    lock_path = root / "config" / "models.lock.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else {}
    roles = select_roles(spec, with_nli=with_nli, only=only)

    snap_fn = snapshot_download_fn or _default_snapshot_download
    file_fn = hf_hub_download_fn or _default_hf_hub_download
    api_cls = hf_api_cls or _default_hf_api_cls
    url_fn = download_url_fn or download_https_file
    plat_fn = platform_fn or current_platform_tag

    prev_hf_home = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(root / ".cache" / "huggingface")
    lock_dirty = False
    failures: list[str] = []
    try:
        for role in roles:
            item = spec[role]
            kind = item.get("kind", "hf_snapshot")
            if kind == "hf_snapshot":
                ok, msg, dirty = _prepare_hf_snapshot(
                    role,
                    item,
                    lock,
                    root,
                    check=check,
                    force=force,
                    update_lock=update_lock,
                    snapshot_download_fn=snap_fn,
                    hf_api_cls=api_cls,
                )
            elif kind == "hf_file":
                ok, msg, dirty = _prepare_hf_file(
                    role,
                    item,
                    lock,
                    root,
                    check=check,
                    force=force,
                    update_lock=update_lock,
                    hf_hub_download_fn=file_fn,
                )
            elif kind == "github_release_zip":
                ok, msg, dirty = _prepare_github_release_zip(
                    role,
                    item,
                    lock,
                    root,
                    check=check,
                    force=force,
                    update_lock=update_lock,
                    download_url_fn=url_fn,
                    platform_fn=plat_fn,
                )
            else:
                raise ValueError(f"Unsupported model entry kind {kind!r} for role {role!r}")

            if dirty:
                lock_dirty = True
            if not ok:
                failures.append(msg)
                print(f"[FAIL] {msg}", file=sys.stderr, flush=True)
            elif check and not msg.startswith("skipped_platform"):
                print(f"[OK] {role}", flush=True)

        if lock_dirty and not check:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path.write_text(
                json.dumps(lock, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    finally:
        if prev_hf_home is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prev_hf_home

    if failures:
        return 1, failures
    if check:
        print("All selected models and runtime binaries verified.", flush=True)
    else:
        print("Prepared locally. No training performed.", flush=True)
    return 0, []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and verify local models and llama.cpp binaries for MoshiMoShield."
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--with-nli",
        action="store_true",
        help="Include the optional comparison NLI model (classifier).",
    )
    target_group.add_argument(
        "--only",
        nargs="+",
        metavar="ROLE",
        help="Process only the specified role(s) from config/models.json.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing local files against config/models.lock.json without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when existing local files already pass verification.",
    )
    parser.add_argument(
        "--update-lock",
        action="store_true",
        help="Update config/models.lock.json with hashes from prepared files.",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code, _failures = prepare_models(
            root=root,
            with_nli=args.with_nli,
            only=args.only,
            check=args.check,
            force=args.force,
            update_lock=args.update_lock,
        )
        return code
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
