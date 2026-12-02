from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moshimoshield import llm
from tools import download_models


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _make_zip(path: Path, entries: dict[str, bytes], *, symlinks: tuple[str, ...] = ()) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for link_name in symlinks:
            info = zipfile.ZipInfo(link_name)
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            zf.writestr(info, b"/etc/passwd")
    return path.read_bytes()


class DownloadModelsTest(unittest.TestCase):
    def test_config_and_lock_match_llm_defaults(self):
        spec = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))
        lock = json.loads((ROOT / "config" / "models.lock.json").read_text(encoding="utf-8"))

        self.assertEqual(set(spec), {"asr", "llm", "llama_vulkan", "llama_cpu", "classifier"})
        self.assertTrue(spec["asr"]["default"])
        self.assertTrue(spec["llm"]["default"])
        self.assertTrue(spec["llama_vulkan"]["default"])
        self.assertTrue(spec["llama_cpu"]["default"])
        self.assertFalse(spec["classifier"]["default"])

        self.assertEqual((ROOT / spec["llm"]["dest"]).resolve(), llm.DEFAULT_MODEL_PATH.resolve())
        vulkan_bin = ROOT / spec["llama_vulkan"]["dest"] / spec["llama_vulkan"]["verify_file"]
        cpu_bin = ROOT / spec["llama_cpu"]["dest"] / spec["llama_cpu"]["verify_file"]
        self.assertEqual(
            (vulkan_bin.resolve(), cpu_bin.resolve()),
            tuple(p.resolve() for p in llm.DEFAULT_SERVER_BINARIES),
        )

        for role in spec:
            self.assertIn(role, lock)
        self.assertTrue(lock["llm"]["sha256"])
        self.assertGreater(lock["llm"]["bytes"], 0)
        for zip_role in ("llama_vulkan", "llama_cpu"):
            self.assertIn("archive", lock[zip_role])
            self.assertIn("sha256", lock[zip_role]["archive"])
            self.assertIn("llama-server.exe", lock[zip_role]["files"])

    def test_select_roles_default_with_nli_and_only(self):
        spec = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(
            download_models.select_roles(spec),
            ["asr", "llm", "llama_vulkan", "llama_cpu"],
        )
        self.assertEqual(
            download_models.select_roles(spec, with_nli=True),
            ["asr", "llm", "llama_vulkan", "llama_cpu", "classifier"],
        )
        self.assertEqual(
            download_models.select_roles(spec, only=["llm", "asr", "llm"]),
            ["llm", "asr"],
        )
        with self.assertRaises(ValueError):
            download_models.select_roles(spec, only=["nonexistent"])

        parser = download_models.build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--with-nli", "--only", "llm"])
        self.assertEqual(ctx.exception.code, 2)

    def test_hf_file_download_verify_idempotency_and_corruption(self):
        payload = b"GGUF-mock-weights-payload"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "llm": {
                    "kind": "hf_file",
                    "repo_id": "example/mock-llm",
                    "revision": "rev123",
                    "filename": "mock.gguf",
                    "license": "apache-2.0",
                    "dest": "models/llm/mock.gguf",
                    "default": True,
                }
            }
            lock = {
                "llm": {
                    "kind": "hf_file",
                    "repo_id": "example/mock-llm",
                    "license": "apache-2.0",
                    "revision": "rev123",
                    "filename": "mock.gguf",
                    "bytes": len(payload),
                    "sha256": _sha256_bytes(payload),
                }
            }
            _write_json(root / "config" / "models.json", spec)
            lock_before = json.dumps(lock, ensure_ascii=False, indent=2) + "\n"
            _write_json(root / "config" / "models.lock.json", lock)

            calls: list[dict] = []

            def fake_hf_download(**kwargs):
                calls.append(kwargs)
                target = Path(kwargs["local_dir"]) / kwargs["filename"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                return str(target)

            code, failures = download_models.prepare_models(
                root=root,
                hf_hub_download_fn=fake_hf_download,
            )
            self.assertEqual(code, 0)
            self.assertEqual(failures, [])
            self.assertEqual(len(calls), 1)
            self.assertEqual((root / "models/llm/mock.gguf").read_bytes(), payload)
            self.assertEqual((root / "config/models.lock.json").read_text(encoding="utf-8"), lock_before)

            check_code, _ = download_models.prepare_models(root=root, check=True)
            self.assertEqual(check_code, 0)

            code2, _ = download_models.prepare_models(
                root=root,
                hf_hub_download_fn=fake_hf_download,
            )
            self.assertEqual(code2, 0)
            self.assertEqual(len(calls), 1)

            (root / "models/llm/mock.gguf").write_bytes(b"corrupted")
            bad_check, bad_failures = download_models.prepare_models(root=root, check=True)
            self.assertEqual(bad_check, 1)
            self.assertEqual(len(bad_failures), 1)

            def corrupt_hf_download(**kwargs):
                target = Path(kwargs["local_dir"]) / kwargs["filename"]
                target.write_bytes(b"bad-download-bytes")
                return str(target)

            with self.assertRaises(RuntimeError):
                download_models.prepare_models(
                    root=root,
                    force=True,
                    hf_hub_download_fn=corrupt_hf_download,
                )
            self.assertFalse((root / "models/llm/mock.gguf").exists())

    def test_github_release_zip_extract_idempotency_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe_bytes = b"MZ-mock-server"
            dll_bytes = b"MZ-mock-dll"
            source_zip = root / "source.zip"
            zip_bytes = _make_zip(
                source_zip,
                {"llama-server.exe": exe_bytes, "ggml-base.dll": dll_bytes},
            )
            spec = {
                "llama_vulkan": {
                    "kind": "github_release_zip",
                    "repo": "ggml-org/llama.cpp",
                    "tag": "b12498",
                    "asset": "llama-mock.zip",
                    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b12498/llama-mock.zip",
                    "license": "mit",
                    "dest": "models/llama.cpp/b12498-vulkan",
                    "verify_file": "llama-server.exe",
                    "platform": "win-x64",
                    "default": True,
                }
            }
            lock = {
                "llama_vulkan": {
                    "kind": "github_release_zip",
                    "repo": "ggml-org/llama.cpp",
                    "tag": "b12498",
                    "asset": "llama-mock.zip",
                    "license": "mit",
                    "archive": {
                        "bytes": len(zip_bytes),
                        "sha256": _sha256_bytes(zip_bytes),
                    },
                    "files": {
                        "ggml-base.dll": {"bytes": len(dll_bytes), "sha256": _sha256_bytes(dll_bytes)},
                        "llama-server.exe": {"bytes": len(exe_bytes), "sha256": _sha256_bytes(exe_bytes)},
                    },
                }
            }
            _write_json(root / "config" / "models.json", spec)
            _write_json(root / "config" / "models.lock.json", lock)

            downloads: list[str] = []

            def fake_download(url: str, dest_path: Path) -> None:
                downloads.append(url)
                shutil.copyfile(source_zip, dest_path)

            code, failures = download_models.prepare_models(
                root=root,
                download_url_fn=fake_download,
                platform_fn=lambda: "win-x64",
            )
            self.assertEqual(code, 0)
            self.assertEqual(failures, [])
            self.assertEqual(len(downloads), 1)
            dest_dir = root / "models/llama.cpp/b12498-vulkan"
            self.assertEqual((dest_dir / "llama-server.exe").read_bytes(), exe_bytes)
            self.assertEqual((dest_dir / "ggml-base.dll").read_bytes(), dll_bytes)
            leftovers = [p.name for p in dest_dir.parent.iterdir() if p.name.startswith(".")]
            self.assertEqual(leftovers, [])

            check_code, _ = download_models.prepare_models(
                root=root,
                check=True,
                platform_fn=lambda: "win-x64",
            )
            self.assertEqual(check_code, 0)

            code2, _ = download_models.prepare_models(
                root=root,
                download_url_fn=fake_download,
                platform_fn=lambda: "win-x64",
            )
            self.assertEqual(code2, 0)
            self.assertEqual(len(downloads), 1)

            # Force re-install over existing directory
            code3, _ = download_models.prepare_models(
                root=root,
                force=True,
                download_url_fn=fake_download,
                platform_fn=lambda: "win-x64",
            )
            self.assertEqual(code3, 0)
            self.assertEqual(len(downloads), 2)
            leftovers = [p.name for p in dest_dir.parent.iterdir() if p.name.startswith(".")]
            self.assertEqual(leftovers, [])

            # Archive hash mismatch aborts before touching destination
            shutil.rmtree(dest_dir)
            bad_zip = root / "bad.zip"
            _make_zip(bad_zip, {"llama-server.exe": b"tampered", "ggml-base.dll": dll_bytes})

            def bad_download(url: str, dest_path: Path) -> None:
                shutil.copyfile(bad_zip, dest_path)

            with self.assertRaises(RuntimeError):
                download_models.prepare_models(
                    root=root,
                    download_url_fn=bad_download,
                    platform_fn=lambda: "win-x64",
                )
            self.assertFalse(dest_dir.exists())
            leftovers = [p.name for p in dest_dir.parent.iterdir() if p.name.startswith(".")]
            self.assertEqual(leftovers, [])

    def test_safe_extract_zip_rejects_traversal_and_absolute_paths(self):
        bad_names = [
            "../evil.txt",
            "subdir/../../evil.txt",
            "/etc/evil.txt",
            "\\Windows\\evil.txt",
            "C:\\evil.txt",
            "C:evil.txt",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, bad_name in enumerate(bad_names):
                with self.subTest(entry=bad_name):
                    archive = root / f"bad-{idx}.zip"
                    _make_zip(archive, {bad_name: b"evil"})
                    staging = root / f"staging-{idx}"
                    with self.assertRaises(ValueError):
                        download_models.safe_extract_zip(archive, staging)
                    self.assertFalse((root / "evil.txt").exists())

            symlink_zip = root / "symlink.zip"
            _make_zip(symlink_zip, {}, symlinks=("link.txt",))
            with self.assertRaises(ValueError):
                download_models.safe_extract_zip(symlink_zip, root / "staging-sym")

    def test_non_windows_platform_skips_win_x64_zip_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "llama_vulkan": {
                    "kind": "github_release_zip",
                    "repo": "ggml-org/llama.cpp",
                    "tag": "b12498",
                    "asset": "llama-b12498-bin-win-vulkan-x64.zip",
                    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b12498/llama-b12498-bin-win-vulkan-x64.zip",
                    "license": "mit",
                    "dest": "models/llama.cpp/b12498-vulkan",
                    "verify_file": "llama-server.exe",
                    "platform": "win-x64",
                    "default": True,
                }
            }
            _write_json(root / "config" / "models.json", spec)
            _write_json(root / "config" / "models.lock.json", {})

            called = False

            def should_not_download(_url: str, _dest: Path) -> None:
                nonlocal called
                called = True

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code, failures = download_models.prepare_models(
                    root=root,
                    download_url_fn=should_not_download,
                    platform_fn=lambda: "linux-x86_64",
                )
            self.assertEqual(code, 0)
            self.assertEqual(failures, [])
            self.assertFalse(called)
            self.assertIn("[SKIP]", stdout.getvalue())
            self.assertIn("https://github.com/ggml-org/llama.cpp/releases/tag/b12498", stdout.getvalue())

            check_code, check_failures = download_models.prepare_models(
                root=root,
                check=True,
                platform_fn=lambda: "linux-x86_64",
            )
            self.assertEqual(check_code, 0)
            self.assertEqual(check_failures, [])

    def test_hf_snapshot_idempotency_and_hash_mismatch(self):
        weights = b"safetensors-mock"
        config_bytes = b'{"model_type": "whisper"}'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "asr": {
                    "kind": "hf_snapshot",
                    "repo_id": "openai/whisper-small",
                    "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
                    "license": "apache-2.0",
                    "dest": "models/asr",
                    "default": True,
                }
            }
            lock = {
                "asr": {
                    "repo_id": "openai/whisper-small",
                    "license": "apache-2.0",
                    "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
                    "files": {
                        "config.json": {"bytes": len(config_bytes), "sha256": _sha256_bytes(config_bytes)},
                        "model.safetensors": {"bytes": len(weights), "sha256": _sha256_bytes(weights)},
                    },
                }
            }
            _write_json(root / "config" / "models.json", spec)
            _write_json(root / "config" / "models.lock.json", lock)

            calls: list[dict] = []

            def fake_snapshot_download(repo_id: str, **kwargs):
                calls.append({"repo_id": repo_id, **kwargs})
                dest = Path(kwargs["local_dir"])
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "config.json").write_bytes(config_bytes)
                (dest / "model.safetensors").write_bytes(weights)
                cache_dir = dest / ".cache" / "huggingface"
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "ignored.txt").write_text("cache", encoding="utf-8")
                return str(dest)

            code, failures = download_models.prepare_models(
                root=root,
                snapshot_download_fn=fake_snapshot_download,
            )
            self.assertEqual(code, 0)
            self.assertEqual(failures, [])
            self.assertEqual(len(calls), 1)

            collected = download_models.collect_dir_hashes(root / "models/asr", recursive=True)
            self.assertEqual(set(collected), {"config.json", "model.safetensors"})

            code2, _ = download_models.prepare_models(
                root=root,
                snapshot_download_fn=fake_snapshot_download,
            )
            self.assertEqual(code2, 0)
            self.assertEqual(len(calls), 1)

            (root / "models/asr/model.safetensors").write_bytes(b"corrupt")
            bad_check, bad_failures = download_models.prepare_models(root=root, check=True)
            self.assertEqual(bad_check, 1)
            self.assertEqual(len(bad_failures), 1)

            def bad_snapshot_download(repo_id: str, **kwargs):
                dest = Path(kwargs["local_dir"])
                (dest / "config.json").write_bytes(config_bytes)
                (dest / "model.safetensors").write_bytes(b"wrong-weights")
                return str(dest)

            with self.assertRaises(RuntimeError):
                download_models.prepare_models(
                    root=root,
                    force=True,
                    snapshot_download_fn=bad_snapshot_download,
                )

    def test_download_https_file_rejects_non_https_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                download_models.download_https_file(
                    "http://example.com/model.zip",
                    Path(tmp) / "model.zip",
                )

        handler = download_models._HttpsOnlyRedirectHandler()
        req = urllib.request.Request("https://example.com/start")
        with self.assertRaises(urllib.error.HTTPError):
            handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "http://example.com/downgraded")


if __name__ == "__main__":
    unittest.main()
