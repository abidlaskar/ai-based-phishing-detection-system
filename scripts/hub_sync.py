"""Upload or download model artifacts via Hugging Face Hub instead of storing binaries in Git."""

from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

# Force IPv4 before huggingface_hub makes network calls to avoid broken IPv6 stalls.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
_ORIG_GETADDRINFO = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, family=0, type=0, proto=0, flags=0: _ORIG_GETADDRINFO(
    host, port, socket.AF_INET, type, proto, flags
)

from huggingface_hub import HfApi, snapshot_download  # noqa: E402


def _should_skip(rel_posix: str, prod_only: bool, skip_rf_url: bool) -> bool:
    if prod_only and (rel_posix.startswith("bert_phishing/") or rel_posix == "bert_onnx/model.onnx"):
        return True
    if skip_rf_url and rel_posix == "rf_url.joblib":
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync artifacts/ with Hugging Face Hub")
    parser.add_argument("action", choices=["upload", "download"])
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo ID, e.g. user/phishing-detector-artifacts")
    parser.add_argument("--local-dir", default="artifacts", help="Local artifacts directory")
    parser.add_argument(
        "--prod-only",
        action="store_true",
        help="Upload only serving artifacts (skips unused FP32 bert_phishing/ and bert_onnx/model.onnx, cutting ~512 MB).",
    )
    parser.add_argument(
        "--skip-rf-url",
        action="store_true",
        help="Also skip rf_url.joblib (~51 MB); default URL model xgb_url.joblib stays included.",
    )
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    if args.action == "upload":
        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        info = api.model_info(args.repo_id, files_metadata=True)
        remote_sizes = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}

        files = sorted(p for p in local_dir.rglob("*") if p.is_file())
        to_upload: list[tuple[Path, str]] = []
        for path in files:
            rel_posix = path.relative_to(local_dir).as_posix()
            if _should_skip(rel_posix, args.prod_only, args.skip_rf_url):
                continue
            local_size = path.stat().st_size
            if remote_sizes.get(rel_posix) == local_size:
                print(f"[skip]   {rel_posix} ({local_size / (1024 * 1024):.2f} MB already uploaded)", flush=True)
                continue
            to_upload.append((path, rel_posix))

        total_mb = sum(p.stat().st_size for p, _ in to_upload) / (1024 * 1024)
        print(f"[upload] {len(to_upload)} file(s), {total_mb:.2f} MB -> {args.repo_id}", flush=True)

        # Upload smallest files first so progress commits immediately on flaky networks.
        to_upload.sort(key=lambda item: item[0].stat().st_size)
        for idx, (path, rel_posix) in enumerate(to_upload, start=1):
            mb = path.stat().st_size / (1024 * 1024)
            print(f"[{idx}/{len(to_upload)}] Uploading {rel_posix} ({mb:.2f} MB)...", flush=True)
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=rel_posix,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Upload {rel_posix}",
            )
            print(f"[{idx}/{len(to_upload)}] Done {rel_posix}", flush=True)

        print(f"Uploaded '{local_dir}' to Hugging Face Hub repo '{args.repo_id}'.", flush=True)
    else:
        local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="model",
            local_dir=str(local_dir),
        )
        print(f"Downloaded '{args.repo_id}' into '{local_dir}'.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
