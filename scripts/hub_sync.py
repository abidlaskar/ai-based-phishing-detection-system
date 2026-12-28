"""Upload or download model artifacts via Hugging Face Hub instead of storing binaries in Git."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync artifacts/ with Hugging Face Hub")
    parser.add_argument("action", choices=["upload", "download"])
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo ID, e.g. user/phishing-detector-artifacts")
    parser.add_argument("--local-dir", default="artifacts", help="Local artifacts directory")
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    if args.action == "upload":
        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"Uploaded '{local_dir}' to Hugging Face Hub repo '{args.repo_id}'.")
    else:
        local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="model",
            local_dir=str(local_dir),
        )
        print(f"Downloaded '{args.repo_id}' into '{local_dir}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
