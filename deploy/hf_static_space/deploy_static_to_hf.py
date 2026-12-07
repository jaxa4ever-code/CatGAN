"""One-command deployer for CatGAN v4 FREE Hugging Face Static Space (ONNX in browser)."""

import argparse
import os
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError

SPACE_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy CatGAN v4 Static ONNX Space to Hugging Face")
    parser.add_argument("--repo-id", type=str, default=None, help="Full Space repo id, e.g. username/catgan-v4")
    parser.add_argument("--space-name", type=str, default="catgan-v4", help="Space name if --repo-id is omitted")
    parser.add_argument("--private", action="store_true", help="Create a private Space")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face write token (or HF_TOKEN env var)")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    try:
        user = api.whoami()
    except LocalTokenNotFoundError:
        print("Not logged in. Set HF_TOKEN or run `hf auth login`.", file=sys.stderr)
        sys.exit(1)

    username = user["name"]
    repo_id = args.repo_id or f"{username}/{args.space_name}"
    print(f"Authenticated as: {username}")
    print(f"Creating/updating FREE Static Space: https://huggingface.co/spaces/{repo_id}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=args.private,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=SPACE_DIR,
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy CatGAN v4 (StyleGAN2 128x128 ONNX) browser-native Static Space",
        ignore_patterns=["export_onnx.py", "deploy_static_to_hf.py", "__pycache__", "*.pyc", ".DS_Store"],
    )

    print(f"\nDeployment LIVE! Visit your Space:\n  https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
