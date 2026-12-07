"""One-command deployer for CatGAN v4 to Hugging Face Spaces.

Usage:
    python deploy/hf_space/deploy_to_hf.py --repo-id <your-hf-username>/catgan-v4
    python deploy/hf_space/deploy_to_hf.py --space-name catgan-v4   # auto-uses your HF username
"""

import argparse
import os
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError

SPACE_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy CatGAN v4 Gradio app to Hugging Face Spaces")
    parser.add_argument("--repo-id", type=str, default=None, help="Full Space repo id, e.g. username/catgan-v4")
    parser.add_argument("--space-name", type=str, default="catgan-v4", help="Space name if --repo-id is omitted")
    parser.add_argument("--private", action="store_true", help="Create a private Space")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face write token (or use `hf auth login`)")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    try:
        user = api.whoami()
    except LocalTokenNotFoundError:
        print(
            "Not logged in to Hugging Face.\n"
            "Run:\n"
            "  .\\.venv\\Scripts\\hf.exe auth login\n"
            "or pass --token <your_hf_write_token> (create one at https://huggingface.co/settings/tokens).",
            file=sys.stderr,
        )
        sys.exit(1)

    username = user["name"]
    repo_id = args.repo_id or f"{username}/{args.space_name}"
    print(f"Authenticated as: {username}")
    print(f"Creating/updating Space: https://huggingface.co/spaces/{repo_id}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=SPACE_DIR,
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy CatGAN v4 (StyleGAN2 128x128) Gradio Space",
        ignore_patterns=["deploy_to_hf.py", "__pycache__", "*.pyc", ".DS_Store"],
    )

    print(f"\nDeployment uploaded! Live Space URL:\n  https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
