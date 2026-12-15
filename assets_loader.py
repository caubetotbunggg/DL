"""Resolve local or private Hub model assets; do not download training data."""
from pathlib import Path
import os
from pipeline import PROJECT, PATHS, require_hash
import json

REQUIRED = tuple(k for k in PATHS if k != "external")
def resolve_assets():
    root = Path(os.environ.get("ASSET_DIR", str(PROJECT / "assets"))).expanduser().resolve()
    repo_id = os.environ.get("ASSET_REPO_ID", "").strip()
    revision = os.environ.get("ASSET_REVISION", "").strip() or None
    repo_type = os.environ.get("ASSET_REPO_TYPE", "model").strip()
    if repo_type not in ("model", "dataset"):
        raise ValueError("ASSET_REPO_TYPE must be model or dataset")
    weights = json.loads((PROJECT/"checkpoints/contract.json").read_text())["weights"]
    missing = [PATHS[k] for k in REQUIRED if not (root/PATHS[k]).is_file()]
    if missing and not repo_id:
        raise FileNotFoundError("Missing pretrained weights under assets/: " + ", ".join(missing) +
                                ". Upload them or set ASSET_REPO_ID in Space Settings.")
    for k in REQUIRED:
        rel = PATHS[k]
        dest = root/rel
        if not dest.is_file():
            from huggingface_hub import hf_hub_download
            root.mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo_id=repo_id, repo_type=repo_type, filename=rel,
                            revision=revision, local_dir=str(root),
                            token=os.environ.get("HF_TOKEN") or None)
        require_hash(dest, weights[k])
    return root
