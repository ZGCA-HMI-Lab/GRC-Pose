"""Download approved Hugging Face checkpoints or check a local installation."""

import argparse
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1] / "checkpoints"
UPSTREAM = ("sam3", "sam3d", "vggt")
MODELS = {
    "sam3": ("facebook/sam3", "sam3", "sam3.pt"),
    "sam3d": ("facebook/sam-3d-objects", "sam-3d-objects", "checkpoints/pipeline.yaml"),
    "vggt": ("facebook/VGGT-Omega", "vggt-omega", "vggt_omega_1b_512.pt"),
    "dinov3": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov3", "model.safetensors"),
}


def download(repo, folder, filename):
    try:
        from huggingface_hub import hf_hub_download, snapshot_download

        if filename == "checkpoints/pipeline.yaml":
            # The SAM 3D pipeline resolves its configs and weights relative to this file.
            snapshot_download(
                repo_id=repo, local_dir=folder, allow_patterns="checkpoints/*", max_workers=1
            )
        else:
            hf_hub_download(repo_id=repo, filename=filename, local_dir=folder)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        reason = f"HTTP {status}" if status else type(exc).__name__
        if status in (401, 403):
            hint = f"Check 'hf auth whoami' and access at https://huggingface.co/{repo}."
        elif isinstance(exc, ImportError):
            hint = "Install the Hugging Face client as described in docs/MODEL_WEIGHTS.md."
        else:
            hint = f"Check connectivity, disk space and https://huggingface.co/{repo}."
        raise RuntimeError(f"Download failed ({reason}). {hint}") from None


def check_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty file: {path}")
    with path.open("rb") as handle:
        if handle.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Git LFS pointer instead of model data: {path}")


def check(path):
    check_file(path)
    if path.suffix == ".yaml":
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not config.get("slat_decoder_mesh_ckpt_path"):
            raise ValueError(f"Expected a SAM 3D Objects mesh pipeline in {path}")
        for key, name in config.items():
            if isinstance(key, str) and key.endswith(("_config_path", "_ckpt_path")) and name:
                if not isinstance(name, str):
                    raise ValueError(f"Invalid path for {key} in {path}")
                check_file(path.parent / name)


def tracker_weights(path: Path | None) -> Path:
    """Only fetch the default checkpoint. An explicit path is always local."""
    if path is None:
        repo, folder, filename = MODELS["dinov3"]
        path = ROOT / folder / filename
        if not path.exists():
            print(f"Downloading {repo} to {path} ...", flush=True)
            download(repo, path.parent, filename)
    check_file(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=["upstream", *MODELS], help="upstream selects SAM 3, SAM 3D and VGGT-Omega"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check local files without accessing the Hub"
    )
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Checkpoint directory (default: checkpoints/)"
    )
    args = parser.parse_args()
    models = UPSTREAM if args.model == "upstream" else (args.model,)
    failed = False
    for model in models:
        repo, subdir, filename = MODELS[model]
        folder = args.root / subdir
        try:
            if not args.check:
                download(repo, folder, filename)
            check(folder / filename)
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
            failed = True
            print(f"{model}: {exc}", file=sys.stderr)
            continue
        print(f"{model}: found {folder / filename}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
