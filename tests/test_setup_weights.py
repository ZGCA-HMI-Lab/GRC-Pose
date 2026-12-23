"""Offline checks for the public checkpoint setup commands."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from huggingface_hub.errors import GatedRepoError
from requests import Response

from demo import setup_weights as weights


class WeightSetupTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def upstream(self, *flags):
        args = ["setup_weights.py", "upstream", "--root", str(self.root), *flags]
        errors = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), redirect_stderr(errors):
            status = weights.main()
        return status, errors.getvalue()

    def test_upstream_layout_and_offline_check(self):
        def single(repo_id, filename, local_dir):
            self.assertEqual(
                (repo_id, filename),
                {
                    "sam3": ("facebook/sam3", "sam3.pt"),
                    "vggt-omega": ("facebook/VGGT-Omega", "vggt_omega_1b_512.pt"),
                }[local_dir.name],
            )
            local_dir.mkdir()
            (local_dir / filename).write_bytes(b"sample")

        def bundle(repo_id, local_dir, allow_patterns, max_workers):
            self.assertEqual(repo_id, "facebook/sam-3d-objects")
            self.assertEqual(allow_patterns, "checkpoints/*")
            folder = local_dir / "checkpoints"
            folder.mkdir(parents=True)
            (folder / "pipeline.yaml").write_text(
                "slat_decoder_mesh_ckpt_path: mesh.ckpt\nss_generator_config_path: gen.yaml\n"
            )
            (folder / "mesh.ckpt").write_bytes(b"sample")
            (folder / "gen.yaml").write_text("sample")

        with (
            patch("huggingface_hub.hf_hub_download", side_effect=single) as files,
            patch("huggingface_hub.snapshot_download", side_effect=bundle) as snapshot,
        ):
            self.assertEqual(self.upstream(), (0, ""))
            self.assertEqual(files.call_count, 2)
            snapshot.assert_called_once()
        with patch.object(weights, "download") as download:
            self.assertEqual(self.upstream("--check"), (0, ""))
            (self.root / "sam-3d-objects/checkpoints/gen.yaml").unlink()
            status, errors = self.upstream("--check")
            self.assertEqual(status, 1)
            self.assertIn("gen.yaml", errors)
            download.assert_not_called()

    def test_first_use_and_cache(self):
        path = self.root / "dinov3/model.safetensors"

        def fetch(repo_id, filename, local_dir):
            self.assertEqual(repo_id, "facebook/dinov3-vitb16-pretrain-lvd1689m")
            local_dir.mkdir()
            (local_dir / filename).write_bytes(b"sample")

        with (
            patch.object(weights, "ROOT", self.root),
            patch("huggingface_hub.hf_hub_download", side_effect=fetch) as download,
        ):
            self.assertEqual(weights.tracker_weights(None), path)
            self.assertEqual(weights.tracker_weights(None), path)
            download.assert_called_once()

    def test_local_override_never_downloads(self):
        path = self.root / "custom.safetensors"
        with patch.object(weights, "download") as download:
            with self.assertRaises(FileNotFoundError):
                weights.tracker_weights(path)
            path.write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                weights.tracker_weights(path)
            path.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaises(ValueError):
                weights.tracker_weights(path)
            path.write_bytes(b"sample")
            self.assertEqual(weights.tracker_weights(path), path)
            download.assert_not_called()

    def test_gate_errors_name_the_model(self):
        for status in (401, 403):
            response = Response()
            response.status_code = status
            error = GatedRepoError("Access denied", response=response)
            with patch("huggingface_hub.hf_hub_download", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}.*whoami.*facebook/VGGT-Omega"):
                    weights.download("facebook/VGGT-Omega", self.root, "vggt_omega_1b_512.pt")
