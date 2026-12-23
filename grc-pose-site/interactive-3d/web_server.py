#!/usr/bin/env python3
"""Serve the browser-native current-frame 3D viewer."""

from __future__ import annotations

import argparse
import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
ASSET_ROOT = ROOT / "visualization" / "web"


class ViewerHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/web/")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def check_assets() -> None:
    manifest_path = ASSET_ROOT / "manifest.json"
    if not WEB_ROOT.joinpath("index.html").is_file():
        raise FileNotFoundError(WEB_ROOT / "index.html")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for case in manifest.get("cases", []):
        case_root = ASSET_ROOT / "cases" / str(case["id"])
        required = [
            case["camera_centers"],
            case["camera_rotations"],
            case["camera_intrinsics"],
            case["rgb_atlas"]["path"],
        ]
        if "scene_chunks" in case:
            for chunk in case["scene_chunks"]:
                required.extend([chunk["scene_xyz"], chunk["scene_rgb"]])
        else:
            required.extend([case["scene_xyz"], case["scene_rgb"]])
        for object_meta in case.get("objects_data", []):
            required.extend(
                [
                    object_meta["vertices"],
                    object_meta["faces"],
                    object_meta["rgb"],
                    object_meta["poses"],
                    object_meta["valid"],
                ]
            )
        for relative_path in required:
            if not (case_root / str(relative_path)).is_file():
                raise FileNotFoundError(case_root / str(relative_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check_assets()
    if args.check:
        print(f"viewer assets: {ASSET_ROOT}")
        return
    handler = partial(ViewerHandler, directory=str(ROOT))
    server = ThreadingHTTPServer((args.host, int(args.port)), handler)
    print(f"3D viewer: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
