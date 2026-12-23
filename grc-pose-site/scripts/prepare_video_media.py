#!/usr/bin/env python3
"""Prepare browser media from supplied supplementary and self-collected videos."""
from pathlib import Path
import argparse
import json
import subprocess

from PIL import Image

SITE = Path(__file__).resolve().parents[1]


def run(command):
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', required=True, help='path to ffmpeg executable')
    parser.add_argument('--supplementary-dir', type=Path, required=True, help='directory containing the original supplementary videos')
    parser.add_argument('--self-demo', type=Path, required=True, help='original self-collected task-scale presentation video')
    args = parser.parse_args()

    supplementary = args.supplementary_dir.expanduser().resolve()
    self_demo = args.self_demo.expanduser().resolve()
    if not supplementary.is_dir():
        raise FileNotFoundError(supplementary)
    if not self_demo.is_file():
        raise FileNotFoundError(self_demo)

    video_dir = SITE / 'assets/videos'
    poster_dir = SITE / 'assets/posters'
    video_dir.mkdir(parents=True, exist_ok=True)
    poster_dir.mkdir(parents=True, exist_ok=True)
    records = []

    names = [
        '01_hot3d_whiteboard_marker.mp4',
        '02_hot3d_plate_bamboo.mp4',
        '03_ycb_sugar_box.mp4',
        '04_ycb_bleach.mp4',
    ]
    for name in names:
        source = supplementary / name
        if not source.is_file():
            raise FileNotFoundError(source)
        dest = video_dir / name
        run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
             '-map', '0:v:0', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20',
             '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)])
        records.append({'file': f'assets/videos/{name}', 'source': f'paper supplementary video: {name}',
                        'edit': 'H.264 / faststart only; original full canvas, frames, and native timing retained',
                        'bytes': dest.stat().st_size})

    hero_name = 'GRC_Pose_3D_tracking_viewer_ranges_fullframe.mp4'
    hero_source = supplementary / hero_name
    if not hero_source.is_file():
        raise FileNotFoundError(hero_source)
    hero = video_dir / 'tracking_3d_highlight.mp4'
    run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', '14', '-i', str(hero_source),
         '-t', '12', '-vf', 'scale=1600:-2:flags=lanczos', '-an', '-c:v', 'libx264', '-preset', 'slow',
         '-crf', '23', '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(hero)])
    records.append({'file': 'assets/videos/tracking_3d_highlight.mp4',
                    'source': 'paper supplementary 3D tracking video', 'start_sec': 14, 'end_sec': 26,
                    'edit': 'continuous excerpt, complete original layout', 'bytes': hero.stat().st_size})

    self_clips = [
        ('self_marker_taskscale.mp4', 34.8, 43.0),
        ('self_cup_pour_taskscale.mp4', 99.0, 107.4),
    ]
    for name, start, end in self_clips:
        dest = video_dir / name
        run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', str(start), '-i', str(self_demo),
             '-t', str(end - start), '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '22',
             '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)])
        records.append({'file': f'assets/videos/{name}', 'source': 'self-collected task-scale demonstration video',
                        'start_sec': start, 'end_sec': end,
                        'edit': 'continuous excerpt, complete RGB / mesh / scene / camera-trajectory layout',
                        'bytes': dest.stat().st_size})

    poster_specs = [
        (hero, 4, 'hero-tracking.webp'),
        (video_dir / names[0], 4, 'hot3d-marker.webp'),
        (video_dir / names[1], 8, 'hot3d-plate.webp'),
        (video_dir / names[2], 2, 'ycb-sugar-box.webp'),
        (video_dir / names[3], 1, 'ycb-bleach.webp'),
        (video_dir / 'self_marker_taskscale.mp4', 3.2, 'self-marker.webp'),
        (video_dir / 'self_cup_pour_taskscale.mp4', 4, 'self-cup.webp'),
    ]
    for source, second, name in poster_specs:
        result = subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-ss', str(second), '-i', str(source),
                                 '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'],
                                capture_output=True, check=True)
        import io
        image = Image.open(io.BytesIO(result.stdout)).convert('RGB')
        image.save(poster_dir / name, 'WEBP', quality=94, method=6)
        if name == 'hero-tracking.webp':
            image.save(poster_dir / '3d-inspector-cover.webp', 'WEBP', quality=94, method=6)

    manifest = {
        'note': 'Browser media preserves the original supplementary layouts and continuous excerpts from self-collected task-scale videos. Machine-specific source paths are omitted; source categories, intervals, and edits are recorded below.',
        'videos': records,
    }
    # The independently rendered comparison pairs are not transcoded here.
    previous = SITE / 'assets/media-sources.json'
    if previous.exists():
        comparisons = json.loads(previous.read_text()).get('comparisons')
        if comparisons:
            manifest['comparisons'] = comparisons
    previous.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
