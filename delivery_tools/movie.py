#!/usr/bin/env python3
"""Build the GreenWise demo video from delivery/scenes.json.

Reads the scene manifest, composes each screenshot into a clean 1280x720
frame with a chapter title and Chinese caption, and encodes a silent H.264
MP4. All ffmpeg temporary files stay under the project's .cache directory.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

WIDTH = 1280
HEIGHT = 720
FPS = 30
HEADER_H = 58
CAPTION_H = 94
IMG_PAD_X = 24
IMG_PAD_Y = 10

BG_COLOR = (244, 247, 245)
HEADER_BG = (255, 255, 255)
HEADER_LINE = (224, 233, 227)
ACCENT = (46, 125, 91)
TITLE_COLOR = (20, 61, 43)
CAPTION_BG = (23, 61, 43)
CAPTION_COLOR = (245, 250, 247)
BORDER_COLOR = (210, 222, 215)

TOKEN_RE = re.compile(r"[A-Za-z0-9_./:%+\-]+|\s+|.")


def find_font_path(bold: bool = False) -> str:
    """Locate a CJK-capable font on the current system."""
    candidates: list[Path] = []
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        fonts = windir / "Fonts"
        if bold:
            candidates += [
                fonts / "msyhbd.ttc",
                fonts / "msyhbd.ttf",
                fonts / "simhei.ttf",
                fonts / "Dengb.ttf",
            ]
        candidates += [
            fonts / "msyh.ttc",
            fonts / "msyh.ttf",
            fonts / "simhei.ttf",
            fonts / "simsun.ttc",
            fonts / "Deng.ttf",
        ]
    elif sys.platform == "darwin":
        if bold:
            candidates += [
                Path("/System/Library/Fonts/PingFang.ttc"),
                Path("/System/Library/Fonts/STHeiti Medium.ttc"),
            ]
        candidates += [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Light.ttc"),
            Path("/Library/Fonts/Arial Unicode.ttf"),
        ]
    else:
        candidates += [
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        ]

    for path in candidates:
        if path.is_file():
            return str(path)
    raise RuntimeError(
        "未找到可用的中文字体。请安装微软雅黑/黑体（Windows）或 Noto Sans CJK（Linux）。"
    )


def wrap_text(
    text: str, font: ImageFont.FreeTypeFont, max_width: float, draw: ImageDraw.ImageDraw
) -> list[str]:
    """Wrap mixed Chinese/English text to a pixel width without dropping content."""
    lines: list[str] = []
    paragraphs = str(text).splitlines() or [""]

    for paragraph in paragraphs:
        if not paragraph.strip():
            lines.append("")
            continue

        line = ""
        for token in TOKEN_RE.findall(paragraph):
            if token.isspace() and not line:
                continue
            trial = line + token
            if draw.textlength(trial, font=font) <= max_width:
                line = trial
                continue

            if line.strip():
                lines.append(line.rstrip())
                line = ""
            token = token.lstrip()
            if not token:
                continue

            if draw.textlength(token, font=font) <= max_width:
                line = token
                continue

            # A single long token: split by character as a last resort.
            for char in token:
                trial = line + char
                if draw.textlength(trial, font=font) <= max_width or not line:
                    line = trial
                else:
                    lines.append(line.rstrip())
                    line = char

        if line.strip():
            lines.append(line.rstrip())

    return lines or [""]


def fit_text(
    text: str,
    font_path: str,
    draw: ImageDraw.ImageDraw,
    max_width: float,
    max_height: float,
    max_size: int,
    min_size: int,
    line_ratio: float,
) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
    """Shrink a text block until it fits the given box; never truncate text."""
    for size in range(max_size, min_size - 1, -1):
        font = ImageFont.truetype(font_path, size)
        lines = wrap_text(text, font, max_width, draw)
        line_height = max(1, round(size * line_ratio))
        if len(lines) * line_height <= max_height:
            return font, lines, line_height
    raise ValueError(f"文本过长，无法在给定区域内完整显示：{text[:60]!r}")


def load_scenes(project_root: Path, scenes_path: Path) -> list[dict]:
    if not scenes_path.is_file():
        raise FileNotFoundError(f"找不到清单文件：{scenes_path}")
    try:
        data = json.loads(scenes_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"清单不是合法 JSON：{exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("delivery/scenes.json 必须是非空数组")

    root_resolved = project_root.resolve()
    scenes: list[dict] = []
    for index, item in enumerate(data):
        where = f"第 {index + 1} 项"
        if not isinstance(item, dict):
            raise ValueError(f"{where} 必须是对象")
        for key in ("image", "title", "caption", "seconds"):
            if key not in item:
                raise ValueError(f"{where} 缺少字段 {key!r}")
        if not isinstance(item["image"], str) or not item["image"].strip():
            raise ValueError(f"{where} 的 image 必须是非空字符串")
        if not isinstance(item["title"], str):
            raise ValueError(f"{where} 的 title 必须是字符串")
        if not isinstance(item["caption"], str):
            raise ValueError(f"{where} 的 caption 必须是字符串")
        seconds = item["seconds"]
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(f"{where} 的 seconds 必须是大于 0 的数字")

        rel_image = Path(item["image"])
        if rel_image.is_absolute():
            raise ValueError(f"{where} 的 image 必须是相对项目根目录的路径")
        image_path = (root_resolved / rel_image).resolve()
        try:
            image_path.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"{where} 的 image 超出项目目录：{item['image']}") from exc
        if not image_path.is_file():
            raise FileNotFoundError(f"{where} 的截图不存在：{image_path}")

        scenes.append(
            {
                "image": image_path,
                "title": item["title"],
                "caption": item["caption"],
                "seconds": float(seconds),
            }
        )
    return scenes


def load_screenshot(path: Path) -> Image.Image:
    with Image.open(path) as raw:
        raw.load()
        if raw.mode in ("RGBA", "LA") or (
            raw.mode == "P" and "transparency" in raw.info
        ):
            rgba = raw.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[-1])
            return canvas
        return raw.convert("RGB")


def compose_frame(
    scene: dict,
    title_font_path: str,
    body_font_path: str,
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    # Header with chapter title.
    draw.rectangle([0, 0, WIDTH, HEADER_H], fill=HEADER_BG)
    draw.rectangle([0, HEADER_H - 1, WIDTH, HEADER_H], fill=HEADER_LINE)
    accent_x = 32
    accent_w = 6
    accent_h = 30
    accent_y = (HEADER_H - accent_h) // 2
    draw.rounded_rectangle(
        [accent_x, accent_y, accent_x + accent_w, accent_y + accent_h],
        radius=3,
        fill=ACCENT,
    )
    title_x = accent_x + accent_w + 14
    title_max_w = WIDTH - title_x - 32
    title_max_h = HEADER_H - 12
    title_font, title_lines, title_lh = fit_text(
        scene["title"],
        title_font_path,
        draw,
        max_width=title_max_w,
        max_height=title_max_h,
        max_size=30,
        min_size=18,
        line_ratio=1.2,
    )
    title_block_h = len(title_lines) * title_lh
    title_y = (HEADER_H - title_block_h) // 2
    for line in title_lines:
        draw.text((title_x, title_y), line, font=title_font, fill=TITLE_COLOR)
        title_y += title_lh

    # Screenshot area: keep the full image, preserve aspect ratio, center it.
    area_top = HEADER_H
    area_bottom = HEIGHT - CAPTION_H
    area_h = area_bottom - area_top
    max_w = WIDTH - 2 * IMG_PAD_X
    max_h = area_h - 2 * IMG_PAD_Y

    screenshot = load_screenshot(scene["image"])
    scale = min(max_w / screenshot.width, max_h / screenshot.height)
    new_w = max(1, round(screenshot.width * scale))
    new_h = max(1, round(screenshot.height * scale))
    resample = getattr(Image, "Resampling", Image).LANCZOS
    screenshot = screenshot.resize((new_w, new_h), resample)

    img_x = (WIDTH - new_w) // 2
    img_y = area_top + (area_h - new_h) // 2
    draw.rectangle(
        [img_x - 1, img_y - 1, img_x + new_w, img_y + new_h],
        outline=BORDER_COLOR,
        width=1,
    )
    canvas.paste(screenshot, (img_x, img_y))

    # Caption band.
    caption_top = HEIGHT - CAPTION_H
    draw.rectangle([0, caption_top, WIDTH, HEIGHT], fill=CAPTION_BG)
    caption_x = 48
    caption_max_w = WIDTH - 2 * caption_x
    caption_max_h = CAPTION_H - 16
    body_font, caption_lines, caption_lh = fit_text(
        scene["caption"],
        body_font_path,
        draw,
        max_width=caption_max_w,
        max_height=caption_max_h,
        max_size=24,
        min_size=16,
        line_ratio=1.38,
    )
    caption_block_h = len(caption_lines) * caption_lh
    caption_y = caption_top + (CAPTION_H - caption_block_h) // 2
    for line in caption_lines:
        draw.text((caption_x, caption_y), line, font=body_font, fill=CAPTION_COLOR)
        caption_y += caption_lh

    return canvas


def encode_video(scenes: list[dict], output_path: Path, cache_dir: Path) -> None:
    title_font_path = find_font_path(bold=True)
    body_font_path = find_font_path(bold=False)

    frames = [compose_frame(scene, title_font_path, body_font_path).tobytes() for scene in scenes]
    durations = [scene["seconds"] for scene in scenes]

    # Cumulative rounding keeps the total duration faithful to the manifest.
    frame_counts: list[int] = []
    cumulative = 0.0
    previous_end = 0
    for seconds in durations:
        cumulative += seconds
        end_frame = round(cumulative * FPS)
        frame_counts.append(max(0, end_frame - previous_end))
        previous_end = end_frame
    total_frames = sum(frame_counts)
    if total_frames <= 0:
        raise ValueError("清单总时长不足一帧，无法生成视频")

    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="greenwise_movie_", dir=str(cache_dir)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = temp_dir / "ffmpeg.log"

    env = os.environ.copy()
    for key in ("TMP", "TEMP", "TMPDIR"):
        env[key] = str(temp_dir)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level",
        "4.0",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
                env=env,
            )
            assert proc.stdin is not None
            try:
                for frame_bytes, count in zip(frames, frame_counts):
                    for _ in range(count):
                        proc.stdin.write(frame_bytes)
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()
            return_code = proc.wait()

        if return_code != 0:
            log_text = log_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg 编码失败（退出码 {return_code}）：\n{log_text}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    scenes_path = project_root / "delivery" / "scenes.json"
    output_path = project_root / "delivery" / "GreenWise演示.mp4"
    cache_dir = project_root / ".cache"

    try:
        scenes = load_scenes(project_root, scenes_path)
        encode_video(scenes, output_path, cache_dir)
    except Exception as exc:  # noqa: BLE001 - surface a concise message to the user
        print(f"生成失败：{exc}", file=sys.stderr)
        return 1

    total_seconds = sum(scene["seconds"] for scene in scenes)
    print(f"已生成：{output_path}")
    print(f"场景数：{len(scenes)}，总时长：{total_seconds:.2f} 秒，分辨率：{WIDTH}x{HEIGHT}，帧率：{FPS} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
