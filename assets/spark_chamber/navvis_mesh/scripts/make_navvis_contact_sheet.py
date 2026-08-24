#!/usr/bin/env python3
"""Create a labeled Light/Balanced/Detail preview contact sheet."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CANDIDATES = ("light", "balanced", "detail")
VIEWS = (
    "overall_chamber",
    "staircase_area",
    "pipe_equipment_area",
    "floor_wall_intersection",
    "oblique_close",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell-width", type=int, default=600)
    parser.add_argument("--cell-height", type=int, default=420)
    args = parser.parse_args()
    header = 48
    sheet = Image.new(
        "RGB",
        (args.cell_width * len(CANDIDATES), (args.cell_height + header) * len(VIEWS) + header),
        (25, 28, 34),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=18)
    for column, candidate in enumerate(CANDIDATES):
        draw.text(
            (column * args.cell_width + 18, 12),
            candidate.upper(),
            fill=(245, 245, 245),
            font=font,
        )
    for row, view in enumerate(VIEWS):
        y = header + row * (args.cell_height + header)
        draw.text((16, y + 10), view.replace("_", " ").upper(), fill=(235, 235, 235), font=small)
        for column, candidate in enumerate(CANDIDATES):
            source = args.preview_root / candidate / f"{candidate}_{view}.png"
            image = Image.open(source).convert("RGB")
            image.thumbnail((args.cell_width, args.cell_height), Image.Resampling.LANCZOS)
            x = column * args.cell_width + (args.cell_width - image.width) // 2
            image_y = y + header + (args.cell_height - image.height) // 2
            sheet.paste(image, (x, image_y))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=95)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
