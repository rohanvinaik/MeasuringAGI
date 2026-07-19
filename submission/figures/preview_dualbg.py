"""Composite the transparent PNGs against both Kaggle-like light and
dark page backgrounds, so we can eyeball the dual-safe claim.
"""
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
LIGHT_BG = (247, 247, 248)  # Kaggle light — warm off-white (not pure)
DARK_BG = (32, 35, 42)       # Kaggle dark — cool slate (not pure black)


def composite(src: Path, bg: tuple[int, int, int]) -> Image.Image:
    im = Image.open(src).convert("RGBA")
    bg_im = Image.new("RGBA", im.size, bg + (255,))
    return Image.alpha_composite(bg_im, im).convert("RGB")


def side_by_side(src: Path, out: Path) -> None:
    """Pad each half with 80px of page bg around the figure, so the
    dark page colour is clearly visible at the margins."""
    pad = 80
    im = Image.open(src).convert("RGBA")
    W, H = im.size
    light_canvas = Image.new("RGBA", (W + 2*pad, H + 2*pad), LIGHT_BG + (255,))
    dark_canvas = Image.new("RGBA", (W + 2*pad, H + 2*pad), DARK_BG + (255,))
    light_canvas.alpha_composite(im, (pad, pad))
    dark_canvas.alpha_composite(im, (pad, pad))
    W2, H2 = light_canvas.size
    gap = 40
    gap_col = (64, 64, 64)
    canvas = Image.new("RGB", (W2 * 2 + gap, H2), gap_col)
    canvas.paste(light_canvas.convert("RGB"), (0, 0))
    canvas.paste(dark_canvas.convert("RGB"),  (W2 + gap, 0))
    # label strip
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/HelveticaNeue.ttc", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((pad, 10), "Kaggle light mode",
              fill=(120, 120, 120), font=font)
    draw.text((W2 + gap + pad, 10), "Kaggle dark mode",
              fill=(200, 200, 200), font=font)
    canvas.save(out, "PNG")
    print(f"wrote {out.name}")


def main() -> None:
    side_by_side(HERE / "fig1_hero.png",        HERE / "preview_fig1_dualbg.png")
    side_by_side(HERE / "fig2_saturation.png",  HERE / "preview_fig2_dualbg.png")
    side_by_side(HERE / "fig3_morphospace.png", HERE / "preview_fig3_dualbg.png")
    side_by_side(HERE / "fig4_findings.png",    HERE / "preview_fig4_dualbg.png")
    side_by_side(HERE / "thumbnail.png",        HERE / "preview_thumbnail_dualbg.png")


if __name__ == "__main__":
    main()
