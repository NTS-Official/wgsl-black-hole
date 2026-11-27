"""Build the equirectangular sky plate from the source TIFF.

The source is a rectangular crop rather than a true 360 degree panorama: its
first and last columns are unrelated, so sampling it with `fract(longitude/2pi)`
puts those two columns side by side at the meridian and draws a bright vertical
line across the sky.

Three repairs were tried before this one.  A cross-fade in a narrow border band
keeps the seam visible, because the two sides differ in content and not merely
in level; squeezing that difference into a narrow band only trades a line for a
smudge.  Mirroring the plate (`[half, reversed(half)]`) makes the wrap perfectly
continuous, but it introduces a mirror axis down the middle of the plate, and a
mirrored nebula reads as a bright ridge along that axis.  Global levelling
(`plate -= offset * ramp`) closes the seam exactly but drags the plate's mean
brightness up by about 15%, because the ramp is added over the whole width
instead of being centred.

The repair used here is the same ramp, made mean-preserving.  For each row the
column difference `d = last - first` is subtracted as `d * (x / (W - 1) - 0.5)`,
which closes the wrap (`x = W - 1` gains `-d/2`, `x = 0` gains `+d/2`) while its
own mean over the row is exactly zero, so the plate keeps its brightness and
only picks up a gentle left-to-right tilt of at most half the seam step.  The
tilt is applied on the *decoded* image and repeated, because the JPEG encoder
reintroduces a sub-unit mismatch at the borders on every save; two passes take
the residual below the noise floor of the plate itself.
"""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "resources" / "weic2608a.tif"
DEST = ROOT / "src" / "assets" / "sky.jpg"
WIDTH = 2048
HEIGHT = 1024
QUALITY = 90
PASSES = 3


def seam_step(data: np.ndarray) -> float:
    return float(np.abs(data[:, 0, :] - data[:, -1, :]).mean())


def close_wrap(data: np.ndarray) -> np.ndarray:
    """Remove the wrap mismatch with a mean-preserving horizontal ramp."""
    offset = data[:, -1, :] - data[:, 0, :]
    ramp = np.linspace(-0.5, 0.5, data.shape[1], dtype=np.float32)
    return data - offset[:, None, :] * ramp[None, :, None]


def main() -> None:
    source = Image.open(SOURCE).convert("RGB")
    print(f"source {source.size} aspect {source.size[0] / source.size[1]:.4f}")

    plate = np.asarray(source.resize((WIDTH, HEIGHT), Image.LANCZOS), dtype=np.float32)
    print(f"wrap step {seam_step(plate):.2f} (>0 means the borders disagree)")

    for attempt in range(PASSES):
        Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).save(
            DEST, quality=QUALITY, subsampling=0, progressive=True, optimize=True
        )
        decoded = np.asarray(Image.open(DEST).convert("RGB"), dtype=np.float32)
        residual = seam_step(decoded)
        print(f"pass {attempt + 1}: decoded wrap step {residual:.2f}")
        if residual < 0.35:
            break
        plate = close_wrap(decoded)

    final = np.asarray(Image.open(DEST).convert("RGB"), dtype=np.float32)
    print(f"size {WIDTH}x{HEIGHT} mean {final.mean():.2f} wrap step {seam_step(final):.2f}")
    print(f"bytes {DEST.stat().st_size}")


if __name__ == "__main__":
    main()
