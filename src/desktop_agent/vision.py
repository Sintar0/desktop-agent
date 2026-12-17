"""Tier 2 : fallback vision ponctuel via spectacle + Citron T11 (strictement 1 image max).

- Capture en mémoire / dossier temporaire supprimé immédiatement (zéro persistance hors debug).
- Respecte les limites Citron T11 (1 image par requête, <= 8 Mio, redimensionnée à max_dim).
- Coordonnées normalisées 0..1000 retournées par le modèle et converties en pixels écran/fenêtre.
"""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(slots=True)
class VisionFrame:
    """Image capturée en mémoire prête pour un appel Citron T11 (1 image max)."""

    data_uri: str
    orig_w: int
    orig_h: int
    scaled_w: int
    scaled_h: int
    bytes_len: int
    capture_ms: float
    encode_ms: float
    mode: str = "active_window"

    def norm_to_pixels(self, nx: float, ny: float) -> tuple[int, int]:
        """Convertit des coordonnées normalisées 0..1000 en pixels de l'image source."""
        clamped_x = min(max(nx, 0.0), 1000.0)
        clamped_y = min(max(ny, 0.0), 1000.0)
        return (
            int(round(clamped_x / 1000.0 * self.orig_w)),
            int(round(clamped_y / 1000.0 * self.orig_h)),
        )


def capture_screen_jpeg(
    *,
    active_window: bool = True,
    max_dim: int = 1280,
    quality: int = 82,
    save_debug_path: str | Path | None = None,
) -> VisionFrame:
    """Capture la fenêtre active (ou l'écran) via spectacle et encode en JPEG data URI."""
    if not shutil.which("spectacle"):
        raise RuntimeError("spectacle introuvable sur le système")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="desktop-agent-cap-") as tmpdir:
        out_png = Path(tmpdir) / "frame.png"
        cmd = ["spectacle", "-b", "-n", "-o", str(out_png)]
        cmd.insert(2, "-a" if active_window else "-f")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8.0, check=False)
        if proc.returncode != 0 or not out_png.exists():
            # Fallback plein écran si aucune fenêtre active n'est capturable par -a
            if active_window:
                cmd_full = ["spectacle", "-b", "-f", "-n", "-o", str(out_png)]
                proc2 = subprocess.run(cmd_full, capture_output=True, text=True, timeout=8.0, check=False)
                if proc2.returncode != 0 or not out_png.exists():
                    raise RuntimeError(f"Échec capture spectacle: {proc2.stderr.strip() or proc.stderr.strip()}")
                active_window = False
            else:
                raise RuntimeError(f"Échec capture spectacle: {proc.stderr.strip()}")
        capture_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with Image.open(out_png) as img:
            orig_w, orig_h = img.size
            rgb = img.convert("RGB")
            if max(orig_w, orig_h) > max_dim:
                rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            scaled_w, scaled_h = rgb.size

            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            jpeg_bytes = buf.getvalue()

        if save_debug_path is not None:
            Path(save_debug_path).write_bytes(jpeg_bytes)

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        encode_ms = (time.perf_counter() - t1) * 1000.0

    return VisionFrame(
        data_uri=f"data:image/jpeg;base64,{b64}",
        orig_w=orig_w,
        orig_h=orig_h,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        bytes_len=len(jpeg_bytes),
        capture_ms=capture_ms,
        encode_ms=encode_ms,
        mode="active_window" if active_window else "fullscreen",
    )
