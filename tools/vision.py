import asyncio
import time
import subprocess
from pathlib import Path
from core.config import load_config
from tools.registry import tool, ToolResult

_MAX_SCREENSHOTS_KEPT = 10

def _prune_old_files(directory: Path, prefix: str, keep: int) -> int:
    """Keep only the newest screenshots to prevent unbounded storage growth."""
    if not directory.is_dir():
        return 0
    try:
        candidates = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.name.startswith(prefix)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return 0
    deleted = 0
    for stale in candidates[keep:]:
        try:
            stale.unlink()
            deleted += 1
        except OSError:
            pass
    return deleted

@tool(name="capture_screen", verify=False, category="system")
async def capture_screen() -> ToolResult:
    """Takes a screenshot of the user's monitors. ALWAYS use this tool when the user asks you to look at their screen or read their code.
    
    Privacy note: screenshots may contain sensitive content.
    """
    cfg = load_config()
    sandbox = cfg.resolve(cfg.tools.sandbox_dir)
    sandbox.mkdir(parents=True, exist_ok=True)

    pruned = _prune_old_files(sandbox, "screenshot_", _MAX_SCREENSHOTS_KEPT)

    filename = f"screenshot_{time.time():.3f}.jpg"
    filepath = sandbox / filename

    captured = False
    error_reasons = []

    # 1. Try native KDE Spectacle (fastest on KDE Wayland)
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["spectacle", "-b", "-n", "-o", str(filepath)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and filepath.exists() and filepath.stat().st_size > 0:
            captured = True
        else:
            error_reasons.append(f"spectacle: {result.stderr.strip() or 'failed'}")
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        error_reasons.append(f"spectacle: {e}")

    # 2. Try Pillow ImageGrab (cross-platform Windows, Mac, Linux X11)
    if not captured:
        try:
            def _grab_pil() -> bool:
                from PIL import ImageGrab
                img = ImageGrab.grab()
                img.save(str(filepath), "JPEG", quality=85)
                return filepath.exists() and filepath.stat().st_size > 0

            captured = await asyncio.to_thread(_grab_pil)
        except Exception as e:
            error_reasons.append(f"ImageGrab: {e}")

    # 3. Try generic Linux Wayland (grim)
    if not captured:
        try:
            res = await asyncio.to_thread(
                subprocess.run,
                ["grim", str(filepath)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode == 0 and filepath.exists() and filepath.stat().st_size > 0:
                captured = True
            else:
                error_reasons.append(f"grim: {res.stderr.strip() or 'failed'}")
        except Exception as e:
            error_reasons.append(f"grim: {e}")

    if not captured:
        return ToolResult(
            success=False,
            error=f"Failed to capture screen across all backends. Errors: {'; '.join(error_reasons)}"
        )

    # Attach base64 data for multimodal consumption
    import base64
    try:
        with open(filepath, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        b64_data = ""

    return ToolResult(
        success=True,
        data=f"Screenshot captured successfully: {filepath}",
        metadata={
            "path": str(filepath),
            "base64": b64_data,
            "pruned_old_files": pruned,
            "retained_max": _MAX_SCREENSHOTS_KEPT,
            "privacy_note": "May contain sensitive content; user is responsible.",
        },
    )
