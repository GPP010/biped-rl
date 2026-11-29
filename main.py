"""Sim-World 3D: Articulated Humanoid Simulator with Reinforcement Learning (PPO)."""

from __future__ import annotations

import argparse
import os
import sys
import time
import webbrowser
from pathlib import Path

# Prevent BLAS/OpenMP thread contention against MuJoCo Rollout on ARM and x86
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

# Auto-relaunch inside local virtual environment when invoked with another Python interpreter (macOS/Linux/Windows)
_VENV_PY = (
    Path(__file__).resolve().parent
    / ".venv"
    / ("Scripts" if os.name == "nt" else "bin")
    / ("python.exe" if os.name == "nt" else "python")
)
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    try:
        import mujoco  # noqa: F401
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import websockets  # noqa: F401
    except ImportError:
        os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

from config import DEFAULT_GOAL_DIST
from server import RLSimServer


def _compute_window_size(webview_mod: object) -> tuple[int, int]:
    """Compute a comfortable window size within the display without overflowing the menu bar."""
    try:
        screens = getattr(webview_mod, "screens", None)
        if screens:
            scr = screens[0]
            w = min(1440, max(1080, int(scr.width * 0.92)))
            h = min(880, max(680, int(scr.height * 0.86)))
            return w, h
    except Exception:
        pass
    return 1320, 780


def main() -> None:
    parser = argparse.ArgumentParser(description="Sim-World 3D · Humanoid RL (PPO)")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open the 3D simulator in the default web browser instead of a native window.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Train at maximum speed in the console without the 3D viewer or WebSocket server.",
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=None,
        help="Maximum number of PPO updates in --headless mode (unlimited by default).",
    )
    parser.add_argument(
        "--goal",
        type=float,
        default=DEFAULT_GOAL_DIST,
        help=f"Finish line distance in meters (default {int(DEFAULT_GOAL_DIST)}m).",
    )
    args = parser.parse_args()

    sim_server = RLSimServer(goal_dist=args.goal)

    if args.headless:
        sim_server.run_headless(max_updates=args.updates)
        return

    url = sim_server.start()

    try:
        if args.browser:
            print(f"Sim-World 3D running at {url} (Ctrl+C to exit)")
            webbrowser.open(url)
            while True:
                time.sleep(0.5)
        else:
            import webview

            win_w, win_h = _compute_window_size(webview)
            webview.create_window(
                title="Sim-World 3D · Humanoid Reinforcement Learning (PPO)",
                url=url,
                width=win_w,
                height=win_h,
                min_size=(1020, 640),
                resizable=True,
                background_color="#070b14",
            )
            webview.start(debug=False)
    except KeyboardInterrupt:
        pass
    finally:
        sim_server.stop()


if __name__ == "__main__":
    main()
