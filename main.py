"""Sim-World 3D: Simulador de Humanoide Articulado con Aprendizaje por Refuerzo (PPO)."""

from __future__ import annotations

import argparse
import os
import sys
import time
import webbrowser
from pathlib import Path

# Evita contención de hilos BLAS/OpenMP frente a MuJoCo Rollout en ARM y x86
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

# Auto-redirección al entorno virtual local si se ejecuta con otro intérprete Python
_VENV_PY = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    try:
        import mujoco  # noqa: F401
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import webview  # noqa: F401
        import websockets  # noqa: F401
    except ImportError:
        os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import webview

from config import DEFAULT_GOAL_DIST
from server import RLSimServer


def _compute_window_size() -> tuple[int, int]:
    """Calcula un tamaño cómodo dentro de la pantalla sin desbordar la barra de menú."""
    try:
        screens = webview.screens
        if screens:
            scr = screens[0]
            w = min(1440, max(1080, int(scr.width * 0.92)))
            h = min(880, max(680, int(scr.height * 0.86)))
            return w, h
    except Exception:
        pass
    return 1320, 780


def main() -> None:
    parser = argparse.ArgumentParser(description="Sim-World 3D · Humanoide RL (PPO)")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Abre el simulador 3D en el navegador predeterminado en lugar de ventana nativa.",
    )
    parser.add_argument(
        "--goal",
        type=float,
        default=DEFAULT_GOAL_DIST,
        help="Distancia de la línea de meta en metros (por defecto 25m).",
    )
    args = parser.parse_args()

    sim_server = RLSimServer(goal_dist=args.goal)
    url = sim_server.start()

    try:
        if args.browser:
            print(f"Sim-World 3D activo en {url} (Ctrl+C para salir)")
            webbrowser.open(url)
            while True:
                time.sleep(0.5)
        else:
            win_w, win_h = _compute_window_size()
            webview.create_window(
                title="Sim-World 3D · Humanoide con Aprendizaje por Refuerzo (PPO)",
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
