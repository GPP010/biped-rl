"""Definición única de la pista de 200 metros y sus obstáculos físicos en MuJoCo y Three.js."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

TRACK_LENGTH = 200.0
TRACK_HALF_WIDTH = 1.80
TRACK_START_X = -8.0
TRACK_END_X = 212.0
OBS_LOOKAHEAD = 2
OBS_FEAT_PER_OBST = 5
OBST_OBS_DIM = OBS_LOOKAHEAD * OBS_FEAT_PER_OBST

VISION_FOV_DEG = 60.0
VISION_N_RAYS = 9
VISION_RANGE = 16.0
VISION_OBS_DIM = VISION_N_RAYS * 2

ObstacleKind = Literal["step", "block", "hurdle", "ramp"]


@dataclass(frozen=True)
class TrackObstacle:
    """Obstáculo lógico de la pista (puede generar uno o varios geoms físicos)."""

    name: str
    kind: ObstacleKind
    x: float
    y: float
    half_x: float
    half_y: float
    height: float
    ramp_run: float = 0.0  # Longitud horizontal de cada rampa (subida/bajada) si kind == "ramp"
    label: str = ""

    @property
    def x_min(self) -> float:
        return self.x - self.half_x - self.ramp_run

    @property
    def x_max(self) -> float:
        return self.x + self.half_x + self.ramp_run

    @property
    def total_len_x(self) -> float:
        return 2.0 * (self.half_x + self.ramp_run)


# Pista única de 200m con secuencia progresiva de obstáculos variados (desde x=8.5m hasta x=190m)
TRACK_OBSTACLES: tuple[TrackObstacle, ...] = (
    TrackObstacle(
        name="step_01", kind="step", x=9.0, y=0.0, half_x=0.80, half_y=TRACK_HALF_WIDTH,
        height=0.085, label="Escalón bajo",
    ),
    TrackObstacle(
        name="block_02", kind="block", x=18.5, y=0.0, half_x=0.36, half_y=0.52,
        height=0.66, label="Bloque central",
    ),
    TrackObstacle(
        name="hurdle_03", kind="hurdle", x=29.0, y=0.0, half_x=0.06, half_y=TRACK_HALF_WIDTH,
        height=0.135, label="Valla baja",
    ),
    TrackObstacle(
        name="ramp_04", kind="ramp", x=41.5, y=0.0, half_x=0.75, half_y=TRACK_HALF_WIDTH,
        height=0.22, ramp_run=1.55, label="Rampa y puente",
    ),
    TrackObstacle(
        name="block_05", kind="block", x=55.5, y=0.82, half_x=0.36, half_y=0.98,
        height=0.72, label="Barrera izquierda",
    ),
    TrackObstacle(
        name="hurdle_06", kind="hurdle", x=68.5, y=0.0, half_x=0.06, half_y=TRACK_HALF_WIDTH,
        height=0.17, label="Valla media",
    ),
    TrackObstacle(
        name="block_07", kind="block", x=81.5, y=-0.82, half_x=0.36, half_y=0.98,
        height=0.72, label="Barrera derecha",
    ),
    # Doble escalón tipo podio
    TrackObstacle(
        name="step_08a", kind="step", x=95.0, y=0.0, half_x=1.45, half_y=TRACK_HALF_WIDTH,
        height=0.095, label="Podio base",
    ),
    TrackObstacle(
        name="step_08b", kind="step", x=95.0, y=0.0, half_x=0.65, half_y=TRACK_HALF_WIDTH,
        height=0.185, label="Podio superior",
    ),
    # Slalom alterno
    TrackObstacle(
        name="block_09a", kind="block", x=109.5, y=0.78, half_x=0.35, half_y=0.72,
        height=0.74, label="Slalom izq.",
    ),
    TrackObstacle(
        name="block_09b", kind="block", x=117.0, y=-0.78, half_x=0.35, half_y=0.72,
        height=0.74, label="Slalom der.",
    ),
    TrackObstacle(
        name="hurdle_10", kind="hurdle", x=130.5, y=0.0, half_x=0.06, half_y=TRACK_HALF_WIDTH,
        height=0.20, label="Valla alta",
    ),
    TrackObstacle(
        name="ramp_11", kind="ramp", x=145.5, y=0.0, half_x=0.90, half_y=TRACK_HALF_WIDTH,
        height=0.26, ramp_run=1.80, label="Meseta elevada",
    ),
    TrackObstacle(
        name="block_12", kind="block", x=161.0, y=0.0, half_x=0.38, half_y=0.62,
        height=0.76, label="Muro central",
    ),
    TrackObstacle(
        name="hurdle_13", kind="hurdle", x=174.5, y=0.0, half_x=0.06, half_y=TRACK_HALF_WIDTH,
        height=0.19, label="Valla sprint",
    ),
    TrackObstacle(
        name="step_14", kind="step", x=187.5, y=0.0, half_x=0.95, half_y=TRACK_HALF_WIDTH,
        height=0.12, label="Último escalón",
    ),
)

# Geometría física y lógica vectorizada (precalculada 1 sola vez)
_LOGICAL_OBST: list[TrackObstacle] = []
for _ob in TRACK_OBSTACLES:
    if _ob.name == "step_08b":
        # El podio superior comparte posición X con el inferior; se fusiona en el sensor
        continue
    if _ob.name == "step_08a":
        _LOGICAL_OBST.append(
            TrackObstacle(
                name="step_08", kind="step", x=95.0, y=0.0, half_x=1.45, half_y=TRACK_HALF_WIDTH,
                height=0.185, label="Podio doble",
            )
        )
    else:
        _LOGICAL_OBST.append(_ob)

_LOG_X_MIN = np.array([o.x_min for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_X_MAX = np.array([o.x_max for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_Y = np.array([o.y for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_H = np.array([o.height for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_LEN = np.array([o.total_len_x for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_HW = np.array([o.half_y for o in _LOGICAL_OBST], dtype=np.float64)
_LOG_IS_BLOCK = np.array([o.kind == "block" for o in _LOGICAL_OBST], dtype=bool)
_LOG_NEEDS_CLEAR = np.array([o.kind in ("step", "hurdle") for o in _LOGICAL_OBST], dtype=bool)
_NUM_LOGICAL = len(_LOGICAL_OBST)
NUM_LOGICAL_OBST = _NUM_LOGICAL

# Superficies de apoyo (escalones y rampas) precalculadas en arrays contiguos NumPy
_SURF_STEP = [o for o in TRACK_OBSTACLES if o.kind == "step"]
_SURF_RAMP = [o for o in TRACK_OBSTACLES if o.kind == "ramp"]

_STEP_X0 = np.array([o.x - o.half_x for o in _SURF_STEP], dtype=np.float64)
_STEP_X1 = np.array([o.x + o.half_x for o in _SURF_STEP], dtype=np.float64)
_STEP_YA = np.array([o.y for o in _SURF_STEP], dtype=np.float64)
_STEP_HY = np.array([o.half_y for o in _SURF_STEP], dtype=np.float64)
_STEP_H = np.array([o.height for o in _SURF_STEP], dtype=np.float64)
_STEP_MIN_X = float(_STEP_X0.min()) if _STEP_H.size > 0 else 1e9
_STEP_MAX_X = float(_STEP_X1.max()) if _STEP_H.size > 0 else -1e9

_RAMP_XD0 = np.array([o.x - o.half_x for o in _SURF_RAMP], dtype=np.float64)
_RAMP_XD1 = np.array([o.x + o.half_x for o in _SURF_RAMP], dtype=np.float64)
_RAMP_XU0 = np.array([o.x - o.half_x - o.ramp_run for o in _SURF_RAMP], dtype=np.float64)
_RAMP_XDN1 = np.array([o.x + o.half_x + o.ramp_run for o in _SURF_RAMP], dtype=np.float64)
_RAMP_YA = np.array([o.y for o in _SURF_RAMP], dtype=np.float64)
_RAMP_HY = np.array([o.half_y for o in _SURF_RAMP], dtype=np.float64)
_RAMP_INV_RUN = np.array([1.0 / max(1e-6, o.ramp_run) for o in _SURF_RAMP], dtype=np.float64)
_RAMP_H = np.array([o.height for o in _SURF_RAMP], dtype=np.float64)
_RAMP_MIN_X = float(_RAMP_XU0.min()) if _RAMP_H.size > 0 else 1e9
_RAMP_MAX_X = float(_RAMP_XDN1.max()) if _RAMP_H.size > 0 else -1e9

# Cajas geométricas de obstáculos (los bordes laterales curb_l/curb_r se resuelven analíticamente)
_CURB_INNER_Y = np.float32(TRACK_HALF_WIDTH)
_CURB_OUTER_Y = np.float32(TRACK_HALF_WIDTH + 0.20)
_CURB_HEIGHT = np.float32(0.36)
_CURB_X_MIN = np.float32(TRACK_START_X)
_CURB_X_MAX = np.float32(TRACK_END_X)

_vis_boxes: list[tuple[float, float, float, float, float, float]] = []
for _ob in TRACK_OBSTACLES:
    if _ob.kind == "ramp":
        _deck_hz = 0.5 * _ob.height
        _vis_boxes.append((_ob.x, _ob.y, _deck_hz, _ob.half_x, _ob.half_y, _deck_hz))
        for _sign_s in (-1.0, 1.0):
            for _frac, _hfrac in ((0.25, 0.25), (0.75, 0.75)):
                _sx = _ob.x + _sign_s * (_ob.half_x + _ob.ramp_run * (1.0 - _frac))
                _sh = _ob.height * _hfrac
                _vis_boxes.append((_sx, _ob.y, 0.5 * _sh, 0.25 * _ob.ramp_run, _ob.half_y, 0.5 * _sh))
    else:
        _hz = 0.5 * _ob.height
        _vis_boxes.append((_ob.x, _ob.y, _hz, _ob.half_x, _ob.half_y, _hz))

_VIS_B = np.array(_vis_boxes, dtype=np.float32) if _vis_boxes else np.zeros((0, 6), dtype=np.float32)
_VIS_MIN_X = np.ascontiguousarray(_VIS_B[:, 0] - _VIS_B[:, 3])
_VIS_MAX_X = np.ascontiguousarray(_VIS_B[:, 0] + _VIS_B[:, 3])
_VIS_MIN_Y = np.ascontiguousarray(_VIS_B[:, 1] - _VIS_B[:, 4])
_VIS_MAX_Y = np.ascontiguousarray(_VIS_B[:, 1] + _VIS_B[:, 4])
_VIS_MIN_Z = np.ascontiguousarray(_VIS_B[:, 2] - _VIS_B[:, 5])
_VIS_TOP_Z = np.ascontiguousarray(_VIS_B[:, 2] + _VIS_B[:, 5])
_VIS_AZ_RAD = np.deg2rad(np.linspace(-0.5 * VISION_FOV_DEG, 0.5 * VISION_FOV_DEG, VISION_N_RAYS))
_VIS_COS_AZ = np.cos(_VIS_AZ_RAD).astype(np.float32)
_VIS_SIN_AZ = np.sin(_VIS_AZ_RAD).astype(np.float32)
_VIS_HALF_VFOV = np.float32(math.radians(0.5 * VISION_FOV_DEG))
_VIS_R_MAX = np.float32(VISION_RANGE)
_VIS_INV_R = np.float32(1.0 / VISION_RANGE)


def _ramp_params(ob: TrackObstacle) -> tuple[float, float, float, float, float]:
    """Devuelve (theta_rad, half_len, half_thick, z_center, deck_half_z) exactos para rampa sin escalón."""
    theta = math.atan2(ob.height, ob.ramp_run)
    slope_half_len = 0.5 * math.hypot(ob.ramp_run, ob.height)
    half_thick = 0.045
    z_center = 0.5 * ob.height - half_thick * math.cos(theta)
    deck_half_z = 0.5 * ob.height
    return theta, slope_half_len, half_thick, z_center, deck_half_z


def build_track_xml(base_xml_path: Path) -> str:
    """Inyecta en el XML de MuJoCo la pista única de 200m, bordes laterales y obstáculos."""
    xml = base_xml_path.read_text(encoding="utf-8")
    track_cx = 0.5 * (TRACK_START_X + TRACK_END_X)
    track_half_len = 0.5 * (TRACK_END_X - TRACK_START_X)

    # Ajusta la representación del suelo base para encuadrar los 200+ metros
    xml = xml.replace(
        'pos="0 0 0" size="250 45 0.1"',
        f'pos="{track_cx:.2f} 0 0" size="{track_half_len + 40:.1f} 12 0.1"',
    )

    geoms: list[str] = []
    # Bordes físicos de contención lateral de la pista única (y = +-1.90m)
    curb_y = TRACK_HALF_WIDTH + 0.10
    for side, s_name in ((1.0, "curb_l"), (-1.0, "curb_r")):
        geoms.append(
            f'<geom name="{s_name}" type="box" pos="{track_cx:.2f} {side * curb_y:.3f} 0.18" '
            f'size="{track_half_len:.2f} 0.10 0.18" condim="3" friction="0.6 0.01 0.005" '
            f'rgba="0.14 0.19 0.28 1"/>'
        )

    for ob in TRACK_OBSTACLES:
        if ob.kind == "step":
            hz = 0.5 * ob.height
            geoms.append(
                f'<geom name="{ob.name}" type="box" pos="{ob.x:.3f} {ob.y:.3f} {hz:.4f}" '
                f'size="{ob.half_x:.3f} {ob.half_y:.3f} {hz:.4f}" condim="4" '
                f'friction="1.08 0.008 0.004" solref="0.012 0.90" solimp="0.92 0.985 0.001" rgba="0.18 0.58 0.85 1"/>'
            )
        elif ob.kind == "hurdle":
            hz = 0.5 * ob.height
            geoms.append(
                f'<geom name="{ob.name}" type="box" pos="{ob.x:.3f} {ob.y:.3f} {hz:.4f}" '
                f'size="{ob.half_x:.3f} {ob.half_y:.3f} {hz:.4f}" condim="3" '
                f'friction="0.72 0.008 0.004" solref="0.009 0.98" solimp="0.93 0.985 0.001" rgba="0.96 0.62 0.04 1"/>'
            )
        elif ob.kind == "block":
            hz = 0.5 * ob.height
            geoms.append(
                f'<geom name="{ob.name}" type="box" pos="{ob.x:.3f} {ob.y:.3f} {hz:.4f}" '
                f'size="{ob.half_x:.3f} {ob.half_y:.3f} {hz:.4f}" condim="3" '
                f'friction="0.75 0.008 0.004" solref="0.009 0.98" solimp="0.93 0.985 0.001" rgba="0.95 0.25 0.37 1"/>'
            )
        elif ob.kind == "ramp":
            theta, slope_hl, slope_ht, z_c, deck_hz = _ramp_params(ob)
            deg = math.degrees(theta)
            # La rampa sube hacia +x: euler="0 -deg 0"
            up_cx = ob.x - ob.half_x - 0.5 * ob.ramp_run + slope_ht * math.sin(theta)
            dn_cx = ob.x + ob.half_x + 0.5 * ob.ramp_run - slope_ht * math.sin(theta)
            geoms.append(
                f'<geom name="{ob.name}_up" type="box" pos="{up_cx:.4f} {ob.y:.3f} {z_c:.4f}" '
                f'euler="0 -{deg:.4f} 0" size="{slope_hl:.4f} {ob.half_y:.3f} {slope_ht:.4f}" '
                f'condim="4" friction="1.10 0.008 0.004" solref="0.012 0.90" solimp="0.92 0.985 0.001" rgba="0.06 0.72 0.51 1"/>'
            )
            geoms.append(
                f'<geom name="{ob.name}_deck" type="box" pos="{ob.x:.3f} {ob.y:.3f} {deck_hz:.4f}" '
                f'size="{ob.half_x:.3f} {ob.half_y:.3f} {deck_hz:.4f}" '
                f'condim="4" friction="1.10 0.008 0.004" solref="0.012 0.90" solimp="0.92 0.985 0.001" rgba="0.06 0.72 0.51 1"/>'
            )
            geoms.append(
                f'<geom name="{ob.name}_dn" type="box" pos="{dn_cx:.4f} {ob.y:.3f} {z_c:.4f}" '
                f'euler="0 {deg:.4f} 0" size="{slope_hl:.4f} {ob.half_y:.3f} {slope_ht:.4f}" '
                f'condim="4" friction="1.10 0.008 0.004" solref="0.012 0.90" solimp="0.92 0.985 0.001" rgba="0.06 0.72 0.51 1"/>'
            )

    xml_block = "\n    ".join(geoms)
    return xml.replace("</worldbody>", f"    {xml_block}\n  </worldbody>", 1)


def ground_height_scalar(x: float, y: float) -> float:
    """Altura de la superficie de apoyo (suelo/escalón/rampa) en el punto (x, y)."""
    gz = 0.0
    for ob in _SURF_STEP:
        if (ob.x - ob.half_x) <= x <= (ob.x + ob.half_x) and abs(y - ob.y) <= ob.half_y:
            if ob.height > gz:
                gz = ob.height
    for ob in _SURF_RAMP:
        if abs(y - ob.y) > ob.half_y:
            continue
        x_d0 = ob.x - ob.half_x
        x_d1 = ob.x + ob.half_x
        x_u0 = x_d0 - ob.ramp_run
        x_dn1 = x_d1 + ob.ramp_run
        if x_d0 <= x <= x_d1:
            gz = max(gz, ob.height)
        elif x_u0 <= x < x_d0:
            gz = max(gz, ob.height * ((x - x_u0) / ob.ramp_run))
        elif x_d1 < x <= x_dn1:
            gz = max(gz, ob.height * ((x_dn1 - x) / ob.ramp_run))
    return gz


def ground_heights_batch(
    x: np.ndarray, y: np.ndarray, out: np.ndarray | None = None
) -> np.ndarray:
    """Altura exacta de apoyo bajo cada corredor en lote NumPy vectorizado."""
    if out is None:
        gz = np.zeros_like(x, dtype=np.float64)
    else:
        gz = out
        gz.fill(0.0)
    x_min = float(x.min())
    x_max = float(x.max())
    if _STEP_H.size > 0 and x_max >= _STEP_MIN_X and x_min <= _STEP_MAX_X:
        x_col = x[:, None]
        y_col = y[:, None]
        in_step = (
            (x_col >= _STEP_X0)
            & (x_col <= _STEP_X1)
            & (np.abs(y_col - _STEP_YA) <= _STEP_HY)
        )
        if in_step.any():
            gz[:] = (in_step * _STEP_H).max(axis=1)
    if _RAMP_H.size > 0 and x_max >= _RAMP_MIN_X and x_min <= _RAMP_MAX_X:
        x_col = x[:, None]
        y_col = y[:, None]
        in_r = (
            (np.abs(y_col - _RAMP_YA) <= _RAMP_HY)
            & (x_col >= _RAMP_XU0)
            & (x_col <= _RAMP_XDN1)
        )
        if in_r.any():
            h_up = np.clip((x_col - _RAMP_XU0) * _RAMP_INV_RUN, 0.0, 1.0)
            h_dn = np.clip((_RAMP_XDN1 - x_col) * _RAMP_INV_RUN, 0.0, 1.0)
            h_ramp = np.where(x_col <= _RAMP_XD0, h_up, np.where(x_col >= _RAMP_XD1, h_dn, 1.0)) * _RAMP_H
            np.maximum(gz, np.where(in_r, h_ramp, 0.0).max(axis=1), out=gz)
    return gz


def next_obstacles_features_batch(
    x: np.ndarray, y: np.ndarray, goal_dist: float, out: np.ndarray | None = None
) -> np.ndarray:
    """Devuelve 10 rasgos egocéntricos simétricos para los próximos 2 obstáculos."""
    n = x.shape[0]
    if out is None:
        out = np.zeros((n, OBST_OBS_DIM), dtype=np.float32)
    else:
        out.fill(0.0)

    max_x = min(goal_dist + 0.5, _LOG_X_MAX[-1] + 1.0) if _NUM_LOGICAL > 0 else goal_dist
    active_mask = (_LOG_X_MAX[None, :] > (x[:, None] - 0.15)) & (
        _LOG_X_MIN[None, :] < min(goal_dist + 0.5, max_x)
    )
    # Puntuamos obstáculos pasados como +inf para extraer los 2 primeros índices con argsort/argmin
    big = 1e6
    scores = np.where(active_mask, _LOG_X_MIN[None, :], big)
    order = np.argsort(scores, axis=1)[:, :OBS_LOOKAHEAD]
    row_idx = np.arange(n)[:, None]
    picked_scores = scores[row_idx, order]
    valid = picked_scores < (big * 0.5)

    for k in range(OBS_LOOKAHEAD):
        base = k * OBS_FEAT_PER_OBST
        idx_k = order[:, k]
        vk = valid[:, k]
        dx = np.where(vk, np.clip((_LOG_X_MIN[idx_k] - x) * 0.0625, -0.2, 1.0), 1.0)
        in_range = vk & (dx < 1.0)
        out[:, base] = dx
        out[:, base + 1] = np.where(in_range, _LOG_H[idx_k], 0.0)
        out[:, base + 2] = np.where(in_range, _LOG_LEN[idx_k] * 0.5, 0.0)
        out[:, base + 3] = np.where(in_range, np.clip((_LOG_Y[idx_k] - y) * 0.5, -1.0, 1.0), 0.0)
        out[:, base + 4] = np.where(in_range, _LOG_HW[idx_k] * 0.5, 0.0)
    return out


def obstacle_reward_batch(
    x: np.ndarray,
    y: np.ndarray,
    next_idx: np.ndarray,
    upright: np.ndarray,
    swing_clear: np.ndarray,
    vel_gate: np.ndarray,
    goal_dist: float,
) -> np.ndarray:
    """Recompensa por superación de obstáculos, elevación plantar ante vallas y esquiva simétrica."""
    if _NUM_LOGICAL == 0:
        return np.zeros_like(x, dtype=np.float64)

    has_next = next_idx < _NUM_LOGICAL
    safe_i = np.minimum(next_idx, _NUM_LOGICAL - 1)
    within_goal = _LOG_X_MIN[safe_i] < goal_dist
    active = has_next & within_goal

    # 1. Hito al rebasar el obstáculo erguido (+18.0 una sola vez por obstáculo)
    cleared = active & (x > _LOG_X_MAX[safe_i])
    rew = np.where(cleared & (upright > 0.45), 18.0, 0.0)
    if cleared.any():
        np.add(next_idx, cleared, out=next_idx)
        safe_i = np.minimum(next_idx, _NUM_LOGICAL - 1)
        active = (next_idx < _NUM_LOGICAL) & (_LOG_X_MIN[safe_i] < goal_dist)

    # 2. Guiado anticipado simétrico ante obstáculo próximo:
    #    - Bloque (< 5.5m): anticipación lateral temprana para esquivar con curva suave
    #    - Escalón/Valla (< 2.2m): elevación limpia del pie durante el ataque
    dx = _LOG_X_MIN[safe_i] - x
    is_blk = _LOG_IS_BLOCK[safe_i]
    needs_clr = _LOG_NEEDS_CLEAR[safe_i]

    blk_near = active & is_blk & (dx > -0.25) & (dx < 5.50)
    if blk_near.any():
        bi = np.flatnonzero(blk_near)
        si = safe_i[bi]
        lat_clear = np.abs(y[bi] - _LOG_Y[si]) - (_LOG_HW[si] + 0.24)
        blocked = np.maximum(0.0, -lat_clear)
        cleared_lat = np.clip(lat_clear, 0.0, 0.40)
        prox = np.clip((5.50 - dx[bi]) * (1.0 / 5.50), 0.0, 1.0)
        rew[bi] += (0.60 * cleared_lat * vel_gate[bi] - 1.40 * blocked) * prox * upright[bi]

    jump_near = active & needs_clr & (dx > -0.35) & (dx < 2.20)
    if jump_near.any():
        ji = np.flatnonzero(jump_near)
        rew[ji] += 1.85 * np.minimum(0.32, swing_clear[ji]) * vel_gate[ji] * upright[ji]

    return rew


_VIS_CACHE: dict[int, dict[str, np.ndarray]] = {}


def _get_vis_bufs(n: int) -> dict[str, np.ndarray]:
    bufs = _VIS_CACHE.get(n)
    if bufs is None:
        bufs = {
            "dx": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "dy": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "tmp": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "inv_dx": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "inv_dy": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "best_t": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "best_h": np.empty((n, VISION_N_RAYS), dtype=np.float32),
            "prox": np.empty((n, VISION_N_RAYS), dtype=np.float32),
        }
        _VIS_CACHE[n] = bufs
    return bufs


def vision_cone_60_batch(
    eye: np.ndarray,
    head_fwd: np.ndarray,
    return_points: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cono de visión 3D de 60° acoplado a la orientación real de la cabeza (9 haces simétricos)."""
    hx = head_fwd.astype(np.float32, copy=False)
    eye32 = eye.astype(np.float32, copy=False)
    n = eye32.shape[0]
    b = _get_vis_bufs(n)

    n_xy = np.hypot(hx[:, 0], hx[:, 1])
    valid_xy = n_xy > np.float32(1e-4)
    inv_n = np.float32(1.0) / np.where(valid_xy, n_xy, np.float32(1.0))
    fx = np.where(valid_xy, hx[:, 0] * inv_n, np.float32(1.0))
    fy = np.where(valid_xy, hx[:, 1] * inv_n, np.float32(0.0))

    dx, dy, tmp = b["dx"], b["dy"], b["tmp"]
    np.multiply(fx[:, None], _VIS_COS_AZ[None, :], out=dx)
    np.multiply(fy[:, None], _VIS_SIN_AZ[None, :], out=tmp)
    np.subtract(dx, tmp, out=dx)

    np.multiply(fy[:, None], _VIS_COS_AZ[None, :], out=dy)
    np.multiply(fx[:, None], _VIS_SIN_AZ[None, :], out=tmp)
    np.add(dy, tmp, out=dy)

    pitch = np.arcsin(np.clip(hx[:, 2], np.float32(-0.999), np.float32(0.999)))
    tan_lo_2 = np.tan(np.clip(pitch - _VIS_HALF_VFOV, np.float32(-1.42), np.float32(1.42)))[:, None]
    tan_hi_2 = np.tan(np.clip(pitch + _VIS_HALF_VFOV, np.float32(-1.42), np.float32(1.42)))[:, None]

    inv_dx, inv_dy = b["inv_dx"], b["inv_dy"]
    np.divide(np.float32(1.0), np.where(np.abs(dx) > np.float32(1e-6), dx, np.float32(1e-12)), out=inv_dx)
    np.divide(np.float32(1.0), np.where(np.abs(dy) > np.float32(1e-6), dy, np.float32(1e-12)), out=inv_dy)

    ex = eye32[:, 0, None]
    ey = eye32[:, 1, None]
    ez = eye32[:, 2, None]

    best_t, best_h = b["best_t"], b["best_h"]
    # Intersección analítica rápida con los dos bordillos laterales (y = +-1.80..2.00m)
    if float(np.abs(ey).max()) < float(_CURB_INNER_Y):
        np.copysign(_CURB_INNER_Y, dy, out=tmp)
        np.subtract(tmp, ey, out=tmp)
        np.multiply(tmp, inv_dy, out=tmp)  # t_curb
        d_c = np.maximum(np.float32(0.05), tmp)
        cx = ex + tmp * dx
        hit_c = (
            (np.abs(dy) > np.float32(1e-4))
            & (tmp >= np.float32(0.0))
            & (tmp <= _VIS_R_MAX)
            & (cx >= _CURB_X_MIN)
            & (cx <= _CURB_X_MAX)
            & (_CURB_HEIGHT >= (ez + d_c * tan_lo_2))
            & (np.float32(0.0) <= (ez + d_c * tan_hi_2))
        )
        np.copyto(best_t, np.float32(100.0))
        np.copyto(best_h, np.float32(0.0))
        best_t[hit_c] = tmp[hit_c]
        best_h[hit_c] = _CURB_HEIGHT
    else:
        best_t.fill(np.float32(100.0))
        best_h.fill(np.float32(0.0))
        tx_c0 = (_CURB_X_MIN - ex) * inv_dx
        tx_c1 = (_CURB_X_MAX - ex) * inv_dx
        tx_cm = np.minimum(tx_c0, tx_c1)
        tx_cM = np.maximum(tx_c0, tx_c1)

        ty_l0 = (_CURB_INNER_Y - ey) * inv_dy
        ty_l1 = (_CURB_OUTER_Y - ey) * inv_dy
        tmin_l = np.maximum(tx_cm, np.minimum(ty_l0, ty_l1))
        tmax_l = np.minimum(tx_cM, np.maximum(ty_l0, ty_l1))
        d_l = np.maximum(np.float32(0.05), tmin_l)
        hit_l = (
            (tmax_l >= np.maximum(np.float32(0.0), tmin_l))
            & (tmin_l <= _VIS_R_MAX)
            & (tmax_l > np.float32(1e-3))
            & (_CURB_HEIGHT >= (ez + d_l * tan_lo_2))
            & (np.float32(0.0) <= (ez + d_l * tan_hi_2))
        )

        ty_r0 = (-_CURB_OUTER_Y - ey) * inv_dy
        ty_r1 = (-_CURB_INNER_Y - ey) * inv_dy
        tmin_r = np.maximum(tx_cm, np.minimum(ty_r0, ty_r1))
        tmax_r = np.minimum(tx_cM, np.maximum(ty_r0, ty_r1))
        d_r = np.maximum(np.float32(0.05), tmin_r)
        hit_r = (
            (tmax_r >= np.maximum(np.float32(0.0), tmin_r))
            & (tmin_r <= _VIS_R_MAX)
            & (tmax_r > np.float32(1e-3))
            & (_CURB_HEIGHT >= (ez + d_r * tan_lo_2))
            & (np.float32(0.0) <= (ez + d_r * tan_hi_2))
        )
        if hit_l.any():
            tl = np.maximum(np.float32(0.0), tmin_l)
            m_l = hit_l & (tl < best_t)
            best_t[m_l] = tl[m_l]
            best_h[m_l] = _CURB_HEIGHT
        if hit_r.any():
            tr = np.maximum(np.float32(0.0), tmin_r)
            m_r = hit_r & (tr < best_t)
            best_t[m_r] = tr[m_r]
            best_h[m_r] = _CURB_HEIGHT

    # Obstáculos filtrados por ventana longitudinal [min(x)-1, max(x)+VISION_RANGE+0.5]
    x0 = float(eye32[:, 0].min()) - 1.0
    x1 = float(eye32[:, 0].max()) + VISION_RANGE + 0.5
    act = (_VIS_MAX_X >= x0) & (_VIS_MIN_X <= x1)
    if act.any():
        inv_dx3 = inv_dx[:, :, None]
        inv_dy3 = inv_dy[:, :, None]
        tx0 = (_VIS_MIN_X[act][None, None, :] - ex[:, :, None]) * inv_dx3
        tx1 = (_VIS_MAX_X[act][None, None, :] - ex[:, :, None]) * inv_dx3
        ty0 = (_VIS_MIN_Y[act][None, None, :] - ey[:, :, None]) * inv_dy3
        ty1 = (_VIS_MAX_Y[act][None, None, :] - ey[:, :, None]) * inv_dy3
        tmin = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
        tmax = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))

        d_hit = np.maximum(np.float32(0.05), tmin)
        z_lo = ez[:, :, None] + d_hit * tan_lo_2[:, :, None]
        z_hi = ez[:, :, None] + d_hit * tan_hi_2[:, :, None]
        bz0 = _VIS_MIN_Z[act]
        bz1 = _VIS_TOP_Z[act]
        hit_ob = (
            (tmax >= np.maximum(np.float32(0.0), tmin))
            & (tmin <= _VIS_R_MAX)
            & (tmax > np.float32(1e-3))
            & (bz1[None, None, :] >= z_lo)
            & (bz0[None, None, :] <= z_hi)
        )
        if hit_ob.any():
            t_ob_eff = np.where(hit_ob, np.maximum(np.float32(0.0), tmin), np.float32(100.0))
            idx_best = np.argmin(t_ob_eff, axis=2)
            t_ob = np.take_along_axis(t_ob_eff, idx_best[:, :, None], axis=2)[:, :, 0]
            h_ob = bz1[idx_best]
            m_ob = (t_ob <= _VIS_R_MAX) & (t_ob < best_t)
            if m_ob.any():
                best_t[m_ob] = t_ob[m_ob]
                best_h[m_ob] = h_ob[m_ob]

    has_hit = best_t <= _VIS_R_MAX
    prox = b["prox"]
    np.multiply(best_t, -_VIS_INV_R, out=prox)
    np.add(prox, np.float32(1.0), out=prox)
    prox[~has_hit] = np.float32(0.0)

    if not return_points:
        return prox, best_h

    # Coordenadas 3D exactas del haz (hasta impacto o alcance del cono) para visualización WebGL
    ray_len = np.where(has_hit, best_t, np.float32(8.5))
    hit_x = ex + ray_len * dx
    hit_y = ey + ray_len * dy
    z_lo_ray = ez + ray_len * tan_lo_2
    z_hi_ray = ez + ray_len * tan_hi_2
    z_mid_miss = np.maximum(np.float32(0.05), ez + ray_len * hx[:, 2, None] * np.float32(0.5))
    hit_z = np.where(
        has_hit,
        np.clip(best_h * np.float32(0.65), np.maximum(np.float32(0.04), z_lo_ray), z_hi_ray),
        z_mid_miss,
    )
    pts = np.stack((hit_x, hit_y, hit_z), axis=-1)
    return prox, best_h, pts, has_hit


def serialize_obstacles_for_web() -> list[dict]:
    """Exporta la geometría exacta de los obstáculos para renderizado 3D fiel."""
    items: list[dict] = []
    for ob in TRACK_OBSTACLES:
        if ob.kind == "ramp":
            theta, slope_hl, slope_ht, z_c, deck_hz = _ramp_params(ob)
            up_cx = ob.x - ob.half_x - 0.5 * ob.ramp_run + slope_ht * math.sin(theta)
            dn_cx = ob.x + ob.half_x + 0.5 * ob.ramp_run - slope_ht * math.sin(theta)
            items.append(
                {
                    "name": f"{ob.name}_up",
                    "kind": "ramp",
                    "x": round(up_cx, 4),
                    "y": round(ob.y, 4),
                    "z": round(z_c, 4),
                    "hx": round(slope_hl, 4),
                    "hy": round(ob.half_y, 4),
                    "hz": round(slope_ht, 4),
                    "rot_y": round(-theta, 5),
                }
            )
            items.append(
                {
                    "name": f"{ob.name}_deck",
                    "kind": "ramp",
                    "x": round(ob.x, 4),
                    "y": round(ob.y, 4),
                    "z": round(deck_hz, 4),
                    "hx": round(ob.half_x, 4),
                    "hy": round(ob.half_y, 4),
                    "hz": round(deck_hz, 4),
                    "rot_y": 0.0,
                }
            )
            items.append(
                {
                    "name": f"{ob.name}_dn",
                    "kind": "ramp",
                    "x": round(dn_cx, 4),
                    "y": round(ob.y, 4),
                    "z": round(z_c, 4),
                    "hx": round(slope_hl, 4),
                    "hy": round(ob.half_y, 4),
                    "hz": round(slope_ht, 4),
                    "rot_y": round(theta, 5),
                }
            )
        else:
            hz = 0.5 * ob.height
            items.append(
                {
                    "name": ob.name,
                    "kind": ob.kind,
                    "x": round(ob.x, 4),
                    "y": round(ob.y, 4),
                    "z": round(hz, 4),
                    "hx": round(ob.half_x, 4),
                    "hy": round(ob.half_y, 4),
                    "hz": round(hz, 4),
                    "rot_y": 0.0,
                }
            )
    return items
