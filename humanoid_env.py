"""3D MuJoCo physics simulation environment for an articulated humanoid."""

from __future__ import annotations

import math
import os
from typing import Any

import mujoco
import mujoco.rollout
import numpy as np

from config import (
    BASE_EPISODE_STEPS,
    CONTROL_DT,
    DEFAULT_GOAL_DIST,
    FRAME_SKIP,
    FRONTIER_ENVS,
    MODEL_XML_PATH,
    NUM_ENVS,
)
from track import (
    VISION_N_RAYS,
    VISION_OBS_DIM,
    build_track_xml,
    ground_height_scalar,
    ground_heights_batch,
    obstacle_reward_batch,
    vision_cone_60_batch,
)

BODY_NAMES = (
    "pelvis",
    "torso",
    "head",
    "upper_arm_r",
    "forearm_r",
    "upper_arm_l",
    "forearm_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "thigh_l",
    "shin_l",
    "foot_l",
)

JOINT_NAMES = (
    "abdomen_y",
    "abdomen_x",
    "abdomen_z",
    "hip_y_r",
    "hip_x_r",
    "knee_r",
    "ankle_y_r",
    "ankle_x_r",
    "hip_y_l",
    "hip_x_l",
    "knee_l",
    "ankle_y_l",
    "ankle_x_l",
    "shoulder_y_r",
    "shoulder_x_r",
    "elbow_r",
    "shoulder_y_l",
    "shoulder_x_l",
    "elbow_l",
    "neck_y",
    "neck_z",
)

# Neutral athletic stance in degrees (slight knee/elbow bend, head looking forward)
NEUTRAL_ANGLES_DEG = np.array(
    [
        8.0, 0.0, 0.0,        # abdomen_y, x, z
        11.0, -3.0, 20.0,     # hip_y_r, hip_x_r, knee_r
        -9.0, 0.0,            # ankle_y_r, ankle_x_r
        11.0, 3.0, 20.0,      # hip_y_l, hip_x_l, knee_l
        -9.0, 0.0,            # ankle_y_l, ankle_x_l
        -10.0, -10.0, 48.0,   # shoulder_y_r, shoulder_x_r, elbow_r
        -10.0, 10.0, 48.0,    # shoulder_y_l, shoulder_x_l, elbow_l
        6.0, 0.0,             # neck_y, neck_z
    ],
    dtype=np.float32,
)

ACT_DIM = len(JOINT_NAMES)
_GRF_OFF = 16 + 2 * ACT_DIM
_PREV_ACT_OFF = _GRF_OFF + 14
_HEAD_FWD_OFF = _PREV_ACT_OFF + ACT_DIM
_VISION_PROX_OFF = _HEAD_FWD_OFF + 3
_VISION_H_OFF = _VISION_PROX_OFF + VISION_N_RAYS
OBS_DIM = _VISION_H_OFF + VISION_N_RAYS


def load_track_model() -> mujoco.MjModel:
    """Compile the MuJoCo model with the single 200m obstacle track."""
    return mujoco.MjModel.from_xml_string(build_track_xml(MODEL_XML_PATH))


def compute_max_episode_steps(goal_dist: float) -> int:
    """Scale episode horizon to support runs of 200m+."""
    return max(BASE_EPISODE_STEPS, int(round((12.0 + float(goal_dist) * 0.45) / CONTROL_DT)))


def build_mirror_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact permutations and signs for bilateral mirror symmetry (XZ plane, Y -> -Y)."""
    joint_idx = {name: i for i, name in enumerate(JOINT_NAMES)}
    act_perm = np.arange(ACT_DIM, dtype=np.int64)
    act_sign = np.ones(ACT_DIM, dtype=np.float32)

    act_sign[joint_idx["abdomen_x"]] = -1.0
    act_sign[joint_idx["abdomen_z"]] = -1.0
    act_sign[joint_idx["neck_z"]] = -1.0

    pairs = (
        ("hip_y_r", "hip_y_l", 1.0),
        ("hip_x_r", "hip_x_l", -1.0),
        ("knee_r", "knee_l", 1.0),
        ("ankle_y_r", "ankle_y_l", 1.0),
        ("ankle_x_r", "ankle_x_l", -1.0),
        ("shoulder_y_r", "shoulder_y_l", 1.0),
        ("shoulder_x_r", "shoulder_x_l", -1.0),
        ("elbow_r", "elbow_l", 1.0),
    )
    for r_name, l_name, sgn in pairs:
        ri, li = joint_idx[r_name], joint_idx[l_name]
        act_perm[ri] = li
        act_perm[li] = ri
        act_sign[ri] = sgn
        act_sign[li] = sgn

    obs_perm = np.arange(OBS_DIM, dtype=np.int64)
    obs_sign = np.ones(OBS_DIM, dtype=np.float32)

    for base in (1, 4, 7, 10):
        obs_sign[base + 1] = -1.0
    obs_sign[13] = -1.0
    obs_sign[15] = -1.0

    for base in (16, 16 + ACT_DIM, _PREV_ACT_OFF):
        obs_perm[base : base + ACT_DIM] = base + act_perm
        obs_sign[base : base + ACT_DIM] = act_sign

    g = _GRF_OFF
    obs_perm[g], obs_perm[g + 1] = g + 1, g
    obs_perm[g + 2], obs_perm[g + 3] = g + 3, g + 2
    obs_perm[g + 4], obs_perm[g + 5] = g + 5, g + 4
    obs_sign[g + 4], obs_sign[g + 5] = -1.0, -1.0
    obs_perm[g + 6], obs_perm[g + 7] = g + 7, g + 6
    obs_sign[g + 9] = -1.0
    obs_sign[g + 11] = -1.0
    obs_sign[g + 12] = -1.0
    obs_sign[g + 13] = -1.0

    # Head forward direction: Y component flips sign under mirror symmetry
    obs_sign[_HEAD_FWD_OFF + 1] = -1.0

    # Mirror symmetry for the 9 rays of the 60° vision cone (left <-> right)
    rev = np.arange(VISION_N_RAYS - 1, -1, -1, dtype=np.int64)
    obs_perm[_VISION_PROX_OFF : _VISION_PROX_OFF + VISION_N_RAYS] = _VISION_PROX_OFF + rev
    obs_perm[_VISION_H_OFF : _VISION_H_OFF + VISION_N_RAYS] = _VISION_H_OFF + rev

    return obs_perm, obs_sign, act_perm, act_sign


class HumanoidRunnerEnv:
    """Single 3D articulated humanoid runner training toward the finish line."""

    def __init__(
        self,
        goal_dist: float = DEFAULT_GOAL_DIST,
        seed: int = 0,
        shared_model: mujoco.MjModel | None = None,
    ) -> None:
        self.model = shared_model if shared_model is not None else load_track_model()
        self.data = mujoco.MjData(self.model)
        self._xpos_v = self.data.xpos
        self._xquat_v = self.data.xquat
        self._xmat_v = self.data.xmat
        self._com_v = self.data.subtree_com

        self.rng = np.random.default_rng(seed)
        self.goal_dist = float(goal_dist)
        self.max_episode_steps = compute_max_episode_steps(self.goal_dist)

        self.body_ids = np.array([self.model.body(name).id for name in BODY_NAMES], dtype=np.int32)
        self.pelvis_id = self.model.body("pelvis").id
        self.torso_id = self.model.body("torso").id
        self.head_id = self.model.body("head").id
        self.foot_r_id = self.model.body("foot_r").id
        self.foot_l_id = self.model.body("foot_l").id
        self.foot_r_geom_ids = {
            self.model.geom("foot_r_heel").id,
            self.model.geom("foot_r_toe").id,
        }
        self.foot_l_geom_ids = {
            self.model.geom("foot_l_heel").id,
            self.model.geom("foot_l_toe").id,
        }
        self.floor_geom_id = self.model.geom("floor").id
        self.body_weight = max(100.0, float(np.sum(self.model.body_mass)) * 9.81)

        self.joint_qpos_adr = np.array(
            [self.model.jnt_qposadr[self.model.joint(n).id] for n in JOINT_NAMES],
            dtype=np.int32,
        )
        self.joint_qvel_adr = np.array(
            [self.model.jnt_dofadr[self.model.joint(n).id] for n in JOINT_NAMES],
            dtype=np.int32,
        )
        self.joint_ranges = np.array(
            [self.model.jnt_range[self.model.joint(n).id] for n in JOINT_NAMES],
            dtype=np.float32,
        )
        self.q_min = self.joint_ranges[:, 0]
        self.q_max = self.joint_ranges[:, 1]
        self.q_mid = 0.5 * (self.q_min + self.q_max)
        self.q_half = np.maximum(0.1, 0.5 * (self.q_max - self.q_min))

        self.q_neutral = np.clip(
            np.deg2rad(NEUTRAL_ANGLES_DEG), self.q_min + 0.02, self.q_max - 0.02
        ).astype(np.float32)
        self.q_action_scale = (self.q_half * 1.05).astype(np.float32)

        self._joint_idx = {name: i for i, name in enumerate(JOINT_NAMES)}
        self._hip_r_idx = self._joint_idx["hip_y_r"]
        self._hip_l_idx = self._joint_idx["hip_y_l"]
        self._sh_r_idx = self._joint_idx["shoulder_y_r"]
        self._sh_l_idx = self._joint_idx["shoulder_y_l"]

        fr = self.model.actuator_forcerange[:, 1]
        self.actuator_gear = np.where(fr > 0.0, fr, self.model.actuator_gear[:, 0]).astype(np.float32)
        self.kp = self.model.actuator_gainprm[:, 0].astype(np.float32)
        self.kd = (-self.model.actuator_biasprm[:, 2]).astype(np.float32)
        self.num_joints = ACT_DIM
        self.act_dim = ACT_DIM
        self.obs_dim = OBS_DIM

        self._c_force = np.zeros(6, dtype=np.float64)
        self._obs_out = np.zeros(OBS_DIM, dtype=np.float32)
        self._pose_buf = np.empty((len(BODY_NAMES), 7), dtype=np.float64)
        self.step_count = 0
        self.phase = 0.0
        self.episode_reward = 0.0
        self.next_obst_idx = 0
        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.last_ctrl = np.zeros(self.act_dim, dtype=np.float32)
        self.max_x = 0.0

        self.reset()

    def set_goal_dist(self, goal_dist: float) -> None:
        self.goal_dist = float(goal_dist)
        self.max_episode_steps = compute_max_episode_steps(self.goal_dist)

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.phase = float(self.rng.choice([0.0, 0.5]))
        self.episode_reward = 0.0
        self.next_obst_idx = 0
        self.prev_action.fill(0.0)
        self.last_ctrl.fill(0.0)

        self.data.qpos[0] = float(self.rng.uniform(-0.04, 0.04))
        self.data.qpos[1] = float(self.rng.uniform(-0.18, 0.18))
        self.data.qpos[2] = 0.938
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])

        q_jitter = self.rng.normal(0.0, 0.035, size=self.num_joints).astype(np.float32)
        self.data.qpos[self.joint_qpos_adr] = np.clip(
            self.q_neutral + q_jitter, self.q_min + 0.02, self.q_max - 0.02
        )
        self.data.qvel[:] = self.rng.normal(0.0, 0.04, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self.max_x = float(self._xpos_v[self.pelvis_id, 0])
        return self._get_obs()

    def _foot_grf(self) -> tuple[float, float]:
        """Vertical ground/obstacle reaction force (normalized by body weight) per foot."""
        r_force = 0.0
        l_force = 0.0
        bodyid = self.model.geom_bodyid
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if bodyid[g1] == 0:
                foot_g, world_g = g2, g1
            elif bodyid[g2] == 0:
                foot_g, world_g = g1, g2
            else:
                continue
            _ = world_g
            if foot_g in self.foot_r_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, self._c_force)
                r_force += abs(float(self._c_force[0]))
            elif foot_g in self.foot_l_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, self._c_force)
                l_force += abs(float(self._c_force[0]))
        return (
            float(min(3.0, r_force / self.body_weight)),
            float(min(3.0, l_force / self.body_weight)),
        )

    def _get_obs(self, grf_pair: tuple[float, float] | None = None) -> np.ndarray:
        pelvis_pos = self._xpos_v[self.pelvis_id]
        com_pos = self._com_v[self.pelvis_id]
        torso_mat = self._xmat_v[self.torso_id].reshape(3, 3)
        pelvis_mat = self._xmat_v[self.pelvis_id].reshape(3, 3)

        torso_up = torso_mat[:, 2]
        pelvis_fwd = pelvis_mat[:, 0]
        torso_fwd = torso_mat[:, 0]

        yaw = math.atan2(float(pelvis_mat[1, 0]), float(pelvis_mat[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w, vz_w = float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qvel[2])
        v_fwd = cy * vx_w + sy * vy_w
        v_lat = -sy * vx_w + cy * vy_w

        q = self.data.qpos[self.joint_qpos_adr]
        qd = self.data.qvel[self.joint_qvel_adr]
        grf_r, grf_l = grf_pair if grf_pair is not None else self._foot_grf()
        foot_r_pos = self._xpos_v[self.foot_r_id]
        foot_l_pos = self._xpos_v[self.foot_l_id]
        head_pos = self._xpos_v[self.head_id]
        head_mat = self._xmat_v[self.head_id].reshape(3, 3)
        head_fwd = head_mat[:, 0]
        head_up = head_mat[:, 2]
        eye = head_pos + 0.135 * head_up + 0.085 * head_fwd
        vis_prox, vis_h = vision_cone_60_batch(eye[None, :], head_fwd[None, :])
        gz = ground_height_scalar(float(pelvis_pos[0]), float(pelvis_pos[1]))

        out = self._obs_out
        out[0] = float(pelvis_pos[2]) - gz
        out[1:4] = torso_up
        out[4:7] = pelvis_fwd
        out[7:10] = torso_fwd
        out[10] = max(-3.0, min(3.0, v_fwd * 0.2))
        out[11] = max(-3.0, min(3.0, v_lat * 0.2))
        out[12] = max(-3.0, min(3.0, vz_w * 0.2))
        out[13:16] = np.clip(self.data.qvel[3:6] * 0.15, -3.0, 3.0)
        out[16 : 16 + ACT_DIM] = (q - self.q_mid) / self.q_half
        out[16 + ACT_DIM : _GRF_OFF] = np.clip(qd * 0.1, -3.0, 3.0)
        g = _GRF_OFF
        out[g] = grf_r
        out[g + 1] = grf_l
        out[g + 2] = float(foot_r_pos[0] - com_pos[0])
        out[g + 3] = float(foot_l_pos[0] - com_pos[0])
        out[g + 4] = float(foot_r_pos[1] - com_pos[1])
        out[g + 5] = float(foot_l_pos[1] - com_pos[1])
        out[g + 6] = float(foot_r_pos[2]) - gz
        out[g + 7] = float(foot_l_pos[2]) - gz
        out[g + 8] = float(com_pos[0] - 0.5 * (foot_r_pos[0] + foot_l_pos[0]))
        out[g + 9] = float(com_pos[1] - 0.5 * (foot_r_pos[1] + foot_l_pos[1]))
        out[g + 10] = max(-0.5, min(1.0, float((self.goal_dist - pelvis_pos[0]) / max(1.0, self.goal_dist))))
        out[g + 11] = max(-3.0, min(3.0, float(pelvis_pos[1])))
        out[g + 12] = math.sin(2.0 * math.pi * self.phase)
        out[g + 13] = math.cos(2.0 * math.pi * self.phase)
        out[_PREV_ACT_OFF:_HEAD_FWD_OFF] = self.prev_action
        out[_HEAD_FWD_OFF:_VISION_PROX_OFF] = head_fwd
        out[_VISION_PROX_OFF:_VISION_H_OFF] = vis_prox[0]
        out[_VISION_H_OFF:OBS_DIM] = vis_h[0]
        return out.copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        raw_act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act = 0.78 * raw_act + 0.22 * self.prev_action
        prev_com_x = float(self._com_v[self.pelvis_id, 0])
        prev_feet_x = 0.5 * (
            float(self._xpos_v[self.foot_r_id, 0]) + float(self._xpos_v[self.foot_l_id, 0])
        )

        self.data.ctrl[:] = np.clip(
            self.q_neutral + act * self.q_action_scale, self.q_min, self.q_max
        )
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        v_lin = self.data.qvel[:3]
        spd = float(np.linalg.norm(v_lin))
        aero_k = (0.5 * 1.225 * 0.65 / max(30.0, float(np.sum(self.model.body_mass)))) * CONTROL_DT
        v_lin *= max(0.85, 1.0 - aero_k * spd)
        mujoco.mj_forward(self.model, self.data)

        self.last_ctrl[:] = np.clip(self.data.actuator_force / self.actuator_gear, -1.0, 1.0)
        self.step_count += 1

        pelvis_pos = self._xpos_v[self.pelvis_id]
        com_pos = self._com_v[self.pelvis_id]
        torso_pos = self._xpos_v[self.torso_id]
        torso_mat = self._xmat_v[self.torso_id].reshape(3, 3)
        pelvis_mat = self._xmat_v[self.pelvis_id].reshape(3, 3)

        cur_x = float(pelvis_pos[0])
        cur_y = float(pelvis_pos[1])
        cur_z = float(pelvis_pos[2])
        com_x = float(com_pos[0])
        torso_z = float(torso_pos[2])
        torso_up_z = float(torso_mat[2, 2])
        torso_roll_y = float(torso_mat[1, 2])
        facing_x = float(pelvis_mat[0, 0])
        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])

        cadence_hz = 1.50 + 0.11 * max(0.0, min(6.5, vx))
        self.phase = (self.phase + CONTROL_DT * cadence_hz) % 1.0
        self.max_x = max(self.max_x, cur_x)

        v_com = (com_x - prev_com_x) / CONTROL_DT
        foot_r_pos = self._xpos_v[self.foot_r_id]
        foot_l_pos = self._xpos_v[self.foot_l_id]
        foot_r_x, foot_l_x = float(foot_r_pos[0]), float(foot_l_pos[0])
        feet_x = 0.5 * (foot_r_x + foot_l_x)
        v_feet = (feet_x - prev_feet_x) / CONTROL_DT
        v_prog = 0.55 * v_com + 0.45 * v_feet

        grf_r, grf_l = self._foot_grf()
        gz = ground_height_scalar(cur_x, cur_y)
        rel_cur_z = cur_z - gz
        rel_torso_z = torso_z - gz

        upright = max(0.0, min(1.0, (torso_up_z - 0.45) / 0.55))
        height_ok = max(0.0, min(1.0, (rel_cur_z - 0.56) / 0.29))
        fwd_align = 0.20 + 0.80 * max(0.0, facing_x)

        r_alive = 0.32 * upright * (0.5 + 0.5 * height_ok)
        v_c = max(-1.5, min(11.5, v_prog))
        v_shaped = 4.40 * min(v_c, 4.5) + 1.80 * max(0.0, v_c - 4.5)
        r_vel = (
            v_shaped
            * (upright ** 2)
            * (0.4 + 0.6 * height_ok)
            * fwd_align
        )
        vel_gate = min(1.0, max(0.0, v_prog))
        r_stride = 0.45 * min(0.65, abs(foot_r_x - foot_l_x)) * vel_gate * upright

        single_support = 1.0 if ((grf_r > 0.12) != (grf_l > 0.12)) else 0.0
        flight_phase = 1.0 if (grf_r < 0.06 and grf_l < 0.06 and v_prog > 2.2) else 0.0
        sw_r = max(0.0, (float(foot_r_pos[2]) - gz) - 0.072) if grf_r < 0.08 else 0.0
        sw_l = max(0.0, (float(foot_l_pos[2]) - gz) - 0.072) if grf_l < 0.08 else 0.0
        r_gait = (
            (0.55 * single_support + 0.75 * flight_phase) * min(2.0, max(0.0, v_prog))
            + 1.60 * (min(0.11, sw_r) + min(0.11, sw_l)) * vel_gate
        ) * upright

        q_cur = self.data.qpos[self.joint_qpos_adr]
        hip_diff = float(q_cur[self._hip_r_idx] - q_cur[self._hip_l_idx])
        sh_diff = float(q_cur[self._sh_l_idx] - q_cur[self._sh_r_idx])
        r_arms = 0.40 * max(-0.35, min(0.35, hip_diff * sh_diff)) * vel_gate * upright

        r_height = -2.20 * max(0.0, 0.84 - rel_cur_z)
        r_lane = -0.85 * max(0.0, abs(cur_y) - 1.20) - 0.08 * abs(vy)
        r_posture = 0.25 * max(0.0, facing_x) - 0.55 * abs(torso_roll_y)
        r_effort = -0.025 * float(np.mean(self.last_ctrl ** 2)) - 0.015 * float(
            np.mean((act - self.prev_action) ** 2)
        )
        q_norm = np.abs((q_cur - self.q_mid) / self.q_half)
        r_limit = -0.08 * float(np.sum(np.maximum(0.0, q_norm - 0.94)))
        head_fwd_x = float(self._xmat_v[self.head_id].reshape(3, 3)[0, 0])
        r_head = 0.12 * max(0.0, head_fwd_x) * upright

        swing_clear = max(float(foot_r_pos[2]) - gz, float(foot_l_pos[2]) - gz)
        idx_arr = np.array([self.next_obst_idx], dtype=np.int32)
        r_obst = float(
            obstacle_reward_batch(
                np.array([cur_x], dtype=np.float64),
                np.array([cur_y], dtype=np.float64),
                idx_arr,
                np.array([upright], dtype=np.float64),
                np.array([swing_clear], dtype=np.float64),
                np.array([vel_gate], dtype=np.float64),
                self.goal_dist,
            )[0]
        )
        self.next_obst_idx = int(idx_arr[0])

        reward = (
            r_alive
            + r_vel
            + r_stride
            + r_gait
            + r_arms
            + r_height
            + r_lane
            + r_posture
            + r_effort
            + r_limit
            + r_head
            + r_obst
        )

        fell = (rel_cur_z < 0.50) or (rel_torso_z < 0.60) or (torso_up_z < 0.30)
        goal_reached = cur_x >= self.goal_dist
        timed_out = self.step_count >= self.max_episode_steps

        if fell:
            reward -= 30.0
        elif goal_reached:
            elapsed_s = max(0.5, self.step_count * CONTROL_DT)
            avg_speed = self.goal_dist / elapsed_s
            reward += 80.0 + avg_speed * 18.0

        done = fell or goal_reached or timed_out
        self.prev_action = act
        self.episode_reward += reward

        info = {
            "x": cur_x,
            "y": cur_y,
            "z": cur_z,
            "vx": vx,
            "upright": upright,
            "fell": fell,
            "goal_reached": goal_reached,
            "timed_out": timed_out,
            "elapsed_s": self.step_count * CONTROL_DT,
            "episode_reward": self.episode_reward,
        }
        return self._get_obs((grf_r, grf_l)), float(reward), done, info

    def get_bodies_pose(self) -> list[list[float]]:
        """MuJoCo position and quaternion [x,y,z, qw,qx,qy,qz] for the 13 rigid bodies."""
        self._pose_buf[:, :3] = self._xpos_v[self.body_ids]
        self._pose_buf[:, 3:] = self._xquat_v[self.body_ids]
        return np.round(self._pose_buf, 4).tolist()


class VectorHumanoidEnv:
    """Runs N humanoid runners in parallel via C++ MuJoCo Rollout and vectorized NumPy logic."""

    def __init__(self, num_envs: int = NUM_ENVS, goal_dist: float = DEFAULT_GOAL_DIST) -> None:
        self.num_envs = num_envs
        self.model = load_track_model()
        self.envs = [
            HumanoidRunnerEnv(goal_dist=goal_dist, seed=100 + i, shared_model=self.model)
            for i in range(num_envs)
        ]
        ref = self.envs[0]
        self.obs_dim = ref.obs_dim
        self.act_dim = ref.act_dim
        self.goal_dist = float(goal_dist)
        self.max_episode_steps = ref.max_episode_steps

        self._pelvis_id = ref.pelvis_id
        self._torso_id = ref.torso_id
        self._head_id = ref.head_id
        self._foot_r_id = ref.foot_r_id
        self._foot_l_id = ref.foot_l_id
        self._body_weight = ref.body_weight

        self._jnt_qpos_adr = ref.joint_qpos_adr
        self._jnt_qvel_adr = ref.joint_qvel_adr
        self._q_min = ref.q_min
        self._q_max = ref.q_max
        self._q_mid = ref.q_mid
        self._q_half = ref.q_half
        self._q_neutral = ref.q_neutral
        self._q_action_scale = ref.q_action_scale
        self._kp = ref.kp
        self._kd = ref.kd
        self._gear = ref.actuator_gear
        self._hip_r_idx = ref._hip_r_idx
        self._hip_l_idx = ref._hip_l_idx
        self._sh_r_idx = ref._sh_r_idx
        self._sh_l_idx = ref._sh_l_idx

        self._q_min_64 = self._q_min.astype(np.float64)
        self._q_max_64 = self._q_max.astype(np.float64)
        self._q_mid_64 = self._q_mid.astype(np.float64)
        self._inv_q_half_64 = (1.0 / self._q_half.astype(np.float64))
        self._q_neutral_64 = self._q_neutral.astype(np.float64)
        self._q_action_scale_64 = self._q_action_scale.astype(np.float64)
        self._kp_64 = self._kp.astype(np.float64)
        self._kd_64 = self._kd.astype(np.float64)
        self._inv_gear_64 = (1.0 / self._gear.astype(np.float64))
        self._inv_bw = 1.0 / self._body_weight

        env_threads = os.environ.get("BIPED_MUJOCO_THREADS", "").strip()
        if env_threads.isdigit() and int(env_threads) > 0:
            n_workers = min(int(env_threads), num_envs)
        else:
            n_workers = min(16, max(1, os.cpu_count() or 4), num_envs)
        self._rollout = mujoco.rollout.Rollout(nthread=n_workers)
        self._models = [self.model] * num_envs
        self._rollout_datas = [mujoco.MjData(self.model) for _ in range(n_workers)]
        self._reset_data = mujoco.MjData(self.model)
        self._state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._ctrl_spec = int(mujoco.mjtState.mjSTATE_CTRL.value)
        self._nq = int(self.model.nq)
        self._nv = int(self.model.nv)
        self._nsens = int(self.model.nsensordata)
        self._state_in = np.empty((num_envs, self._state_size), dtype=np.float64)
        self._out_states = np.empty((num_envs, FRAME_SKIP, self._state_size), dtype=np.float64)
        self._out_sens = np.empty((num_envs, FRAME_SKIP, self._nsens), dtype=np.float64)
        self._ctrl_buf = np.empty((num_envs, self.act_dim), dtype=np.float64)
        self._ctrl_3d = np.empty((num_envs, FRAME_SKIP, self.act_dim), dtype=np.float64)
        self._rng = np.random.default_rng(100)

        self._jnt_qpos_contig = bool(
            np.array_equal(
                self._jnt_qpos_adr,
                np.arange(self._jnt_qpos_adr[0], self._jnt_qpos_adr[0] + self.act_dim),
            )
        )
        self._jnt_qvel_contig = bool(
            np.array_equal(
                self._jnt_qvel_adr,
                np.arange(self._jnt_qvel_adr[0], self._jnt_qvel_adr[0] + self.act_dim),
            )
        )
        self._q_start = 1 + int(self._jnt_qpos_adr[0])
        self._q_end = self._q_start + self.act_dim
        self._qd_start = 1 + self._nq + int(self._jnt_qvel_adr[0])
        self._qd_end = self._qd_start + self.act_dim
        self._q_blocks = self._build_copy_blocks(1 + self._jnt_qpos_adr)
        self._qd_blocks = self._build_copy_blocks(1 + self._nq + self._jnt_qvel_adr)
        self._q_buf = np.empty((num_envs, self.act_dim), dtype=np.float64)
        self._qd_buf = np.empty((num_envs, self.act_dim), dtype=np.float64)
        self._tau_buf = np.empty((num_envs, self.act_dim), dtype=np.float64)
        self._act_f32 = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self._act_diff_f32 = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self._inv_act_dim = 1.0 / float(self.act_dim)

        self._prev_action = np.zeros((num_envs, self.act_dim), dtype=np.float32)
        self._step_count = np.zeros(num_envs, dtype=np.int32)
        self._phase = np.zeros(num_envs, dtype=np.float64)
        self._ep_reward = np.zeros(num_envs, dtype=np.float64)

        self._pelvis_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._pelvis_fwd = np.empty((num_envs, 3), dtype=np.float64)
        self._com_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._torso_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._torso_up = np.empty((num_envs, 3), dtype=np.float64)
        self._torso_fwd = np.empty((num_envs, 3), dtype=np.float64)
        self._foot_r_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._foot_l_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._head_pos = np.empty((num_envs, 3), dtype=np.float64)
        self._head_fwd = np.empty((num_envs, 3), dtype=np.float64)
        self._head_up = np.empty((num_envs, 3), dtype=np.float64)
        self._obs_bufs = (
            np.zeros((num_envs, self.obs_dim), dtype=np.float32),
            np.zeros((num_envs, self.obs_dim), dtype=np.float32),
        )
        self._obs_slot = 0
        self._obs_buf = self._obs_bufs[0]
        self._prev_com_x = np.empty(num_envs, dtype=np.float64)
        self._prev_feet_x = np.empty(num_envs, dtype=np.float64)
        self._cur_x_snap = np.empty(num_envs, dtype=np.float64)
        self._vx_snap = np.empty(num_envs, dtype=np.float64)
        self._q_norm_buf = np.empty((num_envs, self.act_dim), dtype=np.float64)
        self._ground_z = np.zeros(num_envs, dtype=np.float64)
        self._next_obst_idx = np.zeros(num_envs, dtype=np.int32)
        self._ep_rew_snap = np.empty(num_envs, dtype=np.float64)
        self._elapsed_snap = np.empty(num_envs, dtype=np.float64)
        self._ep_full_run_snap = np.ones(num_envs, dtype=bool)
        self._is_full_run = np.ones(num_envs, dtype=bool)
        self.frontier_enabled: bool = FRONTIER_ENVS > 0
        self._frontier_start_idx: int = max(1, num_envs - FRONTIER_ENVS)
        self._frontier_buckets: list[list[tuple[np.ndarray, np.ndarray, float, int, float]]] = [
            [] for _ in range(19)
        ]
        self._frontier_cursors: list[int] = [0] * 19
        self._eye_buf = np.empty((num_envs, 3), dtype=np.float64)
        total_mass = max(30.0, float(np.sum(self.model.body_mass)))
        self._aero_k = (0.5 * 1.225 * 0.65 / total_mass) * CONTROL_DT
        self._render_dirty = False

        self._sync_all_from_envs()

    def _sync_all_from_envs(self) -> None:
        flag = mujoco.mjtState.mjSTATE_FULLPHYSICS
        for i, env in enumerate(self.envs):
            mujoco.mj_getState(self.model, env.data, self._state_in[i], flag)
            self._prev_action[i] = env.prev_action
            self._step_count[i] = env.step_count
            self._phase[i] = env.phase
            self._ep_reward[i] = env.episode_reward
            self._pelvis_pos[i] = env._xpos_v[self._pelvis_id]
            self._com_pos[i] = env._com_v[self._pelvis_id]
            self._torso_pos[i] = env._xpos_v[self._torso_id]
            tm = env._xmat_v[self._torso_id]
            self._torso_up[i, 0] = tm[2]
            self._torso_up[i, 1] = tm[5]
            self._torso_up[i, 2] = tm[8]
            self._torso_fwd[i, 0] = tm[0]
            self._torso_fwd[i, 1] = tm[3]
            self._torso_fwd[i, 2] = tm[6]
            pm = env._xmat_v[self._pelvis_id]
            self._pelvis_fwd[i, 0] = pm[0]
            self._pelvis_fwd[i, 1] = pm[3]
            self._pelvis_fwd[i, 2] = pm[6]
            self._foot_r_pos[i] = env._xpos_v[self._foot_r_id]
            self._foot_l_pos[i] = env._xpos_v[self._foot_l_id]
            self._head_pos[i] = env._xpos_v[self._head_id]
            hm = env._xmat_v[self._head_id]
            self._head_fwd[i, 0] = hm[0]
            self._head_fwd[i, 1] = hm[3]
            self._head_fwd[i, 2] = hm[6]
            self._head_up[i, 0] = hm[2]
            self._head_up[i, 1] = hm[5]
            self._head_up[i, 2] = hm[8]
            self._ground_z[i] = 0.0
            self._next_obst_idx[i] = env.next_obst_idx
        self._render_dirty = False

    def sync_render_state(self) -> None:
        """Synchronize individual MjData instances only when the 3D viewer requests a snapshot."""
        if not self._render_dirty:
            return
        m = self.model
        flag = mujoco.mjtState.mjSTATE_FULLPHYSICS
        for i, env in enumerate(self.envs):
            d = env.data
            mujoco.mj_setState(m, d, self._state_in[i], flag)
            mujoco.mj_kinematics(m, d)
            env.step_count = int(self._step_count[i])
        self._render_dirty = False

    def set_frontier_replay(self, enabled: bool, clear: bool = False) -> None:
        self.frontier_enabled = bool(enabled) and (FRONTIER_ENVS > 0)
        if clear:
            for b in self._frontier_buckets:
                b.clear()
            self._frontier_cursors = [0] * len(self._frontier_buckets)

    def set_goal_dist(self, goal_dist: float) -> None:
        self.goal_dist = float(goal_dist)
        self.max_episode_steps = compute_max_episode_steps(self.goal_dist)
        for env in self.envs:
            env.set_goal_dist(goal_dist)

    def reset(self) -> np.ndarray:
        obs = np.stack([e.reset() for e in self.envs], axis=0)
        self._sync_all_from_envs()
        self._is_full_run.fill(True)
        self._ep_full_run_snap.fill(True)
        self._obs_buf[:] = obs
        return obs

    @staticmethod
    def _build_copy_blocks(src_indices: np.ndarray) -> tuple[tuple[slice, slice], ...]:
        """Group column indices into contiguous slices to avoid fancy-indexing copies."""
        idx_list = [int(v) for v in src_indices]
        blocks: list[tuple[slice, slice]] = []
        dst0 = 0
        while dst0 < len(idx_list):
            src0 = idx_list[dst0]
            length = 1
            while dst0 + length < len(idx_list) and idx_list[dst0 + length] == src0 + length:
                length += 1
            blocks.append((slice(dst0, dst0 + length), slice(src0, src0 + length)))
            dst0 += length
        return tuple(blocks)

    def _fill_obs_rows(
        self,
        rows: slice | np.ndarray,
        grf_r: np.ndarray | float,
        grf_l: np.ndarray | float,
        out: np.ndarray,
        q_override: np.ndarray | None = None,
        qd_override: np.ndarray | None = None,
        gz_override: np.ndarray | float | None = None,
    ) -> None:
        s = self._state_in[rows]
        qvel_all = s[:, 1 + self._nq :]

        p_pos = self._pelvis_pos[rows]
        p_fwd = self._pelvis_fwd[rows]
        t_up = self._torso_up[rows]
        t_fwd = self._torso_fwd[rows]
        c_pos = self._com_pos[rows]
        fr_pos = self._foot_r_pos[rows]
        fl_pos = self._foot_l_pos[rows]
        gz = gz_override if gz_override is not None else self._ground_z[rows]

        fx = p_fwd[:, 0]
        fy = p_fwd[:, 1]
        horiz = np.hypot(fx, fy)
        valid = horiz > 1e-8
        inv_h = np.where(valid, 1.0 / np.where(valid, horiz, 1.0), 0.0)
        cy = np.where(valid, fx * inv_h, 1.0)
        sy = np.where(valid, fy * inv_h, 0.0)

        vx_w = qvel_all[:, 0]
        vy_w = qvel_all[:, 1]
        vz_w = qvel_all[:, 2]

        dst = out[rows]
        dst[:, 0] = p_pos[:, 2] - gz
        dst[:, 1:4] = t_up
        dst[:, 4:7] = p_fwd
        dst[:, 7:10] = t_fwd
        dst[:, 10] = np.clip((cy * vx_w + sy * vy_w) * 0.2, -3.0, 3.0)
        dst[:, 11] = np.clip((-sy * vx_w + cy * vy_w) * 0.2, -3.0, 3.0)
        dst[:, 12] = np.clip(vz_w * 0.2, -3.0, 3.0)
        dst[:, 13:16] = np.clip(qvel_all[:, 3:6] * 0.15, -3.0, 3.0)

        if q_override is not None:
            q = q_override
        elif self._jnt_qpos_contig:
            q = s[:, self._q_start : self._q_end]
        else:
            q = s[:, 1 : 1 + self._nq][:, self._jnt_qpos_adr]

        if qd_override is not None:
            qd = qd_override
        elif self._jnt_qvel_contig:
            qd = s[:, self._qd_start : self._qd_end]
        else:
            qd = qvel_all[:, self._jnt_qvel_adr]

        dst[:, 16 : 16 + ACT_DIM] = (q - self._q_mid_64) * self._inv_q_half_64
        dst[:, 16 + ACT_DIM : _GRF_OFF] = np.clip(qd * 0.1, -3.0, 3.0)

        g = _GRF_OFF
        dst[:, g] = grf_r
        dst[:, g + 1] = grf_l
        dst[:, g + 2] = fr_pos[:, 0] - c_pos[:, 0]
        dst[:, g + 3] = fl_pos[:, 0] - c_pos[:, 0]
        dst[:, g + 4] = fr_pos[:, 1] - c_pos[:, 1]
        dst[:, g + 5] = fl_pos[:, 1] - c_pos[:, 1]
        dst[:, g + 6] = fr_pos[:, 2] - gz
        dst[:, g + 7] = fl_pos[:, 2] - gz
        dst[:, g + 8] = c_pos[:, 0] - 0.5 * (fr_pos[:, 0] + fl_pos[:, 0])
        dst[:, g + 9] = c_pos[:, 1] - 0.5 * (fr_pos[:, 1] + fl_pos[:, 1])
        dst[:, g + 10] = np.clip(
            (self.goal_dist - p_pos[:, 0]) / max(1.0, self.goal_dist), -0.5, 1.0
        )
        dst[:, g + 11] = np.clip(p_pos[:, 1], -3.0, 3.0)
        two_pi_ph = (2.0 * math.pi) * self._phase[rows]
        dst[:, g + 12] = np.sin(two_pi_ph)
        dst[:, g + 13] = np.cos(two_pi_ph)
        dst[:, _PREV_ACT_OFF:_HEAD_FWD_OFF] = self._prev_action[rows]

        h_fwd = self._head_fwd[rows]
        if isinstance(rows, slice) and rows == slice(None):
            eye = self._eye_buf
            np.multiply(self._head_up, 0.135, out=eye)
            eye += self._head_pos
            eye += 0.085 * h_fwd
        else:
            eye = self._head_pos[rows] + 0.135 * self._head_up[rows] + 0.085 * h_fwd
        vis_prox, vis_h = vision_cone_60_batch(eye, h_fwd)
        dst[:, _HEAD_FWD_OFF:_VISION_PROX_OFF] = h_fwd
        dst[:, _VISION_PROX_OFF:_VISION_H_OFF] = vis_prox
        dst[:, _VISION_H_OFF:OBS_DIM] = vis_h
        if not isinstance(rows, slice):
            out[rows] = dst

    def _collect_frontier_states(self, cur_x: np.ndarray, vx: np.ndarray, upright: np.ndarray, dones: np.ndarray) -> None:
        """Store valid upright states along the track for the frontier replay curriculum."""
        if not self.frontier_enabled:
            return
        max_x = self.goal_dist - 4.0
        elig = (~dones) & (upright > 0.85) & (vx > 1.8) & (cur_x >= 10.0) & (cur_x < max_x) & ((self._step_count % 6) == 0)
        if not elig.any():
            return
        for i in np.flatnonzero(elig):
            x_val = float(cur_x[i])
            b = min(18, max(0, int((x_val - 10.0) // 10.0)))
            bucket = self._frontier_buckets[b]
            entry = (
                self._state_in[i].copy(),
                self._prev_action[i].copy(),
                float(self._phase[i]),
                int(self._next_obst_idx[i]),
                x_val,
            )
            if len(bucket) < 16:
                bucket.append(entry)
            else:
                slot = self._frontier_cursors[b]
                bucket[slot] = entry
                self._frontier_cursors[b] = (slot + 1) & 15

    def _sample_frontier_state(self) -> tuple[np.ndarray, np.ndarray, float, int, float] | None:
        """Sample a valid state prioritizing the furthest frontier buckets reached."""
        max_x = self.goal_dist - 6.0
        avail = [
            b_idx
            for b_idx, bucket in enumerate(self._frontier_buckets)
            if bucket and (10.0 + b_idx * 10.0) < max_x
        ]
        if not avail:
            return None
        weights = np.array([(b + 1) ** 1.5 for b in avail], dtype=np.float64)
        weights /= weights.sum()
        b_pick = int(self._rng.choice(avail, p=weights))
        bucket = [e for e in self._frontier_buckets[b_pick] if e[4] < max_x]
        if not bucket:
            return None
        return bucket[int(self._rng.integers(0, len(bucket)))]

    def _reset_indices(self, idx: np.ndarray, obs_out: np.ndarray) -> None:
        """Reset finished runners (x=0 for full-track runners; frontier state for explorers)."""
        frontier_idx_list: list[int] = []
        normal_idx_list: list[int] = []
        for i_np in idx:
            i = int(i_np)
            if (
                self.frontier_enabled
                and i >= self._frontier_start_idx
                and self._rng.random() < 0.85
            ):
                frontier_idx_list.append(i)
            else:
                normal_idx_list.append(i)

        m = self.model
        rd = self._reset_data
        flag = mujoco.mjtState.mjSTATE_FULLPHYSICS
        pid, tid, hid, frid, flid = (
            self._pelvis_id,
            self._torso_id,
            self._head_id,
            self._foot_r_id,
            self._foot_l_id,
        )
        xpos, xmat, com = rd.xpos, rd.xmat, rd.subtree_com

        restored_idx: list[int] = []
        restored_grf_r: list[float] = []
        restored_grf_l: list[float] = []
        for i in frontier_idx_list:
            sample = self._sample_frontier_state()
            if sample is None:
                normal_idx_list.append(i)
                continue
            st, pa, ph, n_ob, x_val = sample
            self._state_in[i] = st
            self._state_in[i, 0] = 0.0
            self._prev_action[i] = pa
            self._step_count[i] = 0
            self._phase[i] = ph
            self._ep_reward[i] = 0.0
            self._next_obst_idx[i] = n_ob
            self._is_full_run[i] = False

            mujoco.mj_setState(m, rd, self._state_in[i], flag)
            mujoco.mj_forward(m, rd)
            self._pelvis_pos[i] = xpos[pid]
            self._com_pos[i] = com[pid]
            self._torso_pos[i] = xpos[tid]
            tm = xmat[tid]
            self._torso_up[i, 0] = tm[2]
            self._torso_up[i, 1] = tm[5]
            self._torso_up[i, 2] = tm[8]
            self._torso_fwd[i, 0] = tm[0]
            self._torso_fwd[i, 1] = tm[3]
            self._torso_fwd[i, 2] = tm[6]
            pm = xmat[pid]
            self._pelvis_fwd[i, 0] = pm[0]
            self._pelvis_fwd[i, 1] = pm[3]
            self._pelvis_fwd[i, 2] = pm[6]
            self._foot_r_pos[i] = xpos[frid]
            self._foot_l_pos[i] = xpos[flid]
            self._head_pos[i] = xpos[hid]
            hm = xmat[hid]
            self._head_fwd[i, 0] = hm[0]
            self._head_fwd[i, 1] = hm[3]
            self._head_fwd[i, 2] = hm[6]
            self._head_up[i, 0] = hm[2]
            self._head_up[i, 1] = hm[5]
            self._head_up[i, 2] = hm[8]
            self._ground_z[i] = ground_height_scalar(float(xpos[pid, 0]), float(xpos[pid, 1]))
            restored_idx.append(i)
            restored_grf_r.append(float(min(3.0, rd.sensordata[0] * self._inv_bw)))
            restored_grf_l.append(float(min(3.0, rd.sensordata[1] * self._inv_bw)))

        if restored_idx:
            r_arr = np.asarray(restored_idx, dtype=np.int64)
            self._fill_obs_rows(
                r_arr,
                np.asarray(restored_grf_r, dtype=np.float64),
                np.asarray(restored_grf_l, dtype=np.float64),
                obs_out,
            )

        if not normal_idx_list:
            return
        n_idx = np.asarray(normal_idx_list, dtype=np.int64)
        k = n_idx.shape[0]
        s = self._state_in
        s[n_idx, 0] = 0.0
        s[n_idx, 1] = self._rng.uniform(-0.04, 0.04, size=k)
        s[n_idx, 2] = self._rng.uniform(-0.18, 0.18, size=k)
        s[n_idx, 3] = 0.938
        s[n_idx, 4] = 1.0
        s[n_idx, 5:8] = 0.0
        q_jit = self._rng.normal(0.0, 0.035, size=(k, self.act_dim))
        q_new = np.clip(
            self._q_neutral_64 + q_jit, self._q_min_64 + 0.02, self._q_max_64 - 0.02
        )
        for dst_sl, src_sl in self._q_blocks:
            s[n_idx, src_sl] = q_new[:, dst_sl]
        qvel_new = self._rng.normal(0.0, 0.04, size=(k, self._nv))
        s[n_idx, 1 + self._nq :] = qvel_new

        self._prev_action[n_idx] = 0.0
        self._step_count[n_idx] = 0
        self._phase[n_idx] = (self._rng.random(k) < 0.5) * 0.5
        self._ep_reward[n_idx] = 0.0
        self._ground_z[n_idx] = 0.0
        self._next_obst_idx[n_idx] = 0
        self._is_full_run[n_idx] = True

        for i in n_idx:
            mujoco.mj_setState(m, rd, s[i], flag)
            mujoco.mj_kinematics(m, rd)
            mujoco.mj_comPos(m, rd)
            self._pelvis_pos[i] = xpos[pid]
            self._com_pos[i] = com[pid]
            self._torso_pos[i] = xpos[tid]
            tm = xmat[tid]
            self._torso_up[i, 0] = tm[2]
            self._torso_up[i, 1] = tm[5]
            self._torso_up[i, 2] = tm[8]
            self._torso_fwd[i, 0] = tm[0]
            self._torso_fwd[i, 1] = tm[3]
            self._torso_fwd[i, 2] = tm[6]
            self._pelvis_fwd[i, 0] = 1.0
            self._pelvis_fwd[i, 1] = 0.0
            self._pelvis_fwd[i, 2] = 0.0
            self._foot_r_pos[i] = xpos[frid]
            self._foot_l_pos[i] = xpos[flid]
            self._head_pos[i] = xpos[hid]
            hm = xmat[hid]
            self._head_fwd[i, 0] = hm[0]
            self._head_fwd[i, 1] = hm[3]
            self._head_fwd[i, 2] = hm[6]
            self._head_up[i, 0] = hm[2]
            self._head_up[i, 1] = hm[5]
            self._head_up[i, 2] = hm[8]

        qd_new = qvel_new[:, self._jnt_qvel_adr]
        self._fill_obs_rows(n_idx, 0.0, 0.0, obs_out, q_override=q_new, qd_override=qd_new, gz_override=0.0)

    def _step_core(
        self, actions: np.ndarray, copy_terminal_obs: bool = True
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[int, np.ndarray],
    ]:
        np.clip(actions, -1.0, 1.0, out=self._act_f32)
        self._act_f32 *= 0.78
        self._act_f32 += 0.22 * self._prev_action
        act = self._act_f32

        np.copyto(self._prev_com_x, self._com_pos[:, 0])
        np.add(self._foot_r_pos[:, 0], self._foot_l_pos[:, 0], out=self._prev_feet_x)
        self._prev_feet_x *= 0.5
        prev_com_x = self._prev_com_x
        prev_feet_x = self._prev_feet_x

        np.multiply(act, self._q_action_scale_64, out=self._ctrl_buf)
        self._ctrl_buf += self._q_neutral_64
        np.clip(self._ctrl_buf, self._q_min_64, self._q_max_64, out=self._ctrl_buf)
        self._ctrl_3d[:] = self._ctrl_buf[:, None, :]

        self._rollout.rollout(
            self._models,
            self._rollout_datas,
            self._state_in,
            control=self._ctrl_3d,
            control_spec=self._ctrl_spec,
            skip_checks=True,
            nstep=FRAME_SKIP,
            state=self._out_states,
            sensordata=self._out_sens,
            chunk_size=1,
        )
        self._state_in[:] = self._out_states[:, -1, :]
        # Quadratic sea-level aerodynamic drag (rho=1.225 kg/m3, CdA=0.65 m2)
        v_lin = self._state_in[:, 1 + self._nq : 4 + self._nq]
        speed_lin = np.sqrt((v_lin * v_lin).sum(axis=1, keepdims=True))
        v_lin *= np.maximum(0.85, 1.0 - self._aero_k * speed_lin)
        self._render_dirty = True

        # Kinematics and sensors directly from C++ Rollout (zero mj_kinematics calls per step)
        s = self._state_in
        self._pelvis_pos[:] = s[:, 1:4]
        qw = s[:, 4]
        qx = s[:, 5]
        qy = s[:, 6]
        qz = s[:, 7]
        self._pelvis_fwd[:, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        self._pelvis_fwd[:, 1] = 2.0 * (qx * qy + qw * qz)
        self._pelvis_fwd[:, 2] = 2.0 * (qx * qz - qw * qy)

        s_last = self._out_sens[:, -1, :]
        grf_r = np.minimum(3.0, s_last[:, 0] * self._inv_bw)
        grf_l = np.minimum(3.0, s_last[:, 1] * self._inv_bw)
        self._torso_pos[:] = s_last[:, 2:5]
        self._torso_up[:] = s_last[:, 5:8]
        self._torso_fwd[:] = s_last[:, 8:11]
        self._com_pos[:] = s_last[:, 11:14]
        self._foot_r_pos[:] = s_last[:, 14:17]
        self._foot_l_pos[:] = s_last[:, 17:20]
        self._head_pos[:] = s_last[:, 20:23]
        self._head_fwd[:] = s_last[:, 23:26]
        self._head_up[:] = s_last[:, 26:29]

        self._step_count += 1
        qvel_all = s[:, 1 + self._nq :]
        if self._jnt_qpos_contig:
            q_cur = s[:, self._q_start : self._q_end]
        else:
            q_cur = self._q_buf
            for dst_sl, src_sl in self._q_blocks:
                q_cur[:, dst_sl] = s[:, src_sl]
        if self._jnt_qvel_contig:
            qd_cur = s[:, self._qd_start : self._qd_end]
        else:
            qd_cur = self._qd_buf
            for dst_sl, src_sl in self._qd_blocks:
                qd_cur[:, dst_sl] = s[:, src_sl]

        np.subtract(self._ctrl_buf, q_cur, out=self._tau_buf)
        self._tau_buf *= self._kp_64
        self._tau_buf -= self._kd_64 * qd_cur
        self._tau_buf *= self._inv_gear_64
        np.clip(self._tau_buf, -1.0, 1.0, out=self._tau_buf)

        np.copyto(self._cur_x_snap, self._pelvis_pos[:, 0])
        cur_x = self._cur_x_snap
        cur_y = self._pelvis_pos[:, 1]
        cur_z = self._pelvis_pos[:, 2]
        torso_z = self._torso_pos[:, 2]
        torso_up_z = self._torso_up[:, 2]
        torso_roll_y = self._torso_up[:, 1]
        facing_x = self._pelvis_fwd[:, 0]
        np.copyto(self._vx_snap, qvel_all[:, 0])
        vx = self._vx_snap
        vy = qvel_all[:, 1]

        cadence_hz = 1.50 + 0.11 * np.clip(vx, 0.0, 6.5)
        self._phase = (self._phase + CONTROL_DT * cadence_hz) % 1.0

        inv_dt = 1.0 / CONTROL_DT
        v_com = (self._com_pos[:, 0] - prev_com_x) * inv_dt
        foot_r_x = self._foot_r_pos[:, 0]
        foot_l_x = self._foot_l_pos[:, 0]
        v_feet = (0.5 * (foot_r_x + foot_l_x) - prev_feet_x) * inv_dt
        v_prog = 0.55 * v_com + 0.45 * v_feet

        gz = ground_heights_batch(cur_x, cur_y, out=self._ground_z)
        rel_cur_z = cur_z - gz
        rel_torso_z = torso_z - gz

        upright = np.clip((torso_up_z - 0.45) * (1.0 / 0.55), 0.0, 1.0)
        height_ok = np.clip((rel_cur_z - 0.56) * (1.0 / 0.29), 0.0, 1.0)
        pos_facing = np.maximum(0.0, facing_x)
        fwd_align = 0.20 + 0.80 * pos_facing

        r_alive = 0.32 * upright * (0.5 + 0.5 * height_ok)
        v_c = np.clip(v_prog, -1.5, 11.5)
        v_shaped = 4.40 * np.minimum(v_c, 4.5) + 1.80 * np.maximum(0.0, v_c - 4.5)
        r_vel = (
            v_shaped
            * (upright * upright)
            * (0.4 + 0.6 * height_ok)
            * fwd_align
        )
        vel_gate = np.clip(v_prog, 0.0, 1.0)
        r_stride = 0.45 * np.minimum(0.65, np.abs(foot_r_x - foot_l_x)) * vel_gate * upright

        single_support = (grf_r > 0.12) ^ (grf_l > 0.12)
        flight_phase = (grf_r < 0.06) & (grf_l < 0.06) & (v_prog > 2.2)
        sw_r = np.where(grf_r < 0.08, np.maximum(0.0, (self._foot_r_pos[:, 2] - gz) - 0.072), 0.0)
        sw_l = np.where(grf_l < 0.08, np.maximum(0.0, (self._foot_l_pos[:, 2] - gz) - 0.072), 0.0)
        r_gait = (
            (0.55 * single_support + 0.75 * flight_phase) * np.clip(v_prog, 0.0, 2.0)
            + 1.60 * (np.minimum(0.11, sw_r) + np.minimum(0.11, sw_l)) * vel_gate
        ) * upright

        hip_diff = q_cur[:, self._hip_r_idx] - q_cur[:, self._hip_l_idx]
        sh_diff = q_cur[:, self._sh_l_idx] - q_cur[:, self._sh_r_idx]
        r_arms = 0.40 * np.clip(hip_diff * sh_diff, -0.35, 0.35) * vel_gate * upright

        r_height = -2.20 * np.maximum(0.0, 0.84 - rel_cur_z)
        r_lane = -0.85 * np.maximum(0.0, np.abs(cur_y) - 1.20) - 0.08 * np.abs(vy)
        r_posture = 0.25 * pos_facing - 0.55 * np.abs(torso_roll_y)
        np.subtract(act, self._prev_action, out=self._act_diff_f32)
        ctrl_sq_mean = np.einsum("ij,ij->i", self._tau_buf, self._tau_buf) * self._inv_act_dim
        diff_sq_mean = (
            np.einsum("ij,ij->i", self._act_diff_f32, self._act_diff_f32) * self._inv_act_dim
        )
        r_effort = -0.025 * ctrl_sq_mean - 0.015 * diff_sq_mean
        np.subtract(q_cur, self._q_mid_64, out=self._q_norm_buf)
        self._q_norm_buf *= self._inv_q_half_64
        np.abs(self._q_norm_buf, out=self._q_norm_buf)
        self._q_norm_buf -= 0.94
        np.maximum(0.0, self._q_norm_buf, out=self._q_norm_buf)
        r_limit = -0.08 * np.sum(self._q_norm_buf, axis=1)
        vis_center = np.max(self._obs_buf[:, _VISION_PROX_OFF + 3 : _VISION_PROX_OFF + 6], axis=1)
        r_head = (
            0.10 * np.maximum(0.0, self._head_fwd[:, 0]) + 0.06 * np.minimum(1.0, vis_center)
        ) * upright

        swing_clear = np.maximum(self._foot_r_pos[:, 2] - gz, self._foot_l_pos[:, 2] - gz)
        r_obst = obstacle_reward_batch(
            cur_x,
            cur_y,
            self._next_obst_idx,
            upright,
            swing_clear,
            vel_gate,
            self.goal_dist,
        )

        rew = (
            r_alive
            + r_vel
            + r_stride
            + r_gait
            + r_arms
            + r_height
            + r_lane
            + r_posture
            + r_effort
            + r_limit
            + r_head
            + r_obst
        )

        fell = (rel_cur_z < 0.50) | (rel_torso_z < 0.60) | (torso_up_z < 0.30)
        goal_reached = cur_x >= self.goal_dist
        timed_out = self._step_count >= self.max_episode_steps

        if fell.any():
            rew = np.where(fell, rew - 30.0, rew)
        goal_only = goal_reached & (~fell)
        if goal_only.any():
            elapsed_arr = np.maximum(0.5, self._step_count * CONTROL_DT)
            rew = np.where(goal_only, rew + 80.0 + (self.goal_dist / elapsed_arr) * 18.0, rew)

        dones = fell | goal_reached | timed_out
        self._prev_action[:] = act
        self._ep_reward += rew
        self._ep_rew_snap[:] = self._ep_reward
        self._elapsed_snap[:] = self._step_count * CONTROL_DT
        self._ep_full_run_snap[:] = self._is_full_run

        self._obs_slot ^= 1
        out_obs = self._obs_bufs[self._obs_slot]
        self._obs_buf = out_obs
        self._collect_frontier_states(cur_x, vx, upright, dones)
        self._fill_obs_rows(slice(None), grf_r, grf_l, out_obs, q_override=q_cur, qd_override=qd_cur)
        rewards = rew.astype(np.float32)

        term_obs: dict[int, np.ndarray] = {}
        if dones.any():
            done_idx = np.flatnonzero(dones)
            for i in done_idx:
                if copy_terminal_obs or (timed_out[i] and not fell[i] and not goal_reached[i]):
                    term_obs[int(i)] = out_obs[i].copy()
            self._reset_indices(done_idx, out_obs)

        return (
            out_obs,
            rewards,
            dones,
            cur_x,
            vx,
            upright,
            fell,
            goal_reached,
            timed_out,
            term_obs,
        )

    def step_batch(
        self, actions: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[int, np.ndarray],
    ]:
        """Vectorized step without per-environment dicts for maximum RL throughput."""
        (
            next_obs,
            rewards,
            dones,
            cur_x,
            vx,
            upright,
            fell,
            goal_reached,
            timed_out,
            term_obs,
        ) = self._step_core(actions, copy_terminal_obs=False)
        return (
            next_obs,
            rewards,
            dones,
            cur_x,
            vx,
            upright,
            fell,
            goal_reached,
            timed_out,
            self._elapsed_snap,
            self._ep_rew_snap,
            term_obs,
        )

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        (
            next_obs,
            rewards,
            dones,
            cur_x,
            vx,
            upright,
            fell,
            goal_reached,
            timed_out,
            term_obs,
        ) = self._step_core(actions, copy_terminal_obs=True)
        self.sync_render_state()

        infos: list[dict[str, Any]] = []
        for i in range(self.num_envs):
            inf: dict[str, Any] = {
                "x": float(cur_x[i]),
                "y": float(self._pelvis_pos[i, 1]),
                "z": float(self._pelvis_pos[i, 2]),
                "vx": float(vx[i]),
                "upright": float(upright[i]),
                "fell": bool(fell[i]),
                "goal_reached": bool(goal_reached[i]),
                "timed_out": bool(timed_out[i]),
                "elapsed_s": float(self._elapsed_snap[i]),
                "episode_reward": float(self._ep_rew_snap[i]),
            }
            if i in term_obs:
                inf["terminal_obs"] = term_obs[i]
            infos.append(inf)

        return next_obs, rewards, dones, infos

    def close(self) -> None:
        if getattr(self, "_rollout", None) is not None:
            try:
                self._rollout.close()
            except Exception:
                pass
            self._rollout = None  # type: ignore[assignment]
