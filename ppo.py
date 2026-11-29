"""PyTorch PPO (Proximal Policy Optimization) agent trained from scratch (ARM & x86)."""

from __future__ import annotations

import math
import os
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import (
    BODY_OBS_DIM,
    BRAIN_BODY_DIM,
    BRAIN_TRUNK_DIM,
    BRAIN_VIS_DIM,
    CLIP_EPS,
    CRITIC_HIDDEN,
    CRITIC_LR,
    DUAL_CLIP,
    ENTROPY_COEF,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    PPO_EPOCHS,
    SYMMETRY_COEF,
    TARGET_KL,
    VALUE_COEF,
    VF_CLIP,
    VISION_OBS_DIM,
)
from humanoid_env import ACT_DIM, build_mirror_indices

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_STD_MIN = -2.40
_LOG_STD_MAX = -0.60
_LOG_STD_FINAL_MAX = -1.72
_CRITIC_LR_MIN = 2.0e-4


def _current_log_std_max(updates_done: int) -> float:
    """Keep wide exploration early (0..220) and decay smoothly by cosine (220..950)."""
    if updates_done <= 220:
        return _LOG_STD_MAX
    frac = min(1.0, (updates_done - 220) / 730.0)
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
    return _LOG_STD_FINAL_MAX + (_LOG_STD_MAX - _LOG_STD_FINAL_MAX) * cos_decay


def _current_critic_lr(updates_done: int) -> float:
    """Smoothly anneal critic learning rate in late training to reduce value oscillation."""
    if updates_done <= 220:
        return CRITIC_LR
    frac = min(1.0, (updates_done - 220) / 980.0)
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
    return _CRITIC_LR_MIN + (CRITIC_LR - _CRITIC_LR_MIN) * cos_decay


def _select_device_and_precision() -> tuple[torch.device, bool, torch.dtype, int]:
    """Select optimal accelerator and precision on x86 (CUDA/ROCm/XPU/AVX) and ARM (MPS/CUDA/NEON)."""
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    mach = platform.machine().lower()
    n_cpus = max(1, os.cpu_count() or 4)
    if mach in ("x86_64", "amd64", "i386", "i686"):
        cpu_upd_threads = min(8, max(2, n_cpus // 2))
    else:
        cpu_upd_threads = min(8, max(2, n_cpus))

    forced = os.environ.get("BIPED_DEVICE", "auto").strip().lower()

    if forced in ("auto", "cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        if bf16_ok:
            return torch.device("cuda"), True, torch.bfloat16, cpu_upd_threads
        # Pre-Ampere CUDA GPUs (Pascal/Volta/Turing): FP16 with GradScaler
        return torch.device("cuda"), True, torch.float16, cpu_upd_threads

    if (
        forced in ("auto", "mps")
        and getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps"), True, torch.bfloat16, cpu_upd_threads

    if (
        forced in ("auto", "xpu")
        and getattr(torch, "xpu", None) is not None
        and torch.xpu.is_available()
    ):
        return torch.device("xpu"), True, torch.bfloat16, cpu_upd_threads

    return torch.device("cpu"), False, torch.float32, cpu_upd_threads


def _silu_np(x: np.ndarray) -> np.ndarray:
    """Vectorized float32 SiLU (Swish) activation."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * sig


def _silu_inplace(x: np.ndarray, tmp: np.ndarray) -> np.ndarray:
    """In-place SiLU activation reusing a temporary buffer (zero allocations)."""
    np.clip(x, -20.0, 20.0, out=tmp)
    np.negative(tmp, out=tmp)
    np.exp(tmp, out=tmp)
    np.add(tmp, 1.0, out=tmp)
    np.divide(x, tmp, out=x)
    return x


def _layernorm_np(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """Exact vectorized float32 LayerNorm."""
    mean = x.mean(axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _layernorm_inplace(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    tmp: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """In-place exact LayerNorm reusing a temporary buffer (zero allocations)."""
    mean = x.mean(axis=-1, keepdims=True)
    np.subtract(x, mean, out=x)
    np.multiply(x, x, out=tmp)
    inv_std = np.reciprocal(np.sqrt(tmp.mean(axis=-1, keepdims=True) + np.float32(eps)))
    np.multiply(x, inv_std, out=x)
    np.multiply(x, weight, out=x)
    np.add(x, bias, out=x)
    return x


def _build_obs_norm_mask(obs_dim: int) -> np.ndarray:
    """Standardize only unbounded physical quantities; preserve already-bounded inputs."""
    mask = np.ones(obs_dim, dtype=bool)
    # 1:10 -> unit orientation vectors (torso_up, pelvis_fwd, torso_fwd)
    mask[1:10] = False
    # 16:16+ACT_DIM -> joint angles already normalized to [-1, 1]
    mask[16 : 16 + ACT_DIM] = False
    g = 16 + 2 * ACT_DIM
    # g+10 -> normalized goal distance (prevents inv_std explosion on short starts)
    mask[g + 10] = False
    # g+12, g+13 -> phase sin/cos
    mask[g + 12 : g + 14] = False
    # previous action, head orientation, and 60° vision cone (prox in [0,1], height in meters)
    prev_off = g + 14
    mask[prev_off:obs_dim] = False
    return mask


class RunningMeanStd:
    """Selective incremental normalization of observations/returns to stabilize PPO."""

    def __init__(
        self,
        shape: int,
        eps: float = 1e-4,
        norm_mask: np.ndarray | None = None,
        min_var: float = 1e-2,
        max_count: float | None = None,
    ) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps
        self.min_var = float(min_var)
        self.max_count = max_count
        self.norm_mask = (
            np.asarray(norm_mask, dtype=bool)
            if norm_mask is not None
            else np.ones(shape, dtype=bool)
        )
        self._inv_std = np.ones(shape, dtype=np.float32)
        self._mean_f32 = np.zeros(shape, dtype=np.float32)
        self._refresh_cache()

    def _refresh_cache(self) -> None:
        safe_var = np.maximum(self.var, self.min_var)
        inv_std = (1.0 / np.sqrt(safe_var)).astype(np.float32)
        mean_f32 = self.mean.astype(np.float32)
        self._mean_f32 = np.where(self.norm_mask, mean_f32, np.float32(0.0))
        self._inv_std = np.where(self.norm_mask, inv_std, np.float32(1.0))

    def _merge_stats(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        eff_count = min(self.count, self.max_count) if self.max_count is not None else self.count
        delta = batch_mean - self.mean
        tot_count = eff_count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * eff_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (eff_count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count
        self._refresh_cache()

    def update(self, x: np.ndarray) -> None:
        self._merge_stats(np.mean(x, axis=0), np.var(x, axis=0), x.shape[0])

    def update_symmetric(self, x: np.ndarray, perm: np.ndarray, sign: np.ndarray) -> None:
        """Update mean/variance with both the batch and its bilateral mirror without copying."""
        m1 = np.mean(x, axis=0, dtype=np.float64)
        v1 = np.var(x, axis=0, dtype=np.float64)
        m2 = m1[perm] * sign
        v2 = v1[perm]
        batch_mean = 0.5 * (m1 + m2)
        batch_var = 0.5 * (v1 + v2) + 0.25 * ((m1 - m2) ** 2)
        self._merge_stats(batch_mean, batch_var, x.shape[0] * 2)

    def normalize(self, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        if out is None:
            normed = (x - self._mean_f32) * self._inv_std
            np.clip(normed, -6.0, 6.0, out=normed)
            return normed
        np.subtract(x, self._mean_f32, out=out)
        np.multiply(out, self._inv_std, out=out)
        np.clip(out, -6.0, 6.0, out=out)
        return out

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])
        self._refresh_cache()


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    """Visuomotor FiLM + SiLU Actor and decoupled LayerNorm Critic trained from scratch."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        if obs_dim != BODY_OBS_DIM + VISION_OBS_DIM:
            raise ValueError(
                f"obs_dim={obs_dim} incompatible with BODY_OBS_DIM+VISION_OBS_DIM={BODY_OBS_DIM + VISION_OBS_DIM}"
            )
        self.act_fn = nn.SiLU()

        # Actor: somatosensory & 60° visual cortex modulated by FiLM + motor trunk
        self.body_enc = _ortho_init(nn.Linear(BODY_OBS_DIM, BRAIN_BODY_DIM))
        self.vis_enc = _ortho_init(nn.Linear(VISION_OBS_DIM, BRAIN_VIS_DIM))
        self.vis_mod = _ortho_init(nn.Linear(BRAIN_VIS_DIM, 2 * BRAIN_BODY_DIM), std=0.5)
        self.trunk = _ortho_init(nn.Linear(BRAIN_BODY_DIM, BRAIN_TRUNK_DIM))
        self.motor_head = _ortho_init(nn.Linear(BRAIN_TRUNK_DIM, act_dim), std=0.01)

        # Decoupled Critic: prevents value regression updates from corrupting motor representations
        c1, c2 = CRITIC_HIDDEN
        self.critic_fc1 = _ortho_init(nn.Linear(obs_dim, c1))
        self.critic_ln1 = nn.LayerNorm(c1)
        self.critic_fc2 = _ortho_init(nn.Linear(c1, c2))
        self.critic_ln2 = nn.LayerNorm(c2)
        self.value_head = _ortho_init(nn.Linear(c2, 1), std=1.0)

        init_lstd = torch.full((1, act_dim), -1.12)
        init_lstd[0, :3] = -1.28
        if act_dim > 19:
            init_lstd[0, 19:] = -1.28
        self.log_std = nn.Parameter(init_lstd)

    def _encode_actor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bh = self.act_fn(self.body_enc(x[:, :BODY_OBS_DIM]))
        vh = self.act_fn(self.vis_enc(x[:, BODY_OBS_DIM:]))
        gb = self.vis_mod(vh)
        gamma = gb[:, :BRAIN_BODY_DIM]
        beta = gb[:, BRAIN_BODY_DIM:]
        fused = bh * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        trunk_h = self.act_fn(self.trunk(fused))
        return fused, trunk_h

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        _, trunk_h = self._encode_actor(x)
        return torch.tanh(self.motor_head(trunk_h))

    def forward_actor_with_acts(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fused, trunk_h = self._encode_actor(x)
        mean = torch.tanh(self.motor_head(trunk_h))
        return mean, [x, fused, trunk_h, mean]

    def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act_fn(self.critic_ln1(self.critic_fc1(x)))
        h = self.act_fn(self.critic_ln2(self.critic_fc2(h)))
        return self.value_head(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(x), self.forward_critic(x)

    def actor_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (n, p)
            for n, p in self.named_parameters()
            if not n.startswith("critic_") and not n.startswith("value_head")
        ]

    def critic_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (n, p)
            for n, p in self.named_parameters()
            if n.startswith("critic_") or n.startswith("value_head")
        ]

    def get_action_and_value(
        self, x: torch.Tensor, deterministic: bool = False, return_acts: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        fused, trunk_h = self._encode_actor(x)
        mean = torch.tanh(self.motor_head(trunk_h))
        value = self.forward_critic(x)
        acts = [x, fused, trunk_h, mean] if return_acts else None

        clamped_log_std = torch.clamp(self.log_std, _LOG_STD_MIN, _LOG_STD_MAX)
        std = torch.exp(clamped_log_std)
        if deterministic:
            action = mean
            log_prob = (-clamped_log_std - _HALF_LOG_2PI).sum(dim=-1).expand(mean.shape[0])
        else:
            noise = torch.randn_like(mean)
            action = mean + std * noise
            log_prob = (-0.5 * (noise * noise) - clamped_log_std - _HALF_LOG_2PI).sum(dim=-1)
        return action, log_prob, value, acts


class PPOAgent:
    """PPO trainer from scratch optimized for ARM (MPS/NEON) and x86 (CUDA/AVX)."""

    def __init__(self, obs_dim: int, act_dim: int, lr: float = LEARNING_RATE) -> None:
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        self.device, self._use_amp, self._amp_dtype, self._cpu_upd_threads = (
            _select_device_and_precision()
        )
        self._is_cuda = self.device.type == "cuda"
        self._use_grad_scaler = self._is_cuda and self._use_amp and self._amp_dtype == torch.float16
        self._scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self._use_grad_scaler else None
        )
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.base_lr = lr
        self.lr = lr
        self.critic_lr = CRITIC_LR
        self._rng = np.random.default_rng()

        self.obs_rms = RunningMeanStd(
            obs_dim, norm_mask=_build_obs_norm_mask(obs_dim), min_var=1e-2
        )
        self.ret_rms = RunningMeanStd(1, min_var=1e-4)
        self._ret_acc: np.ndarray | None = None
        self._rms_stage: np.ndarray | None = None
        self._rms_stage_ptr: int = 0
        self._infer_cache: dict[int, dict[str, np.ndarray]] = {}
        self._pinned_cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}

        self.updates_done = 0
        self.last_loss = 0.0
        self.last_entropy = 0.0
        self.last_value = 0.0
        self.last_values = np.zeros(1, dtype=np.float32)
        self.last_metrics: dict[str, float] = {}
        self.nan_rollbacks = 0

        self.net = ActorCritic(obs_dim, act_dim).to(self.device)
        self._init_optimizers()

        obs_perm, obs_sign, act_perm, act_sign = build_mirror_indices()
        self._obs_perm_np = obs_perm
        self._obs_sign_np = obs_sign
        self._obs_perm_t = torch.from_numpy(obs_perm).to(self.device)
        self._obs_sign_t = torch.from_numpy(obs_sign).to(self.device)
        self._act_perm_t = torch.from_numpy(act_perm).to(self.device)
        self._act_sign_t = torch.from_numpy(act_sign).to(self.device)

    def _make_adamw(self, param_groups: list[dict]) -> torch.optim.AdamW:
        try:
            return torch.optim.AdamW(param_groups, eps=1e-5, fused=True)
        except (RuntimeError, ValueError, TypeError):
            try:
                return torch.optim.AdamW(param_groups, eps=1e-5, foreach=True)
            except (RuntimeError, ValueError, TypeError):
                return torch.optim.AdamW(param_groups, eps=1e-5)

    def _init_optimizers(self) -> None:
        actor_named = self.net.actor_parameters()
        critic_named = self.net.critic_parameters()
        self.actor_params = [p for _, p in actor_named]
        self.critic_params = [p for _, p in critic_named]
        self.brain_params = self.actor_params + self.critic_params

        self.lr = self.base_lr
        actor_decay = [p for n, p in actor_named if n != "log_std" and p.ndim >= 2]
        actor_no_decay = [p for n, p in actor_named if n == "log_std" or p.ndim < 2]
        critic_decay = [p for _, p in critic_named if p.ndim >= 2]
        critic_no_decay = [p for _, p in critic_named if p.ndim < 2]

        # Single fused AdamW optimizer with independent LRs (actor and critic share no weights)
        self.opt = self._make_adamw(
            [
                {"params": actor_decay, "weight_decay": 1e-5, "lr": self.lr, "role": "actor"},
                {"params": actor_no_decay, "weight_decay": 0.0, "lr": self.lr, "role": "actor"},
                {"params": critic_decay, "weight_decay": 1e-4, "lr": self.critic_lr, "role": "critic"},
                {"params": critic_no_decay, "weight_decay": 0.0, "lr": self.critic_lr, "role": "critic"},
            ]
        )
        self._sync_np_weights()

    def _set_actor_lr(self, lr: float) -> None:
        self.lr = lr
        for pg in self.opt.param_groups:
            if pg.get("role") == "actor":
                pg["lr"] = lr

    def _set_critic_lr(self, lr: float) -> None:
        self.critic_lr = lr
        for pg in self.opt.param_groups:
            if pg.get("role") == "critic":
                pg["lr"] = lr

    def _flat_param_views(self) -> tuple[tuple[torch.Tensor, bool], ...]:
        """Canonical contiguous order to transfer weights between PyTorch and NumPy."""
        n = self.net
        return (
            (n.body_enc.weight, True),
            (n.body_enc.bias, False),
            (n.vis_enc.weight, True),
            (n.vis_enc.bias, False),
            (n.vis_mod.weight, True),
            (n.vis_mod.bias, False),
            (n.trunk.weight, True),
            (n.trunk.bias, False),
            (n.motor_head.weight, True),
            (n.motor_head.bias, False),
            (n.critic_fc1.weight, True),
            (n.critic_fc1.bias, False),
            (n.critic_ln1.weight, False),
            (n.critic_ln1.bias, False),
            (n.critic_fc2.weight, True),
            (n.critic_fc2.bias, False),
            (n.critic_ln2.weight, False),
            (n.critic_ln2.bias, False),
            (n.value_head.weight, True),
            (n.value_head.bias, False),
            (n.log_std, False),
        )

    def _sync_np_weights(self) -> None:
        """Transfer actor and critic parameters in a single flat contiguous buffer."""
        with torch.no_grad():
            parts = tuple(
                (t.t().reshape(-1) if trans else t.reshape(-1))
                for t, trans in self._flat_param_views()
            )
            flat = torch.cat(parts).cpu().numpy()
            self._flat_np = flat
            o = 0

            def take(shape: tuple[int, ...]) -> np.ndarray:
                nonlocal o
                sz = 1
                for dim in shape:
                    sz *= dim
                arr = flat[o : o + sz].reshape(shape)
                o += sz
                return arr

            ad = self.act_dim
            bd, vd, td = BRAIN_BODY_DIM, BRAIN_VIS_DIM, BRAIN_TRUNK_DIM
            c1, c2 = CRITIC_HIDDEN
            self._bw = take((BODY_OBS_DIM, bd))
            self._bb = take((bd,))
            self._vw = take((VISION_OBS_DIM, vd))
            self._vb = take((vd,))
            self._mw_gb = take((vd, 2 * bd))
            self._mb_gb = take((2 * bd,))
            self._tw = take((bd, td))
            self._tb = take((td,))
            self._aw = take((td, ad))
            self._ab = take((ad,))

            self._cw1 = take((self.obs_dim, c1))
            self._cb1 = take((c1,))
            self._cln1_w = take((c1,))
            self._cln1_b = take((c1,))
            self._cw2 = take((c1, c2))
            self._cb2 = take((c2,))
            self._cln2_w = take((c2,))
            self._cln2_b = take((c2,))
            self._vw_h = take((c2, 1))
            self._vb_h = take((1,))

            lstd = take((1, ad))
            cur_max = _current_log_std_max(self.updates_done)
            clamped = np.clip(lstd, _LOG_STD_MIN, cur_max).astype(np.float32, copy=False)
            self._std_np = np.exp(clamped).astype(np.float32, copy=False)
            self._const_lp_np = float(np.sum(-clamped - _HALF_LOG_2PI))
            self.policy_std = float(self._std_np.mean())

    def _load_from_flat_np(self, flat_np: np.ndarray) -> None:
        """Restore all device parameters from a CPU backup copy on NaN."""
        with torch.no_grad():
            flat_t = torch.from_numpy(flat_np).to(self.device)
            o = 0
            for param, trans in self._flat_param_views():
                sz = param.numel()
                chunk = flat_t[o : o + sz]
                o += sz
                if trans:
                    param.copy_(chunk.reshape(param.shape[1], param.shape[0]).t())
                else:
                    param.copy_(chunk.reshape(param.shape))

    def _get_infer_bufs(self, n: int) -> dict[str, np.ndarray]:
        bufs = self._infer_cache.get(n)
        if bufs is None:
            c1, c2 = CRITIC_HIDDEN
            bufs = {
                "norm": np.empty((n, self.obs_dim), dtype=np.float32),
                "bh": np.empty((n, BRAIN_BODY_DIM), dtype=np.float32),
                "vh": np.empty((n, BRAIN_VIS_DIM), dtype=np.float32),
                "gb": np.empty((n, 2 * BRAIN_BODY_DIM), dtype=np.float32),
                "th": np.empty((n, BRAIN_TRUNK_DIM), dtype=np.float32),
                "tmp_b": np.empty((n, BRAIN_BODY_DIM), dtype=np.float32),
                "tmp_v": np.empty((n, BRAIN_VIS_DIM), dtype=np.float32),
                "tmp_t": np.empty((n, BRAIN_TRUNK_DIM), dtype=np.float32),
                "mean": np.empty((n, self.act_dim), dtype=np.float32),
                "act": np.empty((n, self.act_dim), dtype=np.float32),
                "noise": np.empty((n, self.act_dim), dtype=np.float32),
                "dummy_val": np.zeros(n, dtype=np.float32),
                "ch1": np.empty((n, c1), dtype=np.float32),
                "ctmp1": np.empty((n, c1), dtype=np.float32),
                "ch2": np.empty((n, c2), dtype=np.float32),
                "ctmp2": np.empty((n, c2), dtype=np.float32),
                "cval": np.empty((n, 1), dtype=np.float32),
            }
            self._infer_cache[n] = bufs
        return bufs

    def _flush_obs_rms(self) -> None:
        if self._rms_stage is not None and self._rms_stage_ptr > 0:
            view = self._rms_stage[: self._rms_stage_ptr].reshape(-1, self.obs_dim)
            self.obs_rms.update_symmetric(view, self._obs_perm_np, self._obs_sign_np)
            self._rms_stage_ptr = 0

    def reset_weights(self) -> None:
        self.obs_rms = RunningMeanStd(
            self.obs_dim, norm_mask=_build_obs_norm_mask(self.obs_dim), min_var=1e-2
        )
        self.ret_rms = RunningMeanStd(1, min_var=1e-4)
        self._ret_acc = None
        self._rms_stage_ptr = 0
        self.updates_done = 0
        self.critic_lr = CRITIC_LR
        self.last_loss = 0.0
        self.last_entropy = 0.0
        self.last_value = 0.0
        self.last_values = np.zeros(1, dtype=np.float32)
        self.last_metrics = {}
        self.net = ActorCritic(self.obs_dim, self.act_dim).to(self.device)
        if self._use_grad_scaler:
            self._scaler = torch.amp.GradScaler("cuda", enabled=True)
        self._init_optimizers()

    def _mirror_obs(self, obs_t: torch.Tensor) -> torch.Tensor:
        return obs_t[:, self._obs_perm_t] * self._obs_sign_t

    def _mirror_act(self, act_t: torch.Tensor) -> torch.Tensor:
        return act_t[:, self._act_perm_t] * self._act_sign_t

    def _encode_actor_np(
        self, norm_obs: np.ndarray, bufs: dict[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized inference with preallocated buffers and fused FiLM SGEMM."""
        if bufs is None:
            bufs = self._get_infer_bufs(norm_obs.shape[0])
        bh = bufs["bh"]
        vh = bufs["vh"]
        gb = bufs["gb"]
        th = bufs["th"]

        np.matmul(norm_obs[:, :BODY_OBS_DIM], self._bw, out=bh)
        np.add(bh, self._bb, out=bh)
        _silu_inplace(bh, bufs["tmp_b"])

        np.matmul(norm_obs[:, BODY_OBS_DIM:], self._vw, out=vh)
        np.add(vh, self._vb, out=vh)
        _silu_inplace(vh, bufs["tmp_v"])

        np.matmul(vh, self._mw_gb, out=gb)
        np.add(gb, self._mb_gb, out=gb)
        gamma = gb[:, :BRAIN_BODY_DIM]
        beta = gb[:, BRAIN_BODY_DIM:]
        np.tanh(gamma, out=gamma)
        np.multiply(gamma, 0.5, out=gamma)
        np.add(gamma, 1.0, out=gamma)
        np.multiply(bh, gamma, out=bh)
        np.add(bh, beta, out=bh)

        np.matmul(bh, self._tw, out=th)
        np.add(th, self._tb, out=th)
        _silu_inplace(th, bufs["tmp_t"])
        return bh, th

    def _predict_value_np(
        self, norm_obs: np.ndarray, bufs: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Critic inference in NumPy with preallocated buffers (zero allocations)."""
        if bufs is None:
            bufs = self._get_infer_bufs(norm_obs.shape[0])
        ch1 = bufs["ch1"]
        ch2 = bufs["ch2"]
        cval = bufs["cval"]

        np.matmul(norm_obs, self._cw1, out=ch1)
        np.add(ch1, self._cb1, out=ch1)
        _layernorm_inplace(ch1, self._cln1_w, self._cln1_b, bufs["ctmp1"])
        _silu_inplace(ch1, bufs["ctmp1"])

        np.matmul(ch1, self._cw2, out=ch2)
        np.add(ch2, self._cb2, out=ch2)
        _layernorm_inplace(ch2, self._cln2_w, self._cln2_b, bufs["ctmp2"])
        _silu_inplace(ch2, bufs["ctmp2"])

        np.matmul(ch2, self._vw_h, out=cval)
        np.add(cval, self._vb_h, out=cval)
        return cval.ravel()

    def act(
        self,
        obs: np.ndarray,
        update_rms: bool = True,
        deterministic: bool = False,
        return_acts: bool = True,
        return_value: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray] | None, np.ndarray]:
        n = obs.shape[0]
        if update_rms:
            if self.obs_rms.count < 4096.0:
                self.obs_rms.update_symmetric(obs, self._obs_perm_np, self._obs_sign_np)
            else:
                if self._rms_stage is None or self._rms_stage.shape[1] != n:
                    self._rms_stage = np.empty((32, n, self.obs_dim), dtype=np.float32)
                    self._rms_stage_ptr = 0
                self._rms_stage[self._rms_stage_ptr] = obs
                self._rms_stage_ptr += 1
                if self._rms_stage_ptr >= 32:
                    self._flush_obs_rms()

        bufs = self._get_infer_bufs(n)
        norm_obs = self.obs_rms.normalize(obs, out=bufs["norm"])

        fused, trunk_h = self._encode_actor_np(norm_obs, bufs)
        mean = bufs["mean"]
        np.matmul(trunk_h, self._aw, out=mean)
        np.add(mean, self._ab, out=mean)
        np.tanh(mean, out=mean)

        if return_value:
            val_np = self._predict_value_np(norm_obs, bufs)
            self.last_values = val_np.copy()
            self.last_value = float(val_np[0])
        else:
            val_np = bufs["dummy_val"]

        if deterministic:
            act_np = mean
            logp_np = np.full(n, self._const_lp_np, dtype=np.float32)
        else:
            noise = bufs["noise"]
            self._rng.standard_normal(out=noise, dtype=np.float32)
            act_np = bufs["act"]
            np.multiply(noise, self._std_np, out=act_np)
            np.add(act_np, mean, out=act_np)
            logp_np = (self._const_lp_np - 0.5 * np.einsum("ij,ij->i", noise, noise)).astype(
                np.float32, copy=False
            )

        acts_np = (
            [norm_obs.copy(), fused.copy(), trunk_h.copy(), mean.copy()] if return_acts else None
        )
        return act_np, logp_np, val_np, acts_np, norm_obs

    def predict_value(self, obs: np.ndarray) -> np.ndarray:
        bufs = self._get_infer_bufs(obs.shape[0])
        norm_obs = self.obs_rms.normalize(obs, out=bufs["norm"])
        return self._predict_value_np(norm_obs, bufs).copy()

    def _scale_rewards(self, rew_buf: np.ndarray, done_buf: np.ndarray) -> np.ndarray:
        """Normalize rewards by the running standard deviation of discounted returns."""
        steps, n_envs = rew_buf.shape
        if self._ret_acc is None or self._ret_acc.shape[0] != n_envs:
            self._ret_acc = np.zeros(n_envs, dtype=np.float64)

        ret_samples = np.empty((steps, n_envs), dtype=np.float64)
        for t in range(steps):
            self._ret_acc = self._ret_acc * GAMMA + rew_buf[t]
            ret_samples[t] = self._ret_acc
            self._ret_acc *= ~done_buf[t]
        self.ret_rms.update(ret_samples.reshape(-1, 1))
        scale = max(5.0, float(np.sqrt(self.ret_rms.var[0] + 1e-6)))
        return np.clip(rew_buf / scale, -10.0, 10.0).astype(np.float32)

    def _to_device(self, arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        if self._is_cuda:
            key = (tuple(t.shape), t.dtype)
            pinned = self._pinned_cache.get(key)
            if pinned is None:
                pinned = torch.empty_like(t, pin_memory=True)
                self._pinned_cache[key] = pinned
            pinned.copy_(t)
            return pinned.to(self.device, non_blocking=True)
        return t.to(self.device)

    def update(
        self,
        norm_obs_buf: np.ndarray,
        act_buf: np.ndarray,
        logp_buf: np.ndarray,
        rew_buf: np.ndarray,
        done_buf: np.ndarray,
        val_buf: np.ndarray | None,
        next_val: np.ndarray,
        timeout_buf: np.ndarray | None = None,
        term_val_buf: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute GAE-Lambda and run PPO with symmetric augmentation and adaptive LR."""
        self._flush_obs_rms()
        if self.device.type == "cpu":
            torch.set_num_threads(self._cpu_upd_threads)
        try:
            return self._update_inner(
                norm_obs_buf,
                act_buf,
                logp_buf,
                rew_buf,
                done_buf,
                val_buf,
                next_val,
                timeout_buf,
                term_val_buf,
            )
        finally:
            if self.device.type == "cpu":
                torch.set_num_threads(1)

    def _update_inner(
        self,
        norm_obs_buf: np.ndarray,
        act_buf: np.ndarray,
        logp_buf: np.ndarray,
        rew_buf: np.ndarray,
        done_buf: np.ndarray,
        val_buf: np.ndarray | None,
        next_val: np.ndarray,
        timeout_buf: np.ndarray | None = None,
        term_val_buf: np.ndarray | None = None,
    ) -> dict[str, float]:
        steps, n_envs = rew_buf.shape
        if not (
            np.isfinite(rew_buf).all()
            and np.isfinite(norm_obs_buf).all()
            and np.isfinite(act_buf).all()
            and np.isfinite(logp_buf).all()
        ):
            self.nan_rollbacks += 1
            return {
                "loss": self.last_loss,
                "entropy": self.last_entropy,
                "std": self.policy_std,
                **self.last_metrics,
            }

        dev = self.device
        dev_type = dev.type
        use_amp = self._use_amp
        amp_dtype = self._amp_dtype

        b_obs = norm_obs_buf.reshape(-1, self.obs_dim)
        b_act = act_buf.reshape(-1, self.act_dim)
        b_logp = logp_buf.reshape(-1)
        t_obs = self._to_device(b_obs)
        t_act = self._to_device(b_act)
        t_logp = self._to_device(b_logp)

        # Evaluate critic in a single FP32 batch (LayerNorm is faster and more accurate in FP32)
        if val_buf is None:
            with torch.no_grad():
                t_val = self.net.forward_critic(t_obs)
            b_val = t_val.cpu().numpy()
            val_buf_2d = b_val.reshape(steps, n_envs)
        else:
            val_buf_2d = val_buf
            b_val = val_buf.reshape(-1)
            t_val = self._to_device(b_val)

        good_flat = self._flat_np.copy()
        scaled_rew = self._scale_rewards(rew_buf, done_buf)

        adv_buf = np.zeros_like(scaled_rew, dtype=np.float32)
        last_gae = np.zeros(n_envs, dtype=np.float32)

        for t in reversed(range(steps)):
            nonterminal = 1.0 - done_buf[t].astype(np.float32)
            nv = next_val if t == steps - 1 else val_buf_2d[t + 1]
            if timeout_buf is not None and term_val_buf is not None:
                nv_eff = np.where(timeout_buf[t], term_val_buf[t], nv * nonterminal)
            else:
                nv_eff = nv * nonterminal
            delta = scaled_rew[t] + GAMMA * nv_eff - val_buf_2d[t]
            last_gae = delta + GAMMA * GAE_LAMBDA * nonterminal * last_gae
            adv_buf[t] = last_gae

        ret_buf = adv_buf + val_buf_2d

        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        t_adv = self._to_device(b_adv)
        t_ret = self._to_device(b_ret)

        m_obs = self._mirror_obs(t_obs)
        m_act = self._mirror_act(t_act)
        cur_log_std_max = _current_log_std_max(self.updates_done)
        self._set_critic_lr(_current_critic_lr(self.updates_done))
        with torch.no_grad():
            self.net.log_std.clamp_(_LOG_STD_MIN, cur_log_std_max)
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
                m_mean0 = self.net.forward_actor(m_obs)
            m_mean0 = m_mean0.float()
            clamped0 = torch.clamp(self.net.log_std, _LOG_STD_MIN, cur_log_std_max)
            diff0 = (m_act - m_mean0) * torch.exp(-clamped0)
            m_logp0 = (-0.5 * (diff0 * diff0) - clamped0 - _HALF_LOG_2PI).sum(dim=-1)

        # Contiguous (N, 2, ...) stacking for direct symmetric batch indexing on GPU/CPU
        t_obs_aug = torch.stack((t_obs, m_obs), dim=1)
        t_act_aug = torch.stack((t_act, m_act), dim=1)
        t_logp_aug = torch.stack((t_logp, m_logp0), dim=1)
        t_adv_aug = torch.stack((t_adv, t_adv), dim=1)
        t_ret_aug = torch.stack((t_ret, t_ret), dim=1)
        t_val_aug = torch.stack((t_val, t_val), dim=1)

        if self.updates_done <= 220:
            ent_coef = ENTROPY_COEF
        else:
            ent_frac = min(1.0, (self.updates_done - 220) / 730.0)
            ent_coef = ENTROPY_COEF * max(0.05, 1.0 - 0.95 * ent_frac)
        batch_total = t_obs.shape[0]
        total_loss_t = torch.zeros((), device=dev)
        ent_t = torch.zeros((), device=dev)
        n_batches = 0
        last_epoch_kl = 0.0
        clip_t = torch.zeros((), device=dev)
        gnorm_t = torch.zeros((), device=dev)
        epochs_run = 0
        scaler = self._scaler

        for _ in range(PPO_EPOCHS):
            epochs_run += 1
            perm = torch.randperm(batch_total, device=dev)
            ep_obs = t_obs_aug[perm].reshape(2 * batch_total, self.obs_dim)
            ep_act = t_act_aug[perm].reshape(2 * batch_total, self.act_dim)
            ep_logp = t_logp_aug[perm].reshape(2 * batch_total)
            ep_adv = t_adv_aug[perm].reshape(2 * batch_total)
            ep_ret = t_ret_aug[perm].reshape(2 * batch_total)
            ep_val = t_val_aug[perm].reshape(2 * batch_total)
            epoch_kl_t = torch.zeros((), device=dev)
            epoch_batches = 0

            mb2 = 2 * MINIBATCH_SIZE
            for start2 in range(0, 2 * batch_total, mb2):
                end2 = start2 + mb2
                both_obs = ep_obs[start2:end2]
                both_ret = ep_ret[start2:end2]
                both_val_old = ep_val[start2:end2]
                both_act = ep_act[start2:end2]
                both_logp_old = ep_logp[start2:end2]
                both_adv_raw = ep_adv[start2:end2]
                both_adv = (both_adv_raw - both_adv_raw.mean()) / (both_adv_raw.std() + 1e-8)

                both_val = self.net.forward_critic(both_obs)
                with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
                    both_mean = self.net.forward_actor(both_obs)

                both_mean = both_mean.float()
                # PPO Value Function Clipping + bilateral critic consistency
                v_clipped = both_val_old + torch.clamp(both_val - both_val_old, -VF_CLIP, VF_CLIP)
                v_loss_unclipped = nn.functional.smooth_l1_loss(
                    both_val, both_ret, beta=1.0, reduction="none"
                )
                v_loss_clipped = nn.functional.smooth_l1_loss(
                    v_clipped, both_ret, beta=1.0, reduction="none"
                )
                v_loss = torch.max(v_loss_unclipped, v_loss_clipped).mean()
                sym_val_loss = nn.functional.mse_loss(both_val[0::2], both_val[1::2])

                mean_act, mirror_mean = both_mean[0::2], both_mean[1::2]

                clamped_log_std = torch.clamp(self.net.log_std, _LOG_STD_MIN, cur_log_std_max)
                inv_std = torch.exp(-clamped_log_std)
                diff = (both_act - both_mean) * inv_std
                new_logp = (-0.5 * (diff * diff) - clamped_log_std - _HALF_LOG_2PI).sum(dim=-1)
                ent_scalar = (0.5 + _HALF_LOG_2PI + clamped_log_std).mean()

                log_ratio = new_logp - both_logp_old
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    epoch_kl_t += ((ratio - 1.0) - log_ratio).mean()
                    clip_t += ((ratio - 1.0).abs() > CLIP_EPS).float().mean()
                epoch_batches += 1

                pg_loss1 = -both_adv * ratio
                pg_loss2 = -both_adv * torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
                clipped_surr = torch.max(pg_loss1, pg_loss2)
                dual_surr = torch.min(clipped_surr, (-DUAL_CLIP) * both_adv)
                pg_loss = torch.where(both_adv < 0.0, dual_surr, clipped_surr).mean()
                sym_act_loss = nn.functional.mse_loss(mean_act, self._mirror_act(mirror_mean))

                loss = (
                    pg_loss
                    - ent_coef * ent_scalar
                    + SYMMETRY_COEF * (sym_act_loss + 0.5 * sym_val_loss)
                    + VALUE_COEF * v_loss
                )

                self.opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.opt)
                    gnorm_t += nn.utils.clip_grad_norm_(self.actor_params, MAX_GRAD_NORM).detach()
                    nn.utils.clip_grad_norm_(self.critic_params, MAX_GRAD_NORM)
                    scaler.step(self.opt)
                    scaler.update()
                else:
                    loss.backward()
                    gnorm_t += nn.utils.clip_grad_norm_(self.actor_params, MAX_GRAD_NORM).detach()
                    nn.utils.clip_grad_norm_(self.critic_params, MAX_GRAD_NORM)
                    self.opt.step()

                with torch.no_grad():
                    total_loss_t += loss
                    ent_t += ent_scalar
                n_batches += 1

            with torch.no_grad():
                self.net.log_std.copy_(
                    0.5 * (self.net.log_std + self.net.log_std[:, self._act_perm_t])
                )
                self.net.log_std.clamp_(_LOG_STD_MIN, cur_log_std_max)
            last_epoch_kl = float(epoch_kl_t.item()) / max(1, epoch_batches)
            if last_epoch_kl > TARGET_KL * 1.5:
                break

        # KL-based adaptive actor learning rate
        if last_epoch_kl > TARGET_KL * 1.35:
            self._set_actor_lr(max(6.0e-5, self.lr / 1.15))
        elif last_epoch_kl < TARGET_KL * 0.50:
            self._set_actor_lr(min(4.5e-4, self.lr * 1.08))

        # Single GPU->CPU synchronization for all scalar metrics
        inv_nb = 1.0 / max(1, n_batches)
        loss_sum, ent_sum, clip_sum, gnorm_sum = (
            torch.stack((total_loss_t, ent_t, clip_t, gnorm_t)).cpu().tolist()
        )
        mean_loss = float(loss_sum) * inv_nb
        self.updates_done += 1
        self._sync_np_weights()

        if not math.isfinite(mean_loss) or not bool(np.isfinite(self._flat_np).all()):
            self.updates_done -= 1
            self._load_from_flat_np(good_flat)
            new_lr = max(6.0e-5, self.lr * 0.5)
            self._init_optimizers()
            self._set_actor_lr(new_lr)
            self.nan_rollbacks += 1
            return {
                "loss": self.last_loss,
                "entropy": self.last_entropy,
                "std": self.policy_std,
                **self.last_metrics,
            }

        self.last_loss = mean_loss
        self.last_entropy = float(ent_sum) * inv_nb
        var_y = float(np.var(b_ret))
        expl_var = 1.0 - float(np.var(b_ret - b_val)) / var_y if var_y > 1e-8 else 0.0
        self.last_metrics = {
            "kl": round(last_epoch_kl, 4),
            "clip_frac": round(float(clip_sum) * inv_nb, 3),
            "expl_var": round(expl_var, 3),
            "grad_norm": round(float(gnorm_sum) * inv_nb, 3),
            "lr": self.lr,
            "epochs": epochs_run,
        }
        return {
            "loss": self.last_loss,
            "entropy": self.last_entropy,
            "std": self.policy_std,
            **self.last_metrics,
        }

    def save(self, path: Path, metadata: dict | None = None) -> None:
        self._flush_obs_rms()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "net": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "obs_rms": self.obs_rms.state_dict(),
                "ret_rms": self.ret_rms.state_dict(),
                "updates_done": self.updates_done,
                "lr": self.lr,
                "critic_lr": self.critic_lr,
                "metadata": metadata or {},
            },
            path,
        )

    def load(self, path: Path) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        if "opt" in ckpt:
            try:
                self.opt.load_state_dict(ckpt["opt"])
            except Exception:
                pass
        self.obs_rms.load_state_dict(ckpt["obs_rms"])
        if "ret_rms" in ckpt:
            self.ret_rms.load_state_dict(ckpt["ret_rms"])
        self._ret_acc = None
        self._rms_stage_ptr = 0
        self.updates_done = int(ckpt.get("updates_done", 0))
        self._set_actor_lr(float(ckpt.get("lr", self.base_lr)))
        self._set_critic_lr(float(ckpt.get("critic_lr", _current_critic_lr(self.updates_done))))
        self._sync_np_weights()
        return ckpt.get("metadata", {})
