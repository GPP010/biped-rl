"""Local HTTP + WebSocket server for the 3D Humanoid PPO Simulator."""

from __future__ import annotations

import asyncio
import http.server
import json
import queue
import socketserver
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import websockets
from websockets.asyncio.server import ServerConnection, serve

from config import (
    ACTOR_HIDDEN,
    CHECKPOINTS_DIR,
    CONTROL_DT,
    DEFAULT_GOAL_DIST,
    FPS,
    NUM_ENVS,
    ROLLOUT_STEPS,
)
from humanoid_env import BODY_NAMES, JOINT_NAMES, VectorHumanoidEnv
from ppo import PPOAgent
from track import (
    TRACK_END_X,
    TRACK_HALF_WIDTH,
    TRACK_LENGTH,
    TRACK_START_X,
    serialize_obstacles_for_web,
    vision_cone_60_batch,
)

WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class TrainingStats:
    update: int
    total_steps: int
    mean_reward: float
    mean_dist: float
    best_dist: float
    goals: int
    std: float
    kl: float = 0.0
    clip_frac: float = 0.0
    expl_var: float = 0.0
    lr: float = 0.0


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serves static files from web/ and /config.json without console noise."""

    ws_port: int = 0

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/config.json":
            payload = json.dumps(
                {
                    "ws_port": self.ws_port,
                    "num_envs": NUM_ENVS,
                    "goal_dist": DEFAULT_GOAL_DIST,
                    "track_length": TRACK_LENGTH,
                    "track_half_width": TRACK_HALF_WIDTH,
                    "track_start_x": TRACK_START_X,
                    "track_end_x": TRACK_END_X,
                    "obstacles": serialize_obstacles_for_web(),
                    "body_names": list(BODY_NAMES),
                    "joint_names": list(JOINT_NAMES),
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _ReusableHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class RLSimServer:
    """Trains a PPO agent from scratch in MuJoCo on a dedicated thread and streams 3D poses at 50 Hz."""

    def __init__(self, goal_dist: float = DEFAULT_GOAL_DIST) -> None:
        self.goal_dist = float(goal_dist)
        self.venv = VectorHumanoidEnv(num_envs=NUM_ENVS, goal_dist=self.goal_dist)
        self.agent = PPOAgent(self.venv.obs_dim, self.venv.act_dim)
        self.obs = self.venv.reset()

        self.paused = False
        self.speed_mult = 1
        self.eval_mode = False
        self.focus_runner: int | None = None  # None = auto-follow the leader

        self.total_steps = 0
        self.episodes_done = 0
        self.best_dist = 0.0
        self.best_speed = 0.0
        self.goals_count = 0
        self.best_goal_time: float | None = None
        self.goal_event_seq = 0
        self.last_goal_runner = 0
        self.last_goal_time = 0.0
        self.last_goal_speed = 0.0
        self.real_speed_x = 1.0

        self._best_mean_rew = float("-inf")
        self.history: list[TrainingStats] = []
        self._ep_rewards: list[float] = []
        self._ep_dists: list[float] = []

        self._buf_ptr = 0
        self._obs_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS, self.venv.obs_dim), dtype=np.float32)
        self._act_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS, self.venv.act_dim), dtype=np.float32)
        self._logp_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=np.float32)
        self._rew_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=np.float32)
        self._done_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=bool)
        self._timeout_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=bool)
        self._val_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=np.float32)
        self._term_val_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=np.float32)
        self._last_acts = self._make_empty_acts()

        self._cmd_queue: queue.Queue[dict] = queue.Queue()
        self._out_events: queue.Queue[dict] = queue.Queue()
        self._clients: set[ServerConnection] = set()
        self._client_hist_len: dict[ServerConnection, int] = {}
        self._stop_event = threading.Event()

        self._snap_lock = threading.Lock()
        self._snap_seq = 0
        self._latest_snap_base: dict[str, Any] = {}
        self._latest_history: list[dict[str, Any]] = []
        self._publish_snapshot(history_changed=True)

        self.http_port = 0
        self.ws_port = 0
        self._http_server: _ReusableHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_thread: threading.Thread | None = None
        self._sim_thread: threading.Thread | None = None

    def _make_empty_acts(self) -> list[np.ndarray]:
        ah1, ah2 = ACTOR_HIDDEN
        return [
            np.zeros((NUM_ENVS, self.venv.obs_dim), dtype=np.float32),
            np.zeros((NUM_ENVS, ah1), dtype=np.float32),
            np.zeros((NUM_ENVS, ah2), dtype=np.float32),
            np.zeros((NUM_ENVS, self.venv.act_dim), dtype=np.float32),
        ]

    def start(self) -> str:
        self._sim_thread = threading.Thread(
            target=self._run_sim_thread, daemon=True, name="rl-sim"
        )
        self._sim_thread.start()

        ws_ready = threading.Event()
        self._ws_thread = threading.Thread(
            target=self._run_ws_thread, args=(ws_ready,), daemon=True, name="rl-ws"
        )
        self._ws_thread.start()
        ws_ready.wait(timeout=5.0)

        class BoundHandler(_QuietHandler):
            ws_port = self.ws_port

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        self._http_server = _ReusableHTTPServer(("127.0.0.1", 0), BoundHandler)
        self.http_port = int(self._http_server.server_address[1])
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever, daemon=True, name="rl-http"
        )
        self._http_thread.start()
        return f"http://127.0.0.1:{self.http_port}/"

    def stop(self) -> None:
        self._stop_event.set()
        if self._sim_thread is not None and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=1.5)
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
        if self._ws_thread is not None and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=1.5)
        self.venv.close()

    def _run_ws_thread(self, ready_evt: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_main(ready_evt))
        except RuntimeError:
            pass
        finally:
            pending = asyncio.all_tasks(loop)
            for t in pending:
                t.cancel()
            try:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()

    async def _ws_main(self, ready_evt: threading.Event) -> None:
        async with serve(self._handle_client, "127.0.0.1", 0) as server:
            sock = server.sockets[0]
            self.ws_port = int(sock.getsockname()[1])
            ready_evt.set()
            await self._ws_broadcast_loop()

    async def _handle_client(self, ws: ServerConnection) -> None:
        self._clients.add(ws)
        self._client_hist_len[ws] = -1
        try:
            await self._send_init(ws)
            async for raw in ws:
                try:
                    cmd = json.loads(raw)
                    if isinstance(cmd, dict):
                        self._cmd_queue.put(cmd)
                except json.JSONDecodeError:
                    continue
        except websockets.ConnectionClosed:
            pass
        finally:
            self._clients.discard(ws)
            self._client_hist_len.pop(ws, None)

    def _checkpoint_path(self) -> Path:
        return CHECKPOINTS_DIR / "humanoid_ppo.pt"

    async def _send_init(self, ws: ServerConnection) -> None:
        with self._snap_lock:
            base = self._latest_snap_base
            hist = self._latest_history
            init_msg = {
                "type": "init",
                "goal_dist": self.goal_dist,
                "num_envs": NUM_ENVS,
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "eval_mode": self.eval_mode,
                "has_saved": self._checkpoint_path().exists(),
            }
        await ws.send(json.dumps(init_msg))
        snap = {**base, "history": hist}
        await ws.send(json.dumps(snap))
        self._client_hist_len[ws] = len(hist)

    async def _broadcast_json_txt(self, txt: str) -> None:
        if not self._clients:
            return
        dead: list[ServerConnection] = []
        for ws in list(self._clients):
            try:
                await ws.send(txt)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)
            self._client_hist_len.pop(ws, None)

    def _reset_from_zero(self) -> None:
        self.agent.reset_weights()
        self.venv.set_frontier_replay(not self.eval_mode, clear=True)
        self.obs = self.venv.reset()
        self._buf_ptr = 0
        self._timeout_buf.fill(False)
        self._term_val_buf.fill(0.0)
        self.total_steps = 0
        self.episodes_done = 0
        self.best_dist = 0.0
        self.best_speed = 0.0
        self.goals_count = 0
        self.best_goal_time = None
        self.goal_event_seq = 0
        self.last_goal_runner = 0
        self.last_goal_time = 0.0
        self.last_goal_speed = 0.0
        self.real_speed_x = 0.0
        self.history.clear()
        self._ep_rewards.clear()
        self._ep_dists.clear()
        self._best_mean_rew = float("-inf")
        self._last_acts = self._make_empty_acts()
        self.focus_runner = None

    def _step_rl_once(self, capture_acts: bool = True) -> bool:
        """Execute one RL simulation step (30 envs) and run a PPO update when the batch fills."""
        act, logp, val, acts_list, norm_obs = self.agent.act(
            self.obs,
            update_rms=not self.eval_mode,
            deterministic=self.eval_mode,
            return_acts=capture_acts,
            return_value=capture_acts,
        )
        if acts_list is not None:
            self._last_acts = acts_list
        (
            next_obs,
            rew,
            done,
            cur_x,
            vx,
            upright,
            fell,
            goal_reached,
            timed_out,
            elapsed_arr,
            ep_rew_arr,
            term_obs,
        ) = self.venv.step_batch(act)

        full_run = self.venv._ep_full_run_snap
        if full_run.any():
            self.best_dist = max(self.best_dist, float(cur_x[full_run].max()))
            up_mask = (upright > 0.5) & full_run
            if up_mask.any():
                self.best_speed = max(self.best_speed, float(vx[up_mask].max()))

        term_indices: list[int] = []
        term_obs_list: list[np.ndarray] = []

        if done.any():
            for idx_np in np.flatnonzero(done):
                idx = int(idx_np)
                if full_run[idx]:
                    self.episodes_done += 1
                    self._ep_rewards.append(float(ep_rew_arr[idx]))
                    self._ep_dists.append(float(cur_x[idx]))
                    if len(self._ep_rewards) > 96:
                        self._ep_rewards.pop(0)
                        self._ep_dists.pop(0)

                    if goal_reached[idx]:
                        self.goals_count += 1
                        el_s = float(elapsed_arr[idx])
                        t_s = round(el_s, 2)
                        spd = round(self.goal_dist / max(0.2, el_s), 2)
                        if self.best_goal_time is None or t_s < self.best_goal_time:
                            self.best_goal_time = t_s
                        self.goal_event_seq += 1
                        self.last_goal_runner = idx
                        self.last_goal_time = t_s
                        self.last_goal_speed = spd

                if idx in term_obs:
                    term_indices.append(idx)
                    term_obs_list.append(term_obs[idx])

        self.total_steps += NUM_ENVS
        self.obs = next_obs

        if self.eval_mode:
            return False

        t = self._buf_ptr
        self._obs_buf[t] = norm_obs
        self._act_buf[t] = act
        self._logp_buf[t] = logp
        self._rew_buf[t] = rew
        self._done_buf[t] = done

        if term_indices:
            t_vals = self.agent.predict_value(np.stack(term_obs_list, axis=0))
            for k, env_idx in enumerate(term_indices):
                self._timeout_buf[t, env_idx] = True
                self._term_val_buf[t, env_idx] = t_vals[k]

        self._buf_ptr += 1
        if self._buf_ptr >= ROLLOUT_STEPS:
            next_val = self.agent.predict_value(next_obs)
            stats = self.agent.update(
                self._obs_buf,
                self._act_buf,
                self._logp_buf,
                self._rew_buf,
                self._done_buf,
                None,
                next_val,
                self._timeout_buf,
                self._term_val_buf,
            )
            self._buf_ptr = 0
            self._timeout_buf.fill(False)
            self._term_val_buf.fill(0.0)
            mean_rew = float(np.mean(self._ep_rewards[-48:])) if self._ep_rewards else 0.0
            mean_dist = float(np.mean(self._ep_dists[-48:])) if self._ep_dists else 0.0
            self.history.append(
                TrainingStats(
                    update=self.agent.updates_done,
                    total_steps=self.total_steps,
                    mean_reward=round(mean_rew, 1),
                    mean_dist=round(mean_dist, 2),
                    best_dist=round(self.best_dist, 2),
                    goals=self.goals_count,
                    std=round(stats["std"], 3),
                    kl=float(stats.get("kl", 0.0)),
                    clip_frac=float(stats.get("clip_frac", 0.0)),
                    expl_var=float(stats.get("expl_var", 0.0)),
                    lr=float(stats.get("lr", 0.0)),
                )
            )
            self._autosave(mean_rew)
            return True
        return False

    def _ckpt_meta(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "best_dist": round(self.best_dist, 2),
            "goals_count": self.goals_count,
        }

    def _autosave(self, mean_rew: float) -> None:
        """Periodic checkpoint autosave and best-model tracking (rolling episode reward mean)."""
        try:
            n = self.agent.updates_done
            if n % 50 == 0:
                self.agent.save(CHECKPOINTS_DIR / "humanoid_ppo_auto.pt", self._ckpt_meta())
            if len(self._ep_rewards) >= 48 and n % 10 == 0 and mean_rew > self._best_mean_rew:
                self._best_mean_rew = mean_rew
                self.agent.save(CHECKPOINTS_DIR / "humanoid_ppo_best.pt", self._ckpt_meta())
        except OSError:
            pass

    def _build_snapshot(self, include_history: bool = False) -> dict[str, Any]:
        self.venv.sync_render_state()
        xs = np.array([float(e.data.xpos[e.pelvis_id, 0]) for e in self.venv.envs])
        full_idx = np.flatnonzero(self.venv._is_full_run)
        if full_idx.size > 0:
            leader_idx = int(full_idx[np.argmax(xs[full_idx])])
        else:
            leader_idx = int(np.argmax(xs))
        target_idx = (
            self.focus_runner
            if self.focus_runner is not None and 0 <= self.focus_runner < NUM_ENVS
            else leader_idx
        )

        runners = []
        for idx, env in enumerate(self.venv.envs):
            pelvis_pos = env.data.xpos[env.pelvis_id]
            torso_mat = env.data.xmat[env.torso_id].reshape(3, 3)
            vx = float(env.data.qvel[0])
            runners.append(
                {
                    "id": idx,
                    "x": round(float(pelvis_pos[0]), 3),
                    "y": round(float(pelvis_pos[1]), 3),
                    "z": round(float(pelvis_pos[2]), 3),
                    "vx": round(vx, 2),
                    "upright": round(float(torso_mat[2, 2]), 2),
                    "elapsed_s": round(float(self.venv._step_count[idx]) * CONTROL_DT, 2),
                    "poses": env.get_bodies_pose(),
                }
            )

        obs0 = self._last_acts[0][target_idx]
        h1 = self._last_acts[1][target_idx]
        h2 = self._last_acts[2][target_idx]
        out = self._last_acts[3][target_idx]
        val_est = (
            float(self.agent.last_values[target_idx])
            if len(self.agent.last_values) > target_idx
            else self.agent.last_value
        )
        in_summary = [
            round(float(np.clip(obs0[0], -1, 1)), 2),
            round(float(obs0[3]), 2),
            round(float(obs0[10] * 0.5), 2),
            round(float(np.mean(obs0[16:19])), 2),
            round(float(np.mean(obs0[19:24])), 2),
            round(float(np.mean(obs0[24:29])), 2),
            round(float(np.mean(obs0[29:32])), 2),
            round(float(np.mean(obs0[32:35])), 2),
            round(float(obs0[58]), 2),
            round(float(obs0[59]), 2),
            round(float(np.max(obs0[96:105])), 2),
        ]
        h1_sample = [round(float(v), 2) for v in h1[:14]]
        h2_sample = [round(float(v), 2) for v in h2[:10]]
        out_sample = [round(float(v), 2) for v in out]

        f_eye = (
            self.venv._head_pos[target_idx : target_idx + 1]
            + 0.135 * self.venv._head_up[target_idx : target_idx + 1]
            + 0.085 * self.venv._head_fwd[target_idx : target_idx + 1]
        )
        f_hx = self.venv._head_fwd[target_idx : target_idx + 1]
        _, _, vis_pts, vis_hits = vision_cone_60_batch(f_eye, f_hx, return_points=True)

        payload: dict[str, Any] = {
            "type": "state",
            "goal_dist": self.goal_dist,
            "total_steps": self.total_steps,
            "updates_done": self.agent.updates_done,
            "episodes_done": self.episodes_done,
            "best_dist": round(self.best_dist, 2),
            "best_speed": round(self.best_speed, 2),
            "goals_count": self.goals_count,
            "best_goal_time": self.best_goal_time,
            "goal_event_seq": self.goal_event_seq,
            "last_goal_runner": self.last_goal_runner,
            "last_goal_time": self.last_goal_time,
            "last_goal_speed": self.last_goal_speed,
            "leader_idx": leader_idx,
            "focus_idx": target_idx,
            "is_manual_focus": self.focus_runner is not None,
            "rollout_pct": round((self._buf_ptr / ROLLOUT_STEPS) * 100.0, 1),
            "real_speed_x": round(self.real_speed_x, 1),
            "policy_std": round(self.agent.policy_std, 3),
            "value_est": round(val_est, 1),
            "runners": runners,
            "vision": {
                "eye": np.round(f_eye[0], 3).tolist(),
                "pts": np.round(vis_pts[0], 3).tolist(),
                "hits": vis_hits[0].tolist(),
            },
            "nn": {
                "in": in_summary,
                "h1": h1_sample,
                "h2": h2_sample,
                "out": out_sample,
            },
        }
        if include_history:
            payload["history"] = [asdict(h) for h in self.history]
        return payload

    def _publish_snapshot(self, history_changed: bool = False) -> None:
        base = self._build_snapshot(include_history=False)
        hist_copy = [asdict(h) for h in self.history] if history_changed else None
        with self._snap_lock:
            self._latest_snap_base = base
            if hist_copy is not None:
                self._latest_history = hist_copy
            self._snap_seq += 1

    def _queue_ui_sync(self) -> None:
        self._out_events.put(
            {
                "type": "ui_sync",
                "goal_dist": self.goal_dist,
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "eval_mode": self.eval_mode,
                "has_saved": self._checkpoint_path().exists(),
            }
        )

    def _queue_toast(self, message: str, tone: str = "info") -> None:
        self._out_events.put({"type": "toast", "message": message, "tone": tone})

    def _process_commands(self) -> bool:
        changed = False
        hist_changed = False
        while not self._cmd_queue.empty():
            cmd = self._cmd_queue.get_nowait()
            act = cmd.get("action")

            if act == "toggle_pause":
                self.paused = not self.paused
                if self.paused:
                    self.real_speed_x = 0.0
                self._queue_ui_sync()
                changed = True
            elif act == "set_speed":
                self.speed_mult = max(1, min(100, int(cmd.get("value", 1))))
                self._queue_ui_sync()
                changed = True
            elif act == "toggle_eval":
                self.eval_mode = not self.eval_mode
                self.venv.set_frontier_replay(not self.eval_mode)
                self.obs = self.venv.reset()
                # Discard partial batch: eval transitions would break GAE continuity
                self._buf_ptr = 0
                self._timeout_buf.fill(False)
                self._term_val_buf.fill(0.0)
                self._queue_ui_sync()
                msg = "Eval Only mode (deterministic)" if self.eval_mode else "PPO Training mode active"
                self._queue_toast(msg, "info")
                changed = True
            elif act == "set_focus":
                idx = cmd.get("runner_idx")
                self.focus_runner = int(idx) if idx is not None else None
                changed = True
            elif act == "set_goal_dist":
                dist = float(np.clip(float(cmd.get("value", DEFAULT_GOAL_DIST)), 10.0, TRACK_LENGTH))
                self.goal_dist = dist
                self.venv.set_goal_dist(dist)
                self.venv.set_frontier_replay(not self.eval_mode, clear=True)
                self.obs = self.venv.reset()
                self._buf_ptr = 0
                self._timeout_buf.fill(False)
                self._term_val_buf.fill(0.0)
                self.episodes_done = 0
                self.best_dist = 0.0
                self.best_speed = 0.0
                self.best_goal_time = None
                self.goals_count = 0
                self.goal_event_seq = 0
                self.history.clear()
                self._ep_rewards.clear()
                self._ep_dists.clear()
                self._last_acts = self._make_empty_acts()
                self._queue_ui_sync()
                self._queue_toast(f"Goal set to {int(dist)} meters", "info")
                changed = True
                hist_changed = True
            elif act == "reset_rl":
                self._reset_from_zero()
                self._queue_ui_sync()
                self._queue_toast("Reset from scratch (random weights)", "info")
                changed = True
                hist_changed = True
            elif act == "save_model":
                path = self._checkpoint_path()
                self.agent.save(
                    path,
                    metadata=self._ckpt_meta(),
                )
                self._queue_ui_sync()
                self._queue_toast("PPO policy saved", "success")
            elif act == "load_model":
                path = self._checkpoint_path()
                if path.exists():
                    meta = self.agent.load(path)
                    self.venv.set_frontier_replay(not self.eval_mode, clear=True)
                    self.obs = self.venv.reset()
                    self._buf_ptr = 0
                    self._timeout_buf.fill(False)
                    self._term_val_buf.fill(0.0)
                    self.total_steps = int(meta.get("total_steps", self.total_steps))
                    self.best_dist = float(meta.get("best_dist", 0.0))
                    self.goals_count = int(meta.get("goals_count", 0))
                    self._queue_ui_sync()
                    self._queue_toast(
                        f"Model loaded ({self.total_steps:,} steps)", "success"
                    )
                    changed = True
                else:
                    self._queue_toast("No saved model found yet", "warn")

        if changed:
            self._publish_snapshot(history_changed=hist_changed)
        return changed

    def _run_sim_thread(self) -> None:
        """Dedicated MuJoCo + PPO physics thread decoupled from WebSocket streaming."""
        pub_dt = 1.0 / FPS
        last_pub = time.perf_counter()
        speed_t0 = last_pub
        speed_steps = 0
        next_step_due = last_pub
        last_speed_mult = self.speed_mult

        while not self._stop_event.is_set():
            self._process_commands()

            if self.paused:
                next_step_due = time.perf_counter()
                speed_t0 = next_step_due
                speed_steps = 0
                time.sleep(0.012)
                continue

            now = time.perf_counter()
            if self.speed_mult != last_speed_mult:
                last_speed_mult = self.speed_mult
                next_step_due = now

            is_turbo = self.speed_mult >= 40
            cur_pub_dt = (1.0 / 24.0) if is_turbo else pub_dt
            hist_changed = False

            if is_turbo:
                # TURBO mode: continuous simulation bursts until the next visual frame
                for b_idx in range(256):
                    is_last_in_burst = b_idx == 255 or (now - last_pub >= cur_pub_dt * 0.90)
                    if self._step_rl_once(capture_acts=is_last_in_burst):
                        hist_changed = True
                    speed_steps += 1
                    now = time.perf_counter()
                    if hist_changed or not self._cmd_queue.empty() or self._stop_event.is_set() or (now - last_pub >= cur_pub_dt):
                        break
            else:
                step_dt = CONTROL_DT / max(1, self.speed_mult)
                if now < next_step_due:
                    time.sleep(min(0.01, next_step_due - now))
                    continue
                # Allow catching up to 220ms after a PPO update without stalling the queue
                if now - next_step_due > 0.22:
                    next_step_due = now
                while next_step_due <= now and not self._stop_event.is_set():
                    if self._step_rl_once(capture_acts=(now - last_pub >= cur_pub_dt * 0.85) or (next_step_due + step_dt > now)):
                        hist_changed = True
                    speed_steps += 1
                    next_step_due += step_dt
                    if not self._cmd_queue.empty():
                        break
                    now = time.perf_counter()
                    if hist_changed or (now - last_pub >= cur_pub_dt):
                        break

            if now - speed_t0 >= 0.75:
                inst_x = speed_steps / max(1e-4, (now - speed_t0) * FPS)
                self.real_speed_x = inst_x if self.real_speed_x <= 0.1 else (0.55 * self.real_speed_x + 0.45 * inst_x)
                speed_t0 = now
                speed_steps = 0

            if hist_changed or (now - last_pub >= cur_pub_dt):
                if self._clients:
                    self._publish_snapshot(history_changed=hist_changed)
                elif hist_changed:
                    with self._snap_lock:
                        self._latest_history = [asdict(h) for h in self.history]
                last_pub = now

    def run_headless(self, max_updates: int | None = None) -> None:
        """Train at maximum speed without the 3D viewer or WebSocket server, logging to console."""
        t0 = time.perf_counter()
        last_t = t0
        last_steps = self.total_steps
        print(
            f"Sim-World 3D · Headless Training | device={self.agent.device} "
            f"| amp={self.agent._amp_dtype if self.agent._use_amp else 'fp32'} "
            f"| envs={NUM_ENVS} | goal={self.goal_dist:.0f}m"
        )
        try:
            while max_updates is None or self.agent.updates_done < max_updates:
                if self._step_rl_once(capture_acts=False):
                    now = time.perf_counter()
                    dt = max(1e-6, now - last_t)
                    sps = (self.total_steps - last_steps) / dt
                    last_t = now
                    last_steps = self.total_steps
                    st = self.history[-1]
                    print(
                        f"PPO #{st.update:04d} | {self.total_steps:>9,} steps ({sps:>7,.0f} steps/s) "
                        f"| mean_dist={st.mean_dist:5.1f}m | best={st.best_dist:5.1f}m "
                        f"| goals={st.goals} | kl={st.kl:.4f} | ev={st.expl_var:.3f} "
                        f"| std={st.std:.3f} | lr={st.lr:.1e}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            pass
        finally:
            total_dt = max(1e-6, time.perf_counter() - t0)
            print(
                f"Stopped after {self.agent.updates_done} updates "
                f"({self.total_steps:,} steps in {total_dt:.1f}s, {self.total_steps / total_dt:,.0f} steps/s)."
            )
            self.venv.close()

    async def _ws_broadcast_loop(self) -> None:
        dt = 1.0 / FPS
        last_sent_seq = -1

        while not self._stop_event.is_set():
            t0 = time.perf_counter()

            while not self._out_events.empty():
                evt = self._out_events.get_nowait()
                await self._broadcast_json_txt(json.dumps(evt))

            if self._clients:
                with self._snap_lock:
                    seq = self._snap_seq
                    base = self._latest_snap_base
                    hist = self._latest_history

                hist_len = len(hist)
                need_any = seq != last_sent_seq or any(
                    self._client_hist_len.get(ws, -1) != hist_len for ws in list(self._clients)
                )
                if need_any and base:
                    txt_no_hist: str | None = None
                    txt_with_hist: str | None = None
                    for ws in list(self._clients):
                        need_hist = self._client_hist_len.get(ws, -1) != hist_len
                        if need_hist:
                            if txt_with_hist is None:
                                txt_with_hist = json.dumps({**base, "history": hist})
                            txt = txt_with_hist
                        else:
                            if txt_no_hist is None:
                                txt_no_hist = json.dumps(base)
                            txt = txt_no_hist
                        try:
                            await ws.send(txt)
                            self._client_hist_len[ws] = hist_len
                        except Exception:
                            self._clients.discard(ws)
                            self._client_hist_len.pop(ws, None)
                    last_sent_seq = seq

            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.002, dt - elapsed))
