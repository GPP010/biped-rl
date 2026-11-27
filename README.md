# biped-rl · 3D Articulated Humanoid with Reinforcement Learning (PPO)

Real-time 3D simulator (MuJoCo + PyTorch PPO + Three.js WebGL2 in a native window or browser) where an articulated humanoid with a **movable head and a 60° frontal vision cone** learns completely from scratch to balance, detect obstacles, and run a 200 m track via **Reinforcement Learning**.

## Requirements & Installation

- Python **3.12+**
- Dependencies in [`requirements.txt`](requirements.txt): `mujoco`, `numpy`, `torch`, `pywebview`, `websockets`

### Quick Start (macOS / Linux)

```bash
./run.sh
```

`run.sh` automatically creates `.venv/`, installs dependencies on first run, and launches the simulator.

### Manual Run (macOS / Linux / Windows)

```bash
python -m venv .venv
# Activate .venv and run:
pip install -r requirements.txt
python main.py            # Native window (pywebview)
python main.py --browser  # Default web browser
python main.py --goal 100 # Custom goal distance in meters (10..200)
```

## Simulation & AI Architecture

- **Realistic 3D MuJoCo Physics (`assets/humanoid.xml`, `humanoid_env.py`)**: 13 rigid bodies (70.91 kg anthropometric model with a 2-DOF articulated neck/head) and 21 anatomical degrees of freedom under standard Earth gravity (`9.80665 m/s²`), quadratic sea-level aerodynamic drag (`ρ = 1.225 kg/m³`), elliptic Coulomb friction cone (`cone="elliptic"`, `noslip_iterations="1"`), real self-collisions, `implicitfast` integrator at 200 Hz (`SIM_DT = 0.005s`), and native C PD actuators.
- **200 m Obstacle Track & 60° Vision (`track.py`, `humanoid_env.py`)**: 3.60 m wide, 200 m long track (`DEFAULT_GOAL_DIST = 200.0`) with side containment curbs and 16 physical MuJoCo obstacles (steps, double podiums, low/medium/high hurdles, ramps/bridges, and slalom blocks). The head steers a **60° 3D vision cone (9 rays × proximity and height)** with analytical curb intersection and spatial pruning.
- **30 Parallel C++ Runners & Frontier Curriculum (`NUM_ENVS = 30`, `FRONTIER_ENVS = 10`)**:
  - 20 runners always train full episodes starting from `x = 0 m` (all mean distance, best distance, and goal metrics strictly reflect real full-track runs).
  - 10 explorers train via *Frontier State-Replay* from upright running states reached along the track frontier (`10 m → 190 m`), multiplying repetitions on advanced obstacles. Enabling `Eval Only` resets all 30 runners to `x = 0 m`.
- **Decoupled Dual-Clip PPO Actor-Critic (`ppo.py`, ~434.7k parameters)**:
  - **Actor (~242.7k params)**: encodes proprioceptive/head state (`96→384`) and 60° frontal vision (`18→128`), fuses them via **FiLM** cross-modulation, and outputs 21-DOF motor actions (`256→21`) with exact bilateral mirror symmetry (`log_prob` and symmetric `RunningMeanStd`).
  - **Decoupled Critic (~192.0k params)**: `114→512→256→1` MLP with `LayerNorm` and an independent learning rate (`CRITIC_LR = 6.0e-4`) so value regression updates never interfere with motor representations.
  - **Stability & ARM / x86 Optimization**: automatic `CUDA (TF32 + BF16) → MPS (BF16 Actor, FP32 Critic) → CPU` selection, zero-allocation preallocated NumPy inference with BLAS/OpenMP thread control (`OMP/OPENBLAS/MKL=1`), fused `AdamW`, selective observation normalization, cosine `log_std`/entropy annealing, CPU-backed `NaN` rollback guard, and autosaving (`humanoid_ppo_auto.pt` / `humanoid_ppo_best.pt`).
- **3D Viewer & Telemetry (`web/`)**:
  - 4 3D cameras (`Chase`, `Side`, `Stadium`, `Top`), configurable goal (`10m`–`200m`), all-runners or leader-only view, `1x`–`TURBO` speeds, `Eval Only` mode, and manual save/load (`checkpoints/humanoid_ppo.pt`).
  - Real-time reward and distance chart, neural network activation inspector, and **COMPLETED** banner with finish time and average speed upon crossing the finish line.

## License

MIT — see [`LICENSE`](LICENSE).
