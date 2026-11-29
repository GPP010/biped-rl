"""Global configuration for the 3D Humanoid Reinforcement Learning (PPO) environment."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_XML_PATH = ROOT_DIR / "assets" / "humanoid.xml"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

# ---------------------------------------------------------------------------
# MuJoCo Physics & Parallel Environment
# ---------------------------------------------------------------------------
SIM_DT = 0.005
FRAME_SKIP = 4
CONTROL_DT = SIM_DT * FRAME_SKIP   # 0.02s -> 50 Hz
FPS = 50

NUM_ENVS = 30                      # 30 parallel runners training the PPO policy
DEFAULT_GOAL_DIST = 200.0          # Single 200m obstacle track
BASE_EPISODE_STEPS = 600           # Minimum 12 seconds per episode (scales with goal)

# ---------------------------------------------------------------------------
# Visuomotor Actor-Critic Architecture & PPO Hyperparameters (from scratch)
# ---------------------------------------------------------------------------
BODY_OBS_DIM = 96                  # Proprioceptive state + head forward vector (obs[:96])
VISION_OBS_DIM = 18                # 60° vision cone: 9 proximities + 9 heights (obs[96:114])
BRAIN_VIS_DIM = 128                # Expanded visual cortex (rich 60° obstacle encoding)
BRAIN_BODY_DIM = 384               # Somatosensory cortex modulated by visual FiLM
BRAIN_TRUNK_DIM = 256              # Actor visuomotor trunk (~242.7k params)
CRITIC_HIDDEN = (512, 256)         # High-capacity decoupled critic with LayerNorm
ACTOR_HIDDEN = (BRAIN_BODY_DIM, BRAIN_TRUNK_DIM)

ROLLOUT_STEPS = 160                # 160 * 30 = 4800 steps (+4800 mirrored = 9600 samples/batch)
PPO_EPOCHS = 6
MINIBATCH_SIZE = 1600              # 3 symmetric minibatches/epoch (optimal on MPS)
GAMMA = 0.995
GAE_LAMBDA = 0.95
CLIP_EPS = 0.20
VF_CLIP = 0.25
DUAL_CLIP = 3.0
TARGET_KL = 0.03
LEARNING_RATE = 3.5e-4
CRITIC_LR = 6.0e-4
VALUE_COEF = 0.5
ENTROPY_COEF = 0.0004
SYMMETRY_COEF = 0.05
MAX_GRAD_NORM = 0.65
FRONTIER_ENVS = 10                 # 10 explorers practice advanced frontier; 20 always start at x=0m
