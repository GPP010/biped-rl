"""Configuración global del entorno 3D de Humanoide con Aprendizaje por Refuerzo (PPO)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_XML_PATH = ROOT_DIR / "assets" / "humanoid.xml"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

# ---------------------------------------------------------------------------
# Física MuJoCo y entorno paralelo
# ---------------------------------------------------------------------------
SIM_DT = 0.005
FRAME_SKIP = 4
CONTROL_DT = SIM_DT * FRAME_SKIP   # 0.02s -> 50 Hz
FPS = 50

NUM_ENVS = 30                      # 30 corredores paralelos entrenando la política PPO
DEFAULT_GOAL_DIST = 200.0          # Pista única de 200 metros con obstáculos
BASE_EPISODE_STEPS = 600           # Mínimo 12 segundos por episodio (escala con la meta)

# ---------------------------------------------------------------------------
# Arquitectura de Cerebro Único Visuomotor e Hiperparámetros PPO (desde cero)
# ---------------------------------------------------------------------------
BODY_OBS_DIM = 96                  # Estado propioceptivo + vector frontal de la cabeza (obs[:96])
VISION_OBS_DIM = 18                # Cono visual 60°: 9 proximidades + 9 alturas (obs[96:114])
BRAIN_VIS_DIM = 128                # Corteza visual ampliada (codificación rica de obstáculos 60°)
BRAIN_BODY_DIM = 384               # Corteza somatosensorial ampliada modulada por FiLM visual
BRAIN_TRUNK_DIM = 256              # Tronco visuomotor del actor (242.9k params)
CRITIC_HIDDEN = (512, 256)         # Crítico desacoplado de alta capacidad con LayerNorm
ACTOR_HIDDEN = (BRAIN_BODY_DIM, BRAIN_TRUNK_DIM)

ROLLOUT_STEPS = 160                # 160 * 30 = 4800 pasos (+4800 simétricos = 9600 muestras/lote)
PPO_EPOCHS = 6
MINIBATCH_SIZE = 1600              # 3 minilotes simétricos/época (óptimo en MPS)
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
FRONTIER_ENVS = 10                 # 10 corredores practican frontera avanzada; 20 siempre desde x=0m
