# biped-rl · Humanoide 3D Articulado con Aprendizaje por Refuerzo (PPO)

Simulador 3D en tiempo real (MuJoCo + PyTorch PPO + Three.js WebGL2 en ventana nativa o navegador) donde un humanoide articulado con **cabeza móvil y cono de visión frontal de 60°** aprende completamente desde cero a equilibrarse, detectar obstáculos y recorrer una pista de 200 m mediante **Aprendizaje por Refuerzo**.

## Requisitos e instalación

- Python **3.12+**
- Dependencias en [`requirements.txt`](requirements.txt): `mujoco`, `numpy`, `torch`, `pywebview`, `websockets`

### Ejecución rápida (macOS / Linux)

```bash
./run.sh
```

`run.sh` crea automáticamente `.venv/`, instala las dependencias la primera vez y lanza el simulador.

### Ejecución manual (macOS / Linux / Windows)

```bash
python -m venv .venv
# Activa .venv y ejecuta:
pip install -r requirements.txt
python main.py           # Ventana nativa (pywebview)
python main.py --browser # Navegador predeterminado
python main.py --goal 100 # Meta personalizada en metros (10..200)
```

## Arquitectura de Simulación e IA

- **Física 3D MuJoCo realista (`assets/humanoid.xml`, `humanoid_env.py`)**: 13 cuerpos rígidos (70.91 kg antropométricos con cuello/cabeza articulada de 2 DOF) y 21 grados de libertad anatómicos con gravedad terrestre estándar (`9.80665 m/s²`), arrastre aerodinámico cuadrático a nivel del mar (`ρ = 1.225 kg/m³`), cono de fricción de Coulomb elíptico (`cone="elliptic"`, `noslip_iterations="1"`), autocolisiones reales, integrador `implicitfast` a 200 Hz (`SIM_DT = 0.005s`) y actuadores PD nativos en C.
- **Pista única de 200 m con obstáculos físicos y visión 60° (`track.py`, `humanoid_env.py`)**: pista de 3.60 m de ancho y 200 m de longitud (`DEFAULT_GOAL_DIST = 200.0`) con bordes de contención y 16 obstáculos físicos en MuJoCo (escalones, podios dobles, vallas bajas/medias/altas, rampas/puentes y bloques de slalom). La cabeza orienta un **cono de visión 3D de 60° (9 haces × proximidad y altura)** con intersección analítica de bordillos y poda espacial.
- **30 Corredores Paralelos en C++ y Currículo de Frontera (`NUM_ENVS = 30`, `FRONTIER_ENVS = 10`)**:
  - 20 corredores entrenan siempre recorridos completos desde `x = 0 m` (todas las métricas de distancia media, mejor distancia y metas miden exclusivamente carreras reales desde el inicio).
  - 10 exploradores practican mediante *Frontier State-Replay* desde estados erguidos alcanzados en la frontera de la pista (`10 m → 190 m`), multiplicando las repeticiones sobre obstáculos avanzados. Al activar `Solo Evaluar`, los 30 corredores se reinician en `x = 0 m`.
- **Actor-Crítico Desacoplado PPO Dual-Clip (`ppo.py`, ~434.7k parámetros)**:
  - **Actor (`~242.7k` params)**: codifica estado propioceptivo/cabeza (`96→384`) y visión frontal de 60° (`18→128`), los fusiona mediante modulación cruzada **FiLM** y tronco motor (`256→21` DOF) con simetría especular bilateral exacta (`log_prob` y `RunningMeanStd` simétricos).
  - **Crítico desacoplado (`~192.0k` params)**: MLP `114→512→256→1` con `LayerNorm` y tasa de aprendizaje independiente (`CRITIC_LR = 6.0e-4`) para evitar que regresiones de valor interfieran con la política motora.
  - **Estabilidad y optimización ARM / x86**: selección automática `CUDA (TF32 + BF16) → MPS (BF16 en Actor, FP32 en Crítico) → CPU`, inferencia NumPy prealocada de cero asignaciones con control de hilos BLAS/OpenMP (`OMP/OPENBLAS/MKL=1`), `AdamW` fusionado, normalización selectiva de observaciones, planificador coseno de `log_std`/entropía, guarda contra `NaN` con rollback en CPU y autoguardado (`humanoid_ppo_auto.pt` / `humanoid_ppo_best.pt`).
- **Visor 3D y Telemetría (`web/`)**:
  - 4 cámaras 3D (`3/4 Runner`, `Lateral`, `Estadio`, `Cenital`), meta configurable (`10m`–`200m`), visualización conjunta o solo líder, velocidades `1x`–`TURBO`, modo `Solo Evaluar` y guardado/carga manual (`checkpoints/humanoid_ppo.pt`).
  - Gráfica en tiempo real de recompensa y distancia, inspección de activaciones de la red neuronal y cartel **COMPLETADO** con tiempo y velocidad media al cruzar la meta.
