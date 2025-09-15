# -*- coding: utf-8 -*-
"""
treino.py — treino offline:
  1) Imitação do Wavefront **LOCAL** (SLAM por exploração) — sem mapa global
  2) Policy-Gradient (PG) puro
  3) Dyna-Q
"""

import os, sys, time, random
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
from collections import deque

# --- caminhos ----------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

NN_PATH    = os.path.join(MODELS_DIR, "policy_nn_pure_pg.npz")
DQ_PATH    = os.path.join(MODELS_DIR, "dyna_q_tabular_stack.npz")

# --- imports do projeto -------------------------------------------------------
from include.labirinto import Labirinto
from include.robo import Robo, A_FRENTE, A_ESQ, A_DIR, A_TRAS

# --- distribuição de mazes ----------------------------------------------------
N_SAMPLES               = 24
SIZES                   = [(10,10),(12,12),(15,15),(20,20),(25,25),(30,30),(40,40),(50,50)]
ALGORITHMS              = ["prim","kruskal","growingtree"]

# --- NN (policy-gradient REINFORCE) ------------------------------------------
PG_EPISODES_PER_MAZE    = 120
PG_MAX_STEPS            = 1200
PG_GAMMA                = 0.99
PG_LR                   = 0.008
PG_BATCH_ROLLOUTS       = 12
PG_ENTROPY_BONUS        = 0.01
PG_FRAME_STACK          = 4

# --- Dyna-Q -------------------------------------------------------------------
DQ_EPISODES_PER_MAZE    = 160
DQ_MAX_STEPS            = 1200
DQ_PLANNING_STEPS       = 100
DQ_GAMMA                = 0.99
DQ_ALPHA                = 0.40
DQ_EPS_START            = 0.45
DQ_EPS_MIN              = 0.05
DQ_EPS_DECAY            = 0.995

# --- Ruído compartilhado ------------------------------------------------------
P_SENSOR_FLIP           = 0.16
P_SLIP_STAY             = 0.10
P_SLIP_TURN             = 0.08

# --- ODOMETRIA (mapa egocêntrico) --------------------------------------------
ODO_P_SKIP              = 0.12
ODO_P_OVERSHOOT         = 0.06
ODO_P_TURNERR           = 0.05
USE_VISIT_FEATS         = True

# --- Logging / checkpoints ----------------------------------------------------
LOG_EVERY_EP            = 10
SAVE_EVERY_EP           = 200
SUCCESS_WINDOW          = 80
SUCCESS_TARGET          = 95

# ====== utilitários de Q-table ===============================================
def save_q_table(qdict, path=DQ_PATH):
    if not qdict:
        return
    keys = np.array(list(qdict.keys()), dtype=object)
    vals = np.array([qdict[k] for k in keys], dtype=np.float32)
    np.savez_compressed(path, keys=keys, vals=vals)

def load_q_table(path=DQ_PATH):
    if not os.path.exists(path):
        print(f"[Dyna-Q] Q-table não encontrada em {path}")
        return {}
    d = np.load(path, allow_pickle=True)
    keys, vals = d["keys"], d["vals"]
    q = {tuple(k): float(v) for k, v in zip(keys, vals)}
    print(f"[Dyna-Q] Q-table carregada: {len(q)} pares (s,a)")
    return q

# ====== mazes =================================================================
def sample_mazes(n=N_SAMPLES):
    print("[1/3] Amostrando labirintos...")
    mazes = []
    rng = random.Random(12345)
    for _ in range(n):
        lin, col = rng.choice(SIZES)
        alg = rng.choice(ALGORITHMS)
        seed = rng.randrange(1, 2**31-1)
        random.seed(seed)
        lab = Labirinto(lin, col, alg)
        mazes.append((lab, alg, seed))
    return mazes

# ====== helpers de policy-gradient ===========================================
def softmax(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-8, None)

def discount_returns(rews, gamma):
    g = 0.0
    out = []
    for r in reversed(rews):
        g = r + gamma * g
        out.append(g)
    return list(reversed(out))

def collect_pg_rollout(robo, max_steps=PG_MAX_STEPS, gamma=PG_GAMMA):
    X, A, R = [], [], []
    robo.posicao = list(robo.labirinto.inicio)
    robo.direcao = 0
    if hasattr(robo, "_reset_obs_stack"): robo._reset_obs_stack()
    if hasattr(robo, "_odo_reset"):       robo._odo_reset()
    if hasattr(robo, "_slam_reset"):      robo._slam_reset()
    if hasattr(robo, "_slam_update"):     robo._slam_update()

    steps = 0
    done = False
    while (not done) and steps < max_steps:
        x = robo._policy_features()
        logits = robo.nn.predict_logits(x)[0]
        probs = softmax(logits[None, :])[0]
        a = int(np.random.choice(4, p=probs))
        X.append(x.astype(np.float32))
        A.append(a)
        _, r, done = robo.step(a)
        R.append(r)
        steps += 1

    G = np.array(discount_returns(R, gamma), dtype=np.float32)
    Aadv = (G - G.mean()) / (G.std() + 1e-8)
    X = np.vstack(X) if X else np.zeros((0, robo.nn.input_dim), np.float32)
    A = np.array(A, dtype=np.int64)
    return X, A, Aadv, sum(R), done

def train_nn_pg(mazes):
    print("[2/3] Treinando NN **pura** (policy-gradient, com visitas)...")
    lab0, _, _ = mazes[0]
    robo = Robo(lab0.inicio, lab0)
    robo.set_hparams(
        rl_use_noisy_obs=True,
        p_sensor_flip=P_SENSOR_FLIP, p_slip_stay=P_SLIP_STAY, p_slip_turn=P_SLIP_TURN,
        frame_stack=PG_FRAME_STACK,
        visit_feats=USE_VISIT_FEATS,
        odo_p_skip=ODO_P_SKIP, odo_p_overshoot=ODO_P_OVERSHOOT, odo_p_turn_err=ODO_P_TURNERR
    )
    try:
        robo.nn.load(NN_PATH); print(f"[NN] Modelo carregado: {NN_PATH}")
    except Exception:
        print("[NN] Sem pesos — treinando do zero.")

    global_updates = 0
    for mi, (lab, alg, seed) in enumerate(mazes, 1):
        robo.labirinto = lab
        robo.posicao = list(lab.inicio)
        robo.direcao = 0
        robo._reset_obs_stack()
        robo._odo_reset()
        robo._slam_reset()
        robo._slam_update()

        batch_X, batch_A, batch_Adv = [], [], []
        ep_rewards = []
        ep_success = 0

        for ep in range(1, PG_EPISODES_PER_MAZE+1):
            X, A, Adv, ret, done = collect_pg_rollout(robo, PG_MAX_STEPS, PG_GAMMA)
            ep_rewards.append(ret)
            if done: ep_success += 1

            if len(X) > 0:
                batch_X.append(X); batch_A.append(A); batch_Adv.append(Adv)

            if (ep % PG_BATCH_ROLLOUTS == 0) or (ep == PG_EPISODES_PER_MAZE):
                if batch_X:
                    Xcat = np.vstack(batch_X)
                    Acat = np.concatenate(batch_A)
                    Advcat = np.concatenate(batch_Adv)
                    robo.nn.train_pg(Xcat, Acat, Advcat, lr=PG_LR, entropy_coef=PG_ENTROPY_BONUS)
                    batch_X, batch_A, batch_Adv = [], [], []
                    global_updates += 1
                if (global_updates % 10) == 0:
                    robo.nn.save(NN_PATH)

            if (ep % LOG_EVERY_EP == 0) or ep == 1 or ep == PG_EPISODES_PER_MAZE:
                m = np.mean(ep_rewards[-LOG_EVERY_EP:]) if len(ep_rewards)>=LOG_EVERY_EP else np.mean(ep_rewards)
                print(f"[PG][{mi}/{len(mazes)}] ep {ep:4d}/{PG_EPISODES_PER_MAZE} "
                      f"ret(avg)={m: .3f}  succ={ep_success}/{ep}")

        robo.nn.save(NN_PATH)
        print(f"[PG] checkpoint salvo em {NN_PATH}")

# ====== Dyna-Q (estado = stack de obs + visitas) =============================
def train_dyna_q(mazes):
    print("[3/3] Treinando Dyna-Q (multi-labirinto, estado=stack+visitas)...")
    lab0, _, _ = mazes[0]
    robo = Robo(lab0.inicio, lab0)
    robo.set_hparams(
        rl_use_noisy_obs=True,
        p_sensor_flip=P_SENSOR_FLIP, p_slip_stay=P_SLIP_STAY, p_slip_turn=P_SLIP_TURN,
        frame_stack=PG_FRAME_STACK,
        dq_state_repr='stack_obs',
        visit_feats=USE_VISIT_FEATS,
        odo_p_skip=ODO_P_SKIP, odo_p_overshoot=ODO_P_OVERSHOOT, odo_p_turn_err=ODO_P_TURNERR
    )

    robo.alpha = DQ_ALPHA
    robo.gamma = DQ_GAMMA
    robo.planning_steps = DQ_PLANNING_STEPS
    robo.q = load_q_table(DQ_PATH)

    global_ep = 0
    success_recent = deque(maxlen=SUCCESS_WINDOW)
    t0 = time.perf_counter()

    for mi, (lab, alg, seed) in enumerate(mazes, 1):
        robo.labirinto = lab
        robo.posicao = list(lab.inicio)
        robo.direcao = 0
        robo._reset_obs_stack()
        robo._odo_reset()
        robo._slam_reset()
        robo._slam_update()
        success_recent.clear()

        print(f"\n[DQ] Maze {mi}/{len(mazes)}  {lab.linhas}x{lab.colunas}  alg={alg}  seed={seed}  "
              f"inicio={lab.inicio} fim={lab.fim}")

        for ep in range(1, DQ_EPISODES_PER_MAZE + 1):
            eps = max(DQ_EPS_MIN, DQ_EPS_START * (DQ_EPS_DECAY ** global_ep))
            robo.epsilon = eps

            robo.posicao = list(lab.inicio)
            robo.direcao = 0
            robo._reset_obs_stack()
            robo._odo_reset()
            robo._slam_reset()
            robo._slam_update()

            s = robo._state_key()
            total_r, done = 0.0, False

            for t in range(DQ_MAX_STEPS):
                a = robo._choose_eps_greedy(s)
                s2, r, done = robo.step(a)

                qsa = robo._q(s, a)
                targ = r if done else r + robo.gamma * max(robo._q(s2, ap) for ap in range(4))
                robo.q[(s, a)] = qsa + robo.alpha * (targ - qsa)

                robo.model[(s, a)] = (r, s2)
                for _ in range(robo.planning_steps):
                    if not robo.model: break
                    (ss, aa), (rr, ss2) = random.choice(list(robo.model.items()))
                    qsa2 = robo._q(ss, aa)
                    targ2 = rr + robo.gamma * max(robo._q(ss2, ap) for ap in range(4))
                    robo.q[(ss, aa)] = qsa2 + robo.alpha * (targ2 - qsa2)

                total_r += r
                s = s2
                if done:
                    break

            success_recent.append(1 if done else 0)
            global_ep += 1

            if ep % LOG_EVERY_EP == 0 or ep == 1 or ep == DQ_EPISODES_PER_MAZE:
                sr = sum(success_recent)
                print(f"[DQ][{mi}/{len(mazes)}] ep {ep:4d}/{DQ_EPISODES_PER_MAZE} "
                      f"eps={eps:.3f}  succ(last {len(success_recent):2d})={sr}  R={total_r: .3f}")

            if global_ep % SAVE_EVERY_EP == 0 or ep == DQ_EPISODES_PER_MAZE:
                save_q_table(robo.q, DQ_PATH)
                print(f"[DQ] checkpoint salvo em {DQ_PATH}  Q|={len(robo.q)}  t={time.perf_counter()-t0:.1f}s")

            if len(success_recent) == SUCCESS_WINDOW and sum(success_recent) >= SUCCESS_TARGET:
                print(f"[DQ] early-stop no maze {mi} (sucesso >= {SUCCESS_TARGET}/{SUCCESS_WINDOW})")
                break

    print("\n[DQ] Treino finalizado.")

# ====== Imitação do wavefront **LOCAL** ======================================
def train_nn_wf_local(mazes, epochs_per_maze=12, lr=0.01, batch=512, n_aug=1):
    print("[0/3] WF-IMIT-LOCAL — pré-treino por imitação (SLAM local, sem mapa global)...")
    lab0, _, _ = mazes[0]
    robo = Robo(lab0.inicio, lab0)
    robo.set_hparams(
        rl_use_noisy_obs=True,
        p_sensor_flip=P_SENSOR_FLIP, p_slip_stay=P_SLIP_STAY, p_slip_turn=P_SLIP_TURN,
        frame_stack=PG_FRAME_STACK,
        visit_feats=USE_VISIT_FEATS,
        odo_p_skip=ODO_P_SKIP, odo_p_overshoot=ODO_P_OVERSHOOT, odo_p_turn_err=ODO_P_TURNERR
    )
    try:
        robo.nn.load(NN_PATH)
        print(f"[NN] Modelo inicial carregado: {NN_PATH}")
    except Exception:
        print("[NN] Sem pesos — começando do zero.")

    for mi, (lab, alg, seed) in enumerate(mazes, 1):
        robo.labirinto = lab
        print(f"[WF-IMIT-LOCAL] Maze {mi}/{len(mazes)}  {lab.linhas}x{lab.colunas}  alg={alg}  seed={seed}")
        robo.treinar_nn_wavefront(
            epochs=epochs_per_maze, lr=lr, n_aug=n_aug, batch=batch, max_steps=5000
        )

# ====== main ==================================================================
def main():
    pygame.init()
    mazes = sample_mazes(N_SAMPLES)
    train_nn_wf_local(mazes, epochs_per_maze=12, lr=0.01, batch=512, n_aug=1)
    train_nn_pg(mazes)
    train_dyna_q(mazes)

if __name__ == "__main__":
    main()
