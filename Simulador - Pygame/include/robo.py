# robo.py
import pygame
import math
import numpy as np
from collections import deque
import os
import random

# ====== Ações ======
A_FRENTE = 0
A_ESQ    = 1
A_DIR    = 2
A_TRAS   = 3

# =========================================================
#   REDE (MLP) — entrada: [7*K  +  (4 visitas)]
#   7 = direção one-hot(4) + sensores F/E/D (3)
# =========================================================
class PolicyNN:
    def __init__(self, input_dim=7, hidden=64, output_dim=4, seed=42):
        self.input_dim = input_dim
        self.hidden = hidden
        self.output_dim = output_dim
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.normal(0, 0.2, (input_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = self.rng.normal(0, 0.2, (hidden, output_dim)).astype(np.float32)
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def _forward(self, X):
        H = np.tanh(X @ self.W1 + self.b1)
        logits = H @ self.W2 + self.b2
        return logits, H

    def predict(self, X):
        if X.ndim == 1: X = X[None, :]
        logits, _ = self._forward(X.astype(np.float32))
        return np.argmax(logits, axis=1)

    def predict_logits(self, X):
        if X.ndim == 1: X = X[None, :]
        logits, _ = self._forward(X.astype(np.float32))
        return logits

    # ---------- Treino supervisionado (imitação)
    def train(self, X, y, lr=0.01, epochs=12, batch=128):
        X = X.astype(np.float32, copy=False)
        y = y.astype(np.int64, copy=False)
        n = X.shape[0]
        for _ in range(epochs):
            idx = np.random.permutation(n)
            Xs, ys = X[idx], y[idx]
            for i in range(0, n, batch):
                xb = Xs[i:i+batch]; yb = ys[i:i+batch]
                logits, H = self._forward(xb)
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                probs = exp / exp.sum(axis=1, keepdims=True)

                grad_logits = probs
                grad_logits[np.arange(len(yb)), yb] -= 1
                grad_logits /= max(1, len(yb))

                dW2 = H.T @ grad_logits
                db2 = grad_logits.sum(axis=0)
                dH  = grad_logits @ self.W2.T * (1 - H**2)
                dW1 = xb.T @ dH
                db1 = dH.sum(axis=0)

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1

    # ---------- Treino policy-gradient (REINFORCE) -----------------------------
    def train_pg(self, X, A, Adv, lr=0.008, entropy_coef=0.01):
        if X.size == 0: return
        X = X.astype(np.float32, copy=False)
        A = A.astype(np.int64, copy=False)
        Adv = Adv.astype(np.float32, copy=False)

        logits, H = self._forward(X)
        z = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(z)
        probs = exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-8, None)

        N = X.shape[0]
        grad_logits = probs
        grad_logits[np.arange(N), A] -= 1.0
        grad_logits *= Adv[:, None]
        grad_logits /= max(1, N)

        if entropy_coef and entropy_coef > 0.0:
            ent_grad = probs * (np.log(np.clip(probs, 1e-8, None)) + 1.0)
            ent_grad /= max(1, N)
            grad_logits -= entropy_coef * ent_grad

        dW2 = H.T @ grad_logits
        db2 = grad_logits.sum(axis=0)
        dH  = grad_logits @ self.W2.T * (1 - H**2)
        dW1 = X.T @ dH
        db1 = dH.sum(axis=0)
        self.W2 -= lr * dW2; self.b2 -= lr * db2
        self.W1 -= lr * dW1; self.b1 -= lr * db1

    # ---------- IO -------------------------------------------------------------
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = np.array([self.input_dim, self.hidden, self.output_dim], dtype=np.int16)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, meta=meta)

    def load(self, path):
        d = np.load(path, allow_pickle=False)
        W1 = d['W1']; b1 = d['b1']; W2 = d['W2']; b2 = d['b2']
        ok = (W1.shape == self.W1.shape and b1.shape == self.b1.shape and
              W2.shape == self.W2.shape and b2.shape == self.b2.shape)
        if not ok:
            meta = d.get('meta', None)
            if meta is not None and len(meta) >= 3:
                in_d, hid, out_d = [int(x) for x in meta.tolist()]
                print(f"[NN] AVISO: pesos incompatíveis ({in_d}/{hid}/{out_d}) "
                      f"com rede atual ({self.input_dim}/{self.hidden}/{self.output_dim}). Ignorando.")
            else:
                print("[NN] AVISO: pesos incompatíveis. Ignorando arquivo.")
            return
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        print(f"[NN] Modelo carregado: {path}")

# =========================================================
#                      ROBO
# =========================================================
class Robo:
    def __init__(self, inicio, labirinto):
        self.posicao = list(inicio)
        self.labirinto = labirinto
        self.labirinto.simulador = None
        self.direcao = 0  # 0:cima,1:direita,2:baixo,3:esquerda

        self.cor = (220, 120, 245)
        self.cor_seta = (0, 0, 0)
        self.cor_sensor = (0, 255, 0)
        self.deteccoes = {'frente': False, 'esquerda': False, 'direita': False}

        # ----------------- HIPERPARÂMETROS -----------------
        self.hp = {
            # Ruído/Percepção
            "p_sensor_flip": 0.10,
            "p_slip_stay":   0.10,
            "p_slip_turn":   0.06,
            "rl_use_noisy_obs": True,
            "debug_print": False,

            # Recompensas
            "reward_step":  -0.015,
            "reward_wall":  -0.40,
            "reward_goal":   1.50,
            "reward_turn":   0.0,
            "revisit_penalty": -0.10,

            # Execução
            "cycle_window": 7,
            "cycle_unique_max": 2,
            "epsilon_test": 0.05,

            # Memória curta (frame-stack)
            "frame_stack": 4,             # K frames empilhados
            "dq_state_repr": "stack_obs", # 'obs' | 'stack_obs'

            # NN (PG)
            "nn_hidden": 64,
            "nn_temperature": 0.0,
            "nn_epsilon": 0.05,
            "nn_epochs": 60,
            "nn_lr": 0.008,
            "nn_batch": 512,
            "nn_model_path": os.path.join('Simulador - Pygame','models','policy_nn_pure_pg.npz'),

            # Dyna-Q
            "dq_epsilon": 0.25,
            "dq_alpha":   0.40,
            "dq_gamma":   0.99,
            "dq_planning": 100,
            "dq_episodes": 400,
            "dq_max_steps": 12000,
            "dyna_q_init": 0.40,

            # Memória egocêntrica de visitas + ruído de odometria
            "visit_feats": True,
            "odo_p_skip": 0.10,
            "odo_p_overshoot": 0.05,
            "odo_p_turn_err": 0.05,

            # SLAM com Wavefront LOCAL
            "use_wavefront_slam": True,   # ativa controlador wf-slam
            "escape_when_blocked": True,
        }

        self.rl_use_noisy_obs = self.hp['rl_use_noisy_obs']
        self.debug_print      = self.hp['debug_print']

        # ======= modos de controle =======
        self.control_mode = 'wf-slam'   # default aqui já no SLAM
        self.hp_json_path = os.path.join('Simulador - Pygame', 'models', 'hparams.json')

        # ======= pilha de observações (memória curta) =======
        self._obs_stack = deque(maxlen=int(self.hp['frame_stack']))

        # ======= ODOMETRIA + MEMÓRIA EGOCÊNTRICA =======
        self._visited_est = {}
        self._odo_est_pos = tuple(self.posicao)
        self._odo_est_dir = int(self.direcao)

        # ======= NN =======
        K = int(self.hp['frame_stack'])
        extra = 4 if self.hp.get('visit_feats', True) else 0
        in_dim = 7 * K + extra
        self.nn = PolicyNN(input_dim=in_dim, hidden=self.hp['nn_hidden'], output_dim=4, seed=42)
        self.nn_model_path = self.hp['nn_model_path']
        try:
            if os.path.exists(self.nn_model_path):
                self.nn.load(self.nn_model_path)
        except Exception:
            pass

        # ======= Dyna-Q =======
        self.q = {}      # Q[(state_tuple, action)] = value
        self.model = {}  # (s,a) -> (r, s')
        self.epsilon = self.hp['dq_epsilon']
        self.alpha   = self.hp['dq_alpha']
        self.gamma   = self.hp['dq_gamma']
        self.planning_steps = self.hp['dq_planning']

        # execução
        self._exec_trace = deque(maxlen=max(6, self.hp['cycle_window']))
        self._last_action = None

        # ======= SLAM (mapa parcial + grafo local) =======
        # _local_graph: dict pos -> set(vizinhos livres descobertos)
        # _walls: set de arestas bloqueadas (frozenset({u,v}))
        self._local_graph = {}
        self._walls = set()
        self._prev_pos = None

        self._reset_obs_stack()
        self._odo_reset()
        self._slam_reset()

    # ---------- utilidade: atualizar HParams ----------
    def set_hparams(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.hp:
                self.hp[k] = v
        self.rl_use_noisy_obs = bool(self.hp['rl_use_noisy_obs'])
        self.debug_print      = bool(self.hp['debug_print'])
        self.epsilon          = float(self.hp['dq_epsilon'])
        self.alpha            = float(self.hp['dq_alpha'])
        self.gamma            = float(self.hp['dq_gamma'])
        self.planning_steps   = int(self.hp['dq_planning'])

        # se mudou frame_stack, nn_hidden, visit_feats -> recria NN e pilha
        if any(k in kwargs for k in ('frame_stack','nn_hidden','visit_feats')):
            K = int(self.hp['frame_stack'])
            extra = 4 if self.hp.get('visit_feats', True) else 0
            in_dim = 7 * K + extra
            self.nn = PolicyNN(input_dim=in_dim, hidden=int(self.hp['nn_hidden']), output_dim=4, seed=42)
            self._obs_stack = deque(maxlen=K)
            self._reset_obs_stack()
        if 'nn_model_path' in kwargs:
            self.nn_model_path = self.hp['nn_model_path']

    # ---------- Q-table IO ----------
    def save_q(self, path=None):
        if path is None:
            path = os.path.join('Simulador - Pygame', 'models', 'dyna_q_tabular_stack.npz')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = np.array(list(self.q.keys()), dtype=object)
        vals = np.array([self.q[k] for k in keys], dtype=np.float32)
        np.savez(path, keys=keys, vals=vals)
        print(f"[Dyna-Q] Q-table salva em {path} ({len(keys)} entradas)")

    def load_q(self, path=None):
        if path is None:
            path = os.path.join('Simulador - Pygame', 'models', 'dyna_q_tabular_stack.npz')
        if not os.path.exists(path):
            print(f"[Dyna-Q] Q-table não encontrada em {path}")
            return False
        d = np.load(path, allow_pickle=True)
        keys = d['keys']; vals = d['vals']
        self.q = {tuple(k): float(v) for k, v in zip(keys, vals)}
        print(f"[Dyna-Q] Q-table carregada de {path} ({len(self.q)} entradas)")
        return True

    # =================== Colisor duro ===================
    def _has_wall_between_uv(self, u, v):
        x1, y1 = u; x2, y2 = v
        S = set(tuple(p) for p in getattr(self.labirinto, 'paredes', []))
        if abs(x1 - x2) + abs(y1 - y2) != 1:
            return True
        if x1 == x2:
            if y2 == y1 - 1:
                return (x1, y2, 'B') in S
            else:
                return (x1, y1, 'B') in S
        else:
            if x2 == x1 + 1:
                return (x1, y1, 'R') in S
            else:
                return (x2, y2, 'R') in S

    def _is_blocked(self, a, b):
        # usa o ambiente para checar aresta imediata (sensor perfeito local)
        G = self.labirinto.get_grafo()
        no_edge = not ((a in G) and (b in G) and G.has_edge(a, b))
        return no_edge or self._has_wall_between_uv(a, b)

    # =================== ODOMETRIA + VISITAS ===================
    def _clip_to_grid(self, x, y):
        L, C = self.labirinto.linhas, self.labirinto.colunas
        return (max(0, min(C-1, x)), max(0, min(L-1, y)))

    def _odo_reset(self):
        self._odo_est_pos = tuple(self.posicao)
        self._odo_est_dir = int(self.direcao)
        self._visited_est = {}
        self._visited_est[self._odo_est_pos] = 1

    def _mark_est(self, pos):
        self._visited_est[pos] = self._visited_est.get(pos, 0) + 1

    def _odo_step(self, a_cmd):
        dir_ = self._odo_est_dir
        x, y = self._odo_est_pos

        # erro de rotação adicional
        if random.random() < self.hp["odo_p_turn_err"]:
            dir_ = (dir_ + (1 if random.random() < 0.5 else -1)) % 4

        if a_cmd == A_ESQ:
            dir_ = (dir_ - 1) % 4
        elif a_cmd == A_DIR:
            dir_ = (dir_ + 1) % 4
        elif a_cmd in (A_FRENTE, A_TRAS):
            step = 1
            r = random.random()
            if r < self.hp["odo_p_skip"]:
                step = 0
            elif r < self.hp["odo_p_skip"] + self.hp["odo_p_overshoot"]:
                step = 2
            sgn = 1 if a_cmd == A_FRENTE else -1
            dx, dy = [(0,-1),(1,0),(0,1),(-1,0)][dir_]
            x, y = x + sgn*dx*step, y + sgn*dy*step

        x, y = self._clip_to_grid(x, y)
        self._odo_est_dir = dir_
        self._odo_est_pos = (x, y)
        self._mark_est(self._odo_est_pos)

    def _visit_feats(self):
        # 4 features: [visit_here, visit_F, visit_L, visit_R] (0/1)
        x, y = self._odo_est_pos
        d = self._odo_est_dir
        fwd = [(x, y-1),(x+1, y),(x, y+1),(x-1, y)][d]
        lef = [(x-1, y),(x, y-1),(x+1, y),(x, y+1)][d]
        rig = [(x+1, y),(x, y+1),(x-1, y),(x, y-1)][d]
        def V(p):
            px, py = self._clip_to_grid(*p)
            return 1.0 if self._visited_est.get((px, py), 0) > 0 else 0.0
        here = 1.0 if self._visited_est.get((x,y), 0) > 1 else 0.0
        return np.array([here, V(fwd), V(lef), V(rig)], dtype=np.float32)

    # =================== Percepção ===================
    def detectar_paredes(self):
        x, y = self.posicao
        self.deteccoes = {'frente': False, 'esquerda': False, 'direita': False}
        nxF = [(x, y-1), (x+1, y), (x, y+1), (x-1, y)][self.direcao]
        nxL = [(x-1, y), (x, y-1), (x+1, y), (x, y+1)][self.direcao]
        nxR = [(x+1, y), (x, y+1), (x-1, y), (x, y-1)][self.direcao]
        self.deteccoes['frente']   = self._is_blocked((x, y), nxF)
        self.deteccoes['esquerda'] = self._is_blocked((x, y), nxL)
        self.deteccoes['direita']  = self._is_blocked((x, y), nxR)

    def _obs7(self, noisy=True):
        self.detectar_paredes()
        o = np.zeros(7, dtype=np.float32)
        o[self.direcao] = 1.0
        f = 1 if self.deteccoes['frente']   else 0
        l = 1 if self.deteccoes['esquerda'] else 0
        r = 1 if self.deteccoes['direita']  else 0
        if noisy and self.hp['p_sensor_flip'] > 0:
            f = 1 - f if random.random() < self.hp['p_sensor_flip'] else f
            l = 1 - l if random.random() < self.hp['p_sensor_flip'] else l
            r = 1 - r if random.random() < self.hp['p_sensor_flip'] else r
        o[4], o[5], o[6] = float(f), float(l), float(r)
        return o

    def _reset_obs_stack(self):
        self._obs_stack.clear()
        o = self._obs7(noisy=self.rl_use_noisy_obs)
        for _ in range(int(self.hp['frame_stack'])):
            self._obs_stack.append(o.copy())

    def _push_obs(self):
        o = self._obs7(noisy=self.rl_use_noisy_obs)
        self._obs_stack.append(o)

    def _policy_features(self):
        """Features para a NN: concat de 7*K + (4 visitas)."""
        if int(self.hp['frame_stack']) <= 1:
            base = self._obs7(noisy=self.rl_use_noisy_obs)
        else:
            base = np.concatenate(list(self._obs_stack), axis=0)
        if self.hp.get('visit_feats', True):
            return np.concatenate([base, self._visit_feats()], axis=0)
        return base

    def _state_key(self):
        rep = self.hp.get('dq_state_repr', 'stack_obs')
        if rep == 'obs':
            base = self._obs7(noisy=self.rl_use_noisy_obs)
        else:
            base = np.concatenate(list(self._obs_stack), axis=0)
        extra = self._visit_feats() if self.hp.get('visit_feats', True) else np.zeros(4, np.float32)
        flat = np.concatenate([base, extra], axis=0)
        return tuple(int(round(float(v))) for v in flat)

    # =================== Movimento (atualiza odometria) ===================
    def girar_esquerda(self):
        self._odo_step(A_ESQ)
        self.direcao = (self.direcao - 1) % 4
        self._push_obs()
        self._slam_update()

    def girar_direita(self):
        self._odo_step(A_DIR)
        self.direcao = (self.direcao + 1) % 4
        self._push_obs()
        self._slam_update()

    def mover(self, comando):
        comando = comando.upper() if isinstance(comando, str) else comando
        if comando in ['F','FRENTE', pygame.K_UP]:
            self._odo_step(A_FRENTE)
            self._mover_na_direcao(1)
        elif comando in ['B','TRAS', pygame.K_DOWN]:
            self._odo_step(A_TRAS)
            self._mover_na_direcao(-1)
        elif comando == 'R':
            self.girar_direita(); return
        elif comando == 'L':
            self.girar_esquerda(); return
        if self.debug_print:
            print(self.get_estado())

    def _mover_na_direcao(self, passo):
        assert passo in (-1, 1)
        x, y = self.posicao
        dx, dy = [(0,-1),(1,0),(0,1),(-1,0)][self.direcao]
        tx, ty = x + dx*passo, y + dy*passo
        a = (x, y); b = (tx, ty)
        G = self.labirinto.get_grafo()
        if b not in G or self._is_blocked(a, b):
            self._push_obs()
            self._slam_update()
            return
        self._prev_pos = (x, y)
        self.posicao = [tx, ty]
        self._push_obs()
        self._slam_update()
        if self.debug_print:
            print(self.get_estado())

    # =================== Execução com ruído (RL) ===================
    def step(self, a):
        """Executa {0:F,1:L,2:R,3:B} com ruído de movimento, atualiza pilha e retorna (s2, r, done)."""
        self._odo_step(a)
        self._last_action = a

        # ruído aplicado ao F real
        a_eff = a
        if a == A_FRENTE:
            r = random.random()
            if r < self.hp['p_slip_stay']:
                self._push_obs()
                self._slam_update()
                reward = self.hp['reward_wall']
                done = tuple(self.posicao) == self.labirinto.fim
                return self._state_key(), reward, done
            elif r < self.hp['p_slip_stay'] + self.hp['p_slip_turn']:
                a_eff = A_ESQ if random.random() < 0.5 else A_DIR

        turn_cost = self.hp['reward_turn'] if a_eff in (A_ESQ, A_DIR) else 0.0

        if a_eff == A_ESQ:
            self.girar_esquerda()
        elif a_eff == A_DIR:
            self.girar_direita()
        elif a_eff == A_FRENTE:
            self.detectar_paredes()
            if self.deteccoes['frente']:
                self._push_obs()
                self._slam_update()
                reward = self.hp['reward_wall'] + turn_cost
                done = False
                return self._state_key(), reward, done
            self.mover('F')
        else:
            self.mover('B')

        reward = self.hp['reward_step'] + turn_cost

        if self.hp['revisit_penalty'] != 0.0:
            if hasattr(self, "_recent_pos"):
                if tuple(self.posicao) in self._recent_pos:
                    reward += self.hp['revisit_penalty']
                self._recent_pos.append(tuple(self.posicao))
            else:
                self._recent_pos = deque([tuple(self.posicao)], maxlen=20)

        done = tuple(self.posicao) == self.labirinto.fim
        if done: reward = self.hp['reward_goal']
        return self._state_key(), reward, done

    # =================== Política (execução) ===================
    @staticmethod
    def _softmax(v):
        z = v - np.max(v)
        e = np.exp(z)
        return e / np.clip(np.sum(e), 1e-8, None)

    def _acao_politica_nn_only(self):
        x = self._policy_features()
        logits = self.nn.predict_logits(x)[0]
        if random.random() < float(self.hp.get('nn_epsilon', 0.0)):
            return random.randint(0, 3)
        temp = float(self.hp.get('nn_temperature', 0.0))
        if temp and temp > 1e-6:
            probs = self._softmax(logits / temp)
            return int(np.random.choice(4, p=probs))
        return int(np.argmax(logits))

    def _acao_politica_dynaq(self):
        s = self._state_key()
        if random.random() < float(self.hp.get('epsilon_test', 0.0)):
            return random.randint(0, 3)
        qs = [self.q.get((s, a), self.hp['dyna_q_init']) for a in range(4)]
        mx = max(qs)
        cand = [i for i, v in enumerate(qs) if abs(v - mx) < 1e-12]
        return random.choice(cand)

    def acao_politica(self):
        if self.control_mode == 'dyna-q':
            return self._acao_politica_dynaq()
        if self.control_mode == 'wf-slam':
            return self.acao_wavefront_slam()
        if self.control_mode == 'nn':
            return self._acao_politica_nn_only()
        return self._acao_politica_nn_only()

    # =================== SLAM + WAVEFRONT LOCAL ===================
    def _slam_reset(self):
        self._local_graph.clear()
        self._walls.clear()
        s = tuple(self.posicao)
        self._local_graph.setdefault(s, set())

    def _lg_add_edge(self, a, b):
        self._local_graph.setdefault(a, set()).add(b)
        self._local_graph.setdefault(b, set()).add(a)

    def _lg_neighbors(self, a):
        return self._local_graph.get(a, set())

    def _mark_wall(self, a, b):
        self._walls.add(frozenset((a, b)))

    def _is_wall_known(self, a, b):
        return frozenset((a, b)) in self._walls

    def _sense_all_abs(self):
        """Sensor de 3 raios (F/L/R) + inferência do 'trás' quando possível."""
        self.detectar_paredes()
        x, y = self.posicao
        d = self.direcao
        # absolutos 0,1,2,3
        neigh = [(x, y-1), (x+1, y), (x, y+1), (x-1, y)]
        # mapeia F/L/R ao absoluto
        abs_F = d
        abs_L = (d - 1) % 4
        abs_R = (d + 1) % 4
        blocked = {0: None, 1: None, 2: None, 3: None}
        blocked[abs_F] = bool(self.deteccoes['frente'])
        blocked[abs_L] = bool(self.deteccoes['esquerda'])
        blocked[abs_R] = bool(self.deteccoes['direita'])
        # trás: se viemos de lá nesta jogada, sabemos que é livre
        back_abs = (d + 2) % 4
        if self._prev_pos is not None and self._prev_pos == neigh[back_abs]:
            blocked[back_abs] = False
        # se ainda desconhecido, não arriscamos inferir
        return blocked, neigh

    def _slam_update(self):
        """Atualiza o grafo local com base na observação atual."""
        cur = tuple(self.posicao)
        self._local_graph.setdefault(cur, set())

        blocked, neigh = self._sense_all_abs()
        for dir_abs in range(4):
            nb = neigh[dir_abs]
            if blocked[dir_abs] is None:
                # desconhecido: não registra
                continue
            if blocked[dir_abs]:
                self._mark_wall(cur, nb)
            else:
                self._lg_add_edge(cur, nb)

    def _wf_local_dist(self):
        """Wavefront (BFS) no grafo LOCAL descoberto até agora."""
        from collections import deque as _dq
        goal = self.labirinto.fim
        if goal not in self._local_graph:
            return {}
        dist = {goal: 0}
        q = _dq([goal])
        while q:
            u = q.popleft()
            for v in self._lg_neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def _frontier_cells(self):
        """Células do grafo local que tocam vizinho desconhecido (fronteira)."""
        frontier = []
        for u in self._local_graph.keys():
            x, y = u
            neigh = [(x, y-1), (x+1, y), (x, y+1), (x-1, y)]
            for v in neigh:
                if (v not in self._local_graph) and (not self._is_wall_known(u, v)):
                    frontier.append(u); break
        return frontier

    def _bfs_local_path(self, src, tgt):
        """Menor caminho no grafo local (se existir)."""
        from collections import deque as _dq
        if (src not in self._local_graph) or (tgt not in self._local_graph):
            return None
        parent = {src: None}
        q = _dq([src])
        while q:
            u = q.popleft()
            if u == tgt:
                # reconstrói
                z = []
                while u is not None:
                    z.append(u); u = parent[u]
                z.reverse(); return z
            for v in self._lg_neighbors(u):
                if v not in parent:
                    parent[v] = u; q.append(v)
        return None

    def _nearest_frontier_path(self, src):
        """Encontra caminho local até a célula de fronteira mais próxima."""
        from collections import deque as _dq
        frontier = set(self._frontier_cells())
        if not frontier:
            return None
        parent = {src: None}
        q = _dq([src])
        target = None
        while q:
            u = q.popleft()
            if u in frontier:
                target = u; break
            for v in self._lg_neighbors(u):
                if v not in parent:
                    parent[v] = u; q.append(v)
        if target is None: return None
        path = []
        while target is not None:
            path.append(target); target = parent[target]
        path.reverse()
        return path

    def _action_to(self, cur, nxt):
        if nxt is None:  # sem candidato claro
            return self._acao_politica_nn_only()
        x0, y0 = cur; x1, y1 = nxt
        if   x1 == x0 + 1 and y1 == y0: desired = 1
        elif x1 == x0 - 1 and y1 == y0: desired = 3
        elif x1 == x0 and y1 == y0 + 1: desired = 2
        else:                           desired = 0
        delta = (desired - self.direcao) % 4
        if   delta == 0: return A_FRENTE
        elif delta == 1: return A_DIR
        elif delta == 3: return A_ESQ
        else:            return A_ESQ  # meia-volta pelo ESQ

    def _next_cell_if(self, cur, dir_, act):
        x, y = cur
        if act == A_FRENTE:
            dx, dy = [(0,-1),(1,0),(0,1),(-1,0)][dir_]
            return (x + dx, y + dy), dir_
        if act == A_TRAS:
            dx, dy = [(0,1),(-1,0),(0,-1),(1,0)][dir_]
            return (x + dx, y + dy), dir_
        if act == A_ESQ:
            nd = (dir_ - 1) % 4
            fx, fy = [(0,-1),(1,0),(0,1),(-1,0)][nd]
            return (x + fx, y + fy), nd
        if act == A_DIR:
            nd = (dir_ + 1) % 4
            fx, fy = [(0,-1),(1,0),(0,1),(-1,0)][nd]
            return (x + fx, y + fy), nd
        return cur, dir_

    def _is_action_safe(self, cur, act):
        nxt, _ = self._next_cell_if(cur, self.direcao, act)
        # segura se: aresta livre já conhecida OU não marcada como parede
        if nxt in self._lg_neighbors(cur):
            return True
        return not self._is_wall_known(cur, nxt)

    def _nn_pick_among(self, allowed_actions):
        x = self._policy_features()
        logits = self.nn.predict_logits(x)[0]
        idx = np.argmax([logits[a] for a in allowed_actions])
        return allowed_actions[int(idx)]

    def _teacher_local_wf_action(self):
        """Ação do 'professor' (sem NN/epsilon): puro wavefront local + exploração BFS."""
        cur = tuple(self.posicao)
        self._slam_update()
        dist = self._wf_local_dist()
        # Se já existe caminho conhecido ao goal -> descer gradiente
        if cur in dist:
            # vizinhos com dist < dist(cur)
            best = None
            bestd = dist[cur]
            for nb in self._lg_neighbors(cur):
                if dist.get(nb, 1e9) < bestd:
                    bestd = dist[nb]; best = nb
            if best is not None:
                return self._action_to(cur, best)
        # Caso contrário, ir até a fronteira mais próxima
        path = self._nearest_frontier_path(cur)
        if path and len(path) >= 2:
            return self._action_to(cur, path[1])
        # Se nem fronteira conectada (pouco provável), tenta girar para descobrir
        return A_ESQ

    def _apply_action_deterministic(self, a):
        """Executa ação sem ruído (para coleta de imitação)."""
        if a == A_ESQ:   self.girar_esquerda()
        elif a == A_DIR: self.girar_direita()
        elif a == A_FRENTE: self.mover('F')
        else: self.mover('B')

    def acao_wavefront_slam(self):
        """
        Controlador principal pedido (SEM mapa global):
        1) Atualiza SLAM local (grafo parcial).
        2) Se goal conectado no grafo local: desce o gradiente (wavefront) um passo.
        3) Senão: caminha até a fronteira mais próxima (BFS local).
        4) Rede só decide ENTRE candidatos seguros (desempate/robustez).
        5) Exploração epsilon restrita ao conjunto seguro.
        """
        cur = tuple(self.posicao)
        self._slam_update()

        dist = self._wf_local_dist()
        candidates = []

        if cur in dist:
            curd = dist[cur]
            # todos vizinhos descobertos que melhoram (dist menor)
            for nb in self._lg_neighbors(cur):
                d = dist.get(nb, 1e9)
                if d < curd:
                    a = self._action_to(cur, nb)
                    if self._is_action_safe(cur, a):
                        # incluir penalidade de revisita como tie-break (menor é melhor)
                        vcount = self._visited_est.get(nb, 0)
                        candidates.append((a, d, vcount))
        else:
            # exploração: ir ao 'frontier' mais próximo
            path = self._nearest_frontier_path(cur)
            if path and len(path) >= 2:
                nb = path[1]
                a = self._action_to(cur, nb)
                if self._is_action_safe(cur, a):
                    vcount = self._visited_est.get(nb, 0)
                    candidates.append((a, 1, vcount))

        if not candidates:
            # destravar: NN tenta algo que não esteja marcado como parede
            allowed = [a for a in range(4) if self._is_action_safe(cur, a)]
            if not allowed:
                return A_ESQ
            if random.random() < float(self.hp.get('epsilon_test', 0.0)):
                return random.choice(allowed)
            return self._nn_pick_among(allowed)

        # mantém só melhor distância
        min_d = min(d for _, d, _ in candidates)
        pool = [t for t in candidates if t[1] == min_d]

        # ordena por (menos visitado, preferência frente)
        pool.sort(key=lambda t: (t[2], t[0] != A_FRENTE))
        allowed = [a for (a, _, _) in pool]

        # exploração visual restrita
        if random.random() < float(self.hp.get('epsilon_test', 0.0)):
            return random.choice(allowed)

        # NN para desempate
        return self._nn_pick_among(allowed)

    # =================== Dyna-Q ===================
    def _q(self, s, a): return self.q.get((s, a), self.hp['dyna_q_init'])

    def _choose_eps_greedy(self, s):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        qs = [self._q(s, a) for a in range(4)]
        mx = max(qs); cand = [i for i,v in enumerate(qs) if abs(v-mx)<1e-12]
        return random.choice(cand)

    def _q_update(self, s, a, r, s2, done):
        qsa = self._q(s, a)
        target = r if done else r + self.hp['dq_gamma'] * max(self._q(s2, ap) for ap in range(4))
        self.q[(s, a)] = qsa + self.hp['dq_alpha'] * (target - qsa)

    def _planning(self):
        for _ in range(self.hp['dq_planning']):
            if not self.model: break
            (s, a), (r, s2) = random.choice(list(self.model.items()))
            qsa = self._q(s, a)
            target = r + self.hp['dq_gamma'] * max(self._q(s2, ap) for ap in range(4))
            self.q[(s, a)] = qsa + self.hp['dq_alpha'] * (target - qsa)

    def treinar_dyna_q(self, episodios=None, max_steps=None):
        episodios = int(episodios or self.hp['dq_episodes'])
        max_steps = int(max_steps or self.hp['dq_max_steps'])
        for _ in range(episodios):
            self.posicao = list(self.labirinto.inicio)
            self.direcao = 0
            self._recent_pos = deque([], maxlen=20)
            self._reset_obs_stack()
            self._odo_reset()
            self._slam_reset()
            self._slam_update()
            s = self._state_key()
            for _t in range(max_steps):
                a = self._choose_eps_greedy(s)
                s2, r, done = self.step(a)
                self._q_update(s, a, r, s2, done)
                self.model[(s, a)] = (r, s2)
                self._planning()
                s = s2
                if done: break

    # =================== Treino NN (PG online, maze atual) ===================
    @staticmethod
    def _discount_returns(rews, gamma):
        g = 0.0; out = []
        for r in reversed(rews):
            g = r + gamma * g
            out.append(g)
        return list(reversed(out))

    def _collect_pg_rollout(self, max_steps=1200, gamma=0.99):
        X, A, R = [], [], []
        self.posicao = list(self.labirinto.inicio)
        self.direcao = 0
        self._reset_obs_stack()
        self._odo_reset()
        self._slam_reset()
        self._slam_update()

        steps = 0
        done = False
        while (not done) and steps < max_steps:
            x = self._policy_features()
            logits = self.nn.predict_logits(x)[0]
            probs = self._softmax(logits)
            a = int(np.random.choice(4, p=probs))
            X.append(x.astype(np.float32))
            A.append(a)
            _, r, done = self.step(a)
            R.append(r)
            steps += 1

        G = np.array(self._discount_returns(R, gamma), dtype=np.float32)
        Aadv = (G - G.mean()) / (G.std() + 1e-8)
        X = np.vstack(X) if X else np.zeros((0, self.nn.input_dim), np.float32)
        A = np.array(A, dtype=np.int64)
        return X, A, Aadv, float(sum(R)), done

    def treinar_nn_pg(self, episodes=None, lr=None, batch=None, gamma=0.99, entropy_coef=0.01):
        episodes = int(episodes or self.hp['nn_epochs'])
        lr = float(lr or self.hp['nn_lr'])
        batch = int(batch or self.hp['nn_batch'])
        bufX, bufA, bufAdv = [], [], []
        Rhist = []
        for ep in range(1, episodes+1):
            X, A, Adv, ret, done = self._collect_pg_rollout(max_steps=int(self.hp['dq_max_steps']), gamma=gamma)
            if len(X) > 0:
                bufX.append(X); bufA.append(A); bufAdv.append(Adv)
            Rhist.append(ret)

            if (sum(len(x) for x in bufX) >= batch) or (ep == episodes):
                if bufX:
                    Xcat = np.vstack(bufX); Acat = np.concatenate(bufA); Advcat = np.concatenate(bufAdv)
                    self.nn.train_pg(Xcat, Acat, Advcat, lr=lr, entropy_coef=entropy_coef)
                    bufX, bufA, bufAdv = [], [], []
                if (ep % 10) == 0 or ep == episodes:
                    try: self.nn.save(self.nn_model_path)
                    except Exception: pass

            if (ep % 10) == 0 or ep == episodes:
                m = np.mean(Rhist[-10:]) if len(Rhist) >= 10 else np.mean(Rhist)
                print(f"[PG] ep {ep:4d}/{episodes}  R(avg)={m: .3f}")

    # =================== Treino NN (Imitação do Wavefront **LOCAL**) ===================
    def treinar_nn_wavefront(self, epochs=50, lr=0.01, n_aug=0, batch=512, max_steps=5000):
        """
        Imitation learning do wavefront SLAM local (sem mapa global).
        O 'professor' escolhe: descer gradiente no grafo local; senão, ir à fronteira.
        """
        epochs = int(epochs)
        lr = float(lr)
        n_aug = int(n_aug)
        batch = int(batch)
        max_steps = int(max_steps)

        rng = random.Random(123)
        bufX, bufY = [], []
        updates = 0

        for ep in range(1, epochs+1):
            # (re)inicia episódio
            self.posicao = list(self.labirinto.inicio)
            self.direcao = rng.randrange(0, 4)  # direções variadas
            self._reset_obs_stack()
            self._odo_reset()
            self._slam_reset()
            self._slam_update()

            steps = 0
            while tuple(self.posicao) != self.labirinto.fim and steps < max_steps:
                x = self._policy_features().astype(np.float32)
                a_teacher = self._teacher_local_wf_action()
                bufX.append(x); bufY.append(a_teacher)

                # seguir o professor sem ruído
                self._apply_action_deterministic(a_teacher)
                steps += 1
                if steps % 4000 == 0:
                    break

            # Treina por blocos
            if len(bufX) >= batch or ep == epochs:
                X = np.vstack(bufX); y = np.array(bufY, np.int64)
                if n_aug > 0:
                    Xa, ya = self._augment_lr_flip(X, y)
                    X = np.vstack([X, Xa]); y = np.concatenate([y, ya])
                self.nn.train(X, y, lr=lr, epochs=3, batch=batch)
                bufX, bufY = [], []
                updates += 1
                if updates % 2 == 0:
                    try: self.nn.save(self.nn_model_path)
                    except Exception: pass
                print(f"[WF-IMIT-LOCAL] ep {ep:3d}/{epochs}  updates={updates}")

        try: self.nn.save(self.nn_model_path)
        except Exception: pass
        print("[WF-IMIT-LOCAL] Treino concluído e salvo.")

    # --------- Augmentation L/R (mesmo do seu código original) ----------
    def _augment_lr_flip(self, X, y):
        if X.size == 0: return X, y
        K = int(self.hp['frame_stack'])
        use_vis = bool(self.hp.get('visit_feats', True))
        X2 = X.copy()
        for i in range(X.shape[0]):
            xi = X2[i]
            for k in range(K):
                base = 7*k
                dirm = [xi[base+0], xi[base+3], xi[base+2], xi[base+1]]
                xi[base+0] = dirm[0]
                xi[base+1] = dirm[3]
                xi[base+2] = dirm[2]
                xi[base+3] = dirm[1]
                f = xi[base+4]; l = xi[base+5]; r = xi[base+6]
                xi[base+4], xi[base+5], xi[base+6] = f, r, l
            if use_vis:
                off = 7*K
                here, vf, vl, vr = xi[off+0], xi[off+1], xi[off+2], xi[off+3]
                xi[off+0], xi[off+1], xi[off+2], xi[off+3] = here, vf, vr, vl
        y2 = y.copy()
        y2 = np.where(y2==A_ESQ, 99, y2)
        y2 = np.where(y2==A_DIR, A_ESQ, y2)
        y2 = np.where(y2==99, A_DIR, y2)
        return X2, y2

    # =================== Desenho e utilidades ===================
    def desenhar(self, superficie, tamanho_celula):
        centro_x = self.posicao[0] * tamanho_celula + tamanho_celula // 2
        centro_y = self.posicao[1] * tamanho_celula + tamanho_celula // 2
        self.raio = tamanho_celula // 3
        pygame.draw.circle(superficie, self.cor, (centro_x, centro_y), self.raio)
        self.desenhar_sensores(superficie, centro_x, centro_y, tamanho_celula)
        self.desenhar_seta(superficie, centro_x, centro_y)

    def desenhar_seta(self, superficie, centro_x, centro_y):
        tamanho_seta = int(self.raio * 0.8)
        if self.direcao == 0:
            pts = [(centro_x, centro_y - tamanho_seta), (centro_x - tamanho_seta//2, centro_y), (centro_x + tamanho_seta//2, centro_y)]
        elif self.direcao == 1:
            pts = [(centro_x + tamanho_seta, centro_y), (centro_x, centro_y - tamanho_seta//2), (centro_x, centro_y + tamanho_seta//2)]
        elif self.direcao == 2:
            pts = [(centro_x, centro_y + tamanho_seta), (centro_x - tamanho_seta//2, centro_y), (centro_x + tamanho_seta//2, centro_y)]
        else:
            pts = [(centro_x - tamanho_seta, centro_y), (centro_x, centro_y - tamanho_seta//2), (centro_x, centro_y + tamanho_seta//2)]
        pygame.draw.polygon(superficie, self.cor_seta, pts)

    def desenhar_sensores(self, superficie, centro_x, centro_y, tamanho_celula):
        comprimento = tamanho_celula
        esp = 2
        if self.direcao == 0:
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y - self.raio), (centro_x, centro_y - comprimento), esp)
            ex = comprimento * math.sin(math.radians(60))
            ey = comprimento * math.cos(math.radians(60))
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x - ex, centro_y - ey), esp)
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x + ex, centro_y - ey), esp)
        elif self.direcao == 1:
            pygame.draw.line(superficie, self.cor_sensor, (centro_x + self.raio, centro_y), (centro_x + comprimento, centro_y), esp)
            ex = comprimento * math.cos(math.radians(60))
            ey = comprimento * math.sin(math.radians(60))
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x + ex, centro_y - ey), esp)
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x + ex, centro_y + ey), esp)
        elif self.direcao == 2:
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y + self.raio), (centro_x, centro_y + comprimento), esp)
            ex = comprimento * math.sin(math.radians(60))
            ey = comprimento * math.cos(math.radians(60))
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x + ex, centro_y + ey), esp)
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x - ex, centro_y + ey), esp)
        else:
            pygame.draw.line(superficie, self.cor_sensor, (centro_x - self.raio, centro_y), (centro_x - comprimento, centro_y), esp)
            ex = comprimento * math.cos(math.radians(60))
            ey = comprimento * math.sin(math.radians(60))
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x - ex, centro_y + ey), esp)
            pygame.draw.line(superficie, self.cor_sensor, (centro_x, centro_y), (centro_x - ex, centro_y - ey), esp)

    def get_deteccoes(self): return self.deteccoes

    def get_estado(self):
        self.detectar_paredes()
        return {
            'posicao': tuple(self.posicao),
            'sensores': {
                'frente': 1 if self.deteccoes['frente'] else 0,
                'esquerda': 1 if self.deteccoes['esquerda'] else 0,
                'direita': 1 if self.deteccoes['direita'] else 0
            },
            'direcao': self.direcao
        }
