# -*- coding: utf-8 -*-
"""
Benchmark planners (BFS/DFS/A*/Wavefront) com e sem NN-filter.
- Mesma seed/maze para on/off.
- Sensores com ruído + slip REALISTA (deriva lateral em F, drift em giros).
- NN: CNN+MLP (mesma arquitetura do treino), máscara de segurança (sensor frontal)
  e fallback por confiança (--conf_min).
CSV:
  generator,seed,n,planner,nn_filter,nn_status,p_sensor,p_slip_stay,p_slip_turn,
  success,steps,cells_moved,collisions,path_len_opt,conf_min,dur_ms
"""
import argparse, csv, os, time, random
from collections import deque
import numpy as np

# Torch opcional
try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:
    torch = None
    nn = None
    TORCH_OK = False

from include.labirinto import Labirinto

# -------- util --------
A_F, A_L, A_R, A_B = 0, 1, 2, 3
DIRS = [(0,-1),(1,0),(0,1),(-1,0)]  # N, E, S, W

def neighbor_in_dir(pos, d):
    x,y = pos; dx,dy = DIRS[d]
    return (x+dx, y+dy)

def is_edge(G, a, b):
    try:
        return (a in G) and (b in G) and G.has_edge(a,b)
    except Exception:
        return False

def extract_graph_start_goal(lab):
    G = None
    if hasattr(lab, "get_grafo"):
        try: G = lab.get_grafo()
        except Exception: G = None
    if G is None and hasattr(lab, "labirinto"):
        G = getattr(lab, "labirinto")
    if G is None:
        raise RuntimeError("Labirinto sem grafo (get_grafo()/.labirinto).")
    s = lab.get_inicio() if hasattr(lab,"get_inicio") else lab.inicio
    t = lab.get_fim()    if hasattr(lab,"get_fim")    else lab.fim
    return G, tuple(s), tuple(t)

def bfs_dist_from_goal(G, goal):
    dist = {goal: 0}
    q = deque([goal])
    while q:
        u = q.popleft()
        nbrs = list(G.neighbors(u)); nbrs.sort()
        for v in nbrs:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist

def shortest_path_len(G, s, t):
    if s == t: return 0
    seen = {s}
    q = deque([(s,0)])
    while q:
        u,d = q.popleft()
        nbrs = list(G.neighbors(u)); nbrs.sort()
        for v in nbrs:
            if v in seen: continue
            if v == t: return d+1
            seen.add(v); q.append((v,d+1))
    return -1

def action_to_face(cur_dir, cur_pos, nxt_pos):
    if nxt_pos == cur_pos:
        return A_L
    x0,y0 = cur_pos; x1,y1 = nxt_pos
    if   x1 == x0+1 and y1 == y0:   want = 1  # Leste
    elif x1 == x0-1 and y1 == y0:   want = 3  # Oeste
    elif x1 == x0   and y1 == y0+1: want = 2  # Sul
    elif x1 == x0   and y1 == y0-1: want = 0  # Norte
    else:                           want = cur_dir
    delta = (want - cur_dir) % 4
    if   delta == 0: return A_F
    elif delta == 1: return A_R
    elif delta == 3: return A_L
    else:            return A_L

def planner_next_cell(G, s, t, name):
    import heapq
    def _path_next(algo):
        if s == t: return s
        parent = {s: None}
        if algo=="dfs":
            stack=[(s,None)]; seen=set()
            while stack:
                u,p = stack.pop()
                if u in seen: continue
                seen.add(u)
                if p is not None: parent[u]=p
                if u==t: break
                nbrs=list(G.neighbors(u)); nbrs.sort(reverse=True)
                for v in nbrs:
                    if v not in seen: stack.append((v,u))
        elif algo=="bfs":
            dq=deque([s]); seen={s}
            while dq:
                u=dq.popleft()
                if u==t: break
                nbrs=list(G.neighbors(u)); nbrs.sort()
                for v in nbrs:
                    if v in seen: continue
                    seen.add(v); parent[v]=u; dq.append(v)
        else: # astar
            def h(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
            g={s:0}; heap=[(h(s,t),0,s)]; closed=set()
            while heap:
                f, gc, u = heapq.heappop(heap)
                if u in closed: continue
                closed.add(u)
                if u==t: break
                nbrs=list(G.neighbors(u)); nbrs.sort()
                for v in nbrs:
                    tent=gc+1
                    if tent<g.get(v,1e9):
                        g[v]=tent; parent[v]=u
                        heapq.heappush(heap,(tent+h(v,t),tent,v))
        if t not in parent:
            cand=list(G.neighbors(s))
            if not cand: return s
            cand.sort(key=lambda v: abs(v[0]-t[0])+abs(v[1]-t[1]))
            return cand[0]
        cur=t; path=[cur]
        while parent[cur] is not None:
            cur=parent[cur]; path.append(cur)
        path.reverse()
        return path[1] if len(path)>=2 else s
    if name=="wavefront":
        dist=bfs_dist_from_goal(G,t)
        bestd=dist.get(s,1e9); best=s
        for v in list(G.neighbors(s)):
            d=dist.get(v,1e9)
            if d<bestd: bestd=d; best=v
        return best
    if name in ("bfs","dfs","astar"):
        return _path_next(name)
    return _path_next("bfs")

# -------- sensores e slip (NOVO) --------
def read_noisy_sensors_from_graph(G, pos, d, p_flip, rng):
    fwd = neighbor_in_dir(pos, d)
    lef = neighbor_in_dir(pos, (d-1)%4)
    rig = neighbor_in_dir(pos, (d+1)%4)
    f = 1 if not is_edge(G, pos, fwd) else 0
    l = 1 if not is_edge(G, pos, lef) else 0
    r = 1 if not is_edge(G, pos, rig) else 0
    if rng.random() < p_flip: f = 1 - f
    if rng.random() < p_flip: l = 1 - l
    if rng.random() < p_flip: r = 1 - r
    return f,l,r

def apply_action_with_slip(G, pos, d, a_cmd, rng, p_slip_stay, p_slip_turn):
    """
    Slip realista:
      - stay: fica parado (sem colisão).
      - turn: se a_cmd==F -> passo lateral (F para esquerda/direita).
              se a_cmd in {L,R} -> drift para frente.
      - sem slip: executa ação.
    Colisão: quando tenta mover para célula inválida.
    """
    r = rng.random()
    if r < p_slip_stay:
        return pos, d, False

    if r < p_slip_stay + p_slip_turn:
        if a_cmd == A_F:
            side = (d-1)%4 if (rng.random()<0.5) else (d+1)%4
            nxt = neighbor_in_dir(pos, side)
            if not is_edge(G, pos, nxt):
                return pos, d, True
            return nxt, d, False
        elif a_cmd in (A_L, A_R):
            fwd = neighbor_in_dir(pos, d)
            if not is_edge(G, pos, fwd):
                return pos, d, True
            return fwd, d, False
        # A_B -> cai no bloco normal

    # sem slip “turn-like”: executa ação pretendida
    if a_cmd == A_L: return pos, (d-1)%4, False
    if a_cmd == A_R: return pos, (d+1)%4, False
    if a_cmd == A_F:
        nxt = neighbor_in_dir(pos, d)
        if not is_edge(G, pos, nxt): return pos, d, True
        return nxt, d, False
    if a_cmd == A_B:
        back=(d+2)%4; nxt=neighbor_in_dir(pos, back)
        if not is_edge(G,pos,nxt): return pos, d, True
        return nxt, d, False
    return pos, d, False

def patch_from_graph(G, pos, size=9):
    half=size//2
    nodes = set(G.nodes())
    C = np.zeros((3,size,size), np.float32)
    for j,dy in enumerate(range(-half,half+1)):
        for i,dx in enumerate(range(-half,half+1)):
            w=(pos[0]+dx, pos[1]+dy)
            if w in nodes: C[0,j,i]=1.0
            else:          C[1,j,i]=1.0
    return C

# -------- NN --------
if TORCH_OK:
    class NNFilter(nn.Module):
        def __init__(self, patch_channels=3, patch_size=9, tab_in=4+1+4+16, hidden=128):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(patch_channels,16,3,padding=1), nn.ReLU(),
                nn.Conv2d(16,32,3,padding=1), nn.ReLU(),
            )
            feat_cnn = 32*patch_size*patch_size
            self.mlp_tab = nn.Sequential(
                nn.Linear(tab_in,64), nn.ReLU(),
                nn.Linear(64,64), nn.ReLU()
            )
            self.fc = nn.Sequential(
                nn.Linear(feat_cnn+64, hidden), nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, 4)
            )
        def forward(self, patch, tab):
            x1 = self.cnn(patch).flatten(1)
            x2 = self.mlp_tab(tab)
            return self.fc(torch.cat([x1, x2], dim=1))
else:
    class NNFilter: pass

def load_nn(weights_path):
    if (not TORCH_OK) or (not weights_path) or (not os.path.exists(weights_path)):
        return None, "missing"
    try:
        model = NNFilter()
        sd = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(sd, strict=True)
        model.eval()
        print(f"[NN] Pesos carregados: {weights_path}")
        return model, "ok"
    except Exception as e:
        print(f"[WARN] Falha ao carregar pesos '{weights_path}': {e}")
        return None, "error"

def bfs_dist_from_goal_cached(G, goal):
    return bfs_dist_from_goal(G, goal)

def build_features(G, cur, d, goal, hist_deque, rng, p_sensor_flip):
    nxt_pl = planner_next_cell(G, cur, goal, "wavefront")
    a_sug  = action_to_face(d, cur, nxt_pl)
    oh_sug = np.eye(4, dtype=np.float32)[a_sug]
    dist = bfs_dist_from_goal_cached(G, goal)
    delta = float(dist.get(cur,0) - dist.get(nxt_pl,0))
    delta_n = np.clip(delta, -3.0, 3.0)/3.0
    oh_dir = np.eye(4, dtype=np.float32)[d]
    hist_vec = np.concatenate(list(hist_deque), axis=0).astype(np.float32)
    tab = np.concatenate([oh_sug, [delta_n], oh_dir, hist_vec], axis=0)  # 25D
    P = patch_from_graph(G, cur, size=9)
    f,l,r = read_noisy_sensors_from_graph(G, cur, d, p_sensor_flip, rng)
    return P, tab, a_sug, (f,l,r)

def nn_decide(model, P, tab, sensors, conf_min=0.7):
    if model is None:
        return None, 0.0
    with torch.no_grad():
        pt = torch.from_numpy(P[None,...]).float()
        tt = torch.from_numpy(tab[None,...]).float()
        logits = model(pt, tt)[0]
        f,l,r = sensors
        if f==1: logits[A_F] -= 10.0
        probs = torch.softmax(logits, dim=0)
        a = int(probs.argmax().item())
        conf = float(probs.max().item())
        if conf < conf_min:
            return None, conf
        return a, conf

# -------- episódio --------
def run_episode(lab, planner_name, use_nn, model, seed, noise, conf_min=0.7, max_steps=4000):
    rng = random.Random(seed)
    G, start, goal = extract_graph_start_goal(lab)

    cur = start; d = 0
    steps = 0; cells_moved = 0; collisions = 0
    t0 = time.perf_counter()
    path_len_opt = shortest_path_len(G, start, goal)

    hist = deque([np.zeros(4,np.float32) for _ in range(4)], maxlen=4)

    for _ in range(max_steps):
        if cur == goal: break

        # planner proximo nó
        nxt_pl = planner_next_cell(G, cur, goal, planner_name)
        a_planner = action_to_face(d, cur, nxt_pl)

        # features para NN + sensores para máscara
        P, tab, _y_teacher, sensors = build_features(
            G, cur, d, goal, hist, rng, noise["p_sensor_flip"]
        )

        a_final = a_planner
        if use_nn:
            a_nn, conf = nn_decide(model, P, tab, sensors, conf_min=conf_min)
            if a_nn is not None:
                a_final = a_nn

        cur2, d2, hit = apply_action_with_slip(
            G, cur, d, a_final, rng, noise["p_slip_stay"], noise["p_slip_turn"]
        )
        if hit: collisions += 1
        if cur2 != cur: cells_moved += 1

        # histórico da ação final (one-hot)
        hist.append(np.eye(4, dtype=np.float32)[a_final])

        cur, d = cur2, d2
        steps += 1

    dur_ms = int((time.perf_counter() - t0)*1000)
    success = int(cur == goal)
    return {
        "success": success, "steps": steps, "cells_moved": cells_moved,
        "collisions": collisions, "path_len_opt": path_len_opt, "dur_ms": dur_ms
    }

# -------- main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", type=str, default="benchmarks.csv")
    ap.add_argument("--weights", type=str, default=os.path.join("Simulador - Pygame","models","nn_filter.pth"))
    ap.add_argument("--max_steps", type=int, default=4000)
    ap.add_argument("--p_sensor_flip", type=float, default=0.45)
    ap.add_argument("--p_slip_stay",  type=float, default=0.40)
    ap.add_argument("--p_slip_turn",  type=float, default=0.25)
    ap.add_argument("--conf_min", type=float, default=0.70)
    args = ap.parse_args()

    random.seed(args.seed)
    noise = {"p_sensor_flip":args.p_sensor_flip, "p_slip_stay":args.p_slip_stay, "p_slip_turn":args.p_slip_turn}

    model, nn_status = load_nn(args.weights)
    if model is None:
        print("[INFO] Sem pesos da NN ou falha no carregamento — 'on' usará apenas máscara + fallback por confiança.")

    planners = ["bfs","dfs","astar","wavefront"]
    gens = ["prim","kruskal","growingtree"]

    out_exists = os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if not out_exists:
            w.writerow(["generator","seed","n","planner","nn_filter","nn_status",
                        "p_sensor","p_slip_stay","p_slip_turn",
                        "success","steps","cells_moved","collisions","path_len_opt","conf_min","dur_ms"])

        for gen in gens:
            lab = Labirinto(args.n, args.n, algoritmo=gen)
            print(f"\n=== GERADOR: {gen} | seed={args.seed} | N={args.n} ===")
            for pl in planners:
                r_off = run_episode(lab, pl, False, model, args.seed, noise, args.conf_min, args.max_steps)
                r_on  = run_episode(lab, pl, True,  model, args.seed, noise, args.conf_min, args.max_steps)

                w.writerow([gen, args.seed, args.n, pl, "off", nn_status,
                            args.p_sensor_flip, args.p_slip_stay, args.p_slip_turn,
                            r_off["success"], r_off["steps"], r_off["cells_moved"], r_off["collisions"],
                            r_off["path_len_opt"], args.conf_min, r_off["dur_ms"]])
                w.writerow([gen, args.seed, args.n, pl, "on", nn_status,
                            args.p_sensor_flip, args.p_slip_stay, args.p_slip_turn,
                            r_on["success"], r_on["steps"], r_on["cells_moved"], r_on["collisions"],
                            r_on["path_len_opt"], args.conf_min, r_on["dur_ms"]])

                print(f"{pl:10s} | off: steps={r_off['steps']:4d} col={r_off['collisions']:3d} "
                      f"| on: steps={r_on['steps']:4d} col={r_on['collisions']:3d} "
                      f"| path*={r_off['path_len_opt']}")

    print(f"\n[OK] Resultados em: {args.out}")

if __name__ == "__main__":
    main()
