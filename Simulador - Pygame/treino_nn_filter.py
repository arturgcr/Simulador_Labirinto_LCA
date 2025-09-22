# -*- coding: utf-8 -*-
"""
treino_nn_filter.py — Treina a rede NNFilter (CPU) usando professor Wavefront (no grafo “verdade”).
Gera: Simulador - Pygame/models/nn_filter.pth

Exemplo:
  python "Simulador - Pygame/treino_nn_filter.py" --episodes 60 --n 15 --epochs 8 --seed 1337 ^
      --p_sensor_flip 0.45 --p_slip_stay 0.40 --p_slip_turn 0.25
"""
import os, argparse, random, time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from include.labirinto import Labirinto

# ---------- Constantes de ação e direção ----------
A_F, A_L, A_R, A_B = 0, 1, 2, 3
DIRS = [(0,-1),(1,0),(0,1),(-1,0)]  # N, E, S, W

def neighbor_in_dir(pos, d):
    x,y = pos; dx,dy = DIRS[d]
    return (x+dx, y+dy)

# ---------- Helpers do labirinto/roteamento ----------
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

def is_edge(G, a, b):
    try:
        return (a in G) and (b in G) and G.has_edge(a,b)
    except Exception:
        return False

def bfs_dist_from_goal(G, goal):
    from collections import deque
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

def wavefront_next(G, cur, goal):
    dist = bfs_dist_from_goal(G, goal)
    if cur not in dist:
        return cur
    bestd = dist[cur]; best = cur
    for v in list(G.neighbors(cur)):
        if v in dist and dist[v] < bestd:
            bestd = dist[v]; best = v
    return best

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

# ---------- Sensores & Slip (novo: deriva lateral) ----------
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
      - turn: se comando era F -> faz passo lateral (F para esquerda/direita).
              se comando era L/R -> pode “derrapar” para frente (pequeno avanço).
              demais casos executa ação normal.
      - sem slip: executa ação.
    Colide quando tenta mover para célula inválida.
    """
    r = rng.random()
    if r < p_slip_stay:
        return pos, d, False

    if r < p_slip_stay + p_slip_turn:
        # evento de slip “turn-like”
        if a_cmd == A_F:
            # deriva lateral (F para esquerda/direita)
            side = (d-1)%4 if (rng.random()<0.5) else (d+1)%4
            nxt = neighbor_in_dir(pos, side)
            if not is_edge(G, pos, nxt):
                return pos, d, True
            # mantém heading original (d)
            return nxt, d, False
        elif a_cmd in (A_L, A_R):
            # giros “escorregam” num pequeno avanço à frente
            fwd = neighbor_in_dir(pos, d)
            if not is_edge(G, pos, fwd):
                return pos, d, True
            return fwd, d, False
        # A_B ou outros: cai para execução normal mais abaixo

    # sem slip “turn-like”: executa ação pretendida
    if a_cmd == A_L:
        return pos, (d-1)%4, False
    if a_cmd == A_R:
        return pos, (d+1)%4, False
    if a_cmd == A_F:
        nxt = neighbor_in_dir(pos, d)
        if not is_edge(G, pos, nxt):
            return pos, d, True
        return nxt, d, False
    if a_cmd == A_B:
        back=(d+2)%4
        nxt=neighbor_in_dir(pos, back)
        if not is_edge(G,pos,nxt):
            return pos, d, True
        return nxt, d, False
    return pos, d, False

# ---------- Patch local 9x9 (3 canais: livre, parede, desconhecido=0) ----------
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

# ---------- Modelo NN (MESMO do benchmark: Dropout é o índice 2) ----------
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
    def forward(self, p, t):
        x1=self.cnn(p).flatten(1); x2=self.mlp_tab(t)
        return self.fc(torch.cat([x1,x2],dim=1))

# ---------- Features (compatíveis com benchmark: TAB = 25D) ----------
def build_features(G, cur, d, goal, hist_queue, rng, p_sensor_flip):
    nxt = wavefront_next(G, cur, goal)             # professor
    a_sug = action_to_face(d, cur, nxt)            # rótulo
    oh_sug = np.eye(4, dtype=np.float32)[a_sug]

    dist = bfs_dist_from_goal(G, goal)
    delta = float(dist.get(cur,0) - dist.get(nxt,0))
    # normaliza delta (clamp +/-3)
    delta_n = np.clip(delta, -3.0, 3.0)/3.0

    oh_dir = np.eye(4, dtype=np.float32)[d]
    hist = np.concatenate(list(hist_queue), axis=0).astype(np.float32)

    tab = np.concatenate([oh_sug, [delta_n], oh_dir, hist], axis=0)  # 4 + 1 + 4 + 16 = 25
    P = patch_from_graph(G, cur, size=9)
    # sensores ruidosos (apenas para coletar próximo estado com slip coerente)
    sensors = read_noisy_sensors_from_graph(G, cur, d, p_sensor_flip, rng)
    return P, tab, a_sug, sensors

# ---------- Coleta offline ----------
def collect(episodes=60, n=15, seed=1337, max_steps=1200,
            p_sensor_flip=0.45, p_slip_stay=0.40, p_slip_turn=0.25):
    rng = random.Random(seed)
    xs_p=[]; xs_t=[]; ys=[]
    gens = ['prim','kruskal','growingtree']

    for ep in range(episodes):
        lab = Labirinto(n,n, algoritmo=rng.choice(gens))
        G, start, goal = extract_graph_start_goal(lab)
        cur = start; d = 0
        hist = deque([np.zeros(4,np.float32) for _ in range(4)], maxlen=4)

        steps=0
        while steps<max_steps and cur!=goal:
            P,tab,y,_ = build_features(G, cur, d, goal, hist, rng, p_sensor_flip)
            xs_p.append(P); xs_t.append(tab); ys.append(y)

            # Executa AÇÃO (com slip realista) para diversificar estados
            pos2, d2, _ = apply_action_with_slip(
                G, cur, d, y, rng, p_slip_stay, p_slip_turn
            )
            hist.append(np.eye(4, dtype=np.float32)[y])
            cur, d = pos2, d2
            steps+=1

    Xp=np.stack(xs_p,0).astype(np.float32)   # [N,3,9,9]
    Xt=np.stack(xs_t,0).astype(np.float32)   # [N,25]
    y =np.array(ys,np.int64)
    return Xp,Xt,y

# ---------- Treino ----------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--episodes',type=int,default=60)
    ap.add_argument('--n',type=int,default=15)
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--seed',type=int,default=1337)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--p_sensor_flip',type=float,default=0.45)
    ap.add_argument('--p_slip_stay', type=float,default=0.40)
    ap.add_argument('--p_slip_turn', type=float,default=0.25)
    args=ap.parse_args()

    out_dir=os.path.join('Simulador - Pygame','models')
    os.makedirs(out_dir,exist_ok=True)
    out_path=os.path.join(out_dir,'nn_filter.pth')

    print("[coleta] gerando dataset...")
    Xp,Xt,y = collect(args.episodes, args.n, args.seed,
                      p_sensor_flip=args.p_sensor_flip,
                      p_slip_stay=args.p_slip_stay,
                      p_slip_turn=args.p_slip_turn)
    print(f"[coleta] N={len(y)}")

    device=torch.device('cpu')
    model=NNFilter().to(device)
    opt=optim.Adam(model.parameters(), lr=1e-3)
    cel=nn.CrossEntropyLoss()

    N=len(y); idx=np.arange(N); np.random.shuffle(idx)
    k=int(0.9*N); tr,va=idx[:k], idx[k:]

    def loader(sel):
        for i in range(0,len(sel),args.batch):
            j=sel[i:i+args.batch]
            yield (torch.from_numpy(Xp[j]).to(device),
                   torch.from_numpy(Xt[j]).to(device),
                   torch.from_numpy(y[j]).to(device))

    best=1e9; best_sd=None
    for ep in range(1,args.epochs+1):
        model.train(); tl=0.0; tc=0
        for pb,tb,yb in loader(tr):
            opt.zero_grad()
            logits=model(pb,tb)
            loss=cel(logits,yb)
            loss.backward(); opt.step()
            tl+=float(loss.item())*len(yb); tc+=len(yb)
        tl/=max(1,tc)

        model.eval(); vl=0.0; vc=0
        with torch.no_grad():
            for pb,tb,yb in loader(va):
                loss=cel(model(pb,tb), yb)
                vl+=float(loss.item())*len(yb); vc+=len(yb)
        vl/=max(1,vc)
        print(f"[ep {ep:02d}] train={tl:.4f} val={vl:.4f}")
        if vl<best:
            best=vl; best_sd={k:v.cpu() for k,v in model.state_dict().items()}

    if best_sd is None: best_sd=model.state_dict()
    torch.save(best_sd, out_path)
    print(f"[salvo] {out_path}")

if __name__=="__main__":
    main()
