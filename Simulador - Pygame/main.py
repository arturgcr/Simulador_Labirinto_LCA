# -*- coding: utf-8 -*-
"""
Simulador Pygame com:
- Geração (Prim/Kruskal/Growing-Tree) corrigida e compatível com paredes R/D
- Painel lateral com posição, direção e sensores + barras visuais no robô
- Botão 'Mostrar Caminho Ideal'
- Execução animada: manual | automatico | nn-filter
  -> O planejador selecionado (DFS/BFS/A*/Wavefront) propõe a ação a cada passo
  -> O NN Filter (se carregado) aceita/recusa; tudo é animado passo-a-passo
  -> Mostra overlay da rota proposta pelo planejador no passo corrente
- Log em 'Simulador - Pygame/resultados.csv'
"""

import os, time, csv, random, heapq, json
import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from include.labirinto import Labirinto
from include.robo import Robo, A_FRENTE, A_ESQ, A_DIR, A_TRAS

# ================= UI / Layout =================
LARGURA, ALTURA = 750, 750
LARGURA_INFO = 220     # painel esquerdo (infos/botões)
LARGURA_HP   = 220     # painel direito (parâmetros)
LINHAS, COLUNAS = 25, 25
CELL = min(LARGURA // COLUNAS, ALTURA // LINHAS)

BRANCO=(255,255,255); PRETO=(0,0,0); CINZA=(205,205,205)
AZUL=(50,100,255); AZUL2=(90,140,255); VERDE=(40,180,80); VERM=(230,60,60)
VISITADO_T=(0,160,255,80); FRONTEIRA_T=(255,215,0,120); CAMINHO_T=(150,50,255,130)
IDEAL_T=(255,0,0,110); PROPOSTA_T=(255,215,0,100)
A_NAMES = ['FRENTE','ESQ','DIR','TRAS']

# ================= NN Filter =================
class NNFilter(nn.Module):
    def __init__(self, patch_channels=3, patch_size=9, tab_in=4+1+4+16, hidden=128):
        """
        tab_in:
          - 4 one-hot ação sugerida pelo planejador
          - 1 delta_dist (normalizado)
          - 4 orientação one-hot
          - 16 histórico (k=4 ações one-hot concatenadas)
        """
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
            nn.Linear(feat_cnn+64, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 4)
        )
    def forward(self, patch, tab):
        x1 = self.cnn(patch).flatten(1)
        x2 = self.mlp_tab(tab)
        z = torch.cat([x1,x2], dim=1)
        return self.fc(z)

# ================= Simulador =================
class SimuladorLabirinto:
    def __init__(self):
        pygame.init()
        total_w = LARGURA + LARGURA_INFO + LARGURA_HP
        self.tela = pygame.display.set_mode((total_w, ALTURA))
        pygame.display.set_caption("Labirinto — Busca + Filtro NN")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.font_t = pygame.font.Font(None, 36)

        # estado
        self.alg_geracao = 'prim'                 # prim | kruskal | growing_tree
        self.planejador = 'wavefront'             # dfs | bfs | a* | wavefront
        self.modo_exec = 'manual'                 # manual | automatico | nn-filter
        self.show_waves = True
        self.mostrar_caminho = False

        # mundo
        self.lab = Labirinto(LINHAS, COLUNAS, self.alg_geracao)
        self.robo = Robo(self.lab.inicio, self.lab)
        self.caminho_ideal = self._resolver_ideal()

        # protocolo (animação)
        self.anim_gen = None
        self.anim_path = []
        self.busca_visitados=set()
        self.busca_fronteira=set()
        self.metricas=None
        self.last_decision_info=None  # HUD NN
        self.planner_overlay=[]       # rota proposta no passo corrente

        # resultados
        os.makedirs(os.path.join('Simulador - Pygame','data'), exist_ok=True)
        self.csv_path = os.path.join('Simulador - Pygame','resultados.csv')
        if not os.path.exists(self.csv_path):
            with open(self.csv_path,'w',newline='',encoding='utf-8') as f:
                csv.writer(f).writerow(['timestamp','linhas','colunas','alg_geracao',
                                        'planejador','modo','seed','sucesso','path_len',
                                        'moves','dur_ms','p_sensor_flip','p_slip_stay','p_slip_turn'])

        # UI
        self.button_rects = {}
        self.param_rects = {}
        self.left_scroll=0; self.right_scroll=0
        self.left_h=0; self.right_h=0

        # NN
        self.nn=None; self.nn_conf_threshold=0.50
        self.hist_queue=[np.zeros(4,np.float32) for _ in range(4)]

        # seeds
        self.seed_atual = random.randrange(1,2**31-1)
        random.seed(self.seed_atual); np.random.seed(self.seed_atual)

    # ---------- util ideal ----------
    def _resolver_ideal(self):
        try:
            import networkx as nx
            G=self.lab.get_grafo()
            return nx.shortest_path(G, source=self.lab.inicio, target=self.lab.fim)
        except Exception:
            return []

    # ---------- util NN ----------
    def _nn_load(self, path=None):
        if path is None:
            path = os.path.join('Simulador - Pygame','models','nn_filter.pth')
            if not os.path.exists(path):
                path = os.path.join('models','nn_filter.pth')
        if not os.path.exists(path):
            print(f"[NN] pesos não encontrados: {path}")
            return False
        self.nn = NNFilter()
        sd = torch.load(path, map_location='cpu')
        self.nn.load_state_dict(sd, strict=True)
        self.nn.eval()
        print(f"[NN] carregado: {path}")
        return True

    def _build_features(self):
        patch = self.robo.patch_9x9_triclasse()  # [3,9,9]
        patch_t = torch.from_numpy(patch).unsqueeze(0).float()

        a_sug, delta = self.robo.sugestao_por_planner(self.planejador)
        oh_sug = np.zeros(4,np.float32); oh_sug[a_sug]=1.0
        oh_dir = np.zeros(4,np.float32); oh_dir[self.robo.direcao]=1.0
        hist = np.concatenate(self.hist_queue,axis=0).astype(np.float32)

        tab = np.concatenate([oh_sug, np.array([delta],np.float32), oh_dir, hist], axis=0)
        tab_t = torch.from_numpy(tab).unsqueeze(0).float()
        return patch_t, tab_t, int(a_sug)

    def _nn_decide(self):
        # fallback = planejador selecionado
        a_fallback, _ = self.robo.sugestao_por_planner(self.planejador)
        if self.nn is None:
            # sem pesos -> não deve rodar; função só usada com checagem externa
            return a_fallback, {'conf':0.0, 'fallback':True, 'sug':a_fallback}
        with torch.no_grad():
            patch, tab, sug = self._build_features()
            logits = self.nn(patch, tab)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            a = int(probs.argmax()); conf=float(probs.max())
        fb = conf < self.nn_conf_threshold
        if fb: a = a_fallback
        return a, {'conf':conf, 'fallback':fb, 'sug':a_fallback}

    # ---------- geração/estado ----------
    def _novo_lab(self):
        self.lab = Labirinto(LINHAS, COLUNAS, self.alg_geracao)
        self.robo = Robo(self.lab.inicio, self.lab)
        self.caminho_ideal = self._resolver_ideal()
        self.anim_gen=None; self.anim_path=[]; self.busca_visitados.clear(); self.busca_fronteira.clear()
        self.metricas=None; self.last_decision_info=None
        self.hist_queue=[np.zeros(4,np.float32) for _ in range(4)]
        self.planner_overlay=[]

    def _alternar_alg(self):
        order=['prim','kruskal','growing_tree']
        self.alg_geracao = order[(order.index(self.alg_geracao)+1)%len(order)]
        self._novo_lab()

    def _alternar_planejador(self):
        order=['dfs','bfs','a*','wavefront']
        self.planejador = order[(order.index(self.planejador)+1)%len(order)]

    def _alternar_modo(self):
        order=['manual','automatico','nn-filter']
        self.modo_exec = order[(order.index(self.modo_exec)+1)%len(order)]

    # ---------- helpers de movimento ----------
    def _mover_seguro(self, cmd):
        pos0 = tuple(self.robo.posicao)
        if cmd=='F':
            self.robo.mover('F')
        elif cmd=='B':
            self.robo.mover('B')
        elif cmd=='L':
            self.robo.girar_esquerda()
        elif cmd=='R':
            self.robo.girar_direita()
        if self.metricas and tuple(self.robo.posicao)!=pos0:
            self.metricas['moves']+=1

    # ---------- protocolo de busca (animação) ----------
    def iniciar_protocolo(self):
        self.anim_path=[]; self.busca_visitados.clear(); self.busca_fronteira.clear()
        self.robo.posicao=list(self.lab.inicio); self.robo.direcao=0
        self.metricas={'moves':0,'t0':time.perf_counter()}
        if self.planejador=='dfs':
            self.anim_gen = self._gen_dfs()
        elif self.planejador=='bfs':
            self.anim_gen = self._gen_bfs()
        elif self.planejador in ('a*','aestrela','aestrela*'):
            self.anim_gen = self._gen_astar()
        else:
            self.anim_gen = self._gen_wavefront()

    def _ordered_neighbors(self, u):
        G = self.lab.get_grafo()
        x,y = u
        ordem = [(x,y-1),(x+1,y),(x,y+1),(x-1,y)]
        return [v for v in ordem if v in G and G.has_edge(u,v)]

    def _gen_caminho(self, caminho):
        if not caminho or len(caminho)<2: return
        for i in range(1,len(caminho)):
            x0,y0 = caminho[i-1]; x1,y1=caminho[i]
            dx,dy = x1-x0, y1-y0
            if   dx==1 and dy==0:  desej=1
            elif dx==-1 and dy==0: desej=3
            elif dx==0 and dy==1:  desej=2
            else:                   desej=0
            while self.robo.direcao!=desej:
                self._mover_seguro('R'); yield
            self._mover_seguro('F'); yield

    def _finaliza_anim(self, parent, destino):
        path=[]; cur=destino
        while cur is not None:
            path.append(cur); cur=parent.get(cur)
        path.reverse()
        self.anim_path=path

    def _path_parent(self, parent, a, b):
        def lineage(v):
            seq=[v]
            while parent.get(seq[-1]) is not None: seq.append(parent[seq[-1]])
            return seq
        la=lineage(a); lb=lineage(b); set_lb=set(lb)
        lca=next(v for v in la if v in set_lb)
        ia=la.index(lca); ib=lb.index(lca)
        up=la[:ia+1]; down=list(reversed(lb[:ib]))
        return up+down

    # ----- DFS -----
    def _gen_dfs(self):
        G=self.lab.get_grafo()
        s=self.lab.inicio; t=self.lab.fim
        visited={s}; parent={s:None}; stack=[s]
        while stack:
            u=stack[-1]
            if u==t: self._finaliza_anim(parent,t); return
            nxt=None
            for v in self._ordered_neighbors(u):
                if v not in visited:
                    nxt=v; break
            if nxt is not None:
                yield from self._gen_caminho([u,nxt])
                visited.add(nxt); parent[nxt]=u; stack.append(nxt)
            else:
                pai=parent[u]
                if pai is None: self._finaliza_anim(parent,u); return
                yield from self._gen_caminho([u,pai]); stack.pop()

    # ----- BFS -----
    def _gen_bfs(self):
        from collections import deque
        G=self.lab.get_grafo()
        s=self.lab.inicio; t=self.lab.fim
        q=deque([s]); visited={s}; parent={s:None}
        while q:
            u=q.popleft()
            caminho = self._path_parent(parent, tuple(self.robo.posicao), u)
            yield from self._gen_caminho(caminho)
            if u==t: self._finaliza_anim(parent,t); return
            for v in self._ordered_neighbors(u):
                if v not in visited:
                    visited.add(v); parent[v]=u; q.append(v)
            yield

    # ----- A* -----
    def _gen_astar(self):
        G=self.lab.get_grafo()
        s=self.lab.inicio; t=self.lab.fim
        def h(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
        g={s:0}; parent={s:None}
        openh=[(h(s,t),0,s)]; closed=set()
        while openh:
            _,gc,u=heapq.heappop(openh)
            if u in closed: continue
            closed.add(u)
            caminho=self._path_parent(parent, tuple(self.robo.posicao), u)
            yield from self._gen_caminho(caminho)
            if u==t: self._finaliza_anim(parent,t); return
            for v in self._ordered_neighbors(u):
                cand=gc+1
                if cand < g.get(v,1e9):
                    g[v]=cand; parent[v]=u
                    heapq.heappush(openh,(cand+h(v,t),cand,v))
            yield

    # ----- Wavefront -----
    def _gen_wavefront(self):
        from collections import deque
        G=self.lab.get_grafo()
        s=self.lab.inicio; t=self.lab.fim
        dist={t:0}; q=deque([t])
        self.busca_visitados.clear(); self.busca_fronteira={t}
        while q:
            u=q.popleft(); self.busca_fronteira.discard(u); self.busca_visitados.add(u); yield
            for v in G.neighbors(u):
                if v not in dist:
                    dist[v]=dist[u]+1; q.append(v); self.busca_fronteira.add(v); yield
        if s not in dist: self.busca_visitados.clear(); self.busca_fronteira.clear(); return
        self.busca_visitados.clear(); self.busca_fronteira.clear()
        path=[s]; cur=s
        while cur!=t:
            best=None; bestd=10**9
            for v in G.neighbors(cur):
                if v in dist and dist[v]<bestd:
                    best=v; bestd=dist[v]
            if best is None: break
            yield from self._gen_caminho([cur,best])
            cur=best; path.append(cur)
        self.anim_path=path

    # ---------- execução de política (animação) ----------
    def _gen_executar_politica(self, max_steps=4000):
        self.anim_path=[]; self.robo.posicao=list(self.lab.inicio); self.robo.direcao=0
        trilha=[tuple(self.robo.posicao)]
        steps=0; self.metricas={'moves':0,'t0':time.perf_counter()}
        self.last_decision_info=None; self.planner_overlay=[]
        while steps<max_steps and tuple(self.robo.posicao)!=self.lab.fim:
            # overlay da rota proposta pelo planejador no passo atual
            self.planner_overlay = self.robo.planner_path(self.planejador)

            if self.modo_exec=='automatico':
                a_sug,_ = self.robo.sugestao_por_planner(self.planejador)
                a,info = a_sug, {'conf':1.0,'fallback':False,'sug':a_sug}
            elif self.modo_exec=='nn-filter':
                a, info = self._nn_decide()
            else:
                return
            self.last_decision_info={'a_final':a, **info}

            # histórico para próxima decisão
            hot=np.zeros(4,np.float32); hot[a]=1.0
            self.hist_queue.pop(0); self.hist_queue.append(hot)

            self.robo.apply_action(a)
            pos=tuple(self.robo.posicao)
            if trilha[-1]!=pos: trilha.append(pos)
            steps+=1
            yield
        self.anim_path=trilha

    # ---------- logging ----------
    def _registrar_csv(self, sucesso):
        dur_ms=''; moves=0
        if self.metricas and 't0' in self.metricas:
            dur_ms = int((time.perf_counter()-self.metricas['t0'])*1000)
            moves  = int(self.metricas.get('moves',0))
        path_len = len(self.anim_path)-1 if self.anim_path else -1
        row=[time.strftime('%Y-%m-%d %H:%M:%S'),
             self.lab.linhas, self.lab.colunas, self.alg_geracao,
             self.planejador, self.modo_exec, self.seed_atual,
             int(bool(sucesso)), path_len, moves, dur_ms,
             self.robo.p_sensor_flip, self.robo.p_slip_stay, self.robo.p_slip_turn]
        with open(self.csv_path,'a',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow(row)
        print(f"[LOG] resultados -> {self.csv_path}: {row}")

    # ---------- desenho ----------
    def _draw_maze(self):
        self.tela.fill(BRANCO)
        # paredes internas
        for x,y,d in self.lab.paredes:
            if d=='R':
                pygame.draw.line(self.tela, PRETO, ((x+1)*CELL, y*CELL), ((x+1)*CELL, (y+1)*CELL), 3)
            else:  # 'D'
                pygame.draw.line(self.tela, PRETO, (x*CELL, (y+1)*CELL), ((x+1)*CELL, (y+1)*CELL), 3)
        # borda
        pygame.draw.rect(self.tela, PRETO, (0,0,LARGURA,5))
        pygame.draw.rect(self.tela, PRETO, (0,ALTURA-5,LARGURA,5))
        pygame.draw.rect(self.tela, PRETO, (0,0,5,ALTURA))
        pygame.draw.rect(self.tela, PRETO, (LARGURA-5,0,5,ALTURA))
        # inicio/fim
        pygame.draw.rect(self.tela,(50,120,255),(self.lab.inicio[0]*CELL,self.lab.inicio[1]*CELL,CELL,CELL))
        pygame.draw.rect(self.tela,(255,70,70),(self.lab.fim[0]*CELL,self.lab.fim[1]*CELL,CELL,CELL))

        # overlays
        overlay = pygame.Surface((LARGURA, ALTURA), pygame.SRCALPHA)
        if self.show_waves:
            for (x,y) in self.busca_visitados:
                pygame.draw.rect(overlay, VISITADO_T, (x*CELL+2,y*CELL+2,CELL-4,CELL-4))
            for (x,y) in self.busca_fronteira:
                pygame.draw.rect(overlay, FRONTEIRA_T, (x*CELL+2,y*CELL+2,CELL-4,CELL-4))
        if self.mostrar_caminho and self.caminho_ideal:
            for (x,y) in self.caminho_ideal:
                pygame.draw.rect(overlay, IDEAL_T, (x*CELL+2,y*CELL+2,CELL-4,CELL-4))
        if self.planner_overlay:
            for (x,y) in self.planner_overlay:
                pygame.draw.rect(overlay, PROPOSTA_T, (x*CELL+4,y*CELL+4,CELL-8,CELL-8))
        if self.anim_path:
            for (x,y) in self.anim_path:
                pygame.draw.rect(overlay, CAMINHO_T, (x*CELL+2,y*CELL+2,CELL-4,CELL-4))
        self.tela.blit(overlay,(0,0))

        # robô + barras dos sensores
        self.robo.desenhar(self.tela, CELL)

        # HUD decisão NN / automático
        if self.last_decision_info:
            box=pygame.Surface((LARGURA, 28), pygame.SRCALPHA)
            box.fill((255,255,255,190))
            a_final = A_NAMES[self.last_decision_info.get('a_final',0)]
            sug     = A_NAMES[self.last_decision_info.get('sug',0)]
            conf    = self.last_decision_info.get('conf',0.0)
            fb      = self.last_decision_info.get('fallback',False)
            msg=f"Planner={self.planejador.upper()} | Sug={sug} | NN={a_final} | conf={conf:.2f} | fallback={'SIM' if fb else 'não'}"
            txt=self.font.render(msg,True,(0,0,0))
            box.blit(txt,(8,4))
            self.tela.blit(box,(0,0))

    def _btn(self, surf, rect, label, active=False):
        x,y,w,h = rect
        c = AZUL2 if active else AZUL
        pygame.draw.rect(surf,c,rect,border_radius=8)
        pygame.draw.rect(surf,(255,255,255),rect,2,border_radius=8)
        txt=self.font.render(label,True,BRANCO)
        surf.blit(txt,(x+10,y+(h-txt.get_height())//2))

    def _panel_left(self):
        PAD=12; W=LARGURA_INFO
        panel=pygame.Surface((W,4000), pygame.SRCALPHA); panel.fill(CINZA)
        y=PAD
        panel.blit(self.font_t.render("Informações",True,PRETO),(PAD,y)); y+=36

        # estado/posição
        direc=['Cima','Direita','Baixo','Esquerda'][self.robo.direcao]
        txts=[f"Posição: {tuple(self.robo.posicao)}", f"Direção: {direc}",
              f"Geração: {self.alg_geracao}", f"Planejador: {self.planejador}",
              f"Modo: {self.modo_exec}"]
        for t in txts:
            panel.blit(self.font.render(t,True,PRETO),(PAD,y)); y+=24
        y+=6

        # sensores (ruidosos)
        det=self.robo.detectar_paredes()
        def sensor_line(nome, v):
            color=(200,0,0) if v else (0,150,0)
            label=self.font.render(f"{nome}:",True,PRETO); panel.blit(label,(PAD,y))
            val=self.font.render("PAREDE" if v else "LIVRE", True, color)
            panel.blit(val,(PAD+label.get_width()+8,y)); 
            return y+label.get_height()
        panel.blit(self.font.render("Sensores:",True,PRETO),(PAD,y)); y+=24
        y=sensor_line("Frente",det['frente']); y=sensor_line("Esq",det['esquerda']); y=sensor_line("Dir",det['direita']); y+=8

        # dicas
        for t in ["Setas: mover/girar (modo manual)", "Espaço: iniciar protocolo (busca)", "E: executar política (auto/NN)"]:
            panel.blit(self.font.render(t,True,(60,60,60)),(PAD,y)); y+=22
        y+=6

        # botões
        self.button_rects={}
        def add_btn(label,active=False):
            nonlocal y
            r=pygame.Rect(PAD,y,W-2*PAD,40)
            self._btn(panel,(r.x,r.y,r.w,r.h),label,active); y+=48
            return r
        self.button_rects['novo']=add_btn("Novo Labirinto")
        self.button_rects['alg']=add_btn(f"Geração: {self.alg_geracao}")
        self.button_rects['planejador']=add_btn(f"Planejador: {self.planejador}")
        self.button_rects['modo']=add_btn(f"Modo: {self.modo_exec}")
        self.button_rects['caminho']=add_btn("Mostrar Caminho Ideal", active=self.mostrar_caminho)
        self.button_rects['protocolo']=add_btn("Iniciar Protocolo (busca)")
        self.button_rects['exec']=add_btn("Executar Política")
        self.button_rects['nn']=add_btn("Carregar NN", active=bool(self.nn))
        self.button_rects['toggle']=add_btn("Mostrar Overlays", active=self.show_waves)

        self.left_h=y+PAD
        max_scroll=max(0,self.left_h-ALTURA)
        self.left_scroll=max(0,min(self.left_scroll,max_scroll))
        view=pygame.Rect(0,self.left_scroll,W,ALTURA)
        self.tela.blit(panel,(LARGURA,0),area=view)

    def _panel_right(self):
        PAD=12; W=LARGURA_HP
        panel=pygame.Surface((W,4000), pygame.SRCALPHA); panel.fill((190,190,190))
        y=PAD
        panel.blit(self.font_t.render("Parâmetros",True,PRETO),(PAD,y)); y+=36

        def draw_num(label, key, v, vmin, vmax, step):
            nonlocal y
            lab=self.font.render(label,True,PRETO); panel.blit(lab,(PAD,y)); 
            val=self.font.render(f"{v:.3f}",True,(30,30,120)); panel.blit(val,(PAD+lab.get_width()+8,y))
            y+=24
            bx=W-PAD-22*2-8; minus=pygame.Rect(bx,y,22,24); plus=pygame.Rect(bx+22+8,y,22,24)
            pygame.draw.rect(panel,AZUL,minus,border_radius=6); pygame.draw.rect(panel,AZUL,plus,border_radius=6)
            panel.blit(self.font.render("–",True,BRANCO),(minus.x+7,minus.y+2))
            panel.blit(self.font.render("+",True,BRANCO),(plus.x+7,plus.y+2))
            self.param_rects[('num-',key)]=pygame.Rect(LARGURA+LARGURA_INFO+minus.x, minus.y-self.right_scroll, minus.w, minus.h)
            self.param_rects[('num+',key)]=pygame.Rect(LARGURA+LARGURA_INFO+plus.x, plus.y-self.right_scroll, plus.w, plus.h)
            y+=30

        panel.blit(self.font.render("Ruído de sensores/ação:",True,PRETO),(PAD,y)); y+=24
        draw_num("p_sensor_flip","p_sensor_flip", self.robo.p_sensor_flip, 0.0, 0.6, 0.01)
        draw_num("p_slip_stay","p_slip_stay", self.robo.p_slip_stay, 0.0, 0.8, 0.01)
        draw_num("p_slip_turn","p_slip_turn", self.robo.p_slip_turn, 0.0, 0.8, 0.01)

        self.right_h=y+PAD
        max_scroll=max(0,self.right_h-ALTURA)
        self.right_scroll=max(0,min(self.right_scroll,max_scroll))
        view=pygame.Rect(0,self.right_scroll,W,ALTURA)
        self.tela.blit(panel,(LARGURA+LARGURA_INFO,0),area=view)

        if self.right_h>ALTURA:
            bar_w=6; base_x=LARGURA+LARGURA_INFO+W-bar_w-3
            ratio=ALTURA/self.right_h; bar_h=max(30,int(ALTURA*ratio))
            bar_y=int((ALTURA-bar_h)*(self.right_scroll/(self.right_h-ALTURA)))
            pygame.draw.rect(self.tela,(180,180,180),(base_x,3,bar_w,ALTURA-6),border_radius=3)
            pygame.draw.rect(self.tela,(120,120,120),(base_x,bar_y+3,bar_w,bar_h),border_radius=3)

    # ---------- eventos ----------
    def _click_left(self, pos):
        if not self.button_rects: return
        if self.button_rects['novo'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self._novo_lab()
        elif self.button_rects['alg'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self._alternar_alg()
        elif self.button_rects['planejador'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self._alternar_planejador()
        elif self.button_rects['modo'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self._alternar_modo()
        elif self.button_rects['caminho'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self.mostrar_caminho = not self.mostrar_caminho
        elif self.button_rects['protocolo'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self.iniciar_protocolo()
        elif self.button_rects['exec'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            if self.modo_exec=='nn-filter' and self.nn is None:
                print("[NN] Nenhum modelo carregado. Use 'Carregar NN' antes de executar.")
                return
            self.anim_gen=self._gen_executar_politica()
        elif self.button_rects['nn'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self._nn_load()
        elif self.button_rects['toggle'].move(LARGURA, -self.left_scroll).collidepoint(pos):
            self.show_waves=not self.show_waves

    def _click_right(self, pos):
        for (kind,key),r in list(self.param_rects.items()):
            if r.collidepoint(pos):
                mult=10 if (pygame.key.get_mods() & pygame.KMOD_SHIFT) else 1
                if   key=='p_sensor_flip':
                    step=0.01*mult; self.robo.p_sensor_flip=max(0.0,min(0.6,self.robo.p_sensor_flip + (step if kind=='num+' else -step)))
                elif key=='p_slip_stay':
                    step=0.01*mult; self.robo.p_slip_stay=max(0.0,min(0.8,self.robo.p_slip_stay + (step if kind=='num+' else -step)))
                elif key=='p_slip_turn':
                    step=0.01*mult; self.robo.p_slip_turn=max(0.0,min(0.8,self.robo.p_slip_turn + (step if kind=='num+' else -step)))
                break

    def _handle_events(self):
        for ev in pygame.event.get():
            if ev.type==pygame.QUIT:
                return False
            elif ev.type==pygame.KEYDOWN:
                if self.modo_exec=='manual':
                    if ev.key==pygame.K_LEFT: self.robo.girar_esquerda()
                    elif ev.key==pygame.K_RIGHT: self.robo.girar_direita()
                    elif ev.key==pygame.K_UP: self._mover_seguro('F')
                    elif ev.key==pygame.K_DOWN: self._mover_seguro('B')
                if ev.key==pygame.K_SPACE: self.iniciar_protocolo()
                if ev.key==pygame.K_e:
                    if self.modo_exec=='nn-filter' and self.nn is None:
                        print("[NN] Nenhum modelo carregado. Use 'Carregar NN' antes de executar.")
                    else:
                        self.anim_gen=self._gen_executar_politica()
            elif ev.type==pygame.MOUSEBUTTONDOWN:
                x,y=pygame.mouse.get_pos()
                if ev.button==1:
                    if LARGURA < x < LARGURA+LARGURA_INFO: self._click_left((x,y))
                    elif x >= LARGURA+LARGURA_INFO: self._click_right((x,y))
                elif ev.button in (4,5):
                    delta = -40 if ev.button==4 else 40
                    x,y=pygame.mouse.get_pos()
                    if LARGURA < x < LARGURA+LARGURA_INFO:
                        self.left_scroll=max(0,min(max(0,self.left_h-ALTURA), self.left_scroll+delta))
                    elif x >= LARGURA+LARGURA_INFO:
                        self.right_scroll=max(0,min(max(0,self.right_h-ALTURA), self.right_scroll+delta))
            elif ev.type==pygame.MOUSEWHEEL:
                delta=-ev.y*40
                x,y=pygame.mouse.get_pos()
                if LARGURA < x < LARGURA+LARGURA_INFO:
                    self.left_scroll=max(0,min(max(0,self.left_h-ALTURA), self.left_scroll+delta))
                elif x >= LARGURA+LARGURA_INFO:
                    self.right_scroll=max(0,min(max(0,self.right_h-ALTURA), self.right_scroll+delta))
        return True

    # ---------- loop principal ----------
    def run(self):
        running=True
        while running:
            running = self._handle_events()

            if self.anim_gen is not None:
                finished=False
                try:
                    for _ in range(6):
                        next(self.anim_gen)
                except StopIteration:
                    finished=True
                    self.anim_gen=None
                if finished:
                    sucesso = bool(self.anim_path) and self.anim_path[-1]==self.lab.fim
                    self._registrar_csv(sucesso)

            self._draw_maze()
            self._panel_left()
            self._panel_right()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()

if __name__=="__main__":
    SimuladorLabirinto().run()
