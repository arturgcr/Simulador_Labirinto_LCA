# -*- coding: utf-8 -*-
"""
Robô com:
- Sensores ruidosos (flip)
- Slip (stay/turn) ao avançar
- Patch 9x9 tri-classe para NN
- Propostas de ação via planners (DFS/BFS/A*/Wavefront)
- Desenho do robô com SETA e BARRAS DE SENSORES (linhas)
"""

import random, heapq, math
import numpy as np
import pygame

A_FRENTE=0; A_ESQ=1; A_DIR=2; A_TRAS=3

class Robo:
    def __init__(self, inicio, labirinto):
        self.posicao=list(inicio)
        self.labirinto=labirinto
        self.direcao=0  # 0:cima 1:dir 2:baixo 3:esq

        # ruído (ajustáveis na UI)
        self.p_sensor_flip=0.10   # flip de leitura (parede<->livre)
        self.p_slip_stay=0.08     # chance de ficar ao tentar ir pra frente
        self.p_slip_turn=0.05     # chance de virar aleatório ao tentar ir pra frente

        # visual
        self.cor=(220,120,245); self.cor_seta=(0,0,0); self.cor_sensor=(0,180,0)

        self._dist=None  # cache wavefront

    # ---------- conectividade/bloqueio ----------
    def _blocked(self, a, b):
        G=self.labirinto.get_grafo()
        return not (a in G and b in G and G.has_edge(a,b))

    # ---------- sensores ----------
    def detectar_paredes(self):
        x,y=self.posicao; d=self.direcao
        neigh=[(x,y-1),(x+1,y),(x,y+1),(x-1,y)]
        fr=neigh[d]; lf=neigh[(d-1)%4]; rg=neigh[(d+1)%4]
        det={'frente': self._blocked((x,y),fr),
             'esquerda': self._blocked((x,y),lf),
             'direita': self._blocked((x,y),rg)}
        def flip(b): return (not b) if random.random()<self.p_sensor_flip else b
        return {k:flip(v) for k,v in det.items()}

    # ---------- patch 9x9 tri-classe ----------
    def patch_9x9_triclasse(self, size=9):
        assert size%2==1
        r=size//2; x0,y0=self.posicao
        G=self.labirinto.get_grafo()
        known=set([(x0,y0)])
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            u=(x0,y0); v=(x0+dx,y0+dy)
            if u in G and v in G: known.add(v)
        wall=np.zeros((size,size),np.float32); free=np.zeros((size,size),np.float32); unk=np.ones((size,size),np.float32)
        for dy in range(-r,r+1):
            for dx in range(-r,r+1):
                gx,gy=x0+dx,y0+dy; ix,iy=dx+r,dy+r
                if (gx,gy)==(x0,y0):
                    free[iy,ix]=1.0; unk[iy,ix]=0.0
                elif (gx,gy) in known:
                    unk[iy,ix]=0.0
                    if not ((gx,gy) in G): wall[iy,ix]=1.0
                    else: free[iy,ix]=1.0
        return np.stack([wall,free,unk],axis=0)

    # ---------- movimento ----------
    def girar_esquerda(self): self.direcao=(self.direcao-1)%4
    def girar_direita(self):  self.direcao=(self.direcao+1)%4

    def mover(self, cmd):
        x,y=self.posicao
        dx,dy=[(0,-1),(1,0),(0,1),(-1,0)][self.direcao]
        if cmd in ('F','FRENTE'):
            a=(x,y); b=(x+dx,y+dy)
            if self._blocked(a,b): return
            self.posicao=[x+dx,y+dy]
        elif cmd in ('B','TRAS'):
            a=(x,y); b=(x-dx,y-dy)
            if self._blocked(a,b): return
            self.posicao=[x-dx,y-dy]
        elif cmd=='L':
            self.girar_esquerda()
        elif cmd=='R':
            self.girar_direita()

    def apply_action(self, a):
        eff=a
        if a==A_FRENTE:
            r=random.random()
            if r<self.p_slip_stay:
                eff=None
            elif r<self.p_slip_stay+self.p_slip_turn:
                eff=A_ESQ if random.random()<0.5 else A_DIR
        if eff is None: return
        if eff==A_ESQ: self.girar_esquerda()
        elif eff==A_DIR: self.girar_direita()
        elif eff==A_FRENTE: self.mover('F')
        else: self.mover('B')

    # ---------- helpers planners ----------
    def _wf_dist(self):
        if self._dist is None:
            self._dist = self.labirinto.wavefront_dist()
        return self._dist

    def _desired_to_action(self, desired_dir):
        delta=(desired_dir-self.direcao)%4
        if   delta==0: return A_FRENTE
        elif delta==1: return A_DIR
        elif delta==3: return A_ESQ
        else: return A_ESQ  # gira 180° em dois passos

    def _first_step_of_path(self, path):
        if not path or len(path)<2:
            return A_ESQ, 0.0
        cur=path[0]; nxt=path[1]
        x0,y0=cur; x1,y1=nxt
        if   (x1==x0+1 and y1==y0): desired=1
        elif (x1==x0-1 and y1==y0): desired=3
        elif (x1==x0 and y1==y0+1): desired=2
        else: desired=0
        a=self._desired_to_action(desired)
        dist=self._wf_dist()
        dcur=dist.get(cur, abs(self.labirinto.fim[0]-x0)+abs(self.labirinto.fim[1]-y0))
        dnxt=dist.get(nxt, abs(self.labirinto.fim[0]-x1)+abs(self.labirinto.fim[1]-y1))
        dd=max(0.0, float(dcur-dnxt)); dd=min(1.0, dd/1.0)
        return a, dd

    def _path_bfs(self, start, goal):
        try:
            import networkx as nx
            G=self.labirinto.get_grafo()
            return nx.shortest_path(G, source=start, target=goal)
        except Exception:
            return [start]

    def _path_astar(self, start, goal):
        G=self.labirinto.get_grafo()
        def h(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
        g={start:0}; parent={start:None}
        openh=[(h(start,goal),0,start)]; closed=set()
        while openh:
            _,gc,u=heapq.heappop(openh)
            if u in closed: continue
            closed.add(u)
            if u==goal:
                path=[]; cur=u
                while cur is not None: path.append(cur); cur=parent.get(cur)
                path.reverse(); return path
            for v in G.neighbors(u):
                cand=gc+1
                if cand < g.get(v,1e9):
                    g[v]=cand; parent[v]=u
                    heapq.heappush(openh,(cand+h(v,goal),cand,v))
        return [start]

    def _path_dfs(self, start, goal):
        G=self.labirinto.get_grafo()
        stack=[start]; parent={start:None}; vis=set()
        while stack:
            u=stack.pop()
            if u in vis: continue
            vis.add(u)
            if u==goal:
                path=[]; cur=u
                while cur is not None: path.append(cur); cur=parent.get(cur)
                path.reverse(); return path
            x,y=u
            ordem=[(x,y-1),(x+1,y),(x,y+1),(x-1,y)]
            for v in ordem:
                if v in G and G.has_edge(u,v) and v not in vis:
                    if v not in parent: parent[v]=u
                    stack.append(v)
        return [start]

    def wavefront_sugestao(self):
        dist=self._wf_dist(); cur=tuple(self.posicao)
        if cur not in dist: return A_ESQ, 0.0
        dcur=dist[cur]; G=self.labirinto.get_grafo()
        best=None; bestd=dcur
        for v in G.neighbors(cur):
            if v in dist and dist[v]<bestd:
                best=v; bestd=dist[v]
        if best is None: return A_ESQ, 0.0
        x0,y0=cur; x1,y1=best
        if   (x1==x0+1 and y1==y0): desired=1
        elif (x1==x0-1 and y1==y0): desired=3
        elif (x1==x0 and y1==y0+1): desired=2
        else: desired=0
        dd=max(0.0,float(dcur-bestd)); dd=min(1.0, dd/1.0)
        return self._desired_to_action(desired), dd

    def planner_path(self, planner):
        cur=tuple(self.posicao); goal=self.labirinto.fim
        p=planner.lower()
        if p in ('wavefront','wf'):
            # segue gradiente até goal (apenas para overlay de proposta)
            dist=self._wf_dist()
            path=[cur]
            if cur not in dist: return path
            while path[-1]!=goal:
                u=path[-1]; best=None; bestd=10**9
                for v in self.labirinto.get_grafo().neighbors(u):
                    if v in dist and dist[v]<bestd:
                        best=v; bestd=dist[v]
                if best is None or best==u: break
                path.append(best)
            return path
        elif p in ('bfs',):
            return self._path_bfs(cur, goal)
        elif p in ('a*','astar','aestrela','aestrela*'):
            return self._path_astar(cur, goal)
        elif p in ('dfs',):
            return self._path_dfs(cur, goal)
        else:
            return self._path_bfs(cur, goal)

    def sugestao_por_planner(self, planner):
        cur=tuple(self.posicao); goal=self.labirinto.fim
        p=planner.lower()
        if p in ('wavefront','wf'):
            return self.wavefront_sugestao()
        elif p in ('bfs',):
            path=self._path_bfs(cur, goal); return self._first_step_of_path(path)
        elif p in ('a*','astar','aestrela','aestrela*'):
            path=self._path_astar(cur, goal); return self._first_step_of_path(path)
        elif p in ('dfs',):
            path=self._path_dfs(cur, goal); return self._first_step_of_path(path)
        else:
            return self.wavefront_sugestao()

    # ---------- desenho ----------
    def desenhar(self, surf, cell):
        cx=self.posicao[0]*cell+cell//2; cy=self.posicao[1]*cell+cell//2
        r=cell//3
        pygame.draw.circle(surf,self.cor,(cx,cy),r)
        # seta
        t=int(r*0.8)
        if self.direcao==0:
            pts=[(cx,cy-t),(cx-t//2,cy),(cx+t//2,cy)]
        elif self.direcao==1:
            pts=[(cx+t,cy),(cx,cy-t//2),(cx,cy+t//2)]
        elif self.direcao==2:
            pts=[(cx,cy+t),(cx-t//2,cy),(cx+t//2,cy)]
        else:
            pts=[(cx-t,cy),(cx,cy-t//2),(cx,cy+t//2)]
        pygame.draw.polygon(surf,self.cor_seta,pts)

        # BARRAS DOS SENSORES (frente, diagonal esq/dir)
        comp = cell
        esp = 2
        if self.direcao == 0:
            pygame.draw.line(surf, self.cor_sensor, (cx, cy-r), (cx, cy-comp), esp)
            ex = comp * math.sin(math.radians(60))
            ey = comp * math.cos(math.radians(60))
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx-ex, cy-ey), esp)
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx+ex, cy-ey), esp)
        elif self.direcao == 1:
            pygame.draw.line(surf, self.cor_sensor, (cx+r, cy), (cx+comp, cy), esp)
            ex = comp * math.cos(math.radians(60))
            ey = comp * math.sin(math.radians(60))
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx+ex, cy-ey), esp)
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx+ex, cy+ey), esp)
        elif self.direcao == 2:
            pygame.draw.line(surf, self.cor_sensor, (cx, cy+r), (cx, cy+comp), esp)
            ex = comp * math.sin(math.radians(60))
            ey = comp * math.cos(math.radians(60))
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx+ex, cy+ey), esp)
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx-ex, cy+ey), esp)
        else:
            pygame.draw.line(surf, self.cor_sensor, (cx-r, cy), (cx-comp, cy), esp)
            ex = comp * math.cos(math.radians(60))
            ey = comp * math.sin(math.radians(60))
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx-ex, cy+ey), esp)
            pygame.draw.line(surf, self.cor_sensor, (cx, cy), (cx-ex, cy-ey), esp)
