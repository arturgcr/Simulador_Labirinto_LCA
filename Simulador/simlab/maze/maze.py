# -*- coding: utf-8 -*-
"""
Geração e manipulação de labirintos
- Algoritmos: Prim, Kruskal, Growing-Tree (com chance de ciclos)
- Paredes representadas como tuplas (x,y,'R'|'D') compatíveis com render da UI
- shortest_path via networkx
"""

import random
import networkx as nx
import json

class Labirinto:
    def __init__(self, linhas, colunas, algoritmo='prim'):
        self.linhas = int(linhas)
        self.colunas = int(colunas)
        self.algoritmo = algoritmo
        self.paredes = set()
        self.labirinto = nx.Graph()
        self.inicio = (0, 0)
        self.fim = (colunas - 1, linhas - 1)
        self.gerar_labirinto()

    def get_grafo(self): return self.labirinto

    # ================= geração =================
    def gerar_labirinto(self):
        if self.algoritmo == 'prim':
            self._gerar_labirinto_prim()
        elif self.algoritmo == 'kruskal':
            self._gerar_labirinto_kruskal()
        else:
            self._gerar_labirinto_growing_tree_com_cycles()

    def _adicionar_paredes_borda(self):
        self.paredes = {
            (x, y, d)
            for x in range(self.colunas)
            for y in range(self.linhas)
            for d in ['R', 'D']
        }

    def _remover_parede_entre(self, no1, no2):
        x1, y1 = no1; x2, y2 = no2
        if x1 == x2:  # vertical
            if y1 < y2: self.paredes.discard((x1, y1, 'D'))
            else:       self.paredes.discard((x2, y2, 'D'))
        else:         # horizontal
            if x1 < x2: self.paredes.discard((x1, y1, 'R'))
            else:       self.paredes.discard((x2, y2, 'R'))

    def gerar(self):
        """(re)gera o labirinto instantaneamente, respeitando self.algoritmo."""
        if self.algoritmo == 'prim':
            self._gerar_labirinto_prim()
        elif self.algoritmo == 'kruskal':
            self._gerar_labirinto_kruskal()
        else:
            self._gerar_labirinto_growing_tree_com_cycles()

    def _reset_grade_com_paredes(self):
        """Reinicializa grafo grade + paredes totalmente fechadas, mantendo início/fim."""
        import networkx as nx
        self.labirinto = nx.grid_2d_graph(self.colunas, self.linhas)
        # recria todas as paredes internas (entre células adjacentes)
        self.paredes = set()
        for x in range(self.colunas):
            for y in range(self.linhas):
                if x < self.colunas - 1:
                    self.paredes.add((x, y, 'R'))
                if y < self.linhas - 1:
                    self.paredes.add((x, y, 'D'))
        # remove todas as arestas (começa fechado)
        for x in range(self.colunas):
            for y in range(self.linhas):
                if x < self.colunas - 1 and self.labirinto.has_edge((x, y), (x + 1, y)):
                    self.labirinto.remove_edge((x, y), (x + 1, y))
                if y < self.linhas - 1 and self.labirinto.has_edge((x, y), (x, y + 1)):
                    self.labirinto.remove_edge((x, y), (x, y + 1))

    def gerar_animado(self):
        """
        Generator que (re)gera o labirinto passo-a-passo.
        A cada passo yield True; quem chama pode redesenhar a tela.
        Usa o algoritmo definido em self.algoritmo.
        """
        algo = self.algoritmo.lower()
        if algo == 'prim':
            yield from self._gen_prim_steps()
        elif algo == 'kruskal':
            yield from self._gen_kruskal_steps()
        else:
            yield from self._gen_growing_tree_steps()

    # ------------------- versões 'steps' dos geradores -----------------------

    def _gen_prim_steps(self):
        """Versão animada do Prim: dá yield a cada remoção de parede."""
        import random
        import networkx as nx
        self._reset_grade_com_paredes()
        Ggrid = nx.grid_2d_graph(self.colunas, self.linhas)

        start = self.inicio
        visitados = {start}
        arestas = [(start, v) for v in Ggrid.neighbors(start)]

        # abre o start (não tem parede para abrir aqui; apenas estado inicial)
        yield True

        while arestas:
            u, v = random.choice(arestas)
            arestas.remove((u, v))
            if v not in visitados:
                visitados.add(v)
                # abre ligação u-v
                self.labirinto.add_edge(u, v)
                self._remover_parede_entre(u, v)
                yield True
                # adiciona novas fronteiras
                for w in Ggrid.neighbors(v):
                    if w not in visitados:
                        arestas.append((v, w))

    def _gen_kruskal_steps(self):
        """Versão animada do Kruskal."""
        import random
        import networkx as nx
        self._reset_grade_com_paredes()

        # conjunto de arestas potenciais (entre vizinhos 4-conexos)
        edges = []
        for x in range(self.colunas):
            for y in range(self.linhas):
                if x + 1 < self.colunas: edges.append(((x, y), (x + 1, y)))
                if y + 1 < self.linhas: edges.append(((x, y), (x, y + 1)))
        random.shuffle(edges)

        parent = {}
        def find(a):
            parent.setdefault(a, a)
            if parent[a] != a:
                parent[a] = find(parent[a])
            return parent[a]
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
                return True
            return False

        # abre nada inicialmente; só estado inicial para um primeiro draw
        yield True

        for u, v in edges:
            if union(u, v):
                self.labirinto.add_edge(u, v)
                self._remover_parede_entre(u, v)
                yield True

    def _gen_growing_tree_steps(self):
        """Versão animada do Growing-Tree COM ciclos (15%) e start aleatório,
        espelhando _gerar_labirinto_growing_tree_com_cycles() original."""
        import random

        self._reset_grade_com_paredes()

        visitado = [[False for _ in range(self.linhas)] for _ in range(self.colunas)]
        # start ALEATÓRIO (igual ao original)
        x0, y0 = random.randrange(0, self.colunas), random.randrange(0, self.linhas)
        visitado[x0][y0] = True
        lista = [(x0, y0)]

        # primeiro frame (estado inicial)
        yield True

        def vizinhos_validos(cx, cy):
            dirs = [(-1,0),(1,0),(0,-1),(0,1)]
            random.shuffle(dirs)
            for dx, dy in dirs:
                nx_, ny_ = cx+dx, cy+dy
                if 0 <= nx_ < self.colunas and 0 <= ny_ < self.linhas:
                    yield nx_, ny_

        while lista:
            x, y = lista[-1]
            vs = list(vizinhos_validos(x, y))
            random.shuffle(vs)
            move = False
            for nx_, ny_ in vs:
                # **igual ao original**: abre se não visitado OU com 15% para criar ciclo
                if (not visitado[nx_][ny_]) or (random.random() < 0.15):
                    # abre parede entre (x,y) e (nx_,ny_)
                    self.labirinto.add_edge((x, y), (nx_, ny_))
                    self._remover_parede_entre((x, y), (nx_, ny_))
                    yield True

                    if not visitado[nx_][ny_]:
                        visitado[nx_][ny_] = True
                        lista.append((nx_, ny_))
                    move = True
                    break
            if not move:
                # backtrack
                lista.pop()
                yield True


    def _gerar_labirinto_prim(self):
        G = nx.grid_2d_graph(self.colunas, self.linhas)
        self.labirinto = nx.Graph()
        self._adicionar_paredes_borda()
        start = self.inicio
        visitados = {start}
        arestas = [(start, viz) for viz in G.neighbors(start)]
        while arestas:
            u, v = random.choice(arestas)
            arestas.remove((u, v))
            if v not in visitados:
                visitados.add(v)
                self.labirinto.add_edge(u, v)
                self._remover_parede_entre(u, v)
                for nb in G.neighbors(v):
                    if nb not in visitados:
                        arestas.append((v, nb))

    def _gerar_labirinto_kruskal(self):
        self.labirinto = nx.Graph()
        self._adicionar_paredes_borda()
        cells = [(x, y) for x in range(self.colunas) for y in range(self.linhas)]
        pai = {c: c for c in cells}
        rank = {c: 0 for c in cells}

        def find(a):
            if pai[a] != a: pai[a] = find(pai[a])
            return pai[a]
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra == rb: return
            if rank[ra] < rank[rb]: pai[ra] = rb
            elif rank[ra] > rank[rb]: pai[rb] = ra
            else: pai[rb] = ra; rank[ra] += 1

        edges = []
        for x in range(self.colunas):
            for y in range(self.linhas):
                if x+1 < self.colunas: edges.append(((x,y),(x+1,y)))
                if y+1 < self.linhas:  edges.append(((x,y),(x,y+1)))
        random.shuffle(edges)
        for u, v in edges:
            if find(u) != find(v):
                self.labirinto.add_edge(u, v)
                self._remover_parede_entre(u, v)
                union(u, v)

    def _gerar_labirinto_growing_tree_com_cycles(self):
        self.labirinto = nx.Graph()
        self._adicionar_paredes_borda()

        visitado = [[False for _ in range(self.linhas)] for _ in range(self.colunas)]
        x0, y0 = random.randrange(0, self.colunas), random.randrange(0, self.linhas)
        visitado[x0][y0] = True
        lista = [(x0, y0)]

        def vizinhos_validos(cx, cy):
            dirs=[(-1,0),(1,0),(0,-1),(0,1)]
            random.shuffle(dirs)
            for dx,dy in dirs:
                nx_,ny_=cx+dx,cy+dy
                if 0<=nx_<self.colunas and 0<=ny_<self.linhas:
                    yield nx_,ny_

        while lista:
            x, y = lista[-1]
            vs = list(vizinhos_validos(x, y))
            random.shuffle(vs)
            move=False
            for nx_, ny_ in vs:
                if not visitado[nx_][ny_] or random.random() < 0.15:  # 15% chance de ciclo
                    self.labirinto.add_edge((x, y), (nx_, ny_))
                    self._remover_parede_entre((x, y), (nx_, ny_))
                    if not visitado[nx_][ny_]:
                        visitado[nx_][ny_] = True
                        lista.append((nx_, ny_))
                    move=True
                    break
            if not move:
                lista.pop()

    # ================= util =================
    def wavefront_dist(self):
        goal = self.fim
        dist = {goal: 0}
        from collections import deque
        q = deque([goal])
        while q:
            u = q.popleft()
            for v in self.labirinto.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def resolver(self):
        try:
            return nx.shortest_path(self.labirinto, source=self.inicio, target=self.fim)
        except nx.NetworkXNoPath:
            return []

    # opcional: salvar/carregar (mantido para compat)
    def salvar_para_arquivo(self, nome_arquivo):
        dados = {
            'linhas': self.linhas,
            'colunas': self.colunas,
            'paredes': list(self.paredes),
            'inicio': self.inicio,
            'fim': self.fim,
            'algoritmo': self.algoritmo
        }
        with open(nome_arquivo, 'w', encoding='utf-8') as f:
            json.dump(dados, f, ensure_ascii=False)

    @classmethod
    def carregar_de_arquivo(cls, nome_arquivo):
        with open(nome_arquivo, 'r', encoding='utf-8') as f:
            dados = json.load(f)
        lab = cls(dados['linhas'], dados['colunas'], dados.get('algoritmo','prim'))
        lab.paredes = set(tuple(p) for p in dados['paredes'])
        lab.inicio = tuple(dados['inicio'])
        lab.fim = tuple(dados['fim'])
        # reconstrói grafo a partir das paredes
        lab.labirinto = nx.grid_2d_graph(lab.colunas, lab.linhas)
        for x,y,d in lab.paredes:
            if d=='R' and x < lab.colunas-1:
                if lab.labirinto.has_edge((x,y),(x+1,y)): lab.labirinto.remove_edge((x,y),(x+1,y))
            if d=='D' and y < lab.linhas-1:
                if lab.labirinto.has_edge((x,y),(x,y+1)): lab.labirinto.remove_edge((x,y),(x,y+1))
        return lab
