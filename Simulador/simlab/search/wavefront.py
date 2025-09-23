# -*- coding: utf-8 -*-
from typing import List, Tuple
from collections import deque

Coord = Tuple[int,int]

def wavefront_path(G, s:Coord, t:Coord) -> List[Coord]:
    # distâncias a partir do objetivo
    dist={t:0}; q=deque([t])
    while q:
        u=q.popleft()
        for v in G.neighbors(u):
            if v not in dist:
                dist[v]=dist[u]+1; q.append(v)
    if s not in dist: return []
    # desce pelo gradiente
    cur=s; path=[cur]
    while cur!=t:
        best=None; bestd=10**9
        for v in G.neighbors(cur):
            if v in dist and dist[v]<bestd:
                best=v; bestd=dist[v]
        if best is None:
            break
        path.append(best); cur=best
    return path
