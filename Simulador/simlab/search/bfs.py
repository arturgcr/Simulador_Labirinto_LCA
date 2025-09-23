# -*- coding: utf-8 -*-
from typing import List, Tuple
from collections import deque

Coord = Tuple[int,int]

def bfs_path(G, s:Coord, t:Coord) -> List[Coord]:
    if s==t: return [s]
    parent={s:None}
    q = deque([s])
    while q:
        u=q.popleft()
        if u==t: break
        for v in G.neighbors(u):
            if v not in parent:
                parent[v]=u; q.append(v)
    if t not in parent: return []
    # reconstrói caminho
    path=[t]
    while path[-1] is not None:
        p = parent[path[-1]]
        if p is None: break
        path.append(p)
    path.reverse()
    return path
