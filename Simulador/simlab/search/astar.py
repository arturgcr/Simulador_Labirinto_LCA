# -*- coding: utf-8 -*-
from typing import List, Tuple
import heapq

Coord = Tuple[int,int]

def astar_path(G, s:Coord, t:Coord) -> List[Coord]:
    if s==t: return [s]
    def h(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
    g={s:0}; parent={s:None}; openh=[(h(s,t),0,s)]; closed=set()
    while openh:
        _,_,u = heapq.heappop(openh)
        if u in closed: continue
        if u==t: break
        closed.add(u)
        for v in G.neighbors(u):
            if v in closed: continue
            gv = g[u]+1
            if v not in g or gv<g[v]:
                g[v]=gv; parent[v]=u
                heapq.heappush(openh, (gv+h(v,t), gv, v))
    if t not in parent: return []
    # reconstrói
    path=[t]
    while path[-1] is not None:
        p=parent[path[-1]]
        if p is None: break
        path.append(p)
    path.reverse()
    return path
