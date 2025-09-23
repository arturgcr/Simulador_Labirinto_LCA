# -*- coding: utf-8 -*-
from typing import List, Tuple, Callable, Optional

Coord = Tuple[int,int]

def dfs_path(G, s:Coord, t:Coord, neighbor_order: Optional[Callable[[tuple], list]]=None) -> List[Coord]:
    """Retorna um caminho (lista de nós) de s até t usando DFS; vazio se não achar."""
    if s==t: return [s]
    visited={s}; parent={s:None}; stack=[s]
    while stack:
        u = stack[-1]
        if u==t: break
        nxt=None
        nbrs = list(G.neighbors(u))
        if neighbor_order is not None:
            nbrs = neighbor_order(u)
        for v in nbrs:
            if v not in visited:
                nxt=v; break
        if nxt is not None:
            visited.add(nxt); parent[nxt]=u; stack.append(nxt)
        else:
            stack.pop()
    if t not in parent: return []
    # reconstrói caminho
    path=[t]
    while path[-1] is not None:
        p = parent[path[-1]]
        if p is None: break
        path.append(p)
    path.reverse()
    return path
