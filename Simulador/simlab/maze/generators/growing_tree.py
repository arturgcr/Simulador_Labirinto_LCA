# -*- coding: utf-8 -*-
"""Growing-Tree maze generator wrapper.
Retorna um objeto Labirinto já gerado usando o algoritmo 'growing-tree'."""

from simlab.maze.maze import Labirinto

def generate(linhas:int, colunas:int):
    return Labirinto(linhas, colunas, algoritmo='growing-tree')
