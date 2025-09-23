# -*- coding: utf-8 -*-
"""Kruskal maze generator wrapper.
Retorna um objeto Labirinto já gerado usando o algoritmo 'kruskal'."""

from simlab.maze.maze import Labirinto

def generate(linhas:int, colunas:int):
    return Labirinto(linhas, colunas, algoritmo='kruskal')
