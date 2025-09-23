# -*- coding: utf-8 -*-
"""Prim maze generator wrapper.
Retorna um objeto Labirinto já gerado usando o algoritmo 'prim'."""

from simlab.maze.maze import Labirinto

def generate(linhas:int, colunas:int):
    return Labirinto(linhas, colunas, algoritmo='prim')
