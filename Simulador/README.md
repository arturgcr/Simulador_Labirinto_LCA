# Simulador Pygame — Projeto Modular

Estrutura:
- `main.py` — UI e loop principal (mais enxuto)
- `simlab/maze/maze.py` — classe `Labirinto` e utilidades
- `simlab/maze/generators/` — um arquivo por gerador: `prim.py`, `kruskal.py`, `growing_tree.py`
- `simlab/robot/robot.py` — classe `Robo` e ações do robô
- `simlab/search/` — algoritmos de busca: `dfs.py`, `bfs.py`, `astar.py`, `wavefront.py`
- `simlab/nn/filter.py` — arquitetura da rede (CNN+MLP) e `load_model`
- `simlab/nn/train_nn_filter.py` — treino do filtro NN
- `simlab/bench/benchmark_nn_vs_planners.py` — benchmark

Modelos e dados:
- `models/nn_filter.pth`
- `data/`

Como rodar:
```bash
python main.py
```
