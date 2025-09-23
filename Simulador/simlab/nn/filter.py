# -*- coding: utf-8 -*-
"""CNN+MLP filtro de ações (NNFilter).
Separado do main para manter a UI enxuta."""

import torch
import torch.nn as nn

class NNFilter(nn.Module):
    def __init__(self, patch_channels=3, patch_size=9, tab_in=4+1+4+16, hidden=128):
        """
        tab_in:
          - 4 one-hot ação sugerida pelo planejador
          - 1 delta_dist (normalizado)
          - 4 orientação one-hot
          - 16 histórico (k=4 ações one-hot concatenadas)
        """
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(patch_channels,16,3,padding=1), nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(),
        )
        feat_cnn = 32*patch_size*patch_size
        self.mlp_tab = nn.Sequential(
            nn.Linear(tab_in,64), nn.ReLU(),
            nn.Linear(64,64), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(feat_cnn+64, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 4)
        )
    def forward(self, patch, tab):
        x1 = self.cnn(patch).flatten(1)
        x2 = self.mlp_tab(tab)
        z = torch.cat([x1,x2], dim=1)
        return self.fc(z)


def load_model(path:str):
    import os, torch
    m = NNFilter()
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    sd = torch.load(path, map_location='cpu')
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m
