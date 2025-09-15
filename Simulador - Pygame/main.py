# >>> SIMULADOR ATUALIZADO (WF-SLAM + steppers não-bloqueantes + colisor duro + HP JSON) <<<

import pygame
from include.labirinto import Labirinto
from include.robo import Robo
import os
import csv
import time
import random
import json
from collections import deque
import heapq

# =============================================
# CONFIGURAÇÕES DO JOGO
# =============================================

# Dimensões da janela principal e dos painéis laterais
LARGURA, ALTURA = 750, 750
LARGURA_INFO = 210           # painel “Informações & Ações”
LARGURA_HP   = 200           # painel “Parâmetros” (extra à direita)

# Tamanho do labirinto (em células)
LINHAS, COLUNAS = 10, 10

# Tamanho de cada célula (ajustado para caber na janela)
TAMANHO_CELULA = min(LARGURA // COLUNAS, ALTURA // LINHAS)

# Paleta de cores
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)
AZUL = (50, 100, 255)
VERMELHO = (255, 0, 0)
CINZA = (200, 200, 200)
AZUL_CLARO = (100, 150, 255)
VERMELHO_TRANSPARENTE = (255, 0, 0, 150)
CAMINHO_T = (150, 50, 255, 130)
VISITADO_T = (0, 160, 255, 80)
FRONTEIRA_T = (255, 215, 0, 120)


# =============================================
# CLASSE PRINCIPAL DO SIMULADOR
# =============================================

class SimuladorLabirinto:
    def __init__(self):
        pygame.init()

        # Estados base
        self.algoritmo = 'prim'
        self.algoritmos_opcoes = ['dfs', 'bfs', 'a*', 'wavefront']
        self.algoritmo_solucao = 'dfs'

        # Seed
        self.seed_atual = None

        # Janela (com painel extra)
        total_w = LARGURA + LARGURA_INFO + LARGURA_HP
        self.tela = pygame.display.set_mode((total_w, ALTURA))
        pygame.display.set_caption("Labirinto com Robô")

        # Tempo e fontes
        self.relogio = pygame.time.Clock()
        self.fonte = pygame.font.Font(None, 28)
        self.fonte_titulo = pygame.font.Font(None, 36)

        # Pasta de dados
        self.criar_pasta_dados()

        # Cria labirinto e robô
        self.labirinto = None
        self.robo = None
        self._paredes_set = set()  # cache para colisão dura
        self.criar_novo_labirinto()
        self.caminho_solucao = self.labirinto.resolver()

        # Sidebars
        self.scroll_offset = 0
        self.panel_content_height = 0
        self.button_rects = {}
        # painel direito (parâmetros)
        self.params_scroll = 0
        self.params_content_height = 0
        self.param_rects = {}

        # Animação/Busca
        self.animacao_gen = None
        self.anim_path = []
        self.passos_por_frame = 1
        self.metricas = None

        self.botoes_laterais = {}
        self.labirinto.simulador = self
        self.mostrar_caminho = False
        self.show_waves = True
        self.busca_visitados = set()
        self.busca_fronteira = set()

        # Modo de controle inclui WF-SLAM
        self.modo_controle = 'wf-slam'   # 'manual' | 'wf-slam' | 'nn' | 'dyna-q'
        self.robo.control_mode = self.modo_controle

        # steppers (treinos não-bloqueantes)
        self.nn_stepper = None
        self.dq_stepper = None

        # ----------- especificações dos controles do painel de parâmetros -----------
        # (tipo, chave, min, max, step, label)
        self.hp_specs_num = [
            # Ruído
            ('f', 'p_sensor_flip',   0.00, 0.50, 0.01,   'ruído sensor'),
            ('f', 'p_slip_stay',     0.00, 0.80, 0.01,   'slip ficar'),
            ('f', 'p_slip_turn',     0.00, 0.80, 0.01,   'slip virar'),
            # Recompensas
            ('f', 'reward_step',    -0.20, 0.10, 0.01,   'r passo'),
            ('f', 'reward_wall',    -1.00, 0.00, 0.01,   'r parede'),
            ('f', 'reward_goal',     0.10, 5.00, 0.10,   'r objetivo'),
            ('f', 'reward_turn',    -0.10, 0.10, 0.01,   'r virar'),
            ('f', 'revisit_penalty',-1.00, 0.00, 0.01,   'r revisita'),
            # Execução (exploração visual)
            ('f', 'epsilon_test',    0.00, 0.50, 0.01,   'ε execução'),
            # NN (Wavefront)
            ('i', 'nn_hidden',          8, 256,  8,      'NN hidden'),
            ('f', 'nn_temperature',  0.00, 2.00, 0.05,   'NN temp'),
            ('f', 'nn_epsilon',      0.00, 0.50, 0.01,   'NN ε'),
            ('i', 'nn_epochs',          1, 200,  1,      'NN epochs'),
            ('f', 'nn_lr',          0.0005, 0.5, 0.0005, 'NN lr'),
            ('i', 'nn_batch',          16, 2048, 16,     'NN batch'),
            ('i', 'nn_n_aug',           0,  20,  1,      'NN aug'),
            # Dyna-Q
            ('f', 'dq_epsilon',      0.00, 0.90, 0.01,   'DQ ε'),
            ('f', 'dq_alpha',        0.01, 1.00, 0.01,   'DQ α'),
            ('f', 'dq_gamma',        0.10, 0.999, 0.01,  'DQ γ'),
            ('i', 'dq_planning',        0, 400,  5,      'DQ planning'),
            ('i', 'dq_episodes',        1, 5000, 10,     'DQ ep train'),
            ('i', 'dq_max_steps',      10, 10000, 10,    'DQ max steps'),
            ('f', 'dyna_q_init',     0.00, 1.00, 0.01,   'DQ Q0'),
        ]
        # toggles (bool) do Robo
        self.hp_specs_bool = [
            ('rl_use_noisy_obs',      'obs ruidosa'),
            ('use_wavefront_fallback','fallback WF'),
            ('escape_when_blocked',   'escape bloqueio'),
            ('debug_print',           'debug print'),
        ]
        # toggles do simulador
        self.ui_bools = [
            ('show_waves', 'mostrar ondas'),
        ]

        # defaults/compatibilidade
        self._garantir_hp_defaults()

    # ---------- Salvar/Carregar HP JSON ----------
    @property
    def _hp_json_path(self):
        return os.path.join('Simulador - Pygame', 'models', 'hparams.json')

    def save_hp_json(self):
        os.makedirs(os.path.dirname(self._hp_json_path), exist_ok=True)
        with open(self._hp_json_path, 'w', encoding='utf-8') as f:
            json.dump(self.robo.hp, f, ensure_ascii=False, indent=2)
        print(f"[HP] salvo em {self._hp_json_path}")

    def load_hp_json(self):
        path = self._hp_json_path
        if not os.path.exists(path):
            print(f"[HP] arquivo não encontrado: {path}")
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # aplica apenas chaves conhecidas
            apply = {k: v for k, v in data.items() if k in self.robo.hp}
            self.robo.set_hparams(**apply)
            print(f"[HP] carregado de {path}")
        except Exception as e:
            print(f"[HP] erro ao carregar {path}: {e}")

    # ---------- Colisão dura (não atravessa paredes desenhadas) ----------
    def _atualiza_cache_paredes(self):
        # paredes: lista de (x, y, 'R' ou 'B')
        self._paredes_set = set(tuple(p) for p in getattr(self.labirinto, 'paredes', []))

    def _has_wall_between(self, a, b):
        """Retorna True se houver um segmento de parede entre células adjacentes a e b."""
        x1, y1 = a; x2, y2 = b
        if abs(x1 - x2) + abs(y1 - y2) != 1:
            # não são vizinhas; bloqueia por segurança
            return True
        S = self._paredes_set
        if x1 == x2:
            # movimento vertical
            if y2 == y1 - 1:
                # subindo: parede é o 'B' do bloco de cima (x, y-1)
                return (x1, y2, 'B') in S
            else:
                # descendo: parede é o 'B' do bloco atual (x, y)
                return (x1, y1, 'B') in S
        else:
            # movimento horizontal
            if x2 == x1 + 1:
                # indo à direita: parede é 'R' do bloco atual (x, y)
                return (x1, y1, 'R') in S
            else:
                # indo à esquerda: parede é 'R' do bloco à esquerda (x-1, y)
                return (x2, y2, 'R') in S

    def _mover_seguro(self, cmd):
        """Executa F/B respeitando o colisor de paredes desenhadas."""
        pos0 = tuple(self.robo.posicao)
        dir_ = self.robo.direcao
        if cmd == 'F':
            dx, dy = [(0,-1),(1,0),(0,1),(-1,0)][dir_]
        elif cmd == 'B':
            dx, dy = [ (0,1),(-1,0),(0,-1),(1,0)][dir_]
        else:
            # rotações não precisam de checagem
            if cmd == 'L': self.robo.girar_esquerda()
            elif cmd == 'R': self.robo.girar_direita()
            return

        alvo = (pos0[0] + dx, pos0[1] + dy)
        if self._has_wall_between(pos0, alvo):
            # parede: não chama mover(); fica parado
            return
        self.robo.mover('F' if cmd == 'F' else 'B')

    # ---------- Defaults / compat ----------
    def _garantir_hp_defaults(self):
        defaults = {
            'p_sensor_flip': 0.05, 'p_slip_stay': 0.10, 'p_slip_turn': 0.05,
            'reward_step': -0.01, 'reward_wall': -0.20, 'reward_goal': 1.0,
            'reward_turn': 0.0, 'revisit_penalty': -0.50,
            'epsilon_test': 0.0,
            'nn_hidden': 64, 'nn_temperature': 0.0, 'nn_epsilon': 0.0,
            'nn_epochs': 20, 'nn_lr': 0.01, 'nn_batch': 256, 'nn_n_aug': 5,
            'dq_epsilon': 0.30, 'dq_alpha': 0.50, 'dq_gamma': 0.99,
            'dq_planning': 25, 'dq_episodes': 400, 'dq_max_steps': 1200,
            'dyna_q_init': 0.30,
            'rl_use_noisy_obs': True, 'use_wavefront_fallback': True,
            'escape_when_blocked': True, 'debug_print': False,
        }
        if not hasattr(self.robo, 'hp'): self.robo.hp = {}
        for k, v in defaults.items():
            self.robo.hp.setdefault(k, v)
        if not hasattr(self.robo, 'set_hparams'):
            def _shp(**kw): self.robo.hp.update(kw)
            self.robo.set_hparams = _shp
        if not hasattr(self.robo, 'save_q'):
            self.robo.save_q = lambda path=None: print("[DQ] save_q() indisponível.")
        if not hasattr(self.robo, 'load_q'):
            self.robo.load_q = lambda path=None: print("[DQ] load_q() indisponível.")

    def criar_pasta_dados(self):
        base = 'Simulador - Pygame'
        data_dir = os.path.join(base, 'data')
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        csv_path = os.path.join(base, 'resolucoes.csv')
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(['timestamp','linhas','colunas','alg_geracao','seed',
                                        'metodo','sucesso','path_len','moves','dur_ms'])

    # =============================================
    # MÉTODOS DE RENDERIZAÇÃO
    # =============================================

    def desenhar_labirinto(self):
        self.tela.fill(BRANCO)
        self.desenhar_paredes()
        self.desenhar_pontos_referencia()
        self.desenhar_overlays_de_busca()
        if self.mostrar_caminho:
            self.desenhar_caminho_solucao()
        self.robo.desenhar(self.tela, TAMANHO_CELULA)
        self.desenhar_painel_lateral()
        self.desenhar_painel_parametros()

    def desenhar_paredes(self):
        for x, y, direcao in self.labirinto.paredes:
            if direcao == 'R':
                pygame.draw.line(self.tela, PRETO,
                                 ((x + 1) * TAMANHO_CELULA, y * TAMANHO_CELULA),
                                 ((x + 1) * TAMANHO_CELULA, (y + 1) * TAMANHO_CELULA), 3)
            else:
                pygame.draw.line(self.tela, PRETO,
                                 (x * TAMANHO_CELULA, (y + 1) * TAMANHO_CELULA),
                                 ((x + 1) * TAMANHO_CELULA, (y + 1) * TAMANHO_CELULA), 3)
        pygame.draw.rect(self.tela, PRETO, (0, 0, LARGURA, 5))
        pygame.draw.rect(self.tela, PRETO, (0, ALTURA - 5, LARGURA, 5))
        pygame.draw.rect(self.tela, PRETO, (0, 0, 5, ALTURA))
        pygame.draw.rect(self.tela, PRETO, (LARGURA - 5, 0, 5, ALTURA))

    def desenhar_pontos_referencia(self):
        pygame.draw.rect(self.tela, AZUL,
                         (self.labirinto.inicio[0] * TAMANHO_CELULA,
                          self.labirinto.inicio[1] * TAMANHO_CELULA,
                          TAMANHO_CELULA, TAMANHO_CELULA))
        pygame.draw.rect(self.tela, VERMELHO,
                         (self.labirinto.fim[0] * TAMANHO_CELULA,
                          self.labirinto.fim[1] * TAMANHO_CELULA,
                          TAMANHO_CELULA, TAMANHO_CELULA))

    def desenhar_caminho_solucao(self):
        for x, y in self.caminho_solucao:
            s = pygame.Surface((TAMANHO_CELULA - 4, TAMANHO_CELULA - 4), pygame.SRCALPHA)
            pygame.draw.rect(s, VERMELHO_TRANSPARENTE, (0, 0, TAMANHO_CELULA - 4, TAMANHO_CELULA - 4))
            self.tela.blit(s, (x * TAMANHO_CELULA + 2, y * TAMANHO_CELULA + 2))

    def desenhar_overlays_de_busca(self):
        overlay = pygame.Surface((LARGURA, ALTURA), pygame.SRCALPHA)
        if self.show_waves:
            for (x, y) in getattr(self, 'busca_visitados', set()):
                r = (x*TAMANHO_CELULA+2, y*TAMANHO_CELULA+2, TAMANHO_CELULA-4, TAMANHO_CELULA-4)
                pygame.draw.rect(overlay, VISITADO_T, r)
            for (x, y) in getattr(self, 'busca_fronteira', set()):
                r = (x*TAMANHO_CELULA+2, y*TAMANHO_CELULA+2, TAMANHO_CELULA-4, TAMANHO_CELULA-4)
                pygame.draw.rect(overlay, FRONTEIRA_T, r)
        if self.anim_path:
            for (x, y) in self.anim_path:
                r = (x*TAMANHO_CELULA+2, y*TAMANHO_CELULA+2, TAMANHO_CELULA-4, TAMANHO_CELULA-4)
                pygame.draw.rect(overlay, CAMINHO_T, r)
        self.tela.blit(overlay, (0, 0))

    def desenhar_painel_lateral(self):
        """Painel esquerdo (Informações + Botões) com rolagem robusta."""
        PAD = 14
        GAP = 10
        BTN_H = 40
        BTN_R = 8
        W = LARGURA_INFO
        H_VIEW = ALTURA

        # canvas alto fixo
        PANEL_H = 4000
        panel = pygame.Surface((W, PANEL_H), pygame.SRCALPHA)
        panel.fill(CINZA)

        def draw_text(txt, x, y, font=None, color=PRETO):
            surf = (font or self.fonte).render(txt, True, color)
            panel.blit(surf, (x, y))
            return y + surf.get_height()

        def draw_kv(label, value, x, y, val_color=(50, 50, 200)):
            y = draw_text(label, x, y, self.fonte, PRETO)
            y -= self.fonte.get_height()
            lab_w = self.fonte.size(label)[0]
            panel.blit(self.fonte.render(value, True, val_color), (x + lab_w + 8, y))
            return y + self.fonte.get_height()

        def draw_sensor_line(nome, status, x, y):
            color = (255, 0, 0) if status else (0, 150, 0)
            y = draw_text(f"{nome}:", x, y, self.fonte, PRETO)
            y -= self.fonte.get_height()
            lab_w = self.fonte.size(f"{nome}:")[0]
            txt = "DETECTADO" if status else "LIVRE"
            panel.blit(self.fonte.render(txt, True, color), (x + lab_w + 8, y))
            return y + self.fonte.get_height()

        def draw_button(x, y, w, h, text, active=False):
            base = AZUL_CLARO if active else AZUL
            pygame.draw.rect(panel, base, (x, y, w, h), border_radius=BTN_R)
            pygame.draw.rect(panel, (255, 255, 255, 40), (x, y, w, h), width=2, border_radius=BTN_R)
            txt_surf = self.fonte.render(text, True, BRANCO)
            panel.blit(txt_surf, (x + 12, y + (h - txt_surf.get_height()) // 2))
            return pygame.Rect(x, y, w, h)

        # ---- conteúdo ----
        y = PAD
        y = draw_text("Informações", PAD, y, self.fonte_titulo, PRETO); y += GAP

        y = draw_text("Estado do Robô:", PAD, y, self.fonte, PRETO)
        direcoes = ['Cima', 'Direita', 'Baixo', 'Esquerda']
        y = draw_kv("Direção", f"{direcoes[self.robo.direcao]}", PAD + 10, y)
        y = draw_kv("Posição", f"{self.robo.posicao}", PAD + 10, y)
        y += GAP

        self.robo.detectar_paredes()
        det = self.robo.get_deteccoes()

        y = draw_text("Sensores:", PAD, y, self.fonte, PRETO)
        y = draw_sensor_line("Fre", det['frente'],   PAD + 10, y)
        y = draw_sensor_line("Esq", det['esquerda'], PAD + 10, y)
        y = draw_sensor_line("Dir", det['direita'],  PAD + 10, y)
        y += GAP

        y = draw_text("Controles:", PAD, y, self.fonte, PRETO)
        y = draw_text("Setas: Mover",       PAD + 10, y, self.fonte, (100, 100, 100))
        y = draw_text("ESQ/DIR: Girar",     PAD + 10, y, self.fonte, (100, 100, 100))
        y = draw_text("Espaço: Caminho",    PAD + 10, y, self.fonte, (100, 100, 100))
        y += GAP

        # Botões
        self.button_rects = {}
        x_btn = PAD
        w_btn = W - PAD * 2

        r1  = draw_button(x_btn, y, w_btn, BTN_H, "Mostrar Caminho", active=self.mostrar_caminho); y += BTN_H + 10
        r2  = draw_button(x_btn, y, w_btn, BTN_H, "Novo Labirinto"); y += BTN_H + 10
        r3  = draw_button(x_btn, y, w_btn, BTN_H, f"Algoritmo: {self.algoritmo}"); y += BTN_H + 10
        r4  = draw_button(x_btn, y, w_btn, BTN_H, "Salvar Labirinto"); y += BTN_H + 10
        r5  = draw_button(x_btn, y, w_btn, BTN_H, "Carregar Labirinto"); y += BTN_H + 10
        r6  = draw_button(x_btn, y, w_btn, BTN_H, f"Método: {self.algoritmo_solucao}"); y += BTN_H + 10
        r7  = draw_button(x_btn, y, w_btn, BTN_H, "Iniciar Resolução"); y += BTN_H + 10
        r8  = draw_button(x_btn, y, w_btn, BTN_H, f"Modo: {self.modo_controle}"); y += BTN_H + 10
        r9  = draw_button(x_btn, y, w_btn, BTN_H,
                          "Parar NN (WF-local)" if self.nn_stepper else "Treinar NN (WF-local)",
                          active=bool(self.nn_stepper)); y += BTN_H + 10
        r10 = draw_button(x_btn, y, w_btn, BTN_H,
                          "Parar Dyna-Q" if self.dq_stepper else "Treinar Dyna-Q",
                          active=bool(self.dq_stepper)); y += BTN_H + 10
        r11 = draw_button(x_btn, y, w_btn, BTN_H, "Executar Política"); y += BTN_H + 10

        # altura real do conteúdo
        self.panel_content_height = y + PAD
        max_scroll = max(0, self.panel_content_height - H_VIEW)
        self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))

        # blit com recorte
        view_rect = pygame.Rect(0, self.scroll_offset, W, H_VIEW)
        self.tela.blit(panel, (LARGURA, 0), area=view_rect)

        # mapeia retângulos dos botões para coordenadas de tela
        def to_screen(rect_on_panel):
            return pygame.Rect(rect_on_panel.x + LARGURA,
                               rect_on_panel.y - self.scroll_offset,
                               rect_on_panel.width,
                               rect_on_panel.height)

        self.button_rects = {
            'caminho': to_screen(r1),
            'novo': to_screen(r2),
            'algoritmo': to_screen(r3),
            'salvar': to_screen(r4),
            'carregar': to_screen(r5),
            'metodo': to_screen(r6),
            'iniciar': to_screen(r7),
            'modo': to_screen(r8),
            'train_nn': to_screen(r9),
            'train_dq': to_screen(r10),
            'exec_policy': to_screen(r11),
        }

        # barra de rolagem
        if max_scroll > 0:
            bar_w = 6
            bar_x = LARGURA + W - bar_w - 3
            ratio = H_VIEW / self.panel_content_height
            bar_h = max(30, int(H_VIEW * ratio))
            bar_y = int((H_VIEW - bar_h) * (self.scroll_offset / max_scroll))
            pygame.draw.rect(self.tela, (180, 180, 180), (bar_x, 3, bar_w, H_VIEW - 6), border_radius=3)
            pygame.draw.rect(self.tela, (120, 120, 120), (bar_x, bar_y + 3, bar_w, bar_h), border_radius=3)

    # ---------- Painel de Parâmetros (com scroll) ----------
    def desenhar_painel_parametros(self):
        PAD = 12
        LINE_H = 24
        BTN_W = 22
        W = LARGURA_HP
        H_VIEW = ALTURA

        self.param_rects = {}

        panel = pygame.Surface((W, 5000), pygame.SRCALPHA)
        panel.fill((185, 185, 185))

        def txt(s, x, y, big=False, color=PRETO):
            f = self.fonte_titulo if big else self.fonte
            r = f.render(s, True, color)
            panel.blit(r, (x, y))
            return y + r.get_height()

        def section_header(name, y):
            return txt(name, PAD, y, color=(20,20,20))

        def to_screen_right(rect_on_panel):
            return pygame.Rect(
                LARGURA + LARGURA_INFO + rect_on_panel.x,
                rect_on_panel.y - self.params_scroll,
                rect_on_panel.w, rect_on_panel.h
            )

        def draw_num_row(y, label, key, v, vmin, vmax, step):
            y_lbl = txt(label, PAD, y)
            val_str = f"{v:.3f}" if isinstance(v, float) else str(int(v))
            val_surf = self.fonte.render(val_str, True, (30, 30, 120))
            panel.blit(val_surf, (PAD, y_lbl))
            bx = W - PAD - BTN_W*2 - 6
            minus = pygame.Rect(bx, y_lbl, BTN_W, LINE_H)
            plus  = pygame.Rect(bx + BTN_W + 6, y_lbl, BTN_W, LINE_H)
            pygame.draw.rect(panel, AZUL, minus, border_radius=6)
            pygame.draw.rect(panel, AZUL, plus,  border_radius=6)
            panel.blit(self.fonte.render("–", True, BRANCO), (minus.x + 7, minus.y + 2))
            panel.blit(self.fonte.render("+", True, BRANCO), (plus.x  + 7, plus.y  + 2))
            self.param_rects[('num-', key)] = to_screen_right(minus)
            self.param_rects[('num+', key)] = to_screen_right(plus)
            return y_lbl + LINE_H + 6

        def draw_bool_row(y, label, key, val):
            box = pygame.Rect(W - PAD - 26, y + 2, 24, 24)
            pygame.draw.rect(panel, (160,160,160), box, border_radius=6)
            pygame.draw.rect(panel, (60,180,80) if val else (200,200,200),
                             box.inflate(-4,-4), border_radius=4)
            self.param_rects[('bool', key)] = to_screen_right(box)
            y = txt(label, PAD, y+2)
            return y + 2

        y = txt("Parâmetros", PAD, 12, big=True); y += 6

        # RUÍDO
        y = section_header("Ruído", y)
        for typ,key,vmin,vmax,step,label in self.hp_specs_num[:3]:
            y = draw_num_row(y, label, key, self.robo.hp[key], vmin, vmax, step)

        # RECOMPENSAS
        y += 4; y = section_header("Recompensas", y)
        for typ,key,vmin,vmax,step,label in self.hp_specs_num[3:8]:
            y = draw_num_row(y, label, key, self.robo.hp[key], vmin, vmax, step)

        # EXECUÇÃO
        y += 4; y = section_header("Execução", y)
        spec = next(s for s in self.hp_specs_num if s[1]=='epsilon_test')
        y = draw_num_row(y, 'ε execução', 'epsilon_test', self.robo.hp['epsilon_test'], spec[2], spec[3], spec[4])

        # TOGGLES
        y += 4; y = section_header("Toggles", y)
        for key,label in self.hp_specs_bool:
            y = draw_bool_row(y, label, key, bool(self.robo.hp[key]))
        for key,label in self.ui_bools:
            y = draw_bool_row(y, label, key, bool(getattr(self, key)))

        # NN
        y += 4; y = section_header("NN", y)
        for typ,key,vmin,vmax,step,label in [t for t in self.hp_specs_num if t[1] in
                                             ('nn_hidden','nn_temperature','nn_epsilon','nn_epochs','nn_lr','nn_batch','nn_n_aug')]:
            y = draw_num_row(y, label, key, self.robo.hp[key], vmin, vmax, step)

        # DYNA-Q
        y += 4; y = section_header("Dyna-Q", y)
        for typ,key,vmin,vmax,step,label in [t for t in self.hp_specs_num if t[1] in
                                             ('dq_epsilon','dq_alpha','dq_gamma','dq_planning','dq_episodes','dq_max_steps','dyna_q_init')]:
            y = draw_num_row(y, label, key, self.robo.hp[key], vmin, vmax, step)

        # Botões utilitários
        y += 8
        btn_w = W - PAD*2
        r_saveq = pygame.Rect(PAD, y, btn_w, 36); y += 36 + 6
        r_loadq = pygame.Rect(PAD, y, btn_w, 36); y += 36 + 6
        r_savehp = pygame.Rect(PAD, y, btn_w, 36); y += 36 + 6
        r_loadhp = pygame.Rect(PAD, y, btn_w, 36); y += 36

        for rect, label in [(r_saveq, "Salvar Q-table"),
                            (r_loadq, "Carregar Q-table"),
                            (r_savehp, "Salvar HP (JSON)"),
                            (r_loadhp, "Carregar HP (JSON)")]:
            pygame.draw.rect(panel, AZUL, rect, border_radius=8)
            panel.blit(self.fonte.render(label, True, BRANCO), (rect.x+10, rect.y+6))

        self.param_rects[('btn','save_q')]  = to_screen_right(r_saveq)
        self.param_rects[('btn','load_q')]  = to_screen_right(r_loadq)
        self.param_rects[('btn','save_hp')] = to_screen_right(r_savehp)
        self.param_rects[('btn','load_hp')] = to_screen_right(r_loadhp)

        self.params_content_height = y + 12
        max_scroll = max(0, self.params_content_height - H_VIEW)
        self.params_scroll = max(0, min(self.params_scroll, max_scroll))
        view_rect = pygame.Rect(0, self.params_scroll, W, H_VIEW)
        self.tela.blit(panel, (LARGURA + LARGURA_INFO, 0), area=view_rect)

        if max_scroll > 0:
            bar_w = 6
            base_x = LARGURA + LARGURA_INFO
            bar_x = base_x + W - bar_w - 3
            ratio = H_VIEW / self.params_content_height
            bar_h = max(30, int(H_VIEW * ratio))
            bar_y = int((H_VIEW - bar_h) * (self.params_scroll / max_scroll))
            pygame.draw.rect(self.tela, (180, 180, 180), (bar_x, 3, bar_w, H_VIEW - 6), border_radius=3)
            pygame.draw.rect(self.tela, (120, 120, 120), (bar_x, bar_y + 3, bar_w, bar_h), border_radius=3)

    # =============================================
    # HELPERS DE MOVIMENTO / CAMINHO / LOG
    # =============================================

    def trocar_algoritmo_solucao(self):
        opcoes = self.algoritmos_opcoes
        idx = opcoes.index(self.algoritmo_solucao)
        self.algoritmo_solucao = opcoes[(idx + 1) % len(opcoes)]

    def _ordered_neighbors(self, node):
        G = self.labirinto.get_grafo()
        x, y = node
        ordem = [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)]
        return [v for v in ordem if v in G and G.has_edge(node, v)]

    def _gen_caminhar_pelo_caminho(self, caminho):
        if not caminho or len(caminho) < 2:
            return
        for i in range(1, len(caminho)):
            x0, y0 = caminho[i - 1]
            x1, y1 = caminho[i]
            dx, dy = x1 - x0, y1 - y0
            if dx == 1 and dy == 0:   desejada = 1
            elif dx == -1 and dy == 0: desejada = 3
            elif dx == 0 and dy == 1:  desejada = 2
            else:                       desejada = 0
            while self.robo.direcao != desejada:
                self.robo.girar_direita()
                yield
            pos_antes = tuple(self.robo.posicao)
            self._mover_seguro('F')
            if self.metricas is not None and tuple(self.robo.posicao) != pos_antes:
                self.metricas['moves'] += 1
            yield

    def _path_on_tree(self, parent, a, b):
        def lineage(v):
            seq = [v]
            while parent.get(seq[-1]) is not None:
                seq.append(parent[seq[-1]])
            return seq
        la = lineage(a)
        lb = lineage(b)
        set_lb = set(lb)
        lca = next(v for v in la if v in set_lb)
        ia = la.index(lca)
        ib = lb.index(lca)
        up = la[:ia + 1]
        down = list(reversed(lb[:ib]))
        return up + down

    def _finalizar_com_caminho(self, parent, destino):
        caminho = []
        cur = destino
        while cur is not None:
            caminho.append(cur)
            cur = parent.get(cur)
        caminho.reverse()
        self.anim_path = caminho

    def _registrar_resolucao_csv(self, sucesso: bool):
        try:
            csv_path = os.path.join('Simulador - Pygame', 'resolucoes.csv')
            dur_ms = None
            moves = 0
            if self.metricas:
                moves = self.metricas.get('moves', 0)
                if 't0' in self.metricas:
                    dur_ms = int((time.perf_counter() - self.metricas['t0']) * 1000)
            path_len = len(self.anim_path) - 1 if self.anim_path else -1
            row = [
                time.strftime('%Y-%m-%d %H:%M:%S'),
                self.labirinto.linhas,
                self.labirinto.colunas,
                self.algoritmo,
                self.seed_atual,
                self.algoritmo_solucao,
                int(bool(sucesso)),
                path_len,
                moves,
                dur_ms if dur_ms is not None else ''
            ]
            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow(row)
            print(f"[LOG] Resolução registrada em {csv_path}: {row}")
        except Exception as e:
            print(f"Erro ao gravar CSV: {e}")

    # =============================================
    # SOLVERS COM O ROBÔ SE MOVENDO
    # =============================================

    def _gen_dfs_robot(self):
        G = self.labirinto.get_grafo()
        inicio, fim = self.labirinto.inicio, self.labirinto.fim
        visited = {inicio}
        parent = {inicio: None}
        stack = [inicio]
        while stack:
            atual = stack[-1]
            if atual == fim:
                self._finalizar_com_caminho(parent, fim)
                return
            prox = None
            for v in self._ordered_neighbors(atual):
                if v not in visited:
                    prox = v
                    break
            if prox is not None:
                yield from self._gen_caminhar_pelo_caminho([atual, prox])
                visited.add(prox)
                parent[prox] = atual
                stack.append(prox)
            else:
                pai = parent[atual]
                if pai is None:
                    self._finalizar_com_caminho(parent, atual)
                    return
                yield from self._gen_caminhar_pelo_caminho([atual, pai])
                stack.pop()

    def _gen_executar_politica(self, max_steps=4000):
        self.anim_path = []
        self.robo.posicao = list(self.labirinto.inicio)
        self.robo.direcao = 0
        trilha = [tuple(self.robo.posicao)]
        steps = 0
        eps_exec = float(self.robo.hp.get('epsilon_test', 0.0))

        while steps < max_steps and tuple(self.robo.posicao) != self.labirinto.fim:
            if self.modo_controle == 'nn':
                a = random.randint(0, 3) if random.random() < eps_exec else self.robo.acao_politica()
            elif self.modo_controle == 'dyna-q':
                s = self.robo._state_key()
                if random.random() < eps_exec:
                    a = random.randint(0, 3)
                else:
                    qs = [self.robo._q(s, ap) for ap in range(4)]
                    mx = max(qs); cand = [i for i,v in enumerate(qs) if v == mx]
                    a = random.choice(cand)
            elif self.modo_controle == 'wf-slam':
                # preferir método próprio do Robo, se existir
                if hasattr(self.robo, 'acao_wavefront_slam') and callable(self.robo.acao_wavefront_slam):
                    a = self.robo.acao_wavefront_slam()
                else:
                    # fallback: gradiente de onda global (ainda assim executado passo-a-passo)
                    cur = tuple(self.robo.posicao)
                    best, bestd, curd, dist = self.robo._wf_best_neighbor(cur)
                    if best is None:
                        a = 0  # tenta frente
                    else:
                        a = self.robo._action_to(cur, best)
                        if hasattr(self.robo, '_is_action_safe') and not self.robo._is_action_safe(cur, a):
                            a = 0
            else:
                return  # modo manual não executa política

            if a == 0:   self._mover_seguro('F')
            elif a == 1: self.robo.girar_esquerda()
            elif a == 2: self.robo.girar_direita()
            else:        self._mover_seguro('B')

            pos = tuple(self.robo.posicao)
            if not trilha or trilha[-1] != pos:
                trilha.append(pos)
            steps += 1
            yield

        self.anim_path = trilha

    def _gen_bfs_robot(self):
        G = self.labirinto.get_grafo()
        inicio, fim = self.labirinto.inicio, self.labirinto.fim
        q = deque([inicio])
        visited = {inicio}
        parent = {inicio: None}
        pos_atual = inicio
        while q:
            atual = q.popleft()
            caminho = self._path_on_tree(parent, pos_atual, atual)
            yield from self._gen_caminhar_pelo_caminho(caminho)
            pos_atual = atual
            if atual == fim:
                self._finalizar_com_caminho(parent, fim)
                return
            for v in self._ordered_neighbors(atual):
                if v not in visited:
                    visited.add(v)
                    parent[v] = atual
                    q.append(v)
            yield

    def _gen_aestrela_robot(self):
        G = self.labirinto.get_grafo()
        inicio, fim = self.labirinto.inicio, self.labirinto.fim
        def h(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
        g = {inicio: 0}
        parent = {inicio: None}
        open_heap = [(h(inicio, fim), 0, inicio)]
        in_open = {inicio}
        closed = set()
        pos_atual = inicio
        while open_heap:
            _, gcur, atual = heapq.heappop(open_heap)
            if atual in closed: continue
            in_open.discard(atual)
            closed.add(atual)
            caminho = self._path_on_tree(parent, pos_atual, atual)
            yield from self._gen_caminhar_pelo_caminho(caminho)
            pos_atual = atual
            if atual == fim:
                self._finalizar_com_caminho(parent, fim)
                return
            for v in self._ordered_neighbors(atual):
                tent = gcur + 1
                if tent < g.get(v, 1e9):
                    g[v] = tent
                    parent[v] = atual
                    f = tent + h(v, fim)
                    heapq.heappush(open_heap, (f, tent, v))
                    in_open.add(v)
            yield

    def _gen_wavefront_robot(self):
        G = self.labirinto.get_grafo()
        inicio, fim = self.labirinto.inicio, self.labirinto.fim
        dist = {fim: 0}
        q = deque([fim])
        self.busca_visitados.clear()
        self.busca_fronteira.clear()
        self.busca_fronteira.add(fim)

        while q:
            u = q.popleft()
            self.busca_fronteira.discard(u)
            self.busca_visitados.add(u)
            yield
            for v in G.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
                    self.busca_fronteira.add(v)
            yield

        if inicio not in dist:
            self.busca_visitados.clear()
            self.busca_fronteira.clear()
            return

        self.busca_visitados.clear()
        self.busca_fronteira.clear()

        caminho = [inicio]
        cur = inicio
        while cur != fim:
            best = None
            bestd = 10**9
            for v in G.neighbors(cur):
                if v in dist and dist[v] < bestd:
                    bestd = dist[v]; best = v
            if best is None or dist.get(cur, 0) <= dist.get(best, 0):
                break
            yield from self._gen_caminhar_pelo_caminho([cur, best])
            if tuple(self.robo.posicao) != best:
                return
            cur = best
            caminho.append(cur)
        self.anim_path = caminho

    # =============================================
    # CONTROLE DE RESOLUÇÃO
    # =============================================

    def iniciar_resolucao(self, algoritmo):
        self.mostrar_caminho = False
        self.anim_path = []
        self.robo.posicao = list(self.labirinto.inicio)
        self.robo.direcao = 0
        self.metricas = {'moves': 0, 't0': time.perf_counter()}
        area = self.labirinto.linhas * self.labirinto.colunas
        self.passos_por_frame = max(1, min(12, area // 300 + 1))
        alg = algoritmo.lower()
        if alg == 'dfs':
            self.animacao_gen = self._gen_dfs_robot()
        elif alg == 'bfs':
            self.animacao_gen = self._gen_bfs_robot()
        elif alg in ('a*', 'aestrela', 'aestrela*'):
            self.animacao_gen = self._gen_aestrela_robot()
        elif alg == 'wavefront':
            self.animacao_gen = self._gen_wavefront_robot()
        else:
            self.animacao_gen = self._gen_bfs_robot()

    # =============================================
    # GERAÇÃO, ARQUIVOS E ESTADO
    # =============================================

    def _novo_seed(self):
        return random.SystemRandom().randrange(1, 2**31 - 1)

    def criar_novo_labirinto(self, seed=None):
        self.seed_atual = seed if seed is not None else self._novo_seed()
        random.seed(self.seed_atual)
        self.labirinto = Labirinto(LINHAS, COLUNAS, self.algoritmo)
        self.labirinto.simulador = self
        self.robo = Robo(self.labirinto.inicio, self.labirinto)
        self._garantir_hp_defaults()
        self._atualiza_cache_paredes()
        self.caminho_solucao = self.labirinto.resolver()
        self.animacao_gen = None
        self.anim_path = []
        self.metricas = None

    def alternar_algoritmo(self):
        if self.algoritmo == 'prim':
            self.algoritmo = 'kruskal'
        elif self.algoritmo == 'kruskal':
            self.algoritmo = 'growingtree'
        else:
            self.algoritmo = 'prim'
        self.criar_novo_labirinto()

    def salvar_labirinto(self):
        try:
            arquivos = [f for f in os.listdir('Simulador - Pygame/data') if f.startswith('labirinto_')]
            numero = len(arquivos) + 1
            nome_arquivo = f"Simulador - Pygame/data/labirinto_{numero}.json"
            self.labirinto.salvar_para_arquivo(nome_arquivo)
            print(f"Labirinto salvo como {nome_arquivo} (seed={self.seed_atual})")
        except Exception as e:
            print(f"Erro ao salvar labirinto: {e}")

    def carregar_labirinto(self):
        try:
            arquivos = [f for f in os.listdir('Simulador - Pygame/data') if f.startswith('labirinto_')]
            if arquivos:
                ultimo_arquivo = sorted(arquivos)[-1]
                self.labirinto = Labirinto.carregar_de_arquivo(f"Simulador - Pygame/data/{ultimo_arquivo}")
                self.robo = Robo(self.labirinto.inicio, self.labirinto)
                self._garantir_hp_defaults()
                self._atualiza_cache_paredes()
                self.caminho_solucao = self.labirinto.resolver()
                self.labirinto.simulador = self
                self.seed_atual = None
                self.animacao_gen = None
                self.anim_path = []
                self.metricas = None
                print(f"Labirinto {ultimo_arquivo} carregado com sucesso!")
        except Exception as e:
            print(f"Erro ao carregar labirinto: {e}")

    # =============================================
    # EVENTOS / ENTRADAS
    # =============================================

    def tratar_eventos(self):
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                return False

            elif evento.type == pygame.KEYDOWN:
                self.processar_teclado(evento)

            elif evento.type == pygame.MOUSEBUTTONDOWN:
                if evento.button == 1:
                    self.processar_mouse(evento)
                elif evento.button in (4, 5):
                    mx, my = pygame.mouse.get_pos()
                    delta = -40 if evento.button == 4 else 40
                    if LARGURA < mx < LARGURA + LARGURA_INFO:
                        max_scroll = max(0, self.panel_content_height - ALTURA)
                        self.scroll_offset = max(0, min(max_scroll, self.scroll_offset + delta))
                    elif mx >= LARGURA + LARGURA_INFO:
                        max_ps = max(0, self.params_content_height - ALTURA)
                        self.params_scroll = max(0, min(max_ps, self.params_scroll + delta))

            elif evento.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                delta = -evento.y * 40
                if LARGURA < mx < LARGURA + LARGURA_INFO:
                    max_scroll = max(0, self.panel_content_height - ALTURA)
                    self.scroll_offset = max(0, min(max_scroll, self.scroll_offset + delta))
                elif mx >= LARGURA + LARGURA_INFO:
                    max_ps = max(0, self.params_content_height - ALTURA)
                    self.params_scroll = max(0, min(max_ps, self.params_scroll + delta))

        return True

    def processar_teclado(self, evento):
        if evento.key == pygame.K_LEFT:
            self.robo.girar_esquerda()
            print(self.robo.get_estado())
        elif evento.key == pygame.K_RIGHT:
            self.robo.girar_direita()
            print(self.robo.get_estado())
        elif evento.key == pygame.K_UP:
            self._mover_seguro('F')
        elif evento.key == pygame.K_DOWN:
            self._mover_seguro('B')
        elif evento.key == pygame.K_SPACE:
            self.mostrar_caminho = not self.mostrar_caminho

    def _hp_clamp_round(self, v, vmin, vmax, step, is_float):
        v = max(vmin, min(vmax, v))
        if is_float:
            k = round((v - vmin) / step)
            v = vmin + k * step
            v = float(f"{v:.6f}")
        else:
            v = int(v)
        return v

    def processar_mouse(self, evento=None):
        pos = pygame.mouse.get_pos()
        # Clique no painel esquerdo
        if LARGURA < pos[0] < LARGURA + LARGURA_INFO and self.button_rects:
            if self.button_rects['caminho'].collidepoint(pos):
                self.mostrar_caminho = not self.mostrar_caminho
            elif self.button_rects['novo'].collidepoint(pos):
                self.criar_novo_labirinto()
            elif self.button_rects['algoritmo'].collidepoint(pos):
                self.alternar_algoritmo()
            elif self.button_rects['salvar'].collidepoint(pos):
                self.salvar_labirinto()
            elif self.button_rects['carregar'].collidepoint(pos):
                self.carregar_labirinto()
            elif self.button_rects['metodo'].collidepoint(pos):
                self.trocar_algoritmo_solucao()
            elif self.button_rects['iniciar'].collidepoint(pos):
                self.iniciar_resolucao(self.algoritmo_solucao)
            elif self.button_rects['modo'].collidepoint(pos):
                modos = ['manual', 'wf-slam', 'nn', 'dyna-q']
                i = modos.index(self.modo_controle) if self.modo_controle in modos else 0
                self.modo_controle = modos[(i+1) % len(modos)]
                self.robo.control_mode = self.modo_controle
            elif self.button_rects['train_nn'].collidepoint(pos):
                # toggle treino NN (WF-local) como stepper
                if self.nn_stepper is None:
                    print("[NN] Iniciando treino (WF-local) em modo não-bloqueante...")
                    stepper = getattr(self.robo, 'treinar_nn_wavefront_stepper', None)
                    if callable(stepper):
                        self.nn_stepper = stepper()  # generator
                    else:
                        print("[NN] ERRO: treinar_nn_wavefront_stepper() não encontrado no Robo.")
                        self.nn_stepper = None
                else:
                    print("[NN] Parando treino (WF-local).")
                    self.nn_stepper = None
            elif self.button_rects['train_dq'].collidepoint(pos):
                # toggle treino Dyna-Q como stepper
                if self.dq_stepper is None:
                    print("[Dyna-Q] Iniciando treino em modo não-bloqueante...")
                    stepper = getattr(self.robo, 'treinar_dyna_q_stepper', None)
                    if callable(stepper):
                        self.dq_stepper = stepper()  # generator
                    else:
                        print("[Dyna-Q] ERRO: treinar_dyna_q_stepper() não encontrado no Robo.")
                        self.dq_stepper = None
                else:
                    print("[Dyna-Q] Parando treino.")
                    self.dq_stepper = None
            elif self.button_rects['exec_policy'].collidepoint(pos):
                if self.modo_controle == 'manual':
                    print("Selecione 'wf-slam', 'nn' ou 'dyna-q' no botão Modo.")
                else:
                    self.animacao_gen = self._gen_executar_politica()
            return

        # Clique no painel direito
        if pos[0] >= LARGURA + LARGURA_INFO and self.param_rects:
            mods = pygame.key.get_mods()
            mult = 10 if (mods & pygame.KMOD_SHIFT) else 1
            for (kind, key), r in list(self.param_rects.items()):
                if r.collidepoint(pos):
                    if kind == 'num-':
                        spec = next(s for s in self.hp_specs_num if s[1]==key)
                        is_float = (spec[0] == 'f')
                        step = spec[4] * mult
                        cur = self.robo.hp[key]
                        newv = self._hp_clamp_round(cur - step, spec[2], spec[3], spec[4], is_float)
                        self.robo.set_hparams(**{key: newv})
                    elif kind == 'num+':
                        spec = next(s for s in self.hp_specs_num if s[1]==key)
                        is_float = (spec[0] == 'f')
                        step = spec[4] * mult
                        cur = self.robo.hp[key]
                        newv = self._hp_clamp_round(cur + step, spec[2], spec[3], spec[4], is_float)
                        self.robo.set_hparams(**{key: newv})
                    elif kind == 'bool':
                        if key in self.robo.hp:
                            self.robo.set_hparams(**{key: (not bool(self.robo.hp[key]))})
                        else:
                            setattr(self, key, not bool(getattr(self, key)))
                    elif kind == 'btn':
                        if key == 'save_q':
                            self.robo.save_q()
                        elif key == 'load_q':
                            self.robo.load_q()
                        elif key == 'save_hp':
                            self.save_hp_json()
                        elif key == 'load_hp':
                            self.load_hp_json()
                    break

    # =============================================
    # LOOP PRINCIPAL
    # =============================================

    def executar(self):
        rodando = True
        while rodando:
            rodando = self.tratar_eventos()

            # Avança treinos não-bloqueantes sem travar a UI
            if self.nn_stepper is not None:
                try:
                    for _ in range(3):  # poucos passos por frame
                        next(self.nn_stepper)
                except StopIteration:
                    print("[NN] Treino (WF-local) finalizado.")
                    self.nn_stepper = None

            if self.dq_stepper is not None:
                try:
                    for _ in range(6):  # Dyna-Q costuma ser leve
                        next(self.dq_stepper)
                except StopIteration:
                    print("[Dyna-Q] Treino finalizado.")
                    self.dq_stepper = None

            # Animação de resolução
            if self.animacao_gen is not None:
                terminou = False
                try:
                    for _ in range(self.passos_por_frame):
                        next(self.animacao_gen)
                except StopIteration:
                    terminou = True
                    self.animacao_gen = None

                if terminou:
                    sucesso = bool(self.anim_path) and self.anim_path[-1] == self.labirinto.fim
                    self._registrar_resolucao_csv(sucesso)

            self.desenhar_labirinto()
            pygame.display.flip()
            self.relogio.tick(60)

        pygame.quit()


# =============================================
# INICIALIZAÇÃO DO PROGRAMA
# =============================================

if __name__ == "__main__":
    simulador = SimuladorLabirinto()
    simulador.executar()
