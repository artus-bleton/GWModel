"""
Global Workspace Theory + Reinforcement Learning
Architecture with emergent module specialization.

Deux niveaux de dynamique :

NIVEAU BAS — chaque step t :
  - Compétition intrinsèque entre modules via promesses v_k (softmax temperature)
  - Seul le module sélectionné contribue fortement au broadcast z_t
  - Credit assignment sparse : gradient proportionnel au poids w_k

NIVEAU HAUT — tous les k steps :
  - Le workspace prend une décision DURE (catégorielle) sur quel module a la main
  - Ce module garde la main pour k steps consécutifs
  - À t+k, le workspace reçoit une pénalité REINFORCE basée sur le vrai retour G
    vs sa baseline b(s_t0) : s'il avait surestimé un module, il est puni
  - Les modules apprennent à calibrer leur v_k pour ne pas être sélectionnés
    dans des états où ils sont incompétents (sous-promesse émergente)

Cette hiérarchie est proche des Options (Sutton 1999) mais entièrement
différentiable et sans structure imposée sur les options elles-mêmes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from typing import Optional, NamedTuple


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

@dataclass
class GWConfig:
    # Dimensions
    state_dim: int     = 64    # dim de l'état d'entrée
    action_dim: int    = 8     # dim de l'espace d'action
    broadcast_dim: int = 32    # dim du vecteur z_t (global workspace)
    num_modules: int   = 6     # K modules en compétition
    hidden_dim: int    = 128   # capacité par module (volontairement limitée)

    # Compétition bas niveau (intrinsèque aux modules)
    tau_init: float  = 2.0    # température softmax initiale (exploration)
    tau_min: float   = 0.1    # température minimale (exploitation)
    tau_decay: float = 0.999  # decay par step

    # Sélection haut niveau (workspace)
    commitment_steps: int = 8   # k : durée d'engagement sur un module
    baseline_lr: float    = 0.01  # lr pour la baseline du workspace (EMA)

    # RL
    gamma: float   = 0.99  # discount factor
    n_steps: int   = 5     # horizon de prédiction des modules

    # Pondération des loss
    lambda_div: float           = 0.05   # diversité inter-modules
    lambda_entropy: float       = 0.01   # entropie sur w_k (exploration bas niveau)
    lambda_ws_reinforce: float  = 0.1    # poids punition workspace haut niveau

    lr: float = 3e-4


# ─────────────────────────────────────────────
# MODULE INDIVIDUEL
# ─────────────────────────────────────────────

class WorkspaceModule(nn.Module):
    """
    Un seul module compétiteur.

    Input  : (s_t, z_{t-1})  →  état courant + broadcast précédent
    Output : (a_k, v_k)      →  proposition d'action + promesse de valeur

    Architecture volontairement petite pour forcer la spécialisation.
    Tous les modules sont identiques structurellement — seule la seed diffère.

    La pression sélective des deux niveaux pousse chaque module à :
      - Promettre précisément (v_k calibré) pour gagner la compétition bas niveau
      - Sous-promettre dans les états où il est incompétent pour éviter d'être
        choisi par le workspace (et le punir)
    → La calibration de confiance émerge naturellement.
    """

    def __init__(self, cfg: GWConfig):
        super().__init__()

        input_dim = cfg.state_dim + cfg.broadcast_dim

        self.trunk = nn.Sequential(
            nn.Linear(input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
        )

        self.action_head = nn.Linear(cfg.hidden_dim, cfg.action_dim)

        # Promesse de valeur — initialisée near-zero pour éviter la domination précoce
        self.value_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, s_t: torch.Tensor, z_prev: torch.Tensor):
        """
        s_t    : (batch, state_dim)
        z_prev : (batch, broadcast_dim)
        →
        a_k    : (batch, action_dim)
        v_k    : (batch,)
        """
        x   = torch.cat([s_t, z_prev], dim=-1)
        h   = self.trunk(x)
        a_k = self.action_head(h)
        v_k = self.value_head(h).squeeze(-1)
        return a_k, v_k


# ─────────────────────────────────────────────
# GLOBAL WORKSPACE (bas niveau — compétition continue)
# ─────────────────────────────────────────────

class GlobalWorkspace(nn.Module):
    """
    Agrège les propositions des K modules via softmax sur leurs promesses v_k.
    Opère à chaque step — compétition soft et continue.

    Le broadcast z_t est la somme pondérée des propositions, projetée dans
    l'espace broadcast. C'est le signal partagé entre tous les modules au step suivant.
    """

    def __init__(self, cfg: GWConfig):
            super().__init__()
            # Projections Q, K, V
            self.W_q = nn.Linear(cfg.state_dim + cfg.broadcast_dim, cfg.action_dim, bias=False)
            self.W_k = nn.Linear(cfg.action_dim, cfg.action_dim, bias=False)
            self.W_v = nn.Linear(cfg.action_dim, cfg.action_dim, bias=False)
            self.projector = nn.Linear(cfg.action_dim, cfg.broadcast_dim)
            self.d_k = cfg.action_dim

        def forward(self, actions, values, tau, s_t, z_prev):
            # Q depuis l'état global : (batch, 1, d_k)
            q_input = torch.cat([s_t, z_prev], dim=-1)
            Q = self.W_q(q_input).unsqueeze(1)

            # K et V depuis les propositions des modules : (batch, K, d_k)
            K = self.W_k(actions)
            V = self.W_v(actions)

            # Scores d'attention : (batch, 1, K)
            scores = torch.bmm(Q, K.transpose(1, 2)) / (self.d_k ** 0.5)
            w = F.softmax(scores / tau, dim=-1).squeeze(1)  # (batch, K)

            # Agrégation pondérée
            agg = (w.unsqueeze(-1) * V).sum(dim=1)  # (batch, d_k)
            z_t = self.projector(agg)

            return z_t, w


# ─────────────────────────────────────────────
# SELECTION HEAD (haut niveau — décision dure du workspace)
# ─────────────────────────────────────────────

class SelectionHead(nn.Module):
    """
    Le workspace comme meta-décideur temporel.

    Tous les k steps, il observe l'état s_t et choisit DUIREMENT quel module
    aura la main pour les k prochains steps. La décision est catégorielle
    (Gumbel-Softmax pour rester différentiable en entraînement).

    Il possède aussi une baseline b(s_t) pour centrer le signal REINFORCE
    et réduire la variance du gradient.

    Signal de punition (REINFORCE) :
        L_ws = -log p(m* | s_t0) * (G_{t0:t0+k} - b(s_t0))

    Si G < b → le module choisi a déçu → le workspace est pénalisé pour ce choix
    dans cet état. Il apprend à ne plus sélectionner ce module dans des états similaires.
    """

    def __init__(self, cfg: GWConfig):
        super().__init__()
        self.cfg = cfg

        # Politique de sélection : (s_t, z_t) → logits sur K modules
        self.selector = nn.Sequential(
            nn.Linear(cfg.state_dim + cfg.broadcast_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.num_modules),
        )

        # Baseline de valeur : b(s_t) → scalar
        # Entraînée séparément (MSE sur les retours observés)
        self.baseline = nn.Sequential(
            nn.Linear(cfg.state_dim + cfg.broadcast_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, s_t: torch.Tensor, z_t: torch.Tensor, hard: bool = False):
        """
        s_t  : (batch, state_dim)
        z_t  : (batch, broadcast_dim)
        hard : True en inférence (argmax), False en training (Gumbel-Softmax)

        Retourne :
            module_idx  : (batch,) int        — module sélectionné
            log_prob    : (batch,)             — log p(m* | s_t) pour REINFORCE
            b           : (batch,)             — baseline
            selection_w : (batch, K)           — poids de sélection (soft)
        """
        x      = torch.cat([s_t, z_t], dim=-1)
        logits = self.selector(x)                            # (batch, K)
        b      = self.baseline(x).squeeze(-1)               # (batch,)

        dist       = torch.distributions.Categorical(logits=logits)
        module_idx = dist.sample()                           # (batch,)
        log_prob   = dist.log_prob(module_idx)              # (batch,)

        # Gumbel-Softmax pour un masking doux différentiable
        selection_w = F.gumbel_softmax(logits, tau=0.5, hard=hard)  # (batch, K)

        return module_idx, log_prob, b, selection_w


# ─────────────────────────────────────────────
# BUFFER DE DÉCISIONS DU WORKSPACE
# ─────────────────────────────────────────────

class SelectionRecord(NamedTuple):
    """Enregistrement d'une décision de sélection du workspace."""
    module_idx: torch.Tensor  # (batch,)
    log_prob:   torch.Tensor  # (batch,)
    baseline:   torch.Tensor  # (batch,)
    rewards:    list          # récompenses accumulées (rempli progressivement)


class SelectionBuffer:
    """
    Buffer des décisions en cours du workspace.

    À chaque décision (tous les k steps), on crée un SelectionRecord.
    À chaque step, on ajoute la récompense observée au record en cours.
    À t0+k, on calcule G et on émet la loss REINFORCE.
    """

    def __init__(self, cfg: GWConfig):
        self.cfg     = cfg
        self.current: Optional[SelectionRecord] = None
        self.step_in_commitment = 0

    def new_decision(
        self,
        module_idx: torch.Tensor,
        log_prob:   torch.Tensor,
        baseline:   torch.Tensor,
    ):
        self.current = SelectionRecord(
            module_idx=module_idx,
            log_prob=log_prob,
            baseline=baseline,
            rewards=[],
        )
        self.step_in_commitment = 0

    def add_reward(self, reward: torch.Tensor):
        if self.current is not None:
            self.current.rewards.append(reward)
            self.step_in_commitment += 1

    def is_commitment_over(self) -> bool:
        return self.step_in_commitment >= self.cfg.commitment_steps

    def compute_workspace_loss(self) -> Optional[torch.Tensor]:
        """
        Loss REINFORCE du workspace à la fin d'un engagement.

            G        = Σ γ^i * r_{t0+i}
            advantage = (G - baseline).detach()
            L_ws     = -log_prob * advantage   +   0.5 * MSE(baseline, G)

        Le detach() sur l'avantage est crucial : on ne backpropage pas
        à travers G dans log_prob, seulement dans baseline séparément.

        Si G < baseline → avantage négatif → -log_prob * avantage > 0
        → le workspace est pénalisé pour avoir sélectionné ce module dans cet état.
        """
        if self.current is None or len(self.current.rewards) == 0:
            return None

        cfg = self.cfg
        G   = torch.zeros_like(self.current.rewards[0])
        for i, r in enumerate(self.current.rewards):
            G = G + (cfg.gamma ** i) * r

        advantage    = (G - self.current.baseline).detach()
        loss_reinforce = -(self.current.log_prob * advantage).mean()
        loss_baseline  = F.mse_loss(self.current.baseline, G.detach())

        return loss_reinforce + 0.5 * loss_baseline


# ─────────────────────────────────────────────
# SYSTÈME COMPLET
# ─────────────────────────────────────────────

class GlobalWorkspaceSystem(nn.Module):
    """
    Système complet à deux niveaux.

    ── Bas niveau (chaque step) ──────────────────────────────────────────────
    1. Chaque module f_k(s_t, z_{t-1}) → (a_k, v_k)
    2. Workspace agrège via softmax sur v_k → z_t, w
    3. Le module sélectionné par le haut niveau reçoit un boost (masking doux)
    4. Action finale depuis z_t modulé

    ── Haut niveau (tous les k steps) ────────────────────────────────────────
    1. SelectionHead observe (s_t, z_t) → choisit m* pour k steps
    2. Pendant k steps, m* a sa contribution amplifiée dans le broadcast
    3. À t+k : loss REINFORCE si G < baseline

    ── Signals d'apprentissage ───────────────────────────────────────────────
    L_value    : MSE(v_k, R_{t+n}) * w_k          (sparse, bas niveau)
    L_div      : cos²(a_i, a_j) inter-modules      (diversité)
    L_entropy  : -H(w)                             (exploration bas niveau)
    L_ws       : REINFORCE + MSE(baseline, G)      (haut niveau)
    """

    def __init__(self, cfg: GWConfig):
        super().__init__()
        self.cfg = cfg

        self.modules_list = nn.ModuleList([
            WorkspaceModule(cfg) for _ in range(cfg.num_modules)
        ])
        self.workspace      = GlobalWorkspace(cfg)
        self.selection_head = SelectionHead(cfg)
        self.policy_head    = nn.Sequential(
            nn.Linear(cfg.broadcast_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.action_dim),
        )

        self.selection_buffer = SelectionBuffer(cfg)
        self.register_buffer('z_init', torch.zeros(1, cfg.broadcast_dim))
        self.tau        = cfg.tau_init
        self.step_count = 0
        self._current_selection_w: Optional[torch.Tensor] = None

    def forward(
        self,
        s_t:      torch.Tensor,
        z_prev:   Optional[torch.Tensor] = None,
        reward:   Optional[torch.Tensor] = None,
        training: bool = True,
    ):
        batch = s_t.shape[0]
        if z_prev is None:
            z_prev = self.z_init.expand(batch, -1)

        # ── 1. Modules → propositions ──
        all_a, all_v = [], []
        for mod in self.modules_list:
            a_k, v_k = mod(s_t, z_prev)
            all_a.append(a_k)
            all_v.append(v_k)
        all_a = torch.stack(all_a, dim=1)   # (batch, K, action_dim)
        all_v = torch.stack(all_v, dim=1)   # (batch, K)

        # ── 2. Broadcast préliminaire (attention workspace) ──
        z_t_raw, w = self.workspace(all_a, all_v, self.tau, s_t, z_prev)

        # ── 3. Décision haut niveau ──
        if training:
            # Accumuler la récompense du step précédent
            ws_loss = None
            if reward is not None:
                self.selection_buffer.add_reward(reward)

            # Fin d'engagement → loss + nouvelle décision
            if self.selection_buffer.is_commitment_over():
                ws_loss = self.selection_buffer.compute_workspace_loss()
                need_new = True
            else:
                need_new = self.selection_buffer.current is None

            if need_new:
                module_idx, log_prob, baseline, selection_w = self.selection_head(
                    s_t, z_t_raw, all_a, hard=False
                )
                self.selection_buffer.new_decision(module_idx, log_prob, baseline)
                self._current_selection_w = selection_w

        else:  # inférence
            ws_loss = None
            # Respect du commitment en inférence
            if (self._current_selection_w is None
                    or self._inference_step >= self.cfg.commitment_steps):
                _, _, _, selection_w = self.selection_head(
                    s_t, z_t_raw, all_a, hard=True
                )
                self._current_selection_w = selection_w
                self._inference_step = 0
            else:
                self._inference_step += 1

        selection_w = self._current_selection_w  # (batch, K)

        # ── 4. Broadcast final modulé ──
        w_combined = w * selection_w
        w_combined = w_combined / (w_combined.sum(dim=-1, keepdim=True) + 1e-8)
        agg = (w_combined.unsqueeze(-1) * all_a).sum(dim=1)
        z_t = self.workspace.projector(agg)

        # ── 5. Action finale ──
        action_selected = (selection_w.unsqueeze(-1) * all_a).sum(dim=1)
        action = action_selected + 0.1 * self.policy_head(z_t)  # résiduelle

        return action, z_t, w, w_combined, all_v, all_a, ws_loss, selection_w

    def decay_temperature(self):
        self.tau = max(self.cfg.tau_min, self.tau * self.cfg.tau_decay)
        self.step_count += 1

    def compute_loss(
        self,
        all_v:       torch.Tensor,
        w:           torch.Tensor,
        all_a:       torch.Tensor,
        returns:     torch.Tensor,
        action_loss: torch.Tensor,
        ws_loss:     Optional[torch.Tensor],
    ) -> dict:
        cfg = self.cfg

        # Loss valeur bas niveau (sparse credit assignment)
        td_errors  = (all_v - returns.unsqueeze(1)) ** 2
        loss_value = (td_errors * w.detach()).mean()

        # Diversité inter-modules
        a_norm     = F.normalize(all_a, dim=-1)
        sim_matrix = torch.bmm(a_norm, a_norm.transpose(1, 2))
        K          = cfg.num_modules
        mask       = ~torch.eye(K, dtype=torch.bool, device=all_a.device)
        loss_div   = (sim_matrix[:, mask] ** 2).mean()

        # Entropie bas niveau (exploration)
        entropy      = -(w * (w + 1e-8).log()).sum(dim=-1).mean()
        loss_entropy = -entropy

        # Loss workspace haut niveau
        loss_ws = ws_loss if ws_loss is not None else torch.tensor(0.0)

        loss_total = (
            action_loss
            + loss_value
            + cfg.lambda_div            * loss_div
            + cfg.lambda_entropy        * loss_entropy
            + cfg.lambda_ws_reinforce   * loss_ws
        )

        return {
            'total':        loss_total,
            'action':       action_loss,
            'value':        loss_value,
            'div':          loss_div,
            'entropy':      entropy,
            'ws':           loss_ws,
            'tau':          self.tau,
            'w_max':        w.max(dim=-1).values.mean(),
            'has_ws_loss':  ws_loss is not None,
        }


# ─────────────────────────────────────────────
# TRAINING STEP
# ─────────────────────────────────────────────

def train_step(
    system:        GlobalWorkspaceSystem,
    optimizer:     torch.optim.Optimizer,
    s_batch:       torch.Tensor,
    z_prev_batch:  torch.Tensor,
    returns_batch: torch.Tensor,
    reward_batch:  Optional[torch.Tensor] = None,
) -> dict:
    optimizer.zero_grad()

    action, z_t, w, w_combined, all_v, all_a, ws_loss, selection_w = system(
        s_batch, z_prev_batch, reward=reward_batch, training=True
    )

    # Policy loss proxy (à remplacer par PPO/SAC selon la tâche)
    action_loss = -all_v.mean() * 0.1

    losses = system.compute_loss(
        all_v=all_v,
        w=w,
        all_a=all_a,
        returns=returns_batch,
        action_loss=action_loss,
        ws_loss=ws_loss,
    )

    losses['total'].backward()
    torch.nn.utils.clip_grad_norm_(system.parameters(), max_norm=1.0)
    optimizer.step()
    system.decay_temperature()

    return {k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in losses.items()}


# ─────────────────────────────────────────────
# MONITORING
# ─────────────────────────────────────────────

def measure_specialization(
    system:  GlobalWorkspaceSystem,
    s_batch: torch.Tensor,
) -> dict:
    """
    Métriques d'émergence.

    dominance_rate    : fréquence où un module domine bas niveau (w > 0.5)
    effective_K       : nb effectif de modules utilisés  ↓ = spécialisation
    sim_mean          : similarité cosinus inter-modules  ↓ = bonne diversité
    selection_entropy : entropie de la politique haut niveau  ↓ = workspace décisif
    """
    with torch.no_grad():
        _, _, w, _, _, all_a, _, selection_w = system(s_batch, training=False)

    dominance_rate = (w.max(dim=-1).values > 0.5).float().mean().item()
    effective_K    = (1.0 / (w ** 2).sum(dim=-1)).mean().item()

    a_norm   = F.normalize(all_a, dim=-1)
    sim      = torch.bmm(a_norm, a_norm.transpose(1, 2))
    K        = system.cfg.num_modules
    mask     = ~torch.eye(K, dtype=torch.bool, device=all_a.device)
    sim_mean = sim[:, mask].abs().mean().item()

    sel_entropy = -(selection_w * (selection_w + 1e-8).log()).sum(dim=-1).mean().item()

    return {
        'dominance_rate':    dominance_rate,
        'effective_K':       effective_K,
        'sim_mean':          sim_mean,
        'selection_entropy': sel_entropy,
    }


# ─────────────────────────────────────────────
# EXEMPLE D'UTILISATION
# ─────────────────────────────────────────────

if __name__ == '__main__':
    cfg = GWConfig(
        state_dim=64, action_dim=8, broadcast_dim=32,
        num_modules=6, hidden_dim=128,
        tau_init=2.0, tau_min=0.1, tau_decay=0.999,
        commitment_steps=8, baseline_lr=0.01,
        lambda_div=0.05, lambda_entropy=0.01, lambda_ws_reinforce=0.1,
        lr=3e-4, n_steps=5, gamma=0.99,
    )

    system    = GlobalWorkspaceSystem(cfg)
    optimizer = torch.optim.Adam(system.parameters(), lr=cfg.lr)

    print(f"Params totaux         : {sum(p.numel() for p in system.parameters()):,}")
    print(f"Params par module     : {sum(p.numel() for p in system.modules_list[0].parameters()):,}")
    print(f"Params selection head : {sum(p.numel() for p in system.selection_head.parameters()):,}")
    print()

    batch_size = 32
    z_prev     = torch.zeros(batch_size, cfg.broadcast_dim)
    returns    = torch.randn(batch_size)

    print(f"Simulation d'un cycle complet ({cfg.commitment_steps} steps d'engagement)...")
    for step in range(cfg.commitment_steps + 2):
        s_batch = torch.randn(batch_size, cfg.state_dim)
        reward  = torch.randn(batch_size) * 0.5
        losses  = train_step(system, optimizer, s_batch, z_prev, returns, reward)
        tag     = " ← WS REINFORCE déclenché" if losses.get('has_ws_loss') else ""
        print(f"  step {step:2d} | total={losses['total']:+.3f} "
              f"| value={losses['value']:.3f} "
              f"| ws={losses['ws']:+.3f} "
              f"| tau={losses['tau']:.3f}{tag}")

    print()
    spec = measure_specialization(system, torch.randn(batch_size, cfg.state_dim))
    print("Métriques de spécialisation (début d'entraînement) :")
    for k, v in spec.items():
        print(f"  {k:25s} = {v:.4f}")

    print()
    print("Dynamique attendue en entraînement long :")
    print("  effective_K       → descend sous num_modules  (spécialisation)")
    print("  sim_mean          → 0                         (diversité maximale)")
    print("  selection_entropy → 0                         (workspace décisif)")
    print("  ws loss           → 0                         (workspace bien calibré)")
