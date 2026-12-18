"""Streaming Subspace Tracking (SST).

Reference implementation of the merger used for all SST numbers in
"Oblivion-Resistant Continual Model Merging via Streaming Subspace Tracking"
(AAAI-2027).

For each tracked parameter matrix the merger maintains three sufficient
statistics, updated online as task vectors arrive:

* ``S``  -- the cumulative task vector (exact sum of arrived task vectors),
* ``U, V`` -- the rank-``r`` principal subspaces of ``S`` (truncated SVD),
* ``W_t`` -- a compact ``r x r`` state matrix per task, ``W_t = Uᵀ Δ_t V``.

When a new task ``T+1`` arrives, ``S`` and its subspaces are recomputed and all
earlier state matrices are *aligned* into the new basis via the change-of-basis
rotations ``L = U_newᵀ U_old`` and ``R = V_old V_newᵀ``::

    W_t  <-  L W_t R          (state-matrix alignment)

MLP matrices additionally store a low-rank *residual* of the component that
falls outside the rank-``r`` subspace at arrival time; the residual is frozen
(never rotated).

At inference the per-task vector is reconstructed data-free in closed form::

    Δ_t  =  (tr(Σ)/min(m,n)) U Vᵀ          (isotropic spectral calibration)
            + β_c ( U W_t Vᵀ - (1/T) S )   (centered task-specific component)
            + β_c  R̃_t                      (MLP residual refinement)

where ``β_c`` is a per-layer coefficient shared by all tasks, obtained as the
closed-form least-squares solution clipped to ``[β_0, β_max]``.

This single class is the flattened, production path of the staged research
implementation (adaptive rank + null-space residual + pooled LSE ``β_c``); every
numeric operation mirrors that path so the two are bit-for-bit equivalent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .base import ContinualMerger

# Tensors returned by truncated-SVD residual storage: (U_s, sigma_s, V_s).
_Residual = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _is_tracked_2d(key: str, shape: torch.Size) -> bool:
    """A parameter is tracked in subspace form iff it is a 2-D weight matrix
    that is not the CLIP ``text_projection`` (handled as a running mean)."""
    return len(shape) == 2 and "text_projection" not in key


class SST(ContinualMerger):
    """Streaming Subspace Tracking continual merger."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        r_min: int = 8,
        eta: float = 0.95,
        budget_multiplier: float = 1.0,
        beta_0: float = 0.1,
        beta_max: float = 1.0,
        beta_fallback: float = 0.4,
        residual_ratio: float = 0.25,
        min_tracked_dim: int = 32,
        align: bool = True,
        use_residual: bool = True,
        reconstruction: str = "full",
    ) -> None:
        super().__init__()
        self.device = device

        # --- hyperparameters (paper defaults) ---
        self.r_min = int(r_min)
        self.eta = float(eta)
        self.budget_multiplier = float(budget_multiplier)
        self.beta_0 = float(beta_0)
        self.beta_max = float(beta_max)
        self.beta_fallback = float(beta_fallback)
        self.residual_ratio = float(residual_ratio)
        self.min_tracked_dim = int(min_tracked_dim)

        # --- component-ablation switches (defaults = full method) ---
        #   align=False        : w/o state-matrix alignment (earlier states left stale)
        #   use_residual=False : w/o MLP residual refinement
        #   reconstruction     : "full"      -> isotropic base + centered task term (+residual)
        #                        "direct"    -> U W_t Vᵀ only (no base/beta/centering/residual)
        #                        "base_only" -> isotropic base shared by all tasks (no per-task term)
        if reconstruction not in ("full", "direct", "base_only"):
            raise ValueError(f"reconstruction must be full|direct|base_only, got {reconstruction!r}")
        self.align = bool(align)
        self.use_residual = bool(use_residual)
        self.reconstruction = str(reconstruction)

        # --- streaming state ---
        self.running_sum: Dict[str, torch.Tensor] = {}            # S  (m x n)
        self._running_mean_1d: Dict[str, torch.Tensor] = {}       # 1-D params / text_projection
        self._U_basis: Dict[str, torch.Tensor] = {}               # U  (m x r)
        self._V_basis: Dict[str, torch.Tensor] = {}               # Vᵀ (r x n)
        self._state_matrices: Dict[str, List[torch.Tensor]] = {}  # W_t (r x r), on CPU
        # Frozen MLP residuals: key -> [ (U_s, sigma_s, V_s) | None ] indexed by task.
        self._residuals: Dict[str, List[Optional[_Residual]]] = {}

        # --- rank schedule (fixed at the second arrival) ---
        self._layer_rank: Dict[str, int] = {}
        self._rank_frozen: bool = False

        # --- per-evaluation caches (invalidated on add_task) ---
        self._svd_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._beta_cache: Dict[str, float] = {}

        # --- diagnostics ---
        self._rank_diag: Dict[str, Any] = {}

    @property
    def produces_per_task_vectors(self) -> bool:
        return True

    @property
    def default_alpha(self) -> float:
        return 1.0

    # ------------------------------------------------------------------
    #  Rank schedule
    # ------------------------------------------------------------------
    def _provisional_rank(self, min_dim: int) -> int:
        """Rank used before the schedule is frozen: ``⌊min_dim / max(8, T)⌋``.

        At the very first arrival (T=1) this is ``⌊min_dim / 8⌋``.
        """
        return max(1, min_dim // max(8, self.task_count))

    def _freeze_rank_schedule(self) -> None:
        """Fix the per-layer rank once ``S_2`` is available (second arrival).

        For every eligible layer (2-D, ``min(m,n) >= min_tracked_dim``) the rank
        is the smallest ``r`` whose top-``r`` singular values capture a fraction
        ``eta`` of the spectral mass, clipped to ``[r_min, min(m,n)]`` and scaled
        down to respect a global squared-rank budget
        ``B = budget_multiplier * Σ_c ⌊min_c / 8⌋²``.
        """
        eligible: List[str] = []
        r_energy: Dict[str, int] = {}
        r_base: Dict[str, int] = {}
        min_dims: Dict[str, int] = {}

        for key, summed in self.running_sum.items():
            if not _is_tracked_2d(key, summed.shape):
                continue
            mn = min(summed.shape)
            if mn < self.min_tracked_dim:
                continue
            eligible.append(key)
            min_dims[key] = mn

            sig = torch.linalg.svdvals(summed)                 # descending
            cum_frac = torch.cumsum(sig, dim=0) / sig.sum().clamp(min=1e-12)
            target = torch.tensor(self.eta, device=cum_frac.device, dtype=cum_frac.dtype)
            r_e = int(torch.searchsorted(cum_frac, target).item()) + 1
            r_energy[key] = max(self.r_min, min(r_e, mn))
            r_base[key] = self._provisional_rank(mn)           # ⌊mn / 8⌋ at T=2

        if not eligible:
            self._rank_frozen = True
            self._rank_diag = {"n_eligible": 0}
            return

        budget = self.budget_multiplier * sum(r_base[k] ** 2 for k in eligible)
        total = sum(r_energy[k] ** 2 for k in eligible)
        scale = 1.0 if total <= budget else (budget / total) ** 0.5

        for key in eligible:
            r_c = r_energy[key]
            if scale < 1.0:
                r_c = int(r_c * scale)                         # floor
            self._layer_rank[key] = max(self.r_min, min(r_c, min_dims[key]))

        rcs = [self._layer_rank[k] for k in eligible]
        self._rank_diag = {
            "n_eligible": len(eligible),
            "budget": float(budget),
            "sum_r_energy_sq": float(total),
            "scale": float(scale),
            "r_final_min": int(min(rcs)),
            "r_final_max": int(max(rcs)),
            "r_final_mean": float(sum(rcs) / len(rcs)),
            "per_layer_rank": {k: int(self._layer_rank[k]) for k in eligible},
        }
        self._rank_frozen = True

    def _rank_of(self, key: str, min_dim: int) -> int:
        return self._layer_rank.get(key, self._provisional_rank(min_dim))

    # ------------------------------------------------------------------
    #  Streaming update
    # ------------------------------------------------------------------
    def add_task(self, task_vector, **kwargs) -> None:
        self._svd_cache.clear()
        self._beta_cache.clear()
        self.task_count += 1
        K = self.task_count

        # Pass 1: accumulate S (exact sum) / running mean for 1-D params.
        for key, param in task_vector.vector.items():
            p = param.to(self.device)
            if not _is_tracked_2d(key, p.shape):
                if key not in self._running_mean_1d:
                    self._running_mean_1d[key] = p.clone().float()
                else:
                    self._running_mean_1d[key] += (p.float() - self._running_mean_1d[key]) / K
                continue
            if key not in self.running_sum:
                self.running_sum[key] = p.clone()
            else:
                self.running_sum[key] = self.running_sum[key] + p

        # Fix the rank schedule once, at the second arrival.
        if K == 2 and not self._rank_frozen:
            self._freeze_rank_schedule()

        # Pass 2: recompute subspaces, align earlier states, project new task.
        for key, param in task_vector.vector.items():
            p = param.to(self.device)
            if not _is_tracked_2d(key, p.shape):
                continue

            r = self._rank_of(key, min(p.shape))
            U_all, _, V_all = torch.linalg.svd(self.running_sum[key], full_matrices=False)
            U_new, V_new = U_all[:, :r], V_all[:r, :]

            if key not in self._U_basis:
                W_1 = U_new.T @ p @ V_new.T
                self._state_matrices[key] = [W_1.cpu()]
            else:
                if self.align:
                    U_old, V_old = self._U_basis[key], self._V_basis[key]
                    L = U_new.T @ U_old                        # r x r_old
                    R = V_old @ V_new.T                        # r_old x r
                    aligned: List[torch.Tensor] = []
                    for W_old in self._state_matrices[key]:
                        W_dev = W_old.to(self.device)
                        r_w = W_dev.shape[0]
                        aligned.append((L[:, :r_w] @ W_dev @ R[:r_w, :]).cpu())
                else:
                    # ablation: leave earlier state matrices in their stale basis.
                    aligned = list(self._state_matrices[key])
                aligned.append((U_new.T @ p @ V_new.T).cpu())
                self._state_matrices[key] = aligned

            self._U_basis[key] = U_new
            self._V_basis[key] = V_new

        # Extract and freeze the MLP residual of the newly arrived task.
        if not (self.use_residual and self.reconstruction == "full"):
            return
        new_idx = K - 1
        for key, param in task_vector.vector.items():
            p = param.to(self.device)
            if not _is_tracked_2d(key, p.shape):
                continue
            if not self._residual_eligible(key, p.shape):
                self._residuals.setdefault(key, []).append(None)
                continue
            U, V = self._U_basis[key], self._V_basis[key]
            W_t = self._state_matrices[key][new_idx].to(self.device)
            s = max(1, int(round(U.shape[1] * self.residual_ratio)))
            self._residuals.setdefault(key, []).append(self._extract_residual(p, U, W_t, V, s))

    def _residual_eligible(self, key: str, shape: torch.Size) -> bool:
        """MLP weight matrices with ``min(m, n) >= min_tracked_dim``."""
        return min(shape) >= self.min_tracked_dim and "mlp." in key.lower()

    @staticmethod
    def _extract_residual(
        p: torch.Tensor, U: torch.Tensor, W: torch.Tensor, V: torch.Tensor, s: int
    ) -> _Residual:
        """Rank-``s`` truncated SVD of the out-of-subspace part ``p - U W V``."""
        perp = p - U @ W @ V
        s = max(1, min(s, *perp.shape))
        Us, sig, Vs = torch.linalg.svd(perp, full_matrices=False)
        return Us[:, :s].cpu(), sig[:s].cpu(), Vs[:s, :].cpu()

    # ------------------------------------------------------------------
    #  Reconstruction
    # ------------------------------------------------------------------
    def _reconstruct(self, key: str, task_idx: int) -> torch.Tensor:
        """``U W_t Vᵀ`` in the current basis (pad/truncate for rank changes)."""
        W = self._state_matrices[key][task_idx].to(self.device)
        U, V = self._U_basis[key], self._V_basis[key]
        r_b, r_w = U.shape[1], W.shape[0]
        if r_w < r_b:
            W = torch.nn.functional.pad(W, (0, r_b - r_w, 0, r_b - r_w))
        elif r_w > r_b:
            W = W[:r_b, :r_b]
        return U @ W @ V

    def _full_svd(self, key: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full (thin) SVD of ``S``, cached for the duration of one evaluation."""
        cached = self._svd_cache.get(key)
        if cached is None:
            cached = torch.linalg.svd(self.running_sum[key], full_matrices=False)
            self._svd_cache[key] = cached
        return cached

    def _isotropic(self, key: str) -> torch.Tensor:
        """``(tr(Σ)/min(m,n)) U Vᵀ`` -- the isotropic spectral calibration."""
        U, S, V = self._full_svd(key)
        return torch.linalg.multi_dot((U, torch.diag(torch.ones_like(S) * S.mean()), V))

    def _compute_beta_c(self, key: str) -> float:
        """Closed-form least-squares coefficient shared by all tasks of a layer.

        ``β_c = Σ_t ⟨b_t, U W_t Vᵀ - a⟩ / Σ_t ‖b_t‖²`` with
        ``a`` the isotropic base, ``b_t = U W_t Vᵀ - (1/T) S``, clipped to
        ``[β_0, β_max]``. Degenerate layers fall back to a fixed coefficient.
        """
        summed = self.running_sum[key]
        if min(summed.shape) < self.min_tracked_dim or self.task_count == 0:
            return self.beta_fallback
        a = self._isotropic(key)
        s_over_k = summed / self.task_count
        num = den = 0.0
        for t in range(self.task_count):
            recon = self._reconstruct(key, t)
            b_t = recon - s_over_k
            num += float(((recon - a) * b_t).sum().item())
            den += float((b_t * b_t).sum().item())
        if den < 1e-12:
            return self.beta_fallback
        return max(self.beta_0, min(self.beta_max, num / den))

    def _beta_of(self, key: str) -> float:
        if key not in self._beta_cache:
            self._beta_cache[key] = self._compute_beta_c(key)
        return self._beta_cache[key]

    def get_task_vector(self, task_idx: int) -> Dict[str, torch.Tensor]:
        assert 0 <= task_idx < self.task_count
        result: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key in set(self.running_sum) | set(self._running_mean_1d):
                if key not in self.running_sum:
                    result[key] = self._running_mean_1d[key].clone()
                    continue
                summed = self.running_sum[key]
                if not _is_tracked_2d(key, summed.shape):
                    result[key] = summed / self.task_count
                    continue

                if self.reconstruction == "direct":
                    result[key] = self._reconstruct(key, task_idx)      # U W_t Vᵀ only
                    continue
                if self.reconstruction == "base_only":
                    result[key] = self._isotropic(key)                  # shared base, no per-task term
                    continue

                beta_c = self._beta_of(key)
                out = self._isotropic(key)
                out = out + beta_c * (self._reconstruct(key, task_idx) - summed / self.task_count)

                residuals = self._residuals.get(key)
                if residuals is not None and task_idx < len(residuals) and residuals[task_idx] is not None:
                    Us, sig, Vs = (t.to(self.device) for t in residuals[task_idx])
                    out = out + beta_c * ((Us * sig.unsqueeze(0)) @ Vs)
                result[key] = out
        return result

    # ------------------------------------------------------------------
    #  Diagnostics
    # ------------------------------------------------------------------
    def rank_diag_summary(self) -> Dict[str, Any]:
        return dict(self._rank_diag)
