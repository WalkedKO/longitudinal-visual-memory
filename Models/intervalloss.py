import torch
import torch.nn as nn
import torch.nn.functional as F


class NormalizedMLPProjection(nn.Module):
    """
    Maps a vector of shape (B, in_dim) -> (B, n_tokens, d_l)
    with normalization layers.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        n_tokens: int,
        d_l: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_l = d_l
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_tokens * d_l, bias=True),
            nn.LayerNorm(n_tokens * d_l),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)  # (B, n_tokens * d_l)
        return out.view(x.size(0), self.n_tokens, self.d_l)


class IntervalChangeFusion(nn.Module):
    """
    Constructs soft prompt from the
    current abnormality profile and visual changes distributed across anatomical regions:
      1. Abnormality status pathway:
           u = Phi_e((1 / R) * sum_r mean_N(R_hat_r))
           logits = Classifier(sg(u)) -> (B, K, 2)
           q = positive class probabilities -> (B, K)
           q_c = pseudo_labels (if training & provided) else q
           S = B_s + gamma_s * P_s(q_c) -> (B, n, d_l)
      2. Distributed change evidence pathway:
           Delta = stack(delta_1, ..., delta_R) -> (B, R, d_v)
           A_c = Attn(Q_c, sg(Delta)) -> (B, n, d_v)
           a_bar_c = mean_n(A_c) -> (B, d_v)
           Z = gamma_c * P_c(a_bar_c) -> (B, n, d_l)
      3. Final soft prompt:
           U = S + Z -> (B, n, d_l)
    """

    def __init__(
        self,
        d_v: int,
        d_l: int,
        n_prompt_tokens: int,
        num_abnormalities: int = 18,
        d_u: int | None = None,
        proj_hidden_dim: int | None = None,
        num_heads: int = 4,
        dropout: float = 0.0,
        init_gamma_s: float = 1.0,
        init_gamma_c: float = 1.0,
    ):
        super().__init__()
        d_u = d_u or d_v
        proj_hidden_dim = proj_hidden_dim or max(d_l, 2 * d_v)

        self.n_prompt_tokens = n_prompt_tokens
        self.d_l = d_l
        self.num_abnormalities = num_abnormalities

        # --- Status pathway ---
        # Phi_e maps pooled regional features (d_v) -> u (d_u)
        self.phi_e = nn.Sequential(
            nn.Linear(d_v, d_u, bias=True),
            nn.LayerNorm(d_u),
        )
        # Lightweight classifier mapping sg(u) -> logits of shape (B, K, 2)
        self.classifier = nn.Linear(d_u, num_abnormalities * 2, bias=True)

        # Normalized multilayer projection P_s: R^K -> R^(n x d_l)
        self.proj_s = NormalizedMLPProjection(
            in_dim=num_abnormalities,
            hidden_dim=proj_hidden_dim,
            n_tokens=n_prompt_tokens,
            d_l=d_l,
            dropout=dropout,
        )

        # Learned base prompt B_s in R^(n x d_l) and learned scalar gamma_s
        self.b_s = nn.Parameter(torch.randn(n_prompt_tokens, d_l) * 0.02)
        self.gamma_s = nn.Parameter(torch.tensor(float(init_gamma_s)))

        # --- Distributed change evidence pathway ---
        # Learnable queries Q_c in R^(n x d_v)
        self.q_c = nn.Parameter(torch.randn(n_prompt_tokens, d_v) * 0.02)
        self.change_attn = nn.MultiheadAttention(
            embed_dim=d_v,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Normalized multilayer projection P_c: R^(d_v) -> R^(n x d_l)
        self.proj_c = NormalizedMLPProjection(
            in_dim=d_v,
            hidden_dim=proj_hidden_dim,
            n_tokens=n_prompt_tokens,
            d_l=d_l,
            dropout=dropout,
        )

        # Learned scalar gamma_c
        self.gamma_c = nn.Parameter(torch.tensor(float(init_gamma_c)))

    @staticmethod
    def _pool_regions(r_hat_regions: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """
        Computes (1 / R) * sum_{r=1}^R mean_N(R_hat_r) -> shape (B, d_v).
        Supports either:
          - list of R tensors, each of shape (B, N_r, d_v)
          - tensor of shape (B, R, N, d_v)
        """
        if isinstance(r_hat_regions, torch.Tensor):
            # Mean over token dim N -> (B, R, d_v), then mean over region dim R -> (B, d_v)
            return r_hat_regions.mean(dim=2).mean(dim=1)

        if len(r_hat_regions) == 0:
            raise ValueError("r_hat_regions must contain at least one region tensor.")

        region_means = [r_hat.mean(dim=1) for r_hat in r_hat_regions]  # each (B, d_v)
        return torch.stack(region_means, dim=0).mean(dim=0)  # (B, d_v)

    @staticmethod
    def _stack_deltas(delta_regions: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """
        Stacks delta_1, ..., delta_R into Delta of shape (B, R, d_v).
        Each element can have shape (B, 1, d_v) or (B, d_v), or input can be (B, R, d_v) / (B, R, 1, d_v).
        """
        if isinstance(delta_regions, torch.Tensor):
            if delta_regions.dim() == 4:  # (B, R, 1, d_v)
                return delta_regions.squeeze(2)
            return delta_regions  # (B, R, d_v)

        if len(delta_regions) == 0:
            raise ValueError("delta_regions must contain at least one delta tensor.")

        squeezed = [d.squeeze(1) if d.dim() == 3 and d.size(1) == 1 else d for d in delta_regions]
        return torch.stack(squeezed, dim=1)  # (B, R, d_v)

    def forward(
        self,
        r_hat_regions: list[torch.Tensor] | torch.Tensor,
        delta_regions: list[torch.Tensor] | torch.Tensor,
        pseudo_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            r_hat_regions: Difference-enhanced regional tokens R_hat_r,
                           list of R tensors (B, N_r, d_v) or tensor (B, R, N, d_v).
            delta_regions: Regional difference tokens delta_r,
                           list of R tensors (B, 1, d_v) or (B, d_v), or tensor (B, R, d_v).
            pseudo_labels: Optional report-derived binary labels y* of shape (B, K)
                           with values in {0, 1}. Used when self.training is True.

        Returns:
            Dictionary containing:
              - "u": (B, d_u) aggregated regional status embedding
              - "logits": (B, K, 2) abnormality classification logits
              - "probs": (B, K) positive-class probabilities q
              - "s": (B, n, d_l) status prompt S
              - "z": (B, n, d_l) change prompt Z
              - "prompt": (B, n, d_l) final soft prompt U = S + Z
        """
        batch_size = (
            r_hat_regions.size(0)
            if isinstance(r_hat_regions, torch.Tensor)
            else r_hat_regions[0].size(0)
        )

        # --- 1. Abnormality status ---
        pooled_regions = self._pool_regions(r_hat_regions)  # (B, d_v)
        u = self.phi_e(pooled_regions)  # (B, d_u)

        # Stop gradient from classifier into u / visual features
        raw_logits = self.classifier(u.detach())  # (B, K * 2)
        logits = raw_logits.view(batch_size, self.num_abnormalities, 2)  # (B, K, 2)
        probs = F.softmax(logits, dim=-1)[..., 1]  # positive class probability q: (B, K)

        # Teacher-forced conditioning during training if pseudo_labels are given; else predicted q
        if self.training and pseudo_labels is not None:
            q_c = pseudo_labels.to(dtype=probs.dtype, device=probs.device)
        else:
            q_c = probs

        s_proj = self.proj_s(q_c)  # (B, n, d_l)
        b_s_expanded = self.b_s.unsqueeze(0).expand(batch_size, -1, -1)  # (B, n, d_l)
        s = b_s_expanded + self.gamma_s * s_proj  # (B, n, d_l)

        # --- 2. Distributed change evidence ---
        delta_stack = self._stack_deltas(delta_regions)  # (B, R, d_v)
        queries = self.q_c.unsqueeze(0).expand(batch_size, -1, -1)  # (B, n, d_v)

        # A_c = A(Q_c, sg(Delta))
        a_c, _ = self.change_attn(
            query=queries,
            key=delta_stack.detach(),
            value=delta_stack.detach(),
            need_weights=False,
        )  # (B, n, d_v)

        a_bar_c = a_c.mean(dim=1)  # (B, d_v)
        z_proj = self.proj_c(a_bar_c)  # (B, n, d_l)
        z = self.gamma_c * z_proj  # (B, n, d_l)

        # --- 3. Final prompt U = S + Z ---
        prompt = s + z  # (B, n, d_l)

        return {
            "u": u,
            "logits": logits,
            "probs": probs,
            "s": s,
            "z": z,
            "prompt": prompt,
        }


def compute_joint_loss(
    lm_loss: torch.Tensor,
    logits: torch.Tensor,
    pseudo_labels: torch.Tensor,
    lambda_s: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the joint training objective:
      L = L_LM + (lambda_s / (B * K)) * sum_{i=1}^B sum_{k=1}^K CE(logits_{i,k}, y*_{i,k})

    Args:
        lm_loss: Scalar language modeling loss L_LM
        logits: Tensor of shape (B, K, 2)
        pseudo_labels: Tensor of shape (B, K) with integer targets in {0, 1}
        lambda_s: Auxiliary loss weight (default 0.1)

    Returns:
        (total_loss, aux_status_loss)
    """
    batch_size, num_abnormalities, num_classes = logits.shape
    ce_sum = F.cross_entropy(
        logits.reshape(-1, num_classes),
        pseudo_labels.long().reshape(-1),
        reduction="sum",
    )
    aux_loss = (lambda_s / (batch_size * num_abnormalities)) * ce_sum
    total_loss = lm_loss + aux_loss
    return total_loss, aux_loss


if __name__ == "__main__":
    B = 2
    R = 5
    N = 6
    d_v = 64
    d_l = 128
    n_prompt = 8
    K = 18

    r_hat_list = [torch.randn(B, N, d_v) for _ in range(R)]
    delta_list = [torch.randn(B, 1, d_v) for _ in range(R)]
    pseudo_y = torch.randint(0, 2, (B, K))

    icf = IntervalChangeFusion(
        d_v=d_v,
        d_l=d_l,
        n_prompt_tokens=n_prompt,
        num_abnormalities=K,
        num_heads=4,
    )
    icf.train()
    out = icf(r_hat_list, delta_list, pseudo_labels=pseudo_y)

    print("Prompt U shape:", out["prompt"].shape)  # (2, 8, 128)
    print("Logits shape:  ", out["logits"].shape)  # (2, 18, 2)
    print("Probs shape:   ", out["probs"].shape)   # (2, 18)

    dummy_lm_loss = torch.tensor(2.5)
    total_loss, aux_loss = compute_joint_loss(dummy_lm_loss, out["logits"], pseudo_y, lambda_s=0.1)
    print("Aux loss:", aux_loss.item(), "Total loss:", total_loss.item())