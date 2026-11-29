import torch.nn as nn
import torch
class LearnableGate(nn.Module):
    """
    Computes a learnable gate g = sigmoid(W_g * x + b_g) and optionally
    applies it to a target/candidate tensor (or returns the gate weights).
    """

    def __init__(self, in_dim: int, out_dim: int | None = None):
        super().__init__()
        out_dim = out_dim or in_dim
        # nn.Linear already holds learnable weight (W_g) and bias (b_g)
        self.gate_proj = nn.Linear(in_dim, out_dim, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        gate_input: torch.Tensor,
        target: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            gate_input: Tensor used to compute gate logits, shape (..., in_dim)
            target: Optional tensor to modulate element-wise, shape (..., out_dim)
            residual: Optional skip tensor added after gating, shape (..., out_dim)

        Returns:
            - If target is None: gate probabilities in (0, 1), shape (..., out_dim)
            - If target is provided and residual is None: gate * target
            - If target and residual are provided: residual + gate * target
        """
        gate = self.sigmoid(self.gate_proj(gate_input))

        if target is None:
            return gate

        gated = gate * target
        return residual + gated if residual is not None else gated
class TriToken(nn.Module):
    def __init__(self, vision_encoder, token_len, perceiver, d_model, d_proj, batch_size, prior_size, current_size):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.token_len = token_len
        self.perceiver = perceiver

        #global prior
        self.projection = nn.Linear(d_model, d_proj)
        self.prior_size = prior_size
        self.current_size = current_size
        self.global_prior_matrix = torch.softmax(torch.randn(batch_size, prior_size + current_size, prior_size + current_size), dim=-1)
        self.gate_bias = LearnableGate(d_proj, d_proj)
        self.merge_proj = nn.Linear(2 * d_proj, d_proj, bias=True)
        #regional proxy
        self.regional_proxy_matrix = torch.softmax(torch.randn(batch_size, prior_size + current_size, prior_size + current_size), dim=-1)
    def global_prior(self, current, prior):
        x = torch.cat([prior, current], dim=-1)
        proj = self.projection(x)  # (B, N, embed_dim)
        # Modulated branch: apply A_v (learnable, or pairwise similarity)
        attn_v = torch.bmm(self.global_prior_matrix, proj)
        gated_v = self.gate_v(gate_input=attn_v, target=attn_v)

        merged = torch.cat([proj, gated_v], dim=-1)  # (B, N_pc, 2 * d_proj)
        return self.merge_proj(merged)  # (B, N_pc, d_proj)
    def regional_proxy(self, current, prior):
        pass
    def interval_change(self, current, regionals):
        pass
    def forward(self, x):
        pass