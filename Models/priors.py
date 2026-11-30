import torch.nn as nn
import torch
from numpy.ma.core import concatenate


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
    def __init__(self, vision_encoder, token_len, perceiver, d_model, d_proj, batch_size,
                 prior_size, current_size, heads, regional_proxy_vector, d_l):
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
        self.cross_attention = nn.MultiheadAttention(d_model, heads)
        self.phi_model = nn.Linear(d_model, regional_proxy_vector)
        self.r_proj = nn.Identity() if d_model == regional_proxy_vector else nn.Linear(d_model, regional_proxy_vector, bias=True)
        self.gate_z = LearnableGate(in_dim=3 * regional_proxy_vector, out_dim=regional_proxy_vector)
        self.phi_delta = nn.Linear(regional_proxy_vector, regional_proxy_vector, bias=True)
        self.phi_p = nn.Linear(regional_proxy_vector, regional_proxy_vector, bias=True)
        self.self_attention_diff = nn.MultiheadAttention(regional_proxy_vector, heads)
        self.phi_delta_token = nn.Linear(regional_proxy_vector, regional_proxy_vector, bias=True)
        # Optional projection from d_v to d_l (e.g., LLM/decoder embedding dim)
        self.to_llm_dim = nn.Linear(regional_proxy_vector, d_l, bias=True) if d_l is not None else nn.Identity()
    def global_prior(self, current, prior):
        x = torch.cat([prior, current], dim=-1)
        proj = self.projection(x)  # (B, N, embed_dim)
        # Modulated branch: apply A_v (learnable, or pairwise similarity)
        attn_v = torch.bmm(self.global_prior_matrix, proj)
        gated_v = self.gate_v(gate_input=attn_v, target=attn_v)

        merged = torch.cat([proj, gated_v], dim=-1)  # (B, N_pc, 2 * d_proj)
        return self.merge_proj(merged)  # (B, N_pc, d_proj)
    def regional_proxy(self, current, regional, region_mask_emb: torch.Tensor | None = None):
        regional_projection = self.r_proj(regional)

        attention = self.cross_attention(query = regional, key = current, value = current)
        p_tilde = self.phi_model(attention)

        regional_differencing = regional_projection - p_tilde
        concatenated = torch.cat([regional_projection, p_tilde, regional_differencing], dim=-1)  # (B, N, 3 * d_v)
        z_r = self.gate_z(concatenated)  # (B, N, d_v) in (0, 1)

        change_res = z_r * self.phi_delta(regional_differencing)  # (B, N, d_v)
        proxy_res = self.alpha * self.phi_p(p_tilde)  # (B, N, d_v)
        r_hat = regional_projection + change_res + proxy_res  # (B, N, d_v)

        # --- 3. Explicit regional difference ---
        h_r = self.self_attn_diff(query=regional_differencing, key_value=regional_differencing)  # (B, N, d_v)
        # MaxPool over token dimension N -> (B, d_v), then unsqueeze to (B, 1, d_v)
        pooled = h_r.max(dim=1).values.unsqueeze(1)  # (B, 1, d_v)
        delta_r = self.phi_delta_token(pooled)  # (B, 1, d_v)

        delta_r_llm = self.to_llm_dim(delta_r)
        if region_mask_emb is not None:
            delta_r_llm = delta_r_llm + region_mask_emb


    def interval_change(self, regionals):
        pass
    def forward(self, x):
        pass