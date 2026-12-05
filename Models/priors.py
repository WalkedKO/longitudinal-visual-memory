import torch.nn as nn
import torch
from numpy.ma.core import concatenate
from intervalloss import IntervalChangeFusion

# all vectors have the same dimension
class LearnableGate(nn.Module):
    """
    Computes a learnable gate g = sigmoid(W_g * x + b_g) and optionally
    applies it to a target/candidate tensor (or returns the gate weights).
    """

    def __init__(self, in_dim: int,
                 hidden: int,
                 out_dim: int | None = None
                 ):
        super().__init__()
        out_dim = out_dim or in_dim
        # nn.Linear already holds learnable weight (W_g) and bias (b_g)
        self.layer = nn.Linear(in_dim, hidden, bias=True)
        self.gate_proj = nn.Linear(hidden, out_dim, bias=True)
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
        gate = self.sigmoid(self.gate_proj(self.layer(gate_input)))

        if target is None:
            return gate

        gated = gate * target
        return residual + gated if residual is not None else gated




class GlobalPriorIntegration(nn.Module):
    """
        Establishes historical context from the prior CT and current CT
        """
    def __init(self
               ,dim: int # vector dimension
               , heads: int # heads of attention
    ):

        super().__init__()
        self.cross_attention = nn.MultiheadAttention(dim, heads)
        self.gate = LearnableGate(2 * dim, dim)
        self.merge_proj = nn.Linear(2 * dim, dim, bias=True)
    def forward(self,
                prior, # (B, N, dim)
                current # (B, N, dim)
                ):
        """
        Computes attention between prior and current tokens with a gate that helps extract the relevant feeatures
        and residual path that maintains current examination as a reference.
        :param prior: Historical token: (N, dim)
        :param current: Current token: (N, dim)
        :return: Result token (N, dim)
        """
        # Cross-attention where current is query and prior is key(N, dim)
        attention = self.cross_attention(query = current, key=prior, values=prior)  #  (N, dim)
        # Gates tells which features are relevant from current and attention
        concat = concatenate(current, attention)
        gated_v = self.gate(gate_input=concat, target= attention) # (N, dim)
        # Add residual path from current
        return current + gated_v  # (N, dim)




class RegionalProxy(nn.Module):
    """
    Resolves prior visual information into anatomy-specific proxies and localized longitudinal differences
    """
    def __init__(self
                 , dim: int # vector dimension
                 , heads: int #heads of attention
                 ):

        super().__init__()
        self.cross_attention = nn.MultiheadAttention(dim, heads)
        self.proj_zero = nn.Linear(dim, dim)
        self.gate_z = LearnableGate(dim * 3)
        self.proj_delta = nn.Linear(dim, dim)
        self.proj_p = nn.Linear(dim, dim)
        self.self_attention = nn.MultiheadAttention(dim, heads)
        self.phi_delta = nn.Linear(dim, dim, bias=True)

    def forward(self,prior
                , regionals
                , alpha: int # controls the contribution of historical proxy
                ):
        r_dashed = []
        deltas_r = []
        # For each region
        for r in regionals:
            # Attention retrieves regional data from prior token
            attention = self.cross_attention(query=r, key = prior, value = prior)
            p_dash = self.proj_zero(attention)
            # Deviations of current region from its retrieved historical proxy
            diff = r - p_dash
            # Leaving the difference as the result would discard non changing features, so we compute
            # gate from the difference, the current regional and the proxy
            # Gated change residual selectively emphasizes features associated with longitudinal deviations
            gated = self.gate_z(concatenate(concatenate(r, p_dash), diff))
            # r residual keeps the representation anchored to current anatomy
            # alpha controls the contribution of historical proxy
            r_dash = r + (gated * self.proj_delta(diff)) + alpha * self.proj_p(p_dash)

            # This part preserves the strongest difference response in each feature dimension
            self_att = self.self_attention(query=diff, key=diff, value=diff)
            pooled = self_att.max(dim=1).values
            delta_r = self.phi_delta(pooled).unsqueeze(1)

            r_dashed.append(r_dash)
            deltas_r.append(delta_r)
        return r_dashed, deltas_r

class TriToken(nn.Module):
    def __init__(self, vision_encoder, token_len, perceiver, d_model, d_proj, batch_size,
                 prior_size, current_size, heads, regional_proxy_vector, d_l):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.token_len = token_len
        self.perceiver = perceiver

        #global prior
        self.global_prior = GlobalPriorIntegration(d_model, d_proj, prior_size, current_size, batch_size)

        #regional proxy
        self.regional_proxy = RegionalProxy(d_model, heads)

    def forward(self, x):
        pass