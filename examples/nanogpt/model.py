import math
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F

from hyper_connections import get_init_and_expand_reduce_stream_functions
from value_residual import ValueResidualState


class RMSNorm(nn.Module):
    def __init__(self, ndim, bias=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))

    def forward(self, x):
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, x.shape[-1:], weight, 1e-5)


class NegativeSymmetricValueProjection(nn.Module):
    """Linear map with W = -(L L^T + eps I), so W is symmetric negative-definite."""

    def __init__(self, dim, bias, eps):
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be > 0 for negative-definite W_v, got {eps}")
        self.raw = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None
        self.eps = eps
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.raw, mean=0.0, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def weight(self):
        l = torch.tril(self.raw)
        eye = torch.eye(l.shape[0], device=l.device, dtype=l.dtype)
        return -(l @ l.transpose(-1, -2) + self.eps * eye)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


class SignedSymmetricValueProjection(nn.Module):
    """Learnable symmetric W_v with fixed inertia via LDL^T parametrization."""

    def __init__(self, dim, bias, eps, num_positive):
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be > 0 for signed-symmetric W_v, got {eps}")
        if not 0 <= num_positive <= dim:
            raise ValueError(
                f"num_positive must be in [0, {dim}] for signed-symmetric W_v, got {num_positive}"
            )
        self.raw_lower = nn.Parameter(torch.empty(dim, dim))
        self.diag_raw = nn.Parameter(torch.empty(dim))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None
        self.eps = eps
        signs = torch.full((dim,), -1.0)
        signs[:num_positive] = 1.0
        self.register_buffer("signs", signs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.raw_lower)
        target = max(1e-6, 1.0 - self.eps)
        nn.init.constant_(self.diag_raw, math.log(math.expm1(target)))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def weight(self):
        lower = torch.tril(self.raw_lower, diagonal=-1)
        eye = torch.eye(lower.shape[0], device=lower.device, dtype=lower.dtype)
        l = lower + eye
        diag = self.signs.to(dtype=l.dtype) * (F.softplus(self.diag_raw).to(dtype=l.dtype) + self.eps)
        return l @ torch.diag(diag) @ l.transpose(-1, -2)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


class FixedSpectrumSymmetricValueProjection(nn.Module):
    """Learnable symmetric W_v with fixed eigenvalues and learnable eigenvectors."""

    def __init__(self, dim, bias, num_positive):
        super().__init__()
        if not 0 <= num_positive <= dim:
            raise ValueError(
                f"num_positive must be in [0, {dim}] for fixed-spectrum W_v, got {num_positive}"
            )
        self.raw_skew = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None
        if num_positive > 0:
            pos = torch.ones(num_positive)
            neg = -torch.ones(dim - num_positive)
            eigvals = torch.cat((pos, neg), dim=0)
        else:
            eigvals = -torch.ones(dim)
        self.register_buffer("eigvals", eigvals)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.raw_skew)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def weight(self):
        skew = self.raw_skew - self.raw_skew.transpose(-1, -2)
        q = torch.linalg.matrix_exp(skew)
        eigvals = self.eigvals.to(device=q.device, dtype=q.dtype)
        return (q * eigvals.unsqueeze(0)) @ q.transpose(-1, -2)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


class FixedNegativeIdentityValueProjection(nn.Module):
    """Fixed W = -I, so lambda_max(W) = -1 exactly."""

    def __init__(self, dim, bias):
        super().__init__()
        self.dim = dim
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        y = -x
        if self.bias is not None:
            y = y + self.bias
        return y


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.fixed_negative_identity_wv = config.fixed_negative_identity_wv
        self.negative_symmetric_wv = config.negative_symmetric_wv
        self.signed_symmetric_wv = config.signed_symmetric_wv
        self.fixed_spectrum_symmetric_wv = config.fixed_spectrum_symmetric_wv
        self.wv_constrained_n = int(getattr(config, "wv_constrained_n", 0))
        self.positive_symmetric_qk = config.positive_symmetric_qk
        if self.positive_symmetric_qk:
            self.c_q = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
            if self.fixed_negative_identity_wv:
                self.c_v = FixedNegativeIdentityValueProjection(
                    config.n_embd, bias=config.bias
                )
            elif self.fixed_spectrum_symmetric_wv and self.wv_constrained_n > 0:
                # Partial: fixed-spectrum only for first wv_constrained_n tokens;
                # global c_v is a regular trainable projection.
                self.c_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
                self.c_v_fixed = FixedSpectrumSymmetricValueProjection(
                    config.n_embd,
                    bias=config.bias,
                    num_positive=config.wv_num_positive,
                )
                self.c_v_fixed.raw_skew.requires_grad_(False)
            elif self.fixed_spectrum_symmetric_wv:
                self.c_v = FixedSpectrumSymmetricValueProjection(
                    config.n_embd,
                    bias=config.bias,
                    num_positive=config.wv_num_positive,
                )
                if config.wv_freeze_eigenvectors:
                    self.c_v.raw_skew.requires_grad_(False)
            elif self.signed_symmetric_wv:
                self.c_v = SignedSymmetricValueProjection(
                    config.n_embd,
                    bias=config.bias,
                    eps=config.wv_negdef_eps,
                    num_positive=config.wv_num_positive,
                )
            elif self.negative_symmetric_wv:
                self.c_v = NegativeSymmetricValueProjection(
                    config.n_embd, bias=config.bias, eps=config.wv_negdef_eps
                )
            else:
                self.c_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
            self.c_qk = None
            self.c_attn = None
        elif self.fixed_negative_identity_wv:
            self.c_qk = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
            self.c_v = FixedNegativeIdentityValueProjection(
                config.n_embd, bias=config.bias
            )
            self.c_q = None
            self.c_attn = None
        elif self.fixed_spectrum_symmetric_wv and self.wv_constrained_n > 0:
            self.c_qk = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
            self.c_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
            self.c_v_fixed = FixedSpectrumSymmetricValueProjection(
                config.n_embd,
                bias=config.bias,
                num_positive=config.wv_num_positive,
            )
            self.c_v_fixed.raw_skew.requires_grad_(False)
            self.c_q = None
            self.c_attn = None
        elif self.fixed_spectrum_symmetric_wv:
            self.c_qk = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
            self.c_v = FixedSpectrumSymmetricValueProjection(
                config.n_embd,
                bias=config.bias,
                num_positive=config.wv_num_positive,
            )
            if config.wv_freeze_eigenvectors:
                self.c_v.raw_skew.requires_grad_(False)
            self.c_q = None
            self.c_attn = None
        elif self.signed_symmetric_wv:
            self.c_qk = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
            self.c_v = SignedSymmetricValueProjection(
                config.n_embd,
                bias=config.bias,
                eps=config.wv_negdef_eps,
                num_positive=config.wv_num_positive,
            )
            self.c_q = None
            self.c_attn = None
        elif self.negative_symmetric_wv:
            self.c_qk = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
            self.c_v = NegativeSymmetricValueProjection(
                config.n_embd, bias=config.bias, eps=config.wv_negdef_eps
            )
            self.c_q = None
            self.c_attn = None
        else:
            self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
            self.c_q = None
            self.c_qk = None
            self.c_v = None
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.v_residual = config.v_residual
        if self.v_residual:
            self.lamb1 = nn.Parameter(torch.tensor(0.5))
            self.lamb2 = nn.Parameter(torch.tensor(0.5))
        else:
            self.lamb1 = 1.0
            self.lamb2 = 0.0

        self.flash = hasattr(F, "scaled_dot_product_attention")
        if not self.flash:
            bias = torch.tril(torch.ones(config.block_size, config.block_size))
            self.register_buffer(
                "bias", bias.view(1, 1, config.block_size, config.block_size)
            )

    def forward(self, x, vrl_state=None):
        b, t, c = x.size()

        if self.positive_symmetric_qk:
            q = self.c_q(x)
            k = q
            v = self.c_v(x)
        elif (
            self.fixed_negative_identity_wv
            or self.fixed_spectrum_symmetric_wv
            or self.signed_symmetric_wv
            or self.negative_symmetric_wv
        ):
            qk = self.c_qk(x)
            q, k = qk.split(self.n_embd, dim=2)
            v = self.c_v(x)
        else:
            qkv = self.c_attn(x)
            q, k, v = qkv.split(self.n_embd, dim=2)

        if self.wv_constrained_n > 0:
            n = min(self.wv_constrained_n, t)
            v_fixed = self.c_v_fixed(x[:, :n])
            v = torch.cat([v_fixed, v[:, n:]], dim=1)

        q = q.view(b, t, self.n_head, self.head_dim)
        k = k.view(b, t, self.n_head, self.head_dim)
        v = v.view(b, t, self.n_head, self.head_dim)

        if self.v_residual:
            if vrl_state is None:
                raise ValueError("v_residual requires vrl_state")
            v = vrl_state.mix(v, self.lamb1, self.lamb2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.flash:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(self.bias[:, :, :t, :t] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(b, t, c)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class AttnBranch(nn.Module):
    def __init__(self, norm, attn):
        super().__init__()
        self.norm = norm
        self.attn = attn

    def forward(self, x, vrl_state=None, token_scale=None):
        x = self.norm(x)
        if token_scale is not None:
            x = token_scale * x
        return self.attn(x, vrl_state=vrl_state)


def build_attn_case_tensor(config, values, name, layer_idx=None):
    values = tuple(values)
    if len(values) == 1:
        return torch.tensor(float(values[0]), dtype=torch.float32)
    if len(values) == config.block_size:
        return torch.tensor([float(v) for v in values], dtype=torch.float32)
    if len(values) == config.n_layer and layer_idx is not None:
        # Legacy layer-wise configs. New case configs should use block_size entries
        # because h_i, alpha_i, and beta_i are token-indexed.
        return torch.tensor(float(values[layer_idx]), dtype=torch.float32)
    raise ValueError(
        f"{name} must have length 1, block_size, or legacy n_layer "
        f"({len(values)} not in {{1, {config.block_size}, {config.n_layer}}})"
    )


def inverse_softplus(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    tiny = torch.finfo(x.dtype).tiny
    x = torch.clamp(x, min=tiny)
    return torch.where(x > 20.0, x, torch.log(torch.expm1(x)))


def inverse_sigmoid(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    eps = torch.finfo(x.dtype).eps
    x = torch.clamp(x, min=eps, max=1.0 - eps)
    return torch.log(x) - torch.log1p(-x)


class AttnCaseConstraintModule(nn.Module):
    """Shared constrained learnable token-wise alpha/h/beta parameters.

    The module enforces the theorem-style case constraints by parameterizing
    c_i = alpha_i beta_i / (1 - h_i) directly and recovering h_i from
    alpha_i, beta_i, c_i. Existing configs still provide the initial effective
    alpha/h/beta values.
    """

    def __init__(self, config):
        super().__init__()
        self.block_size = int(config.block_size)
        self.case = str(config.attn_case_constraint_case)
        self.pos_eps = float(config.attn_case_constraint_eps)
        self.c_min = float(config.attn_case_constraint_cmin)
        if self.pos_eps <= 0.0:
            raise ValueError("attn_case_constraint_eps must be > 0")
        if self.c_min <= 0.0:
            raise ValueError("attn_case_constraint_cmin must be > 0")

        alpha0 = build_attn_case_tensor(config, config.attn_case_alpha_values, "attn_case_alpha_values")
        h0 = build_attn_case_tensor(config, config.attn_case_h_values, "attn_case_h_values")
        beta0 = build_attn_case_tensor(config, config.attn_case_beta_values, "attn_case_beta_values")
        if alpha0.ndim == 0:
            alpha0 = alpha0.repeat(self.block_size)
        if h0.ndim == 0:
            h0 = h0.repeat(self.block_size)
        if beta0.ndim == 0:
            beta0 = beta0.repeat(self.block_size)
        if alpha0.numel() != self.block_size or h0.numel() != self.block_size or beta0.numel() != self.block_size:
            raise ValueError(
                "attn_case_constrained_learnable requires token-indexed or scalar "
                "alpha/h/beta initializers shared across layers"
            )
        self.h_only = bool(getattr(config, "attn_case_h_only", False))
        if not self.h_only:
            if torch.any(alpha0 <= self.pos_eps) or torch.any(beta0 <= self.pos_eps):
                raise ValueError("constrained learnable case dynamics requires alpha_i, beta_i > eps")
        if torch.any(torch.isclose(1.0 - h0, torch.zeros_like(h0), atol=1e-12)):
            raise ValueError("initial h_i must avoid the singular value h_i = 1")

        if not self.h_only:
            self.alpha_raw = nn.Parameter(inverse_softplus(alpha0 - self.pos_eps))
            self.beta_raw = nn.Parameter(inverse_softplus(beta0 - self.pos_eps))

        if bool(getattr(config, "fixed_spectrum_symmetric_wv", False)):
            lambda_max = -1.0 if int(getattr(config, "wv_num_positive", 0)) == 0 else 1.0
        elif bool(getattr(config, "fixed_negative_identity_wv", False)):
            lambda_max = -1.0
        else:
            raise ValueError(
                "attn_case_constrained_learnable requires fixed lambda_max via "
                "fixed_spectrum_symmetric_wv or fixed_negative_identity_wv"
            )
        if abs(lambda_max) <= 1e-12:
            raise ValueError("attn_case_constrained_learnable requires nonzero lambda_max")
        self.threshold = float(self.block_size / lambda_max)
        self.register_buffer("_init_alpha", alpha0.clone())
        self.register_buffer("_init_h", h0.clone())
        self.register_buffer("_init_beta", beta0.clone())

        c0 = (1.0 / (1.0 - h0)) if self.h_only else (alpha0 * beta0 / (1.0 - h0))
        if torch.any(torch.abs(c0) <= self.c_min):
            raise ValueError(
                "initial c_i = alpha_i beta_i / (1 - h_i) must stay away from 0 "
                f"(min abs(c_i)={torch.abs(c0).min().item():.3e}, c_min={self.c_min})"
            )

        if self.case == "s1_case1":
            if not torch.all(c0 > 0):
                raise ValueError("s1_case1 requires all initial c_i > 0 (equiv. h_i < 1)")
            self.raw_c_pos = nn.Parameter(inverse_softplus(c0 - self.c_min))
        elif self.case in {"s1_case2", "s1_case3", "s1_case4"}:
            if not (c0[0] < 0 and torch.all(c0[1:] > 0)):
                raise ValueError(f"{self.case} requires c_1 < 0 and c_i > 0 for i>=2 at init")
            rest_extra = c0[1:] - self.c_min
            if torch.any(rest_extra <= 0):
                raise ValueError(f"{self.case} requires rest c_i > c_min at init")
            self.rest_logits = nn.Parameter(torch.log(rest_extra))
            self.rest_total_extra_raw = nn.Parameter(inverse_softplus(rest_extra.sum()))
            rest_total = float(c0[1:].sum().item())
            if self.case == "s1_case2":
                gap = self.threshold - rest_total - float(c0[0].item())
                if gap <= self.c_min:
                    raise ValueError("s1_case2 init must satisfy threshold - rest_total - c1 > c_min")
                self.gap_raw = nn.Parameter(inverse_softplus(torch.tensor(gap - self.c_min)))
            elif self.case == "s1_case4":
                delta = float(c0.sum().item() - self.threshold)
                upper = rest_total - self.threshold - self.c_min
                if not (0.0 < delta < upper):
                    raise ValueError(
                        "s1_case4 init must satisfy 0 < delta < rest_total - threshold - c_min"
                    )
                self.delta_eta_raw = nn.Parameter(inverse_sigmoid(torch.tensor(delta / upper)))
        elif self.case == "s1_case5":
            neg_mask = c0 < 0
            if int(neg_mask.sum().item()) < 2:
                raise ValueError("s1_case5 requires at least two initial c_i < 0")
            self.register_buffer("sign_mask", neg_mask)
            neg_vals = -c0[neg_mask]
            pos_vals = c0[~neg_mask]
            if torch.any(neg_vals <= self.c_min) or torch.any(pos_vals <= self.c_min):
                raise ValueError("s1_case5 init must stay away from c=0 by c_min")
            self.neg_raw = nn.Parameter(inverse_softplus(neg_vals - self.c_min))
            self.pos_raw = nn.Parameter(inverse_softplus(pos_vals - self.c_min))
        elif self.case in {"s2_case1", "s2_case2"}:
            if not torch.all(c0 > 0):
                raise ValueError(f"{self.case} requires all initial c_i > 0 (equiv. h_i < 1)")
            if self.threshold <= self.block_size * self.c_min:
                raise ValueError("attn_case_constraint_cmin is too large for Setting 2 thresholds")
            extra = c0 - self.c_min
            if torch.any(extra <= 0):
                raise ValueError(f"{self.case} requires initial c_i > c_min")
            total_extra = float(extra.sum().item())
            base_total = self.threshold - self.block_size * self.c_min
            self.all_logits = nn.Parameter(torch.log(extra))
            if self.case == "s2_case1":
                scale = total_extra / base_total
                if not (0.0 < scale < 1.0):
                    raise ValueError("s2_case1 init must satisfy 0 < scale < 1")
                self.total_scale_raw = nn.Parameter(inverse_sigmoid(torch.tensor(scale)))
        elif self.case == "s2_case3":
            # Per-position softplus with floor c_base = threshold/n.
            # Guarantees c_i >= c_base + c_min > 0 so h_i = 1-1/c_i stays bounded,
            # preventing gradient explosion through the 96 shared layers.
            if not torch.all(c0 > 0):
                raise ValueError("s2_case3 requires all initial c_i > 0 (equiv. h_i < 1)")
            c_base = self.threshold / self.block_size
            softplus_init = c0 - c_base - self.c_min
            if torch.any(softplus_init <= 0):
                raise ValueError(
                    "s2_case3 init must satisfy c_i > threshold/n + c_min for all i"
                )
            self.all_logits = nn.Parameter(inverse_softplus(softplus_init))
        elif self.case == "s2_case4":
            pos_mask = c0 > 0
            if int(pos_mask.sum().item()) < 1:
                raise ValueError("s2_case4 requires at least one initial c_i > 0")
            self.register_buffer("sign_mask", pos_mask)
            pos_vals = c0[pos_mask]
            neg_vals = -c0[~pos_mask]
            if torch.any(pos_vals <= self.c_min) or (neg_vals.numel() > 0 and torch.any(neg_vals <= self.c_min)):
                raise ValueError("s2_case4 init must stay away from c=0 by c_min")
            self.pos_raw = nn.Parameter(inverse_softplus(pos_vals - self.c_min))
            if neg_vals.numel() > 0:
                self.neg_raw = nn.Parameter(inverse_softplus(neg_vals - self.c_min))
            else:
                self.neg_raw = None
        else:
            raise ValueError(f"unsupported attn_case_constraint_case={self.case!r}")

    def _positive(self, raw):
        return F.softplus(raw) + self.pos_eps

    def _c_values(self):
        if self.case == "s1_case1":
            return self.c_min + F.softplus(self.raw_c_pos)

        if self.case in {"s1_case2", "s1_case3", "s1_case4"}:
            rest_extra_total = F.softplus(self.rest_total_extra_raw)
            rest_probs = torch.softmax(self.rest_logits, dim=0)
            rest_c = self.c_min + rest_extra_total * rest_probs
            rest_total = rest_c.sum()
            if self.case == "s1_case2":
                delta = self.c_min + F.softplus(self.gap_raw)
                c1 = self.threshold - rest_total - delta
            elif self.case == "s1_case3":
                c1 = self.threshold - rest_total
            else:
                upper = torch.clamp(rest_total - self.threshold - self.c_min, min=self.c_min)
                delta = torch.sigmoid(self.delta_eta_raw) * upper
                c1 = self.threshold - rest_total + delta
            return torch.cat((c1.view(1), rest_c), dim=0)

        if self.case == "s1_case5":
            c = torch.empty(self.block_size, device=self.sign_mask.device, dtype=torch.float32)
            c[self.sign_mask] = -(self.c_min + F.softplus(self.neg_raw))
            c[~self.sign_mask] = self.c_min + F.softplus(self.pos_raw)
            return c

        if self.case in {"s2_case1", "s2_case2"}:
            probs = torch.softmax(self.all_logits, dim=0)
            base_total = self.threshold - self.block_size * self.c_min
            if self.case == "s2_case1":
                total_extra = torch.sigmoid(self.total_scale_raw) * base_total
            else:
                total_extra = torch.as_tensor(base_total, dtype=torch.float32, device=probs.device)
            return self.c_min + total_extra * probs

        if self.case == "s2_case3":
            c_base = self.threshold / self.block_size
            return c_base + self.c_min + F.softplus(self.all_logits)

        if self.case == "s2_case4":
            c = torch.empty(self.block_size, device=self.sign_mask.device, dtype=torch.float32)
            c[self.sign_mask] = self.c_min + F.softplus(self.pos_raw)
            if self.neg_raw is not None:
                c[~self.sign_mask] = -(self.c_min + F.softplus(self.neg_raw))
            return c

        raise RuntimeError(f"unsupported case {self.case!r}")

    def effective_values(self, seq_len=None, device=None, dtype=None):
        c = self._c_values()
        if self.h_only:
            h = 1.0 - 1.0 / c
            n = seq_len if seq_len is not None else self.block_size
            alpha = torch.ones(n, dtype=c.dtype, device=c.device)
            beta = torch.ones(n, dtype=c.dtype, device=c.device)
            h = h[:n] if seq_len is not None else h
        else:
            alpha = self._positive(self.alpha_raw)
            beta = self._positive(self.beta_raw)
            h = 1.0 - (alpha * beta) / c
            if seq_len is not None:
                alpha = alpha[:seq_len]
                beta = beta[:seq_len]
                h = h[:seq_len]
        if seq_len is not None:
            alpha = alpha[:seq_len]
            beta = beta[:seq_len]
            h = h[:seq_len]
        if device is not None:
            alpha = alpha.to(device=device)
            beta = beta.to(device=device)
            h = h.to(device=device)
        if dtype is not None:
            alpha = alpha.to(dtype=dtype)
            beta = beta.to(dtype=dtype)
            h = h.to(dtype=dtype)
        return alpha, h, beta

    @torch.no_grad()
    def init_from_effective(self, alpha, h, beta):
        alpha = alpha.detach().to(torch.float32)
        h = h.detach().to(torch.float32)
        beta = beta.detach().to(torch.float32)
        c = (1.0 / (1.0 - h)) if self.h_only else (alpha * beta / (1.0 - h))
        if not self.h_only:
            self.alpha_raw.copy_(inverse_softplus(torch.clamp(alpha - self.pos_eps, min=self.pos_eps)))
            self.beta_raw.copy_(inverse_softplus(torch.clamp(beta - self.pos_eps, min=self.pos_eps)))
        if self.case == "s1_case1":
            self.raw_c_pos.copy_(inverse_softplus(torch.clamp(c - self.c_min, min=self.pos_eps)))
            return
        if self.case in {"s1_case2", "s1_case3", "s1_case4"}:
            rest = c[1:]
            rest_extra = torch.clamp(rest - self.c_min, min=self.pos_eps)
            self.rest_logits.copy_(torch.log(rest_extra))
            self.rest_total_extra_raw.copy_(inverse_softplus(rest_extra.sum()))
            rest_total = float(rest.sum().item())
            if self.case == "s1_case2":
                gap = self.threshold - rest_total - float(c[0].item())
                self.gap_raw.copy_(inverse_softplus(torch.tensor(max(gap - self.c_min, self.pos_eps))))
            elif self.case == "s1_case4":
                delta = float(c.sum().item() - self.threshold)
                upper = max(rest_total - self.threshold - self.c_min, self.pos_eps)
                ratio = min(max(delta / upper, 1e-6), 1.0 - 1e-6)
                self.delta_eta_raw.copy_(inverse_sigmoid(torch.tensor(ratio)))
            return
        if self.case == "s1_case5":
            self.neg_raw.copy_(inverse_softplus(torch.clamp(-c[self.sign_mask] - self.c_min, min=self.pos_eps)))
            self.pos_raw.copy_(inverse_softplus(torch.clamp(c[~self.sign_mask] - self.c_min, min=self.pos_eps)))
            return
        if self.case in {"s2_case1", "s2_case2"}:
            extra = torch.clamp(c - self.c_min, min=self.pos_eps)
            self.all_logits.copy_(torch.log(extra))
            if self.case == "s2_case1":
                base_total = self.threshold - self.block_size * self.c_min
                total_extra = float(extra.sum().item())
                scale = min(max(total_extra / base_total, 1e-6), 1.0 - 1e-6)
                self.total_scale_raw.copy_(inverse_sigmoid(torch.tensor(scale)))
            return
        if self.case == "s2_case3":
            c_base = self.threshold / self.block_size
            softplus_val = torch.clamp(c - c_base - self.c_min, min=self.pos_eps)
            self.all_logits.copy_(inverse_softplus(softplus_val))
            return
        if self.case == "s2_case4":
            self.pos_raw.copy_(inverse_softplus(torch.clamp(c[self.sign_mask] - self.c_min, min=self.pos_eps)))
            if self.neg_raw is not None:
                self.neg_raw.copy_(inverse_softplus(torch.clamp(-c[~self.sign_mask] - self.c_min, min=self.pos_eps)))
            return


def _subconfig(config, **overrides):
    import copy
    sub = copy.copy(config)
    for k, v in overrides.items():
        setattr(sub, k, v)
    return sub


class AttnCasePartialConstraintModule(nn.Module):
    """Case dynamics only for the first `constrained_n` tokens; remaining tokens use plain residual.

    Tail tokens get fixed h=1, alpha=1, beta=1 — equivalent to x + attn(x).
    """

    def __init__(self, config):
        super().__init__()
        self.block_size = int(config.block_size)
        self.constrained_n = int(config.attn_case_constrained_n)
        self.pos_eps = float(config.attn_case_constraint_eps)

        if not (0 < self.constrained_n < self.block_size):
            raise ValueError(
                f"attn_case_constrained_n must be between 1 and block_size-1, "
                f"got {self.constrained_n} (block_size={self.block_size})"
            )

        sub_config = _subconfig(config, block_size=self.constrained_n)
        self.constrained = AttnCaseConstraintModule(sub_config)

    def effective_values(self, seq_len=None, device=None, dtype=None):
        alpha_c, h_c, beta_c = self.constrained.effective_values()

        tail_n = (seq_len if seq_len is not None else self.block_size) - self.constrained_n
        tail_n = max(tail_n, 0)

        if tail_n > 0:
            ones = torch.ones(tail_n, dtype=alpha_c.dtype, device=alpha_c.device)
            alpha = torch.cat([alpha_c, ones], dim=0)
            h = torch.cat([h_c, ones], dim=0)
            beta = torch.cat([beta_c, ones], dim=0)
        else:
            alpha, h, beta = alpha_c[:seq_len], h_c[:seq_len], beta_c[:seq_len]

        if device is not None:
            alpha, h, beta = alpha.to(device=device), h.to(device=device), beta.to(device=device)
        if dtype is not None:
            alpha, h, beta = alpha.to(dtype=dtype), h.to(dtype=dtype), beta.to(dtype=dtype)
        return alpha, h, beta

    @torch.no_grad()
    def init_from_effective(self, alpha, h, beta):
        alpha = alpha.detach().to(torch.float32)
        h = h.detach().to(torch.float32)
        beta = beta.detach().to(torch.float32)
        self.constrained.init_from_effective(
            alpha[: self.constrained_n], h[: self.constrained_n], beta[: self.constrained_n]
        )


def _as_float_tensor(values, shape, name):
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    return tensor


def shc_2s_stats(H, alpha, beta, lambda_max):
    h11, h12 = H[0, 0].item(), H[0, 1].item()
    h21, h22 = H[1, 0].item(), H[1, 1].item()
    trace = h11 + h22
    det = h11 * h22 - h12 * h21
    c0 = beta[0].item() * alpha[0].item() * (h22 - 1.0 + h21)
    c0 += beta[1].item() * alpha[1].item() * (h11 - 1.0 + h12)
    return {
        "trace": trace,
        "det": det,
        "c0": c0,
        "lambda_c0": lambda_max * c0,
        "trace_threshold": lambda_max * (beta[0].item() * alpha[0].item() + beta[1].item() * alpha[1].item()),
    }


def validate_shc_2s_case(case, H, alpha, beta, lambda_max, eps=1e-6):
    if torch.any(alpha <= 0) or torch.any(beta <= 0):
        raise ValueError("shc_2s_alpha and shc_2s_beta must be positive")

    stats = shc_2s_stats(H, alpha, beta, lambda_max)
    trace = stats["trace"]
    det = stats["det"]
    lambda_c0 = stats["lambda_c0"]
    trace_threshold = stats["trace_threshold"]

    if case == "s1_case1":
        ok = trace < -eps and det > eps
    elif case == "s1_case2":
        ok = abs(det) <= eps and trace < -eps
    elif case == "s1_case3":
        ok = abs(trace) <= eps and det > eps
    elif case == "s1_case4":
        ok = trace >= -eps or det <= eps
    elif case == "s2_case1":
        # tr < -λ_max*(β₁α₁+β₂α₂) AND det > max(0, |λ_max*C₀|)
        ok = trace < -trace_threshold - eps and det > abs(lambda_c0) + eps
    elif case == "s2_case2":
        # det = max(0, |λ_max*C₀|) AND tr < -λ_max*(β₁α₁+β₂α₂)
        ok = abs(det - abs(lambda_c0)) <= eps and trace < -trace_threshold - eps
    elif case == "s2_case3":
        # tr = -λ_max*(β₁α₁+β₂α₂) AND det > max(0, |λ_max*C₀|)
        ok = abs(trace + trace_threshold) <= eps and det > abs(lambda_c0) + eps
    elif case == "s2_case4":
        # NOT stable: complement of Case 2.1
        ok = trace >= -trace_threshold - eps or det <= abs(lambda_c0) + eps
    else:
        raise ValueError(f"unsupported shc_2s_case={case!r}")

    if not ok:
        raise ValueError(
            f"SHC 2-stream parameters do not satisfy {case}: "
            f"trace={trace:.6g}, det={det:.6g}, C0={stats['c0']:.6g}, "
            f"lambda*C0={lambda_c0:.6g}, trace_threshold={trace_threshold:.6g}"
        )
    return stats


class SHC2StreamAttention(nn.Module):
    """Fixed/shared 2-stream SHC attention residual from hc_2s_96l_config_hyperparameters.md."""

    def __init__(self, config, branch):
        super().__init__()
        if config.hc_num_streams != 2:
            raise ValueError("shc_2s_dynamics requires hc_num_streams=2")
        self.branch = branch
        H = _as_float_tensor(config.shc_2s_H, (2, 2), "shc_2s_H")
        alpha = _as_float_tensor(config.shc_2s_alpha, (2,), "shc_2s_alpha")
        beta = _as_float_tensor(config.shc_2s_beta, (2,), "shc_2s_beta")

        if bool(getattr(config, "fixed_spectrum_symmetric_wv", False)):
            lambda_max = -1.0 if int(getattr(config, "wv_num_positive", 0)) == 0 else 1.0
        elif bool(getattr(config, "fixed_negative_identity_wv", False)):
            lambda_max = -1.0
        else:
            raise ValueError("shc_2s_dynamics requires fixed lambda_max from W_v config")

        self.case = str(config.shc_2s_case)
        self.stats = validate_shc_2s_case(
            self.case, H, alpha, beta, lambda_max, eps=float(config.shc_2s_constraint_eps)
        )
        self.register_buffer("H", H)
        self.register_buffer("alpha", alpha)
        self.register_buffer("beta", beta)

    def forward(self, x, vrl_state=None):
        b2, t, d = x.shape
        if b2 % 2 != 0:
            raise ValueError(f"SHC 2-stream input batch must be divisible by 2, got {b2}")
        b = b2 // 2
        streams = x.view(b, 2, t, d)
        branch_input = (streams * self.alpha.view(1, 2, 1, 1).to(dtype=x.dtype)).sum(dim=1)
        branch_out = self.branch(branch_input, vrl_state=vrl_state)
        mixed = torch.einsum("ij,bjtd->bitd", self.H.to(dtype=x.dtype), streams)
        out = mixed + self.beta.view(1, 2, 1, 1).to(dtype=x.dtype) * branch_out.unsqueeze(1)
        return out.reshape(b2, t, d)


class Block(nn.Module):
    def __init__(self, config, layer_idx, init_hc, shared_attn_case_state=None, attn_h_constraint=None):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)
        self.attn_branch = AttnBranch(self.ln_1, self.attn)
        self.attn_case_dynamics = config.attn_case_dynamics
        self.attn_case_constrained_n = int(getattr(config, "attn_case_constrained_n", 0))
        self.attn_case_h_only = bool(getattr(config, "attn_case_h_only", False))
        self.shc_2s_dynamics = bool(getattr(config, "shc_2s_dynamics", False))
        self.shc_2s_constrained_n = int(getattr(config, "shc_2s_constrained_n", 0))
        self.attn_h_correction_n = int(getattr(config, "attn_h_correction_n", 0))
        self.attn_h_correction_value = float(getattr(config, "attn_h_correction_value", 0.9))
        # attn_h_constraint is shared across layers; None means use fixed attn_h_correction_value
        # Use object.__setattr__ to avoid registering shared module as child of every Block (DDP deadlock)
        object.__setattr__(self, "attn_h_constraint", attn_h_constraint)
        if self.attn_case_dynamics:
            if config.hc_num_streams != 1:
                raise ValueError("attn_case_dynamics currently requires hc_num_streams=1")

            if shared_attn_case_state is not None:
                shared_constraint = shared_attn_case_state.get("module")
                if shared_constraint is not None:
                    object.__setattr__(self, "attn_case_constraint", shared_constraint)
                else:
                    self.attn_case_h = shared_attn_case_state["h"]
                    if not self.attn_case_h_only:
                        self.attn_case_alpha = shared_attn_case_state["alpha"]
                        self.attn_case_beta = shared_attn_case_state["beta"]
            else:
                h = build_attn_case_tensor(
                    config, config.attn_case_h_values, "attn_case_h_values", layer_idx
                )
                if config.attn_case_trainable:
                    self.attn_case_h = nn.Parameter(h)
                else:
                    self.register_buffer("attn_case_h", h)
                if not self.attn_case_h_only:
                    alpha = build_attn_case_tensor(
                        config, config.attn_case_alpha_values, "attn_case_alpha_values", layer_idx
                    )
                    beta = build_attn_case_tensor(
                        config, config.attn_case_beta_values, "attn_case_beta_values", layer_idx
                    )
                    if config.attn_case_trainable:
                        self.attn_case_alpha = nn.Parameter(alpha)
                        self.attn_case_beta = nn.Parameter(beta)
                    else:
                        self.register_buffer("attn_case_alpha", alpha)
                        self.register_buffer("attn_case_beta", beta)

        hc_kwargs = dict(
            mhc=config.mhc,
            sinkhorn_iters=config.sinkhorn_iters,
            sinkhorn_tau=config.sinkhorn_tau,
            mhc_h_res_proj=config.mhc_h_res_proj,
            ns_steps=config.ns_steps,
            ns_eps=config.ns_eps,
            ns_coeffs=config.ns_coeffs,
            mhc_residual_identity_mix=config.mhc_residual_identity_mix,
            mhc_residual_alpha=config.mhc_residual_alpha,
        )

        if self.shc_2s_dynamics:
            self.hc_attn = SHC2StreamAttention(config, self.attn_branch)
            self.hc_attn_tail = init_hc(
                dim=config.n_embd,
                branch=self.attn_branch,
                layer_index=layer_idx * 2,
                **hc_kwargs,
            ) if self.shc_2s_constrained_n > 0 else None
        else:
            self.hc_attn = init_hc(
                dim=config.n_embd,
                branch=self.attn_branch,
                layer_index=layer_idx * 2,
                **hc_kwargs,
            )
        if self.attn_case_dynamics and self.attn_case_constrained_n == 0:
            # Full case dynamics replaces HC entirely — freeze unused HC alpha/beta.
            # Partial constrained (constrained_n > 0) runs hc_attn normally, so keep trainable.
            for param in self.hc_attn.parameters(recurse=False):
                param.requires_grad_(False)

        self.hc_mlp = init_hc(
            dim=config.n_embd,
            branch=nn.Sequential(self.ln_2, self.mlp),
            layer_index=layer_idx * 2 + 1,
            **hc_kwargs,
        )

    def expand_attn_case_value(self, value, seq_len, x, name):
        value = value.to(device=x.device, dtype=x.dtype)
        if value.ndim == 0:
            return value
        if seq_len > value.numel():
            raise ValueError(
                f"{name} has {value.numel()} token entries, but the sequence has {seq_len} tokens"
            )
        return value[:seq_len].view(1, seq_len, 1)

    def forward_attn_residual(self, x, vrl_state=None):
        if self.attn_case_dynamics:
            if hasattr(self, "attn_case_constraint") and self.attn_case_constraint is not None:
                alpha, h, beta = self.attn_case_constraint.effective_values(
                    seq_len=x.size(1), device=x.device, dtype=x.dtype
                )
                alpha = alpha.view(1, x.size(1), 1)
                h = h.view(1, x.size(1), 1)
                beta = beta.view(1, x.size(1), 1)
            else:
                h = torch.sigmoid(self.expand_attn_case_value(self.attn_case_h, x.size(1), x, "attn_case_h"))
                if self.attn_case_h_only:
                    alpha = 1.0
                    beta = 1.0
                else:
                    alpha = F.softplus(self.expand_attn_case_value(
                        self.attn_case_alpha, x.size(1), x, "attn_case_alpha"
                    ))
                    beta = F.softplus(self.expand_attn_case_value(
                        self.attn_case_beta, x.size(1), x, "attn_case_beta"
                    ))
            if self.attn_case_constrained_n > 0:
                n = min(self.attn_case_constrained_n, x.size(1))
                hc_out = self.hc_attn(x, vrl_state=vrl_state)
                head = -0.1 * x[:, :n]  # (h_i - 1) * x with h_i = 0.9
                if n < x.size(1):
                    patch = torch.cat([head, torch.zeros_like(x[:, n:])], dim=1)
                else:
                    patch = head
                return hc_out + patch
            branch_out = self.attn_branch(x, vrl_state=vrl_state, token_scale=alpha)
            return h * x + beta * branch_out

        if self.shc_2s_dynamics and self.shc_2s_constrained_n > 0:
            n = min(self.shc_2s_constrained_n, x.size(1))
            tail_out = self.hc_attn_tail(x, vrl_state=vrl_state)
            if n >= x.size(1):
                return self.hc_attn(x, vrl_state=vrl_state)
            shc_head = self.hc_attn(x[:, :n], vrl_state=vrl_state)
            return torch.cat((shc_head, tail_out[:, n:]), dim=1)

        return self.hc_attn(x, vrl_state=vrl_state)

    def forward(self, x, vrl_state=None):
        x_in = x
        x = self.forward_attn_residual(x, vrl_state=vrl_state)
        if self.attn_h_correction_n > 0:
            # Apply h_i*x_in correction: output = hc_out + (h_i - 1)*x_in
            # h_i = 1 for positions >= attn_h_correction_n, so no change there.
            if self.attn_h_constraint is not None:
                _, h, _ = self.attn_h_constraint.effective_values(
                    seq_len=x_in.size(1), device=x_in.device, dtype=x_in.dtype
                )
                h = h.view(1, x_in.size(1), 1)
                x = x + (h - 1.0) * x_in
            else:
                n = min(self.attn_h_correction_n, x_in.size(1))
                head = (self.attn_h_correction_value - 1.0) * x_in[:, :n]
                if n < x_in.size(1):
                    x = x + torch.cat([head, torch.zeros_like(x_in[:, n:])], dim=1)
                else:
                    x = x + head
        x = self.hc_mlp(x)
        return x


class GPTConfig:
    def __init__(self, **kwargs):
        self.block_size = kwargs.pop("block_size", 1024)
        self.vocab_size = kwargs.pop("vocab_size", 50304)
        self.n_layer = kwargs.pop("n_layer", 12)
        self.n_head = kwargs.pop("n_head", 12)
        self.n_embd = kwargs.pop("n_embd", 768)
        self.dropout = kwargs.pop("dropout", 0.0)
        self.bias = kwargs.pop("bias", True)

        self.hc_num_streams = kwargs.pop("hc_num_streams", 1)
        self.hc_num_fracs = kwargs.pop("hc_num_fracs", 1)
        self.hc_disable = kwargs.pop("hc_disable", False)
        self.mhc = kwargs.pop("mhc", False)
        self.sinkhorn_iters = kwargs.pop("sinkhorn_iters", 10)
        self.sinkhorn_tau = kwargs.pop("sinkhorn_tau", 0.05)
        self.mhc_h_res_proj = kwargs.pop("mhc_h_res_proj", "sinkhorn")
        self.ns_steps = kwargs.pop("ns_steps", 5)
        self.ns_eps = kwargs.pop("ns_eps", 1e-7)
        self.ns_coeffs = kwargs.pop("ns_coeffs", (3.0, -3.2, 1.2))
        self.mhc_residual_identity_mix = kwargs.pop("mhc_residual_identity_mix", False)
        self.mhc_residual_alpha = kwargs.pop("mhc_residual_alpha", 0.01)
        self.v_residual = kwargs.pop("v_residual", False)
        self.v_residual_lamb_lr = kwargs.pop("v_residual_lamb_lr", 1e-2)
        self.negative_symmetric_wv = kwargs.pop("negative_symmetric_wv", False)
        self.wv_negdef_eps = kwargs.pop("wv_negdef_eps", 1e-4)
        self.fixed_negative_identity_wv = kwargs.pop("fixed_negative_identity_wv", False)
        self.fixed_spectrum_symmetric_wv = kwargs.pop("fixed_spectrum_symmetric_wv", False)
        self.wv_freeze_eigenvectors = kwargs.pop("wv_freeze_eigenvectors", False)
        self.wv_constrained_n = kwargs.pop("wv_constrained_n", 0)
        self.signed_symmetric_wv = kwargs.pop("signed_symmetric_wv", False)
        self.wv_num_positive = kwargs.pop("wv_num_positive", 0)
        self.positive_symmetric_qk = kwargs.pop("positive_symmetric_qk", False)
        self.attn_case_dynamics = kwargs.pop("attn_case_dynamics", False)
        self.attn_case_alpha_values = kwargs.pop("attn_case_alpha_values", (1.0,))
        self.attn_case_h_values = kwargs.pop("attn_case_h_values", (-0.5,))
        self.attn_case_beta_values = kwargs.pop("attn_case_beta_values", (1.0,))
        self.attn_case_trainable = kwargs.pop("attn_case_trainable", False)
        self.attn_case_constrained_learnable = kwargs.pop("attn_case_constrained_learnable", False)
        self.attn_case_constraint_case = kwargs.pop("attn_case_constraint_case", None)
        self.attn_case_constraint_eps = kwargs.pop("attn_case_constraint_eps", 1e-6)
        self.attn_case_constraint_cmin = kwargs.pop("attn_case_constraint_cmin", 1e-3)
        self.attn_case_constraint_lr_scale = kwargs.pop("attn_case_constraint_lr_scale", 0.1)
        self.attn_case_constrained_n = kwargs.pop("attn_case_constrained_n", 0)
        self.attn_case_per_layer = kwargs.pop("attn_case_per_layer", False)
        self.attn_case_h_only = kwargs.pop("attn_case_h_only", False)
        self.attn_h_correction_n = kwargs.pop("attn_h_correction_n", 0)
        self.attn_h_correction_value = kwargs.pop("attn_h_correction_value", 0.9)
        self.shc_2s_dynamics = kwargs.pop("shc_2s_dynamics", False)
        self.shc_2s_case = kwargs.pop("shc_2s_case", None)
        self.shc_2s_H = kwargs.pop("shc_2s_H", ((-0.6, 0.1), (0.1, -0.5)))
        self.shc_2s_alpha = kwargs.pop("shc_2s_alpha", (0.5, 0.5))
        self.shc_2s_beta = kwargs.pop("shc_2s_beta", (0.5, 0.5))
        self.shc_2s_constraint_eps = kwargs.pop("shc_2s_constraint_eps", 1e-6)
        self.shc_2s_constrained_n = kwargs.pop("shc_2s_constrained_n", 0)

        for key, value in kwargs.items():
            setattr(self, key, value)


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        if config.attn_case_constrained_learnable and config.attn_case_trainable:
            raise ValueError(
                "attn_case_constrained_learnable replaces direct attn_case_trainable tensors; "
                "set attn_case_trainable=False"
            )

        self.config = config
        self.vrl_state = ValueResidualState() if config.v_residual else None

        init_hc, expand_stream, reduce_stream = (
            get_init_and_expand_reduce_stream_functions(
                config.hc_num_streams,
                num_fracs=config.hc_num_fracs,
                disable=config.hc_disable,
            )
        )

        self.expand_stream = expand_stream
        self.reduce_stream = reduce_stream
        shared_attn_case_state = None
        if config.attn_case_dynamics:
            if config.attn_case_constrained_learnable:
                if not config.attn_case_constraint_case:
                    raise ValueError(
                        "attn_case_constrained_learnable requires attn_case_constraint_case"
                    )
                constrained_n = int(getattr(config, "attn_case_constrained_n", 0))
                if constrained_n > 0:
                    self.attn_case_constraint = AttnCasePartialConstraintModule(config)
                else:
                    self.attn_case_constraint = AttnCaseConstraintModule(config)
                shared_attn_case_state = {"module": self.attn_case_constraint}
            share_across_layers = (not config.attn_case_per_layer) and all(
                len(tuple(values)) in {1, config.block_size}
                for values in (
                    config.attn_case_alpha_values,
                    config.attn_case_h_values,
                    config.attn_case_beta_values,
                )
            )
            if shared_attn_case_state is None and share_across_layers:
                h = build_attn_case_tensor(config, config.attn_case_h_values, "attn_case_h_values")
                if config.attn_case_trainable:
                    self.shared_attn_case_h = nn.Parameter(h)
                else:
                    self.register_buffer("shared_attn_case_h", h)
                shared_attn_case_state = {"h": self.shared_attn_case_h}
                if not config.attn_case_h_only:
                    alpha = build_attn_case_tensor(
                        config, config.attn_case_alpha_values, "attn_case_alpha_values"
                    )
                    beta = build_attn_case_tensor(
                        config, config.attn_case_beta_values, "attn_case_beta_values"
                    )
                    if config.attn_case_trainable:
                        self.shared_attn_case_alpha = nn.Parameter(alpha)
                        self.shared_attn_case_beta = nn.Parameter(beta)
                    else:
                        self.register_buffer("shared_attn_case_alpha", alpha)
                        self.register_buffer("shared_attn_case_beta", beta)
                    shared_attn_case_state["alpha"] = self.shared_attn_case_alpha
                    shared_attn_case_state["beta"] = self.shared_attn_case_beta

        # Shared h-correction constraint module (h_only=True, alpha=beta=1 fixed).
        # Created only when attn_h_correction_n > 0 and a constraint case is specified.
        shared_attn_h_constraint = None
        if config.attn_h_correction_n > 0 and config.attn_case_constrained_learnable:
            sub = _subconfig(config, attn_case_constrained_n=config.attn_h_correction_n,
                             attn_case_h_only=True)
            self.attn_h_constraint = AttnCasePartialConstraintModule(sub)
            shared_attn_h_constraint = self.attn_h_constraint

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(
                    [
                        Block(config, i, init_hc,
                              shared_attn_case_state=shared_attn_case_state,
                              attn_h_constraint=shared_attn_h_constraint)
                        for i in range(config.n_layer)
                    ]
                ),
                ln_f=RMSNorm(config.n_embd, bias=config.bias),
            )
        )

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(
                    param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

    def load_state_dict(self, state_dict, strict=True):
        state_dict = OrderedDict(state_dict)
        if hasattr(self, "attn_case_constraint"):
            constraint_keys = [key for key in state_dict if key.startswith("attn_case_constraint.")]
            if not constraint_keys:
                alpha = state_dict.get("shared_attn_case_alpha")
                h = state_dict.get("shared_attn_case_h")
                beta = state_dict.get("shared_attn_case_beta")
                if alpha is None or h is None or beta is None:
                    for legacy_name in ("alpha", "h", "beta"):
                        legacy_key = f"transformer.h.0.attn_case_{legacy_name}"
                        value = state_dict.get(legacy_key)
                        if legacy_name == "alpha":
                            alpha = value
                        elif legacy_name == "h":
                            h = value
                        else:
                            beta = value
                if alpha is not None and h is not None and beta is not None:
                    self.attn_case_constraint.init_from_effective(alpha, h, beta)
                    for key, value in self.attn_case_constraint.state_dict().items():
                        state_dict[f"attn_case_constraint.{key}"] = value
            state_dict.pop("shared_attn_case_alpha", None)
            state_dict.pop("shared_attn_case_h", None)
            state_dict.pop("shared_attn_case_beta", None)
            for legacy_name in ("alpha", "h", "beta"):
                for layer_idx in range(self.config.n_layer):
                    state_dict.pop(f"transformer.h.{layer_idx}.attn_case_{legacy_name}", None)
        expected_keys = set(super().state_dict().keys())
        shared_names = (
            "shared_attn_case_alpha",
            "shared_attn_case_h",
            "shared_attn_case_beta",
        )
        legacy_names = ("attn_case_alpha", "attn_case_h", "attn_case_beta")
        if any(hasattr(self, name) for name in shared_names):
            for shared_name, legacy_name in zip(shared_names, legacy_names):
                if shared_name in state_dict:
                    shared_value = state_dict[shared_name]
                else:
                    legacy_keys = [key for key in state_dict if key.endswith(f".{legacy_name}")]
                    if not legacy_keys:
                        continue
                    shared_value = state_dict[legacy_keys[0]]
                    if shared_name in expected_keys:
                        state_dict[shared_name] = shared_value
                for layer_idx in range(self.config.n_layer):
                    legacy_key = f"transformer.h.{layer_idx}.{legacy_name}"
                    if legacy_key in expected_keys:
                        state_dict.setdefault(legacy_key, shared_value)
                    else:
                        state_dict.pop(legacy_key, None)
                if shared_name not in expected_keys:
                    state_dict.pop(shared_name, None)
        return super().load_state_dict(state_dict, strict=strict)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size

        pos = torch.arange(0, t, dtype=torch.long, device=idx.device).unsqueeze(0)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)

        x = self.transformer.drop(tok_emb + pos_emb)
        x = self.expand_stream(x)

        vrl_state = self.vrl_state
        if vrl_state is not None:
            vrl_state.reset()

        for block in self.transformer.h:
            x = block(x, vrl_state=vrl_state)

        x = self.transformer.ln_f(x)
        x = self.reduce_stream(x)

        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def get_effective_attn_case_values(self, seq_len=None, device=None, dtype=torch.float32):
        if not self.config.attn_case_dynamics:
            raise ValueError("attn_case_dynamics is disabled")
        seq_len = self.config.block_size if seq_len is None else seq_len
        if hasattr(self, "attn_case_constraint"):
            return self.attn_case_constraint.effective_values(
                seq_len=seq_len, device=device, dtype=dtype
            )
        alpha = self.shared_attn_case_alpha if hasattr(self, "shared_attn_case_alpha") else self.transformer.h[0].attn_case_alpha
        h = self.shared_attn_case_h if hasattr(self, "shared_attn_case_h") else self.transformer.h[0].attn_case_h
        beta = self.shared_attn_case_beta if hasattr(self, "shared_attn_case_beta") else self.transformer.h[0].attn_case_beta
        alpha = alpha[:seq_len] if alpha.ndim > 0 else alpha
        h = h[:seq_len] if h.ndim > 0 else h
        beta = beta[:seq_len] if beta.ndim > 0 else beta
        if device is not None:
            alpha = alpha.to(device=device)
            h = h.to(device=device)
            beta = beta.to(device=device)
        if dtype is not None:
            alpha = alpha.to(dtype=dtype)
            h = h.to(dtype=dtype)
            beta = beta.to(dtype=dtype)
        return alpha, h, beta

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        decay = set()
        no_decay = set()

        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{param_name}" if module_name else param_name

                if param_name.endswith("bias"):
                    no_decay.add(full_name)
                elif param_name.endswith("weight") and isinstance(module, nn.Linear):
                    decay.add(full_name)
                elif param_name == "raw" and isinstance(
                    module, NegativeSymmetricValueProjection
                ):
                    # Keep optimizer behavior aligned with unconstrained c_attn.weight.
                    decay.add(full_name)
                elif param_name in {"raw_lower", "diag_raw"} and isinstance(
                    module, SignedSymmetricValueProjection
                ):
                    decay.add(full_name)
                elif param_name == "raw_skew" and isinstance(
                    module, FixedSpectrumSymmetricValueProjection
                ):
                    decay.add(full_name)
                else:
                    no_decay.add(full_name)

        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        decay = {pn for pn in decay if pn in param_dict}
        no_decay = {pn for pn in no_decay if pn in param_dict}
        lamb_params = {pn for pn in param_dict if "lamb" in pn}
        case_params = {
            pn for pn in param_dict
            if pn.startswith("attn_case_constraint.") or pn.startswith("attn_h_constraint.")
        }

        decay -= lamb_params
        no_decay -= lamb_params
        decay -= case_params
        no_decay -= case_params

        assert len(decay & no_decay) == 0
        assert len(param_dict.keys() - (decay | no_decay | lamb_params | case_params)) == 0

        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(no_decay)],
                "weight_decay": 0.0,
            },
        ]

        if lamb_params:
            lamb_lr = self.config.v_residual_lamb_lr
            optim_groups.append(
                {
                    "params": [param_dict[pn] for pn in sorted(lamb_params)],
                    "weight_decay": 0.0,
                    "lr": lamb_lr,
                    "lr_scale": lamb_lr / learning_rate,
                }
            )
        if case_params:
            case_lr = learning_rate * self.config.attn_case_constraint_lr_scale
            optim_groups.append(
                {
                    "params": [param_dict[pn] for pn in sorted(case_params)],
                    "weight_decay": 0.0,
                    "lr": case_lr,
                    "lr_scale": self.config.attn_case_constraint_lr_scale,
                }
            )

        use_fused = (
            device_type == "cuda"
        ) and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, fused=use_fused
        )

        return optimizer
