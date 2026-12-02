import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


def _compute_dora_weight(
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    magnitude: torch.Tensor,
) -> torch.Tensor:
    direction = base_weight + lora_b @ lora_a
    row_norm = torch.linalg.vector_norm(direction.detach().float(), dim=-1, keepdim=True).to(direction.dtype)
    safe_norm = torch.where(row_norm == 0, torch.ones_like(row_norm), row_norm)
    return direction * (magnitude / safe_norm)


class DoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        if not 1 <= rank <= min(self.in_features, self.out_features):
            raise ValueError("Invalid rank")

        weight = base_layer.weight.detach().clone()
        bias = base_layer.bias
        self.register_buffer("base_weight", weight)
        self.register_buffer("base_bias", None if bias is None else bias.detach().clone())

        self.lora_a = nn.Parameter(weight.new_empty(rank, self.in_features))
        self.lora_b = nn.Parameter(weight.new_zeros(self.out_features, rank))
        self.magnitude = nn.Parameter(torch.linalg.vector_norm(weight, dim=1, keepdim=True))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def effective_weight(self) -> torch.Tensor:
        return _compute_dora_weight(self.base_weight, self.lora_a, self.lora_b, self.magnitude)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.effective_weight(), self.base_bias)

    @torch.no_grad()
    def to_linear(self) -> nn.Linear:
        weight = self.effective_weight()
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        merged.weight.copy_(weight)
        if merged.bias is not None:
            merged.bias.copy_(self.base_bias)
        return merged.requires_grad_(False).eval()


class MoDoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        num_experts: int = 4,
        expert_rank: int = 2,
        top_k: int | None = None,
        shared_rank: int = 0,
        use_balance_loss: bool = False,
        temperature: float = 0.7,
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.num_experts = num_experts
        self.top_k = num_experts if top_k is None else top_k
        self.shared_rank = shared_rank
        self.use_balance_loss = use_balance_loss
        self.temperature = temperature

        weight = base_layer.weight.detach().clone()
        bias = base_layer.bias
        self.register_buffer("base_weight", weight)
        self.register_buffer("base_bias", None if bias is None else bias.detach().clone())

        base_norm = torch.linalg.vector_norm(weight, dim=1, keepdim=True)
        self.lora_a = nn.Parameter(weight.new_empty(num_experts, expert_rank, self.in_features))
        self.lora_b = nn.Parameter(weight.new_zeros(num_experts, self.out_features, expert_rank))
        self.magnitude = nn.Parameter(base_norm.unsqueeze(0).expand(num_experts, -1, -1).clone())
        for idx in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_a[idx], a=math.sqrt(5))

        self.router = nn.Linear(
            self.in_features,
            num_experts,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        if shared_rank > 0:
            self.shared_a = nn.Parameter(weight.new_empty(shared_rank, self.in_features))
            self.shared_b = nn.Parameter(weight.new_zeros(self.out_features, shared_rank))
            self.shared_magnitude = nn.Parameter(base_norm.clone())
            self.shared_alpha_logit = nn.Parameter(
                torch.tensor(0.0, device=weight.device, dtype=weight.dtype)
            )
            nn.init.kaiming_uniform_(self.shared_a, a=math.sqrt(5))

        self.aux_loss: torch.Tensor | None = None
        self.knockout_expert: int | None = None
        self.record_routing: bool = False
        self.last_gates: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = self.router(inputs) / self.temperature
        probs = F.softmax(logits.float(), dim=-1)

        if self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            gates = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_vals)
            gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            topk_idx = None
            gates = probs

        if self.training and self.use_balance_loss:
            p_mean = probs.reshape(-1, self.num_experts).mean(dim=0)
            if topk_idx is not None:
                one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()
                f_mean = one_hot.sum(dim=-2).reshape(-1, self.num_experts).mean(dim=0) / self.top_k
            else:
                hard = F.one_hot(probs.argmax(dim=-1), num_classes=self.num_experts).float()
                f_mean = hard.reshape(-1, self.num_experts).mean(dim=0)
            self.aux_loss = self.num_experts * torch.sum(f_mean * p_mean)
        else:
            self.aux_loss = None

        if self.record_routing:
            self.last_gates = gates.detach().cpu()

        eff_w = _compute_dora_weight(
            self.base_weight.unsqueeze(0),
            self.lora_a,
            self.lora_b,
            self.magnitude,
        )
        if self.knockout_expert is not None:
            eff_w = eff_w.clone()
            eff_w[self.knockout_expert] = self.base_weight

        all_out = F.linear(inputs, eff_w.reshape(self.num_experts * self.out_features, self.in_features))
        all_out = all_out.view(*inputs.shape[:-1], self.num_experts, self.out_features)
        routed_out = (all_out * gates.to(all_out.dtype).unsqueeze(-1)).sum(dim=-2)

        if self.shared_rank > 0:
            alpha = torch.sigmoid(self.shared_alpha_logit).to(routed_out.dtype)
            shared_w = _compute_dora_weight(
                self.base_weight,
                self.shared_a,
                self.shared_b,
                self.shared_magnitude,
            )
            shared_out = F.linear(inputs, shared_w)
            out = alpha * shared_out + (1.0 - alpha) * routed_out
        else:
            out = routed_out

        if self.base_bias is not None:
            out = out + self.base_bias.to(out.dtype)
        return out


CONFIGS = {
    "naive": dict(num_experts=4, expert_rank=2, top_k=4, shared_rank=0, use_balance_loss=False, temperature=1.0),
    "balanced_top2": dict(num_experts=4, expert_rank=2, top_k=2, shared_rank=0, use_balance_loss=True, temperature=0.7),
    "deepseek": dict(num_experts=4, expert_rank=2, top_k=2, shared_rank=4, use_balance_loss=True, temperature=0.7),
}


def _replace_targets(model: nn.Module, target: str, factory) -> None:
    for block in model.distilbert.transformer.layer:
        if target == "attention":
            block.attention.q_lin = factory(block.attention.q_lin)
            block.attention.v_lin = factory(block.attention.v_lin)
        elif target == "qkvo":
            block.attention.q_lin = factory(block.attention.q_lin)
            block.attention.k_lin = factory(block.attention.k_lin)
            block.attention.v_lin = factory(block.attention.v_lin)
            block.attention.out_lin = factory(block.attention.out_lin)
        elif target == "ffn":
            block.ffn.lin1 = factory(block.ffn.lin1)
            block.ffn.lin2 = factory(block.ffn.lin2)
        else:
            raise ValueError(target)


def inject_dora(
    model: nn.Module,
    rank: int = 8,
    target: Literal["attention", "qkvo", "ffn"] = "attention",
) -> nn.Module:
    model.requires_grad_(False)
    _replace_targets(model, target, lambda layer: DoRALinear(layer, rank=rank))
    model.pre_classifier.requires_grad_(True)
    model.classifier.requires_grad_(True)
    return model


def inject_modora(
    model: nn.Module,
    variant: Literal["naive", "balanced_top2", "deepseek"],
    target: Literal["attention", "qkvo", "ffn"] = "attention",
) -> nn.Module:
    cfg = CONFIGS[variant]
    model.requires_grad_(False)
    _replace_targets(model, target, lambda layer: MoDoRALinear(layer, **cfg))
    model.pre_classifier.requires_grad_(True)
    model.classifier.requires_grad_(True)
    return model


def get_param_groups(model: nn.Module, weight_decay: float = 0.01) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "magnitude" in name or "alpha_logit" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def collect_aux_loss(model: nn.Module) -> torch.Tensor:
    losses = [
        m.aux_loss
        for m in model.modules()
        if isinstance(m, MoDoRALinear) and m.aux_loss is not None
    ]
    if not losses:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(losses).mean()


def set_knockout_expert(model: nn.Module, expert_idx: int | None) -> None:
    for m in model.modules():
        if isinstance(m, MoDoRALinear):
            m.knockout_expert = expert_idx


def set_record_routing(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, MoDoRALinear):
            m.record_routing = enabled
            if not enabled:
                m.last_gates = None


if __name__ == "__main__":
    torch.manual_seed(7)
    base = nn.Linear(16, 12)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        ref = base(x)

    dora = DoRALinear(base, rank=4)
    with torch.no_grad():
        torch.testing.assert_close(dora(x), ref)
        torch.testing.assert_close(dora.to_linear()(x), dora(x))
    print("OK dora")

    for name, cfg in CONFIGS.items():
        layer = MoDoRALinear(base, **cfg)
        with torch.no_grad():
            torch.testing.assert_close(layer(x), ref)
        out = layer(x)
        loss = out.sum() + (0.005 * layer.aux_loss if layer.aux_loss is not None else 0.0)
        loss.backward()
        assert layer.router.weight.grad is not None
        assert layer.lora_b.grad is not None
        assert layer.magnitude.grad is not None
        layer.knockout_expert = 0
        with torch.no_grad():
            _ = layer(x)
        layer.knockout_expert = None
        print(f"OK {name}")