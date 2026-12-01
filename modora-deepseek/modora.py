import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


class DoRAExpert(nn.Module):
    """Один DoRA-эксперт поверх общего замороженного base_weight."""

    def __init__(self, base_weight: torch.Tensor, rank: int):
        super().__init__()
        out_features, in_features = base_weight.shape
        if not 1 <= rank <= min(in_features, out_features):
            raise ValueError("rank должен быть от 1 до min(in_features, out_features)")

        self.lora_a = nn.Parameter(base_weight.new_empty(rank, in_features))
        self.lora_b = nn.Parameter(base_weight.new_zeros(out_features, rank))
        self.magnitude = nn.Parameter(
            torch.linalg.vector_norm(base_weight, dim=1, keepdim=True).clone()
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def effective_weight(self, base_weight: torch.Tensor) -> torch.Tensor:
        direction = base_weight + self.lora_b @ self.lora_a
        row_norm = torch.linalg.vector_norm(direction.detach(), dim=1, keepdim=True)
        safe_norm = torch.where(row_norm == 0, 1.0, row_norm)
        return direction * (self.magnitude / safe_norm)


class MoDoRALinear(nn.Module):
    """Mixture-of-DoRA (Naive / Balanced Top-K / DeepSeek Shared+Routed) поверх nn.Linear."""

    def __init__(
        self,
        base_layer: nn.Linear,
        num_experts: int = 4,
        expert_rank: int = 2,
        top_k: int | None = None,
        shared_rank: int = 0,
        use_balance_loss: bool = False,
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.num_experts = num_experts
        self.top_k = num_experts if top_k is None else top_k
        self.use_balance_loss = use_balance_loss

        weight = base_layer.weight.detach().clone()
        bias = base_layer.bias
        self.register_buffer("base_weight", weight)
        self.register_buffer("base_bias", None if bias is None else bias.detach().clone())

        self.experts = nn.ModuleList(
            [DoRAExpert(weight, rank=expert_rank) for _ in range(num_experts)]
        )
        self.router = nn.Linear(
            self.in_features,
            num_experts,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        if shared_rank > 0:
            self.shared_expert = DoRAExpert(weight, rank=shared_rank)
            # alpha = sigmoid(0.0) = 0.5 на старте
            self.shared_alpha_logit = nn.Parameter(
                torch.tensor(0.0, device=weight.device, dtype=weight.dtype)
            )
        else:
            self.shared_expert = None
            self.shared_alpha_logit = None

        # Служебные поля для aux_loss, knock-out и визуализации роутинга
        self.aux_loss: torch.Tensor | None = None
        self.knockout_expert: int | None = None
        self.record_routing: bool = False
        self.last_gates: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        router_logits = self.router(inputs)
        probs = F.softmax(router_logits, dim=-1)

        if self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            gates = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_vals)
            gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            topk_idx = None
            gates = probs

        if self.training and self.use_balance_loss:
            P = probs.reshape(-1, self.num_experts).mean(dim=0)
            if topk_idx is not None:
                one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()
                f = one_hot.sum(dim=-2).reshape(-1, self.num_experts).mean(dim=0) / self.top_k
            else:
                hard = F.one_hot(probs.argmax(dim=-1), num_classes=self.num_experts).float()
                f = hard.reshape(-1, self.num_experts).mean(dim=0)
            self.aux_loss = self.num_experts * torch.sum(f * P)
        else:
            self.aux_loss = None

        if self.record_routing:
            self.last_gates = gates.detach().cpu()

        routed_out = torch.zeros(
            *inputs.shape[:-1],
            self.out_features,
            device=inputs.device,
            dtype=inputs.dtype,
        )
        for idx, expert in enumerate(self.experts):
            if self.knockout_expert == idx:
                # Откатываем адаптацию отключённого эксперта к базовому W0
                eff_w = self.base_weight
            else:
                eff_w = expert.effective_weight(self.base_weight)
            routed_out = routed_out + gates[..., idx : idx + 1] * F.linear(inputs, eff_w, None)

        if self.shared_expert is not None:
            alpha = torch.sigmoid(self.shared_alpha_logit)
            shared_w = self.shared_expert.effective_weight(self.base_weight)
            shared_out = F.linear(inputs, shared_w, None)
            out = alpha * shared_out + (1.0 - alpha) * routed_out
        else:
            out = routed_out

        if self.base_bias is not None:
            out = out + self.base_bias
        return out


CONFIGS = {
    "naive": dict(num_experts=4, expert_rank=2, top_k=4, shared_rank=0, use_balance_loss=False),
    "balanced_top2": dict(num_experts=4, expert_rank=2, top_k=2, shared_rank=0, use_balance_loss=True),
    "deepseek": dict(num_experts=4, expert_rank=2, top_k=2, shared_rank=4, use_balance_loss=True),
}


def inject_modora(
    model: nn.Module,
    variant: Literal["naive", "balanced_top2", "deepseek"],
    target: Literal["attention", "ffn"] = "attention",
) -> nn.Module:
    """Замораживает DistilBERT, вставляет MoDoRALinear в выбранные слои и размораживает голову."""
    cfg = CONFIGS[variant]
    model.requires_grad_(False)

    for block in model.distilbert.transformer.layer:
        if target == "attention":
            block.attention.q_lin = MoDoRALinear(block.attention.q_lin, **cfg)
            block.attention.v_lin = MoDoRALinear(block.attention.v_lin, **cfg)
        elif target == "ffn":
            block.ffn.lin1 = MoDoRALinear(block.ffn.lin1, **cfg)
            block.ffn.lin2 = MoDoRALinear(block.ffn.lin2, **cfg)
        else:
            raise ValueError(f"Неизвестный target: {target}")

    model.pre_classifier.requires_grad_(True)
    model.classifier.requires_grad_(True)
    return model


def collect_aux_loss(model: nn.Module) -> torch.Tensor:
    """Возвращает средний load-balancing loss по всем MoDoRALinear слоям."""
    losses = [
        m.aux_loss
        for m in model.modules()
        if isinstance(m, MoDoRALinear) and m.aux_loss is not None
    ]
    if not losses:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(losses).mean()


def set_knockout_expert(model: nn.Module, expert_idx: int | None) -> None:
    """Включает или выключает режим Expert Knock-out (None — все эксперты работают)."""
    for m in model.modules():
        if isinstance(m, MoDoRALinear):
            m.knockout_expert = expert_idx


def set_record_routing(model: nn.Module, enabled: bool) -> None:
    """Включает запись весов роутера для построения heatmap и подсветки токенов."""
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

    for name, cfg in CONFIGS.items():
        layer = MoDoRALinear(base, **cfg)
        with torch.no_grad():
            torch.testing.assert_close(layer(x), ref)
        out = layer(x)
        loss = out.sum() + (0.01 * layer.aux_loss if layer.aux_loss is not None else 0.0)
        loss.backward()
        assert layer.router.weight.grad is not None
        print(f"[OK] {name}: старт совпадает с базовым nn.Linear, градиенты проходят.")