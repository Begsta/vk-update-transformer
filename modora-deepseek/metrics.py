import math
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modora import MoDoRALinear, set_knockout_expert, set_record_routing


def batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def accuracy_ci95(correct: int, total: int) -> tuple[float, float]:
    p = correct / max(total, 1)
    return p, 1.96 * math.sqrt(p * (1.0 - p) / max(total, 1))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


@torch.inference_mode()
def evaluate_full(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int = 4) -> dict:
    model.eval()
    loss_sum = 0.0
    all_probs, all_labels = [], []

    for batch in loader:
        batch = batch_to_device(batch, device)
        labels = batch["labels"]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(**batch)
        loss_sum += out.loss.item() * labels.numel()
        all_probs.append(F.softmax(out.logits.float(), dim=-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    preds = probs.argmax(axis=1)

    total = len(labels)
    correct = int((preds == labels).sum())
    acc, ci95 = accuracy_ci95(correct, total)
    per_class = {
        c: float((preds[labels == c] == c).mean()) if (labels == c).any() else 0.0
        for c in range(num_classes)
    }

    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": acc,
        "ci95": ci95,
        "ece": compute_ece(probs, labels),
        "per_class_acc": per_class,
    }


@torch.inference_mode()
def collect_routing_stats(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 4,
) -> dict | None:
    layers = [m for m in model.modules() if isinstance(m, MoDoRALinear)]
    if not layers:
        return None

    num_experts = layers[0].num_experts
    class_gate_sum = np.zeros((num_classes, num_experts), dtype=np.float64)
    class_counts = np.zeros(num_classes, dtype=np.float64)
    layer_load_sum = np.zeros((len(layers), num_experts), dtype=np.float64)
    total_tokens = 0.0

    model.eval()
    set_record_routing(model, True)
    try:
        for batch in loader:
            labels = batch["labels"].numpy()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            inputs = batch_to_device({k: v for k, v in batch.items() if k != "labels"}, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(**inputs)

            gates_per_layer = [m.last_gates.float() for m in layers]
            for li, g in enumerate(gates_per_layer):
                layer_load_sum[li] += (g * mask).sum(dim=(0, 1)).numpy()
            total_tokens += mask.sum().item()

            avg_gates = torch.stack(gates_per_layer, dim=0).mean(dim=0)
            sample_gates = ((avg_gates * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).numpy()
            for c in range(num_classes):
                c_mask = labels == c
                if c_mask.any():
                    class_gate_sum[c] += sample_gates[c_mask].sum(axis=0)
                    class_counts[c] += c_mask.sum()
    finally:
        set_record_routing(model, False)

    class_expert_matrix = class_gate_sum / np.maximum(class_counts[:, None], 1.0)
    layer_loads = layer_load_sum / max(total_tokens, 1.0)
    overall_load = layer_loads.mean(axis=0)
    entropy = float(-np.sum(overall_load * np.log(np.clip(overall_load, 1e-9, 1.0))) / math.log(num_experts))

    return {
        "class_expert_matrix": class_expert_matrix,
        "layer_loads": layer_loads,
        "overall_load": overall_load,
        "normalized_entropy": entropy,
    }


@torch.inference_mode()
def run_knockout_eval(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    base_per_class: dict,
    num_classes: int = 4,
) -> np.ndarray | None:
    layers = [m for m in model.modules() if isinstance(m, MoDoRALinear)]
    if not layers:
        return None

    num_experts = layers[0].num_experts
    deltas = np.zeros((num_experts, num_classes), dtype=np.float64)
    for e in range(num_experts):
        set_knockout_expert(model, e)
        res = evaluate_full(model, loader, device, num_classes=num_classes)
        for c in range(num_classes):
            deltas[e, c] = (res["per_class_acc"][c] - base_per_class[c]) * 100.0
    set_knockout_expert(model, None)
    return deltas


def make_adversarial_loader(
    split,
    tokenizer,
    collate_fn,
    batch_size: int = 32,
    max_length: int = 192,
    seed: int = 42,
) -> DataLoader:
    rng = random.Random(seed)
    by_class: dict[int, list[str]] = {}
    for row in split:
        by_class.setdefault(row["label"], []).append(row["text"])

    adv_texts, adv_labels = [], []
    for row in split:
        lbl = row["label"]
        other_cls = rng.choice([c for c in by_class if c != lbl])
        distractor = rng.choice(by_class[other_cls]).split(".")[0][:140].strip() + "."
        adv_texts.append(f"{row['text']} {distractor}")
        adv_labels.append(lbl)

    enc = tokenizer(adv_texts, truncation=True, max_length=max_length, return_token_type_ids=False)
    items = [
        {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "label": adv_labels[i]}
        for i in range(len(adv_labels))
    ]
    return DataLoader(items, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)


@torch.inference_mode()
def profile_inference(
    model: torch.nn.Module,
    sample_batch: dict,
    device: torch.device,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> dict:
    model.eval()
    inputs = batch_to_device({k: v for k, v in sample_batch.items() if k != "labels"}, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    for _ in range(n_warmup):
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "latency_p50_ms": float(np.percentile(times_ms, 50)),
        "latency_p95_ms": float(np.percentile(times_ms, 95)),
        "peak_vram_mb": float(peak_mb),
    }


def plot_routing_heatmap(matrix: np.ndarray, class_names: list[str], title: str, save_path=None) -> None:
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=[f"E{i}" for i in range(matrix.shape[1])],
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Expert")
    plt.ylabel("Class")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_knockout_heatmap(deltas: np.ndarray, class_names: list[str], title: str, save_path=None) -> None:
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        deltas,
        annot=True,
        fmt="+.2f",
        cmap="RdBu",
        center=0.0,
        xticklabels=class_names,
        yticklabels=[f"Drop E{i}" for i in range(deltas.shape[0])],
    )
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Disabled Expert")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


@torch.inference_mode()
def render_token_routing_html(
    model: torch.nn.Module,
    tokenizer,
    text: str,
    device: torch.device,
    class_names: list[str],
) -> str:
    colors = ["#ffd6a5", "#caffbf", "#9bf6ff", "#ffc6ff"]
    layers = [m for m in model.modules() if isinstance(m, MoDoRALinear)]
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, return_token_type_ids=False)
    inputs = batch_to_device(enc, device)

    model.eval()
    set_record_routing(model, True)
    try:
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(**inputs)
        probs = F.softmax(out.logits.float(), dim=-1)[0].cpu().numpy()
        gates = torch.stack([m.last_gates[0].float() for m in layers], dim=0).mean(dim=0).numpy()
    finally:
        set_record_routing(model, False)

    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    pred_cls = class_names[int(probs.argmax())]

    legend = " ".join(
        f'<span style="background:{colors[i]};padding:2px 6px;border-radius:4px;margin-right:6px;color:#111">'
        f'E{i} ({gates[:, i].mean():.0%})</span>'
        for i in range(gates.shape[1])
    )
    spans = []
    for tok, g in zip(tokens, gates):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        e = int(g.argmax())
        clean = tok[2:] if tok.startswith("##") else (" " + tok)
        spans.append(
            f'<span style="background:{colors[e]};padding:2px 3px;border-radius:3px;color:#111" '
            f'title="E{e}: {g[e]:.2f}">{clean}</span>'
        )
    probs_str = " | ".join(f"{name}: {p:.1%}" for name, p in zip(class_names, probs))
    return (
        f'<div style="font-family:sans-serif;line-height:1.9;padding:10px;border:1px solid #444;border-radius:8px">'
        f'<div><b>{pred_cls}</b> &nbsp; ({probs_str})</div>'
        f'<div style="margin:6px 0">{legend}</div>'
        f'<div>{"".join(spans)}</div></div>'
    )