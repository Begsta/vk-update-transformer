import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
    get_cosine_schedule_with_warmup,
)

from metrics import (
    batch_to_device,
    collect_routing_stats,
    evaluate_full,
    make_adversarial_loader,
    profile_inference,
    run_knockout_eval,
)
from modora import (
    collect_aux_loss,
    get_param_groups,
    inject_dora,
    inject_modora,
)

DATASET_ID = "fancyzhx/ag_news"
MODEL_ID = "distilbert/distilbert-base-uncased"

EXPERIMENT_SPECS = {
    "baseline_dora_attn": ("dora", "attention"),
    "naive_modora_attn": ("naive", "attention"),
    "balanced_top2_attn": ("balanced_top2", "attention"),
    "deepseek_modora_attn": ("deepseek", "attention"),
    "deepseek_modora_qkvo": ("deepseek", "qkvo"),
    "deepseek_modora_ffn": ("deepseek", "ffn"),
}


def prepare_data(
    batch_size: int = 32,
    max_length: int = 160,
    adv_max_length: int = 224,
    seed: int = 42,
    quick_run: bool = False,
) -> dict:
    news = load_dataset(DATASET_ID)
    class_names = news["train"].features["label"].names

    train_val = news["train"].train_test_split(
        test_size=2000,
        seed=seed,
        stratify_by_column="label",
    )
    train_split, val_split, test_split = train_val["train"], train_val["test"], news["test"]

    if quick_run:
        train_split = train_split.shuffle(seed=seed).select(range(2000))
        val_split = val_split.shuffle(seed=seed).select(range(500))
        test_split = test_split.shuffle(seed=seed).select(range(500))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )

    pin = torch.cuda.is_available()

    def make_loader(split, shuffle: bool = False):
        encoded = split.map(tokenize, batched=True, remove_columns=["text"])
        return DataLoader(
            encoded,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=2,
            pin_memory=pin,
        )

    return {
        "train_loader": make_loader(train_split, shuffle=True),
        "val_loader": make_loader(val_split),
        "test_loader": make_loader(test_split),
        "adv_loader": make_adversarial_loader(
            test_split,
            tokenizer,
            collate_fn,
            batch_size=batch_size,
            max_length=adv_max_length,
            seed=seed,
        ),
        "tokenizer": tokenizer,
        "class_names": class_names,
    }


def build_model(exp_name: str, class_names: list[str], device: torch.device, seed: int = 42):
    torch.manual_seed(seed)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(class_names),
        id2label=dict(enumerate(class_names)),
        label2id={name: idx for idx, name in enumerate(class_names)},
        dtype=torch.float32,
    ).to(device)

    kind, target = EXPERIMENT_SPECS[exp_name]
    if kind == "dora":
        return inject_dora(model, rank=8, target=target)
    return inject_modora(model, variant=kind, target=target)


def run_experiment(
    exp_name: str,
    data: dict,
    device: torch.device,
    results_dir: Path,
    epochs: int = 3,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.06,
    aux_weight: float = 0.005,
    max_grad_norm: float = 1.0,
    seed: int = 42,
):
    results_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(exp_name, data["class_names"], device, seed=seed)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    trainable_cnt = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.AdamW(get_param_groups(model, weight_decay=weight_decay), lr=lr)
    total_steps = len(data["train_loader"]) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = (-1.0, float("-inf"))
    best_state = None
    best_epoch = 1

    print(f"[{exp_name}] params={trainable_cnt:,}")
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ce_sum, aux_sum, n_seen = 0.0, 0.0, 0

        for batch in data["train_loader"]:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ce_loss = model(**batch).loss
                aux_loss = collect_aux_loss(model)
                loss = ce_loss + aux_weight * aux_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scale_before <= scaler.get_scale():
                scheduler.step()

            bs = batch["labels"].numel()
            ce_sum += ce_loss.item() * bs
            aux_sum += aux_loss.item() * bs
            n_seen += bs

        val_res = evaluate_full(model, data["val_loader"], device)
        score = (val_res["accuracy"], -val_res["loss"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_keys}

        print(
            f"  ep {epoch}/{epochs} | train_ce={ce_sum/n_seen:.4f} | aux={aux_sum/n_seen:.4f} | "
            f"val_acc={val_res['accuracy']:.4f} | val_loss={val_res['loss']:.4f} | val_ece={val_res['ece']:.4f}"
        )

    train_sec = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    sample_batch = next(iter(data["val_loader"]))
    test_res = evaluate_full(model, data["test_loader"], device)
    adv_res = evaluate_full(model, data["adv_loader"], device)
    prof_res = profile_inference(model, sample_batch, device)
    routing = collect_routing_stats(model, data["test_loader"], device)
    knockout = run_knockout_eval(model, data["test_loader"], device, test_res["per_class_acc"])

    summary = {
        "experiment": exp_name,
        "trainable_params": trainable_cnt,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_sec, 1),
        "test_acc": test_res["accuracy"],
        "test_ci95": test_res["ci95"],
        "test_loss": test_res["loss"],
        "ece": test_res["ece"],
        "adv_acc": adv_res["accuracy"],
        "adv_drop_pp": (adv_res["accuracy"] - test_res["accuracy"]) * 100.0,
        "latency_p50_ms": prof_res["latency_p50_ms"],
        "latency_p95_ms": prof_res["latency_p95_ms"],
        "peak_vram_mb": prof_res["peak_vram_mb"],
        "routing_entropy": None if routing is None else routing["normalized_entropy"],
        "expert_loads": None if routing is None else [round(x, 3) for x in routing["overall_load"].tolist()],
    }

    with open(results_dir / f"{exp_name}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"  test (ep {best_epoch}) | acc={summary['test_acc']:.4f} ± {summary['test_ci95']:.4f} | "
        f"ece={summary['ece']:.4f} | adv={summary['adv_acc']:.4f} | "
        f"p95={summary['latency_p95_ms']:.1f}ms | ent={summary['routing_entropy']}"
    )
    return model, summary, routing, knockout