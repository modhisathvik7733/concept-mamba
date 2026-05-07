"""Single-GPU AMP trainer for the three arms.

Arm A (baseline):  L = L_LM
Arm B (concept):   L = L_LM + λ(t) · mean_c L_c   (true operator↔concept binding)
Arm C (shuffled):  L = L_LM + λ(t) · mean_c L_c   (operator↔concept binding shuffled)

The trainer is arm-agnostic; the caller wires in:
  - operators dict (cid -> frozen ConceptOperator)
  - pair_batches dict (cid -> TokenizedPairBatch) — already aligned for the arm

For Arm C, the *caller* shuffles the operator↔concept binding before calling.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ConceptMambaConfig
from ..data.text_corpus import lm_validation_batch
from ..losses.operator_loss import concept_aux_loss, lambda_schedule


def cross_entropy_lm(logits: torch.Tensor, labels: torch.Tensor, pad_id: int) -> torch.Tensor:
    """logits: (B, L, V), labels: (B, L)."""
    V = logits.size(-1)
    flat_logits = logits.reshape(-1, V)
    flat_labels = labels.reshape(-1)
    return F.cross_entropy(flat_logits, flat_labels, ignore_index=pad_id)


def freeze_operators(operators: Mapping[str, nn.Module]) -> None:
    for op in operators.values():
        op.eval()
        for p in op.parameters():
            p.requires_grad_(False)


def train(
    *,
    model,                                       # ConceptMamba
    cfg: ConceptMambaConfig,
    lm_iter: Iterator,                           # yields (input_ids, labels) on device
    val_token_stream: torch.Tensor,              # for periodic val loss
    pad_id: int,
    operators: Mapping[str, nn.Module] | None,   # None for baseline arm
    pair_batches: Mapping[str, "TokenizedPairBatch"] | None,  # None for baseline arm
    device: torch.device,
    run_dir: Path,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"
    log_f = open(log_path, "a")

    use_aux = (operators is not None) and (pair_batches is not None) and (cfg.arm != "baseline")
    if use_aux:
        freeze_operators(operators)

    # Optimizer over Mamba + bridge params (operator params excluded by being frozen).
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        trainable, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )

    def lr_at(step: int) -> float:
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
        # Cosine decay to 10% over the remainder.
        T = max(1, cfg.total_steps - cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / T
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else _null_ctx()

    model.train()
    t0 = time.time()
    last_metrics: dict = {}

    for step in range(cfg.total_steps):
        # Set LR.
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)

        x, y = next(lm_iter)
        x = x.to(device); y = y.to(device)

        opt.zero_grad(set_to_none=True)

        with amp_ctx:
            logits, _ = model.forward_lm(x)
            lm_loss = cross_entropy_lm(logits, y, pad_id=pad_id)

            aux_loss = torch.zeros((), device=device)
            aux_stats = None
            lam = 0.0
            if use_aux:
                lam = lambda_schedule(
                    step,
                    cfg.aux_warmup_steps,
                    cfg.aux_ramp_steps,
                    cfg.aux_lambda_max,
                )
                if lam > 0:
                    aux_stats = concept_aux_loss(
                        model=model,
                        operators=operators,
                        pair_batches=pair_batches,
                        device=device,
                        sample_per_concept=cfg.aux_concept_batch,
                    )
                    aux_loss = aux_stats.total_loss

            loss = lm_loss + lam * aux_loss

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            opt.step()

        # ---- Logging ----
        if step % cfg.log_every == 0 or step == cfg.total_steps - 1:
            log_entry = {
                "step": step,
                "lr": opt.param_groups[0]["lr"],
                "lm_loss": float(lm_loss.detach()),
                "lm_ppl": float(torch.exp(lm_loss.detach())),
                "aux_lambda": lam,
                "aux_loss": float(aux_loss.detach()) if torch.is_tensor(aux_loss) else float(aux_loss),
                "elapsed_s": time.time() - t0,
            }
            if aux_stats is not None:
                log_entry["per_concept_cos"] = aux_stats.per_concept_cos
            print(
                f"  step={step:>5}  lr={log_entry['lr']:.2e}  "
                f"lm_ppl={log_entry['lm_ppl']:.2f}  "
                f"λ={lam:.3f}  aux={log_entry['aux_loss']:.4f}"
            )
            log_f.write(json.dumps(log_entry) + "\n"); log_f.flush()
            last_metrics = log_entry

        # ---- Validation + checkpointing ----
        if (step + 1) % cfg.eval_every == 0 or step == cfg.total_steps - 1:
            val_loss = evaluate_val_loss(model, val_token_stream, cfg, pad_id, device)
            ckpt_path = run_dir / f"ckpt_step{step + 1:06d}.pt"
            torch.save(
                {
                    "step": step + 1,
                    "model_state_dict": model.state_dict(),
                    "cfg": asdict(cfg),
                    "val_loss": val_loss,
                },
                ckpt_path,
            )
            log_f.write(json.dumps({"step": step + 1, "val_loss": val_loss, "val_ppl": float(math.exp(val_loss))}) + "\n")
            log_f.flush()
            print(f"  >>> step={step + 1}  val_loss={val_loss:.4f}  val_ppl={math.exp(val_loss):.2f}  ckpt={ckpt_path.name}")

    log_f.close()
    return last_metrics


@torch.no_grad()
def evaluate_val_loss(model, val_token_stream, cfg, pad_id, device) -> float:
    model.eval()
    x, y = lm_validation_batch(val_token_stream, cfg.seq_len, batch_size=8, seed=12345)
    x = x.to(device); y = y.to(device)
    logits, _ = model.forward_lm(x)
    loss = cross_entropy_lm(logits, y, pad_id=pad_id)
    model.train()
    return float(loss.detach())


class _null_ctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False
