# All training utilities + dataset prep + upcycling routines in ONE place.

import math, time, torch
import torch.nn.functional as F
from torch import nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from .core import labelthis


def build_dataset(
    dataset_id,
    subset,
    split,
    tokenizer,
    block_size,
    max_samples=1000,
    text_column="text",
    val_fraction=None,
    seed=42,
):
    ds = load_dataset(dataset_id, subset, split=split) if subset else load_dataset(dataset_id, split=split)
    ds = ds.select(range(max_samples))

    EOS = tokenizer.eos_token_id
    def tok(batch):
        out = tokenizer(batch[text_column], add_special_tokens=False, return_attention_mask=True)
        out["input_ids"]      = [ids + [EOS] for ids in out["input_ids"]]
        out["attention_mask"] = [m   + [1]   for m   in out["attention_mask"]]
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"]}

    ds = ds.map(tok, batched=True, remove_columns=[c for c in ds.column_names if c not in ("input_ids", "attention_mask")])

    def group_per_doc(batch):
        out_ids = []
        for ids in batch["input_ids"]:
            L = len(ids); n = (L // block_size) * block_size
            for i in range(0, n, block_size):
                out_ids.append(ids[i:i+block_size])
        return {"input_ids": out_ids, "attention_mask": [[1]*len(o) for o in out_ids]}

    ds = ds.map(group_per_doc, batched=True)

    if val_fraction and 0.0 < val_fraction < 1.0:
        ds = ds.train_test_split(test_size=val_fraction, seed=seed, shuffle=True)
        train_ds, val_ds = ds["train"], ds["test"]
        train_ds.set_format(type="torch", columns=["input_ids","attention_mask"])
        val_ds.set_format(type="torch", columns=["input_ids","attention_mask"])
        return train_ds, val_ds

    ds.set_format(type="torch", columns=["input_ids","attention_mask"])
    return ds

# ------------------------- losses / eval / metric -------------------------

def causal_lm_loss(model, batch, device, lb_coef: float = 0.0):
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    out = model(input_ids=input_ids, attention_mask=attention_mask)  # {'logits': [B,T,V]}
    logits = out["logits"]
    logits_shifted = logits[:, :-1, :]
    labels = input_ids[:, 1:]
    ce_loss = F.cross_entropy(
        logits_shifted.reshape(-1, logits_shifted.size(-1)),
        labels.reshape(-1),
        reduction="mean",
    )
    _, aux_lb = model.get_expert_utilization()
    total_loss = ce_loss + lb_coef * aux_lb
    return total_loss, ce_loss.detach(), aux_lb.detach()

@torch.no_grad()
def evaluate_loss(model, data_loader, device, max_batches: int | None = None):
    model.eval()
    total_ce_sum, total_tokens, total_aux, n_batches = 0.0, 0, 0.0, 0
    for i, batch in enumerate(data_loader):
        if max_batches is not None and i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        logits_shifted = logits[:, :-1, :]
        labels = input_ids[:, 1:]
        per_tok = F.cross_entropy(
            logits_shifted.reshape(-1, logits_shifted.size(-1)),
            labels.reshape(-1),
            reduction="none",
        ).view_as(labels)
        total_ce_sum += per_tok.sum().item()
        total_tokens += per_tok.numel()
        _, aux_lb = model.get_expert_utilization()
        total_aux += aux_lb.item(); n_batches += 1
    mean_ce = total_ce_sum / max(total_tokens, 1)
    ppl = math.exp(mean_ce) if mean_ce < 50 else float("inf")
    mean_aux = total_aux / max(n_batches, 1) if n_batches else 0.0
    model.train()
    return {"loss": mean_ce, "ppl": ppl, "aux_lb": mean_aux}

@labelthis('Top2Margin')
@torch.no_grad()
def custom_moe_metric(model, data_loader, device, max_batches: int | None = None):
    model.eval()
    n_batches, mean_margin = 0, 0.0
    for i, batch in enumerate(data_loader):
        n_batches += 1
        if max_batches is not None and i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        _ = model(input_ids=input_ids, attention_mask=attention_mask)
        expertutil, _ = model.get_expert_utilization()
        B,T,C = expertutil[0].shape
        flat = torch.stack(expertutil, dim=0).reshape(-1, C)
        vals, _ = torch.topk(flat, 2, dim=1)
        margin_sum = (vals[:,0] - vals[:,1]).mean()
        mean_margin += margin_sum.item()
    return mean_margin / n_batches

# ------------------------- upcycling -------------------------

@torch.no_grad()
def upcycle_dense_model(dense_model, smol_moe):
    dense = dense_model; small = smol_moe
    small.model.embed_tokens.weight.copy_(dense.model.embed_tokens.weight)
    small.model.norm.weight.copy_(dense.model.norm.weight)
    small.lm_head.weight.copy_(dense.lm_head.weight)
    L = len(dense.model.layers); assert L == len(small.model.layers)
    for i in range(L):
        d_blk = dense.model.layers[i]; s_blk = small.model.layers[i]
        # Attention
        s_blk.self_attn.W_query.weight.copy_(d_blk.self_attn.q_proj.weight)
        s_blk.self_attn.W_key.weight.copy_(d_blk.self_attn.k_proj.weight)
        s_blk.self_attn.W_value.weight.copy_(d_blk.self_attn.v_proj.weight)
        s_blk.self_attn.W_output.weight.copy_(d_blk.self_attn.o_proj.weight)
        # Norms
        s_blk.pre_attn_rmsnorm.weight.copy_(d_blk.input_layernorm.weight)
        s_blk.pre_moe_rmsnorm.weight.copy_(d_blk.post_attention_layernorm.weight)
        # Router init
        nn.init.xavier_uniform_(s_blk.moe.gate.weight)
        # FFNs → MoE banks
        W_gate = d_blk.mlp.gate_proj.weight
        W_up   = d_blk.mlp.up_proj.weight
        W_down = d_blk.mlp.down_proj.weight
        E,D,H = s_blk.moe.E, s_blk.moe.D, s_blk.moe.H
        assert W_gate.shape==(H,D) and W_up.shape==(H,D) and W_down.shape==(D,H)
        W_gate_T, W_up_T, W_down_T = W_gate.T.contiguous(), W_up.T.contiguous(), W_down.T.contiguous()
        for e in range(E):
            s_blk.moe.gate_bank[e].copy_(W_gate_T)
            s_blk.moe.up_bank[e].copy_(W_up_T)
            s_blk.moe.down_bank[e].copy_(W_down_T)

def _avg3(a, b, c): return (a + b + c) / 3.0
def _assert_same_shape(*tensors):
    s0 = tensors[0].shape
    for t in tensors[1:]:
        assert t.shape == s0, f"Shape mismatch: {s0} vs {t.shape}"

@torch.no_grad()
def upcycle_three_dense_to_moe(code_dense, math_dense, chat_dense, smol_moe, init_router="kaiming"):
    for m in (code_dense, math_dense, chat_dense):
        m.eval()
    smol_moe.train()
    # top-level avgs
    _assert_same_shape(code_dense.model.embed_tokens.weight, math_dense.model.embed_tokens.weight, chat_dense.model.embed_tokens.weight)
    smol_moe.model.embed_tokens.weight.copy_(_avg3(code_dense.model.embed_tokens.weight, math_dense.model.embed_tokens.weight, chat_dense.model.embed_tokens.weight))
    _assert_same_shape(code_dense.model.norm.weight, math_dense.model.norm.weight, chat_dense.model.norm.weight)
    smol_moe.model.norm.weight.copy_(_avg3(code_dense.model.norm.weight, math_dense.model.norm.weight, chat_dense.model.norm.weight))
    _assert_same_shape(code_dense.lm_head.weight, math_dense.lm_head.weight, chat_dense.lm_head.weight)
    smol_moe.lm_head.weight.copy_(_avg3(code_dense.lm_head.weight, math_dense.lm_head.weight, chat_dense.lm_head.weight))
    # layers
    L = len(code_dense.model.layers)
    assert L==len(math_dense.model.layers)==len(chat_dense.model.layers)==len(smol_moe.model.layers)
    E = smol_moe.model.layers[0].moe.E; assert E>=3
    for i in range(L):
        d_code = code_dense.model.layers[i]
        d_math = math_dense.model.layers[i]
        d_chat = chat_dense.model.layers[i]
        s_blk  = smol_moe.model.layers[i]
        # attn avg
        _assert_same_shape(d_code.self_attn.q_proj.weight, d_math.self_attn.q_proj.weight, d_chat.self_attn.q_proj.weight)
        s_blk.self_attn.W_query.weight.copy_(_avg3(d_code.self_attn.q_proj.weight, d_math.self_attn.q_proj.weight, d_chat.self_attn.q_proj.weight))
        _assert_same_shape(d_code.self_attn.k_proj.weight, d_math.self_attn.k_proj.weight, d_chat.self_attn.k_proj.weight)
        s_blk.self_attn.W_key.weight.copy_(_avg3(d_code.self_attn.k_proj.weight, d_math.self_attn.k_proj.weight, d_chat.self_attn.k_proj.weight))
        _assert_same_shape(d_code.self_attn.v_proj.weight, d_math.self_attn.v_proj.weight, d_chat.self_attn.v_proj.weight)
        s_blk.self_attn.W_value.weight.copy_(_avg3(d_code.self_attn.v_proj.weight, d_math.self_attn.v_proj.weight, d_chat.self_attn.v_proj.weight))
        _assert_same_shape(d_code.self_attn.o_proj.weight, d_math.self_attn.o_proj.weight, d_chat.self_attn.o_proj.weight)
        s_blk.self_attn.W_output.weight.copy_(_avg3(d_code.self_attn.o_proj.weight, d_math.self_attn.o_proj.weight, d_chat.self_attn.o_proj.weight))
        # norms avg
        _assert_same_shape(d_code.input_layernorm.weight, d_math.input_layernorm.weight, d_chat.input_layernorm.weight)
        s_blk.pre_attn_rmsnorm.weight.copy_(_avg3(d_code.input_layernorm.weight, d_math.input_layernorm.weight, d_chat.input_layernorm.weight))
        _assert_same_shape(d_code.post_attention_layernorm.weight, d_math.post_attention_layernorm.weight, d_chat.post_attention_layernorm.weight)
        s_blk.pre_moe_rmsnorm.weight.copy_(_avg3(d_code.post_attention_layernorm.weight, d_math.post_attention_layernorm.weight, d_chat.post_attention_layernorm.weight))
        # router init
        nn.init.xavier_uniform_(s_blk.moe.gate.weight)
        # FFNs → banks
        def _get_ff(d_blk):
            return d_blk.mlp.gate_proj.weight, d_blk.mlp.up_proj.weight, d_blk.mlp.down_proj.weight
        c_gate, c_up, c_down = _get_ff(d_code)
        m_gate, m_up, m_down = _get_ff(d_math)
        s_gate, s_up, s_down = _get_ff(d_chat)
        H,D = c_up.shape
        _assert_same_shape(c_up, m_up, s_up); _assert_same_shape(c_gate, m_gate, s_gate); _assert_same_shape(c_down, m_down, s_down)
        def _to_banks(W_gate, W_up, W_down):
            return W_gate.T.contiguous(), W_up.T.contiguous(), W_down.T.contiguous()
        c_gate_T, c_up_T, c_down_T = _to_banks(c_gate, c_up, c_down)
        m_gate_T, m_up_T, m_down_T = _to_banks(m_gate, m_up, m_down)
        s_gate_T, s_up_T, s_down_T = _to_banks(s_gate, s_up, s_down)
        s_blk.moe.gate_bank[0].copy_(c_gate_T); s_blk.moe.up_bank[0].copy_(c_up_T); s_blk.moe.down_bank[0].copy_(c_down_T)
        s_blk.moe.gate_bank[1].copy_(m_gate_T); s_blk.moe.up_bank[1].copy_(m_up_T); s_blk.moe.down_bank[1].copy_(m_down_T)
        s_blk.moe.gate_bank[2].copy_(s_gate_T); s_blk.moe.up_bank[2].copy_(s_up_T); s_blk.moe.down_bank[2].copy_(s_down_T)
        for e in range(3, E):
            s_blk.moe.gate_bank[e].zero_(); s_blk.moe.up_bank[e].zero_(); s_blk.moe.down_bank[e].zero_()
