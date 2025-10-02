import time, math, torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


def timed(fn):
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        out = fn(*args, **kwargs)
        total_time = time.perf_counter() - start_time
        print(f"time={total_time:.3f}s")
        return out
    return wrapper

def labelthis(label):
    def deco(fn):
        fn.label = label
        return fn
    return deco

def pretty_dt(s: float) -> str:
    if s < 1e-6: return f"{s*1e9:.0f} ns"
    if s < 1e-3: return f"{s*1e6:.0f} µs"
    if s < 1:    return f"{s*1e3:.0f} ms"
    if s < 60:   return f"{s:.3f} s"
    h, s = divmod(s, 3600); m, s = divmod(s, 60)
    return (f"{int(m)}m {int(s)}s" if h < 1 else f"{int(h)}h {int(m)}m {int(s)}s")

def detach_metrics(metrics: dict):
    def to_cpu(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().item() if x.dim() == 0 else x.detach().cpu().tolist()
        elif isinstance(x, list):
            return [to_cpu(y) for y in x]
        elif isinstance(x, dict):
            return {k: to_cpu(v) for k, v in x.items()}
        return x
    return {k: to_cpu(v) for k, v in metrics.items()}

def plot_metrics(metrics: dict, x_vals=None, suptitle="Training Metrics"):
    metrics = detach_metrics(metrics)
    keys = list(metrics.keys())
    n = len(keys)
    length = len(next(iter(metrics.values()))) if n else 0
    if not x_vals:
        x_vals = list(range(1, length + 1))
    fig, axes = plt.subplots(1, n, figsize=(4*n, 3), constrained_layout=True)
    if n == 1:
        axes = [axes]
    palette = plt.cm.tab10.colors
    for i, (ax, key_str) in enumerate(zip(axes, keys)):
        y_vals = metrics[key_str]
        ax.plot(x_vals, y_vals, marker="o", color=palette[i % len(palette)])
        ax.set_title(key_str); ax.grid(True, alpha=0.3)
    fig.suptitle(suptitle); fig.supxlabel("Steps"); plt.show()


class smolMoEConfig:
    vocab_size=49152
    hidden_size=576
    intermediate_size=1536
    num_hidden_layers = 30
    num_heads=9
    kv_heads=3
    num_experts = 3
    num_experts_per_tok = 1

config = smolMoEConfig
TEST_PROMPT = "Where is the Great Wall?"


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    if cos.device != q.device:
        cos = cos.to(q.device);  sin = sin.to(q.device)
    cos = cos.unsqueeze(unsqueeze_dim); sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

class RotaryEmbedder(nn.Module):
    def __init__(self, dim, base):
        super().__init__()
        self.freq = 1/(base ** (torch.arange(0, dim, 2, dtype=torch.int64).float()/dim))
    @torch.no_grad()
    def forward(self,x):
        pos = torch.arange(x.shape[-2],dtype=torch.long)
        angles = torch.einsum('f,p->pf', self.freq, pos.float()).unsqueeze(dim=0)
        emb = torch.cat((angles, angles), dim=-1)
        return emb.cos(), emb.sin()

class MoE(nn.Module):
    """
    Your MoE MLP (swiglu-style), with LB loss/stat collection.
    """
    def __init__(self, num_experts_per_tok: int, num_experts: int, emb_dim: int, moe_dim: int, dtype=torch.float32):
        super().__init__()
        self.k = int(num_experts_per_tok)
        self.E = int(num_experts)
        self.D = int(emb_dim)
        self.H = int(moe_dim)
        # ### BUG FIX ### use gate -> E experts
        self.gate = nn.Linear(self.D, self.E, bias=False, dtype=dtype)
        self.gate_bank = nn.Parameter(torch.empty(self.E, self.D, self.H, dtype=dtype))
        self.up_bank   = nn.Parameter(torch.empty(self.E, self.D, self.H, dtype=dtype))
        self.down_bank = nn.Parameter(torch.empty(self.E, self.H, self.D, dtype=dtype))
        # runtime stats
        self._aux_lb = None
        self._expert_utilization = None

    def expert_utilization(self, logits):
        # Switch/Load-balance style aux. See Fedus et al. 2021. :contentReference[oaicite:0]{index=0}
        probs = F.softmax(logits, dim = -1)
        P = probs.mean(dim=(0, 1))
        # top-k one-hot selection
        topk = torch.topk(probs, k=self.k, dim=-1).indices
        selected = F.one_hot(topk, num_classes=self.E).to(probs.dtype)   # [B,T,K,E]
        load = selected.mean(dim=(0,1,2))
        self._aux_lb = self.E * torch.sum(load * P)
        # store probs per token (B,T,E) as utilization proxy
        self._expert_utilization = probs

    def forward(self, x):
        B, T, D = x.shape
        assert D == self.D, f"Expected emb_dim={self.D}, got {D}"
        logits = self.gate(x)
        if self.training:
            logits = logits + torch.randn_like(logits) * 1e-1
        topk_vals, topk_idx = torch.topk(logits, k=self.k, dim=-1)          # [B,T,K]
        gate_weights = F.softmax(topk_vals, dim=-1)                          # [B,T,K]
        a = torch.einsum("btd,edh->bteh", x, self.gate_bank)
        u = torch.einsum("btd,edh->bteh", x, self.up_bank)
        h = F.silu(a) * u
        y = torch.einsum("bteh,ehd->bted", h, self.down_bank)
        gather_idx = topk_idx.unsqueeze(-1).expand(B, T, self.k, D)
        y_topk = torch.gather(y, dim=2, index=gather_idx)                    # [B,T,K,D]
        y = (y_topk * gate_weights.unsqueeze(-1)).sum(dim=2)                 # [B,T,D]
        self.expert_utilization(logits)
        return y


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states

class RopeAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size=config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size//self.num_heads
        self.kv_heads = config.kv_heads
        self.rope_theta = 10000.0
        self.W_query = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.W_key   = nn.Linear(config.hidden_size, self.kv_heads  * self.head_dim, bias=False)
        self.W_value = nn.Linear(config.hidden_size, self.kv_heads  * self.head_dim, bias=False)
        self.W_output= nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedder(base=self.rope_theta, dim=config.hidden_size//self.num_heads)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None):
        b, q, _ = hidden_states.size()
        q_states = self.W_query(hidden_states)
        k_states = self.W_key(hidden_states)
        v_states = self.W_value(hidden_states)
        q_states = q_states.view(b, q, self.num_heads, self.head_dim).transpose(1, 2)
        k_states = k_states.view(b, q, self.kv_heads, self.head_dim).transpose(1, 2)
        v_states = v_states.view(b, q, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(v_states)
        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
        __kv_groups = self.num_heads // self.kv_heads
        k_states = repeat_kv(k_states, __kv_groups)
        v_states = repeat_kv(v_states, __kv_groups)
        attn_weights = torch.matmul(q_states, k_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(b, q, -1)
        return self.W_output(attn_output)

class LlamaDecoder(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.self_attn = RopeAttention(config)
        self.moe = MoE(num_experts=config.num_experts,
                       num_experts_per_tok=config.num_experts_per_tok,
                       emb_dim=config.hidden_size,
                       moe_dim=config.intermediate_size)
        self.pre_attn_rmsnorm = RMSNorm(config.hidden_size, eps=1e-05)
        self.pre_moe_rmsnorm = RMSNorm(config.hidden_size, eps=1e-05)

    def forward(self,hidden_states, attention_mask):
        residual = hidden_states
        hidden_states = self.pre_attn_rmsnorm(hidden_states)
        attention_mask = torch.triu(
            torch.full((attention_mask.shape[-1],attention_mask.shape[-1]),
                       fill_value=float('-inf'), device = hidden_states.device), diagonal=1)
        hidden_states = self.self_attn(hidden_states=hidden_states, attention_mask=attention_mask)
        hidden_states += residual
        residual = hidden_states
        hidden_states = self.pre_moe_rmsnorm(hidden_states)
        hidden_states = self.moe(hidden_states)
        hidden_states += residual
        return (hidden_states,)

class smolMoEModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(num_embeddings=config.vocab_size,
                                         embedding_dim=config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoder(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=1e-05)

    def forward(self, input_ids=None, attention_mask=None):
        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attention_mask=attention_mask)[0]
        hidden_states = self.norm(hidden_states)
        return [hidden_states]

class smolMoELM(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.model = smolMoEModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self,input_ids,attention_mask):
        hidden_states = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        logits = self.lm_head(hidden_states).float()
        return {'logits':logits}

    def get_expert_utilization(self):
        # Collect expert utilization and mean LB loss across MoE layers
        lb_terms = []
        utilization = []
        device = next(self.parameters()).device
        for m in self.model.modules():
            if hasattr(m, "_aux_lb") and hasattr(m, "_expert_utilization"):
                if m._expert_utilization is not None:
                    utilization.append(m._expert_utilization)
                if m._aux_lb is not None:
                    term = m._aux_lb
                    if not torch.is_tensor(term):
                        term = torch.tensor(term, device=device)
                    lb_terms.append(term)
        total_lb_loss = torch.stack(lb_terms).mean() if lb_terms else torch.tensor(0.0, device=device)
        return utilization, total_lb_loss

    def reset_weights_and_metrics(self):
        with torch.no_grad():
            modules = list(self.modules())[1:]
            for m in modules:
                fn = getattr(m, "reset_parameters_", None) or getattr(m, "reset_parameters", None)
                if callable(fn):
                    fn()
            for m in modules:
                if hasattr(m, "reset_parameters") or hasattr(m, "reset_parameters_"):
                    continue
                for name, p in m.named_parameters(recurse=False):
                    if p.dim() == 1:
                        if name == "bias":
                            p.zero_()
                        else:
                            p.fill_(1.0)
                    else:
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))


@timed
def __generate(model, tokenizer, inputs, num_tokens, device=None):
    collect = []
    if device is not None:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        model = model.to(device)
    for _ in range(num_tokens):
        output = model(**inputs)
        output_id = torch.argmax(output['logits'][0,-1]).item()
        collect.append(output_id)
        if output_id==tokenizer.eos_token_id:
            break
        newtok = torch.tensor([output_id], device=inputs['input_ids'].device)
        inputs['input_ids'] = torch.unsqueeze(torch.cat([inputs['input_ids'][0], newtok]),dim=0)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    return tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(collect))

def generation_compare(prompt, num_tokens, tokenizer, model_A, model_B=None, device=None):
    print()
    print(f"{'>'*20}\n\tPrompt\n{'<'*20}\n{prompt}\n\n")
    model_inputs = tokenizer(prompt, return_tensors='pt')
    print(f"{'>'*30}\n\tModel_A Generation\n{'<'*30}\n{__generate(model_A,  tokenizer, model_inputs, num_tokens, device=device)}")
    print("\n\n")
    if model_B:
        model_inputs = tokenizer(prompt, return_tensors='pt')
        print(f"{'>'*30}\n\tModel_B Generation\n{'<'*30}\n{__generate(model_B,  tokenizer, model_inputs, num_tokens, device=device)}")
