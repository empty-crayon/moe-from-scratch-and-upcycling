# Mixture-of-Experts (MoE) from Scratch + Sparse Upcycling + Continued Pretraining
The repository implements:

* A **from-scratch MoE decoder block** with **RoPE**, **grouped query attention (GQA)**, **Top-K routing**, and **Switch-Transformers style load-balancing loss** as per the Switch Transformer paper [here](https://arxiv.org/abs/2101.03961).
* **Sparse Upcycling**: 
  * Implemented as per the Sparse Upcycling paper [here](https://arxiv.org/abs/2212.05055).
  * Convert a dense Llama-style model into a Mixture-of-Experts by **packing dense FFNs into expert banks** and initializing a router
  * Validate that generation matches before training.
* A **continued pretraining loop** that trains the router and tracks both standard LM metrics and a custom **MoE specialization metric**.



## Implementation Details

* **Core model bits:**

  * `RopeAttention` (RoPE, GQA via KV-head replication)
  * `MoE` layer with **SwiGLU** feed-forward and **Top-K** gating (K configurable, default 1)
  * **Switch-Transformers load-balancing loss** to prevent expert collapse
  * `smolMoELM`: tiny Llama-like stack to keep things simple and observable

* **Upcycling flow:**

  1. Start from a HF dense checkpoint (`HuggingFaceTB/SmolLM-135M` in the demo)
  2. **Copy attention + layer norms** to MoE skeleton
  3. **Broadcast dense FFN into every expert** (Part 2) *or* slot **domain-specialized dense FFNs** into distinct experts (Part 4 demo extension)
  4. **Random-init the router**, verify generations, then **continue pretraining** to learn token-level routing



## Quickstart

1. Clone and open the notebook from the **repo root**:

```bash
git clone <your-repo-url> moe-from-scratch
cd moe-from-scratch
```

2. Install dependencies as per `pyproject.toml`:

```bash
pip install -e .
```

3. Run `notebooks/01_end_to_end_demo.ipynb`.
   The notebook walks through:

   * Sanity generation with random weights (gibberish)
   * **Load provided weights**, confirm **sensible generation** + **LB loss ≈ 1.0** as per the random init of router
   * **Upcycle** a dense model → MoE and confirm **identical generation**
   * **Continue pretraining** to train the router and observe specialization metrics


## References

- **Sparse Upcycling:** *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints* (2022). https://arxiv.org/abs/2212.05055

- **Switch Transformers / Load-Balancing Loss:** *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* (2021/2022). https://arxiv.org/abs/2101.03961

- **BTX (Branch-Train-MiX):** *Mixing Expert LLMs into a Mixture-of-Experts LLM* (2024). https://arxiv.org/abs/2403.07816

- **BAM (Parameter Upcycling):** *BAM! Just Like That: Simple and Efficient Parameter Upcycling for Mixture of Experts* (2024). https://arxiv.org/abs/2408.08274

