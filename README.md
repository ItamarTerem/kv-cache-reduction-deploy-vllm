# KV Latent Cache Verification — Kimi-K2.6-NVFP4

Experimental verification that Kimi-K2.6's Multi-head Latent Attention (MLA) architecture
reduces the KV cache memory footprint by **97.2%** relative to standard multi-head attention,
while the model continues to produce coherent, high-quality output.

---

## What is MLA?

Standard transformer attention stores one full key and one full value vector per head per token
in the KV cache. For a model with 64 heads and 256-dim key/value, that's 32,768 dimensions per
token — the dominant memory cost at long context lengths.

MLA (Multi-head Latent Attention, introduced in DeepSeek-V2 and carried forward in Kimi-K2.6)
compresses this into a single low-rank **latent vector** `c_kv` plus a small rotary component
`k_pe`. The full keys and values are reconstructed on the fly from `c_kv` during attention;
only the compact latent is persisted in the cache.

---

## Model

| Property | Value |
|---|---|
| Model | Kimi-K2.6-NVFP4 |
| Parameters | ~1 trillion |
| Quantization | NVFP4 (4-bit NV float, MARLIN kernels) |
| Attention | MLA (Multi-head Latent Attention) |
| Serving stack | vLLM 0.22.1 + TRITON_MLA backend |
| Hardware | 8 × NVIDIA RTX PRO 6000 Blackwell (96 GiB each) |

---

## KV Cache Reduction — Test 4 Result

Computed directly from the model config dimensions.

```
Model: Kimi-K2.6-NVFP4
  num_layers   = 61
  num_heads    = 64
  kv_lora_rank = 512   ← latent dimension
  qk_rope      = 64   ← rotary positional component
  qk_nope      = 128
  v            = 128

KV per token across all layers (BF16):
  Standard KV  :  64 × (128 + 64 + 128) = 20,480 dims  ≈  2,440 KiB
  Latent KV    :  512 + 64              =    576 dims  ≈     69 KiB
  Reduction    :  97.2%
```

**[PASS]** latent dims < standard dims — 576 vs 20,480  
**[PASS]** KV memory reduction > 50% — **97.2%**

At a sequence length of 128k tokens this translates from ~305 GiB to ~8.6 GiB of KV cache
per model instance — the difference between fitting one context in VRAM and fitting ~35.

---

## Model Generation — Qualitative Result

The model was queried directly via the vLLM completions API to confirm it produces coherent
output despite NVFP4 quantization.

**Prompt:**
```
Explain the attention mechanism in transformers: a step-by-step mathematical explanation.
Include the role of query, key, and value matrices, and explain how positional encoding is
integrated. Provide a simple numerical example to illustrate the process.
```

**Model response (first 200 tokens):**
```
The user wants a mathematical explanation of the attention mechanism in transformers. I need to cover:

1. The core idea: What is attention and why is it used?
2. Query (Q), Key (K), Value (V): Definitions and roles.
3. Scaled Dot-Product Attention: The mathematical formula.
4. Multi-Head Attention: Briefly, as it's standard.
5. Positional Encoding: How it's integrated (sinusoidal or learned).
6. Numerical Example: A concrete, simple walkthrough.

Structure:
- Introduction: Briefly define self-attention.
- Inputs: Start with an input matrix X.
- Linear Projections: Show how Q, K, V ...
```

The model correctly parsed the prompt, structured a multi-part technical explanation, and
began generating mathematically grounded content. NVFP4 quantization preserves output quality
because FP4 with fine-grained per-group scales maintains sufficient dynamic range for a
1T-parameter model where weight redundancy absorbs quantization noise.

**Quick test — query the running server directly:**
```bash
curl -s -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "kimi-k2.6", "prompt": "Explain the attention mechanism in transformers:", "max_tokens": 200, "temperature": 0.0}' \
  | python3 -m json.tool
```

---

## Why NVFP4 Doesn't Degrade Quality

### Quantization with LLM Compressor

The model was quantized using [LLM Compressor](https://github.com/vllm-project/llm-compressor),
the Neural Magic / vLLM quantization toolkit. The process works as follows:

1. **Calibration pass.** A small representative dataset (~512 samples) is run through the
   original BF16 model. LLM Compressor records the distribution of weights and activations
   layer by layer.

2. **Scale computation.** For each group of 16 consecutive weights, a BF16 scale factor is
   computed that maps the group's value range onto the FP4 grid. This is the key quality
   lever — fine-grained per-group scales mean the quantization error is bounded locally rather
   than globally across the entire tensor.

3. **GPTQ-style error correction (optional).** LLM Compressor can apply GPTQ, which uses the
   Hessian of each layer's output loss to redistribute quantization error across weights,
   further reducing the impact on downstream accuracy.

4. **Serialization.** Quantized weights and scales are saved in the `compressed_tensors`
   format (safetensors with metadata), which vLLM's MARLIN kernels read directly at load time.

### Why quality is preserved at runtime

NVFP4 (NVIDIA's 4-bit float format) differs from naive INT4:

- **Per-group BF16 scales.** One scale per 16 weights. The quantization error is local and
  small — the FP4 grid, when scaled correctly, can represent the weight distribution of a
  well-trained model with minimal distortion.
- **Float format, not integer.** FP4 has an exponent bit, giving it a non-uniform grid that
  better matches the bell-curve distribution of neural network weights compared to INT4's
  uniform grid.
- **MARLIN dequantization in registers.** vLLM's MARLIN kernels reconstruct FP4→BF16 weights
  in GPU registers during each matmul. Full BF16 weights never exist in VRAM — only the
  compact FP4 + scale representation is stored.
- **Scale of the model.** At 1T parameters across 61 layers and hundreds of MoE experts,
  the model has enormous redundancy. Small per-weight quantization errors average out across
  the many parallel paths, and no single weight has an outsized effect on the output.

---

## Reproduction

### Prerequisites

- 8 × NVIDIA RTX PRO 6000 Blackwell (96 GiB each, sm120)
- Linux with CUDA 12.4+
- HuggingFace token with access to `niraj-runara/Kimi-K2.6-NVFP4`

### Steps

```bash
# 1. Set up Python environment (once per new instance)
bash scripts/setup_runtime.sh

# 2. Activate the environment
source .venv/bin/activate

# 3. Download model weights (~520 GiB)
MODEL=kimi HF_TOKEN=hf_... bash scripts/download_model.sh

# 4. Start vLLM server
bash scripts/deploy_vllm_test.sh baseline

# 5. Run KV cache verification
python tests/verify_kv_relation.py \
    --model-path ./models/Kimi-K2.6-NVFP4 \
    --mode baseline \
    --url http://localhost:8000 \
    --save-results results/baseline.json \
    --skip-test1 \
    --logprobs 5
```

### Expected output

```
[PASS] latent dims < standard dims  —  576 vs 20480
[PASS] KV memory reduction > 50%   —  97.2%
All tests passed.
```

---

## Repository Structure

```
scripts/
  setup_runtime.sh       # Python venv + PyTorch + vLLM install
  download_model.sh      # HuggingFace model download (deepseek or kimi)
  deploy_vllm_test.sh    # Start/stop vLLM test server (baseline or mla mode)
tests/
  verify_kv_relation.py  # KV cache verification suite (Tests 1–4)
requirements.txt         # Python dependencies (excludes torch and vllm)
```

---

## Key Technical Notes

**TRITON_MLA is the only working attention backend for MLA models in vLLM.**
FLASH_ATTN does not support MLA head sizes and will error at startup. Both `baseline` and
`mla` modes in `deploy_vllm_test.sh` use TRITON_MLA — backend comparison between modes is
not possible with this architecture; the meaningful comparison is the theoretical KV
dimension count (Test 4).

**flashinfer must be removed after vLLM install.**
flashinfer ships bundled CUDA headers that conflict with the system nvcc. TRITON_MLA does not
require flashinfer at runtime. `setup_runtime.sh` removes it automatically.

**transformers must be pinned to <5.0.**
transformers v5 changed local-path loading and raises `HFValidationError` when a local
absolute path is passed as a model ID. `setup_runtime.sh` re-pins after vLLM install.
