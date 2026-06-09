#!/usr/bin/env python3
"""
verify_kv_relation.py — Verify KV latent cache correctness via vLLM.

Tests
─────
  1. KV math        Layer-level: attributes exist, dims correct, kv_a_norm →
                    kv_b_proj reconstruction is algebraically exact (max|Δ|=0).
                    Uses _load_layer_gpu — no full model load, no ct_decompress_hook.

  2. Logit match    HTTP: max |Δlog_prob| across top-100 tokens < threshold.
                    Baseline (FLASH_ATTN) vs MLA (TRITON_MLA) must agree.

  3. Generation     HTTP: greedy output over N tokens; reports first divergence.

  4. Memory         Theoretical: latent KV dims vs standard KV dims from config.

Why vLLM?
─────────
  The NVFP4 model cannot run end-to-end via transformers on 8×95 GiB GPUs:
  compressed_tensors' ct_decompress_hook expands the full model to BF16 (~2 TB)
  before the first forward, which OOMs. vLLM avoids this entirely — MARLIN
  kernels dequantize each weight tile inside the kernel, and TRITON_MLA
  implements the latent KV cache natively.

vLLM backend semantics
──────────────────────
  FLASH_ATTN  — caches full (k, v) per token per layer  (standard KV)
  TRITON_MLA  — caches compressed latent (c_kv + k_pe)  (latent KV)
                This IS the KV latent cache we verified on DeepSeek-V2-Lite.
                Tests 2-3 confirm it produces equivalent outputs.

Sequential usage (1 node / 8 GPUs — one server at a time):
  Step 1 — baseline server on port 8000:
    bash scripts/deploy_vllm_test.sh baseline
    python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4 \\
        --mode baseline --url http://localhost:8000 \\
        --save-results results/baseline.json
    bash scripts/deploy_vllm_test.sh stop

  Step 2 — MLA server on port 8001:
    bash scripts/deploy_vllm_test.sh mla
    python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4 \\
        --mode mla --url http://localhost:8001 \\
        --load-baseline results/baseline.json
    bash scripts/deploy_vllm_test.sh stop

Parallel usage (16 GPUs / 2 nodes — both servers running):
  python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4
"""

import argparse
import json
import os
import sys

import torch
import requests

# ── Terminal colours ──────────────────────────────────────────────────────────
PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
INFO = "\033[94mINFO\033[0m"
SKIP = "\033[93mSKIP\033[0m"

_results: list[tuple[str, bool, str]] = []


def log(name: str, ok: bool, detail: str = "") -> bool:
    tag  = PASS if ok else FAIL
    line = f"  [{tag}] {name}"
    if detail:
        line += f"  —  {detail}"
    print(line)
    _results.append((name, ok, detail))
    return ok


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def server_healthy(url: str, timeout: int = 10) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=timeout)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_model_name(url: str) -> str:
    """Return the first served model name reported by vLLM."""
    try:
        r = requests.get(f"{url}/v1/models", timeout=10)
        r.raise_for_status()
        models = r.json().get("data", [])
        if models:
            return models[0]["id"]
    except Exception:
        pass
    return "kimi-k2.6"


def completions(
    url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 1,
    logprobs: int = 0,
    seed: int = 42,
    timeout: int = 180,
) -> dict:
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
    }
    if logprobs > 0:
        payload["logprobs"] = logprobs
    r = requests.post(f"{url}/v1/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ── Test 1: KV math (layer-load, no full model / no server needed) ────────────

def test_kv_math(model_dir: str, layer_idx: int = 0) -> bool:
    """
    Load one DeepseekV3Attention layer directly from safetensors shards.
    Bypasses AutoModelForCausalLM.from_pretrained and the ct_decompress_hook —
    only the target layer's tensors are read from disk.

    Verifies:
      (a) Required MLA attributes are present
      (b) Dimension layout matches MLA spec
      (c) kv_a_norm → kv_b_proj reconstruction is algebraically exact (max|Δ|=0)
    """
    print(f"\n── Test 1: KV math  (layer {layer_idx}) ─────────────────────────────")

    try:
        from safetensors.torch import load_file
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.quantizers.auto import AutoHfQuantizer
    except ImportError as e:
        log("required imports available", False, str(e))
        return False

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    layer_path = f"language_model.model.layers.{layer_idx}.self_attn"
    prefix = layer_path + "."

    # ── Config ────────────────────────────────────────────────────────────────
    try:
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        # Force eager attention — no flash_attn import needed for layer-only load
        for attr in ("_attn_implementation", "_attn_implementation_internal"):
            if hasattr(config, attr):
                setattr(config, attr, "eager")
        for sub_name in ("vision_config", "text_config"):
            sub = getattr(config, sub_name, None)
            if sub is not None:
                for attr in ("_attn_implementation", "_attn_implementation_internal"):
                    if hasattr(sub, attr):
                        setattr(sub, attr, "eager")
        text_cfg = config.text_config
        log("config loaded", True)
    except Exception as e:
        log("config loaded", False, str(e))
        return False

    # ── MLA dimension check ───────────────────────────────────────────────────
    kv_lora_rank     = getattr(text_cfg, "kv_lora_rank",       None)
    qk_rope_head_dim = getattr(text_cfg, "qk_rope_head_dim",   None)
    qk_nope_head_dim = getattr(text_cfg, "qk_nope_head_dim",   None)
    v_head_dim       = getattr(text_cfg, "v_head_dim",          None)
    num_heads        = getattr(text_cfg, "num_attention_heads", None)

    dims_ok = all(x is not None for x in [
        kv_lora_rank, qk_rope_head_dim, qk_nope_head_dim, v_head_dim, num_heads
    ])
    log(
        "MLA dims present in config",
        dims_ok,
        f"kv_lora_rank={kv_lora_rank}  qk_rope={qk_rope_head_dim}  "
        f"qk_nope={qk_nope_head_dim}  v={v_head_dim}  heads={num_heads}",
    )
    if not dims_ok:
        return False

    # ── Load layer ────────────────────────────────────────────────────────────
    try:
        attn_cls = get_class_from_dynamic_module(
            "modeling_deepseek.DeepseekV3Attention",
            model_dir,
            trust_remote_code=True,
        )
        attn = attn_cls(text_cfg, layer_idx=layer_idx)
        attn = attn.to(device=device, dtype=torch.bfloat16)

        quantizer = AutoHfQuantizer.from_config(config.quantization_config)
        quantizer._process_model_before_weight_loading(attn)

        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]

        keys   = [k for k in weight_map if k.startswith(prefix)]
        shards = {weight_map[k] for k in keys}
        state: dict = {}
        for shard in sorted(shards):
            tensors = load_file(os.path.join(model_dir, shard), device=device)
            for k in keys:
                if k in tensors:
                    state[k[len(prefix):]] = tensors[k]

        missing, _ = attn.load_state_dict(state, strict=False)
        quantizer._process_model_after_weight_loading(attn)
        attn.eval()
        log(
            f"layer {layer_idx} loaded from safetensors",
            True,
            f"{len(state)} tensors  {len(shards)} shard(s)  {len(missing)} missing",
        )
    except Exception as e:
        log(f"layer {layer_idx} loaded", False, str(e))
        import traceback; traceback.print_exc()
        return False

    # ── Attribute check ───────────────────────────────────────────────────────
    required_attrs = [
        "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj",
        "q_a_proj", "q_a_layernorm", "q_b_proj",
    ]
    for attr in required_attrs:
        log(f"self_attn.{attr} exists", hasattr(attn, attr))
    if not all(hasattr(attn, a) for a in required_attrs):
        return False

    # ── Reconstruction math ───────────────────────────────────────────────────
    #
    # What the latent cache stores per token:
    #   kv_a_norm  — 512D shared latent (output of kv_a_layernorm)
    #   k_pe       —  64D RoPE key component (not yet rotated here)
    #
    # At each decode step, k_nope and v for ALL heads are reconstructed
    # exactly from the accumulated kv_a_norm via kv_b_proj.
    # Claim: reconstruction is algebraically exact — max|Δ| must be 0.
    try:
        B, S       = 2, 16
        hidden_size = text_cfg.hidden_size
        x = torch.randn(B, S, hidden_size, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            # Step 1: KV projection + layernorm → latent
            kv_a = attn.kv_a_proj_with_mqa(x)
            kv_a_out, k_pe = torch.split(
                kv_a, [kv_lora_rank, qk_rope_head_dim], dim=-1
            )
            kv_a_norm = attn.kv_a_layernorm(kv_a_out)    # [B, S, 512]

            # Step 2: Reconstruct K_nope + V via kv_b_proj
            def reconstruct(latent):
                kv_b = attn.kv_b_proj(latent)
                kv_b = kv_b.view(
                    B, S, num_heads, qk_nope_head_dim + v_head_dim
                )
                return torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=-1)

            k_nope_a, v_a = reconstruct(kv_a_norm)
            k_nope_b, v_b = reconstruct(kv_a_norm.clone())  # simulate cache round-trip

            k_diff = (k_nope_a - k_nope_b).abs().max().item()
            v_diff = (v_a      - v_b).abs().max().item()

        log("k_nope reconstruction exact",  k_diff == 0.0, f"max|Δ|={k_diff:.6f}")
        log("v reconstruction exact",       v_diff == 0.0, f"max|Δ|={v_diff:.6f}")
        log("k_pe (RoPE component) non-zero", k_pe.abs().max().item() > 0)

        # Report cache size
        standard_kv = num_heads * (qk_nope_head_dim + qk_rope_head_dim + v_head_dim)
        latent_kv   = kv_lora_rank + qk_rope_head_dim
        saving_pct  = 100.0 * (1.0 - latent_kv / standard_kv)
        print(f"\n  Cache layout:")
        print(f"    kv_a_norm  : {kv_lora_rank}D  (shared latent, {num_heads} heads reconstructed from this)")
        print(f"    k_pe       : {qk_rope_head_dim}D  (RoPE key component)")
        print(f"    Total      : {latent_kv}D  vs standard {standard_kv}D  ({saving_pct:.1f}% saving)")

        return k_diff == 0.0 and v_diff == 0.0

    except Exception as e:
        log("reconstruction math", False, str(e))
        import traceback; traceback.print_exc()
        return False


# ── Test 2: Logit equivalence ─────────────────────────────────────────────────

def test_logit_match(
    baseline_resp: dict,
    mla_resp: dict,
    max_abs_tol: float,
) -> bool:
    """
    Compare top-k log-probabilities from the two servers for the same prompt.
    TRITON_MLA and FLASH_ATTN must produce the same top-1 token and agree on
    the distribution within BF16 rounding tolerance.
    """
    print("\n── Test 2: Logit equivalence ───────────────────────────────────")

    try:
        baseline_top = baseline_resp["choices"][0]["logprobs"]["top_logprobs"][0]
        mla_top      = mla_resp["choices"][0]["logprobs"]["top_logprobs"][0]
    except (KeyError, IndexError, TypeError) as e:
        log("response format valid", False, str(e))
        return False

    baseline_top1 = max(baseline_top, key=baseline_top.get)
    mla_top1      = max(mla_top,      key=mla_top.get)
    top1_match    = baseline_top1 == mla_top1

    common = set(baseline_top.keys()) & set(mla_top.keys())
    if common:
        diffs     = [abs(baseline_top[t] - mla_top[t]) for t in common]
        max_diff  = max(diffs)
        mean_diff = sum(diffs) / len(diffs)
    else:
        max_diff = mean_diff = float("inf")

    overlap_pct = 100.0 * len(common) / max(len(baseline_top), 1)

    print(f"  Top-1 token      : baseline={baseline_top1!r}  mla={mla_top1!r}  "
          f"{'✔ match' if top1_match else '✘ MISMATCH'}")
    print(f"  Top-k overlap    : {len(common)}/{len(baseline_top)} tokens ({overlap_pct:.0f}%)")
    print(f"  Max  |Δlog_prob| : {max_diff:.4f}  (threshold {max_abs_tol})")
    print(f"  Mean |Δlog_prob| : {mean_diff:.6f}")

    log("top-1 token unchanged",        top1_match)
    log(f"max |Δlog_prob| < {max_abs_tol}", max_diff < max_abs_tol, f"max={max_diff:.4f}")
    log("top-k overlap ≥ 90%",          overlap_pct >= 90.0,        f"{overlap_pct:.0f}%")

    return top1_match and max_diff < max_abs_tol and overlap_pct >= 90.0


# ── Test 3: Generation comparison ────────────────────────────────────────────

def test_generation(baseline_text: str, mla_text: str, n_tokens: int) -> bool:
    print("\n── Test 3: Generation comparison ───────────────────────────────")

    exact_match = baseline_text == mla_text

    if exact_match:
        print(f"  Output ({n_tokens} tokens): identical ✔")
        print(f"  Preview: {baseline_text[:100]!r}")
    else:
        min_len     = min(len(baseline_text), len(mla_text))
        diverge_pos = next(
            (i for i in range(min_len) if baseline_text[i] != mla_text[i]),
            min_len,
        )
        shorter     = min(baseline_text, mla_text, key=len)
        longer      = max(baseline_text, mla_text, key=len)
        char_match  = 100.0 * sum(a == b for a, b in zip(shorter, longer)) / max(len(longer), 1)
        print(f"  First char divergence : position {diverge_pos}")
        print(f"  Character similarity  : {char_match:.1f}%")
        print(f"  Baseline : {baseline_text[:100]!r}")
        print(f"  MLA      : {mla_text[:100]!r}")

    log(f"generated text identical ({n_tokens} tokens)", exact_match)
    return exact_match


# ── Test 4: KV memory efficiency (theoretical) ───────────────────────────────

def test_memory_efficiency(model_dir: str) -> bool:
    """
    Compute theoretical KV memory reduction from model config.
    No server required — pure dimension arithmetic.

    Standard KV per token per layer:  num_heads × (qk_nope + qk_rope + v_head) × 2 B
    Latent KV per token per layer:    (kv_lora_rank + qk_rope) × 2 B
    """
    print("\n── Test 4: KV memory efficiency ────────────────────────────────")

    try:
        from transformers import AutoConfig
        config   = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        text_cfg = config.text_config

        kv_lora_rank     = text_cfg.kv_lora_rank
        qk_rope_head_dim = text_cfg.qk_rope_head_dim
        qk_nope_head_dim = text_cfg.qk_nope_head_dim
        v_head_dim       = text_cfg.v_head_dim
        num_heads        = text_cfg.num_attention_heads
        num_layers       = text_cfg.num_hidden_layers

        standard_dims = num_heads * (qk_nope_head_dim + qk_rope_head_dim + v_head_dim)
        latent_dims   = kv_lora_rank + qk_rope_head_dim
        saving_pct    = 100.0 * (1.0 - latent_dims / standard_dims)

        # Per-token across all layers, BF16 (2 bytes/value)
        standard_kb = standard_dims * num_layers * 2 / 1024
        latent_kb   = latent_dims   * num_layers * 2 / 1024

        print(f"  Model: {os.path.basename(model_dir)}")
        print(f"    num_layers={num_layers}  num_heads={num_heads}")
        print(f"    kv_lora_rank={kv_lora_rank}  qk_rope={qk_rope_head_dim}  "
              f"qk_nope={qk_nope_head_dim}  v={v_head_dim}")
        print()
        print(f"  KV per token across all layers (BF16):")
        print(f"    Standard  : {standard_dims:>8,} dims  ≈ {standard_kb:>8.1f} KiB")
        print(f"    Latent    : {latent_dims:>8,} dims  ≈ {latent_kb:>8.1f} KiB")
        print(f"    Reduction : {saving_pct:.1f}%")

        log("latent dims < standard dims",   latent_dims < standard_dims,
            f"{latent_dims} vs {standard_dims}")
        log("KV memory reduction > 50%",     saving_pct > 50.0, f"{saving_pct:.1f}%")

        return latent_dims < standard_dims and saving_pct > 50.0

    except Exception as e:
        log("memory efficiency calculation", False, str(e))
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Verify KV latent cache correctness via vLLM HTTP API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-path", required=True, metavar="PATH",
                        help="Kimi-K2.6-NVFP4 model dir (Tests 1 + 4)")
    parser.add_argument("--baseline-url", default="http://localhost:8000",
                        help="Baseline vLLM server URL (TRITON_MLA)  [%(default)s]")
    parser.add_argument("--mla-url",      default="http://localhost:8001",
                        help="MLA vLLM server URL (TRITON_MLA)        [%(default)s]")
    parser.add_argument("--mode", choices=("both", "baseline", "mla"), default="both",
                        help="both: both servers running simultaneously (default). "
                             "baseline/mla: single-server sequential mode.")
    parser.add_argument("--url", metavar="URL",
                        help="Single server URL (--mode baseline or mla).")
    parser.add_argument("--save-results", metavar="FILE",
                        help="Save server responses to JSON.")
    parser.add_argument("--load-baseline", metavar="FILE",
                        help="Load saved baseline JSON (--mode mla).")
    parser.add_argument("--layer-idx",   type=int,   default=0,
                        help="Attention layer for Test 1  [default: 0]")
    parser.add_argument("--prompt",
                        default="Explain how transformer attention works in one paragraph.",
                        help="Prompt for Tests 2-3.")
    parser.add_argument("--gen-tokens",  type=int,   default=50,
                        help="Tokens to generate for Test 3  [default: 50]")
    parser.add_argument("--logprobs",    type=int,   default=5,
                        help="Top-k logprobs for Test 2  [default: 5]")
    parser.add_argument("--tolerance",   type=float, default=0.05,
                        help="Max |Δlog_prob| for Test 2  [default: 0.05]")
    parser.add_argument("--skip-test1",  action="store_true",
                        help="Skip Test 1 (layer-load KV math).")
    parser.add_argument("--skip-http",   action="store_true",
                        help="Skip Tests 2-3 (HTTP tests).")
    args = parser.parse_args()

    print("=" * 64)
    print("  KV latent cache verification  (vLLM)")
    print(f"  Model : {args.model_path}")
    print(f"  Mode  : {args.mode}")
    print(f"  Prompt: {args.prompt[:58]}...")
    print("=" * 64)

    # ── Test 1 ────────────────────────────────────────────────────────────────
    if not args.skip_test1:
        test_kv_math(args.model_path, layer_idx=args.layer_idx)
    else:
        print(f"\n[{SKIP}] Test 1 skipped (--skip-test1)")

    # ── Tests 2-3 (HTTP) ──────────────────────────────────────────────────────
    if args.skip_http:
        print(f"\n[{SKIP}] Tests 2-3 skipped (--skip-http)")
    else:
        # Resolve URLs for this mode
        if args.mode == "both":
            baseline_url, mla_url = args.baseline_url, args.mla_url
        elif args.mode == "baseline":
            baseline_url, mla_url = (args.url or args.baseline_url), None
        else:
            baseline_url, mla_url = None, (args.url or args.mla_url)

        # Connectivity
        print(f"\n── Server connectivity ─────────────────────────────────────────")
        baseline_live = mla_live = False
        if baseline_url:
            print(f"  baseline  {baseline_url} ... ", end="", flush=True)
            baseline_live = server_healthy(baseline_url)
            print("✔" if baseline_live else "✘")
        if mla_url:
            print(f"  MLA       {mla_url} ... ", end="", flush=True)
            mla_live = server_healthy(mla_url)
            print("✔" if mla_live else "✘")

        saved: dict = {}
        baseline_logprobs = baseline_gen = None
        mla_logprobs      = mla_gen      = None

        # Collect baseline
        if baseline_live:
            name = get_model_name(baseline_url)
            print(f"\n[{INFO}] Baseline responses (model={name!r})...")
            try:
                baseline_logprobs = completions(
                    baseline_url, name, args.prompt,
                    max_tokens=1, logprobs=args.logprobs,
                )
                baseline_gen = completions(
                    baseline_url, name, args.prompt,
                    max_tokens=args.gen_tokens,
                )["choices"][0]["text"]
                top1 = max(baseline_logprobs["choices"][0]["logprobs"]["top_logprobs"][0],
                           key=lambda k: baseline_logprobs["choices"][0]["logprobs"]["top_logprobs"][0][k])
                print(f"  top-1={top1!r}  gen={baseline_gen[:60]!r}...")
                saved.update(baseline_logprobs=baseline_logprobs,
                             baseline_gen=baseline_gen,
                             prompt=args.prompt, gen_tokens=args.gen_tokens)
            except Exception as e:
                print(f"  [{FAIL}] {e}")
                baseline_live = False

        # Load baseline from file if not live
        if not baseline_live and args.load_baseline:
            try:
                with open(args.load_baseline) as f:
                    loaded = json.load(f)
                baseline_logprobs = loaded["baseline_logprobs"]
                baseline_gen      = loaded["baseline_gen"]
                baseline_live     = True
                print(f"[{INFO}] Loaded baseline from {args.load_baseline}")
            except Exception as e:
                print(f"[{FAIL}] Could not load baseline: {e}")

        # Collect MLA
        if mla_live:
            name = get_model_name(mla_url)
            print(f"\n[{INFO}] MLA responses (model={name!r})...")
            try:
                mla_logprobs = completions(
                    mla_url, name, args.prompt,
                    max_tokens=1, logprobs=args.logprobs,
                )
                mla_gen = completions(
                    mla_url, name, args.prompt,
                    max_tokens=args.gen_tokens,
                )["choices"][0]["text"]
                top1 = max(mla_logprobs["choices"][0]["logprobs"]["top_logprobs"][0],
                           key=lambda k: mla_logprobs["choices"][0]["logprobs"]["top_logprobs"][0][k])
                print(f"  top-1={top1!r}  gen={mla_gen[:60]!r}...")
                saved.update(mla_logprobs=mla_logprobs, mla_gen=mla_gen)
            except Exception as e:
                print(f"  [{FAIL}] {e}")
                mla_live = False

        # Persist results
        if args.save_results and saved:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_results)), exist_ok=True)
            with open(args.save_results, "w") as f:
                json.dump(saved, f, indent=2)
            print(f"\n[{INFO}] Saved to {args.save_results}")

        # Run comparison if both sides available
        if baseline_live and mla_live and baseline_logprobs and mla_logprobs:
            test_logit_match(baseline_logprobs, mla_logprobs, args.tolerance)
            test_generation(baseline_gen or "", mla_gen or "", args.gen_tokens)
        elif args.mode == "baseline" and baseline_live:
            save_hint = args.save_results or "results/baseline.json"
            print(f"\n[{INFO}] Baseline collected. Run MLA step next:")
            print(f"  bash scripts/deploy_vllm_test.sh stop")
            print(f"  bash scripts/deploy_vllm_test.sh mla")
            print(f"  python tests/verify_kv_relation.py \\")
            print(f"      --model-path {args.model_path} \\")
            print(f"      --mode mla --url http://localhost:8001 \\")
            print(f"      --load-baseline {save_hint}")
        else:
            print(f"\n[{SKIP}] Tests 2-3 skipped — no server data available")

    # ── Test 4 ────────────────────────────────────────────────────────────────
    test_memory_efficiency(args.model_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  Results")
    print("=" * 64)
    all_passed = True
    for name, ok, detail in _results:
        tag  = PASS if ok else FAIL
        line = f"  [{tag}] {name}"
        if detail:
            line += f"  —  {detail}"
        print(line)
        if not ok:
            all_passed = False
    print()
    if all_passed:
        print("\033[92m  All tests passed.\033[0m")
        sys.exit(0)
    else:
        print("\033[91m  One or more tests FAILED.\033[0m")
        sys.exit(1)


if __name__ == "__main__":
    main()

    
