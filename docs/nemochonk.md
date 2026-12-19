# NemoChonk-Nano-95B-A7B on the GPU (design, 2026-12-19; nothing built)

What was **read** (the GGUF's header and tensor directory, by `cancho-gpu gguf`; llama.cpp's model code `src/models/nemochonk.cpp` and the routines it calls, at commit `22089e2` of 2026-12-19, the first that has the model, PRs 35028 and 35052; ggml's decoders of the two expert formats) is marked **[read]**; what was run, **[measured]**, on one Apple M4 Max with 64 GB; arithmetic or judgment, **[reckoned]**; what nobody here knows yet, **[open]**. A claim that turns out false is corrected in place.

The file is `NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf` of `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, 44,222,280,096 bytes, downloaded on 2026-12-18 to `~/Models/nemochonk/` **[read]**. Mistral's own checkpoint (fp8 with MXFP4 experts, 63.3 GB) does not fit this machine and is not used; the repository's MXFP4 GGUF is 53.4 GB, under Metal's 55.7 GB working set (`docs/hf-survey.md`) with too little room for a context, and is not used either. The licence is Mistral's "5 Ecosystem Open-Weight" one: open weights, with a separate agreement asked of a model-as-a-service business and of organisations above $1B of revenue **[read: the model card]**. The line of work is `docs/qwen4.md`'s: a reference first, a design before each stage's code, each stage held to numbers with mutants.

## 1. What it is **[read]**

Forty layers over a stream of 3,072 values, carried as **three** residual streams. Every layer has a mixer; 32 of them have an MLP after it:

| | |
|---|---|
| the layers | 32 **GDP** (linear attention) and 8 **full attention** (3, 7, 12, 17, 22, 27, 32, 36). MLPs: 28 of experts (every attention layer and 20 GDP layers), 4 dense (0, 1, 38, 39), none in 8 GDP layers (2, 6, 11, 16, 21, 26, 31, 35). The card's "72 sublayers" are these 40 mixers and 32 MLPs |
| the streams | `h[3, 3072]`, the embedding row repeated three times. A block **reads** `x = rmsnorm(sum_s r[s] h[s]) * w` (three numbers `r` a block, `hc_*_read`) and **writes** `h = M h + u (x) y`, `M` a 3 x 3 matrix and `u` three numbers (`hc_*_mix`, `hc_*_write`). All are constants of the file: no product decides them, unlike Qwen4's hyper-connections. The head reads once more (`hc_head_read`, `output_norm`) |
| a GDP layer (gated delta **product**) | 24 heads; `q` 24 x 128, `k` **three** x 24 x 128, `v` three x 24 x 64 (`attn_q [3072, 3072]`, `attn_k [3072, 9216]`, `attn_v [3072, 4608]`); a four-tap causal convolution over the 16,896 channels, then `silu`; `q`, `k` normalised to length 1 (eps 1e-6). Three gates `beta = sigmoid(ssm_beta x)`, 72 a token; one decay a head `g = ssm_a softplus(ssm_alpha x + ssm_dt)`. A token is **three delta-rule updates** of the state `S[24, 128, 64]`, the decay applied on the first, `q` read after the third. The output times `silu(attn_gate x)`, **then** an RMS norm of each head of 64 times `ssm_norm`, then `attn_output [1536, 3072]` |
| a full-attention layer | 16 query heads of 256 over **one** key/value head of 256 (`attn_q [3072, 4096]`, `attn_k`, `attn_v [3072, 256]`), scale `1/16`, **no rotary**: llama.cpp's `build_mqa` applies none, and the file's `rope.freq_base` is read by nothing. No gate on the output |
| the indexer of an attention layer | a key a position `layernorm(indexer.attn_k x)` (128, with a bias); queries `indexer.attn_q_b layernorm(x)` (4 heads of 128); weights `indexer.proj x / sqrt(512)` (4); a position's score `sum over heads w_h relu(q_h . k)`. Up to 2,048 positions every one is attended (llama.cpp builds no mask); past that, the best **2,048 single positions** (`indexer.top_k`) |
| an expert MLP ("shortcut MoE") | the router and the experts read the streams **before the mixer**: `z = rmsnorm(sum_s r'[s] h[s]) * ffn_pre_exp_norm` (`hc_moe_read`). Router: `ffn_gate_inp [3072, 512]` f32 on `z`; scores `sigmoid`, plus `exp_probs_b` to choose; the **10 of 512** largest; their weights the unbiased sigmoids, divided by their sum, times 3.16 (`expert_weights_scale`). The experts work in a **latent** of 768: `t = ffn_latent_down z` (3,072 to 768); an expert is `down relu2(up t)`, `up [768, 4096]` and `down [4096, 768]`; the weighted sum, an RMS norm of 768 (`ffn_routed_norm`), `ffn_latent_up` (768 to 3,072). Plus one **shared** expert `down_shexp relu2(up_shexp x)` (3,072 to 4,096) on the block's ordinary read `x` after the mixer |
| `relu2` | `relu(16 tanh(v / 16))^2`: llama.cpp's `relu_clamp` is 16, set in its code for this model and not in the file. Whether Mistral's own code clamps is **[open]** |
| a dense MLP | `ffn_down relu2(ffn_up x)`, 3,072 to 12,288 |
| MTP, vision | a one-layer draft head (a separate 3.53 GB file) and a vision tower (1.83 GB): neither is in this plan |
| vocabulary | 262,144, a GPT-2-style BPE with llama.cpp's pre-split `tekken-num3`: the Tekken pattern, numbers in right-aligned groups of three digits. `<s>` 1 is added, `</s>` 2 ends; a Jinja chat template |

The file by part **[read: the tensor directory]**:

| part | format | GB |
|---|---|---|
| experts' `down`, 28 layers | **MXFP4**: 32 values a block, 16 bytes of E2M1 codes and one E8M0 byte | 23.96 |
| experts' `up`, 28 layers | **Q2_K**: 256 values a block, 2-bit codes, a 4-bit scale and a 4-bit minimum a 16, two f16 a block (2.625 bits a value) | 14.80 |
| every other matrix (394 tensors: GDP, attention, indexer, shared and dense MLPs, latent, embedding, head) | **Q8_0** | 5.26 |
| the routers (f32), the norms, the convolutions, the stream constants (f32 and BF16) | f32, BF16 | 0.19 |

## 2. Measured before the design

### 2.1 The two expert formats need no new arithmetic, and one new decoder **[measured, read]**

* **MXFP4 is NVFP4 with another scale.** A value is `e2m1(code) * 2^(e - 127)` **[read: ggml's `dequantize_row_mxfp4`; its table is twice E2M1 and its scale half of `2^(e-127)`, the same product]**. `dequant_fp4` of `docs/chx.md` already takes E2M1 codes and an **E4M3** byte a group of `G`, with `G` 32 allowed. An E8M0 scale `2^k` is exact in E4M3 for `k` in `[-9, 8]` (E4M3's subnormals reach `2^-9`). **Measured** on 1,800,000 blocks (three windows of 300,000 in each of layers 3 and 37): every scale is `2^-8` to `2^-3`. So the host rewrites each scale byte as E4M3 and the experts' `down` keeps its 4.25 bits a value. The file's byte holds element `j` in its low nibble and `j + 16` in its high one, where `dequant_fp4` reads two neighbours: the host reorders the nibbles, which moves no bit of a value. A scale outside `[2^-9, 2^8]` in the full file is a refusal (`nc-scale`); the full count is N1's.
* **Q2_K is not expressible.** A value is `d sc q - dmin m`, `q` in 0..3, `sc` and `m` the 4-bit halves of a byte a 16 **[read: `dequantize_row_q2_K`]**. Written in the existing `dequant_q4` form with f32 scale and offset a group it would be 6 bits a value, 33.8 GB for the `up` matrices alone, which does not fit. The language needs a form that keeps the file's 2.625 bits: `dequant_q2k q sm dd`, four codes a byte, a byte of scale and minimum a 16, two f16 a 256 (N2). The `d sc` product is an f16 times a number below 16: exact in f32, not in f16, as Q4_K's was (`docs/eurollm.md` section 12).

### 2.2 The reference: llama.cpp on the same file **[measured, 2026-12-18, 2026-12-19]**

llama.cpp at `22089e2`, built here with Metal, all layers on the GPU, flash attention:

* **"The capital of France is"**, raw, `<s>` added (6 ids), greedy: **" Paris. The capital of France is Paris. Paris is the capital of France. Paris is the capital of France. Paris"**, the 24 ids `13125 1046 1879 9056 1398 10188 1460 13125 1046 13125 1460 1327 9056 1398 10188 1046 13125 1460 1327 9056 1398 10188 1046 13125`.
* **Speed:** `llama-bench`: a prompt of 512 at 544 tokens a second, of 2,048 at 552; generation of 128 at **53.8 a second** (18.6 ms a token) with other programs using the CPUs. Through its server a chat answer of 523 tokens at 54.3 a second, and the 24 tokens above at 52.4.
* **Its tokenizer** on two texts (`ncref/c1.txt`, `ncref/c2.txt`: the prompt above with its newline; a line of accents, digits, a dash, Python with a tab and indentation, Japanese and an emoji), without `<s>`: 6 and 43 ids, kept with the run's scripts in the scratch directory and repeated in N6's test.
* **Memory:** 41.17 GiB of weights (`llama-bench`'s count); the server ran with 16,384 positions.

llama.cpp is not this reader's code, but it is one implementation, one day old, and its arithmetic is coarser than f32 (Q8_0 activations in its products). It is the reference by text and by logits; by layer it is `llama-eval-callback`, which prints each named tensor's first values and sum (`l_out-N` is a layer's three streams), coarse but by layer.

### 2.3 What cancho-gpu reads of the file today **[measured]**

`cancho-gpu gguf` reads the header and all 1,048 tensors; the two expert formats it names `other(39)` (MXFP4) and `other(10)` (Q2_K) with `bytes=unsupported`. `cancho-gpu tokenize` refuses the file: `error[tok-gguf-pre]: only the qwen35 and qwen2 pre-tokenizers have been checked against this splitter`, as it must.

## 3. What exists and what is missing **[read from `tests/chx/`, `docs/qwen4.md`, `docs/kolibri.md`, `docs/eurollm.md`]**

| piece | have | missing |
|---|---|---|
| Q8_0 products | `matvec_i8_rows`, `matmul_i8_pass` with `gs` 32 (EuroLLM) | nothing of the format; the shapes 3,072 to 9,216 and to 262,144 are new |
| MXFP4 experts | `dequant_fp4`, the grouped expert kernels of Qwen4 with `else skip` (`expert_gu_grp`, `expert_down_grp`) | `G` 32 in place of 16 and no row scale; the host's reorder and scale rewrite |
| Q2_K experts | | `dequant_q2k` in the language (parser, checker, interpreter, the three emitters, the emulators, a refusal fixture), and the products that use it |
| the router | `moe_rank`, `moe_pick` and Kolibri's sigmoid weights with a bias (`docs/kolibri.md` sections 9, 10) for 6 of 384 | 10 of 512, the scale 3.16; the router's weights are f32 (`matvec_rows`) |
| the latent and `relu2` | products of any shape | the clamp `16 tanh(v/16)` and the square: a small kernel; the routed norm is `rmsnorm_rows` at 768 |
| the GDP layer | `conv_step`, `qk_l2norm`, `gates`, `delta_step` and its batched forms (Qwen3.8, Qwen4) | three updates a token with the decay on the first and the read on the last (llama.cpp runs its delta kernel on three times the tokens, `q` and `g` padded; here one kernel can do the three in a pass over `S`); value heads of 64; the gate **before** the norm, where `gated_norm` gates after |
| full attention | Qwen4's 16 query heads of 256 over 2, with rotary and a gate | one key/value head; no rotary; no gate |
| the indexer | Kolibri's `index_score` and its choice of single keys (`docs/kolibri.md` sections 19, 23), and Qwen4's choice on the device (P6) | the layer norms with biases, the weights from `indexer.proj`, 2,048 of single positions |
| the streams | `rmsnorm_rows`, products | `sum_s r_s h_s`, and `M h + u (x) y` with constants: two small kernels over three rows |
| the tokenizer | `src/bpe.cho` with the qwen2 and qwen35 pre-splits, read from a GGUF | `tekken-num3`; checked against llama.cpp's ids |
| the head | `matvec_i8_rows` | 262,144 rows of Q8_0, 0.86 GB a token |
| the server, the sampler | `scripts/qwen4-serve`'s form behind the front, Qwen4's sampler | this model's template; MTP later |

## 4. Memory and time **[reckoned]**

* **On the device: about 44.5 GB.** Every weight stays in the file's form (44.2 GB) but the embedding, which the host reads a row at a time (0.86 GB, as Qwen4's n-gram table). A single expert tensor is 0.86 GB, far under the 41.7 GB `maxBufferLength`. Under Metal's 55.7 GB working set with 11 GB of room, which macOS and the other programs share.
* **The context.** The GDP states are 32 x 24 x 128 x 64 f32, 25 MB, and the convolution's 6.5 MB, whatever the length. An attention layer keeps a key and a value of 256 and an indexer key of 128 a position: 8 layers, f32, 20 KB a position, 0.33 GB at 16,384 positions and 2.7 GB at 131,072. This plan stops at 16,384.
* **A token reads about 5.35 GB:** every other weight but the embedding, 4.59 GB (the GDP layers' 2.1 GB the largest part, the head 0.86 GB), and ten experts in 28 layers, 0.76 GB. So "A7B" is mostly 8-bit dense weights, and the products over Q8_0 decide the speed more than the experts do. At 400 to 500 GB/s that is a floor of 11 to 13 ms a token; llama.cpp takes 18.6.
* **Speed is not predicted.** Qwen4's first step here took 29.6 ms against Ollama's then 68 to 83 tokens a second (`docs/qwen4.md` sections 12 and 16).

## 5. Stages, each a gate

* **N0. The reference.** llama.cpp at a pinned commit: the greedy ids of 2.2 and of two more prompts, one past 2,048 tokens so that the indexer chooses; its logits for a teacher-forced run (`--save-logits`); `llama-eval-callback`'s values of every layer's `l_out` and of a layer's named intermediates. Written down before N3 runs, with the bound a difference may have, as `docs/qwen4.md` section 8 learned to do.
* **N1. The host's weights.** In cancho, from the GGUF reader that exists: Q8_0 into `matvec_i8_rows`' form, MXFP4 reordered with its scales rewritten (2.1), Q2_K's codes and scales into N2's form. **Done when** each kind decodes to ggml's values to the bit on a tensor of each layer kind (the decoders written from ggml's C, with mutants: a nibble order, a scale off by one exponent, `m` and `sc` swapped), the full scale count of 2.1 is in, and a tensor whose length or scale disagrees is a refusal with a rule tag (`nc-scale`, `nc-tensor`).
* **N2. `dequant_q2k` in the language.** Its grammar line and table row in `docs/chx.md`, the checker's shapes, the interpreter, the Metal, CUDA and HIP text, the emulators, a refusal fixture (rule `shape`) and a kernel case; the decode equal to N1's on the emulators.
* **N3. The MLP half.** The router (10 of 512, sigmoid, the bias only to choose, 3.16), the latent, the grouped experts with `dequant_q2k` up and MXFP4 down, `relu2`, the routed norm, the shared expert; the dense MLP; from N0's streams before to after. Mutants: the bias in the weights, the clamp off, an eleventh expert, the shared expert on `z` and not `x`.
* **N4. The mixers.** A GDP layer (mutants: one update a token, the decay on every update, the norm before the gate) and an attention layer at up to 2,048 positions, with the streams' read and write (mutants: `M` transposed, the write without `u`).
* **N5. The 40 layers as one step.** Teacher-forced on N0's ids, then greedy: N0's 24 ids, or a first difference at a position whose two best logits are closer than N0's bound. The time a token beside llama.cpp's.
* **N6. The tokenizer and the template.** `tekken-num3` in `src/bpe.cho`, held to llama.cpp's ids on 2.2's two texts and a corpus; a refusal stays for every other pre-split.
* **N7. The indexer past 2,048, the passes, the server.** Kolibri's and Qwen4's choice with single keys; a prompt several tokens a pass (Qwen4's P4 and P8 forms); `scripts/nemochonk-serve` behind the front; designed when N5 runs.

Each stage's kernels carry schedules for the three targets and enter `tests/cases.txt`; nothing of this model runs on NVIDIA or AMD in this plan.

**Not in this plan:** images, MTP, contexts past 16,384, the million-token context, Mistral's fp8 checkpoint and the MXFP4 GGUF, more than one sequence in a pass.

## 6. What needs a yes before it happens

* **Nothing else is downloaded.** The file is on this machine; llama.cpp is built from source in a scratch directory and is not part of the repository.
* **The MTP file (3.53 GB)** and **the MXFP4 GGUF (53.4 GB)**, if a later stage wants a draft head or a second quantisation to compare: each a download to ask for.

## 7. What this does not claim

No kernel of this model has run here. Section 1 is a reading of llama.cpp's code, which is one day old and is the only implementation read; where Mistral's own code differs (the clamp, the absent rotary) this plan follows llama.cpp because its text is the reference. Q2_K's cost in quality against the MXFP4 or fp8 weights is not measured. Speed here is unknown.
