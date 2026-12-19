# NemoChonk-Nano-95B-A7B on the GPU (design, 2026-12-19; N0 to N3 built, sections 8 to 11)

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

* **MXFP4 is NVFP4 with another scale.** A value is `e2m1(code) * 2^(e - 127)` **[read: ggml's `dequantize_row_mxfp4`; its table is twice E2M1 and its scale half of `2^(e-127)`, the same product]**. `dequant_fp4` of `docs/chx.md` already takes E2M1 codes and an **E4M3** byte a group of `G`, with `G` 32 allowed. An E8M0 scale `2^k` is exact in E4M3 for `k` in `[-9, 8]` (E4M3's subnormals reach `2^-9`). **Measured** on 1,800,000 blocks (three windows of 300,000 in each of layers 3 and 37): every scale is `2^-8` to `2^-3`. So the host rewrites each scale byte as E4M3 and the experts' `down` keeps its 4.25 bits a value. The file's byte holds element `j` in its low nibble and `j + 16` in its high one, where `dequant_fp4` reads two neighbours: the host reorders the nibbles, which moves no bit of a value. A scale outside `[2^-9, 2^8]` in the full file is a refusal (`nc-scale`); the full count is N1's. **[Corrected by N1's full count, section 9: of the file's 1,409,286,144 scales, all but 901,282 are `2^-8` to `2^-6` as sampled, but they run from `2^-37` to `2^-2`, and 2,788 lie outside `[2^-9, 2^8]`, all below it. So the form gains a scale a row: 1,901 of the 11,010,048 rows take a power of two into it and are then exact, and 768 blocks, each more than `2^17` below the largest of its row, are written as zeros. There is no refusal.]**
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

* **N0. The reference.** llama.cpp at a pinned commit: the greedy ids of 2.2 and of two more prompts, one past 2,048 tokens so that the indexer chooses; its logits for a teacher-forced run (`--save-logits`); `llama-eval-callback`'s values of every layer's `l_out` and of a layer's named intermediates. Written down before N3 runs, with the bound a difference may have, as `docs/qwen4.md` section 8 learned to do. **[Done, section 8, and corrected by it: llama.cpp's GPU and CPU differ by up to 1.4 % a layer and choose different experts in 26 of 168 rows, so it holds the text and the first choices; a stage is held to this repository's exact reference.]**
* **N1. The host's weights.** In cancho, from the GGUF reader that exists: Q8_0 into `matvec_i8_rows`' form, MXFP4 reordered with its scales rewritten (2.1), Q2_K's codes and scales into N2's form. **Done when** each kind decodes to ggml's values to the bit on a tensor of each layer kind (the decoders written from ggml's C, with mutants: a nibble order, a scale off by one exponent, `m` and `sc` swapped), the full scale count of 2.1 is in, and a tensor whose length or scale disagrees is a refusal with a rule tag (`nc-scale`, `nc-tensor`). **[Done, section 9; corrected there: no scale is refused, the full count found scales E4M3 does not hold, and a row scale holds them.]**
* **N2. `dequant_q2k` in the language.** Its grammar line and table row in `docs/chx.md`, the checker's shapes, the interpreter, the Metal, CUDA and HIP text, the emulators, a refusal fixture (rule `shape`) and a kernel case; the decode equal to N1's on the emulators. **[Designed, section 10.]**
* **N3. The MLP half.** The router (10 of 512, sigmoid, the bias only to choose, 3.16), the latent, the grouped experts with `dequant_q2k` up and MXFP4 down, `relu2`, the routed norm, the shared expert; the dense MLP; from N0's streams before to after. Mutants: the bias in the weights, the clamp off, an eleventh expert, the shared expert on `z` and not `x`. **[Designed, section 11.]**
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

## 8. N0: the reference, and how coarse it is **[measured, 2026-12-19, M4 Max]**

llama.cpp at `22089e2`, with one change in the scratch copy, not here: its tensor printer (`common/debug.cpp`) prints every value as `%.9g` when `DBG_N` is set, where it printed three of a row as `%12.4f`. `llama-debug` on **"The capital of France is"** (`<s>` and five ids: `1 2599 9056 1398 10188 1460`), once with every layer on the GPU and once on the CPU, printing every value of `attn_norm`, `attn_output`, `new_state`, the router's `ffn_moe_probs`, `ffn_moe_topk`, `ffn_moe_weights_scaled`, `ffn_moe_out` and `l_out` of each layer, `result_norm` and the logits (17.8 million numbers a run; its first graph is a warm-up of two tokens, and the second, the prompt's six, is the one read).

* **Both answer id 13125 (" Paris"),** the GPU with logit 17.461 over 15.462 (id 2142), the CPU with 17.356 over 15.419: the first choice is two logits clear.
* **The GPU and the CPU differ by 0.2 to 1.4 % of a layer's largest value:** `l_out` of layer 0 by 0.026 on a largest 11.0, of layer 20 by 1.0 on 132, of layer 39 by 4.7 on 639; the logits by up to 0.59 on a largest 17.5 (3.4 %). Each multiplies with its own rounding: the CPU's products round the activations to Q8_0 first; the GPU's do not.
* **They choose different experts.** Of the 168 rows of 6 tokens in 28 layers, **26 choose a different set of ten** between the two. Ten of 512 by sigmoid leaves near ties, and a difference of 1 % moves them.

So llama.cpp is a reference **by text and first choices**, not by layer: a layer here cannot be held to its numbers closer than its two back ends agree with each other, and a different expert there is not an error here. **This corrects section 5's N0 and N3 to N5:** a stage is held to an exact reference of this repository's (the interpreter on the CPU and awk's arithmetic over the same file's bytes, as Qwen4's stages were after Q0), and llama.cpp holds the whole: the greedy ids, and the logits teacher-forced within a bound of twice what its own two back ends differ by (1.2 on this prompt), with the first choice the same wherever its two best are further apart than that bound. The dumps and the script that makes them stay in the scratch directory; the numbers above are what the stages use.

## 9. N1: the host's weights (design, 2026-12-19, written before the code)

**`tests/nemochonk_gpu.cho`** (built by `scripts/build-nemochonk.sh`), a host as `tests/llama_gpu.cho` is: it reads the GGUF's header with `src/gguf.cho` and its tensors a chunk at a time, and writes each tensor in the form a kernel reads. Three commands:

    nemochonk_gpu sizes   <gguf>
    nemochonk_gpu scales  <gguf>
    nemochonk_gpu tensor  <gguf> <name> <base>
    nemochonk_gpu weights <gguf> <dir>

* **`sizes`** prints the model file's definitions on one line (`NL D NH HD NKV GH GK GV IH IK ITOP NE NK LAT FE FF NS V EPS`) and the layers' kinds as a word of 40 letters, each `g` (GDP, no MLP), `f` (GDP and a dense MLP), `e` (GDP and experts) or `a` (attention and experts), read from which tensors a layer has; then `ends <eos> <bos>`.
* **`scales`** counts every MXFP4 scale of the file: a line `2^k n` for each exponent present, then the rows that take a power of two into their row scale and those with a block written as zeros (below).
* **`tensor`** writes one tensor in its form: the test's way in, and a way to look at one.
* **`weights`** writes them all, under the names of the table below.

The forms, each exact: a weight is the file's to the bit in f32.

| the file's type | the form | a weight |
|---|---|---|
| Q8_0 (32 values: an f16 `d`, 32 signed bytes) | `NAME.q` a signed byte a value, `NAME.s` an f32 a 32 (`d`) | `q s`, `dequant_i8 ... 32` with the row scales `ones_<rows>.f32` |
| MXFP4 (32 values: a byte `e`, 16 bytes of E2M1, value `j` the low nibble of byte `j`, `j + 16` the high one) | `NAME.q4` two codes a byte, the low nibble first, in the matrix's order; `NAME.s` an E4M3 byte a 32, `2^(e - 127 - c)`; `NAME.g` an f32 a row, `2^c` | `e2m1(code) e4m3(s) g`, `dequant_fp4 ... 32` |
| Q2_K (256 values: 16 bytes of `sc` low and `m` high nibbles a 16, 64 bytes of codes, f16 `d`, `dmin`; value `128 h + 32 j + l` is bits `2j` of byte `32 h + l`) | `NAME.q2` four codes a byte, the lowest bits first, in the matrix's order; `NAME.sm` the file's byte a 16; `NAME.dd` two f32 a 256 (`d`, `dmin`) | `d sc q - dmin m` (N2's `dequant_q2k`) |
| F32, BF16 | `NAME.f32` | the value (BF16 is the high half of an f32) |

A scale `2^(e - 127)` outside `[2^-9, 2^8]` is not an E4M3, and this section first made it a refusal, `nc-scale`, on section 2.1's word that the file has none. **[Corrected by `weights` on the file, which refused at block 3,550,391 of layer 3's `ffn_down_exps` (a scale of `2^-37`), and by `scales`, which counts them: 2,788 of 1,409,286,144 scales are outside, all below `2^-9`, the least `2^-37`.]** So each row has a scale `2^c`, `g`, which the kernel's `dequant_fp4` already multiplies by (it is the row scale the NVFP4 experts carry): `c` is 0 where the row's scales are all in range, else the power that brings its least and its largest into `[-9, 8]`, which is exact while they are no more than `2^17` apart. A block more than `2^17` below its row's largest is written as zeros, the one place a weight here is not the file's: each value it held is under `2^-15` of its row's largest scale. A block whose codes are all zero (`+0` and `-0`) is exact under any scale and is left out of both. On the file: **1,901 rows** of 11,010,048 take `c`, and **768 blocks** in 768 rows are written as zeros (the count has 768 scales of `2^-29` to `2^-37`, and none from `2^-28` to `2^-19`).
**Names**, `i` the layer: `h<i>.{ar,aw,am,fr,fw,fm,mr}.f32` the streams' constants (`hc_attn_read` ...); `n<i>.{attn,ffn,pre,routed}.f32` the norms; a GDP layer's `g<i>.{q,k,v,gate,out,alpha,beta}` (Q8_0) and `g<i>.{conv,a,dt,norm}.f32`; an attention layer's `a<i>.{q,k,v,o,ik,iq}` (Q8_0), `a<i>.{proj,qn,qb,kn,kb}.f32`; an MLP's `m<i>.{up,down}` (dense), or `m<i>.{lat_down,lat_up,sh_up,sh_down}` (Q8_0), `m<i>.{router,bias}.f32`, `x<i>.up` (Q2_K) and `x<i>.down` (MXFP4) for the experts, each expert's rows after the one before; once, `head` (Q8_0), `fnorm.f32`, `hc_head.f32` and `ones_<n>.f32`. The embedding stays in the file: a token's row is read by the host when it is needed (N5).

**Refusals:** `nc-read`, `nc-write`, `nc-meta` (a size missing or not one these kernels take: `ssm.state_size` 128, `hyper_connection.count` 3, `expert_gating_func` sigmoid, `router_bias_space` score), `nc-kind` (a tensor of a type with no form here, or not the type its role takes), `nc-tensor` (a tensor missing, or of the wrong shape), and the GGUF reader's own; `nc-usage` (status 2). `src/gguf.cho` learns the two types' block sizes (MXFP4 32 values in 17 bytes, Q2_K 256 in 84), so that its count of a tensor's bytes and its check of whole blocks cover them, and `cancho-gpu gguf` names them.

**Held to** (`tests/nemochonk_host.sh`, in the gate): a toy GGUF written byte by byte in awk, four layers 32 wide of the four kinds (`faeg`: GDP and a dense MLP, attention and experts, GDP and experts, GDP alone), a GDP state of 128, 2 experts of 128 in a latent of 256, every tensor of a layer of each kind with its type. Every value each form gives, against awk's decode of the file's bytes written from ggml's C (`dequantize_row_q8_0`, `_mxfp4`, `_q2_K`), compared exactly: by `tensor` one of each of the five types, and by `weights` all 99 tensors in their 154 files, and no other file. The MXFP4 tensors have rows planted to hit each case of the row scale: a block of `2^-11` (`c = -2`), of `2^9` (`c = 1`), of `2^13` with the rest flushed, one block exactly `2^18` below its row's largest (flushed) and one of `2^-37` (flushed), and an all-zero block of `2^-37` (neither); the row scales and the flushed codes are checked by name, and `scales`' count of the toy exactly. `sizes`' line, and twelve refusals with their tags and status. **Mutants**, each built and run against the test, each failing it: Q2_K's code shift `j` for `2j`; MXFP4's high nibble read as the low one; the flush at `2^18` for `2^17`; no row shift; the zero-block test that counts a sign bit; E4M3's exponent off by one. (`sc` and `m` are not swapped or split by the host, which writes the file's byte: that mutant is N2's.)

**On the real file, measured** (2026-12-19, M4 Max, the scratch build): `scales` reads the 1.41 billion scales in 4.7 s. `weights` writes the 1,565 files of the table, 44,356,576,700 bytes (the file's 44,222,280,096 less its embedding, with an f32 where the file has an f16: Q8_0's scale and Q2_K's `d` and `dmin`; and an f32 an MXFP4 row), in 67.7 s with 87 MB resident; nothing refused.

## 10. N2: `dequant_q2k` in the language (design, 2026-12-19, written before the code)

**The form.** `dequant_q2k q sm dd 16`, three tiles and a group, as the other dequantisations are spelled:

| operand | type and shape (`[n, k]` weights) | what it is (N1's files `.q2`, `.sm`, `.dd`) |
|---|---|---|
| `q` | `i8[n, k / 4]` | four 2-bit codes a byte, value `c` in bits `2 (c % 4)`, the matrix's order |
| `sm` | `i8[n, k / 16]` | the file's byte a 16: the scale `sc` in the low nibble, the minimum `m` in the high one |
| `dd` | `f32[n, k / 128]` | two f32 a 256: `d` then `dmin`, the file's f16 |
| the group | `16` | the only one: Q2_K's sixteens and 256s are the format's, and another number is a refusal (`shape`) |

A weight is `(d * sc) * q - dmin * m` in f32, in that order, which is ggml's `dequantize_row_q2_K` (`dl * q - ml`, `dl = d * sc`, `ml = dmin * m`). Every product is exact in f32 (`d` has 11 significant bits, `sc` 4, `q` 2: 17 of 24), so only the subtraction rounds, once, as ggml's does; a compiler that fuses a product into the subtraction rounds the same, its product being exact. **So the form is ggml's to the bit** on any back end, and the interpreter and the GPU agree exactly, not within a bound. `k` is a multiple of 256 (the checker refuses another, `shape`); NemoChonk's experts' `up` is 768 wide.

**Where it goes**, as `dequant_q4` went at Kolibri's K1 (`fc755b7`): the parser's `atom`, an expression kind (35) and an op kind (19) in `src/kinds.cho`; the checker's types (`q` and `sm` i8, `dd` f32) and shapes; `src/elab.cho`'s lowering; the interpreter (`src/interp.cho`); and `src/lower.cho`'s two paths, the lazy expression a product reads element by element and the owned tile a `store` writes. The text is the same for Metal, CUDA and HIP (unsigned shifts and masks and f32 arithmetic, no table), so the emitters' dialects need nothing. **Not in N2:** a product's own split-reduction record (`matmul.cho`'s `dq_*`), which Q4 and the byte forms have: a product reads the lazy expression, the plain form, and N3 measures whether the experts need more.

**Held to:**
* `tests/q2k.sh` (in the gate), as `tests/q4.sh`: bytes that do not repeat, `dd` powers of two and their sums, and every value of `dq_q2k.chx` on the Metal GPU and on the CUDA target, and `matvec_q2k_rows.chx`'s product with a row of small whole numbers, against awk's arithmetic, exactly; and mutants: the codes' shift by `c % 4` and not `2 (c % 4)`, `sc` and `m` swapped, `dmin` read from `d`'s place, every tile's codes from the first. **[Corrected: `cancho-gpu run` is the interpreter on the CPU, whatever the `--target`, so `tests/q2k.sh` holds the interpreter to awk, and the GPU and the emitted text are held to the interpreter: below.]**
* A refusal fixture, `tests/reject/type-q2k.chx` (rule `type`: f16 `dd`), and one of shape (a group of 32).
* Cases in `tests/cases.txt`, with their goldens: the expert's `up` (4,096 x 768) and small ones `--run`; the CUDA and HIP emulators run every case of that file.
* **On the real file, by hand:** one expert's `up` of layer 3, N1's files run through `dq_q2k.chx` on the GPU, against awk's decode of the file's own bytes (`tests/nemochonk_host.sh`'s), every value.

**Measured** (2026-12-19, M4 Max). The chain is: the interpreter equals awk's arithmetic; the GPU and the emitted CUDA and HIP equal the interpreter.
* **The interpreter against awk** (`tests/q2k.sh`, in the gate): `dq_q2k`'s 4,096 values in two tilings, and `matvec_q2k_rows`' 8 sums, exactly; the mutant reading every tile's codes from the first is killed.
* **The Metal GPU against the interpreter** (`build/cancho-gpu-metal-device run ... --in`, by hand; the device runner takes `--in` though its usage line does not say so): on `tests/q2k.sh`'s inputs, `dq_q2k` in both tilings and `matvec_q2k_rows` differ by **0.0**. On the interpreter's made-up inputs (`scripts/metal-kernels.sh`'s three new cases, the expert's shape), `dq_q2k` differs by 9.5e-7 of its peak: those inputs give `dd` 24 significant bits, not an f16's 11, so `d sc q` is not exact and a fused product rounds otherwise. The exactness above holds for the f16 values the file has, and only for them; the matvecs differ by 2.6e-6 of their peaks at most, their sums' order.
* **One real expert** (expert 0 of `blk.3.ffn_up_exps`, 4,096 x 768, N1's files): on the GPU, against the interpreter, **0.0**; the interpreter's 3,145,728 values, each rounded to f32, against awk's decode of the file's own bytes rounded to f32, **all equal** (awk computes in f64; the interpreter's subtraction rounds in f32, as ggml's does). The interpreter was run in four slices of 1,024 rows: `cancho-gpu run` prints at most 34,131,968 bytes and cuts the rest without a word (a defect of `run` noted here, not mended in N2).
* **The emitted CUDA and HIP** against the interpreter (`tests/cuda-emu.sh`, `tests/hip-emu.sh`, in the gate): the 5 cases pass on both. The two kernels carry an `amd-cdna3` schedule, as the byte forms' do, so that the HIP is emitted and run.
* **Mutants of the compiler**, by hand, each failing its test: in the emitted text, the codes' shift by `c % 4`, `sc` and `m` swapped, and `dmin` read from `d`'s place each fail all 5 cases on the CUDA emulator; in the interpreter, the same three each fail all 3 checks of `tests/q2k.sh`.

## 11. N3: the MLP half (design, 2026-12-19, written before the code)

**What it computes** **[read: llama.cpp `src/models/nemochonk.cpp` `build_trunk` and `build_moe`, `src/llama-graph.cpp` `build_moe_ffn` and `build_relu_clamp`, at `22089e2`]**. Of a layer `i` with an MLP (kinds `f`, `e`, `a`), one token, `hb` the three streams before the layer's mixer and `hm` after its write:

* `x = read(hm, h<i>.fr, n<i>.ffn)` and, for `e` and `a`, `z = read(hb, h<i>.mr, n<i>.pre)`, where `read(h, r, w) = rmsnorm(r0 h0 + r1 h1 + r2 h2) * w` (eps `1e-5`). The routed half reads the streams **before** the mixer.
* **Dense** (`f`): `y = down(relu2(up(x)))`, `up` 12,288 by 3,072 and `down` back, Q8_0.
* **Experts** (`e`, `a`): `p = sigmoid(router z)` (F32, 512 by 3,072); the 10 chosen by `p + bias` (the bias only chooses: `router_bias_space` is `score`), largest first and of equal ones the smaller index; their weights `p_j / max(sum, 6.103515625e-5) * 3.16` (`expert_weights_norm`, `expert_weights_scale`, both checked by `sizes`). `l = lat_down z` (768 by 3,072, Q8_0); each chosen expert `e_j = down_j(relu2(up_j l))`, `up` Q2_K 4,096 by 768 and `down` MXFP4 768 by 4,096; `r = rmsnorm(sum_j w_j e_j) * n<i>.routed` (768); `y = sh_down(relu2(sh_up x)) + lat_up r`, the shared expert Q8_0 4,096 by 3,072 and back, `lat_up` 3,072 by 768.
* `relu2(v) = relu(16 tanh(v / 16))^2`.
* **The write:** `h'_s = sum_t M[s][t] hm_t + u_s y`, `M` = `h<i>.fm` (BF16 3 by 3 as N1 wrote it in f32, row `s` the stored row), `u` = `h<i>.fw`.

**Where it goes.** `models/nemochonk_mlp.model`, one token, the shape of `models/qwen4_mlp.model`, reading N1's files of layer `L` from `W` directly (`h$L.fr.f32`, `x$L.up.q2`, ...) and the two inputs `hb.f32`, `hm.f32` from `IN`; `MOE=0` takes the dense path. Reused: `matvec_rows` (the router), `moe_rank`, `moe_pick` (the unnormalised sigmoid of the chosen ones), `axpy_slot`, `rmsnorm_rows`, `matvec_i8_rows` (`gs` 32) for every Q8_0 matrix, and N2's `matvec_q2k_rows` for the experts' `up` read as a table of 512 blocks `by pk.idx j`. **New kernels**, each small:

| kernel | what it computes |
|---|---|
| `nc_read(n, eps)` | `rmsnorm(r0 h0 + r1 h1 + r2 h2) * w` from `h: f32[3, n]`, `r: f32[1, 3]`, `w: f32[1, n]` |
| `nc_write(n, bn)` | `h'_s = sum_t M[s][t] h_t + u_s y` |
| `relu2c(n)` | `relu(16 tanh(v / 16))^2` |
| `sig_add(n)` | `sigmoid(l) + b`: the scores the choice ranks |
| `moe_wnorm(k, sc)` | `w / max(sum w, 6.103515625e-5) * sc` |
| `matvec_mx4_rows(n, k)` | `matvec_fp4_rows` with `dequant_fp4 ... 32`: N1's MXFP4 form (an E4M3 byte a 32 and the row scale `g`) |

**Held to** (`tests/nemochonk_mlp.sh`, in the gate), as `tests/qwen4_mlp.sh` holds Qwen4's: a toy layer written by awk as text files in N1's forms (`D` 64, `LAT` 256 so that a Q2_K row is a block, `FE` 64, `FF` 96, `NE` 64, `K` 10), with two scores equal across the tenth place so that the tie goes to the smaller index, run by the CPU session (the interpreter) through `models/nemochonk_mlp.model` with `F32= I8=` (text), both paths; against awk's double arithmetic of the definition above: the 10 indices exactly, the weights and the streams within `2e-5 max(1, |v|)`. *(Corrected when built: the toy is a GGUF, `tests/nemochonk_toy.sh`'s variant `mlp`, written to N1's files by `weights` and read in binary, so the host's files and the model are held together, and the reference decodes the GGUF's bytes as ggml does. The tolerance is `2e-5` of the larger of 1 and the value's **scale**, the sum of the sizes of the terms that make it: a stream after the layer is a difference of terms of about 90 in the toy, and one value of 0.01 came out 2.3e-5 from awk, 2.5e-7 of its terms, which is f32's rounding and not a fault.)* **Mutants** of the model file and the kernels, each found, run, and changing the answer: the bias in the weights; the weights not normalised; the scale left out; an eleventh expert; the clamp left out (`relu` squared); the shared expert on `z` and not `x`; the routed half on `hm` and not `hb`; the routed norm left out; `M` transposed; the experts' `down` read with groups of 16. *(As built, 15, each killed: the bias in the weights; the bias left out of the choice; the weights not divided by their sum; the scale left out; a tie taken by both (the rank's tie break gone); the clamp left out, in the experts' layer and in the dense one; the shared expert on `z`; the routed half on `hm`; the routed norm's weights left out; the tenth expert left out of the sum; the mixer's mix for the MLP's; the read's epsilon; the second stream not read; and `moe_wnorm`'s floor, held on its own with ten weights of `2^-20`, whose sum is below it. Three of the list were not built: an eleventh expert and groups of 16 change a shape and are refused before they run, and the language has no transpose to put in `nc_write` (the toy's mix is not symmetric, so a transposed one would fail the main check).)*

**On the real file, by hand:** layer 3 (`a`) and layer 0 (`f`) on the Metal GPU from N1's files, with `hb` and `hm` from N0's dumps (`l_out` of the layer before, and that plus the mixer's write of N0's `attn_output`), against N0's `l_out` of the layer, within section 8's bound. *(Corrected when built: N0's `attn_output` is not the mixer's output (it is a view inside the GDP), llama.cpp names the mixer's output nowhere, and the embedding layer 0 reads is not dumped. So the check is of layers 3 and 1, from a dump of llama.cpp's CPU run with one name added, `cb(cur, "mix_out", il)` before the write in `nemochonk.cpp`, which changes no arithmetic.)*

**Measured** (2026-12-19). On the toy, `tests/nemochonk_mlp.sh` passes on the CPU session and, by hand, on the Metal one, mutants included. On the real file: the prompt of section 8, its last token, on the Metal GPU from N1's files, against llama.cpp's CPU run (`-ngl 0`). `hm` is formed from the dump in double and rounded to f32. Our files hold the streams stream-major (`[3, 3072]`), where ggml keeps the stream index fastest: N5 converts.

| layer 3 (attention and experts) | ours against llama.cpp |
|---|---|
| the ten experts | the same, in the same order: 415 29 201 278 76 505 325 192 75 480 |
| their weights | within 2.4e-7 |
| the router's sigmoids (512) | within 5.7e-8 |
| the experts' weighted sum (768, before its norm) | within 6.3e-3 (peak 0.48) |
| the streams after the layer (9,216) | within 1.2e-3 (peak 5.5); rms difference 1.8e-4 (rms 0.44) |
| **layer 1 (GDP and a dense MLP)** | |
| the streams after the layer (9,216) | within 5.7e-3 (peak 6.5); rms difference 7.4e-4 (rms 0.52) |

**Which side the differences are on [measured]:** against awk's double arithmetic of the same definition from N1's files (equal to ggml's decode, section 9), our layer 1 is within 3.3e-7 (5e-8 of the peak) and llama.cpp's 5.7e-3; our experts' sum of layer 3 within 1.0e-7 (2e-7 of the peak) and llama.cpp's 6.3e-3 (1.3% of it). So the differences in the table are llama.cpp's CPU, and ours is f32's rounding. **[read]** The likely cause: ggml's CPU products round the activations to 8 bits first (`vec_dot_q2_K_q8_K` for Q2_K, Q8_0 for Q8_0 and MXFP4 weights).

**Built:** the kernels `nc_read`, `nc_write`, `relu2c`, `sig_add`, `moe_wnorm` (64 threads: AMD's wavefront is 64, and 32 is refused there) and `matvec_mx4_rows`, with cases and goldens, and on the Metal GPU against the interpreter within 4.2e-6 of the peak (`scripts/metal-kernels.sh`); `models/nemochonk_mlp.model`; `sizes` refuses a file whose experts' weights are not normalised (`nc-meta`) and says their scale (`SC=3.16`); the toy GGUF moved to `tests/nemochonk_toy.sh`, which the host's test and N3's share.
