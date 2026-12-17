# Qwen4-35B-A3B on the GPU (design, 2026-12-05; Q0 done: a reference written from the model's code continues two prompts as Ollama does, to a close call; Q1 done: the host reads the store's three formats in cancho; Q2 done: the MLP half of a layer on the Metal GPU, the reference's eight experts and its streams within 1.1e-5; Q3 done: the attention half of each kind as a cached step, the reference's streams within 2.2e-6 over its 13 tokens; Q4 done: the PLE and the 40 layers as one cached step on the Metal GPU, teacher-forced on the reference's 13 tokens: the logits within 1e-5, every first choice the reference's, 29.6 ms a token (33.7 tokens a second, Ollama 43.7); Q5a done: it generates, greedy, the host between every two tokens: the reference's 24 ids from each of two prompts, 37 ms a token on a busy machine; no sampler, no chat template and no server yet, and nothing of this model has run on NVIDIA or AMD)

What was **read** (the model's configuration and the headers of its 1,466 tensor files in the Ollama store, with a script; the model's reference code, `modeling_qwen4_moe.py` of transformers' main branch as fetched on 2026-12-05) is marked **[read]**; what was run, **[measured]**, on one Apple M4 Max with 64 GB; arithmetic or judgment, **[reckoned]**; what nobody here knows yet, **[open]**. A claim that turns out false is corrected in place.

The model is `qwen4:35b-a3b-nvfp4` of Ollama's library: 1,477 blobs, 35,891,786,424 bytes, `runner: mlx`, `format: safetensors`, Apache 2.0 **[read]**. It is in `~/.ollama/models`, where `device/run35-main.cho` already reads Qwen3.8-27B from. The tag `qwen4:35b-a3b-mlx-bf16` is the same model unquantised, 113.7 GB: it does not fit this machine's memory and is not used. The line of work is `docs/kolibri.md`'s: a reference first, a design before each stage's code, each stage held to numbers with mutants.

## 1. What it is **[read]**

| | |
|---|---|
| layers | 40, 2,048 wide, over **four residual streams**: the state between layers is 4 x 2,048 = 8,192 values a token (`hc_count` 4) |
| a layer | `[PLE, layer 1 only]`, then a **hyper-connection** in, the attention, the hyper-connection out; then the same around the MLP |
| 30 "linear attention" layers | gated delta, as Qwen3.8's: a four-tap causal depthwise convolution over `[q 2,048, k 2,048, v 4,096]`, a state `S[32 heads, 128, 128]` (16 key heads, **two** value heads to a key head), `beta = sigmoid(b)`, `g = exp(-exp(A_log) softplus(a + dt_bias))`, queries and keys normalised to length 1, a norm of each head gated by `sigmoid(z)` (`output_gate_type`; Qwen3.8's is `silu`) |
| 10 full-attention layers (3, 7, ... 39) | 16 query heads over 2 key/value heads of 256; `q_proj` carries a gate beside the queries (16 x [q 256, gate 256]); an RMS norm of each q and k head; rotary positions over the first 64 dimensions of a head (theta 10^7); the output times `sigmoid(gate)` |
| the indexer of a full-attention layer | a projection to 4 query heads and 1 key head of 128; the keys are averaged in **groups of 4 positions**, normalised, rotated by the group's first position; a group's score is `sum over heads of relu(q . k) / sqrt(128)`; the query attends to the 512 best complete groups (2,048 positions) and to the up to 3 positions of the unfinished group |
| the MLP of every layer | 256 experts of 512 (SwiGLU, `gate_up [1024, 2048]`, `down [2048, 512]`), **8** chosen a token; the router is a product to 256 logits, a softmax, the 8 largest, their weights divided by their sum (`norm_topk_prob`, true by the configuration class's default); plus one shared expert of 512 times `sigmoid` of a product with one row |
| a hyper-connection | on the 8,192 values `h`: `n` = an RMS norm of each stream (weights stored as deltas from 1); `m = sigmoid(up(silu(down(n) / 4)))`, `down [256, 8192]`, `up [8192, 256]`; the block's input is the mean over the four streams of `m n`; and the block's output `y` returns as `h + w y` on each stream, `w = 2 sigmoid(inject(n) / 4)`, `inject [4, 8192]`: four numbers a token |
| the first and the last | the embedding row is repeated on the four streams; after layer 39 one more hyper-connection without the return gives the 2,048 values the head takes. There is no other final norm |
| PLE (layer 1; the configuration counts from 1 and says 2) | a table of **hashed n-grams**: for the 2-gram and the 3-gram ending at the token, 8 heads each; a head's row is `(sum-by-xor of token x multiplier) mod prime + offset`, in 64-bit wrapping arithmetic; 16 rows of 128 are the 2,048 values `e`. Then `key = norm(key_proj e)` (8,192), `value = value_proj e` (2,048), a gate a stream `sigmoid(sign(d) sqrt(max(abs(d), 1e-6)))` with `d = key . norm(h) / sqrt(2048)`, the gated value, and a four-tap depthwise convolution of dilation 3 with `silu` over its norm. The result is added to the four streams. A token before the sequence's start, or across an end token, counts as the end token |
| MTP | a one-layer draft head of the same kind (full attention, its own 256 experts), unquantised: 1.7 GB |
| vision | a 27-layer tower, 1,152 wide, 0.9 GB. Not in this plan |
| vocabulary | 248,320, the size of Qwen3.8's; the end tokens 248,046 and 248,044; the context 1,048,576 by the configuration |
| sampling defaults | temperature 1, the 20 largest, top-p 0.95 |

The file by part **[read: the sum of the blobs' sizes]**:

| part | format | GB |
|---|---|---|
| the experts of the 40 layers | NVFP4: 4-bit codes, a byte's scale to 16 values, an f32 to an expert | 18.12 |
| the n-gram table, 128 shards of 1,250,028 rows of 128 | NVFP4, an f32 to a shard | 11.52 |
| the other matrices of the 40 layers, but those two rows below: 464 tensors | **MXFP8** | 1.63 |
| the head | MXFP8 | 0.52 |
| the embedding | BF16 | 1.02 |
| the full-attention `q`, `k`, `v`, the indexer, the routers, the convolutions, the norms: 425 tensors | BF16 | 0.46 |
| MTP | BF16 | 1.72 |
| vision | BF16 | 0.89 |

Ollama's `hf_quant_config.json` names the embedding as MXFP8; the file holds it as BF16. The file is what is read.

## 2. Two things measured before the design

### 2.1 MXFP8, and that it needs no new operation **[measured]**

No kernel here reads an 8-bit float. The format was not found written down in the pages read, so it was decoded on a guess and the guess tested: a value is an **E4M3** byte (a sign, four exponent bits biased by 7, three of mantissa, subnormals at exponent 0), and a group of 32 along a row shares a byte `s`, the scale `2^(s - 127)`.

* **The guess holds itself.** If a group's scale is chosen so that its largest value just fits, the largest *code* of every group lies in one or two binades. On 25 tensors (the head, layer 0 and layer 3, the last hyper-connection: 577,896,448 values, 18,059,264 groups) every group's largest code is in `[128, 512)`: 88% in `[256, 512)` and the rest in `[128, 256)`, none outside. A wrong byte order, exponent bias or group axis does not give that.
* **Every one of those values is exact in f16.** 0 of 577,896,448 differ after a round trip through f16; the scales run from `2^-16` to `2^-6`. So the host expands MXFP8 to f16 once and the device multiplies by f16 weights, as every stage of `docs/audio.md` does. All MXFP8 of the text model is 2.15 GB and becomes 4.3 GB. **[corrected by Q1, section 9: true of those 25 tensors and not of the file. Over all 465 MXFP8 tensors the scales run from `2^-17` to `2^-5`, and 13 of 2,088,239,104 values are under f16's smallest step and are not exact; they are written as the nearest f16. The plan stands.]**
* **Not checked:** the other 72% of the MXFP8 values, which Q0 decodes in full **[Q1 reads every one, section 9]**; and the decode against an implementation that is not this reader's. What stands against a misreading is Q0's text, as in `docs/kolibri.md` section 2.

This is the opposite of Kolibri's section 3, where a 4-bit number times an f16 scale did not fit f16. A product over the 8-bit codes themselves, half the bytes read a token, is a later question of speed and not of this plan. **[Done by P2, section 16: `dequant_mx8`, the codes and their scales as the store holds them.]**

### 2.2 A reference that is not this reader's **[measured, one run]**

Ollama 0.40.21 serves the same blobs with its MLX runner. `POST /api/generate`, raw, temperature 0, thinking off, **"The capital of France is"** continues **" Paris. The capital of France is not London. Therefore, the capital of France is not London. This is an example"**: 24 tokens at 43.7 a second, loaded in 2.4 s. `ollama ps` shows 24 GB on the GPU of the 35.9 GB of files; the 11.5 GB n-gram table is the size of the difference, so it is probably not on the device **[reckoned]**.

Ollama gives tokens, not the stream after a layer. So there are two references, as `docs/qwen35.md` had: Q0's, by layer, written from the model's code by this reader; and Ollama's greedy text, which is not.

## 3. What exists and what is missing **[read from `tests/chx/`, `device/`, `docs/qwen35.md`, `docs/kolibri.md`]**

| piece | have | missing |
|---|---|---|
| a product with NVFP4 weights | `matvec_fp4_rows` and its family (Qwen3.8) | an f32 scale an expert, not a tensor: the window's scale is the expert's |
| choosing experts and reading them | `moe_rank`, `moe_pick`, a session's window picked by a value, the experts picked by the kernel (`docs/kolibri.md` sections 9, 10, 26) for 6 of 384 in Q4_0 | 8 of 256 in NVFP4; the weights a softmax over the 256 and divided by the 8's sum, where Kolibri's are sigmoids |
| the gated-delta layer | `conv_step`, `qk_norm`, `gates`, `delta_step`, `gated_norm` (Qwen3.8) | `delta_step` is written out for three value heads to a key head: a form for two. The norm's gate is `sigmoid`, not `silu` |
| gated full attention | Qwen3.8's (24 + 4 heads of 256, the gate in `q_proj`, the same rotation) | 16 + 2 heads |
| the indexer | `index_score` and the session's `choose` (Kolibri, `docs/kolibri.md` sections 19 and 23): scores of single keys, a pool, the first 8 and last 128 | groups of 4 keys averaged, normalised and rotated, a tail kept between tokens; the choice is of groups |
| MXFP8 | | none on the device: the host expands it to f16 (2.1) **[from P2, section 16: `dequant_mx8` reads it as stored]** |
| a hyper-connection | `rmsnorm_rows` (r = 4, n = 2,048), products with f16 weights, `sigmoid` | the kernels, of operations the language has **[reckoned]**: two products, a mean over four rows, four scalars that scale a row each. `silu x` is `x sigmoid(x)` |
| PLE | a row read at an index a buffer holds (K2's window) | the hash, in the host: 64-bit multiplies that wrap, xor, a remainder by a prime. Whether cancho's integers give the same bits as torch's is the first thing its stage measures **[open]**. The gate's signed square root is `rsqrt`, `relu` and `step` **[reckoned]**; the dilated convolution is `conv_step` over a window of 9 rows |
| the tokenizer | Qwen3.8's vocabulary has the same size, 248,320 | whether `tokenizer.json` here is the same file's family and gives the reference's ids **[open]**: Q5 measures it |
| the head | `matvec_fp4_rows` at `n=248320` (Qwen3.8) | an f16 product at `n=248320 k=2048` |
| the sampler, the chat template, the server | `cancho-gpu-serve` for Qwen3.8; Kolibri's sampler with top-p | this model's template, with its four reasoning levels |

## 4. Memory and time **[reckoned]**

* **On the device: about 26 GB.** The experts stay 4-bit, 18.1 GB; the MXFP8 as f16, 4.3 GB; the BF16 of the text model as f16, 1.5 GB; MTP, 1.7 GB, only from Q7. Under Metal's 55.7 GB working set with room.
* **The n-gram table stays in the file.** A token reads 16 rows of 64 bytes and 8 of scales from 11.5 GB: the host reads them at offsets it computes and writes 2,048 values to the device. Nothing of the table is uploaded.
* **A token reads about 3.3 billion weights**, which is what "A3B" names. A linear layer: 8 experts 25.2 M, the shared one 3.1 M, the router 0.5 M, two hyper-connections 8.5 M, the attention 33.7 M: 71 M. A full-attention layer 66 M. Forty layers 2.8 billion, the head 0.51 billion. As bytes: 0.5 GB of 4-bit experts and 4.6 GB of f16, 5.1 GB a token; with the MXFP8 read as bytes it would be 2.8 GB.
* **Speed is not predicted.** Ollama's 43.7 tokens a second on this machine is the number to compare with when Q4 runs. **[Corrected in section 16: measured again, Ollama generates at 68 to 83 tokens a second here; the 43.7 was not measured on an idle GPU, and is not the number to compare with.]** Kolibri's step, a model of the same shape, took 77 ms when it first ran and 42 later (`docs/kolibri.md` sections 11 and 17).
* **The context.** The delta states are 30 x 32 x 128 x 128 f32, 63 MB whatever the length. A full-attention layer keeps a key and a value of 512 each a position: 10 layers, f32, 41 KB a position, 0.67 GB at 16,384 positions and 43 GB at the configuration's 1,048,576. This plan stops at 16,384, where Kolibri's server stops; the model's million is not claimed.

## 5. Stages, each a gate

* **Q0. The reference** **[done, section 8, but for the long prompt, which waits for Q6; and its bound was not stated before the run, section 8 says what was measured instead]**. numpy, written from `modeling_qwen4_moe.py` and the two formats, a token at a time with its caches, not in the repository (as `ref.py` of `docs/kolibri.md` section 2): the stream after every layer, the eight experts and their weights, the indexer's choice, the logits. Held to Ollama's greedy text on the prompt of 2.2 and two more, one of them past 2,051 tokens so that the indexer chooses. **Done when** its greedy tokens are Ollama's, or the first difference is at a row whose two best logits are closer than a bound stated before the run.
* **Q1. The host's weights** **[done, section 9]**. In cancho: the Ollama manifest (exists), MXFP8 to f16, the experts' windows with their scales, the BF16. **Done when** each kind is the reference's decode to the bit on one tensor, and a tensor whose length disagrees with its header is a refusal with a rule tag.
* **Q2. The MLP half of a layer** **[done, section 10]**. The hyper-connection in, the router, the 8 experts and the shared one, the hyper-connection out, from the reference's 8,192 values before it to those after. Mutants: a ninth expert, the weights not divided by their sum, the mean over three streams.
* **Q3. The attention half of each kind** **[done, section 11]**, the same way: a gated-delta layer with two value heads to a key head; a full-attention layer below 2,051 positions, where the indexer chooses everything.
* **Q4. PLE, then the 40 layers as one cached step** **[done, section 12]**, teacher-forced on the reference's ids: the stream after every layer and the logits, the arg max at every row whose two best are clear, the differences over the 50 largest reported. The time a token, beside Ollama's.
* **Q5. The host:** the tokenizer held to the reference's ids, the prompt, greedy generation feeding itself **[corrected, section 13: the host is between every two tokens, since the PLE's hash is the host's; done but for the sampler, which is Q5b]**, the sampler with the file's defaults.
* **Q6. The indexer past 2,051 positions,** to 32,768 (section 18, which corrects this line: it said 16,384 and held to Q0; Q0 stops at 2,051 and Ollama, which runs the indexer, is the reference past it): the groups, the tail, the choice.
* **Q7. A command, then the server.** `scripts/qwen4 TEXT`; then the chat template and `cancho-gpu-serve`'s way (`docs/serving.md`), designed when Q5 runs. MTP as a draft head, as Qwen3.8's, is a question of speed after it.

Each stage's kernels carry schedules for the three targets and enter `tests/cases.txt`, as the repository's rules ask; nothing of this model runs on NVIDIA or AMD in this plan.

**Not in this plan:** images and video, contexts past 16,384, the million-token context, more than one sequence in a pass, the unquantised file, a product over 8-bit codes, tools.

## 6. What needs a yes before it happens

* **Nothing else is downloaded.** The model is in the Ollama store; the reference code is one file of transformers, read and not installed.
* **Installing a transformers that has this model,** for a third reference by layer. Not done, and the stages do not wait for it; until then "the reference by layer" is Q0's and is this reader's.

## 7. What this does not claim

No kernel of this model has run. Section 1 is a reading of code and of headers, held by section 8's text and by nothing finer: Ollama's arithmetic is coarser than f32 and a small misreading could hide under it. Speed on this machine is unknown. The MXFP8 decode is tested against no other implementation than the reference's, which is this reader's too (section 9 holds the two to each other, to the bit).

## 8. Q0: the reference **[measured, 2026-12-05, M4 Max]**

`ref.py`, by hand and not in the repository (`~/.cache/cancho-media/qwen4-ref/`): about 290 lines of numpy written from `modeling_qwen4_moe.py`, a token at a time with its caches, f32, the MXFP8 and BF16 weights expanded once and an expert's rows on demand. The prompt's ids are the `tokenizers` library's over the model's `tokenizer.json`; Ollama counts the same number of prompt tokens (5 and 16). About 3 s a token on the CPU.

* **It is this reader's, and Ollama's runner is not.** Two things were taken from Ollama's source and not from the model's code: that a shard of the n-gram table is the rows `[s x 1,250,028, (s + 1) x 1,250,028)`, and that an NVFP4 value is its code times its scale times the file's `global_scale`.
* **"The capital of France is"**, 24 greedy tokens: the first **20 are Ollama's** (" Paris. The capital of France is not London. Therefore, the capital of France is not London."). At the 21st the reference's three best are a newline 18.504, two newlines 18.421 and " This" 18.203; it takes the first. **Ollama does not agree with itself there:** the run of section 2.2 took " This", and a second run of the same request, asked for its log-probabilities, took the two newlines.
* **"Berlin ist die Hauptstadt von Deutschland. Die Stadt liegt an der Spree und hat"**, 24 greedy tokens: the first **18 are Ollama's** (" rund 3,4 Millionen Einwohner. Berlin ist ein wichtiges Zentrum für Politik, Kultur"). At the 19th the reference takes " und" by 0.345 over the next and Ollama a comma.
* **How far apart the two are where the tokens agree.** Over the first prompt's 20 shared steps and the 21st, the log-probability of the token taken differs between Ollama and the reference by 0.119 on average and 0.406 at most. Ollama's arithmetic is coarser than f32: the differences between its five best log-probabilities are multiples of 1/16. The reference with its stream, every block's input and output and the logits rounded to bf16 moves from itself by 0.058 on average and 0.301 at most, and is no nearer to Ollama (0.116 and 0.586). So the distance is of the size 16-bit arithmetic makes, about twice that of the one form of it tried here, and it is **not shown to be only that**.
* **No bound was stated before the run,** which section 5 asked for. What is claimed is what the bullets say: 20 and 18 tokens, and first differences at rows whose best two are 0.084 and 0.345 apart in the reference.
* **Kept for the stages** (`run-paris/`, `run-berlin/`): the 8,192 values after every layer for every token (`stream.f32`), the logits of every greedy choice, the eight experts each layer chose with their weights (`run.json`).
* **Not checked by it:** a context past 2,051 positions (the indexer's choice is not written; the reference stops there), the chat template, sampling, MTP, images.

## 9. Q1: the host's weights **[measured, 2026-12-05, M4 Max]**

**The design, before the code.** `tests/qwen4_gpu.cho` (built by `scripts/build-qwen4.sh`), a host program as Kolibri's `tests/kolibri_gpu.cho` is: it reads Ollama's store as it lies (the manifest's layers; a safetensors blob a tensor, with the tensor, its `.scale` and its `.global_scale`), and writes a tensor in the form a device step reads. It keeps nothing of a blob but a chunk of 2 MiB at a time. Three commands, and no `weights` yet: which files a step wants is each later stage's to say, and each adds them here.

* **`tensor`**: an MXFP8 tensor as f16 and a BF16 one as f32. An MXFP8 value is `mant x 2^ex` with `mant` under 16, so its f16 is made with whole numbers and no float is rounded on the way. A value past the largest f16 is a refusal (`qwen4-f16`); one under the smallest step, `2^-24`, is the nearest f16 with a tie to the even one, and is counted.
* **`expert`**: one expert of an NVFP4 tensor of experts: its codes and scales as they lie (the window a device product reads; the bytes of a U32 word are its eight codes two a byte, the low one first, which is the order `matvec_fp4_*` take), the expert's f32 scale once a row, and its values as f32 for a device test to be held to.
* **`scan`**: every tensor layer of the manifest: the header, the format, the shapes of the tensor and its scales against each other, and every MXFP8 value's f16.
* **Refusals.** `qwen4-store` (the manifest, a name, a digest that is not `sha256:` and hexadecimal, so that no digest is a path), `qwen4-read`, `qwen4-tensor` (scales that are not one to 32 or to 16 values of a row, a scale an expert that is not there, a format asked of the wrong command), `qwen4-code` (the E4M3 code that is not a number, as a value or as a scale), `qwen4-f16`, `qwen4-write`, `qwen4-usage`, and the safetensors reader's own: a byte range that is not its shape's (`st-size`), a blob shorter or longer than its header says (`st-data-short`, `st-data-long`).

**What was measured.**

* **The whole file**, `scan` in 5 s: 1,466 tensor layers. 465 MXFP8 of 2,088,239,104 values, 208 NVFP4 of 52,692,713,472, 790 BF16 of 2,042,309,232, and 3 of whole numbers.
* **Section 2.1's claim was false for the file.** The first `scan` refused: 13 MXFP8 values are not exact in f16, 12 in `layers.1.ple.value_proj.weight` and 1 in `layers.38.linear_attn.out_proj.weight`, each a subnormal code under a scale of `2^-17` or `2^-16`. numpy counts the same 13 in the same two tensors; the largest error is 2.5e-7 of its row's largest value. They are rounded and counted, and section 2.1 is corrected in place. No code that is not a number is in the file.
* **Each format to the bit against the reference**, by hand (the model is not in the gate): `layers.1.ple.value_proj.weight` with its 12 rounded values and `lm_head.weight` (1,017,118,720 bytes) against numpy's `astype(float16)` of `ref.py`'s decode; `layers.0.mlp.gate.weight` and `layers.0.linear_attn.conv1d.weight` (BF16); expert 201 of layer 7's `gate_up_proj` and expert 0 of layer 39's `down_proj`: values, codes, scales and the scale a row. All the same bytes.
* **In the gate** (no model): `tests/qwen4_host.sh` writes a toy store byte by byte with awk: an MXFP8 tensor with every code that is a number, 24 of its values under `2^-24` with ties both ways; a BF16 one; an NVFP4 one of two experts; one with no experts; one of whole numbers. The files against awk's arithmetic of the formats, to the byte, `scan`'s counts, and 32 refusals, each with its rule and status.
* **Mutants**, by hand (`QWEN4_GPU=<binary> tests/qwen4_host.sh`), 14 of 14 killed: a tie rounded up, no rounding, a scale to 16 values, either exponent off by one, the sign dropped, the nibbles swapped, expert 0's rows or scale for every expert, an NVFP4 scale to 32 values, BF16's bytes swapped, the rounded not counted, the code that is not a number taken, a value past f16 taken.
* **Not checked:** the reference and this program are one reader's two writings of the formats; what holds them to another implementation is still Q0's text. The n-gram table's shards (NVFP4 with one scale for all) are checked for shape and not decoded: Q4 reads them.

## 10. Q2: the MLP half of a layer **[measured, 2026-12-05, M4 Max]**

**The design, before the code.** A session model, `models/qwen4_mlp.model`, as Kolibri's `models/kolibri_mlp.model` is: from the four streams after a layer's attention (8,192 values) to the four after the layer. Nothing is cached here and nothing is fused; it is the definition, a program an operation, to be held to the reference before Q4 makes a step of it.

* **The hyper-connection in.** `hc_norm`: each stream's RMS norm with its own 2,048 weights (the file keeps a weight as what it differs from 1 by; the host adds the 1). The mix: `matvec_rows_f16` 256 by 8,192, `silu_scaled` (the product over the 4 streams, then SiLU), `matvec_rows_f16` 8,192 by 256, and `hc_mix4`: the mean over the streams of `sigmoid(u) x n`, the 2,048 values the block reads. `matvec_few_f16` 4 by 8,192: the four return logits.
* **The router.** `matvec_rows` 256 by 2,048 (BF16 in the file, f32 here), `moe_rank` (exists: each logit's place, a tie to the smaller index) and `moe_soft`: slot `j` gets the index at place `j` and `exp(l - the largest)` over the sum of that over the eight taken. That is the softmax over all 256 renormalised over the eight, without the sum over 256.
* **The eight experts.** `matvec_fp4_rows` (exists, Qwen3.8's) 1,024 by 2,048 over a block of the layer's table that `table ... by pk.idx j` picks (`docs/resident.md`), `swiglu_halves` (the gate's 512 rows, then the up's, are one matrix in the file), `matvec_fp4_rows` 2,048 by 512, and `axpy_slot` (exists) with the slot's weight.
* **The shared expert.** Three f16 products and `swiglu` (exist), `matvec_few_f16` 1 by 2,048 for its gate's logit, and `axpy_gate`: the sum plus `sigmoid(logit)` times it.
* **The return.** `hc_ret4`: stream `s` plus `2 sigmoid(v[s] / 4)` times the block's output.
* **The host.** `qwen4_gpu mlp <store> <manifest> <layer> <dir>` writes the layer's 18 files: the MXFP8 matrices as f16 and the BF16 ones as f32 (Q1's decoders), the norm's weights with their 1, the shared gate's BF16 row as f16 (the same whole-number rounding as MXFP8's, counted), the experts' two tensors whole (codes and scales as they lie, each expert's scale once a row), and the tables `ar`, `sl` and zeros. The sizes are `config.json`'s; a model the step does not take (not 4 streams, a shared expert of another width) is `qwen4-config`.
* **Eight new kernels,** each with schedules for the three targets and cases in `tests/cases.txt` (the model's shapes, and a small one that runs on the interpreter): `hc_norm`, `silu_scaled`, `hc_mix4`, `hc_ret4`, `matvec_few_f16`, `moe_soft`, `swiglu_halves`, `axpy_gate`. Nothing of them has run on NVIDIA or AMD hardware; the gate's two emulators run the emitted CUDA and HIP of the small cases.

**What was measured.**

* **The real layers on the Metal GPU, against Q0's reference**, by hand: the reference was run again to keep the streams after every attention half (`run-paris-mid/mid.f32`), and the MLP half of layers 0, 3, 7 and 39 was run from them at three of the run's 13 tokens each (the first, one in the middle, the last). In all 12 the **eight experts are the reference's, in its order**; the weights differ by at most 9e-8; the streams after the layer by at most 2.4e-7 in layers 0, 3 and 7 (values to 5.2) and 1.1e-5 in layer 39 (values to 53.6, so 2e-7 of the largest).
* **A layer's files** are 472 MB (the experts' codes 403 MB of them) and take 0.5 s to write. Layer 7's shared gate has 2 values under f16's smallest step.
* **In the gate** (no model, no GPU): `tests/qwen4_mlp.sh` writes a toy layer as a store, byte by byte (4 streams of 64, a mix 32 wide, 128 experts of 32, 8 taken), has `mlp` write its files and the CPU session run the model file on them, and holds the eight indices exactly and the weights and the 256 values within 2e-5 to awk's double arithmetic of the definition, read from the same bytes. The eighth and ninth logits are equal. So the host's files and the model are held together. 12 refusals of `mlp`, each with its rule.
* **Mutants in the gate**, 11, each must be found, run and change the answer: section 5's three (a ninth expert in the weights' sum, the weights not divided by their sum, the mean over three streams), and the return's weight not doubled, its logit not divided by 4, an expert's halves swapped, the shared expert without its gate, the mix's input not divided by the streams, the first stream's norm weights for all, the first slot's expert scale for all, the shared expert's up matrix for its gate.
* **Mutants of the host**, by hand (`QWEN4_GPU=<binary> tests/qwen4_mlp.sh`), 8 of 9 killed: the norm without its 1, expert 0's scale for every expert, the indices all 0, BF16 to f16 an exponent off, its sign dropped, the zeros a ramp, an expert's scale on its first row only, the scales read from the codes. **The ninth survives and is not a hole:** 1 added to every router weight adds the same number to every logit, which changes neither the order nor the softmax. The same holds for a mutant of `moe_soft` that does not subtract the largest logit: it is the same number until `exp` overflows, which the subtraction is there to prevent and the toy does not reach.
* **Not done, and not claimed:**
  * The eight kernels are not held one by one to a float64 reference in `tests/kernels.py`, as the kernels before them are; they are held together, as a layer, with a mutant or more of each. No new Python was written for them.
  * No time is given. A session of this model file loads a layer and runs it once; the time a token is Q4's, on the cached step.
  * 40 layers of files would be 18.9 GB, a second copy of the experts beside Ollama's blobs. Whether the step reads the blobs in place is Q4's to decide, with the memory of section 4.

## 11. Q3: the attention half of each kind **[measured, 2026-12-05, M4 Max]**

**The design, before the code.** One session model, `models/qwen4_attn.model`, for both kinds (`KIND=0` a gated-delta layer, `KIND=1` a full-attention layer): from the four streams before a layer to the four after its attention. Unlike Q2's it is a step (`steps`): what a token leaves for the next is the session's, so a layer is held to the reference over a run of tokens, teacher-forced on the reference's streams before the layer (a row of `x.f32` a step). The hyper-connection in and the return are Q2's five kernels, with the attention hyper-connection's weights.

* **A gated-delta layer.** `matvec_rows_f16` 8,192 by 2,048 (q, k, v) and 4,096 by 2,048 (z), `matvec_rows` 32 by 2,048 twice (a and b, BF16 in the file); `conv_step` (exists) at 8,192 channels, its last three inputs carried (`carry cv.ns -> cv.cs`, zeros at the start); **`qkv_split2`**, new: the 16 query and 16 key heads normalised as `qk_l2norm` does and **written twice, a row a value head**, the 32 value heads passed through; `gates` (exists; the host writes `exp(A_log)`); `delta_step1` (exists) at 32 heads with its 32 states of 128 by 128 carried; **`gated_norm_sig`**, new: the norm times the file's weight as it is, under `sigmoid(z)`; `matvec_rows_f16` 2,048 by 4,096.
  * **Section 3 said a form of `delta_step` for two value heads to a key head was missing. None was written:** with each key row written twice, the rule is `delta_step1`'s, one value head a key row. It costs 16 rows of 128 written twice and nothing else.
* **A full-attention layer.** `matvec_rows` 8,192 by 2,048 (BF16 in the file: a head's 256 of query, then its 256 of gate), `qnorm` and `rope` (exist) at 16 heads of 256 with a quarter turned; `matvec_rows` 512 by 2,048 twice, `rmsnorm_rows` and `rope` for the 2 key heads; the step's keys and its values each a block of a roll of `T` positions (`store`, `docs/resident.md` section 33); **`attention_scores_ps`**, new: `attention_scores_p` with the scale a parameter (its literal is a head of 128's; here 256, so 0.0625) under a row of the host's mask; `attention_stats` and `attention_pvl_p` (exist: the softmax 64 positions at a time); `attn_gate_q` (exists); `matvec_rows_f16` 2,048 by 4,096. No indexer: `T` is no more than the 2,051 positions a layer sees whole, until Q6.
* **The host.** `qwen4_gpu attn <store> <manifest> <layer> <dir>` writes the layer's files (15 for a gated-delta layer, 10 for a full-attention one; the kind is which tensors the manifest has): MXFP8 as f16 and BF16 as f32 (Q1's decoders), the convolution turned to a row a tap, `exp(A_log)` (the exponential in double, rounded once), the two norms' weights of a full layer with their 1, and the zeros the carried states start from. `qwen4_gpu tables <store> <manifest> <steps> <positions> <dir>` writes a run's `cos.f32` and `sin.f32` (a row a step, `rope_theta` from `config.json`) and `mask.f32` (`positions` rows of `positions`). Sizes the step does not take are `qwen4-config`; steps or positions out of range are `qwen4-table`, a new rule.
* **Three new kernels,** each with schedules for the three targets, and 25 cases in `tests/cases.txt` (the model's shapes, the shared kernels' included, and small ones that run on the interpreter).

**What was measured.**

* **The real layers on the Metal GPU, against Q0's reference**, by hand, from the host's files: layers 2, 4, 20 and 38 (gated delta) and 3, 23 and 39 (full attention), each over **all 13 tokens of the reference's run** as 13 requests of one step, the input the reference's streams after the layer before, the output held to its streams after the layer's attention (`run-paris-mid/mid.f32`). The largest difference at any step: 4.8e-7 in layers 2, 3 and 4 (values to 1.4), 7.2e-7 in 20 and 23 (to 21), 9.5e-7 in 38 and 2.2e-6 in 39 (to 53), where the half changes a value by 0.5 to 3.3. Layers 3 and 39 again with a cache of 2,112 positions (a mask of 17.8 MB): the same numbers. The first form of the model used `attention_pv_p`, whose tile grows with the positions: at 2,112 its emission is refused, which recording the cases found; the long form replaced it before anything else was measured with it.
* **A layer's files** are 76 MB (gated delta) or 97 MB (full attention; the three BF16 projections as f32 are 76 MB of it).
* **The host's files against the scratch script's** (numpy, from the reference's reader), layers 2 and 3: the f32 files are the same bytes, `la.aexp.f32` and the convolution included. The f16 files differ only where a code is a negative zero, which the host keeps and the script's product loses (5 to 62 values a matrix). **`cos.f32` and `sin.f32` are not the script's to the bit:** 17 of 832 values differ by one unit in the last place (6e-8), numpy's float32 cosine against the double one rounded once.
* **Found on the way:** a command that read 11 numbers of `config.json` trapped (exit 132), because each read kept its megabyte of text and the eleventh ran the arena out; `mlp`'s seven had fit. A read now gives back what it took, unless a refusal is already recorded: giving back forgets the refusals, and the first form of the fix lost the message of a missing key when a later key was read (`tests/qwen4_mlp.sh` found it: a refusal with no text). It was a count of calls, not an input, that reached it, and the rule that no input reaches a trap is why it was looked for.
* **In the gate** (no model, no GPU): `tests/qwen4_attn.sh` writes a toy store byte by byte (4 streams of 64; layer 2 with 4 key and 8 value heads of 128, layer 3 with 4 query heads of 64 over 2 key heads), has `attn` and `tables` write the files and the CPU session run the model file for six steps, and holds the 256 values after each step within 2e-5 to awk's double arithmetic of the definition, read from the same bytes: the convolution's window, the delta rule's states and the cached keys and values are awk's own. 15 refusals of `attn` and `tables`, each with its rule. 6 s.
* **Mutants in the gate**, 19, each must be found, run and change the answer. Gated delta: the states not carried, the convolution's inputs not carried, every value head reading the first key head, a value head reading the key head of its own number, the queries not scaled, the keys not normalised, the state not decayed, the norm without its gate, the gate a SiLU (Qwen3.5's), `dt_bias` where `exp(A_log)` is read, the a projection for the b. Full attention: the scores not scaled, no mask, the keys turned by the cosine alone, the queries not turned, the output's gate read from the query, the keys where the values are read, the queries' norm weights for the keys, the first key head for every query head.
* **Mutants of the host**, by hand (`QWEN4_GPU=<binary> tests/qwen4_attn.sh`), 11 of 12 killed: the convolution not turned, `A_log` as it is, the gated norm's weights with 1 added, each of the two norms without its 1, the values' matrix written as the keys', the mask a position short, the sine table a cosine, the angles' power over the whole head, the hyper-connection's norm without its 1, a matrix of the wrong name (refused). **The twelfth survives and is not a hole:** the angles of the position after, for every step. A rotation by position enters a score only as the difference of two positions.
* **Not done, and not claimed:**
  * No time is given: the time a token is Q4's, on the 40 layers.
  * The mask is `positions` squared and the angles a row a step, tables of a run; a session that serves needs neither to grow with the conversation. Kolibri's server had the same tables and Q7 decides what replaces them.
  * The three kernels are held as a layer, with mutants of each, and not one by one to a float64 reference; no new Python was written. They have not run on NVIDIA or AMD hardware; the gate's two emulators run the emitted CUDA and HIP of the small cases.
  * A full-attention layer past 2,051 positions (the indexer) is Q6.

## 12. Q4: PLE, and the 40 layers as one cached step **[measured, 2026-12-05, M4 Max]**

**The design, before the code.** `models/qwen4_step.model`: a token's four streams (its embedding row, four times) through the 40 layers to the logits, a request of N running N steps, teacher-forced on a run's ids. It is sections 10 and 11 chained, a layer's programs named by its number, with three things added.

* **PLE, before layer 1.** The host hashes the last three ids (64-bit products that wrap, `wrapping_mul`; xor; a remainder that is never negative) to 16 rows of the n-gram table, reads each from its shard at the offset of its row (64 bytes of codes, 8 of scales, the shard's scale) and writes the 2,048 values as one row of a run's table: nothing of the 11.5 GB is uploaded (section 4). On the device: `matvec_rows_f16` 8,192 by 2,048 (the key) and 2,048 by 2,048 (the value), `hc_norm` three times (the key, the streams as the query, the gated value; each with its own weights plus 1), **`ple_gate`**, new: a stream's `key . query / sqrt(D)`, its signed square root no smaller than 1e-3 (`relu`, `step`, `rsqrt`), and `sigmoid` of that times the value; **`conv_step_d3`**, new: `conv_step` with its four taps three steps apart, so nine rows carried; and **`add3`**, new: the streams plus the gated value plus the convolution's output.
  * **`sign(0)` is 0 in the reference and -1 here** (`2 step(g) - 1`): a gate that is exactly 0 gives `sigmoid(-1e-3)` where the reference has `sigmoid(0)`. A dot product of 2,048 terms that is exactly 0 has not been seen; it is said, not fixed.
* **The head.** The mixer's hyper-connection (Q2's kernels, no return), then `matvec_rows_f16` 248,320 by 2,048: `lm_head` as f16, 1.0 GB.
* **The first row.** A run's table `x0.f32`: the embedding row of each id, four times, written by the host from the BF16 matrix. Reading the row on the device by the id it chose is Q5's.

**The host.**

* `qwen4_gpu layers <store> <manifest> <dir>` writes every layer's files as `a<i>.<name>` and `m<i>.<name>` (the names of sections 10 and 11), the PLE's as `ple.<name>`, the mixer's as `mix.<name>` and `head.f16`. **It is a second copy of the weights: 23 GB reckoned, 23.4 measured** (the experts' codes 16.1 GB of it), beside Ollama's 21 GB. **[21 GB from P2, section 16, the MXFP8 matrices as stored.]** Section 10 left it to this stage to decide whether the step reads the blobs in place. It does not, yet: a session's `resident` reads a whole file, the blobs keep MXFP8 as bytes that the device does not read, and a window into a blob is a change to both sessions that this stage would not measure anything with. The cost is disk, said here; the device holds one copy either way.
* `qwen4_gpu run <store> <manifest> <positions> <dir> <id> ...` writes a run's tables: `x0.f32`, `ple.f32` (a row of 2,048 a step), and section 11's `cos.f32`, `sin.f32` and `mask.f32`.

**Done when** the stream after the last layer and the logits of every step are the reference's within a bound stated with the numbers, the stream after every layer at the last step likewise, the arg max the reference's at every step whose two best are clear, and the time a token is given beside Ollama's 43.7 tokens a second.

**What was measured.**

* **The whole step on the Metal GPU, against Q0's reference**, by hand: the reference's 13 tokens (5 of the prompt, 8 it chose), a request a step, the tables from `qwen4_gpu run` on those ids.
  * **The streams after the last layer**, all 13 steps: within 1.9e-5 of the reference's (values to 53.6).
  * **The logits**, at the 8 steps the reference kept them: the 50 largest within 5.7e-6, all 248,320 within 1e-5. **The arg max is the reference's at all 8**; the reference's margins there are 0.43 to 4.7, so none was a close call and a close call is not yet tested.
  * **After every layer at the last step** (`SAVE=1`, a checkpoint): 1.8e-7 after layer 1, 9.5e-7 after layer 19, 1.3e-5 after layer 39. The difference grows with the stream, as section 10 found for a layer alone.
* **The time: 29.6 ms a token, 33.7 tokens a second**, beside Ollama's 43.7 on this machine: a request of 50 steps after one of 1, against a request of 1 alone, twice (1.481 s and 1.483 s for the 50). Nothing here is fused or tuned: 2,634 programs a step (17 or 19 for a layer's attention, 48 for its MLP, 8 for the PLE, 6 for the head), a launch each. A session loads in 2.9 s. **Not measured:** where the 29.6 ms go, a long context (the run is 51 positions of a cache of 64), a second machine.
* **The host.** `layers` writes the 1,281 files in 21 s. `run`'s `x0.f32` and `ple.f32` for the 13 ids are the scratch script's to the byte (the script calls the reference's own reader and hash), which answers section 3's open question: cancho's `wrapping_mul`, xor and a remainder raised by the size when negative give torch's rows. **The real model's products do not wrap** (an id under 248,320 times a multiplier under 2.4e13 is under 2^63), so the real run does not test wrapping; the gate's toy does.
* **In the gate** (no model, no GPU): `tests/qwen4_step.sh` writes a toy model as a store (4 layers of 4 streams of 64, three gated delta and one full attention; a PLE before layer 1 over five shards; 64 experts, 8 taken; a vocabulary of 64), has `layers` and `run` write the 138 files and the tables of five ids, one of them the end token, and holds the 256 values after the last layer and the 64 logits of each of five steps within 1e-4 to awk's double arithmetic of the definition, read from the same bytes. The hash is awk's own in 16-bit limbs, with multipliers near 2^63 and one negative: 12 of the run's hashes are negative. 15 refusals of `layers` and `run`. 20 s.
* **Mutants in the gate**, 12: layer 1 reading the streams before the PLE; the PLE's gate without its sign, without its square root, not divided by the root of the width; its convolution on adjacent steps, not carried, left out; the key's norm weights for the query; another row where its value is read; the head reading the streams before the last layer; a layer's MLP returning to the streams before its attention; layer 0's router for every layer.
* **Mutants of the host**, by hand, 14 of 14 killed: a negative remainder negated; every head from the hash of two tokens; that hash from one token; an end token not starting the text again; id 0 before the start; the multipliers in the other order; a head's place not added; a byte's high code twice; a shard's row before; the embedding row of the id before; two of the PLE's norms without their 1; the mixer's files from another hyper-connection; a layer's MLP files under the attention's names.
* **Found on the way:** a block's text parameter cannot be part of a longer name (`${n}n` is arithmetic and `n` a text): the hyper-connections are numbered instead (`H<2i>`, `H<2i+1>`, `H<2 NL>`).
* **Not done, and not claimed:**
  * The step does not feed itself: the ids are a run's, and the embedding row and the PLE's rows are tables the host wrote before it. Q5.
  * `tests/qwen4_gpu.cho` is 1,668 lines of the 2,000 a file may have. Q5's tokenizer and prompt go in a file of their own.
  * The three new kernels are held in the toy model, with mutants, and not one by one to a float64 reference. Nothing ran on NVIDIA or AMD hardware.

## 13. Q5a: the step takes an id and answers the next (greedy generation) **[measured, 2026-12-05, M4 Max]**

**The design, before the code.** Section 5 gave Q5 as the tokenizer, the prompt, greedy generation and the sampler. It is split as `docs/kolibri.md` split K6: this section is everything but the sampler.

**Corrected before it was built: the generation does not feed itself on the device.** Section 5 said "greedy generation feeding itself", as Kolibri's step does (`docs/kolibri.md` section 13: the id a step chose is carried into the next, and a request of N steps is N tokens). Here the PLE stands between two tokens: its rows are named by a hash in 64-bit integers of the last three ids, which a device of float32 does not compute, and they are read from 11.5 GB that section 4 keeps in the file. So **the host is between every two tokens**: it takes the id the step answered, and gives the next step that id and the 2,048 values of its n-gram rows. What is on the device is the embedding row by the id and the arg max.

| | how |
|---|---|
| a request | `1 ID E0 ... E2047`: one step on the id `ID`, whose n-gram rows are the 2,048 values. They are the session's `input` numbers, as text |
| the embedding row | the file's BF16 matrix as f16 (`emb.f16`, 248,320 rows of 2,048: 1.0 GB) **[measured: 210,734 of its 508,559,360 values are not exact in f16, each under 7.6e-6 and off by at most 3e-8; the others are the file's]**, a `table` of 248,320 blocks picked `by` the id; **`emb_streams`**, new: an f16 row to four f32 rows, the four streams |
| the PLE's rows | `copy_rows` of 2,048 from the request, read by the key's and the value's products where Q4 read a run's table |
| the arg max | Kolibri's five programs (`samp_max`, `samp_gmax`, `amax_cand`, the two again) and `amax_id` with `v1 = V`: the first of equal maxima, as an id from 0. `rank.f32` (`V - j` at column `j`) and `zmk.f32` (zeros) are the host's |
| the answer | the id |

* **A request's text carries a float32 to the bit.** Measured before the design: 81,920 values (random bit patterns, and 2,048 of the n-gram rows' shape: a code, a scale and a shard's scale multiplied) written with 9 digits, through a CPU session's `input` and its answer: every one comes back with its bits, the negative zeros too. The host writes its values with `fmt.float_into` of the f32's double, which is exact. A request is about 25 KB.
* **`models/qwen4_step.model` with `GEN=1`**; `GEN=0` is section 12's teacher-forced step, unchanged. The angles and the mask stay tables of a run (`qwen4_gpu tables`, as many steps as positions): Q7 replaces them.
* **The host**: `qwen4_gpu layers` also writes `emb.f16`, `rank.f32` and `zmk.f32`. **`qwen4_gpu drive <store> <manifest> <new> <out> <id> ...`** speaks to a session on its standard output and input: a request for each id of the prompt, then one for each id answered, until `<new>` ids were answered or one of them is the end token (`config.json`'s `eos_token_id`, 248044, which is also where the PLE's text starts again; `generation_config.json` names a second, 248046, the end of a turn of the chat template, and that one is Q7's); the ids go to the file `<out>`, since the standard output is the session's. An answer that is not one whole number under the vocabulary is a refusal. The hash and the rows are section 12's code, moved to a function that `run` and `drive` both call. Two programs and two pipes, joined by a shell: the server of Q7 will hold the session in its own process, as `cancho-gpu-kolibri` does, and this stage does not build that.
* **The tokenizer is `cancho-gpu tokenize`**, on the store's `tokenizer-compat/tokenizer.json`. **Measured before the design**: "The capital of France is" gives `760 6511 314 9338 369`, the reference's five ids (which were Ollama's tokenizer's).
* **Done when**, on the Metal GPU: from the reference's 5 ids, greedy, **the 8 ids the reference chose**, then more, detokenized, beside Ollama's text of section 2.2 (24 tokens); the tokenizer's ids for the two other prompts of section 8 are the reference's; and the time a token with the host between, beside section 12's 29.6 ms without.
* **In the gate**: `tests/qwen4_step.sh` drives the toy model on the CPU session from four ids, one of them the end token, for three more; awk, teacher-forced on the ids that came out, must have each as its arg max, and the last step's logits within 1e-4 (`SAVE=1`) **[as built: four more, and every step's logits, which the step answers after its id with `ANS=1`; no checkpoint]**. Mutants of the model file and of `emb_streams`; refusals of `drive`.

**What was measured**, on the Metal session, `drive` and the session joined by a shell's pipe and a named one, the ids by `cancho-gpu tokenize` and the text by `cancho-gpu detokenize`:

| | |
|---|---|
| "The capital of France is", 5 ids, 24 new | **the reference's 24 ids** (section 8's `run-paris`), the 21st too, where the reference's best two are 0.084 apart: " Paris. The capital of France is not London. Therefore, the capital of France is not London.\nThis is an" |
| "Berlin ist die Hauptstadt von Deutschland. Die Stadt liegt an der Spree und hat", 16 ids, 24 new | **the reference's 24 ids** (`run-berlin`): " rund 3,4 Millionen Einwohner. Berlin ist ein wichtiges Zentrum für Politik, Kultur und Wirtschaft. Die Stadt ist" |
| the tokenizer on both prompts | the reference's 5 and 16 ids |
| the same prompt, 220 new | German prose on Berlin with headings; at the 37th new token four Chinese characters ("多元文化") where a German word was due, then German again. Greedy and raw, no template; the reference was not run that far, so whether it does the same is not known |
| a token, the host between | **37 ms** (36.6 and 38.2: a run of 220 new ids against one of 20), 27 tokens a second, beside section 12's 29.6 ms and Ollama's 43.7 tokens a second |
| of which the host | 4.9 ms (`drive` alone, its answers from a file) |
| and the session | 32.2 ms (the same requests from a file) |

* **Every time here was taken while a gate ran on the same machine** (a load of 11 on 16 cores), and at up to 236 positions where section 12 had 51. They say where the time is, not what it is on an idle machine.
* **The host's 4.9 ms are 16 rows found by their shard's name and read by three reads each, and 2,048 numbers written with 17 digits**: a request is 38.8 KB, not the 25 KB the design reckoned from 9 digits (`fmt.float_into` writes the double's shortest form, which for an f32's value is up to 17). Nothing of it is tuned. Q7 holds the session in the host's process and can do without the text.
* **Mutants on the real model**, by hand, 5 of the model file, each changing the 8 ids: the head's rows where the embedding is read; the PLE's value, and its key, from layer 0's mixed row and not the request's rows; the id from 1; the candidates every chunk's own maximum.
* **In the gate**, `tests/qwen4_step.sh` (the CPU session, the toy model; 55 lines of `ok`, 40 s): from `60 2 5 33` (5 is the toy's end token) the four new ids `22 47 58 19`; awk, teacher-forced on the eight, has every answered id as the first of its largest logits (by 0.012 at least) and the 64 logits of each of seven steps within 1e-4. 7 mutants (6 of the model file, 1 of `emb_streams`). `drive`'s own count is held with answers that no model gave: it stops at the end token and at the count asked, and does not run the last id. 10 more refusals (25 in all).
* **The test was too weak at first, as `docs/kolibri.md` section 13's was**: from the teacher-forced run's first four ids the toy answers `22 22 22`, which says little of an id fed back. The prompt is now one whose four new ids differ, and the test fails if they are one id.
* **A mutant that was none as first written**: "the last of equal maxima" by another layer's ascending table for the ranks. The toy has no equal maxima; what the table does is mirror the id. It is counted as what it is, the ranks growing with the column.
* **Mutants of the host**, by hand: 21 of 21 killed by `tests/qwen4_step.sh` (7 of the PLE's rows, 2 of `run`, 10 of `drive`, 2 of `layers`). The first run had 22 and two lived. One was no mutant: `drive` asked twice whether the count was reached, and the second question is gone. The other, a fraction taken as an id, was refused one step late with the same rule; the test now reads the step in the refusal.
* **Not done, and not claimed:**
  * The sampler (Q5b): the file's defaults are temperature 1, the 20 largest, top-p 0.95, and Kolibri's kernels for it are section 14 of `docs/kolibri.md`.
  * The chat template and the second end token; a command; the session in the host's process (Q7). Today a run is three programs joined by hand.
  * The angles and the mask are still tables of a run: 256 positions here.
  * `tests/qwen4_gpu.cho` is 1,903 lines of the 2,000 a file may have. The next thing it needs splits it.
  * `emb_streams` is held in the toy model, with a mutant, and not alone against a float64 reference. Nothing ran on NVIDIA or AMD hardware. The time on an idle machine.

## 14. Q7a: the server, and its place behind the front

**The design, before the code.** Section 5 put the server last, after the sampler and the indexer. It comes before them here: what was asked for is the model answering in cancho-gpu's server, a greedy model of 2,048 positions already answers a conversation, and the sampler (Q5b) and the indexer (Q6) then change the session's file and nothing of the server. So this stage is **greedy, and at most 2,048 positions**, both said in its answers' refusals and not hidden.

**The shape is Kolibri's** (`docs/kolibri.md` section 18), and what it is behind is `docs/one-server.md`'s front:

* **`cancho-gpu-qwen4 <store> <manifest> <session file> [flags] [NAME=value ...]`** holds a session of `models/qwen4_step.model` with `GEN=1` in its own process (`device/msession.cho`, as `cancho-gpu-kolibri` does) and listens; **`cancho-gpu-qwen4-cpu`** is the same on the CPU session, which the gate runs. The server's logic (`qwen4/qserve.cho`) is a machine that says the next line for the session and takes the id it answers. The HTTP of `kolibri/kserve.cho` (reading a request, the head before the model runs, the chunked body) is used as it is, by its name.
* **The host between the tokens is now the server.** Section 13's `drive` was a second program on a pipe; here the request's line (`1 ID` and the 2,048 values) is built in the server and given to the session in the same process. It is still text: the session's `ask` takes a line. What the text costs is measured, not assumed.
* **The store's reader moves to a module, `qwen4/qstore.cho`**: the manifest, a tensor's record, a read checked against its length, the config, the PLE's hash and rows. `tests/qwen4_gpu.cho` (1,903 lines of 2,000) and the server both use it.
* **The routes**: `POST /v1/chat/completions` (`system`, `user` and `assistant` messages; no stream; `tools` refused), `POST /api/generate` (`prompt`, `system`, `raw`), `GET /health`, `GET /v1/models`, `GET /api/tags`. One request at a time. `--loopback` for the front's runner.
* **The template** (`qwen4/qchat.cho`). The store has no template: Ollama names a renderer of its own (`"renderer": "qwen4"` in the manifest's config) and `tokenizer_config.json` carries none. **What this is held to is Ollama's rendering**, asked of Ollama 0.40.21 with `_debug_render_only` and recorded (`golden/qwen4_chat/`): a first `system` turn "Reasoning effort is set to off." (or `low`, `high`); each message as `<|im_start|>ROLE\nTEXT<|im_end|>\n`, an assistant's as `<think>REASONING</think>TEXT`; then `<|im_start|>assistant\n<think>`, closed at once (`</think>`) when reasoning is off. **[open]**: whether Ollama's renderer is the model's own template; the model's repository was not read for one.
* **Reasoning is off unless asked** (`think`, `reasoning_effort`), as Kolibri's server and for the same client. With it, what is before `</think>` is `reasoning_content` (`thinking` for `/api/generate`).
* **Measured before the design**: the rendered prompt of one user message "Hello", reasoning off, is 24 ids by `cancho-gpu tokenize` (the template's marks each one id) and 24 by Ollama's count; section 13's pipe continues those ids, greedy, with **"Hey! What's up?" and the end of the turn**, which is Ollama's answer to the same request at temperature 0.
* **The end tokens** are `generation_config.json`'s two: 248046, the end of a turn, and 248044.
* **The prefix kept, and what is not.** The server remembers the ids its session ran. A request whose ids begin with all of them goes on from there: a conversation that grows by a turn reads only the new turn. **Any other request starts the session again**, and reads its whole prompt at a token a step (30 ms each: a prompt of 1,000 tokens is half a minute). Going back to a position in the middle is not built: a gated-delta layer's state is the last position's, and a copy of it would have to be kept (`docs/serving.md` section 7 does that for Qwen3.8-27B). Nor is a pass of several prompt tokens a step (`docs/kolibri.md` section 20).
* **Starting again** is `seek 0` after the carried states are read again from their files of zeros. **Measured before the design, on the real model**: six steps, then `reload` of the 61 carried states (a convolution's rows and a delta state for each of the 30 gated-delta layers, and the PLE's convolution) and `seek 0`, then the same six requests: the same six ids; with `seek 0` alone, other ids. The states are found from the session's `carry` directives, not listed by name. The CPU session takes no `reload` (`docs/resident.md` section 29). ~~so `cancho-gpu-qwen4-cpu` opens its session again instead~~ **Corrected in place**: it does not open its session again. `cancho-gpu-qwen4-cpu` copies the carried states' values when its session is loaded and puts the copy back (`qserve.carried`, `qserve.uncarry`), then `seek 0`: a session opened again would read the store's weights again. The Metal server sends each carried state's file again (`msession.recarry`). The gate holds the server's decision to start again and its effect on the CPU session; the Metal session's is held by hand (below).
* **The angles and the mask** stay tables, of 2,048 positions (a mask of 16.8 MB). That is the context: a prompt that does not fit is a 400, and `max_tokens` is cut to the room left.
* **Sampling: none.** `temperature`, `top_p`, `top_k` and `seed` are read past. An answer is the arg max's. The file's defaults (temperature 1, the 20 largest, top-p 0.95) are Q5b's.
* **`scripts/qwen4-serve`** writes the weights as the device reads them on the first run (23.4 GB, section 12), the tables of positions, takes the GPU's lock (`docs/one-server-media.md` section 7) and starts the server; **`front/runners/qwen4`** is the front's runner; ~~**`scripts/qwen4 TEXT`** asks a server it starts for one answer and ends it~~ **corrected in place: not built.** One answer is one `curl` to the server, and a command that starts a server of 23 GB for one answer is not what was asked for.
* **Done when**, on the Metal GPU: a chat request through the front answers Ollama's greedy text for the same messages (to the first close call, as section 8) (**false as written, corrected below**: Ollama parts from the reference too, by more than a close call); a second turn of the same conversation reads only its new tokens (counted); a request that does not continue the last starts again and answers what a fresh server answers; the time to the first token and a token, beside section 13's.
* **In the gate** (`tests/qwen4_serve.sh`, no model, no GPU): `cancho-gpu-qwen4-cpu` on a store written for the test (a config, a PLE's table, a tokenizer) and a session file that is no model but whose answer depends on the id, the n-gram rows and a carried sum, so that a wrong row, a state not started again or a prefix wrongly kept each change an answer; the template against the recorded renderings; the refusals, each with its code.

**Measured [2026-12-05, M4 Max, Metal, through `cancho-gpu-front` with `--model qwen4:35b-a3b qwen4 18530`, 2,048 positions; the machine was running a gate beside it, so the times are upper bounds and not the model's].**

* **It answers.** "Hello", reasoning off: "Hey! What's up?", Ollama's answer; the first request 8.0 s with the runner's start (the weights as the device reads them were already written). A second turn of the same conversation kept 30 of its 47 prompt tokens. `/api/generate` with `think: "low"` gives `thinking` and `response` apart; a last assistant's message is continued.
* **A request that does not continue the last** answers what a fresh server answers: the sky question (45 prompt tokens, 107 new) asked first of a new server and asked after another conversation, the same text.
* **Against Ollama at temperature 0, the answers part, and it is Ollama that parts from the reference.** The sky answer is Ollama's for 27 words and then " wavelengths" where Ollama says " ones"; the second turn of the colours conversation parts at its first token ("Red" here, "It" there); 17 times 23 with reasoning low has the same reasoning and parts in the content (" check" here, " see" there). The margins here at those three steps: 0.78 (28.71 over 27.93), 0.71 (23.23 over 22.52) and 0.18. The claim above ("to the first close call") is **false for two of the three**: 0.78 and 0.71 are larger than any difference section 8 measured (0.406). So the colours prompt (47 ids) was given to section 8's reference: its three largest logits are 23.230, 22.523 and 22.419 for "Red", "It" and "Dep", and the server's are 23.2303, 22.5228 and 22.4192. **The server is the reference's.** Ollama's three largest are the same three tokens in another order ("It", "Dep", "Red", with "Red" 0.5 to 0.75 under "It"), and two runs of the same request in Ollama differ from each other by 0.3. **[open]** what in Ollama's arithmetic moves a logit by more than 1: not looked for. What is held is the reference, not Ollama's text.
* **The context.** A prompt of 1,890 tokens (180 priced items, and which price is item 3's) answers "21", which is right, in 72.6 s: 38 ms a prompt token with the gate beside it. A prompt of 4,287 tokens is a 400 in 13 ms that names both numbers.
* **The same request twice reads its prompt twice** (the 1,890 tokens again: 69.4 s, 0 kept). It follows from the rule above (the session has also run the answer, and going back is not built), but it is the case a client that asks again meets first, and it is not good: a copy of the carried states at the prompt's end would make it free. Not built.
* **Time a token**: 36 ms a step with the gate running, where Ollama took 11 to 16 ms. ~~Section 13's time on an idle machine was not measured again here. **[open]**~~ **Measured since, the machine idle, through the front**: the sky answer, 151 steps in 5,185 ms, **34 ms a step**; the prompt of 1,890 tokens, 1,891 steps in 59.7 s, **32 ms a step**; the first request of a new front, with the runner's start, 5.8 s. Two to three times Ollama's time a token.
* **The gate**: `tests/qwen4_serve.sh`, 119 `ok` lines in 8 sections; the 22 recorded renderings are `tests/qwen4_chat/` (the requests) and `golden/qwen4_chat/` (Ollama's renderings); **47 of 47 mutants of the server killed** (`qwen4/qserve.cho`, `qwen4/qchat.cho`, the CPU main). Two survived the first run and each was a hole in the test, not an equivalent: a prompt of one id more than the positions (the test's long prompt was two over; it now holds the edge from both sides), and a restart that puts back a copy of nothing (the test's carried sum started at 0, as the copy of nothing does; it now starts at 3).
* **Found by running the real model, and not by the test's store**: reading the 20 PLE shards' headers filled the host's pool of bytes at the 19th (`cannot read the blob`); `ple_open` now keeps a blob's path and gives the rest back at each shard. The test's store has 2 shards.
* **Not done**: a stream (`stream: true` is refused), tools, sampling (Q5b), more than 2,048 positions (Q6), several prompt tokens a step, NVIDIA or AMD hardware.

## 15. Q5b: the sampler

**The design, before the code.** The file's defaults (`generation_config.json`): temperature 1, the 20 largest, top-p 0.95. Kolibri's sampler (`docs/kolibri.md` section 14) is all on the device, and its temperature, its k and its p are constants of the session file: a server whose clients each send their own could not use it without a session a setting. So here **the device gathers and the server draws**:

* **The device's part is Kolibri's first three programs, as they are**: the V / 64 = 3,880 chunk maxima (`samp_max`, there already for the arg max), their places (`rank_idx`), the KC first as a matrix (`rank_onehot`) and its product with the logits (`gather_chunks`, with `invt` 1: a one times a value plus zeros is that value, exactly). **KC = 64**: 4,096 candidates and the 64 chunks' numbers are the step's second and third answers, after the arg max's id, with `CAND=1`. The k largest entries lie in the k chunks with the largest maxima (section 14 there), so **any k up to 64 is exact**, and a `top_k` over 64 is refused and not cut.
* **The answers are not text.** A session's answers are decoded into the caller's floats (`session.ask`, `msession.ask`): the server reads the 4,160 numbers where they are. `session.answer_at` says where; nothing else of the session changes.
* **The server's part** (`qwen4/qdraw.cho`), in the host's floats (64 bits), for a step that chooses:
  1. `y = candidate / temperature`;
  2. the k largest kept, an entry equal to the k-th with them;
  3. of what is kept, ordered from the largest (equal ones by id), the shortest beginning whose softmax mass is at least `top_p`;
  4. one uniform number `u` of 24 bits a step (`kolibri/kdraw.cho`'s generator, from the request's `seed`, or the request's number when it gives none): the first entry in that order whose running mass is over `u` times the kept mass.
  This is the Hugging Face order (temperature, k, p). **Not Hugging Face's, said before it is measured**: ties at the top-p edge are taken in id order, and the stream of draws is this sampler's own. So what it is held to is this definition in another program's float64 (awk's in the gate), not `torch.multinomial`.
* **Greedy is the device's arg max, unchanged**: `temperature` 0 (or `top_k` 1) takes the first answer, as section 14 did. So every answer of section 14's gate stays what it was.
* **The request's settings**: `temperature`, `top_p`, `top_k`, `seed` (at the top of an OpenAI request; in `options` for `/api/generate`). What a request does not give is the file's. Refused with a 400: a negative temperature, `top_p` not in (0, 1], `top_k` not in 1 .. 64. A request with no `seed` draws from one made of the second it came in and its number: two such requests are not the same answer, and none can be asked for again.
* **A session file that gathers no candidates** (one answer) makes a greedy server, as section 14's: it says so when it starts, and the settings are read past. The gate's first seven sections run on such a session, untouched.
* **Done when**: on the real model, the candidates are the logits' (with `ANS=1`, the 20 largest of the V logits and of the candidates, the same ids and values, at every step of a run); a seeded request answers the same text twice and another seed another text; temperature 0 answers section 14's text; the time a step with the gather, beside 34 ms.
* **In the gate**: `tests/qwen4_serve.sh` gets a session with candidates (two chunks a step **[four, as built]**, from a table) and awk's sampler beside it, id by id; the refusals; `tests/qwen4_step.sh` runs the toy model with `CAND=1` and holds the candidates against the logits it saves **[its logits answered, as built; and its vocabulary is one chunk, so it holds the wiring and not which chunks are gathered: see below]**.

**Measured [2026-12-05, M4 Max, Metal, `scripts/qwen4-serve`, the machine idle].**

* **The candidates are the logits'.** `models/qwen4_step.model` with `GEN=1 CAND=1 ANS=1` on the real model, 52 steps (the colours conversation of section 14 and six new ids): at every step the 4,096 candidates are, bit for bit, the logits at the ids their bases name; the 64 chunks are the 64 with the largest maxima of the 3,880; no id twice; the candidates' 64 largest are the logits' 64 largest in the same order; and the first of them is the id the arg max answers. **52 of 52.**
* **A seed is an answer.** "Write one sentence about the sea.", the file's settings: seed 7 twice, the same sentence ("The sea exhales its salt wind across the rocks, restless and older than any name we gave it."); seed 8, another; `temperature: 0`, a third, the same with any seed. The sky question of section 14 with `temperature: 0` is section 14's text, to the letter; at the file's settings it is another text of 111 tokens.
* **The gather costs nothing that shows.** The sky question at temperature 0 with the gather running: 151 steps in 5,182 ms, where section 14 measured 5,185 ms without it. Drawing: 155 steps in 5,579 ms, **36 ms a step**, and 51 steps in 1,655 ms, 32 ms.
* **The draw is the definition's**, which is the claim, and not Hugging Face's or Ollama's stream. `tests/qwen4_draw.sh` (23 checks): the edges each with the id it must give and why (a mass exactly at top-p, a number exactly at a running mass, equal entries in chunks that come in another order than their ids, an entry equal to the k-th, logits under 0, the last bit of a uniform number), then 60 draws on generated candidates against awk's draw. `tests/qwen4_serve.sh`, section 9 (39 checks more, 158 in all): the server on a session that answers four chunks of candidates a step, awk drawing beside it id by id across seeds, temperatures, k, top-p, the file's settings and both routes; the refusals; four stores and a session it does not start on.
* **44 of 44 mutants killed** (17 of the draw, 26 of the server, 1 of the store's reader). **Nine survived the first run**, and what each said: five were edges the server test's session never reaches (one fewer than k kept when the logits are negative; top-p taking one entry more at an exact edge; the draw at a running mass's exact edge; a uniform number of 23 bits; equal entries in any order), which is why the draw has a test of its own now; two were statements that did nothing (the request's temperature and top-p set twice), and are gone; two were holes in the server test (the line a greedy server says; a file's `temperature` that is `true`).
* **In the gate also**: `tests/qwen4_step.sh` runs the toy model with `CAND=1` (57 checks): every step answers its chunk's base and 64 candidates that are its logits, and the ids are the run's without; a mutant that gathers from the arg max's ranks is killed. **What that does not hold**: the toy's vocabulary is one chunk of 64, so which chunks are gathered of many is held by the kernels' own cases (`rank_idx`, `rank_onehot`, `gather_chunks`, `docs/kolibri.md` section 14) and, on this model, by the 52 steps above, by hand. The three kernels at this model's sizes are in `tests/cases.txt`, and pass both emulators.
* **The two tables the gather reads** (`ciota.f32`, `cslot.f32`: 3,880 and 64 numbers) are written by `qwen4_gpu tables` with the run's angles, not by `layers`: the 23.4 GB of weights already written are not written again.
* **Not done**: the bound against a reference's sampler on the reference's logits (Kolibri's section 14 did that; here the candidates are held to the device's own logits, and those to the reference in section 12); a repetition or presence penalty (`repeat_penalty`, `presence_penalty`, `frequency_penalty` are read past, and the file names none); `min_p`; a `top_k` over 64; a stream; Q6.

## 16. Toward Ollama's speed: where a step goes, and the stages (design, 2026-12-05)

**Ollama on this machine, measured again** (`qwen4:35b-a3b-nvfp4`, temperature 0, `think: false`, six answers of 300 tokens to three prompts; the CPU was busy with another project's long jobs, the GPU was not): **68 to 83 tokens a second** generating, 12.0 to 14.7 ms a token; a prompt of 1,890 tokens read in 2.16 s, **875 tokens a second**. Here: 35.2 ms a step (28 tokens a second) and a prompt at a step a token, so the same 30 tokens a second reading. Generating is 2.4 to 2.9 times Ollama's time; reading a prompt is 29 times. (Section 4's 43.7 for Ollama is corrected by this.)

**Where a step goes [measured, `models/qwen4_step.model`, `GEN=1`, the Metal session, a request a step]**, as `docs/qwen35.md` section 5 measured Qwen3.8's:

| | ms a step |
|---|---|
| a step (129 new tokens less 1, twice: 35.1 and 35.4) | **35.2** |
| every kernel a no-op (`CANCHOGPU_NOOP=`): the launches, their barriers, the waits, the host between | **16.1** |
| serial dispatch (`CANCHOGPU_SERIAL=1`) | 42.4 |
| the kernels' GPU time, each launch alone (`CANCHOGPU_PROFILE=2`, 33 steps; overstates small kernels by their launch) | 29.2, over **2,643 launches** |

* **A step waits 41 times.** Each layer's experts are tables picked `by M<i>pk.idx`, so the session commits what it has encoded, waits for the router, reads its eight ids back and binds the experts' blocks (`device/msession.cho`): 40 waits, and one for the embedding's row. While the host binds, the GPU has nothing. Kolibri had the same, 48 waits, and section 26 of `docs/kolibri.md` removed them: **its step went from 27.3 to 19.8 ms**.
* **The MLP half is 48 launches a layer, 32 of them the experts**: for each of eight, its gate and up product, the activation, its down product, its weighted sum.
* **A step reads about 5.6 GB**, from the profile's shapes: the experts' NVFP4 0.57 GB; the MXFP8 matrices widened to f16 when they were written, and the BF16 ones, 4.2 GB (the head 1.0 GB of it); the full-attention layers' query, key and value products in **f32**, 0.9 GB. At the chip's 546 GB/s that is 10.3 ms. As the store holds them (a byte a value and a scale a 32 for MXFP8), about 2.9 GB, 5.3 ms. Ollama's 12 to 14.7 ms is consistent with reading them as stored.
* **The biggest kernels by GPU time a step**: the experts' gate and up 3.2 ms and down 2.3 (640 launches), the gated-delta layers' input product (8,192 x 2,048 f16) 2.2, the head 2.0, the hyper-connections' products 3.0, the full layers' f32 query 1.3.

**The stages**, each its own PR, each measured as the table above is, in this order because each one's gain is measured and the next one's is not yet:

* **P1. The experts picked in the kernel, eight a launch** (Kolibri section 26 with NVFP4). `expert8_gu_fp4.chx`: the eight experts' gate and up products and the activation, the experts' matrices resident (all 256 of each layer, as the tables already were on the device), the eight read by `pick` from the router's `idx`. `expert8_down_fp4.chx`: their down products weighed by the router's weights and summed. Written by `scripts/gen-qwen4-kernels.sh`, as Kolibri's are, and held to it by the gate. **What it removes**: 40 of the 41 waits and 1,200 of the 2,643 launches (32 a layer become 2). **What it does not change**: the arithmetic (the same blocks, the same products; the sum of the eight in another order, so the last bits: held to the step before within 1e-5, and the ids on the real model the same). **Estimate, not a claim**: the no-op floor falls by more than Kolibri's 7.5 ms, since this step has more launches to lose; the step to about 25 ms.

  **P1 measured [2026-12-05, M4 Max, the lighthouse prompt, the same run as the table above; the CPU busy with the same other jobs]:**

  | | before P1 | P1 |
  |---|---|---|
  | a step | 35.2 ms | **23.5 to 25.3 ms** (40 to 43 tokens a second) |
  | every kernel a no-op | 16.1 ms | **5.9 ms** |
  | waits a step | 41 | 2 |
  | launches a step | 2,643 | 1,443 |
  | the kernels' GPU time, each launch alone | 29.2 ms | about 21.0 ms (the experts: gate and up 2.1, down 1.0, from 5.5) |

  The real model's answers are unchanged: the same 64 and 96 ids greedy, and the logits within 2.5e-5 of the step before's, of a largest logit of 39.8 (the eight experts summed in one kernel's order rather than eight launches'). The estimate held: the floor fell 10.2 ms, the step about 11. What is left is mostly the kernels' own time, which is P2's: 21 ms of GPU time against Ollama's 12 to 14.7 ms a token. The given-inputs test (`tests/given_emu.sh` section 4) runs both kernels on the emulators with eight of twelve experts, each other codes, and checks that a swapped pick swaps the rows and a changed last pick changes the sum, since the generated inputs of `tests/cases.txt` pick expert 0 eight times.
* **P2. The bytes as the store holds them.** An MXFP8 product that reads a byte a value and its block's scale (a new `dequant_mx8` beside `dequant_fp4`), for every MXFP8 matrix and the head; the f32 products of the full layers to it as well. 5.6 GB a step to about 2.9. Larger: a new operation of the kernel language in its three dialects and the interpreter.
  **P2 built [2026-12-05].** It took less than this bullet said:
  * **No new kernel form.** `dequant_mx8 q s g G` is `dequant_i8` (Kolibri's byte codes, `docs/kolibri.md` section 25) with the byte read as E4M3. Its operands, checks and lowering are `dequant_i8`'s, and so is its product, whose form for one row already ran at bandwidth: eight 8192 x 2048 products in one request take 0.340 ms of GPU time with byte codes and 0.535 ms with f16 (from the command buffer's clock, 400 requests, the median of the fastest tenth). A new operation, not a new path: the interpreter (`f32.e4m3`), the parser, the elaborator, the checker and the record of the split product.
  * **The decode is an f16 by its bits.** The seven low bits of an E4M3 byte, shifted up by 7, are the bits of an f16 whose value is the E4M3's divided by 256, subnormals included (f16's exponent bias is 15, E4M3's 7), and the sign moves to bit 15. So a code is a shift, an or and a conversion, and the 256 is taken once a group with its scale. The first form, `fp8_e4m3` (NVFP4's scale decoder, with a select for subnormals), took 0.451 ms for the eight products; this one 0.343, the byte codes' time. In the three dialects, `dialect.e4m3_256`; the CUDA emulator's header was given `__ushort_as_half`, which CUDA and HIP have.
  * **The host** writes a matrix NAME as NAME.q8 (the codes as they lie), NAME.s (each block's E8M0 scale as the f32 power of two it is) and NAME.g (1 a row): twelve matrices of a layer's kind (`hc.down`, `hc.up`, the shared expert's three, `la.qkv`, `la.z`, `la.out`, `fa.o`), the PLE's two, the mixer's two and the head. A code or a scale that is not a number is `qwen4-code`. `hc.inject` (4 rows) and the shared gate's row stay f16: `matvec_few_f16` reads them, and they are 64 KB a layer. `layers` takes 27 s.
  * **The f32 products of the full layers are not in it.** They are BF16 in the file, not MXFP8; this bullet was wrong to count them. Read as stored they need a BF16 load (a shift to f32, exact), a stage of its own: 0.75 GB a step to 0.38.
  * **Tests.** `tests/given_emu.sh` section 5: every E4M3 code that is a number, twice, under block scales from 2^-5 to 2^-17, on both emulators against the interpreter and against awk's own decode (a sign bit moved is caught). The same inputs on this machine's GPU (`cancho-gpu-metal-device run ... --in`): 3.8e-6 of a peak of 55.9 from the interpreter. Three cases and their goldens, three refusals (type, shape, lowering), and the toy layer, attention and step tests on the new files (a mutant that reads the codes as signed bytes is killed).

  **P2 measured [2026-12-05, M4 Max, the lighthouse prompt, 129 new tokens]:**

  | | P1 | P2 |
  |---|---|---|
  | the kernels' GPU time a step (the two command buffers' clock, steps 21 to 129) | 22.3 ms | **19.3 ms** |
  | bytes the products read a step (the MXFP8 matrices and the head) | 4.2 GB as f16 | 2.4 GB |
  | the step files | 23.4 GB | 21 GB |

  The ids are the same 129. The wall clock of a step is not in this table: during this measurement another project's tests held every CPU core (a load of 27 to 52), the host was starved, and both P1 and P2 took 87 to 101 ms a step by the clock, against P1's 23.5 to 25.3 on a quieter machine. It is measured again when the machine is quiet, and corrected here. The 3.0 ms saved is less than the bytes promise (1.8 GB at 500 GB/s is 3.6 ms); timed alone, the head reads its 0.57 GB at about 370 GB/s, under the 490 GB/s the 8,192-row products reach.

* **P3. Launches that do not depend on the one before run together.** The Metal session marks a launch that reads nothing written since the last barrier (`cgpu_overlap`), from the model file's links: Qwen3.8's runner did this by hand and Qwen3.8's step gained from it. For every model the session runs, not only this one.
  **P3 designed [2026-12-05].** The shim encodes with concurrent dispatch and puts a buffer barrier before every launch but the first of a command buffer, unless `cgpu_overlap` was called for it; nothing in `device/msession.cho` calls it, so the step's 1,443 launches run one after another. The session knows, for every launch, its buffers (linked parameters share one, a carry's group shares one, an alias puts an output in its root's) and which of them the kernel writes (`ir.param_writable`: the checker refuses a store to an `in`). So it keeps the buffers read and the buffers written since the last barrier, and a launch whose reads are none of the written ones and whose writes are none of either set is marked `cgpu_overlap`: it may run beside them. Any other launch keeps its barrier and the two sets start again from it. A barrier orders a launch after every dispatch before it, and the sets hold exactly the dispatches since the last one, so a launch marked to overlap has no read-after-write, write-after-read or write-after-write with anything it may run beside. Buffers are compared by handle, not by window, so two windows of one buffer (a table's blocks) count as the same buffer: safe, perhaps fewer overlaps. A wait (`cgpu_sync`, before a picked value or a chosen mask is read back) ends the command buffer, so the sets are emptied there too. For every model the Metal session runs, not only this one. `CANCHOGPU_SERIAL=1` and a new `CANCHOGPU_NO_OVERLAP=1` (the barrier every time, as now) are the controls. **Measured by**: the no-op floor and the GPU time a step against P2, and the same ids; and each model test of the gate that runs on the Metal session by hand.

  **P3 built and measured [2026-12-05, M4 Max, the lighthouse prompt, 129 new tokens, P2's files; the CPU busy as for P2].** `overlaps` in `device/msession.cho` as designed, and the shim's `CANCHOGPU_PROFILE` line now counts a command buffer's launches and barriers.

  | | P2 | P3 with `CANCHOGPU_NO_OVERLAP=1` | P3 |
  |---|---|---|---|
  | the kernels' GPU time a step (steps 21 to 129) | 17.8 ms | 18.1 ms | **16.7 ms** |
  | every kernel a no-op | 4.5 ms | | **4.0 ms** |
  | barriers in a step's command buffer of 1,442 launches | 1,441 | 1,441 | **1,097** |

  The ids are the same 129 in all three. P2's GPU time here is 17.8 ms where its own measurement above has 19.3: the two runs are an hour apart on a machine whose load went from 27 to 71, so only columns of one sitting are compared. 344 launches a step run beside the ones before them, and a step is 1.2 ms (7%) faster on the GPU. The other wait of a step, the embedding's row picked `by cur.y` and read back, is still there: a `pick` in a gather kernel, as P1 did for the experts, would remove it.
  `tests/overlap.sh`, in the gate: the Metal session built against the mock framework, whose `cgpu_overlap` now writes a line, runs six copies whose dependencies are known (independent, a read after a write, a read of what was written before the last barrier, a write after a read through a carry) twice; the marks are exactly the designed ones. `overlaps` answering true always or false always fails it (by hand).

* **P4. A prompt read several tokens a pass**, as Kolibri's passes of 16 (`docs/kolibri.md` section 20): the weights read once for the pass. This is the 29 times.
* **P5. Drafts by the model's own MTP head**, as Qwen3.8's (`docs/qwen35.md` section 5): more tokens a pass, once a pass is at its floor. Qwen3.8's speculative step is how it came to Ollama's tokens a second (43.6 against 45.5); a faster pass alone did not.

**What is not claimed**: that P1 to P5 reach Ollama's time; each stage measures what it gave, and this section is corrected in place by what they measure.

## 17. P4: a prompt several tokens a pass (design, 2026-12-05, written before the code; built, P4c measured: 3.2 times the steps)

A prompt is read a step a token: after P3, 16.7 ms of the GPU a token, about 55 tokens a second, where Ollama reads 875 (section 16). This section is the design of passes, after Kolibri's (`docs/kolibri.md` section 20), and what is different in Qwen4.

### 17.1 What a pass can save **[reckoned from section 16's P2 profile; not measured]**

A step's GPU time is, roughly: the experts 3.1 ms (eight a token, NVFP4: a pass does not share them), the products with MXFP8 and f32 weights 8 to 9 ms (their weights read once for a pass: shared), the small kernels, the attention, the recurrences and the waits the rest. A pass of 16 reckoned a token: the experts 3.1, the shared products 1 (their weights a sixteenth, the rows 8 a threadgroup at twice a row's cost, as Kolibri measured), the per-token kernels 2: **about 6 ms a token, 160 to 170 tokens a second, three times the steps and a fifth of Ollama.** Ollama's 875 reads an expert once for all the tokens of a long batch that chose it; at 16 tokens a pass 128 choices fall on about 100 of 256 experts, so grouping them saves little until a pass is hundreds of tokens. That is a stage after this one (17.5), not this one.

### 17.2 The design

**A pass is a second form of the step in the same session**, the phase `pass` of stride `PB` in `models/qwen4_step.model` with `PASS=1`, as Kolibri's: its programs take `PB` tokens where the step's take one, read the same resident weights and write the same caches and states. A prompt goes through passes while it has `PB` tokens and one more left, and through steps for the rest; its last token is always a step, which chooses the first new token. The session's phases (`src/phase.cho`, `docs/resident.md` section 35) are used as they are.

| | the step | the pass |
|---|---|---|
| the ids and the PLE's n-gram rows | a request's id and its `PE` numbers | `PB` ids and `PB` rows of `PE`; the embedding rows picked a token each |
| the hyper-connections, norms, residuals, gates, the rotary | kernels of one token's 4 streams | the same over `PB` tokens: kernels that take a token count where they take none today (`hc_mix4`, `hc_ret4`, `moe_soft`, `moe_rank`, `axpy_gate`, `gates`, `qkv_split2`, `attn_gate_q`, `emb_streams`, `ple_gate`) get a `_b` form, or an `r` where they have one. **[Corrected when built:]** `hc_norm` too (its weights are a stream's own, so an `r` of 4 `PB` would read `PB` copies), `gates` is Qwen3.5's `gates_rows`, and `attn_gate_q` and `emb_streams` need none (a pass picks its embedding rows a token at a time, as Kolibri's) |
| the MXFP8 products (twelve a layer kind, the PLE's two, the mixer's) | `matvec_mx8_rows` | **`matmul_mx8_pass`**: `PB` rows, 8 a threadgroup, the weights' tile as it is |
| the router, the full layers' q/k/v (f32) | `matvec_rows` | `matmul_rows_pass` (Kolibri's) |
| a token's eight experts | `expert8_gu_fp4`, `expert8_down_fp4` | the same two a token, reading row `b` and the picks of row `b`: written by `scripts/gen-qwen4-kernels.sh` for each `b` of `PB` |
| the gated-delta layer's convolution and state | `conv_step`, `delta_step1` on one token | **one launch over the pass's tokens, in order inside the kernel** (`conv_step_r`, `delta_step1_r`, as Qwen3.5's `delta_step16`, `docs/serving.md` section 8): the state read once, carried through the tokens, written once; the state is the step's buffer, which the pass names with `share` (17.2b) |
| the PLE's convolution over 9 rows | a window of 9 rows | the same, `conv_step_d3_r`, the 9 rows shared with the step |
| a full layer's new keys and values | `store` a block | `store` `PB` blocks (a roll written by both phases) |
| a full layer's attention | `attention_scores_ps`, `attention_stats`, `attention_pvl_p` | Kolibri's `_pb` forms, a third grid axis over the pass's rows; the mask `PB` rows over the cache for each first position (a `span` table) |
| the mixer, the head, the sampler | | not run: a prompt's token before the last chooses nothing |

**What a pass must equal.** After passes over a prefix the caches and states are the steps', to the order of the sums in the products. On the CPU session (the interpreter) that order is the steps' and a pass is the steps to the bit; on the GPU, the products sum 8 rows a threadgroup in another order. So the bound is Kolibri's: every step after a pass answers what it answers after steps, to the sums' order.

* **In the gate**: `tests/qwen4_step.sh` with `PB=4` on the toy model: 5 tokens as steps, and the same through every split into passes and steps; the streams after the last layer and the logits of every step after a pass against the steps', and the ids. Mutants of the kernels (a pass's row read from row 0, a recurrence out of order) and of the model file. Each new kernel with cases, goldens and the emulators.
* **By hand, on the Metal GPU**: the lighthouse prompt through passes and through steps, the next 64 ids greedy; a prompt's token's time at 2,000 positions.

### 17.2a `matmul_mx8_pass` measured **[2026-12-05, M4 Max; eight products of 8,192 x 2,048 in one request, the command buffer's clock, the fastest tenth of 400]**

| | eight products | a token |
|---|---|---|
| one row each (`matvec_mx8_rows`) | 0.303 ms | 0.303 ms |
| 16 rows, `bm` 1, 2, 4, 8, 16 rows a threadgroup | 2.59, 1.96, **1.75**, 3.21, 6.36 ms | 0.162, 0.123, **0.109**, 0.201, 0.397 ms |

* **The first form decoded a weight again for each row**: the byte codes had no form for several rows (`docs/kolibri.md` section 25 needed none), and the lazy expression, scales and all, ran once a row and a weight. The several-row form of `src/matmul.cho` now takes byte codes as it takes Q4_0's: a code decoded once for the rows (`code_of`), its group's scale, with MXFP8's 256, once a group. Before it, 16 rows at `bm` 8 took 3.26 ms; the form changed that little at 8 rows and made 4 rows the best.
* **2.8 times cheaper a token, where 17.1 reckoned 8.** Kolibri's Q4_0 pass took 8 rows at twice a row's cost; this one takes 4 rows at about 1.4 times and 8 at 2.6. A row of x is read a float at a time at every code, which Q4_0's form also does; with that, 17.1's shared products are about 3 ms a token, not 1, and a pass's token about 8 ms (about 125 tokens a second). Loading x four floats at a time and the codes four bytes at a time is the next thing to try in this form.
* Correct on this GPU with every E4M3 code against the interpreter (3.8e-6 of the peak, `cancho-gpu-metal-device run --in`), and on both emulators (`tests/given_emu.sh` section 5).

### 17.2b The states the two phases share **[2026-12-05: a correction of 17.2, found writing P4a]**

17.2 had the pass's convolutions and delta rule "carry the state in place". The session's phases do not allow it: `link`, `carry` and `alias` join two programs of one phase (`docs/resident.md` section 35), and a roll holds blocks the step stores *before* it reads them, where a state is read before it is written. Kolibri has no recurrence, so its pass needed none of this. Qwen4's state is 30 gated-delta layers' convolution windows (3 rows of 4 `NK` 128) and delta states (2 `NK` heads of 128 by 128), and the PLE's 9 rows; a pass must start from the step's and leave the step its own.

**New session directive `share P.PARAM Q.PARAM`** (`docs/resident.md` section 35.1): the parameter `Q.PARAM` of a program of one phase *is* the buffer of `P.PARAM`, a resident parameter of a program of another phase, its first value P's file. Each phase carries into its own: the step's `carry A.ns -> A.cs`, the pass's `carry PA.ns -> PA.cs` with `share A.cs PA.cs`, so what one leaves the other reads. On a device a carry is already one buffer for the output and its destination (the kernels are safe in place), so the share puts the pass's group in the step's buffer and nothing is copied; on the CPU session the two parameters are one stretch of the interpreter's memory, and the carry copies into it as it does now.

**The kernels**: one launch a layer for each of the three, over the pass's `PB` tokens in order, written for `PB` = 4 (the toy's) and 16 by `scripts/gen-qwen4-kernels.sh`: a token's output rows are the step's kernel's for that token, the state after the last token written once. The recurrence is the step's arithmetic in the step's order, so on the CPU session a pass's state is the steps' to the bit; on the GPU too, as the step's kernel's sums are per token.

**Built** `[2026-12-05]`: `share` in both sessions (`docs/resident.md` section 35.1) and `conv_step_rR`, `conv_step_d3_rR`, `delta_step1_rR` for R = 4 and 16. `tests/qwen4_rec.sh` (in the gate): 8 tokens through steps, through two passes, a pass then steps and steps then a pass, each kernel's every answer the same text as the steps' **on the CPU session and, by hand, on the Metal session**; four mutants of the generated kernels (a token's key read from the token before, the state written from the token before the last, a window one row early, a tap a row early) are killed. The model sizes' forms are cases with goldens, the R = 4 forms run on both emulators.

### 17.3 Slices

* **P4a. The kernels**: `matmul_mx8_pass`, the `_b` forms, the experts a token, each held to the interpreter and to the emulators; timed alone on the GPU at the model's sizes, which tests 17.1's reckoning of the shared products before the model file is written.
* **P4b. `share`** in both sessions with `tests/phase.sh`'s checks (17.2b), the recurrences over a pass's tokens, then **the phase** in `models/qwen4_step.model` and the toy model's test above. **Built [2026-12-05]**: the phase `pass` (`PASS=1`, `PB`, `PBM`), its programs the step's with a Q in front. `tests/qwen4_step.sh` with `PB=4` on the toy: a pass then a step, and a step then a pass, answer what the steps answer (the pass its 4 tokens' streams, the step its streams and logits), within 1e-4, **on the CPU session and, by hand, on the Metal session**; five mutants killed (each of the three shared states left unshared, every token taking token 0's experts, the values read from the keys' roll). Not yet tested: a pass with `GEN=1` (its ids and n-gram rows as a request's numbers), which P4c's host drives.
* **P4c. The host and the server**: `qwen4_gpu drive` and `qserve` send a prompt's tokens as passes while they can; the time of a prompt measured. **Built [2026-12-05]**: `qwen4_gpu drive-pass <store> <manifest> <pb> <new> <out> <id>...`, and the server, which takes `PB` from the session file's phase `pass` (none: every token a step, as before) and says so when it starts. While a pass of `PB` leaves one more of the prompt, the request is `pass 1`, the `PB` ids, then each token's `PE` n-gram values in token order; its answer is read and not used, and the n-grams start again after an end token inside a pass as between steps. A conversation that goes on from the last request reads its new tokens through passes from where the session is. In the gate: `tests/qwen4_step.sh` drives the toy model with `GEN=1` through a pass and through steps (the new ids and every step's id and logits the same, two mutants of the pass's request killed); `tests/qwen4_serve.sh` section 10 holds the server's lines to `drive-pass`'s byte for byte (an end token inside a pass among them), its answers to awk's, the prefix kept, a mutant of a pass whose state is its own killed, and refuses a pass of one token.
  * **Measured [2026-12-05, M4 Max, the Metal server with the `step2` weights, under a load average of 64 to 80 from two gates running]**: a raw prompt of 391 tokens and one new token, read twice. **Steps: 9.26 s and 9.19 s, 42.5 tokens a second. Passes of 16 (`PASS=1 PB=16 PBM=4`): 3.90 s the first time (the pass's pipelines made), 2.84 s the second: 138 tokens a second, 3.2 times the steps**, near 17.2a's reckoning of 125. The chosen token is the same, and the lighthouse chat's 64 greedy tokens (a prompt of 32: one pass and 15 steps) are the steps' text, byte for byte. Ollama reads 875 a second (section 16): what is left is 17.5's.

### 17.4 What it will not be

Faster for an answer's tokens (a step is a step: that is P5); a pass of another size than 16 measured; the experts shared between a pass's tokens.

### 17.5 After it

**An expert read once for the tokens that chose it.** With passes of hundreds of tokens, as Ollama reads a prompt, most of a layer's 256 experts are chosen several times and the experts' 3.1 ms a token falls toward the dense products' share. It needs a pass's tokens sorted by expert (a scan on the device) and products over a varying number of rows; a design of its own when P4 is measured.

## 18. Q6: the indexer, and a context of 32,768 positions (design, 2026-12-06, written before the code)

What it is for: the server stops at 2,048 positions (section 14), and a cancho task with the guide and five example files (the eval's condition B) is about 28,000 tokens. Past 2,051 positions a full-attention layer no longer attends to every key: its indexer chooses which. Ollama runs the indexer (its binary names a "QSA side cache", `indexer_k_raw` and a lightning indexer), so Ollama's greedy text past 2,051 tokens is a reference for it, as below.

### 18.1 What the indexer does **[read from transformers' `Qwen4MoeTextQSAIndexer`; the settings read from the store's `config.json`: `indexer_budget` 2048, `indexer_compress_ratio` 4, `indexer_n_heads` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128, `rope_theta` 1e7, `partial_rotary_factor` 0.25, `rms_norm_eps` 1e-6]**

At every token, prompt and answer alike, in each of the 10 full-attention layers (`i % 4 == 3`):

* **Projection.** `index_qk_proj`, 640 by 2,048 (BF16): 4 query heads of 128 and 1 key head of 128 from the layer's normed input row.
* **Query.** Each head through `q_layernorm` (RMSNorm over 128, weight `1 + w`), then rotated at the token's position: the first 64 of its 128 values, halves split (as the main attention's quarter of 256: the same 64 values of `rotary_dim`, so the same angles, and the step's `cos.f32` and `sin.f32` serve).
* **Keys, in groups of 4 positions.** The raw keys (before any norm) of positions `4g .. 4g + 3` averaged, then `k_layernorm` (RMSNorm, `1 + w`), then rotated at position `4g`, the group's first. Only complete groups have a key.
* **Score** of group `g` for the token at `p`: `sum over the 4 heads of relu(q . k_g) / sqrt(128)`. No softmax.
* **Choice.** The complete groups to `p` are `g < (p + 1) / 4`. With no more than 512 (= 2,048 / 4) of them, all; with more, the 512 with the largest scores (shared by the 16 heads of the main attention; a tie is unspecified, `torch.topk`). Always the **tail**, the positions `4 * ((p + 1) / 4) .. p` of the group not yet complete (0 to 3 of them, the token's own among them). A group the token itself completes is a candidate like any other.
* The main attention then attends, as now, to the positions of the chosen groups and the tail: at most 2,048 + 3 = 2,051 positions, which is why 2,051 was the bound.

### 18.2 The design

**The choice is the session's `choose`, with groups.** Kolibri's indexer (`docs/kolibri.md` sections 19.5 and 23) already has the session choose, from a layer's scores read back, the keys a layer attends to, and gather them (`gather_kv`) so that the attention reads that list and not the cache. Qwen4's differs in one way: it chooses groups. **`choose P.PARAM by Q.OUT TOP FIRST LAST index group G`**, new: `Q.OUT`'s row holds the scores of `n / G` groups; the groups that compete for repetition `j` are the complete ones, `(j + 1) / G` of them, chosen as `index` chooses entries now (`TOP`, `FIRST`, `LAST` counted in groups, everything while they are no more than `TOP + FIRST + LAST`); the list is each chosen group's `G` positions in rising order, then the tail `G * ((j + 1) / G) .. j`, then -1. The session refuses a `G` under 2, an `n` it does not divide, a scores row that is not `n / G` long, and a list's room under `G * (TOP + FIRST + LAST) + G - 1`, each with the rule tag of the `choose` refusals now. `src/choose.cho` gains `index_groups`, the existing `mask` run over the groups; the plain form is unchanged. Qwen4's use: `choose ... 512 0 0 index group 4`.

**The step's full-attention layer**, after `A${i}kp` and before the attention:

| program | kernel | what |
| --- | --- | --- |
| `A${i}iq` | `matvec_rows` 512 by 2,048 | the indexer's 4 query heads (the first 512 rows of `index_qk_proj`) |
| `A${i}in` | `rmsnorm_rows` r=4 n=128 | `q_layernorm` (the host writes `1 + w`) |
| `A${i}ir` | `rope` r=4 h=32 p=64 | the queries rotated, the step's tables |
| `A${i}ik` | `matvec_rows` 128 by 2,048 | its raw key (the last 128 rows) |
| store | `store A${i}ik.y IK$i $T` | the raw key into a roll of `T` positions, as the keys and values are now |
| `A${i}gk` | **`group_key4`**, new: t, d, eps | every group's key from the roll: rows `4g .. 4g + 3` averaged, normalised, times the weight (`1 + w`); `T / 4` rows. Recomputed whole each step: a group not yet complete gets a wrong key, which nothing reads (it is not a candidate) |
| `A${i}gr` | `rope_rows` m=T/4 r=1 h=32 p=64 | the group keys rotated, each at `4g`: `gcos.f32` and `gsin.f32`, `T / 4` rows the host writes once (residents, not tables of the run) |
| `A${i}is` | **`index_score_s`**, new: `index_score` with the scale a parameter (its literal is Kolibri's) | the `T / 4` group scores |
| `A${i}gv` | `gather_kv` t=T n=IK c=512 | the keys and values of the list, and its mask; `choose A${i}gv.ix by A${i}is.s 512 0 0 index group 4` |

and the attention reads the gathered `IK` rows: `attention_scores_ps` (t=IK, its mask `gv.mk`), `attention_stats` and `attention_pvl_p` (t=IK, the values `gv.vo`), all of which exist. `IK = (2,048 + 3 + 63) / 64 * 64 = 2,112`. **The `T`-by-`T` mask is gone**: no full layer reads `mask.f32` any more (the gated-delta layers never did), which is what lets `T` grow; at 32,768 positions it would have been 4 GiB.

**The pass** does the same for `PB` tokens: `matvec_rows` and `rmsnorm_rows` over `PB` rows, `rope_rows`, the `PB` raw keys stored, `group_key4` and `rope_rows` once (a row `j` of the pass only competes the groups complete to it, so a group the pass completes later is not seen early), **`index_score_bs`** (new, the `_b` form), `gather_kv` n = `PB * IK` with `choose` over `PB` rows, and **`attention_scores_pgs`** (new: `attention_scores_pg`, Kolibri's, with the scale a parameter) and `attention_pvl_pg` (exists).

(Written first as one product of 640 rows stored whole; built as two, so that the roll holds the key alone.)

**The host**: `qwen4_gpu layers` writes `a$i.fa.ixq.f32` (512 by 2,048) and `a$i.fa.ixk.f32` (128 by 2,048), `a$i.fa.iqn.f32` and `a$i.fa.ikn.f32` (`1 + w`); the weights directory has a `written` mark, so these come under a mark of their own (`indexed`), written by **`qwen4_gpu indexer`** into the existing directory without writing the rest again. `tables` writes `gcos.f32` and `gsin.f32`, and the mask only up to 4,096 positions (`models/qwen4_attn.model` still reads it); its bound goes from 4,096 positions to 65,536. The layout of the 640 rows, the queries first and then the key, was read from the modeling code (`index_qk_proj`'s output split as `[n_heads * head_dim, kv_heads * head_dim]`) before the host wrote them.

**The server**: `CTX` from the session file's `T` (32,768) and not a constant; **`POST /api/chat`**, Ollama's shape (`messages`, `options.num_predict` and `temperature`, `stream: false`), as Kolibri's server has it, because the eval's harness speaks it. Thinking stays off.

### 18.3 What it costs **[reckoned, not measured]**

* Memory at `T` = 32,768: the 10 layers' keys and values 1.34 GB (now 84 MB at 2,048), the indexer's raw keys 168 MB, group keys 42 MB, the pass's gathered keys and values 1.4 GB at `PB` 16; with the 23 GB of weights and the indexers' 52 MB, about 26 GB.
* A step: `group_key4` reads 16 MB a layer at 32,768 positions, about 0.4 ms for the 10 layers; the scores are 8,192 floats a layer read back, and the choice is the session's `kth` over them, 10 times a step and 160 times a pass. **The choice on the host is the cost most likely to matter**, measured at P4's prompt of 391 tokens and at 28,000.
* The attention reads at most 2,112 positions where it now reads `T`: past 2,112 positions a step's attention no longer grows.

### 18.4 How it is held

* **The choice**, `tests/choose.sh`: the group form against awk, on scores with ties at the edge and without; a repetition with no complete group, one under the budget, one over; the tail of 0 to 3; the five refusals. Mutants: the group the token completes left out; the tail left out.
* **The kernels**: `group_key4`, `index_score_s`, `index_score_bs` and `attention_scores_pgs` as cases with goldens, the small ones run on both emulators and the interpreter.
* **The toy** (`tests/qwen4_toy.sh` and `tests/qwen4_step.sh`): the awk reference gains the indexer, written from 18.1 and not from the kernels; the toy's budget is a constant of the model file (`ITOP`, 512 for the model), set so that its 13 tokens choose (a budget of 2 groups). Step and pass against awk, as now. Mutants: the queries not rotated, a group key of 3 rows, the key norm's weights, the first group taken besides the best. (This said "the scale left at Kolibri's" too: no test can see it, as every score scaled alike chooses the same groups. And the group keys left unrotated **survive the toy** [measured]: it chooses 1 group of 2 or 3, and their order did not change; the model's check past 2,051 positions is what holds the rotation.)
* **The model, under 2,051 positions**: the reference's prompts of sections 8 and 13 give the same tokens as before the change (the gather now lists every position; the mask path did the same with a mask).
* **The model, past 2,051 positions**: Ollama's greedy text on a long prompt (the eval's condition B, about 28,000 tokens, with a question), 64 tokens. **Done when** they are Ollama's, or the first difference is at a row whose two best logits are closer than 0.5 (stated now, before the run). Ollama's weights are NVFP4 where ours are the store's own, so a close call can go either way.
  **[measured, 2026-12-07]** This test cannot be passed or failed: **Ollama is not deterministic here.** The same request (24,242 tokens, greedy, `think` off) gave three different texts on three runs: one began "```cancho\nedition 6;", and two began "I'm not going to write this." and differed from each other at the 16th token. Its first token's two best are 0.375 apart ("I" at -0.79, "The" at -1.17), and "```" is its third (-1.92). Ours wrote "```cancho\nedition 5;". So the check was replaced by one with a single right answer (18.7).
* **Then** the eval: the 9 tasks under conditions A and B, as Ollama's run.

### 18.5 Slices

* **Q6a.** `choose ... group G` in both sessions and `tests/choose.sh`; the four kernels with their cases.
* **Q6b.** The model file (step and pass) and the toy against awk.
* **Q6c.** The host's weights and tables; the model's checks under and past 2,051 positions.
* **Q6d.** The server's `CTX` and `/api/chat`; the eval.

### 18.6 What it will not be

A faster choice than the host's (a top-k on the device is a design of its own, if 18.3's measure asks for it); MTP; images; a context past 65,536.

### 18.7 The needle **[measured, 2026-12-07, M4 Max, Metal, `step2` weights]**

A line, "Release note: this guide's release name is KESTREL-40NN.", was put at the start, a third of the way in and two thirds of the way in of the eval's condition-B system prompt (the guide and its five programs). Then came the question: "What is this guide's release name, as given in its release note? Reply with the name only." Greedy, 16 tokens, `think` off.

| | 574 tokens (the prompt's first 40 lines) | 24,172 tokens (all of it) |
|---|---|---|
| **Ollama** `qwen4-32k` (NVFP4, its QSA cache) | 3 of 3 | **0 of 3**: two say there is no release note, one says the name is "cancho" |
| **Ours** (this change) | 3 of 3 | **3 of 3** |

So the indexer reads what is two thirds back in a 24k prompt. Past 2,051 positions Ollama is not a reference: it misses what ours finds. **[not done]** The check under 2,051 positions against the tokens from before the change; the short needle is the only check at that size.

**Speed [measured]:** a prompt of 24,172 tokens, read from nothing, took 513, 573 and 718 s: 34 to 47 tokens a second, against 138 at 391 tokens (section 17) and Ollama's 24,242 in 17.8 s. 18.3 says where to look first: the choice on the host, 160 times a pass. **[Corrected, 2026-12-10, section 20: on an idle machine (load average 1.4) a prompt of 24,486 tokens is read in 250 s, 98 tokens a second, with the same server and passes of 16. The load of these three runs was not written down; the spread of 513 to 718 s says it was not constant. The 34 to 47 is the loaded machine's, not the program's.]**

**The eval [measured, 2026-12-07]:** the cancho repository's harness, unchanged, its nine tasks, up to three tries with the checker's refusal sent back, at temperature 0.2 with no seed sent (the harness's `ollama_chat`; written first as "greedy, seed 1", which it is not), through `/api/chat` on this server at 32,768 positions:

| | condition A (the guide) | condition B (the guide and five programs, about 24,000 tokens) |
|---|---|---|
| Ollama `qwen4-32k` | 0 of 9 | 0 of 9 |
| **Ours** | 0 of 9 | **2 of 9**: base64 on the first try, crc32 on the third |

Condition B is where the two differ, and it is the long one: what the needle shows, the eval shows too. A task took 13 to 60 minutes here; the system prompt is kept between requests (a later request read 12,250 of its 12,404 tokens from the cache), so most of the time is the generation: 1 to 2.4 new tokens a second over a whole task (word_freq under A, 5,611 tokens in 2,378 s; crc32 under B, 1,188 in 1,246 s).

### 18.8 Only the library each task needs **[measured, 2026-12-08, M4 Max, Metal, `step2` weights]**

The question: does Qwen4 fail because it does not know the library? Each task got a guide of its own: the guide's language (sections 0 to 6, 7.1, 7.2, 8 and 9 of `cancho agent-guidelines`), without section 7's tour of `std.json` and `std.http`, and in its place the `pub` signatures, with the comments above them, of the modules the task needs, read from the cancho repository's `std/`: `io`, `buffer` and `bytes` for every task, and `crc` (crc32) for crc32, `crypto` (sha256) for sha256, `hmac` and `crypto` for hmac_sha256, `vec` for sort_numbers, `map` and `vec` for word_freq. The modules were chosen knowing the task, so this is the most a library lookup could give, not one the model does. 12,000 to 14,000 tokens a task. The harness as in 18.7, unchanged (the guide given as `agent-guidelines`' output); with the five programs (condition B) a task's prompt was 26,500 to 28,700 tokens, and the server ran at 49,152 positions so that the third try fits.

| | the whole guide | each task's library |
|---|---|---|
| without the five programs | 0 of 9 (18.7) | **0 of 9** |
| with them | 2 of 9 (18.7) | **2 of 9**: crc32 on the third try, base64 on the second |

So the library is not what stops it: the programs it gets right are the same two, and without them none. **Why [measured, one answer]:** an answer to sha256 with the library and the programs, drawn again outside the harness (the same prompt, the server's own temperature of 1, seed 1, so not one of the run's answers), calls `crypto.sha256(buffer.bytes(t), digest)` as the signature says, reads the input and writes the digest, and is refused for two things of the language, not the library: a `match` on integer literals (`0 => ...`; `expected an identifier, found an integer literal`), and `io.write_all(io, ...)` with the `Io` itself where a borrow of it is wanted (`expected &!r Io, found Io`). With those two changed by hand (the digit read from `"0123456789abcdef"`, a `borrow mut io as &!o` around the writes) it builds and prints `abc`'s SHA-256. The checker's refusal, sent back twice, did not move it: several tasks' second and third answers are as long as their first, to the token (sort_numbers 1,109 and 1,109; csv_sum 1,455 and 1,455).

Every request read its prompt from nothing in 15 to 25 minutes (a task's guide is its own, so nothing is kept from the task before), and a task took 19 to 44 minutes; the machine was loaded by other work (load average 30 to 120).

## 19. P6: the indexer's choice on the device (design, 2026-12-10, written before the code)

What it is for: a prompt of 24,172 tokens is read at 34 to 47 tokens a second against 138 at 391 (18.7), and 18.3 named the choice on the host as the likely cost without measuring it. 18.6 left "a top-k on the device" to a design of its own if the measure asked for it. This is that design, and its first slice is the measure. (The prompted-by: a reading of `alesha-pro/llm.asm`, whose Qwen3.5 engine keeps its MoE router's top-8 of 256 on the GPU and runs a token as one submission with no host wait **[read: its `qwen35-moe/REPORT.md` and `host_graph.asm`]**. Its "Qwen4" has no indexer, so nothing of it carries over but the pattern.)

**[Corrected, 2026-12-10, section 20.]** The 34 to 47 was measured on a loaded machine: idle, the same prompt length is read at 98 tokens a second, so the "done when" of 19.4 already holds without this section. A sample of the server's stacks while it read a 24k prompt (20.3) puts the host's own work other than the n-gram table's reads, the choice included, at about 14 % of the main thread, under the 30 % that 19.2 asks for before P6b. That is not P6a's table (the sample does not separate the choice from the rest), so P6a is still the measure; but what it is expected to show is that P6b does not follow, and the next stage is section 20's.

### 19.1 What the session does now **[read: `device/msession.cho`, `src/session.cho` `choose_mask`, `src/choose.cho`]**

At each `choose` record, that is in each of the 10 full-attention layers, once a step and once a pass:

1. `metal.cgpu_sync`: everything encoded so far runs to the end, and the GPU then waits for the host.
2. The scores are read back: `PB * T / 4` numbers in a pass (at `T` = 32,768, 16 rows of 8,192), each decoded into the interpreter's memory (`devcodec.decode`).
3. Each row's choice, `choose.index_groups`: the 512 largest of its complete groups by a quickselect (`kth`), ties at the edge to the earliest, then the list of positions (`IK` = 2,112 numbers).
4. The list is encoded and sent (`devcodec.encode`, `cgpu_upload`), and the session goes on encoding.

So a pass of 16 tokens stops the GPU 10 times, and moves about 1.3 million numbers back and 0.34 million out through the host's codec at 32,768 positions. How much of a pass's 0.34 to 0.47 s this is has **not** been measured.

### 19.2 P6a: the measure first

`CANCHOGPU_PROFILE=1` makes `msession` add up, over a run, the wall time in four places: the wait in `cgpu_sync` at a choice, the read-back and decode, `choose_mask` itself, and the encode and upload. **[Measured otherwise, 2026-12-14, for passes of 128: 28.3.]** It prints the four, the number of choices, and the run's wall time at the end. The session's behaviour is unchanged (the toy's and the step's tests the same with and without it). Run on the needle prompt of 18.7 cut to 391, 4,096, 12,288 and 24,172 tokens, the machine otherwise idle as far as it can be (the load is printed with the table).

**Decision, stated now:** if the last three of the four (the host's own work: read-back, choice, send) are 30 % of the pass or more at 24,172 tokens, P6b follows. If not, this section is corrected in place with the table, and the next design looks at the GPU's time per program in a pass instead (Metal's GPU timestamps a program, as llm.asm's `PROFILE_QMD` does a kernel). The wait itself is not counted for the decision: P6b removes it as well, but it is time the GPU spends working, not the host.

### 19.3 P6b: the choice as kernels

The choice is the same function as `choose.index_groups` with `TOP` 512, `FIRST` and `LAST` 0, `G` 4, written as kernels of the pass and the step, so that the session has no `choose` record in Qwen4's model and nothing to wait for between the first layer and the logits. **The list it writes is the session's to the number** (groups rising, each group's 4 positions, the tail, then -1), so `gather_kv` and the attention are unchanged; only the wiring is: `link A${i}ix.ix -> A${i}gv.ix` where `choose A${i}gv.ix ...` is now.

Each row's position `j` comes from a new table of the run, `pos.f32` (`NS` rows of one number), as `cos.f32` does. The kernels, all `PB` rows a launch (1 in the step), `NG = T / 4` groups a row:

| kernel | what | from what the language has |
| --- | --- | --- |
| **`index_mask`** | `e_g = s_g` where `g < (j + 1) / 4` and `s_g` is a number, else -1; the groups' numbers `0 .. NG - 1` a table the host writes, as `rank_idx`'s are | `step`, loads |
| **`index_edge`** | each row's 512th largest `e`, exactly: `lo` and `hi` carried by a loop with `count(e >= lo) >= 512 > count(e >= hi)`, halved at the mean; when no number lies between them, `lo` is the edge. A row with fewer than 512 complete groups gets -0.5 (every complete group is above it) | `for ... with lo, hi`, `rowsum` of `step` |
| **`index_take`** | `take_g`: 1 where `e_g > edge`, or `e_g == edge` and the equal ones before `g` are fewer than `512 - count(e > edge)`; then `at_g`, the number of taken groups before `g` | prefix counts as products with a triangle of ones a chunk of 64, then over the chunks' totals (Kolibri's `gather_chunks` uses a product the same way) |
| **`index_list`** | slot `q` of `IK`: for `q < 4 * taken`, `4 g + q % 4` of the `g` with `at_g == q / 4`; then the tail `4 ((j + 1) / 4) ..  j`; then -1 | the one-hot sum of `rank_onehot`, a tile at a time, over the groups |

**The loop's length [reckoned]:** the scores are sums of `relu`, so a complete group's `e` is 0 or more and a masked one -1; the halving reaches two neighbouring floats from any interval inside [-1, 2^24] in under 190 steps, including an edge of exactly 0, which ties make common. So 192 steps, a constant of the kernel, and the case "edge 0 with ties" is one of its tests. A score larger than 2^24 is refused nowhere: the toy and the model are checked for it (the largest score of the 24,172-token prompt is printed in P6a).

**What it costs [reckoned]:** at `T` = 32,768, a row is 8,192 groups: `index_edge` 192 counts of 8,192, `index_list` 2,112 slots against 8,192 groups, both for 16 rows and 10 layers: about 3 billion simple operations a pass (0.25 in `index_edge`, 2.8 in `index_list`), against a pass of 0.34 s now. If P6a measures the GPU at less than that saves, `index_list` is the one to change (a scatter would be 8,192 writes a row; the language has a gather and no scatter, and adding one is its own design).

### 19.4 How it is held

* **The kernels against the session's choice**, a new `tests/index_choose.sh`: `choose.index_groups` (the interpreter, `src/choose.cho`) and the four kernels on both emulators and the interpreter, on random scores; on scores with a tie across the edge; with the edge at exactly 0 and 600 zeros; with a NaN; at `j` of 0 to 3 (no complete group); at fewer complete groups than 512 and at exactly 512; at every tail length. The lists must be equal, number for number.
* **Mutants**, each to be killed: the tie taken from the latest; `>=` for `>` in `index_take`; the loop at 32 steps (the edge-0 case); the tail left out; the group the token completes left out.
* **The toy and the step** (`tests/qwen4_toy.sh`, `tests/qwen4_step.sh`): the model file with the kernels in place of `choose` gives awk's tokens, as now.
* **The model:** under 2,051 positions, the tokens of sections 8 and 13 as before; past them, the needle of 18.7 (3 of 3 at 24,172 tokens) and the 64 tokens of 18.4's long prompt equal to the session's choice on the host, token for token (the same model and weights on both sides, so here there is a single right answer).
* **Done when** the above hold and the 24,172-token prompt is read faster than 47 tokens a second, measured three times. **[Corrected, section 20: an idle machine already reads it at 98; the bar, if P6b is built, is faster than that, on an idle machine, the load printed.]**

### 19.5 Slices

* **P6a.** The profile and its table (19.2); this section corrected with it.
* **P6b.** The four kernels with their cases, goldens and `tests/index_choose.sh`.
* **P6c.** The model file and `pos.f32`; the toy, the step, the needle and the speed.

### 19.6 What it will not be

Passes larger than 16 tokens (llm.asm's 512 a pass are the other lesson of that reading, and the larger change: a design of its own after this; **section 20 measured 32 and 64: no faster**); the step as one submission (the step still syncs for its logits and the sampler's draw); a choice of `FIRST` or `LAST` other than 0 on the device (Kolibri keeps the session's).

## 20. Passes of 32 and 64 tokens, measured: no faster; where a prompt's time goes (2026-12-10)

What was asked: whether a prompt is read faster in larger passes, as llm.asm's 512 (19.6). Measured before any design, on the Metal server of section 18 at 32,768 positions, the `step2` weights, an M4 Max otherwise idle (load average 1.4). Nothing here is committed but this text: the 32- and 64-token forms were a scratch model file and scratch kernels.

### 20.1 What a larger pass needed

* **The three recurrences** (`conv_step_r`, `conv_step_d3_r`, `delta_step1_r`): `scripts/gen-qwen4-kernels.sh` with `R` = 32 and 64. Its 4 and 16 are byte for byte the files in `tests/chx`.
* **`rows_cat${PB}` cannot go past 30 tokens on Metal.** It takes a buffer a token plus its output, and a Metal kernel binds 31. The scratch model built the 32 or 64 rows as `rows_cat16` a block of 16 and a new kernel that stacks the 2 or 4 blocks (3 or 5 buffers). The language has no link into a row of another program's output; `cgpu_arg_at` would do it, and only `table ... by` reaches it now.
* **The server's line for a pass is at most 1 MiB** (`qwen4/qserve.cho` `line_cap`): 64 bytes plus 28 a number for the id and the 2,048 PLE values of each token, so at most 18 tokens. It refuses more with `qwen4-session`. The scratch build had 8 MiB.

### 20.2 The times **[measured]**

`/api/generate`, raw, temperature 0, one new token. The first `N` lines of `docs/kolibri.md` under a first line of its own, so that no request begins with what the session ran before (a prompt that does goes on from there: the first table of this run read 24,452 tokens in 132 s for that reason, and is not used). One warm-up request; one run each. Tokens a second is the prompt's tokens over the request's wall time.

| tokens | 16 a pass | 32 a pass | 64 a pass |
|---|---|---|---|
| 683 | 131 | 122 | 125 |
| 2,565 | 112 | 112 | 119 |
| 11,906 | 98 | 103 | 107 |
| 24,486 | 98 | 106 | 105 |

**Within 10 % of each other at every length: a larger pass is not what limits a prompt.**

`CANCHOGPU_PROFILE=1`, a prompt of 2,539 tokens and 64 new: **16 a pass, 27.5 s, of which the GPU worked 16.6 s; 64 a pass, 26.2 s, of which 15.6 s.** The passes' own GPU time is **6.0 ms a token at 16 and 5.4 at 64**: the products whose weights a pass shares are a small part of a token's GPU time (17.1's reckoning: the experts 3.1 ms a token, which a pass does not share, and the per-token kernels 2). The rest of the wall time, about **4 ms a token at either size**, is the GPU waiting for the host.

### 20.3 What the host does in that time **[measured: `sample` of the server, 15 s, while it read the 24,486-token prompt at 64 a pass]**

| the main thread | samples | share |
|---|---|---|
| waiting for the GPU (`cgpu_sync`) | 6,890 | 58.5 % |
| `pread` | 2,956 | 25.1 % |
| `fopen` | 250 | 2.1 % |
| encoding the launches (`cgpu_launch_async`) | 21 | 0.2 % |
| the rest of the program: the indexer's choice, the codec, the line written and read | 1,653 | 14.0 % |

**The reads are the PLE's n-gram table** (section 4: it stays in its files). **[Corrected, 2026-12-10, section 21: the table is 128 files, a shard each, of 90 MB; 11.5 GB is all of them. A read reopens its shard's file.]** A token's row is 16 rows of the table, each its 64 bytes of codes and 8 of scales: 32 reads at offsets that a hash spreads over the file, each through `fileio.read_at`, which opens the file again. At about 105 tokens a second, a quarter of the time is some **80 µs a read [reckoned]**, a read from the disk and not from memory. **[Measured since, section 21.1: 96 to 108 µs a read, one at a time, with the server holding the memory.]** The machine's memory is full while the server runs (33.5 GB wired, 60 MB free), and the same prompt read twice took the same time (236.6 and 236.9 s), so the table's pages are not kept from one request to the next.

**The step pays the same 32 reads a token** (`qserve.next`). **[reckoned, not measured]** At 80 µs that is about 2.5 ms of a step's 23.5 to 25.3 ms (section 16), beside the 4.0 ms of encoding that P3 measured. **[Measured since, outside the server, section 21.1: a step's 32 reads take 3.3 to 4.5 ms one at a time.]**

The greedy answers of 64 tokens after the 2,539-token prompt differ between 16, 32 and 64 a pass from the first token (`*` against `-`, both a bullet). A pass is held to the steps within 1e-4 (17, P4b) at 4 a pass on the toy only; whether 32 and 64 are right or a near tie fell the other way is **not known**. Nothing of them is kept.

### 20.4 What follows

* **The n-gram rows, before any larger pass.** They cost the prompt about a quarter of its time and the step perhaps a tenth, and the GPU waits through them. In a pass every id is known ahead, so a pass's rows can be read while the GPU runs the pass before: the host waits on the GPU more than half the time, which is longer than the reads take. A step's rows depend on the token just chosen, and cannot be read ahead. **[Corrected, section 21: the reads were measured, and what costs is that they go one at a time; told to the kernel all at once, a pass's 512 take about 2 ms whether or not the GPU runs meanwhile, so reading ahead is not needed for the most of it.]** Other ways: each shard's file opened once and not each read; the table on the device (11.5 GB more held, with the memory already full: Ollama does not either, section 2). Their measures come first, in a design of their own.
* **The GPU's 5.4 to 6 ms a token in a pass** is mostly what a pass does not share: the experts, each token's own, and the per-token kernels. Ollama's 875 tokens a second is an expert read once for all the tokens that chose it, at hundreds of tokens a pass (17.5). That needs passes larger than 16, and so the two limits of 20.1 are lifted first.
* **The indexer's choice (section 19)** is within the 14 % of 20.3; P6a still measures it, and P6b is expected not to follow.

## 21. P7: the n-gram rows told to the kernel before they are read (design, 2026-12-10, written before the code)

What it is for: section 20 found a quarter of a prompt's time, and perhaps a tenth of a step's, in reading the PLE's n-gram rows, and proposed reading a pass's rows while the GPU runs the pass before. Measured first, the reads are slow because they go one at a time, not because they wait for the GPU: the disk answers many at once nearly as fast as one. So the design is to tell the kernel every range a line will read before reading any of them, and the reading-ahead of section 20 becomes a later slice, if any.

### 21.1 What the reads cost, four ways **[measured, 2026-12-10, M4 Max, a scratch C program, not committed]**

The table is **128 files, a shard each, of 90,002,532 bytes** (the manifest's `ngram_embedding.shard_N.weight` layers), not one file of 11.5 GB as 20.3 said. The probe reads rows at random over the 128 files as `ple_row` does: a row's 64 bytes of codes in the first part of its shard, and its 8 of scales near the end, so two reads a row and 32 a token. Each run draws new rows (no row read twice). Run while the server of section 18 held the memory (3,678 pages of 16 KB free), so the reads come from the disk, as in 20.3:

| the reads | 32 (a step) | 512 (a pass of 16) |
|---|---|---|
| `open`, `pread`, `close` each, as `fileio.read_at` does now | — | 54.0 to 55.2 ms, 105 to 108 µs a read |
| one `pread` each, the files opened once | 3.3 to 4.5 ms, 102 to 139 µs a read | 49.2 to 50.1 ms, 96 to 98 µs a read |
| **`fcntl(F_RDADVISE)` for all, then one `pread` each** | **0.32 to 0.41 ms** (0.12 to 0.18 the advice, 0.20 to 0.23 the reads) | **2.1 to 2.5 ms** (1.7 to 2.1 the advice, 0.32 to 0.48 the reads) |
| the same, with 90 ms between the advice and the reads, as a GPU pass | — | the reads 0.40 to 0.42 ms |
| `pread` from 16 threads (`dispatch_apply`) | 0.40 to 0.50 ms | 4.6 to 5.5 ms |

* **Told all at once, the reads are about 10 times faster for a step and 20 times for a pass**, and a read after its advice comes from memory (under 1 µs). Waiting 90 ms between the two adds nothing: whether the GPU runs meanwhile does not matter, so the reads need not move across passes.
* **Opening the file each read is about 8 to 11 µs** (the first two rows). Beside a read from the disk it was small (the 2.1 % of `fopen` in 20.3); after the advice it is most of what is left: 512 opens are some 4.5 ms a pass **[reckoned]**, more than the advised reads.
* With the server not running (memory free, the same files), the numbers were the same to within a few per cent: the table's pages were not in memory then either.

### 21.2 What changes

* **`qstore.ple_where`**, split out of `ple_row`: the hash of the three ids to the 16 heads' rows, each as its shard, the offsets of its codes and of its scales, with `ple_row`'s refusals (`qwen4-tensor`) unchanged. `ple_row` calls it, and reads and decodes as now: nothing in what it reads or answers changes.
* **`qserve.spans`**, for the line `next` is about to make: the 32 ranges a token (`pb` tokens in a pass, one in a step) as `(shard, offset, length)`, from `ple_where`, in the order the reads will be made.
* **`cgpu_advise(path, ranges)`**, new in `shim/canchogpu-metal.mm` and `device/metal.cho`: for one file, `fcntl(F_RDADVISE)` on each `(offset, length)` of a list of 64-bit pairs. The shim keeps the file open after its first advice (128 descriptors for the life of the server), so the advice does not pay the opens. **It returns no bytes**: the reads stay `fileio.read_at`'s, under the `Fs` the server was given, and `cgpu_advise` is called only on a path that `fileio.covers` answered for. It answers the ranges advised, or -1 (a path that does not open, a list that is not pairs, a range past the file's end); **a -1 is not a refusal**: the advice is a hint, so the reads go on as now and give the same bytes or the refusal they give now. With `--trace`, a -1 is written to standard error once a request.
* **`serve-metal-main.cho`**: before each line, its spans are grouped by shard and advised, one `cgpu_advise` a shard touched; then the line is made as now. The CPU server (`serve-cpu-main.cho`, which has no shim) does not advise and is unchanged.

What it does not do: read through the shim (no table bytes cross the FFI), read a pass ahead, or hold the table in memory.

### 21.3 What it should give **[reckoned from 21.1 and 20.2]**

* **A pass of 16**: the reads from about 50 ms to about 2 ms of advice plus 512 opens and reads from memory, some 5 ms after it: about 43 ms less a pass, **2.7 ms a token**. At 98 tokens a second (10.2 ms a token) that is about **133 a second** at 24,486 tokens.
* **A step**: the 32 reads from 3.3 to 4.5 ms to about 0.6 ms, **about 3 ms less** of 23.5 to 25.3.
* The opens are then the larger part of what is left (21.1). Holding each shard's file open in the program is P7b's question, not this slice's.

### 21.4 How it is held

* **The same bytes:** the greedy answer of 64 tokens after 20.3's 2,539-token prompt at 16 a pass, recorded on `main` before the change and after it, must be equal byte for byte (the reads are the same reads; only their order with the kernel's advice moves). And the 683-token prompt's answer, which reads a whole pass and a tail of steps.
* **`ple_where` against `ple_row`:** `tests/qwen4_gpu.cho` gains a `ple-where` command that, for the ids of 13's prompt, prints each head's shard and offsets beside the row `ple_row` decodes; a check reads those offsets with `fileio.read_at` and decodes them again, equal to the bit. It needs the store, so it is run by hand where the model is, as Q4's checks are (section 12), and not in the gate. **[Corrected when built (21.6): no new command. `ple_row` now reads through `ple_where`, so a check of the one against the other would check it against itself; what is held instead is that `qwen4_gpu drive` prints the same PLE rows, byte for byte, built from `main` and from P7a.]**
* **`cgpu_advise` in the gate** (macOS, where the Metal shim builds; Linux has no Metal shim and skips it as the other Metal tests): on a file of the test's own, a list of ranges answers their number; an odd-length list, a range past the end and a path that does not exist answer -1 without a crash; and `fileio.read_at` after the advice gives the bytes it gives without.
* **Done when** the above hold and, on an idle machine (the load printed): the 24,486-token prompt of 20.2 is read **faster than 120 tokens a second**, three runs; and a step of 64 new tokens is **faster than before by 2 ms or more**, measured by the 64 tokens' wall time against `main`'s on the same prompt. If either misses, this section is corrected with the numbers and the profile of 20.3 is taken again.

### 21.5 Slices

* **P7a.** `ple_where`, `spans`, `cgpu_advise` and the metal server's advice; 21.4's tests and measures; this section corrected with them.
* **P7b, only if P7a's profile asks.** The opens: each shard's file held open across requests. The language holds a `File` as a linear value in a `match`, and the server keeps its state in integer pools, so 128 open files carried from request to request is a question for the language (a held file a handle can name) or for the shim (the reads made there and their bytes given back, as `cgpu_download` gives a buffer's). Either is a design of its own, with 21.1's numbers against it. **[Designed otherwise in section 30, 2026-12-15: a pass's reads made a shard at a time, each file opened once a pass; nothing held across requests.]**
* **Not planned:** reading a pass ahead (21.1: the GPU's time between does not help), threads in the server, and the table on the device or held in memory (11.5 GB more with the memory full).

### 21.6 P7a built and measured **[measured, 2026-12-10, M4 Max, load average 1.6 to 2.9]**

Built as 21.2 says: `qstore.ple_where` (and `ple_row` through it), `qserve.spans`, `cgpu_advise` in the Metal shim, and `advise` in `qwen4/serve-metal-main.cho` before each line. `tests/advise.sh` (in the gate; macOS only) holds the shim's eight cases of 21.4.

**The same bytes:**
* `qwen4_gpu drive` printed the same 196,686 bytes of PLE rows for 8 tokens, built from `main` and from P7a.
* The server's greedy answers were byte for byte equal on `main` and on P7a: 64 tokens after the 683-token prompt, and 64 after the 2,539-token prompt (a pass of 16 at a time, then steps).

**The prompt:** `main` and P7a on the same machine, one after the other, the 24,484-token prompt under a first line of its own each run:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| `main` | 106.8 tok/s | 110.6 | 110.2 |
| P7a | **124.5** | **125.3** | **124.5** |

**About 15 % faster, and over 21.4's 120.** It is under 21.3's reckoned 133. The 2,539-token prompt with 64 new tokens took 20.2 s against 26.9.

**The step: no gain measured.** The step's time was taken as (the wall time with 256 new tokens − the wall time with 1) / 255, after the 683-token prompt, three runs each. Sampled (temperature 1, seeds that differ between the builds), so that no row was read in an earlier run: `main` gave 16.1, 23.5 and 19.5 ms; P7a 17.8, 21.9 and 21.8 ms. Greedy runs gave 20.4 to 23.9 for `main` and 22.1 to 22.4 for P7a. The spread of `main`'s runs, about 7 ms, comes from the 1-token request's time (5.0 to 8.4 s), which is mostly the prompt's own reads. **So the 21.4 bar of 2 ms is not shown either way: a gain of 3 ms is inside this method's noise.** Two things are not known:
* whether the step's 32 reads are cold in the server at all (its rows may be in memory from the prompt's, as tokens repeat);
* whether the 32 advised reads take the probe's 0.4 ms.

What follows, before P7b: the profile of 20.3 taken again on the step (`sample` while generating 256 tokens) to see whether `pread` is still in it. The same profile on a pass shows whether the opens (21.1) are now the larger part.

### 21.7 The step, profiled after P7a **[measured, 2026-12-10, M4 Max, load average 1.1 to 1.2]**

The method of 21.6 could not see the step. This one runs `main` from before P7a and from after it, twice each, one after the other. Each run is a prompt of 44 tokens answered with 1,200 sampled tokens (temperature 1; seeds differ between runs and builds, so no row is read twice), with `sample` of the server for 20 s in the middle of the answer. Nearly all the wall time is steps.

| | ms a token, run 1 | run 2 |
|---|---|---|
| before P7a | 27.5 | 26.3 |
| P7a | **24.6** | **24.2** |

**A step is 2.5 ms faster (about 9 %), over 21.4's 2 ms: the step half of P7a's "done when" holds.** The section 16 figure of 23.5 to 25.3 ms was another prompt and another machine load, and is not compared.

The main thread, in samples of the second run (about 1 ms each):

| | before P7a | P7a |
|---|---|---|
| waiting for the GPU (`cgpu_sync`) | 11,859 (68.0 %) | 13,288 (77.8 %) |
| `pread` | 1,998 (11.5 %) | **23 (0.1 %)** |
| `open` (`fileio.read_at` reopening) | 219 (1.3 %) | 155 (0.9 %) |
| the advice (`fcntl`) | — | 127 (0.7 %) |
| encoding the launches (`cgpu_launch_async`) | 209 (1.2 %) | 195 (1.1 %) |
| the rest | 3,148 (18.1 %) | 3,281 (19.2 %) |
| all | 17,433 | 17,069 |

* **The reads are gone from the step.** What was 11.5 % of it is 0.1 %, and the advice that replaced them costs 0.7 %.
* **The opens are 0.9 % of a step, about 0.2 ms [reckoned].** P7b (21.5) is not worth a design for the step. Whether it is for a pass is not measured here; at 512 opens a pass, 21.1 reckons it larger. **[Measured in 28.3: about 32 ms a pass of 128, 6 %.]**
* **The host is now about a fifth of the step, outside the waits.** Most of that fifth is the program's own code. The binary has no symbols for cancho's functions (`lexs_N`), so it cannot be named from this sample.
* **A small find: `getenv` in every launch.** `cgpu_launch_async` and `cgpu_sync` call `getenv` for `CANCHOGPU_SKIP`, `CANCHOGPU_NOOP` and `CANCHOGPU_PROFILE` each time. That is 251 samples at the top of the stack in `__findenv_locked` (1.5 %, about 0.36 ms a step **[reckoned]**). Reading them once removes it. **[Built, 2026-12-10: the shim reads them at its first launch, wait or overlap (not at `cgpu_open`, which a session may not call first). `__findenv_locked` is gone from the sample (0 samples). Steps were 22.8 and 23.1 ms a token, against 23.6 and 22.9 for `main` in alternate runs (load average 5 to 7 at the start): a 0.3 ms gain, which matches the reckoning but is within the noise. With `CANCHOGPU_PROFILE=1` the server still writes its `sync:` lines, and the 683-token greedy answer is the same bytes.]**
* **What is left is the GPU's time.** Nearly four fifths of the step is waiting on the GPU: per-token kernels, the experts, the head, and the syncs at the indexer's choices. Further gains on the step come from there (the indirect command buffer and the expert work of 20.4), not from the host.

## 22. P8: a pass's tokens grouped by expert (design, 2026-12-10, written before the code)

**Corrected by section 26 (2026-12-12):** this section takes passes of 256 to be what makes grouping pay, and Ollama to read 875 tokens a second. Measured since: grouping pays at passes of 128 (26.3), 256 is no faster than 128 (25.5), and Ollama reads about 1,400 (26.1). The slices are 26.4's.

What it is for: a prompt is read at about 125 tokens a second (21.6) and Ollama reads 875 (section 16). Section 20 found a pass's GPU time at 5.4 to 6 ms a token, about half of it the experts, which a pass does not share: each token runs its own two expert launches (`expert8_gu_fp4_b`, `expert8_down_fp4_b`), 2 `PB` launches a layer. 17.5 proposed reading an expert once for all the tokens that chose it. This section measures what that would save before designing it, and finds the saving in the decoding, not the reading.

### 22.1 What bounds the experts now **[measured, 2026-12-10, M4 Max, layer 0's real expert weights, `CANCHOGPU_PROFILE=2` (each launch alone, the command buffer's clock), the median of 15 to 35 requests; scratch session files, not committed]**

**The reads are not the bound.** Sixteen launches of `expert8_gu_fp4` (a token's 8 experts' gate and up products, 2 x 512 x 2,048 NVFP4 each) took:
* 1.05 ms with every pick expert 0, so the weights come from the cache;
* 1.21 ms with 128 different experts, 141 MB, so they come from memory.

That is **65 µs a launch hot and 76 µs cold**, about 124 GB/s cold, a quarter of the chip's 546. Reading an expert once instead of once a token would save at most the 13 % between the two.

**Decoding each weight once for several rows is the saving.** `matvec_fp4_pass_h` (NVFP4, `bm` rows of x a threadgroup, the weight tile decoded once for them) over all 256 experts' gate and up rows of layer 0 as one matrix (262,144 x 2,048, 302 MB), with `bm` rows of x:

| rows | the launch | an expert's product for one row |
|---|---|---|
| 1 | 1.76 ms | 6.9 µs |
| 8 | 1.37 ms | **0.67 µs** |
| 16 | 2.43 ms | 0.59 µs |
| 32 | 5.13 ms | 0.63 µs |

* Today a token's expert product costs about 8 µs (65 µs for 8). **Eight rows of the same expert cost 0.67 µs a row, 10 to 12 times less.** Beyond 8 rows there is little more to gain.
* One expert alone (1,024 x 2,048) took 20 µs for 1 to 8 rows, 27 µs for 16 and 53 µs for 32. At `bm` 64 it took 2.4 ms: something in that form (the threadgroup's memory, perhaps) fails at 64 rows. It is not used.

**How many rows an expert gets depends on the pass.** A token picks 8 of 256, so a pass of `PB` tokens makes `8 PB` choices. The experts chosen at least once are about `256 (1 - (31/32)^PB)` **[reckoned]**:

| `PB` | choices | experts chosen | rows an expert, on average |
|---|---|---|---|
| 16 | 128 | 102 | 1.3 |
| 64 | 512 | 222 | 2.3 |
| 128 | 1,024 | 252 | 4.1 |
| 256 | 2,048 | 256 | 8.0 |
| 512 | 4,096 | 256 | 16 |

**[Measured 2026-12-17, `docs/qwen4-experts.md` 34.2: the choices are not uniform. On the prompt of 24,512 a pass of 128 chooses 123 distinct experts a layer on average, not 252.]**

So grouping pays at passes of about 256, and is worth little at 16 or 64. **The design is two things: passes of 256, and the experts grouped in them.**

### 22.2 Passes of 256

Section 20.1 found two limits past 16, and the design removes each:

* **`rows_cat${PB}` takes a buffer a row**, and Metal binds 31. It serves two things in a pass:
  * The expert outputs: grouping (22.3) replaces them.
  * The embedding rows: each is a table bound `by Qcur.y $b`, one buffer a token. A new kernel, **`emb_pick_rows`**, reads the pass's ids and picks the rows itself, as P1 moved the experts' choice into the kernel: grid over the `PB` tokens and the row's tiles, `pick r under V from ids[b]`, and the row `r` of the resident `emb.f16`. One launch with three buffers, at any `PB`, and the per-token tables of the pass go.
* **The server's line is at most 1 MiB**, about 18 tokens of PLE rows as text. `line_cap` becomes `64 + PB x 28 x 2,049` and a margin: 14.7 MB at 256 tokens, inside the 512 MiB byte pool. The text costs the host time; at 256 tokens it is reckoned in 22.5, and sending the rows another way is a design of its own if that measure asks for one.
* **The kernels written for `PB`**: the three recurrences at `R` = 256 (`scripts/gen-qwen4-kernels.sh` makes them for any `R`; section 20 ran 32 and 64), and the full layers' attention and masks at 256 rows (Kolibri's `_pb` forms take the rows as a grid axis). **[Corrected 2026-12-11, found building P8a: the recurrences written a token at a time are 4,100 to 4,400 lines at 256, and Metal took 52 s to compile one. They are now one kernel each for any `R`, a loop over the tokens that carries the state (22.8). The attention forms already took the rows as a constant.]**
* **Memory.** A pass's activations grow 16 times, and the memory is already full while the server runs (33.5 GB wired, 20.3). P8a measures the server's footprint at 16, 64, 128 and 256 before anything else is built on it. **[Measured, 22.8: 25 GB at 16, 37 GB at 128 and 50 GB at 256, which swaps on this 64 GiB machine.]**

**And first, whether larger passes are right.** At 32 and 64 the greedy answers differed from 16's from the first token (20.3); it is not known whether that is a near tie or an error. P8a compares the logits of the first new token after a prompt read in passes of 16, 32, 64 and 256 with the logits after the same prompt read in steps. They must agree within the bound of 17.2 (the sums' order), and the top token must be the same where the top two are further apart than that.

### 22.3 The experts grouped

For each layer of a pass, after the router (`moe_soft_b`, which writes `idx` and `wt`: 8 experts and their weights a token), the choices are arranged by expert. Every expert's rows start at a multiple of `R` = 8, so that a threadgroup takes 8 rows of one expert. Everything is done by kernels: no wait, no host. The language has `pick` in loads and stores, `step` and products, and nothing else is needed:

| kernel | what it writes | how |
|---|---|---|
| **`moe_group_rank`** | for each of the `8 PB` choices, how many choices before it picked the same expert | grid over the choices; `eq(a, b) = step(0.5 - (a - b)) step(0.5 + (a - b))`, summed over the choices before (a triangle of the host's numbers, as `index_take` of 19.3) |
| **`moe_group_start`** | for each expert, its count `c`; its chunks `sum over j of step(c - 8 j)`, which is `ceil(c / 8)` without a division; its first chunk, the sum of the chunks of the experts before it | grid over the experts, a row of the counts each |
| **`moe_group_rows`** | for each place `p` of the grouped rows (at most `8 PB + 7 x 256`): the expert, the sum of `step` over the experts' ends; and the token whose choice is that expert at that rank, a sum of the choices' tokens times `eq` of expert and of rank. Also, for each choice, its place: `8 x first chunk + rank` | grid over the places |
| **`moe_gather_rows`** | the input rows in grouped order: row `p` is the token's row of `x` | grid over the places, `pick t under PB from tok[p]` |
| **`expert_gu_grp`** | each chunk's gate and up and the activation for its 8 rows | grid over the chunks and the output's tiles; `pick e under NE from ex[8 g]`; the expert's tile decoded once, its product with the 8 rows (`matvec_fp4_pass_h`'s form) |
| **`expert_down_grp`** | each chunk's down product | the same over the grouped hidden rows, which are already in order |
| **`moe_ungroup`** | each token's output: its 8 choices' rows weighted by the router's `wt` and summed, as `expert8_down_fp4` sums them now | grid over the tokens and the output's tiles; 8 `pick`s of the choices' places |

**A place past an expert's count** (the padding of its last chunk) gets token 0 from the sum and a row nobody reads: `moe_ungroup` reads only the places of real choices. Some chunks past the last expert's end are also run, because the grid is fixed at `PB` + 256 chunks. Their expert is held to 255 by `pick` and their rows are token 0; they cost arithmetic, and their weight tiles come from the cache. At `PB` 256 about 384 of the 512 chunks are real **[reckoned: an expert's count is about Poisson with mean 8]**, so about a quarter of the arithmetic is wasted, and the 22.4 reckoning counts it.

**What it must equal.** The same products, summed in another order (a row's eight experts in `moe_ungroup`'s order; each product over `k` in the 8-row form's order). So it is held as a pass is: on the CPU session, to the steps within 1e-5 of the largest value; on the GPU, the logits of the first new token after the prompt as 22.2 says.

### 22.4 What it should give **[reckoned from 22.1 and 20.2]**

* **The experts of a layer at `PB` 256:** 512 chunks of 8 rows each for the gate and up, about 2.7 ms (22.1's 8-row rate, 1.37 ms for 256 chunks). The down product, half the weights, about 1.4 ms. The five grouping kernels are small: `moe_gather_rows` copies 3,840 rows of 8 KB, about 31 MB, and the others compare a few million numbers. **About 4.5 ms a layer, 180 ms a pass of 256, 0.7 ms a token, against about 3 ms a token now.**
* **A pass's token on the GPU**: from 5.4 to 6 ms to about 3 ms. The other per-token kernels (about 2 ms) are not changed by this.
* **With the host as it is** (after P7a about 2 ms a token outside the GPU's waits at 16 a pass, 21.6), a token at about 5 ms: **about 200 tokens a second, against 125**. This is the reckoning to be measured, not a claim. The host's share at 256 is measured in P8a (the text of the line, the indexer's choice on 256 rows), and P6 (section 19) or another design follows only if that measure asks.

### 22.5 How it is held

* **Each kernel against the interpreter and on both emulators**, with cases and goldens. The cases include:
  * picks spread over all experts;
  * every token choosing the same 8 experts (8 experts with `PB` rows each, the rest none);
  * an expert with exactly 8, 9 and 16 rows (the chunk edge);
  * a pass of one token's choices repeated.
* **`moe_group_*` against a sort.** The places and tokens are checked against the interpreter's own sort of the choices (a test program in cancho, as `tests/index_choose.sh` was planned for 19.4). Mutants, each to be killed: the rank counted from the choices after; `step(c - 8 j)` with `>=` (a chunk too many at a multiple of 8); a place without the padding; `moe_ungroup` reading the place of the choice before.
* **The toy model** (`tests/qwen4_step.sh`) with `PB` = 4 and `GROUP=1`: a pass grouped answers what the steps answer, as P4b's test, on the CPU session and by hand on the Metal session. The toy's 12 experts make chunks with 1 to 4 rows.
* **The real model, by hand:** the logits of 22.2 at `PB` 256 with and without `GROUP=1`, and the needle of 18.7 at 24,172 tokens.
* **Done when** the above hold and the 24,486-token prompt of 20.2 is read **faster than 175 tokens a second** on an idle machine, three runs, the load printed. If it is not, this section is corrected with the numbers and `CANCHOGPU_PROFILE` of a pass names what is left.

### 22.6 Slices

* **P8a. Passes of 256 without grouping**:
  * `emb_pick_rows` and the pass's embedding through it;
  * `line_cap` by `PB`;
  * the recurrences and attention forms at 256;
  * the footprint at 16 to 256;
  * the logits against the steps at 16, 32, 64 and 256;
  * the prompt's speed (expected about the same as now: the experts unshared).
* **P8b. The seven kernels** (the grouping kernels and the grouped products), with cases, goldens, mutants and the emulators; each timed alone on layer 0's weights at `PB` 256 against the 2 `PB` per-token launches.
* **P8c. The model file's grouped pass** (`GROUP=1`), the toy test, the real model's logits and the needle, and the speed.

### 22.7 What it will not be

* The step: a step is one token, and grouping needs many.
* MTP drafts (P5).
* The indexer's choice on the device (section 19), unless P8a's measure asks for it.
* An expert's rows read from memory once a pass: 22.1 shows the reads are not the bound.
* Passes of other sizes than 16 and 256 tuned. 128 is measured in P8a if 256 does not fit in memory.

### 22.8 P8a built and measured **[measured, 2026-12-11, M4 Max with 64 GiB, load average 0.7 to 2.3]**

**What was built:**

* **`emb_pick_rows`**: the pass's embedding rows in one launch, as 22.2 says. For it, `pick`'s element may now be affine in the grid's indices, `pick p under nv from ids[b]` (`docs/chx.md`). An element that reads another picked index is refused (rule `offset`), and an element past the parameter over the grid (rule `bounds`); both have fixtures in `tests/reject/`. The kernel's matrix is a resident `emb.f16`, and the Metal session gives that resident the buffer of the step's table of the same file, so the 1 GB embedding is held once.
* **The recurrences as loops**: `conv_step_r.chx`, `conv_step_d3_r.chx` and `delta_step1_r.chx` take `r` as a constant and carry the window or the state through `for t in 0 .. r with ...`. On the interpreter they answer the unrolled forms byte for byte at `R` = 16, and `tests/qwen4_rec.sh` holds them to the steps with four new mutants. The six generated files and their goldens are gone; `scripts/gen-qwen4-kernels.sh` writes the four expert kernels only.
  * The window's carries shift by one each token (`yield c1, c2, x`). The Metal, CUDA and HIP lowering refused any carry that reads another carry's register. It now assigns them in order, and refuses only a source carry earlier in the list, which would already be overwritten.
  * On Metal the loop forms round some sums differently from the step kernels: they are within 2e-7 on the toy, where the unrolled forms were exact. The step kernel's sum is one expression, which the Metal compiler may contract into fused multiply-adds as it likes; the loop keeps the intermediates.
* **The expert outputs past 16 tokens** go through two `rows_cat` launches, 16 rows a block and then the blocks (`rows_cat2` and `rows_cat8` added to `scripts/gen-kolibri-kernels.sh`). `PB` must then be a multiple of 16.
* **The line caps**: the server's pass line and the stdin session's line are 16 MiB (22.2's 14.7 MB at 256 tokens and a margin).
* **The server's host numbers are 128 million (512 MB).** At 256 tokens the pass's choice of positions holds the indexer's group scores twice and a mask, about 4.7 million numbers a full layer, 47 million over the ten. The old 32 million refused to open the session.

**Right: passes of every size answer the steps' first token** [measured]. The first 700 ids of the 2,539-token prompt are driven through the standalone Metal session, in steps and in passes (`qwen4_gpu drive` and `drive-pass`, 1,024 positions). The table compares the logits of the first new token with the steps'. The new id is 11 in every row, with a top logit of 19.88 and the top two 1.216 apart.

| reading | largest logit difference | mean difference | the session's peak footprint |
|---|---|---|---|
| passes of 16, main's kernels | 0.0016 | 0.0002 | 24.9 GB |
| passes of 16 | 1.46 | 0.195 | 24.9 GB |
| passes of 32 | 1.46 | 0.195 | 26.7 GB |
| passes of 64 | 0.0034 | 0.0004 | 30.3 GB |
| passes of 128 | 2.1e-5 | 3e-6 | 37.5 GB |
| passes of 256 | 0.0034 | 0.0004 | 51.9 GB |

* **The 1.46 at 16 and 32 is a near tie that fell the other way, not an error.** Bisected by kernel: with the old PLE convolution it is 0.0016, as on main, and with only the new `conv_step_d3_r` it is 1.46.
* That kernel alone on the Metal device answers the interpreter within 9e-8.
* Over the first 240 tokens, passes of 16 with the new kernels stay within 2.3e-4 of passes of 16 with the old ones (6e-5 or less but in one pass). At token 247 the difference jumps to 0.39 in one token and stays. A wrong kernel would differ from the first full window, at token 9. A discrete choice tipped by the last bits does this, most likely a router's eighth expert.
* So 17.2's bound "to the sums' order" is not a bound on the logits: one tipped choice moves every later state. What holds is the top token wherever the top two are far apart, here 1.2. The greedy texts below differ the same way.

**The server** [measured]: the 24,486-token prompt three times, and 64 greedy tokens after the 2,539-token prompt read before.

| passes of | prompt tok/s (three runs) | 64 steps | footprint after | the greedy texts |
|---|---|---|---|---|
| 16 (P7a, main) | 125 | 19.4 s | 25 GB | — |
| 16 | 126.3, 126.1, 125.5 | 19.4 s | 25 GB | 683: main's; 2,539: "-" for main's "*" (20.3's near tie) |
| 128 | 139.1, 139.8, 139.7 | 20.1 s | 37 GB | 683: 16's; 2,539: 16's for 104 characters, then "," for " (`mm`)," |
| 256 | 108.7, 80.7, 104.1 | 29.0 s | 50 GB, 6.8 GB of swap | 683: "3.1" for 16's "3.9" in its first line |

* **128 is 11% faster than 16** before any grouping: fewer, larger launches.
* **256 does not fit**: 50 GB on a 64 GiB machine swaps, and the prompt and the steps both slow.
* **What grows** [reckoned]: the pass's attention gathers each token's own 2,112 keys and values, `gather_kv`'s `ko` and `vo`, 2 x 2,112 x 512 floats a token for each of the ten full layers. That is 86 MB a token, against the 104 MB a token the footprint grows from 16 to 256.

**What this means for P8b** [reckoned]: grouping as 22.3 designs it needs about 256 tokens a pass, 8 rows an expert, and 256 does not fit while every token gathers its own keys. Two ways on:

* **Group at 128**: 4 rows an expert. 22.1 measured 8 rows at 0.67 µs a row and one row at 6.9 µs; 4 rows were not measured.
* **Make 256 fit first**: the pass's tokens gather one set of keys between them. ~~The positions a pass's tokens choose overlap mostly, since they are neighbours.~~ **[Corrected 2026-12-11, measured in 23.1: they do not. 256 neighbours choose most of the cache between them. Section 23 reads each token's keys from the cache in place instead.]** This is a design of its own: the indexer chooses per token today.

## 23. P8b0: the pass's keys read from the cache, not gathered (design, 2026-12-11, written before the code)

What it is for: passes of 256 do not fit (22.8: 50 GB on 64 GiB, and swap). Most of the growth is `gather_kv`'s copies, each token's 2,112 keys and values in each of the ten full layers, 8.65 MB a token a layer. 22.8 proposed that the pass's tokens gather one set between them. That was measured first, and refused (23.1). This section reads each token's own keys from the cache through its list, with no copy.

### 23.1 Shared keys, measured **[measured, 2026-12-11, M4 Max; a scratch log in the session's choice, not committed; the 24,484-token prompt of 20.2 in passes of 128 at 32,768 positions]**

For each full layer, the log counted the distinct groups that the tokens of a block of `B` consecutive positions choose between them: each token's 512 groups and the group of its tail. Blocks that start at 4,096 positions or later:

| `B` | 4k to 8k positions: mean, largest | 8k to 16k | 16k to 24k |
|---|---|---|---|
| 16 | 1,101, 1,613 | 1,506, 2,351 | 1,689, 2,815 |
| 32 | 1,258, 1,836 | 1,888, 3,031 | 2,212, 3,583 |
| 64 | 1,383, 1,957 | 2,278, 3,464 | 2,815, 4,394 |
| 128 | 1,479, 2,000 | 2,639, 3,708 | 3,450, 4,971 |
| 256 | 1,547, 2,045 | 2,905, 3,863 | 4,056, 5,639 |
| 512 | 1,597, 2,049 | 3,071, 4,016 | 4,577, 5,766 |

The complete groups a token can choose from are 1,024 to 2,048, 2,048 to 4,096 and 4,096 to 6,121 in the three columns.

* **Neighbours do not choose alike.** 16 consecutive tokens already choose 2 to 3.3 times one token's 512 groups between them. At 256 tokens they choose most of the cache: about 4,000 of some 5,000 complete groups at 16k to 24k positions.
* **So a shared set is the cache itself.** Each token would score about 16,000 keys a layer instead of 2,112, eight times the attention's work. The scores alone would be `PB x 16 x U` numbers a layer: 266 MB at the mean, and 537 MB at `U` = 32,768. That is the only bound that can be promised: the largest union seen is 5,766 groups, 23,064 positions. A pass whose union overflowed a smaller fixed buffer could not be read at all. **Refused.**

### 23.2 What the gather costs now **[measured, 2026-12-11, `CANCHOGPU_PROFILE=2` (each launch alone), passes of 128 over the first 2,900 ids at 32,768 positions: 22 passes, 220 launches of each full-layer kernel]**

| a pass of 128 tokens | GPU ms |
|---|---|
| `gather_kv` (n = 270,336) | 29.1 |
| `attention_scores_pgs` | 14.7 |
| `attention_pvl_pg` | 22.9 |
| `attention_stats` | 0.8 |
| the pass's kernels in all | about 720 |
| of which the experts (`expert8_gu_fp4_b`, `expert8_down_fp4_b`) | 354 |

The gather is 4 % of a pass's GPU time, but it is the memory: `2 x 2,112 x 512` floats a token a layer, 22 GB at 256 tokens.

### 23.3 The design

**The choice is unchanged.** Each token keeps its own 512 groups and tail, the model's semantics, which the needle of 18.7 holds. The session's `choose ... index group 4` still writes each row's list of `IK` positions (-1 past the last). Only what reads the list changes.

**Two new kernels read the cache through the list.** `gather` is an expression of the language (`docs/chx.md`): the rows of a tile that an index row names.

* **`attention_scores_pxs`** (r, nkv, g, t, n, ts, d, scale). Inputs: `q` [r·nkv·g, d], the cache `k` [t, nkv·d] (the layer's roll, a `window` as `gather_kv` takes it), the lists `ix` [r, n]. Outputs: `sc` [r·nkv·g, n], and the lists again as `lo` [r, n] for the products. The grid is `h` over nkv, `sp` over n / ts and `b` over r:

  ```
  let qt = load q[(b * nkv + h) * g, 0 ; g, d]
  let kc = load k[0, h * d ; t, d]
  let it = load ix[b, sp * ts ; 1, ts]
  let kt = gather kc &it
  let s  = matmul_nt qt kt
  ```

  then `s * scale` plus `gather_kv`'s mask, computed from `it` in the kernel: 0 for a position, -1e9 for an entry under 0. **[measured: a probe of this kernel at r=3, t=16, n=8, d=64 matches the interpreter on the Metal device to 2.2e-8. At the model's size it lowers on all three targets with `ts` = 16. At `ts` = 32 it needs 33,792 B of threadgroup memory against Apple's 32,768; at 64 it needs 65,536 B against CUDA's static 49,152.]**
* **`attention_pvl_pxg`** (r, nkv, g, t, n, cs, dw, d): `attention_pvl_pg` with the values gathered from the cache a chunk at a time. Each chunk is `cs` entries of `lo` and `dw` columns of head `i`: `gather (load v[0, i * d + dc * dw ; t, dw]) &it`.
* `attention_stats` is unchanged, over `n` = `IK`.

**The model file** (the pass's full layer only):
* `QA${i}gv` goes. `choose QA${i}as.ix by QA${i}is.s $ITOP 0 0 index group 4`.
* `window QA${i}as.k K$i` and `window QA${i}ap.v V$i`.
* `link QA${i}as.lo -> QA${i}ap.ix`.

The step keeps `gather_kv`: 2,112 rows, 0.024 ms a launch.

**The standalone session's numbers.** `msession.floats_cap` goes from 32 million to 128 million, as the server's went in P8a. At 32,768 positions and 128 tokens a pass, the standalone session refused the choice, "the choice does not fit the interpreter's memory" **[measured, found while measuring 23.1]**. The logits of 23.4 are taken at 32,768 positions.

**What it saves [reckoned]:** memory of `2 x 2,112 x 512 x 4` bytes a token a layer, 22 GB at 256 tokens. 22.8's 51.9 GB would be about 30 GB. In time, the gather's 29 ms a pass of 128 goes. The products then read the same key rows from the cache instead of from the copy, scattered rows of 1 KB each, with four times as many threadgroups at `ts` = 16. Whether that costs more than the copy saved is not known; P8b0 measures it.

### 23.4 How it is held

* **The kernels**: cases and goldens at the model's size (r=256, t=32,768, n=2,112) and small `--run` cases, on the interpreter and both emulators. A new `tests/qwen4_pxs.sh` checks the pair against `gather_kv` + `attention_scores_pgs` + `attention_stats` + `attention_pvl_pg` on the interpreter, both at `ts` = 16. The lists have -1 tails, repeated positions and a position at `t - 1`. **Equal to the bit, since the sums are the same sums in the same order.** If not, this claim is corrected with the difference.
* **Mutants**, each killed: every row reads row 0's list (`ix[0, ...]`); the mask dropped; the head's column offset `h * d` dropped in either kernel; the values gathered by `ix` of row 0.
* **The toy and the step** (`tests/qwen4_toy.sh`, `tests/qwen4_step.sh`): the pass against awk, as now.
* **The model**, against the steps (the method of 22.8, at 32,768 positions): the first token's logits after 700 ids in passes of 16, 128 and 256. Within 22.8's differences at each size (0.0034 or less where no choice tips), and the same new id. The needle of 18.7, 3 of 3.
* **Done when** the above hold, and on an idle machine with the load printed:
  * the server at 256 tokens a pass stays under 40 GB and does not swap;
  * the 24,486-token prompt is read three times at 128 and at 256, beside P8a's 139.5;
  * the pass's attention kernels (`attention_scores_pxs`, `attention_stats`, `attention_pvl_pxg`) take no more GPU time than the four kernels they replace, 67.5 ms a pass of 128 (23.2's profile, taken again).

  If the last does not hold, this section is corrected with the profile, and P8b goes on at the larger pass anyway if 256 is then faster.

### 23.5 Slices

* **P8b0**: the two kernels with cases, goldens, `tests/qwen4_pxs.sh` and mutants; the model file; `floats_cap`; the measures of 23.4.
* **P8b and P8c** as 22.6, at the pass size P8b0 leaves.

### 23.6 What it will not be

* Shared keys (23.1).
* A fused attention, with the scores, the softmax and the products in one kernel and no scores buffer: at 256 tokens the scores are 34.6 MB a layer, not the bound.
* A change to the step's gather.
* A change to the indexer's choice.

### 23.7 P8b0 built and measured **[measured, 2026-12-11, M4 Max with 64 GiB, load average 2.5 to 3.2]**

**What was built** is 23.3 as written:
* the two kernels, with cases and goldens;
* `tests/qwen4_pxs.sh` in the gate: the pair answers the gathered form to the bit on the CPU session, and its five mutants are killed;
* the model file's pass layer;
* `floats_cap`.

In the kernels, the list is borrowed for the mask and consumed by the products' gather, which the language's ownership rules require. In `tests/qwen4_step.sh`, the mutant "a pass's attention reads the keys for its values" now names the products' `window`.

**Right** [measured]: the first new token's logits after 700 ids, the passes against the steps, at 32,768 positions (22.8 ran at 1,024). The new id is 11 in every row.

| passes of | largest logit difference | the standalone session's peak footprint | wall |
|---|---|---|---|
| 16 | 0.0016 | 25.2 GB | 13.4 s |
| 128 | 2.0e-5 | 28.2 GB | 30.2 s |
| 256 | 0.0034 | **31.7 GB** (22.8: 51.9 GB at 1,024 positions) | 68.2 s |

* At 16, 22.8's flip at token 247 does not occur at these positions' tables: 0.0016, as on main.
* The greedy texts of the server: at 128, the same 683- and 2,539-token texts as P8a's at 128. At 256, the 683-token text parts from 16's in its first line ("3.1 billion" for "3.9"), as P8a's at 256 did.

**The server** [measured]: the 24,484-token prompt three times, and 64 greedy tokens after the 2,539-token prompt read before.

| passes of | prompt tok/s | 64 steps | footprint after |
|---|---|---|---|
| 128, P8a | 139.1, 139.8, 139.7 | 20.1 s | 37 GB |
| **128** | **146.3, 147.9, 146.9** | 18.9 s | **27 GB** |
| 256, P8a | 108.7, 80.7, 104.1 (swapping) | 29.0 s | 50 GB |
| **256** | **130.6, 131.5, 131.1** | 23.3 s | **30 GB** |

**The attention's GPU time** [measured, as 23.2: `CANCHOGPU_PROFILE=2`, passes of 128, the first 2,900 ids]:

| a pass of 128 tokens | gathered (23.2), ms | read in place, ms |
|---|---|---|
| `gather_kv` | 29.1 | — |
| the scores | 14.7 | 13.0 |
| `attention_stats` | 0.8 | 0.7 |
| the products | 22.9 | 16.0 |
| **in all** | **67.5** | **29.7** |

**Done when** (23.4):
* The tests hold.
* 256 fits: 30 GB, under the 40 asked.
* The attention takes 29.7 ms, under the 67.5 it replaced.

Not attributed: the machine's swap stood at 5.2 GB used after the runs, which is also what P8a's runs left. **[open]**

**What it leaves for P8b** [measured, with what is not known marked]:
* **256 now fits, but it is 11 % slower than 128**: 131 tokens a second against 147. Why is not measured; the attention is not it. A per-kernel profile at 256 against 128 names it before P8b.
* **Grouping (22.3) wants 8 rows an expert, which is 256 tokens.** At 128 an expert gets about 4 rows a pass (22.1's table). P8b's first measure is the grouped products at 4 and at 8 rows, on layer 0's weights, at 128 and at 256 tokens a pass.

### 23.8 Why passes of 256 are slower than 128 **[measured, 2026-12-11, M4 Max with 64 GiB, load average 2.3 to 3.0, main at 820d21d]**

23.7 left this open: at 256 tokens a pass the server reads the 24k prompt 11 % slower than at 128, though the attention is faster. Measured four ways; the scratch instruments were not committed.

**The kernels are not it.** `CANCHOGPU_PROFILE=2` (each launch alone) over the same 2,816 tokens of passes and 127 steps: 22.77 s of GPU at 128 and 22.78 s at 256. No family of kernels differs by more than 0.3 s.

**There is no swap.** The server read the 24,484-token prompt twice at each size. Each run had 32 to 160 swap-ins, with footprints of 27 and 30 GB.

**The time is in waiting for the GPU while it does not run.** The server, with `CANCHOGPU_PROFILE=1` (each sync's wait, and the last command buffer's GPU time):

| passes of | the prompt, wall | waits | GPU time of the waited buffers | the rest, the host between waits |
|---|---|---|---|---|
| 128 | 175.6, 176.5, 174.1 s | 121.1 s | 119.5 s | 54.5 s |
| 256 | 223.6, 223.5, 224.4 s | 150.9 s | 121.4 s | 72.7 s |

A pass sends a layer group's launches as one command buffer at each of its ten choices; that is the "pass buffer" below. With a scratch line in the shim printing Metal's own times for the buffer, an average pass buffer was:

| passes of | the wait | the GPU running it | the OS scheduling it, before the GPU starts (`kernelEndTime - kernelStartTime`) |
|---|---|---|---|
| 128 | 62.6 ms | 61.9 ms | **0.3 ms** |
| 256 | 151.9 ms | 122.0 ms | **29.4 ms** (22 to 61) |

* **At 256, each pass buffer waits about 30 ms in the OS driver before the GPU starts it.** That is 29 s over the prompt, most of the 48 s.
* What the driver does in that time is not measured. Making the buffers' memory resident is the likely work: it grows with the memory a buffer touches, and macOS lets the GPU's wired memory shrink and grow (`iogpu.dynamic_lwm` is 1 on this machine). Another process held 8 GB during these runs (a virtual machine of another session).
* ~~**The other 18 s are the host's**, between the waits: choosing the positions, the line's text, the n-gram rows. Not located.~~ Corrected by 24.5: the other 18 s are not in the request. The wall above is curl's, from a server just started. The server binds its port before it loads, so curl's connection waits while the server sets up the session, and that setup takes about 29 s at 256 and 11.5 s at 128.
* In the standalone session (its driver in another process), the waits beyond the GPU's time are 20 to 25 ms a pass buffer at both sizes. The 18 s and the standalone's gap are not explained here.

**What follows** [reckoned]:
* **First, see the scheduling time.** `CANCHOGPU_PROFILE=1`'s line gains Metal's scheduling time, as the scratch line did, so that any run can show it.
* **Then keep the session's buffers resident.** A Metal residency set holds them (`MTLResidencySet`, macOS 15 and later), made once at the session's open and attached to the queue. That is a design of its own in the shim. It is done when a pass buffer at 256 is scheduled in under 1 ms, and the prompt is read faster at 256 than at 128.
* Until then, the server's passes stay at 128. P8b's grouping is measured at 128 (about 4 rows an expert) and at 256 (8).

## 24. The session's buffers kept resident (design, 2026-12-11, written before the code)

What it is for: 23.8 found that at 256 tokens a pass, each pass's command buffer waits about 30 ms in the OS driver's scheduling before the GPU starts it. That is 29 s over the 24k prompt. This section keeps every buffer of the session resident, so that the driver has nothing to make resident when a buffer is scheduled.

### 24.1 Measured before the design **[measured, 2026-12-11, M4 Max with 64 GiB, load average 4.1; a scratch shim in a scratch worktree, not committed]**

The probe changed only the shim. Behind a switch, `cgpu_alloc` added each new buffer to one Metal residency set (`MTLResidencySet`, macOS 15 and later), committed it, and asked for residency. The set was attached to the command queue at the first allocation. The server read the 24,484-token prompt once in each row:

| passes of | the set | the prompt, wall | waits | a pass buffer: wait, GPU, scheduling | swap-ins |
|---|---|---|---|---|---|
| 256 | none | 240.4 s | 153.2 s | 154.2, 122.1, **31.6 ms** | 12 |
| 256 | every buffer | **197.2 s** | 123.3 s | 123.6, 122.1, **1.1 ms** | 0 |
| 128 | every buffer | 184.9 s | 121.3 s | 62.5, 61.9, 0.1 ms | 0 |

* **The set removes the scheduling wait.** At 256 it fell from 31.6 ms to 1.1 ms a pass buffer, and the prompt from 240 to 197 s, 18 % faster.
* **256 is still slower than 128** by 12 s, with this machine loaded (a load average of 4.1 against 23.8's 2.5). That is the host's part of 23.8, which the set does not touch. (24.5: it is the server's setup before the first request, not the reading.)
* Not measured: what the set costs at the session's open (one commit for each of the session's buffers), and whether it matters to other processes that 30 GB stays resident. (24.5 measured the first: the open takes as long with the set as without. The second is still not measured.)

### 24.2 The design

All of it is in `shim/canchogpu-metal.mm`. Nothing in cancho changes: the shim's entry points keep their signatures.

* **At `cgpu_open`:** where the system has residency sets (`@available(macOS 15.0, *)`), the shim makes one set (`newResidencySetWithDescriptor:`) and attaches it to the queue (`addResidencySet:`). Elsewhere there is no set, and the shim does what it does now.
* **At `cgpu_alloc`:** the new buffer is added to the set (`addAllocation:`) and the set is marked changed. The shim does not commit at each allocation: a session makes its buffers one after another at its open.
* **Before a command buffer is committed** (`cgpu_flush`, `cgpu_launch`, the serial and profile paths): if the set changed, it is committed (`commit`) and asked for residency (`requestResidency`). So the first commit after a session's open makes all its buffers resident at once.
* **At `cgpu_close`:** the set's allocations are removed, the set is detached from the queue and released, before the buffers are.
* **A switch to turn it off:** `CANCHOGPU_NO_RESIDENCY`, read once in `env_load` as the other switches are (#344). It is for measuring, as `CANCHOGPU_NO_OVERLAP` is.
* **The profile line shows the scheduling.** `CANCHOGPU_PROFILE=1`'s `sync:` line gains `sched X ms`, the last command buffer's `kernelEndTime - kernelStartTime`. That is 23.8's first next step, so that any run can see it.

**What it keeps resident:** every buffer the session allocates, as the probe did: about 30 GB at 256 tokens a pass, 27 GB at 128. The weights are most of it, and they are read by every pass and step. The OS can no longer page these buffers out while the session is open. That is the trade: other processes on the machine get less room. Today the server's footprint is already that size and is read in full by every pass.

### 24.3 How it is held

* **Answers unchanged.** Residency does not change what a kernel computes. The Metal tests the gate runs on macOS (`tests/advise.sh`, `tests/overlap.sh` against the mock, the toy and step tests on the CPU session) still pass. Run by hand on the Metal device: the first-token logits of 22.8's method at 128 and 256 tokens a pass equal, to the bit, the same run with `CANCHOGPU_NO_RESIDENCY`.
* **The shim's own test**, a new case in `tests/advise.sh`, the test that builds and runs the real shim (renamed in the test's text to "the Metal shim"): with the set and without it, a small session's answers are the same bytes; and `cgpu_close` then `cgpu_open` again allocates and runs, so the set is released and made again.
* **The profile line**: `tests/advise.sh` checks that `CANCHOGPU_PROFILE=1` prints `sched` with a number.
* **Done when** the above hold and, on the server, the load printed:
  * a pass buffer at 256 is scheduled in under 2 ms on average;
  * the 24k prompt at 256 is read faster with the set than with `CANCHOGPU_NO_RESIDENCY`, three runs each, in alternation;
  * the server's time to be ready is measured with and without the set. (Corrected in place after 24.5: the server binds its port before it loads and sets up the session (`qwen4/serve-metal-main.cho`, `run`), and prints "listening" after. A connection made in between waits. So the setup is the first request's wall time, less the time the server logs for the request, which starts when the request is handled.)

### 24.4 What it will not be

* Several sets, or a set per phase: one set for the session.
* Removing buffers from the set before close: a session frees nothing before it closes.
* The host's part of 23.8 (the 12 to 18 s by which 256 is still slower than 128). That is the next measure after this, with the server's main thread sampled at both sizes. (24.5 placed it: it is the server's setup of the session, before its first request, not the reading of the prompt.)

### 24.5 Results **[measured, 2026-12-11, M4 Max with 64 GiB, load average 2.7 to 4.2]**

Built as 24.2 says: `shim/canchogpu-metal.mm` alone; `tests/advise.sh` gained the shim's own case (`tests/resident_main.cho`).

**Answers.** The standalone session's first-token answer after 700 ids (22.8's method), at 128 and at 256 tokens a pass, with the set and with `CANCHOGPU_NO_RESIDENCY`: the same bytes, and the same bytes as 23.7's runs. The new id is 11 in all four.

**The server, the 24,484-token prompt at 256 tokens a pass,** three runs each, in alternation, with the set first. The request's time is the one the server logs, from when it handles the request. Wall is curl's time for the first request, made as soon as the port is bound, so it also waits for the server's setup:

| run | the set | wall | the request | wall less the request | a pass buffer: wait, GPU, scheduling | swap-ins |
|---|---|---|---|---|---|---|
| 1 | every buffer | 201.3 s | 171.0 s | 30.3 s | 122.6, 121.9, **0.2 ms** | 36 |
| 1 | none | 227.8 s | 198.9 s | 28.9 s | 151.0, 121.9, **28.6 ms** | 252 |
| 2 | every buffer | 199.0 s | 170.3 s | 28.7 s | 122.4, 121.8, **0.2 ms** | 0 |
| 2 | none | 228.6 s | 199.7 s | 28.9 s | 152.3, 122.0, **29.8 ms** | 12 |
| 3 | every buffer | 200.6 s | 172.0 s | 28.7 s | 123.2, 122.5, **0.2 ms** | 180 |
| 3 | none | 232.5 s | 203.3 s | 29.1 s | 154.7, 122.4, **31.8 ms** | 16 |
| (128) | every buffer | 182.2 s | 170.7 s | 11.5 s | 62.6, 62.0, 0.2 ms | 8 |

* **Done when holds.** A pass buffer at 256 is scheduled in 0.2 ms with the set, against 30 ms without. The prompt is faster with the set in all three pairs: 200.3 s against 229.6 s on average, 13 % less wall; the request alone takes 171 s against 201 s, 15 % less.
* **The setup costs the same with the set.** Wall less the request is 29.2 s with the set and 29.0 s without, on average. The server binds its port 1.8 to 2.3 s after it starts, with the set or without. So the server is ready about 31 s after it starts at 256 and 13 s at 128, with the set or without.
* **With the set, 256 reads the prompt as fast as 128:** 171 s against 170.7 s for the request. What still makes 256 slower is the server's setup: 29 s against 11.5 s. That is 23.8's 18 s, now placed (corrected there). *[measured as a difference only: what in the setup grows with the pass size is not measured. Timing the parts of `msession.setup` at both sizes is the next measure.]*
* The swap-ins are a few hundred pages at most, in both rows: nothing swaps in a way that counts.

## 25. The server's setup, timed (measured 2026-12-11; the design written before the code)

What it is for: 24.5 found that with the residency set, 256 tokens a pass reads the 24k prompt as fast as 128, and that what still makes 256 slower is the server's setup before its first request: about 29 s against 11.5 s. This section says where that time goes, and how the setup stops growing with the pass size.

### 25.1 Where the time goes **[measured, M4 Max with 64 GiB; a scratch copy of the server with timers in `run` and in the shim, not committed]**

The server's `run` (`qwen4/serve-metal-main.cho`), timed step by step, the weights already in the page cache, two runs at each size:

| passes of | to "listening" | `qserve.load` | `session.open` | `msession.setup` | the rest |
|---|---|---|---|---|---|
| 128 | 12.6, 13.6 s | 0.15 s | 1.4 s | 9.1, 10.1 s | under 5 ms |
| 256 | 30.5, 31.1 s | 0.15 s | 4.3 s | 24.1, 24.8 s | under 5 ms |

(A first run after other work read the weights from disk: `msession.setup` took 20.8 s at 128 and 41.4 s at 256.)

**What `msession.setup` spends it on.** The shim's calls in it, timed in the shim, total 2.0 s at 128 and 2.0 s at 256:

| passes of | compiles | allocations | the weights' uploads (22.6 GB) | zeroed buffers |
|---|---|---|---|---|
| 128 | 361, 13 ms | 15,952, 90 ms | 2,150 calls, 1.3 to 1.7 s | 30, 61 ms |
| 256 | 617, 22 ms | 26,512, 207 ms | 2,150 calls, 1.6 s | 30, 63 ms |

The rest is cancho's own loops. A sample of the server at 256 has 78 % of `msession.setup`'s time in the function's own code, calling nothing. The session's sizes explain it:

| passes of | programs | parameters | links | resident lines | tables | carries |
|---|---|---|---|---|---|---|
| 128 | 13,547 | 89,569 | 35,444 | 39,879 | 261 | 122 |
| 256 | 24,107 | 167,009 | 66,484 | 75,719 | 261 | 122 |

* **For each parameter, `msession.setup` looks through every link and every resident line** for the ones that name it. That is 89,569 × 75,323 ≈ 6.7e9 steps at 128, and 167,009 × 142,203 ≈ 2.4e10 at 256.
* **For each resident line, it looks through every earlier one** for one that sent the same buffer: 8e8 steps at 128, 2.9e9 at 256.
* **`session.open`'s growth** is one search: 76 % of its samples at 256 are a function that walks the list of programs comparing names, then finds the parameter by name. That is a program looked up by its name for each line that names one, through 24,107 programs. *[read from the disassembly; the function's shape is `find` in `src/phase.cho`, and `prog_index` in `src/session.cho` is another of the same kind.]*

### 25.2 The probe **[measured, a scratch worktree, not committed]**

The two loops of `msession.setup`, replaced in a scratch copy:

* The links and the resident lines indexed once by (program, parameter): a list of the first parameter's place of each program, and for each parameter of the session the link and the resident line that name it.
* The resident lines' search of the earlier ones replaced by a mark for each buffer: set for the binary tables first, then as each binary resident line is passed.

| passes of | to "listening", before | after | `msession.setup`, before | after |
|---|---|---|---|---|
| 128 | 12.6, 13.6 s | 6.4, 7.2 s | 9.1, 10.1 s | 2.9, 3.6 s |
| 256 | 30.5, 31.1 s | 9.7, 9.8 s | 24.1, 24.8 s | 3.6, 3.7 s |

* **The answers are unchanged:** the standalone session's first-token answer after 700 ids (22.8's method) is the same bytes as 23.7's runs, at 128 and at 256.
* **The standalone runs are faster too**, since they set up the same way: 27.2 s to 21.3 s at 128, and 68.6 s to 43.5 s at 256.
* With only the links and resident lines indexed, `msession.setup` took 6.5 s at 128 and 12.1 s at 256. The search of the earlier lines is the other half.
* Not in the probe: `session.open`'s search of the programs by name (4.3 s at 256).

### 25.3 The design

* **`device/msession.cho`, `setup`:** the probe's two changes, written for the session file's rules. One link to a parameter is all the session file allows: a parameter is supplied once. The index keeps the last link and the last binary resident line, as the loops did. The type check of a link stays at each parameter that has one. The marks of the buffers are as many as the session's largest buffer number, plus one.
* **`src/session.cho` and `src/phase.cho`:** the programs' names indexed once, where the session file's programs are known: a table from a name to the program's place, open addressing over the names' bytes. `prog_index` and `phase.find` look in it. The refusals are as now, with the same tags: a name that is not a program is still refused, by the same rule.
* Nothing else: the compiles, allocations and uploads are 2 s and do not grow with the pass size.

### 25.4 How it is held

* **Answers unchanged:** the gate's session tests, which hold the CPU and mock Metal sessions to their goldens, pass. By hand on the Metal device, the first-token answer at 128 and at 256 is the same bytes as 23.7's runs.
* **The refusals unchanged:** the session file's refusals (a link to no program, a parameter that is not there, a link between element types that differ) keep their tests and their tags. A new case: a session file in which two programs have names that hash to the same slot reads as it does now.
* **Done when** the server's time to "listening" at 256 is under 10 s and grows by less than 3 s from 128 to 256, two runs each with the weights in the page cache; and the 24k prompt's wall, from a server just started, is 256's under 128's.

### 25.5 Built **[measured, M4 Max with 64 GiB, the weights in the page cache]**

As 25.3 says. `src/names.cho` is the index of the programs' names. `session.open` makes it over the raw program lines, whose places are the programs', and adds each line as it compiles it, so "named twice" is the index's answer. `locate`, `phase.find` and the requests `reload` and `copy` look in it; the session record keeps it as word 14. In `device/msession.cho`, `param_base` and `by_param` index the links and the binary resident lines, and `sent_marks` holds the marks of the buffers. tests/names.sh (in the gate, on the CPU session) is 25.4's new case: four programs whose names all hash to one slot of an 8-slot index, the same session under names that take their own slots, a program named twice past two others of its slot, and a link from a name of that slot that is no program.

* **Answers unchanged:** the gate's session tests pass. By hand on the Metal session: tests/phase.sh, pick, seek, roll, choose and names pass. The standalone first-token answer after 700 ids is the same bytes as 23.7's runs at 128 and at 256. Its wall went from 30.2 s to 21.7 s at 128, and from 68.2 s to 40.7 s at 256.
* **Time to "listening"**, four runs at each size, alternating (the first two with a tiny request, the last two with the 24k prompt):

  | passes of | to "listening" |
  |---|---|
  | 128 | 10.5, 7.4, 7.6, 9.7 s |
  | 256 | 6.7, 8.2, 6.8, 10.4 s |

  From 12.6 to 13.6 s at 128, and from 30.5 to 31.1 s at 256 (25.1). **The setup no longer grows with the pass size:** the two sizes overlap, both from about 7 to 10.5 s. At 256 the time is under 10 s in three runs of four; one run took 10.4 s, and 128 has runs as slow.
* **The 24k prompt from a server just started** (24,484 tokens, one new):

  | passes of | to "listening" | the request | the two |
  |---|---|---|---|
  | 128 | 7.6 s | 169.6 s | 177.2 s |
  | 256 | 6.8 s | 173.7 s | 180.5 s |
  | 128 | 9.7 s | 170.3 s | 179.9 s |
  | 256 | 10.4 s | 172.7 s | 183.1 s |

  **256 is not under 128: it is about 3 s slower, in the request.** With the setup the same at both sizes, what is left is the request. 24.5 measured 256's request at 171 s (three runs) against 128's 170.7 (one). Here, two runs each, 256's is 2.4 to 4.1 s longer. The setup was what made 256 the slower whole (24.5), and it is gone. Passes of 256 still do not make the prompt faster than passes of 128. `scripts/qwen4-serve` is not changed: it passes 16 tokens a pass.
* **"Done when", item by item:** the time to "listening" no longer grows from 128 to 256 (held), and is under 10 s at 256 in three runs of four (one is 10.4 s). The 24k prompt's wall is not 256's under 128's (not held): it is 2 to 3 % longer.

## 26. P8b: where a pass of 128 goes, the dense products on the matrix unit, and the experts grouped at 128 (2026-12-12; 26.1 to 26.3 measured before the code)

What it is for: 22 designed the experts' grouping for passes of 256. 25.5 found that 256 does not beat 128. This section measures Ollama and this server again on the same prompts, says where the GPU's time in a pass of 128 goes, and finds two savings: one that 22 did not see, in the dense products, and the grouping, which pays at 128 already.

### 26.1 Beside Ollama **[measured, 2026-12-12, M4 Max with 64 GiB]**

Raw greedy prompts, each with a first line of its own so that nothing is cached, timed by the client. One server at a time; Ollama 0.40.21 (`qwen4:35b-a3b-nvfp4`, 32,768 positions) first and last. Generating is 257 new tokens less 1, after a prompt of 50.

| | passes of 16 (`scripts/qwen4-serve`) | passes of 128 | Ollama |
|---|---|---|---|
| generating, tokens a second | 46 | 44 | 88 to 105 (78 to 84 in the busier first round) |
| a prompt of 2,592 | 17.9 s, 145 a second | 16.2 s, 160 | 1.84 s, 1,410 |
| a prompt of 24,511 | 183.9 s, 133 a second | 164.3 s, 149 | 16.9 s, 1,450 |
| a prompt of 50, one new token | 0.38 s | 1.17 s | 0.14 s |

* The load average was 5 to 7.5 in Ollama's first round and in most of the runs at 128, and under 3 after. Ollama's first run of each long prompt (7.2 s and 38.5 s) is left out: its repeats took a quarter and under a half of that.
* **Passes of 128 answer a short prompt later**: what does not fill a pass is read a token a step, up to 127 steps. Section 27 is about that, and about why generating was slower at 128 (27.3).
* Section 16's 875 tokens a second was a prompt of 1,890 on a busy machine. The number to compare with is about 1,400.

### 26.2 Where a pass of 128 goes **[measured]**

`CANCHOGPU_PROFILE=1` on the server: a command buffer holds four layers, 1,201 launches, and the GPU runs it in about 62 ms. `CANCHOGPU_PROFILE=2` (each launch alone) over 2,816 tokens of 23.8's run names two families that take most of it:

| | each launch alone, a token |
|---|---|
| the experts (`expert8_gu_fp4_b`, `expert8_down_fp4_b`) | 3.3 ms |
| the dense MXFP8 products (`matmul_mx8_pass`) | 2.1 ms |
| the dense f32 products (`matmul_rows_pass`) | 0.25 ms |

**Launches timed alone overstate both**, since in a pass many run side by side. The 256 expert launches of one layer, for 128 tokens on layer 0's weights, take 14.9 ms alone and added up, and **8.0 ms** in one command buffer. So the experts are about 32 of a buffer's 62 ms.

### 26.3 Two savings **[measured, scratch kernels, not committed]**

**The dense products do not use the matrix unit.** `matmul_mx8_pass` takes 4 rows of x a threadgroup and multiplies them in scalar code, which is what 17.2a found best for 16 rows. With 128 rows there is enough to do better: a threadgroup decodes a tile of weights once into its memory and the matrix unit multiplies it by 64 rows (`mma`). Layer 0's largest, 8,192 x 2,048, alone:

| rows | today | on the matrix unit |
|---|---|---|
| 128 | 3.54 ms | **1.24 ms** (64 rows by 32 outputs a threadgroup, 32 columns a tile, the weights staged as f32; 1.25 to 2.3 ms for the other shapes tried) |
| 16 | 0.44 ms | 0.32 ms |

The answers differ by 3.3e-7 of a largest value of 0.56. In the server at passes of 128, with both families of dense products so, MXFP8 and f32 (new, today's, new again):

| | new | today's | new |
|---|---|---|---|
| the prompt of 2,593, three runs | 15.1 to 15.2 s | 16.7 to 16.8 s | 14.9 to 15.1 s |
| the prompt of 24,512, two runs | 157.2, 155.1 s | 170.2, 168.0 s | 153.3, 151.5 s |

**About 9 to 10 % less.** Less than the launches alone promised, for the reason in 26.2. A buffer of four layers then takes about 55.6 ms, a pass about 565 ms on the GPU, 4.4 ms a token, and the host adds about 1.2 ms a token. **[Corrected by 28.2, for passes as they are now: the host adds 1.8.]**

**The f32 products are left as they are.** What was found after both kernels were written:

* **They add no speed.** The prompt of 2,594, six runs each: 14.9 to 15.4 s with the MXFP8 products alone on the matrix unit, 15.1 to 15.3 s with both.
* **With them, a token chose another expert.** After 700 ids at passes of 128, the largest logit difference from the steps was 0.96 with both, 0.96 with the f32 products alone, and 1.9e-5 with the MXFP8 products alone (2.0e-5 for today's kernels). The first token to part is 29, at layer 19: its 8th and 9th experts' scores are 4.8e-6 apart, the two runs' scores there differ by up to 1.3e-5, and the order turns. That is a tie at the size of f32 rounding, not a wrong product: the layers before differ by 1.8e-5 at most. The first token answered was the same in every run.
* **So a comparison of logits is not a proof of a kernel on this model**: any change in rounding can turn such a tie, the MXFP8 products' too on another prompt. The kernel's own comparison (26.4) is what holds it.

**The experts' grouping pays at 128.** 22.1 expected it to need 256, for 8 rows an expert. But a chunk of 8 rows costs the same however many of them are real, and **at 128 tokens the choices fill at most `PB` + 224 = 352 chunks** (the sum over experts of `ceil(c / 8)` is at most `(8 PB + 7 x 256) / 8`). Layer 0's weights, each launch alone, the median of 8:

| chunks | gate and up, with the activation | down |
|---|---|---|
| 256 | 1.57 ms | 0.78 ms |
| 352 (`PB` 128) | 1.53 ms | 1.07 ms |
| 512 | 2.67 ms | 1.55 ms |

* **2.6 ms for the two at 128, against 8.0 ms today**, before the small kernels that arrange the rows. The form is `matvec_fp4_pass_h`'s (register fragments, `frag` 4, 32 outputs a threadgroup). One row was checked against `expert8_gu_fp4_b`: within 1.4e-9 of a largest value of 6.9e-3.
* **[reckoned]** With the arranging at 0.3 ms a layer, a pass falls by about 200 ms, 1.6 ms a token: the prompt of 24,512 in about 113 s, **about 215 tokens a second**. That is still 6 to 7 times behind Ollama.

### 26.4 The design, in slices

* **P8b1. The MXFP8 products on the matrix unit** (this change). **`matmul_mx8_mma`**, with the parameters of `matmul_mx8_pass` (`m`, `n`, `k`, `bm`), so that a model file takes either; `bm` rows a threadgroup, 64. Metal only, as every product with an f32 operand on the matrix unit is (rule `lowering` on CUDA, `docs/diffusion.md` V3c). `models/qwen4_step.model` names the pass's kernel `PMX` and its rows a threadgroup `PBX`, by default today's: a pass of 16 and the toy (`PB` 4) expand to the same session as before, and a pass of a multiple of 64 may be given `PMX=matmul_mx8_mma PBX=64`.
  * **How it is held:** cases and goldens; `tests/qwen4_dense.sh`: it answers what the scalar form answers to 1e-5 of the largest value, over every E4M3 code that is a number, at two sizes, on the interpreter (in the gate) and on the Metal device (by hand), with five mutants on the interpreter; the real model's logits after 700 ids at 128.
  * **Done when** those hold and the long prompt is read at least 7 % faster than with today's kernels, in alternating runs.
* **P8b2. The experts grouped at 128**: 22.3's kernels, with the grid `PB` + 224 chunks instead of `PB` + 256. Its "done when" replaces 22.5's: faster than 200 tokens a second at passes of 128.
* **P8b3. Two pass sizes in one session**, 128 and then 16 for what is left, so that a short prompt does not pay for long ones (26.1). Until then `scripts/qwen4-serve` stays at 16, and gains nothing from P8b1. A design of its own: it needs a second pass phase over the same caches and states. **Designed and built in section 27: the server now reads 128 and then 16.**

### 26.5 P8b1, built **[measured, 2026-12-12]**

The server at passes of 128, `PMX=matmul_mx8_mma PBX=64` and the model file's defaults in turn, twice each, the load average 3 to 6.5:

| | matrix unit | today's |
|---|---|---|
| the prompt of 2,594, six runs | 14.9 to 15.1 s | 16.3 to 16.8 s |
| the prompt of 24,513, four runs | 152.5 to 155.4 s, 159 tokens a second | 167.1 to 169.0 s, 146 a second |

**"Done when" holds:** the long prompt takes 8.4 % less time (153.9 s against 168.1 s, the means), and the slowest run with the matrix unit is faster than the fastest without. The logits after 700 ids are within 1.9e-5 of the steps', and the kernel answers what the scalar one does on the interpreter and on the Metal device.

### 26.6 P8b2, built **[measured, 2026-12-13]**

**Eight kernels, not 22.3's seven.** The router's `cnt[t, e]` is the place of expert e among token t's logits, so "t chose e" is `cnt[t, e] < 8`, and no choice has to be compared with every other. A store takes a `pick`ed index, so a token's row is written straight to its place and no table of tokens is needed.

| kernel | what it writes |
|---|---|
| `moe_group_chunks` | for each expert, its chunks of 8 rows: the j with count > 8 j |
| `moe_group_first` | for each expert, its first chunk and the one after its last |
| `moe_group_expert` | for each chunk, its expert: how many experts end at it or before |
| `moe_group_place` | for each choice, its row: 8 times its expert's first chunk, and how many tokens before took that expert |
| `moe_group_rows` | each token's row of x at its 8 places |
| `expert_gu_grp`, `expert_down_grp` | a chunk's products, its expert decoded once for 8 rows |
| `moe_ungroup` | each token's 8 rows weighed and summed in slot order |

`models/qwen4_step.model` takes them with `GROUP=1` (default 0, which expands to the session it was). The chunks are `GC`, `PB` + 224 rounded up to 32. The session at passes of 128 falls from 89,310 lines to 13,190. The rows that fill an expert's last chunk are never written, and nothing after the products reads what comes of them.

**Right:**

* `tests/qwen4_group.sh`, in the gate: for 32 tokens and 64 experts, the places and the chunks' experts are awk's own arrangement exactly, and each token's row is the per-token kernels' within 1e-5; with experts taken by 8, 9, 16, 24 and 32 tokens; nine mutants killed. By hand the same two comparisons hold on the Metal session.
* **`moe_group_rows` needs distinct places**, which `moe_group_place` gives (the first bullet). The emulators' random inputs are not distinct, and the gate's first run found the race they make. `tests/given_emu.sh` runs the kernel on both emulators with distinct places: the interpreter's answer, no race; with one place given twice, the race is found. The random cases are listed in `tests/cuda-emu-known.txt` under a kind of their own, `distinct`, and must keep failing as a race.
* `tests/qwen4_step.sh`: the toy's grouped passes answer what its steps do, with two mutants of the model file.
* The real model after 700 ids at passes of 128: the logits are within 2.1e-5 of the steps'. 26.3's warning about near ties holds here too.

**Fast:** the server at passes of 128 with P8b1's products, grouped and not in turn, twice each, the load average 3 to 6.7:

| | grouped | not grouped |
|---|---|---|
| the prompt of 2,594, six runs | 10.3 to 10.5 s, 250 tokens a second | 15.1 to 15.4 s, 171 |
| the prompt of 24,513, four runs | 108.0, 109.5, 114.5, 122.3 s: 216 tokens a second at the mean | 150.7 to 159.9 s, 157 |

**"Done when" holds:** 216 tokens a second at the mean against the 200 asked; the slowest run, the first long prompt of a fresh server, is just over it (200.5). With P8b1 the long prompt goes from 168 s to 114 s. Ollama's 16.9 s (26.1) is still 6.7 times faster.

## 27. P8b3: two pass sizes in one session (design, 2026-12-14, written before the code; 27.1 to 27.3 measured on a prototype; built 2026-12-14, 27.8)

What it is for: passes of 128 read a long prompt 1.7 times as fast as passes of 16, and answer a prompt of 50 tokens almost three times later (26.1), because what does not fill a pass is read a token a step. So `scripts/qwen4-serve` still reads 16 tokens a pass, and gained nothing from P8b1 and P8b2. This section puts both sizes in one session: passes of 128 while one fits, then passes of 16, then steps.

The prototype is a scratch copy, not committed: the model file with its pass phase written out a second time under other names, and the server choosing between the two. Every figure is the Metal server at 32,768 positions, M4 Max with 64 GiB, the `step2` weights; a raw greedy prompt with a first line of its own, timed by the client; the load average 4 to 11.

### 27.1 The prompts **[measured, 2026-12-14]**

One new token. Each cell is the range of its runs: two servers at 16, one at 128 and two at 128 then 16, each prompt three times a server (the prompt of 2,594 twice, the longest once, and at 16 on one server only):

| a prompt of about | passes of 16 (shipped) | 128 (P8b2) | **128, then 16** |
|---|---|---|---|
| 52 | 0.43 to 0.50 s | 1.22 to 1.33 s | **0.45 to 0.46 s** |
| 143 | 1.02 to 1.23 s | 0.81 to 0.85 s | **0.83 to 0.85 s** |
| 232 | 1.72 to 1.77 s | 2.98 to 3.04 s | **1.32 to 1.34 s** |
| 428 | 3.11 to 3.18 s | 2.42 to 2.77 s | **1.85 to 1.89 s** |
| 816 | 5.64 to 5.89 s | 3.77 to 3.88 s | **3.25 to 3.33 s** |
| 2,594 | 18.2 to 18.3 s | 9.9 to 10.1 s | **9.4 to 9.7 s**, 270 tokens a second |
| 24,513 | 191.8 s, 128 a second | 111.0 s | **108.3, 107.0 s**, 228 a second |

* **Two sizes are as fast as 16 at the shortest prompt and faster at every other.** Against 128 alone they lose nothing beyond the runs' spread.
* **The other size tried for the rest, 32, is no better**: 0.75 to 0.77 s at 54 tokens, and 2 to 8 % slower from 145 tokens to 818, the same at 234 and at 2,596.
* `matmul_mx8_mma` in the small pass was tried with `bm` 16 and is refused (`lowering`: its tile of 32 outputs does not split at 16 rows). 26.3 saw 0.32 ms for 0.44 at 16 rows with other tiles; the small pass keeps `matmul_mx8_pass`.
* Ollama's 1.84 s and 16.9 s (26.1, not run again) are still 5 and 6.4 times faster.

### 27.2 What holding both costs **[measured]**

| | 16 | 128 | 128 and 16 |
|---|---|---|---|
| the session file, expanded | 21,484 lines, 4,267 programs | 13,204 lines, 3,267 programs | 28,445 lines, 6,008 programs |
| to "listening" | 7.6, 7.8 s | 7.6 s | 6.3 to 9.6 s, seven runs |
| the server's footprint | 24 GB | 28 GB | 29 GB |
| after 700 ids, the largest logit difference from the steps' | 1.6e-3 | 2.1e-5 | 2.1e-5 |

* **The second size costs 1 GB**: the weights, the tables, the caches and the states are found by their file, their roll or their `share`, whatever the number of phases. **Against the shipped server the cost is 5 GB**, nearly all the pass of 128's own buffers. A machine with 32 GB that runs the shipped server may not run this one, so the small form stays to be asked for (27.4).
* The session of the last row read its 700 ids in 5 passes of 128, 3 of 16 and 12 steps. The new id is 11, as in every other form.
* **Nothing in `src/session.cho` or `src/phase.cho` has to change**: a session may have several phases already (`docs/resident.md` section 35), a parameter may be shared by one of each, and a roll is stored once in each.

### 27.3 A generated token was slower with a large pass loaded, and why **[measured]**

26.1 had 44 generated tokens a second at 128 against 46 at 16 and did not say why; no pass runs while an answer is generated. Two answers of 257 tokens a server, the prompt's time taken off, ms a token:

| | 16 | 128 in the session (alone, or with 16 or 32) |
|---|---|---|
| as it is | 22.3 to 22.7 (two servers) | **23.8 to 25.2** (seven servers) |
| with the change below | 22.1, 22.2 (one server) | **22.1 to 22.5** (two servers) |

**Before each request, `on_device` (`device/msession.cho`) encodes the inputs of every phase, and only then asks whether the phase is the request's.** So a step encoded the pass's 128 rows of 2,048 n-gram numbers, 262,144 numbers that it did not send: about 2 ms a token. Asking first removes it. The runs alternated: with the change, without, with.

### 27.4 The design

* **`device/msession.cho`**: an input is encoded only when its phase runs. The answers do not change, since what was encoded was dropped.
* **`models/qwen4_step.model`**: the pass's blocks take their size and its settings as arguments, `(PB, PBM, PBX, PMX, GROUP)`, which shadow the file's constants, so the bodies stay as they are and are written once. The programs carry the size in their names, `Q128A3op` and `Q16A3op` for `QA3op`. (A text argument cannot be put before a letter, `${q}A`: the model language refuses a text in an expression. The number can, and needs no change to the language.) `GC` is computed in the block.
  * **`TB`**, the tokens of the second phase `tail`, by default 0: none. Its products are the scalar ones at `PBM` 4 and its experts are not grouped: at 16 tokens, grouping would run 256 chunks for 128 choices.
  * With `TB=0` the session is today's under the new names.
* **`qwen4/qserve.cho`**: one function says how many of a prompt's tokens the next line reads: `PB` while that leaves one more, else `TB` while that leaves one more, else 1. The three places that now each test for a pass (the ranges to read ahead, the line, the answer taken) ask it. The line starts with `pass 1` or `tail 1`. **The prototype shows why it must be one function:** two of the three had the new rule and the line the old one, and the server answered correctly, only slowly.
  * Refused (`qwen4-session`): a `tail` with no `pass`, a `tail` of one token, and a `tail` not smaller than the `pass`.
  * What the server says when it starts names both sizes.
* **`tests/qwen4_gpu.cho`**: `drive-pass` takes `PB` or `PB,TB`.
* **`scripts/qwen4-serve`**: passes of 128, grouped, on the matrix unit, then of 16, by default. **`--pass 16`** asks for today's session, for a machine without the 5 GB; any other number is a usage mistake.

### 27.5 How it is held

* **In the gate:**
  * `tests/qwen4_step.sh`: the toy with passes of 8 and then 4 (8 grouped and not), through a prompt that takes both and steps: every step's id and logits are the steps'. Mutants, each in the `tail` alone: a state not shared (each of the three), and its keys rotated by the wrong angles. (This said "its keys stored from the first phase's program": the session refuses such a file, a roll stored twice in a phase, so it is no mutant.)
  * `tests/qwen4_serve.sh`: the server's lines are `drive-pass 8,4`'s byte for byte, with prompts that end on each edge: one more than a pass, one more than a tail, exactly a pass, exactly a pass and a tail, and an end token inside a tail. The number of lines of each kind is checked, since a server that never uses the `tail` answers correctly. A mutant: a `tail` that counts in a state of its own. The three refusals. (The server's own mutants, each of the two choices off by one among them, need a build each and are run by hand, as the test's head says of the others: 27.8.) A conversation that goes on from the last request.
  * `tests/phase.sh`: three phases in one session, two of them sharing one state with the session's own.
  * The expansions at `PB` 4, 16 and 128 without a `tail` are today's once the names are put back.
* **By hand, on the Metal device:** the same session tests, and the logits after 700 ids.
* **Done when**, on the server that `scripts/qwen4-serve` starts, against main's, two servers each in alternation:
  * a prompt of 24,500 tokens is read at 200 tokens a second or more;
  * no prompt of 27.1's lengths takes longer than main's by more than 5 %;
  * a generated token takes no longer than main's by more than 2 %;
  * the footprint is under 30 GB.

### 27.6 Slices

One change, in two commits that each pass alone: the inputs encoded for the request's phase only (27.3), then the rest.

### 27.7 What it will not be

* **A pass partly filled.** A prompt of 128 and 120 more still takes 7 passes of 16 and 8 steps for the rest, about 1 s **[reckoned from 27.1's rows]**, where a pass of 128 takes about 0.45 s. Reading the rest in a pass padded to 128 would halve that. But the recurrences would have to stop at the last real token and the caches and the count go up by fewer than the stride: a change to phases themselves, for at most half a second a prompt.
* **Faster experts or products**: a pass of 128 is P8b2's.
* **Nearer Ollama on long prompts than 6 times.** Where the rest of a pass goes was last measured in 26.2, before P8b1 and P8b2, and should be measured again before another design. **[Done: section 28.]**

### 27.8 Built **[measured, 2026-12-14]**

As 27.4 has it; `src/session.cho` and `src/phase.cho` are unchanged. `scripts/qwen4-serve` against main's (f1667c8), each from its own launcher, two servers of each in alternation, the load average 5 to 8. Seconds for one new token, the range of all the runs of both servers (three a server; the prompt of 2,594 twice, the longest once):

| a prompt of | main, 16 | **now, 128 then 16** | |
|---|---|---|---|
| 52 | 0.439 to 0.451 | **0.444 to 0.471** | 2 % more on average |
| 143 | 1.22 to 1.25 | **0.80 to 0.83** | 1.5 times as fast |
| 232 | 1.71 to 1.75 | **1.30 to 1.32** | 1.3 |
| 428 | 3.12 to 3.16 | **1.83 to 1.88** | 1.7 |
| 816 | 5.83 to 5.91 | **3.24 to 3.29** | 1.8 |
| 2,594 | 18.2 to 18.3 | **9.5 to 9.8** | 1.9 |
| 24,513 | 191.5, 191.6 | **108.4, 106.5**, 226 and 230 tokens a second | 1.8 |
| an answer of 257 tokens to 52 | 6.25 to 6.28 | **6.19 to 6.24** | about 22.5 ms a token, main 22.7 |
| the footprint | 24 GB | **29 GB** | |

* **27.5's four conditions hold**: 200 tokens a second or more, no length more than 5 % slower, a generated token no slower, under 30 GB.
* **The compiler.** The table's servers, both sides, were built by a49ea779. Built by 0.1.2 (431f7628), which main pins, and run again two hours later, two servers of each in alternation, an answer of 257 tokens took 6.41 to 6.45 s on main's and 6.37 to 6.42 here, about 23.4 and 23.3 ms a token. Main's server built by a49ea779 was then as slow (6.40 to 6.46 s), so the 0.7 ms is the machine's, not the compiler's. The prompt of 24,500 tokens: 103.3 s, one run.
* **`--pass 16`** is main's server: 24 GB, and its times but at 816 tokens, 5.63 to 5.64 s.
* **The logits after 700 ids** (5 passes of 128, 3 of 16, 12 steps): 2.11e-5 at most from the steps', the new id 11 in both, as the prototype had.
* **The session files.** With no `tail`, the expansions at `PB` 4, 16 and 128 (grouped and not, with the logits and without) are line for line what main's model file gives, the names put back; with one, the `tail`'s 15,239 lines are those of a pass of 16.
* **The session tests on the Metal device**: `tests/phase.sh` and `tests/qwen4_step.sh` pass there as on the CPU.
* **Seven mutants of the server, by hand, all killed** by `tests/qwen4_serve.sh`: each of the two choices one token early and one late, a `tail` never used, a `tail` sent as `pass`, and its answer taken for a pass's.
* **Ollama** (26.1's figures, not run again) is still about 5 times faster at 2,594 tokens and 6.3 at 24,513.

## 28. Where a pass of 128 goes now (measured 2026-12-14, after P8b1 to P8b3; no code changed)

What it is for: 27.7 asked for this before another design. The server of 27.8 (main at f52603b, M4 Max with 64 GiB, `scripts/qwen4-serve`, 32,768 positions), the load average 2.4 to 5.6.

**The answer: of the 550 ms a pass takes in a prompt of 24,512 tokens, the GPU works 313 and waits for the host for the rest.** The host's share is 42 %, and it grows along the prompt. On the GPU, one product takes 19 %, and most of that is the way it is cut up.

### 28.1 How it was measured

* **The waits.** A scratch copy of the shim writes, for each `cgpu_sync`, the clock at the first launch, at the wait's start and at its end, and the buffer's GPU time.
* **The GPU, by what really runs together.** `CANCHOGPU_PROFILE=2` runs each launch alone and so overstates what runs side by side (26.2). The scratch shim instead ends the command buffer at each barrier, commits it without waiting and reads all their times at the next wait: a time for each set of launches between two barriers. The kernels keep their order and their company. The prompts took 3 % longer than without it (109.2 s against 105.7 and 106.6; 9.8 to 9.9 s against 9.4 to 9.6), and a pass's GPU time reads 329 ms where the plain buffers say 313. So its figures are about 5 % high.
* **The host.** `sample` of the server for 15 s, twice in the long prompt. The binary has no names for cancho's functions (21.7); they were found by their signatures and calls in `cancho build --emit ll`'s text.

The instruments are not committed.

### 28.2 A pass **[measured: the prompt of 24,512, 191 passes, 105.9 s]**

A pass waits eleven times: at each of its ten choices and at its end.

| passes | wall | the GPU | the host before the first launch | the host at the choices |
|---|---|---|---|---|
| 2 to 32 | 483 ms | 313 | about 107 | 63 |
| 33 to 64 | 551 | 313 | 110 | 122 |
| 65 to 96 | 557 | 313 | 107 | 131 |
| 97 to 128 | 569 | 313 | 110 | 139 |
| 129 to 160 | 568 | 313 | 106 | 143 |
| 161 to 191 | 576 | 313 | 105 | 152 |

(The first row's third figure is the wall less the others: the first pass has no pass before it to measure from.) Encoding a buffer's launches takes 0.16 ms and the wait ends about 0.3 ms after the GPU does: neither matters.

**26.3 put the host at about 1.2 ms a token; it is 1.8.**

### 28.3 The host **[measured: two samples of 15 s, about a third and two thirds into the prompt; the milliseconds are the share of a pass of 551 and 570]**

| | first | second | ms a pass |
|---|---|---|---|
| waiting for the GPU | 59.2 % | 55.5 % | 326, 316 |
| **before a pass: the n-gram rows** | | | |
| opening, reading and closing the table's files | 6.8 % | 8.0 % | 37, 46 |
| telling the kernel of the reads (21) | 2.1 % | 1.8 % | 12, 10 |
| decoding the rows | 1.1 % | 1.0 % | 6, 6 |
| **writing them as decimal text** | 4.9 % | 4.6 % | 27, 26 |
| **reading that text back as numbers** | 4.1 % | 4.1 % | 23, 23 |
| **at the choices** | | | |
| **decoding the scores read back** | 13.2 % | 11.0 % | 73, 63 |
| choosing (`src/choose.cho`) | 5.8 % | 11.2 % | 32, 64 |
| encoding the lists, and the inputs | 2.1 % | 2.1 % | 12, 12 |

* **The server writes 262,144 numbers as text for itself.** `qserve.next` makes a request line, as a client of the session would, and `session.fill_inputs` in the same process parses it: about 50 ms a pass, 9 %.
* **The scores are decoded whole.** Each choice reads back 128 rows of 8,192 scores, a place for every group of the 32,768 positions, however few the prompt has reached: 10.5 million numbers a pass, a byte at a time. Only the choosing grows with the position.
* **The opens are most of the reads' cost.** Of the first line's 1,824 samples, 1,409 are in `open`, 226 in `pread` and 56 in `close`. 21.7 left open whether P7b (files held open) would pay for a pass: it is worth about 32 ms, 6 %.
* **P6a's question (19.2) has its table.** The read-back, the choice and the sending are 21 and 24 % of the time. That is under the 30 % at which section 19 said P6b, the choice on the device, follows; 20.3 put all the host's work but the table's reads at 14 %. But 19.2 counted only the host's work. While it lasts the GPU has nothing to do, and it is now the largest single thing left.

### 28.4 The GPU **[measured: the same prompt, 191 passes, 1,297 sets of launches a pass, 329 ms]**

| | ms a pass | |
|---|---|---|
| **the hyper-connections** (80 a pass) | **94** | 29 % |
| their product down, 8,192 to 256 | **62.4** | 19 % |
| the mixing, with its f16 products | 18.7 | |
| their product up, 256 to 8,192 | 6.9 | |
| **the experts and the shared MLP** (40) | **91** | 28 % |
| the grouped products | 68.3 | 21 % |
| the shared MLP | 16.8 | |
| the router and the arranging | 5.6 | |
| **the gated-delta layers** (30) | **80** | 24 % |
| the state, `delta_step1_r`, one token after another | 34.5 | 10 % |
| the products in and out | 42.2 | |
| **the full-attention layers** (10) | **63** | 19 % |
| the attention and its scores | 29.9 | |
| the f32 product in (`matmul_rows_pass`, 8,192 outputs) | 17.0 | |
| the indexer's scores | 6.5 | |

It is the same at 2,594 tokens (328 ms): nothing on the GPU grows with the prompt.

**The product down takes 0.78 ms and the product up 0.086, with as many weights and as many sums.** `matmul_mx8_mma` gives a threadgroup 64 rows and 32 outputs, so 256 outputs are 16 threadgroups, on a GPU of 40 cores, and each goes through 8,192 columns one tile after another. Two ways to cut it, tried in scratch kernels in the server, a prompt of 2,594 to 2,598 tokens twice, 40 passes, timed as in 28.1:

| | threadgroups | ms each | ms a pass |
|---|---|---|---|
| as it is: 64 rows, 32 outputs | 16 | 0.780 | 62.4 |
| 32 rows, 32 outputs | 32 | 0.505 | 40.4 |
| 32 rows, 16 outputs | 64 | 0.695 | 55.6 |
| 16 rows, 16 outputs | 128 | 0.465 | 37.2 |
| 16 rows, 8 outputs | 256 | 0.662 | 52.9 |
| **the columns in 8 parts**, 64 rows, 32 outputs, then a sum | 128 | 0.115 and 0.006 | **9.7** |
| the columns in 8 parts, 32 rows | 256 | 0.136 and 0.006 | 11.4 |
| the columns in 4 parts, 64 rows | 64 | 0.206 and 0.004 | 16.8 |

(Two schedules with tiles of 64 columns were slower than the same with 32.)

* **Smaller threadgroups are not enough; shorter ones are.** The number of threadgroups alone does not explain it: 64 and 256 of them are slower than 32. Cutting the columns, so that a threadgroup goes through 1,024 and not 8,192, takes the product to about a sixth.
* **That prompt then takes 8.8 to 9.0 s** (8 parts, at 32 and 64 rows, two runs each) against 9.8 to 9.9, both with the instrument on: about 10 %.
* **It is the same product.** On the Metal device, 32 rows by 64 outputs by 8,192 columns, the parts' sum is within 2.3e-4 of the scalar kernel's answer, of a largest value of 432; today's kernel is within 8.6e-4. With one part's columns read from the wrong place the difference is 590.
* **Not settled: the logits move more than before.** After 700 ids the largest difference from today's passes is 1.6e-3 (8 parts) and 1.4e-3 (4), where today's passes differ from the steps by 2.1e-5; the next id is the same. **[Corrected, 31.1: the 1.6e-3 and 1.4e-3 were against today's passes, not the steps.]** And the greedy answer to the prompt of `p40.txt` parts from today's at its first token, both being sensible text. 26.3 found that a change in rounding can turn a near tie between two experts, which would do this, but that is not shown here. A design has to show it before it changes the kernel. **[Settled, 31.1: it is a tie. The two runs agree within 7.3e-4 until token 248, where a router's 8th and 9th scores are one unit of f32 rounding apart and the 8th expert turns; the scalar products turn such ties too.]**

### 28.5 What follows **[reckoned from the tables]**

| | a pass | tokens a second |
|---|---|---|
| now | 550 ms | 230 |
| the rows handed over as numbers and not text | 500 | 255 |
| and the product down in 8 parts | 450 | 285 |
| and the scores not decoded on the host one number at a time | 380 | 335 |
| the host's work all gone or done while the GPU runs, and the product down | 265 | 480 |
| Ollama (26.1) | 88 | 1,450 |

* **First the host, and first what is only waste**: the text (50 ms) and the decoding of scores no group has (most of 63 to 73 ms early in a prompt, less later). Neither needs a new kernel. **[Designed, and measured on a prototype: section 29. The two are worth 172 ms a pass, with the choice itself made faster.]** Then the opens (P7b, about 32 ms).
* **Then the choice on the device** (19.3). It is the only one of these that also lets a pass run as one submission. **[Corrected, 29.6: after section 29 it saves about 25 ms, and is not next.]**
* **The product down** is a small change with a large share, once 28.4's last point is settled. **[Settled and designed: section 31.]**
* **All of it together leaves Ollama about 3 times faster.** The rest is the GPU's own 260 ms: the experts, the delta rule's tokens one after another, and the dense products.

## 29. The host's waste in a pass: the rows as bytes, and the choice made from the scores' bytes (design, 2026-12-14, written before the code; 29.2 measured on a prototype)

What it is for: 28.5's first step, the two costs of a pass that need no new kernel: numbers written as text and read back in the same process, and scores decoded that nothing reads.

**The answer of the prototype: the prompt of 24,488 tokens goes from 108.5 s to 75.6, and every answer is the same to the byte.**

### 29.1 What is wasted **[read]**

* **The rows.** `qstore.ple_row` leaves a token's 2,048 numbers as f32 bytes, which is what the device takes. `qserve.next` writes them as decimal text; `session.fill_inputs` parses it (for each number two pieces of text and a JSON parse) and rounds; `devcodec.encode` makes the bytes again.
* **The scores.** At each choice `devcodec.decode` makes 128 x 8,192 bit patterns into numbers by arithmetic (`f32.from_bits32`: a `ldexp` each), though row `b` of a pass at position `j` can only choose among its `(j + b + 1) / 4` complete groups, and none is read while they are 512 or fewer.
* **The choice.** `choose.index_groups` finds the 512th largest by a quickselect over a copy of the row, then writes a mask of all 8,192 groups and reads it to write the list as numbers, which `devcodec.encode` turns into bytes, again by arithmetic.
* **The language has had the conversions since these were written:** `f32_of_bits`, `bits_of32`, `float_of32` and `f32_of` are built in from edition 9, an instruction each. `src/f32.cho`, `src/devcodec.cho` and `src/choose.cho` are edition 5.

### 29.2 The prototype **[measured 2026-12-14, M4 Max, the load average 4 to 8: another job was running]**

A scratch copy of main at 5b57bf8 with both changes, its server started by `scripts/qwen4-serve` (32,768 positions) after today's on the same weights. One run of each line but where two figures are given.

| `/api/generate`, raw, temperature 0 | today | the rows alone | both |
|---|---|---|---|
| 2,570 tokens, 1 new | 10.2, 9.9 s | 8.5, 8.4 | 8.1, 7.9 |
| **24,488 tokens, 1 new** | **108.5 s** | **96.0** | **75.6** |
| 24,488 tokens, 33 new | 107.2 s | | 75.2 |
| the prompt's tokens a second, the long one | 226 | 255 | **324** |
| 27 tokens, 256 new | 6.16 s | | 6.07 |

* **A pass of the long prompt: 568 ms, then 502, then 396.** The rows are 65 ms of it and the choice 107.
* **The answers are the same bytes**, today's and the prototype's, in the six requests compared (two prompts of 33 new tokens and one of 256 among them). They should be: nothing the GPU is given changes.
* **A step gains nothing to speak of.** It has one row and, at the lengths tried, no choice to make.

Apart from the server, over the scores and lists of one pass (10 choices of 128 rows, made-up scores), three runs:

| ms a pass | at 8,192 positions | at 14,336 | at 26,624 |
|---|---|---|---|
| today: the decoding | 86 to 92 | the same | the same |
| the choice | 44 to 47 | 59 to 61 | 89 to 90 |
| the lists encoded | 10 to 12 | 9 to 10 | 9 to 11 |
| **from the scores' bytes to the lists'** | **17 to 18** | **23 to 24** | **32 to 34** |

The decoding alone, with the built-in conversions and nothing else changed, is 8 ms.

* **The lists are the same.** 300,000 rows of 1 to 90 groups, with ties, zeros of both signs, infinities and numbers that are none (191,837 of them with a choice to make) gave the lists of `choose.index_groups`, byte for byte, **once the scores under -3.4e38 were left out. With them 1,772 differ, and it is today's code that is wrong [until H2]:** `choose.seen` puts a number that is none at -3.4e38, so above minus infinity, where its comment says it is below every number. The indexer's scores are sums of `relu` and are never negative, so no answer has been touched by it.
* **Five mutants of the new choice** (a NaN ranked by its bits, a negative score's sign dropped, a tie taken past 512, two wrong bounds of a bucket): the 300,000 rows showed all five, two of them by stopping the program.

### 29.3 H1: the rows handed over as bytes

**A request of numbers.** The session gains a second way to be asked, beside its line: a phase and the inputs of that phase, in the session file's order, as little-endian f32 one after another in the byte pool.

* **`msession.ask_bytes`** uploads each input's slice as it is: no decode, no encode. **`given.ask`** (`src/given.cho`; the CPU server, which the gate runs) decodes them into the interpreter's numbers. [The design had it in `src/session.cho`, which has 15 lines left under its ceiling.]
* **Refused, with the rule `session`:** a length that is not four times `input_count`; a phase the file does not have; an input that is not f32. The servers ask the last once, when the session is opened.
* **`qserve.next`** writes the ids and the rows there, for a pass, a tail and a step alike, so there is one way and not two. `restart` and `seek` stay lines. One request is one step: no server asks for more.
* **The line's room goes from 7.3 MB to 1.05** (128 tokens of 2,049 numbers).
* **The trace.** `--trace` prints each line asked, and `tests/qwen4_serve.sh` reads the ids and the rows from it. It stays, byte for byte, and is written **from the bytes the session is given**, only when it is asked for: the tests then read what was sent, and not a text made beside it.
* **The stdin session and Kolibri's server keep their lines.** A request of theirs is a few numbers.

### 29.4 H2: the choice from the scores' bytes

**One selection for both sessions**, in `src/choose.cho`, over whole numbers that are in the order of the scores: an f32's bits, less the sign, negative when it has one; -0 is 0; what is no number is below all of them, minus infinity too (the comment's rule, now kept).

For a row of `C` complete groups, more than `TOP + FIRST + LAST` (under that every group is taken and no score is read):

1. each group's key, and a count of the keys by their upper 11 bits (a bucket for the negative ones);
2. from the top, the bucket the `TOP`-th largest is in; its keys alone, and the edge among them by the same counting on what bits are left;
3. the groups above the edge and the earliest of those at it, written at once as the list's f32 bytes; then the tail, then -1.

Three passes over a row and no sort; only the `C` groups are looked at, not the 8,192.

* **The Metal session** gives it the bytes it downloaded and uploads the bytes it wrote. **The CPU session** gives it the same keys from its numbers and reads the list into them. So the selection the gate tests is the one the device uses.
* **`FIRST` and `LAST`** are taken as now: groups outside the competition. The prototype had them at 0 only, as Qwen4 does.
* **`choose.mask` and the plain `index`** (Kolibri's) stay as they are. They could use the same selection; that is a change to Kolibri, with its own model to run, and not part of this.
* **`devcodec.encode` and `decode`** use the built-in conversions for f32. Every device program gains it; the bits are the same, which a test holds (29.5).
* The download stays whole, 4 MiB a choice: it is a copy in memory.

### 29.5 How it is held

* **The codec:** a new test program, each f32 whose lower 16 bits are one of 8 patterns (524,288 of them) both ways against `f32.from_bits32` and `f32.bits32`, which stay as the reference.
* **The choice:** the 300,000 rows of 29.2, with `FIRST` and `LAST` too, against a plain statement of the rule in the test (sort, then take), not against the code it replaces; minus infinity beside a number that is none, as a case by name. The five mutants. `tests/choose.sh`, whose lists awk makes, its checks unchanged. **[It had no choice of groups in a phase of more than one row, which is what a pass is: three were added, 29.9.]**
* **The requests:** `tests/qwen4_serve.sh` unchanged and passing is the test that the trace is the same. New: each refusal of 29.3; and a mutant that swaps two rows of a pass, which the toy's answers must show.
* **The device's side** is not run by the gate (`tests/overlap.sh` runs the Metal session against a mock that computes nothing). By hand: the toy and the step on the Metal session, and the model as below. The mock can show the bytes uploaded: it now writes them to a file when asked, and `tests/overlap.sh` holds the lists a choice sends (29.9).
* **The model:** the six requests of 29.2, the same bytes as main's answers; the needle of 18.7 at 24,172 tokens.

**Done when** those hold, the gate passes, and the 24,488-token prompt takes 80 s or less, three times, the load printed.

### 29.6 What is left, and the order after it

| of a pass of 396 ms **[reckoned from 28.2, 28.3 and 29.2]** | ms |
|---|---|
| the GPU | 313 |
| the n-gram table's files opened, read and closed, and the kernel told | 47 to 56 |
| the choice from the bytes | 17 to 34 |
| the rows decoded | 6 |

* **The choice on the device (P6b, 19.3) loses most of its case:** it would save about 25 ms of 396 and the ten waits, not the 110 to 130 of 28.3. It is not next.
* **Next for the host is P7b**, the files held open: about 32 ms. **[Measured in 30.1: 31 to 33 ms; designed in section 30 as a pass's reads a shard at a time.]**
* **Then the GPU's product down** (28.4): 53 ms of 313, once the moved logits are explained. It is now the largest single saving known.
* **Both together would make a pass about 310 ms, 410 tokens a second.** Ollama's is 1,450 (26.1).

### 29.7 Slices

* **H1**, the rows as bytes. **H2**, the codec and the choice. Each with its tests, its mutants and the times of 29.2 again; a pull request each. Neither needs the other.

### 29.8 H1 as built **[measured 2026-12-14, M4 Max, the load average 4.5 to 7: the gate was running]**

* **The times:** 2,570 tokens in 8.5 and 8.4 s; 24,488 tokens in 96.5 s (one run); 27 tokens with 256 new in 5.9 s. The prototype's, and the answers are the same bytes as main's in the five requests compared.
* **`tests/qwen4_serve.sh`, unchanged, passes** (188 checks): the trace is written from the bytes the session was given, and is `qwen4_gpu drive-pass`'s lines to the byte.
* **`tests/given.sh`** (new, in the gate): a step's request, a phase's and the two in turn answer what the same numbers do as a line of `cancho-gpu-session`; seven refusals, by their text.
* **Nine mutants, all shown:** four in `src/given.cho` (an input read at the first's place, the length, the last phase, the kind), five in `qserve.next` (a pass's rows in the other order, a tail asked as a pass, an id one off, a row four bytes short, a step that keeps the pass's phase).
* **On the Metal session, by hand:** `tests/phase.sh` (65 checks), `tests/choose.sh` (45) and `tests/names.sh`.
* **Not held by the gate: `msession.send_bytes`**, the upload itself. `given.take` before it is held; the upload is held by the model's answers, by hand. `tests/qwen4_serve.sh` cannot be pointed at the Metal server, and could not before: the toy's carried states are text files, from which that session refuses to start again.

### 29.9 H2 as built, and both together **[measured 2026-12-15, M4 Max, the load average 3.4 to 6.2: the gate was running]**

| `/api/generate`, raw, temperature 0 | main | H1 | **H1 and H2** |
|---|---|---|---|
| 2,570 tokens, 1 new | 10.2, 9.9 s | 8.5, 8.4 | **7.8, 7.5** |
| **24,488 tokens, 1 new** | **108.5 s** | 96.5 | **75.9, 75.2** |
| 24,488 tokens, 33 new | 107.2 s | | **76.3** |
| 27 tokens, 256 new | 6.16 s | 5.88 | **5.78** |

* **The long prompt is read at 321 to 326 tokens a second**, three readings from nothing under 80 s as 29.5 asks. The six answers are main's, byte for byte.
* **The needle of 18.7: 3 of 3**, a prompt of 24,552 tokens in 75 to 78 s each, the line at the start, a third and two thirds of the way in. (The long prompt is this repository's text and not the one of 18.7, which was not kept.)
* **Where it is:** the selection is `choose.list_groups` (`src/choose.cho`), and what a session does with a `choose` record moved from `src/session.cho`, which had passed 2,000 lines with it, to `src/chosen.cho`. `choose.index_groups` is gone.
* **`tests/choose_test.cho`** (new, run by `cancho test`): 300,000 rows with `FIRST` and `LAST`, from bytes and from numbers, against a plain take-the-largest; a list with room for one entry less, refused; a row of 8,192 ties; minus infinity beside a number that is none; the codec's 524,288 patterns both ways.
* **Eighteen mutants.** Thirteen were shown by the tests as they stood. **Four were not, and the tests were at fault:** each treated a pass's rows as if all were the first (in the place of its scores, its position or its list), and `tests/choose.sh` had no choice of groups in a phase of more than one row. It has three now, and they show all four. One is equal to the code (`>` for `>=` where the two sides cannot be the same).
* **The mock Metal device** writes what it is sent when `CANCHOGPU_METAL_MOCK_UPLOADS` names a file, and `tests/overlap.sh` holds the lists of eight repetitions in two requests. So the gate now shows a list put in the wrong row or made for the wrong position. It cannot show scores read from the wrong row, as every score of the mock is 0: `tests/choose.sh` on the Metal session does, by hand.
* **On the Metal session, by hand:** `tests/choose.sh` (48 checks) and `tests/qwen4_step.sh` (101).

## 30. P7b: a pass's n-gram rows read a file at a time (design, 2026-12-15, written before the code; 30.1 measured on `main`)

What it is for: 29.6 put P7b, the n-gram table's files held open, next for the host at about 32 ms a pass, a figure reckoned from 28.3 before H1 and H2. Measured again first, on `main` after them: the opens are still 32 ms, and nearly all of it is got back without holding any file open, by reading a pass's rows a shard at a time. So P7b is that, and the question of 21.5 (a file held across requests, by the language or by the shim) is left with what it would save after this: about 1 ms a pass.

### 30.1 Where the reads go now **[measured 2026-12-15: `main` at 46e54de, M4 Max, the 24,488-token prompt of 29.9 twice, 75.9 and 76.0 s; four samples of 15 s, at about a third and two thirds of each; the load average 20 to 27, from another program's training and Spotlight, not the GPU's]**

A pass is 397 ms (191 passes in 75.9 s). Of the main thread's samples:

| | 1, first | 1, second | 2, first | 2, second | ms a pass |
|---|---|---|---|---|---|
| waiting for the GPU | 80.9 % | 78.4 % | 81.2 % | 79.2 % | 311 to 322 |
| **opening the table's files** (`cancho_open`, `fopen`, nearly all of it the kernel's `open`) | **7.9 %** | **8.4 %** | **8.0 %** | **8.2 %** | **31 to 33** |
| telling the kernel of the reads (`cgpu_advise`, nearly all of it `fcntl`) | 2.5 % | 2.8 % | 2.5 % | 2.4 % | 10 to 11 |
| reading (`pread`) | 1.3 % | 1.3 % | 0.9 % | 0.9 % | 4 to 5 |
| closing | 0.4 % | 0.3 % | 0.4 % | 0.4 % | about 1.5 |

* **A pass opens a file 4,096 times**: 128 tokens, 16 rows each, and two reads a row (its codes, then its scales), each through `fileio.read_at`, which opens and closes the shard's file (`qstore.fetch`). About 8 µs an open, as 21.1 measured.
* **They are 128 files.** Every one of a pass's 4,096 reads is in one of the 128 shards, and the hash spreads them, so a pass reads each shard about 32 times.
* **The rest of the reads is small:** the reads themselves 4 to 5 ms (the advice of section 21 works: they come from memory), the advice 10 to 11 ms.
* **29.6's "47 to 56 ms" for the files and the advice is measured at 47 to 51.**

### 30.2 The design

**A pass's 4,096 reads are made a shard at a time: each shard's file opened once, every range of the pass in it read, and closed.** 128 opens a pass for 4,096: about 1 ms for 32 **[reckoned from 30.1's 8 µs an open]**. No file is held between passes, so nothing new is asked of the language or of the shim, and the reads stay `Fs`'s (21.3: the shim reads nothing for the program).

* **`fileio.read_ranges(m, t, fs, path, list, from, n)`**, new in `src/fileio.cho`: `n` ranges of `list` from its `from`-th, three words each (the offset in the file, the place in `t`, the bytes wanted), read under one `open_read` and one `file_close`. It answers how many of them were read whole, or -1 if the path is not covered or does not open. A range short at the end of the file stops the count there, as `read_at` would answer less: the caller refuses as it does now. `read_at` is unchanged.
* **The pass's raw bytes have a place of their own**: 128 tokens × 16 rows × (64 + 8) bytes, 147,456 bytes of `t`, counted with the request's room (`request_room`) when the server finds its phase `pass`. A row's codes go at `72 (token x 16 + row)`, its scales 64 bytes after.
* **`qserve.next`, for a pass or a tail**, no longer calls `row_into` a token at a time. It takes the ranges from `spans` (section 21, which the advice already uses, in the order of the reads), groups them by shard in one pass over the list, and calls `read_ranges` once a shard. Then each token's 16 rows are decoded from the raw bytes into the request, in token order, as now.
* **The decoding moves out of `qstore.ple_row`** into `qstore.ple_decode(m, t, pr, raw, scales, gv, hd, out)`, one row of one head, so the pass and `ple_row` (the step) share it and the f32s are made by the same code. A scale that is not a number refuses there, as now.
* **The step:** `ple_row` reads a head's codes and scales (the same shard) with one `read_ranges` of two ranges: 16 opens a step for 32. About 0.1 ms of a step's 24 **[reckoned]**; it is there because the function is, not for the time.
* **The refusals are the ones there are now**, by their codes and text: a short read is `qwen4-read`, "short read of" the table's name, the same name for every shard, so the order in which the shards are read does not show in what is refused. A row past a shard is still `ple_where`'s, found when `spans` is made, before any read.
* **The advice is unchanged.** It already groups the same list by file.

### 30.3 What it is not

* **Not a file held open across passes or requests (21.5).** After 30.2 it would save about 1 ms of 397 a pass and 0.1 ms a step. The language holds a `File` as a linear value in a `match`; 128 of them carried through the server's loop of requests is a question for the language that nothing here asks any more. The shim keeps the 128 descriptors for its advice already, but reading through them would be a read outside the `Fs` the server was given.
* **Not fewer advice calls.** The 10 ms of advice is 4,096 `fcntl`s, one a range, and a range is 64 or 8 bytes at a place the hash chose: there is nothing to join. It is what is left of the files after this, with the 4 to 5 ms of reads.

### 30.4 Tests and measures

* **`read_ranges`** ~~(`tests/fileio_test.cho`, new, run by `cancho test`)~~ **[Corrected when built (30.6): `cancho test` gives a test no `Fs`, so it is `tests/ranges_main.cho`, run by `tests/ranges.sh` in the gate, as `tests/advise.sh` is.]**: ranges in any order and overlapping against `read_at` for each; a range that ends at the file's end, one past it (the count stops there), an empty list, a path not covered and a path that does not open.
* **The requests:** `tests/qwen4_serve.sh` unchanged and passing. Its trace is the bytes the session is given, so it holds that a pass's rows are the ones it had, in the order it had them, on the toy's store.
* **Mutants** to be shown: a range read into another token's place; a shard's group that skips its last range; a scale read at its codes' offset; a group read from the file of the shard before; `read_ranges` counting a short read as whole.
* **The model:** the six requests of 29.2, the same bytes as `main`'s answers, and the server's `--trace` of the long prompt the same bytes on both; the profile of 30.1 again.

**Done when** those hold, the gate passes, the opens are under 2 ms a pass in the profile, and the 24,488-token prompt takes 72 s or less three times, the load printed **[reckoned: 31 ms of 397 is 70.0 s from 75.9]**.

### 30.5 After it

| of a pass of about 366 ms **[reckoned: 30.1 less the opens]** | ms |
|---|---|
| the GPU | 311 to 322 |
| the advice and the reads | 15 |
| the rest of the host (the choice, the decoding, the encoding) | about 30 |

* **Then the GPU's product down** (28.4, 29.6): 53 ms of the GPU's 313, the largest single saving known. **[Designed: section 31.]**

### 30.6 P7b as built **[measured 2026-12-15, M4 Max]**

| `/api/generate`, raw, temperature 0 | `main` (load 4.4 to 7.8) | **P7b** (two runs, load 5.1 to 8.6) |
|---|---|---|
| 27 tokens, 1 new | 2.36 s | 1.67, 2.75 |
| 2,570 tokens, 1 new | 7.99, 8.03 | 7.45, 7.37, 7.78, 7.41 |
| 2,570 tokens, 33 new | 8.82 | 7.97, 8.17 |
| 27 tokens, 256 new | 6.38 | 6.14, 6.10 |
| **24,488 tokens, 1 new** | **78.8, 78.7** | **72.5, 72.5, 72.2, 71.3** |
| 24,488 tokens, 33 new | 79.8 | 73.6, 71.6 |

* **The long prompt is about 6.5 s faster, 8 %**, more than the 5.9 s reckoned in 30.4; `main` was slower here than in 30.1 (78.7 against 75.9) at a higher load. Profiled at a load of 2 to 4, P7b read it in **68.5 and 67.8 s**. So the "done when" of 30.4 holds, three times of six (71.3, 68.5, 67.8); the other three were 72.2 to 72.5, at loads of 6.7 to 8.6.
* **The opens are 1.2 to 1.3 ms a pass** (0.33 % of the main thread in each of four samples), from 31 to 33. The reads are 2 to 4 ms, the advice 2 to 11. The host is 9 to 14 % of a pass of 356 ms; it was 19 to 22 % in 30.1.
* **The same bytes:** the eight answers of the requests above are `main`'s, in both runs; and the server's `--trace` of the 2,570-token prompt with 8 new tokens (38 requests, 99.7 MB) is `main`'s byte for byte.
* **Where it is:** `fileio.read_ranges` (`src/fileio.cho`); `qstore.ple_decode` and `qstore.short_read`, and `ple_where` answering the shard's number as a fifth word; `qserve.rows_into`, which replaces `row_into`, with its bytes and its words set aside by `passes` (`c_raw`, `c_order`) and refused there when the pools cannot hold them.
* **`tests/ranges.sh`** (new, in the gate): 13 cases of `read_ranges`, as 30.4 lists them, against `read_at` for each range alone.
* **`tests/qwen4_serve.sh`, unchanged, passes** (188 checks). The toy's table is five shards, each its own file with its own scale, so it reads a pass a shard at a time and in an order that is not the tokens'.
* **Nine mutants, all shown:** a range read to the first token's place, a shard's last range not read, a scale read at its codes' offset, a group read from the shard before's file, every row decoded with the first row's shard scale, a count put in the wrong shard, every head decoded as the first, and the step's scale read at its codes (`tests/qwen4_serve.sh`); a short read counted whole (`tests/ranges.sh`).
* **A difference in refusals, of a broken store only:** every row of a pass is found (`ple_where`) before any is read, and every one is read before any is decoded. A pass in which one row is past its shard and an earlier one reads short now gives the first refusal and not the second. The codes and texts are the ones there were.

## 31. P9: the hyper-connections' product down in parts (design, 2026-12-15, written before the code; 31.1 and 31.2 measured on `main`; built 2026-12-15, 31.6)

What it is for: the product down, 8,192 to 256, takes 62 ms of the GPU's 313 a pass (28.4), and cutting its columns into parts took it to about 10 in scratch kernels. 28.4 left one question before the kernel could change: why the logits moved more with it. 30.5 names it next.

**The answer: a router's tie at the size of f32 rounding, turned the other way. The product is not wrong.** The same happens between today's kernel and the scalar one it replaced, and on the prompt where the answer changed, the parts take the scalar kernel's side of the first tie.

### 31.1 Why the logits moved **[measured 2026-12-15: `main` at 155c038, M4 Max]**

How: the standalone Metal session driven as in 22.8 (`qwen4_gpu drive-pass`), with the server's settings: passes of 128 and then tails of 16 (`PMX=matmul_mx8_mma PBX=64 GROUP=1 TB=16`). The parts are 28.4's scratch kernels in a copy of `main`'s model file, 8 parts of 32 or 64 rows. A pass answers the streams after the last layer for each of its tokens (ANS=1); a second scratch copy of each model file answers instead every layer's router scores and choices for each token of a pass. None of it is committed.

* **The two runs agree until one choice turns, and that choice is a tie.** On 22.8's first 700 ids, the streams after the last layer differ by at most 7.3e-4 (of values up to 70) for tokens 1 to 247. At token 248 they differ by 0.39, and by up to 0.42 after.
  * At token 248, layer 31, the 8th and 9th router scores are 4.77e-7 apart: one unit in the last place of an f32 near 4.5. The two runs' scores at that layer differ by up to 5.3e-6.
  * So the 8th expert is another one, and every later layer and token follows. No choice differs before it, in 40 layers of 248 tokens. With other kernels, 22.8 saw a jump at its token 247 of the same ids; whether it is the same tie is not shown.
* **The prompt whose first token changed** is `p40.txt` as the server reads it: 2,565 ids, taken from the server's `--trace`.
  * `main` answers `-` (id 12), 0.050 above `*` (id 9). The parts answer `*`, 0.068 above `-`. Their logits differ by up to 0.72.
  * The first choice that differs: token 88, layer 26. Its 8th and 9th scores are 9.5e-7 apart, and the runs' scores there differ by 5.7e-6.
* **The control: today's kernel against the scalar one** (`PMX=matmul_mx8_pass PBX=4`, which 26.5 replaced), on the same 2,565 ids:
  * It parts from today's kernel at the same tie, token 88 at layer 26.
  * **The parts take the scalar kernel's side of it.** In the first pass, layer 13's router scores are 3.8e-6 from the scalar run's with the parts, and 1.2e-5 with today's kernel.
  * The parts and the scalar kernel then part at token 500, layer 5, where the 8th and 9th scores are 4.8e-7 apart in one run and equal in the other.
  * The scalar run answers `-`, 0.047 above `*`. Three orders of the same sums: three different tokens where a tie turns, and two different first answers. None of them is wrong.
* **Ties of this size are common.** Of today's 102,400 choices in the 20 passes (2,560 tokens, 40 layers), the 8th and 9th scores are within 1e-6 of each other in 6, within 1e-5 in 24, within 1e-4 in 289. Runs that differ only in the order of their sums differ by 2e-6 to 1e-5 in those scores. So some choice turns every few hundred tokens: here at tokens 88, 248 and 500.
* **64 rows a threadgroup or 32:** the same choices, all 102,400 of them.

**So the logits are no test of this kernel, as 26.3 found for the f32 products.** What holds a product is its own comparison with the scalar one (26.4). On the model, what is checked is that the first choice to differ is a tie.

### 31.2 Timed **[measured 2026-12-15, the server, `main` and the parts (8 parts of 64 rows) alternately, twice each]**

`/api/generate`, raw, temperature 0, one new token, the load average 2.2 to 3.4. The parts are 28.4's two scratch kernels (the product, and the sum as a launch of its own):

| | `main` | the parts |
|---|---|---|
| 28 tokens | 1.66, 1.35 s | 1.43, 1.29 |
| 2,571 tokens | 7.10, 7.04, 7.06, 6.93 | 6.27, 6.15, 6.29, 6.23 |
| **24,489 tokens** | **69.4, 69.0, 68.7, 68.3** | **61.2, 61.1, 61.1, 61.0** |

* **The long prompt takes 11 % less time** (61.1 s against 68.9, the means): 7.8 s over 191 passes, 41 ms a pass. 28.4 reckoned 53, with its instrument on.
* **The slowest run with the parts is faster than the fastest without**, at every length but the shortest.

### 31.3 The design

* **`tests/chx/matmul_mx8_parts.chx`** (`m`, `n`, `k`, `bm`, `sp`): `matmul_mx8_mma` with its columns cut into `sp` parts. A third axis of the grid, `h`, takes the columns `h k / sp` to `(h + 1) k / sp`, and its sums go to rows `h m` to `(h + 1) m` of `y`: `f32[sp m, n]`. The schedule is `matmul_mx8_mma`'s.
  * Metal only, as `matmul_mx8_mma` is.
  * A `k` that `sp` parts of tiles of 32 do not divide is refused by the checks there are: `k / sp / bk` gives rule `offset` ("8192 does not divide by ..."), as a grid that does not divide does now.
* **`tests/chx/silu_parts.chx`** (`n`, `c`, `sp`): the activation that follows the product, taking the `sp` parts and adding them, part 0 first and then each in turn, before `silu(c s)`.
  * It stands in for `silu_scaled` after the product, so the parts add no launch. 28.4's scratch sum was a launch of its own (0.006 ms, 80 a pass).
  * The sum's order is fixed: the same on every run.
* **`models/qwen4_step.model`**: a constant `PSP`, the parts, 1 by default. `phyper` takes it.
  * With `PSP` 1 a model expands to the same session as before: the toy, a pass of 16, the tails, and every session not given it.
  * With `PSP` > 1, a pass's `Q${PB}H${h}d` is `matmul_mx8_parts` with `sp=PSP` and `bm=PBX`, and its `Q${PB}H${h}a` is `silu_parts`.
  * The phase `tail` gives `PSP` 1: its 16 rows go on using the scalar products.
* **`scripts/qwen4-serve`**: `READ` adds `PSP=8`. `--pass 16` stays as it is.
* **8 parts of 64 rows**, from 28.4's table: 9.7 ms a pass. 4 parts took 16.8 ms, and 32 rows 11.4.
* **The product down alone.** It is the only MXFP8 product of a pass with 256 outputs and 8,192 columns: 16 threadgroups. The others have 2,048 outputs or more, so 64 threadgroups or more, or 256 columns.

### 31.4 What it is not

* **Not a change to the steps or the tails**: their products are the scalar ones, of 1 and 16 rows.
* **Not for CUDA or HIP**, as `matmul_mx8_mma` is not.
* **Not a guard against ties.** A prompt that ends near one may be answered otherwise than today, as with P8b1 and with 22.8's kernels. 31.1 is why that is not an error.
* **Not the router's product** (`matmul_rows_pass`, f32, 256 outputs, part of 28.4's 5.6 ms). It may be cut the same way later; it is not measured here.

### 31.5 Tests and measures

* **`tests/qwen4_dense.sh`** grows, on the interpreter in the gate and on the Metal device by hand:
  * `matmul_mx8_parts` and then `silu_parts` answer what `matmul_mx8_pass` and then `silu_scaled` do, within 1e-5 of the largest value. At its two sizes, with `sp` 2 at 64 columns and 4 at 128, and at a third, 64 rows by 64 by 512 with `sp` 8.
  * Five mutants, on the interpreter: a part's columns read from part 0, a part's scales read from part 0, every part written over part 0, the last part left out of the sum, and part 0 added twice.
* **Cases and goldens** for both kernels in `tests/cases.txt`, as `matmul_mx8_mma`'s two are; and their lines in `scripts/metal-kernels.sh`.
* **The model with `PSP` 1 is unchanged**: `tests/qwen4_step.sh` and `tests/qwen4_serve.sh` run its sessions as they are.
* **On the real model, by hand:** 31.1's comparison again, with the built kernels.
  * The first choice to differ from today's kernel, and the first to differ from the scalar one, must each be a tie: the 8th and 9th scores within 1e-5.
  * Before that, on 22.8's 700 ids, the streams after the last layer must agree with today's within 31.1's 7.3e-4.
* **Done when** those hold and the long prompt is read at least 9 % faster than with `main`, in alternating runs, with the slowest run with the parts faster than the fastest without.

### 31.6 P9 as built **[measured 2026-12-15, M4 Max]**

The server, `main` and P9 alternately, twice each, `/api/generate`, raw, temperature 0, one new token, the load average 3.3 to 6.3:

| | `main` | **P9** |
|---|---|---|
| 28 tokens | 2.00, 1.30 s | 1.32, 1.25 |
| 2,571 tokens | 7.07, 7.33, 7.08, 7.02 | 6.21, 6.08, 6.18, 6.13 |
| **24,489 tokens** | **68.6, 68.4, 68.0, 68.2** | **60.7, 59.8, 60.3, 59.8** |

* **"Done when" holds:** the long prompt takes 11.9 % less time (60.2 s against 68.3, the means), and the slowest run of P9 is faster than the fastest of `main`. 2,571 tokens take 14 % less. That is 8.2 s over 191 passes, 43 ms a pass, against 28.4's reckoned 53.

* **Where it is:**
  * `tests/chx/matmul_mx8_parts.chx` and `tests/chx/silu_parts.chx`.
  * In `models/qwen4_step.model`, `PSP`, given to `phyper` by `passes`; the phase `tail` gives it 1.
  * `PSP=8` in `scripts/qwen4-serve`'s `READ`.
* **The model with `PSP` 1 is `main`'s.** `cancho-gpu model-expand` writes the same bytes from both files, by default and at five settings: the toy's passes, with and without tails; a pass of 16; the server's settings; and `ANS=1` with tails.
* **`tests/qwen4_dense.sh`**, on the interpreter (the gate) and on the Metal device:
  * The parts and their activation answer what `matmul_mx8_pass` and `silu_scaled` do, within 1e-5 of the largest value, at 64 by 32 by 64 in 2 parts, 128 by 96 by 128 in 4, and 64 by 64 by 512 in 8.
  * The five mutants of 31.5 are killed, each by more than half the largest value.
* **Cases and goldens**: four in `tests/cases.txt`, two of them run.
* **`scripts/metal-kernels.sh`**: the two small cases are within 3.6e-7 (the product, of a peak of 1.28) and 1.5e-8 (the activation, of 0.20) of the interpreter's answers.
* **On the real model** (31.1's method, with the built kernels):
  * On the 2,565 ids of `p40.txt`, the streams and the router's scores and choices of every pass are the scratch kernels' of 31.1, byte for byte: the fixed order of the sum is the one the scratch launch used.
  * So, as 31.5 asks, the first choice to differ from today's kernel is the tie at token 88, layer 26 (9.5e-7). The first to differ from the scalar one is the tie at token 500, layer 5 (0 in one run).
  * On 22.8's 700 ids, the streams agree with today's within 7.3e-4 to token 247.
  * The first token answered after the 700 ids is the same, 11. After `p40.txt` it is `*`, where today's kernel answers `-` (31.1).

## 32. Beside Ollama again, after P9 (measured 2026-12-16; no code changed)

What it is for: 26.1 last set this server beside Ollama, before P8b1 to P9. This is the same suite again: `main` at 096e7c3 (`scripts/qwen4-serve`, the weights of `step2`), and Ollama 0.40.21 (`qwen4:35b-a3b-nvfp4`, 32,768 positions) before and after it.

### 32.1 The run **[measured, 2026-12-16, M4 Max with 64 GiB]**

Raw greedy prompts, each with a first line of its own so that nothing is cached, timed by the client, one server at a time: Ollama, this server, Ollama. Three runs of each prompt. The long prompt is 26.1's, made again the same way (a first line and the first 450 lines of `docs/kolibri.md` of the time); it is 24,509 tokens here and 24,511 to Ollama. Generating is an answer of 257 tokens less one of 1 to the same prompt, over 256. The load average was 7.8 to 9.2 throughout, from other projects' jobs on the CPU, for both servers alike.

| | this server | Ollama (both rounds) | Ollama is |
|---|---|---|---|
| a prompt of 24,509 | 59.8, 60.0, 59.9 s: 409 tokens a second | 16.8 to 17.7 s: 1,455 | 3.6 times as fast |
| a prompt of 2,590 | 6.20 to 6.22 s: 418 a second | 1.83 to 2.18 s: 1,415 | 3.4 |
| a prompt of 50, one new token | 0.34 to 0.57 s | 0.21 to 0.24 s | about 2 |
| generating | 21.6 to 21.8 ms a token: 46 a second | 11.8 to 13.7 ms: 73 to 85 | 1.7 |
| the memory | 29 GB (the process's footprint) | 28.7 GB (`size_vram` of `/api/ps`) | |

* Ollama's first long prompt after loading took 38.7 s; it is left out, as 26.1 left out its first. Its other runs agree with 26.1's to 1 % (16.8 to 16.9 s against 16.9).
* Ollama generated at 88 to 105 tokens a second in 26.1's quieter round and 78 to 84 in its busier one; 73 to 85 here, under more load. That is the load, not shown to be anything else **[reckoned]**.
* **Since 26.1** the long prompt went from 164.3 s to 59.9 (149 to 409 tokens a second): Ollama was 9.7 times as fast then and 3.6 now. Generating has not changed (44 to 46 a second): P7 to P9 were all about reading a prompt.
* 28.5 reckoned that all of its steps together would leave Ollama about 3 times as fast at reading. The rest is the GPU's own time in a pass (28.5's last point).

## 33. Where a pass and a step go now (measured 2026-12-16, after P9; no code changed)

What it is for: 28's tables were taken before P7b, section 29 and P9, and 32 left Ollama 3.6 times as fast at reading a prompt and 1.7 at generating. This is 28.1's method again on `main` (096e7c3), with the generating step added, to say what is next.

### 33.1 How it was measured

28.1's scratch shim, applied as it was to today's `shim/canchogpu-metal.mm` and linked with `main`'s server: `CANCHOGPU_PROFILE=1` writes each wait's clocks and the GPU time of its buffer; `=3` ends a command buffer at each barrier and times each set of launches. Not committed. Section 32's prompts: 2,593, 24,512 and an answer of 257 tokens to 52. The load average was 1.1 to 3.4. Unprofiled, the long prompt took 60.6 to 60.9 s and the answer 5.8 to 6.2 s, as in 32; with `=3` 61.8 s.

### 33.2 A pass **[measured: the prompt of 24,513, 190 passes]**

| passes | wall | the GPU | the host before the first launch | the host at the choices |
|---|---|---|---|---|
| 2 to 33 | 298 ms | 270 | 17 | 6 |
| 66 to 97 | 317 | 271 | 21 | 20 |
| 162 to 191 | 328 | 272 | 20 | 31 |
| **all** | **315** | **271** | **20** | **20** |

* **The host is 40 ms of 315**, against 28.2's 170 to 260: sections 29 and 30 took most of it. What is left grows with the position, at the choices, from 6 to 31 ms: the choice on the device (P6b, 19.3) is worth about 20 ms on the long prompt, as 29.6 reckoned 25.
* **The GPU is 271 ms**, against 28.4's 313 less P9's 53 reckoned **[260 reckoned, 271 measured]**.

### 33.3 The GPU in a pass **[measured, `=3`: 274 ms, about 1 % over the plain buffers]**

| | ms a pass | on the matrix unit |
|---|---|---|
| **the experts and the shared MLP** | **about 90** | |
| the grouped gate and up (`expert_gu_grp`, NVFP4) | 46.4 | yes, in registers (`frag 4`) **[corrected 2026-12-17: "no" was wrong; `docs/qwen4-experts.md` 34.1]** |
| the grouped down (`expert_down_grp`) | 21.9 | yes, in registers (`frag 4`) |
| the shared MLP, the activation, the router and the arranging | 22 | the shared products, yes |
| **the gated-delta layers** (30) | **about 80** | |
| the state, `delta_step1_r`, one token after another | 34.5 | no |
| the products in (29.5) and out (17.0, with the full layers' out) | 46 | yes |
| **the full-attention layers** (10) | **about 58** | |
| the f32 product in (`matmul_rows_pass`, 8,192 outputs: the BF16 query, key and value held as f32) | 17.0 | no |
| the attention's values and scores over the indexer's choice (`attention_pvl_pxg`, `attention_scores_pxs`) | 29.1 | no |
| the indexer's scores | 6.5 | no |
| **the hyper-connections** (80) | **39** | |
| the mixing, `hc_mix4_b` with its f16 products | 18.8 | no |
| the product down in parts (P9) and up | 16.3 | yes |

### 33.4 A step **[measured: 234 steps of the answer, `=1` and `=3`]**

* **22.7 ms a step: the GPU 18.8, twelve waits 2.3 (0.2 ms each past the GPU's own time), encoding 0.9.** Ollama takes 11.8 to 13.7 for everything (32).
* **The GPU's 18.8** is products of one row, each bound by the bytes it reads: the experts 3.2 ms, the hyper-connections' products 2.2 and mixing 1.0, the gated-delta products 1.8, the full layers' f32 product in 1.4, the head 1.1, the rest small kernels each under 0.7.

### 33.5 What follows **[reckoned from the tables; each is a design of its own]**

* **The experts on the matrix unit.** 68 ms a pass, and the grouping already puts 8 rows of one expert together, the matrix unit's tile. P8b1 took the dense products from 3.54 to 1.24 ms (26.3). Half of the 68 is a plausible saving, not a measured one. **[Corrected 2026-12-17: they are on the matrix unit already. What their 68 ms goes to is chunks past the last expert, 43 % of the grid, which cost what real ones do: about 30 ms a pass, measured and designed in `docs/qwen4-experts.md`, section 34.]**
* **The delta rule a chunk at a time.** 34.5 ms, a token after another. The chunked form of the gated delta rule turns most of it into products of the pass's rows. The largest design here.
* **The full layers' product in, on the matrix unit.** 17 ms, f32 weights read by a scalar kernel. The gated-delta layers' product of the same shape on the matrix unit takes about 0.6 ms against 1.7: about 11 ms a pass, and 1 ms a step with the weights as half the bytes. **[open]** BF16 is not f16: whether the three matrices' values fit f16 is to be checked before it is designed.
* **The choice on the device (P6b):** about 20 ms on long prompts.
* **All four would make a pass about 225 ms, 570 tokens a second** **[reckoned]**. Ollama reads 1,455 (32): what remains is the attention over the indexer's choice, the mixing, and how close each kernel is to its floor.
* **For a step:** one command buffer and not twelve (2 ms), the product in above (1 ms); then the drafts of the model's MTP head (P5, 16), which are how Qwen3.8 came to Ollama's tokens a second.
