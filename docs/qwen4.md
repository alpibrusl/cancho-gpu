# Qwen4-35B-A3B on the GPU (design, 2026-12-05; Q0 done: a reference written from the model's code continues two prompts as Ollama does, to a close call; no kernel of this model has run)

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

This is the opposite of Kolibri's section 3, where a 4-bit number times an f16 scale did not fit f16. A product over the 8-bit codes themselves, half the bytes read a token, is a later question of speed and not of this plan.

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
| MXFP8 | | none on the device: the host expands it to f16 (2.1) |
| a hyper-connection | `rmsnorm_rows` (r = 4, n = 2,048), products with f16 weights, `sigmoid` | the kernels, of operations the language has **[reckoned]**: two products, a mean over four rows, four scalars that scale a row each. `silu x` is `x sigmoid(x)` |
| PLE | a row read at an index a buffer holds (K2's window) | the hash, in the host: 64-bit multiplies that wrap, xor, a remainder by a prime. Whether cancho's integers give the same bits as torch's is the first thing its stage measures **[open]**. The gate's signed square root is `rsqrt`, `relu` and `step` **[reckoned]**; the dilated convolution is `conv_step` over a window of 9 rows |
| the tokenizer | Qwen3.8's vocabulary has the same size, 248,320 | whether `tokenizer.json` here is the same file's family and gives the reference's ids **[open]**: Q5 measures it |
| the head | `matvec_fp4_rows` at `n=248320` (Qwen3.8) | an f16 product at `n=248320 k=2048` |
| the sampler, the chat template, the server | `cancho-gpu-serve` for Qwen3.8; Kolibri's sampler with top-p | this model's template, with its four reasoning levels |

## 4. Memory and time **[reckoned]**

* **On the device: about 26 GB.** The experts stay 4-bit, 18.1 GB; the MXFP8 as f16, 4.3 GB; the BF16 of the text model as f16, 1.5 GB; MTP, 1.7 GB, only from Q7. Under Metal's 55.7 GB working set with room.
* **The n-gram table stays in the file.** A token reads 16 rows of 64 bytes and 8 of scales from 11.5 GB: the host reads them at offsets it computes and writes 2,048 values to the device. Nothing of the table is uploaded.
* **A token reads about 3.3 billion weights**, which is what "A3B" names. A linear layer: 8 experts 25.2 M, the shared one 3.1 M, the router 0.5 M, two hyper-connections 8.5 M, the attention 33.7 M: 71 M. A full-attention layer 66 M. Forty layers 2.8 billion, the head 0.51 billion. As bytes: 0.5 GB of 4-bit experts and 4.6 GB of f16, 5.1 GB a token; with the MXFP8 read as bytes it would be 2.8 GB.
* **Speed is not predicted.** Ollama's 43.7 tokens a second on this machine is the number to compare with when Q4 runs. Kolibri's step, a model of the same shape, took 77 ms when it first ran and 42 later (`docs/kolibri.md` sections 11 and 17).
* **The context.** The delta states are 30 x 32 x 128 x 128 f32, 63 MB whatever the length. A full-attention layer keeps a key and a value of 512 each a position: 10 layers, f32, 41 KB a position, 0.67 GB at 16,384 positions and 43 GB at the configuration's 1,048,576. This plan stops at 16,384, where Kolibri's server stops; the model's million is not claimed.

## 5. Stages, each a gate

* **Q0. The reference** **[done, section 8, but for the long prompt, which waits for Q6; and its bound was not stated before the run, section 8 says what was measured instead]**. numpy, written from `modeling_qwen4_moe.py` and the two formats, a token at a time with its caches, not in the repository (as `ref.py` of `docs/kolibri.md` section 2): the stream after every layer, the eight experts and their weights, the indexer's choice, the logits. Held to Ollama's greedy text on the prompt of 2.2 and two more, one of them past 2,051 tokens so that the indexer chooses. **Done when** its greedy tokens are Ollama's, or the first difference is at a row whose two best logits are closer than a bound stated before the run.
* **Q1. The host's weights** **[done, section 9]**. In cancho: the Ollama manifest (exists), MXFP8 to f16, the experts' windows with their scales, the BF16. **Done when** each kind is the reference's decode to the bit on one tensor, and a tensor whose length disagrees with its header is a refusal with a rule tag.
* **Q2. The MLP half of a layer.** The hyper-connection in, the router, the 8 experts and the shared one, the hyper-connection out, from the reference's 8,192 values before it to those after. Mutants: a ninth expert, the weights not divided by their sum, the mean over three streams.
* **Q3. The attention half of each kind,** the same way: a gated-delta layer with two value heads to a key head; a full-attention layer below 2,051 positions, where the indexer chooses everything.
* **Q4. PLE, then the 40 layers as one cached step,** teacher-forced on the reference's ids: the stream after every layer and the logits, the arg max at every row whose two best are clear, the differences over the 50 largest reported. The time a token, beside Ollama's.
* **Q5. The host:** the tokenizer held to the reference's ids, the prompt, greedy generation feeding itself, the sampler with the file's defaults.
* **Q6. The indexer past 2,051 positions,** to 16,384: the groups, the tail between tokens, the choice. Held to Q0 on the long prompt.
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
