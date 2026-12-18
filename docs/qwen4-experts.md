# Qwen4's experts in a pass: a chunk with no expert does nothing (design, 2026-12-17, written before the code; 34.1 to 34.4 measured on a prototype; built, 34.9)

This continues `docs/qwen4.md`, which is at its 2,000-line ceiling; its numbering goes on here, from section 34. The marks are that document's: **[read]**, **[measured]** (one Apple M4 Max with 64 GB), **[reckoned]**, **[open]**.

## 34. P10: an idle chunk returns at once

What it is for: 33.5 proposed putting the experts' products on the matrix unit, reckoning half of their 68 ms a pass. **They are on it already**, and what their time goes to is something else. This section says what, measures it, and designs the change that recovers it.

### 34.1 The experts are on the matrix unit already **[read]**

`expert_gu_grp` and `expert_down_grp` have the Apple schedule `threads 256 bn 32 frag 4`. That schedule takes the lowering `frag_rows_split` (`docs/kernels.md` 9.7), the form after MLX's `fp_qmv_mma`: each simdgroup holds `simdgroup_float8x8` accumulators and multiplies with `simdgroup_multiply_accumulate`, the matrix unit in registers, 8 rows a tile. The emitted Metal (`golden/expert_gu_grp_c=352_*`) has eight such lines. **33.3's "no" for the two was wrong and is corrected there.** The other kernels 33.3 marks "no" have no matrix-unit operation in their emitted Metal.

A larger staged tile would not help either. P8b1's `matmul_mx8_mma` at 64 rows does 4.3 GFLOP in 1.24 ms, about 3.5 TFLOPS (26.3). The expert kernels at 8 rows do about 8.7, counting every row of a chunk (34.3: 352 chunks of 50 MFLOP in 2.04 ms), near `frag_rows_split`'s 10.9 at 8 rows (`docs/kernels.md` 9.7) **[reckoned from the measured times]**. A staged tile pays where its rows are real, and an expert's are not (34.2).

### 34.2 What a pass's routing is **[measured, 2026-12-17: `main`'s server (096e7c3) with a scratch shim that reads each layer's chunk table, `ex`, after each wait; section 32's prompt of 24,512, 190 passes of 128, 7,600 layer-passes]**

`moe_group_expert` names each of the `GC` = 352 chunks' expert, and a chunk past the last expert's end names 256, which the kernels' `pick` holds to 255 (26.6). So **every chunk runs**, those past the end on expert 255's weights, and their rows are read by nobody.

| a layer's pass of 128 tokens | mean | range |
|---|---|---|
| chunks with an expert | **199** of 352 | 158 to 242 |
| distinct experts chosen | **123** of 256 | layer means 78 (layer 19) to 179 (layer 0) |
| the chunks of its busiest expert | 8.5 | up to 16: 128 tokens, every one of them |

* **43 % of the grid is past the end.** 26.3 bounded the chunks at `PB` + 224 for the worst case; the case seen is about 200.
* **The choices are not uniform.** 22.1 reckoned 252 distinct experts at passes of 128 from uniform choices; the measured mean is 123 (corrected there). An expert chosen averages 8.3 of the 1,024 choices, about one chunk, and a few take many.

### 34.3 What a chunk costs **[measured: the two kernels on layers 0 to 9's real expert weights, one buffer each, in a scratch Metal session; a step is the 20 launches of the ten layers with `y` of the first feeding the second; 30 steps in one request, the GPU time of the one command buffer, divided by 300; two runs each, agreeing within 1 %]**

Launches timed one by one (`CANCHOGPU_PROFILE=2`) ran at about half the rate of the server's, and those numbers are not used; 30 steps in one buffer keep the GPU busy as the server does.

| `ex`, the chunks' experts | chunks | ms a layer, both kernels |
|---|---|---|
| the realistic arrangement: 123 experts in 199 chunks (one expert in 8, three in 6, six in 4, twelve in 3, twelve in 2, 89 in 1), then 153 past the end | 352 | **1.75** |
| the same 199, the grid cut to them | 199 | **1.01** |
| experts 0 to 255 once, then 96 chunks of expert 255 | 352 | 2.04 |
| experts 0 to 255 once | 256 | 1.57 |
| every chunk expert 0 (its weights in the cache) | 352 | 1.63 |
| each expert twice | 512 | 2.75 |
| the 123 experts once each | 123 | 0.66 |

* **The realistic arrangement at 1.75 ms is the server's own 1.71** (33.3: 1.16 and 0.55 a layer), so this harness stands for the pass.
* **A chunk costs about the same whether it is real, past the end, or on weights in the cache**: 4.6 to 6.1 µs in every row of the table. A layer's 352 chunks with every one on expert 0 take 1.63 ms against 2.04 with 256 experts read. The kernels are bound mostly by the work a chunk does; the bytes are about a fifth.
* **The chunks past the end are 0.74 ms of the 1.75.** Over 40 layers that is **about 30 ms of a pass's 315**.
* **Reading each chosen expert once** (123 chunks: as if an expert's extra chunks were free) bounds what anything after this can take: another 0.35 ms a layer, 14 ms a pass. That is 34.7's question, not this design's.

### 34.4 The prototype **[measured, 2026-12-17]**

A scratch change to `src/lower.cho` (not committed): after each picked index, `if (float(p4_ex[...]) >= 256.0f) return;`. Every pick in the server reads a value under its extent except these, so for a measurement it did not need a new form.

* **The harness:** the realistic 352 chunks take **1.02 ms a layer**, against 1.01 for the grid cut to 199. A threadgroup that reads its chunk's expert and returns costs next to nothing: 2,448 of them that read one number and write one row take 0.005 ms a launch.
* **The server**, `main` (096e7c3) and the prototype in turn, twice each, the load average 1.0 to 2.1:

| | `main` | the prototype |
|---|---|---|
| the prompt of 24,509, four runs | 60.4 to 60.7 s, **405 tokens a second** | 54.9 to 55.4 s, **445** |
| the prompt of 2,590, four runs | 6.20 to 6.41 s | 5.69 to 5.79 s |
| an answer of 257 to 23, two runs | 5.6, 6.1 s | 5.8, 6.1 s |

* **The long prompt takes 9.0 % less time** (55.1 s against 60.6, the means), and the slowest run of the prototype is faster than the fastest of `main`. That is 29 ms of each of 190 passes, as 34.3 said. Generating does not change: a step's experts are per token (`expert8_gu_fp4`), with no chunks.
* **The four 257-token answers are the same bytes**, `main`'s and the prototype's.

### 34.5 The design

**A picked index may say what its instance does when the number read is past its extent: nothing.**

```
pick e under ne from ex[j] else skip
```

* **What it means.** Element `E` of `ex` is read as today. If it is `ne` or more, the instance runs nothing and writes nothing: every output tile it would have stored holds what it held before. Under 0 or no number is still held to 0, as now; a fraction is still the whole number below. Without `else skip`, a pick means what it means today.
* **Why it is safe.** A pick's element is a constant or affine in the grid's coordinates (rule `offset`, `docs/chx.md`), so every thread of an instance reads the same number and takes the same branch. Every lowering makes an instance one threadgroup or block: `src/dialect.cho` writes the grid's coordinates as `tgpos` on Metal and `blockIdx` on CUDA and HIP, and nothing else **[read]**. `src/lower.cho` writes the picks before the body, so the return comes before the first barrier and no barrier is left half-reached. A lowering that one day runs several instances a threadgroup must refuse `else skip` under rule `lowering`, not return.
* **Where it is used.** `expert_gu_grp.chx` and `expert_down_grp.chx` take `else skip`, with `moe_group_expert` naming 256 past the end as it does now. The down product's `x` is the gate-and-up's `y`, so the rows a skipped chunk leaves unwritten are read only by the down product's same skipped chunk. `moe_ungroup` reads only the places `moe_group_place` gave, all in real chunks (26.6). Nothing else in the model changes: `GC` stays `PB` + 224 rounded up, the worst case.
* **The interpreter** skips the instance's body; the emulators run the emitted CUDA and HIP, which return. The parser takes `else skip` after a pick's element and nothing else after `else` (rule `syntax`).

### 34.6 What it is not

* **Not a grid sized on the device.** A dispatch whose size the GPU computes (Metal's indirect dispatch) would save the 0.005 ms the idle threadgroups still cost, and needs the shim, the session and the language to carry a size that is not a constant. Not worth it for that.
* **Not the experts read once.** 34.3 bounds that at 14 ms a pass; how to do it with an expert's rows a number the GPU decides is 34.7.
* **Not a change to `GC`.** 242 chunks were seen, 352 are possible, and a grid smaller than the worst case would be wrong on the prompt that needs it.

### 34.7 After it **[reckoned]**

* **The experts read once.** A busy expert's chunks decode its weights again each time: 199 chunks for 123 experts. A threadgroup that took all of an expert's chunks in turn, its weights decoded once into its registers or its memory, would approach 34.3's 0.66 ms a layer. Its loop over the chunks has a length the GPU reads, which the language does not have; a design of its own if 34.3's 14 ms is still worth it after P10.
* **The rest of 33.5's list stands**: the delta rule a chunk at a time (34.5 ms a pass), the full layers' product in on the matrix unit (17), the choice on the device (about 20). With P10 a pass would be about 285 ms **[reckoned: 315 less 30]**, and all of them about 195.

### 34.8 Tests and measures

* **The language:** a case of each kernel with `else skip` and chunks past the end, its golden and the interpreter's `--run` summary; `tests/given_emu.sh` runs it on both emulators against the interpreter; refusals for `else` followed by anything but `skip` (`syntax`).
* **`tests/qwen4_group.sh`:** the chunks past the end leave the gate-and-up's and the down product's rows untouched: on the CPU session, where they start as zeros, they are zeros. A mutant without `else skip` writes expert 255's product there and must be killed. [Corrected 2026-12-17, when built: in the pass of this test a chunk past the end has rows of zeros, `moe_group_rows` writing none there, and the products of rows of zeros are zeros, so that mutant would survive. The check is a session of its own instead: the chunk table from `moe_group_*` as in the pass, and the two products' own rows given, none zero (34.9).] The places, the chunks' experts and each token's row hold as now.
* **The real model:** the greedy answer of 257 tokens and the logits after 700 ids at passes of 128 are what `main` gives, bit for bit: no product that is read changes.
* **Done when** those hold and the prompt of 24,512 is read at least 7 % faster than on `main`, in alternating runs.

### 34.9 Built **[measured, 2026-12-17]**

* **The language:** `src/parser.cho` takes `else skip` after a pick's element, and refuses anything else after `else` (rule `syntax`, `tests/reject/syntax-pick-else.chx`). A pick's record in `src/ir.cho` carries the flag. `src/interp.cho` runs nothing for an instance whose number is its extent or more. `src/lower.cho` writes `if (float(...) >= N.0f) return;` before the pick's constant, ahead of the body and its first barrier, for Metal, CUDA and HIP alike. The goldens change by that one line in each of the twelve files of the four expert cases, and nowhere else (851 of 855 cases agreed before they were recorded again).
* **`tests/given_emu.sh`, part 7:** both kernels, with chunks 1 and 3 of 4 past the end (6 and 7.5 of 6 experts, 12 and 20 of 12), on CUDA's and HIP's emulators. Each is the interpreter's to 1e-5 of the peak, its chunks past the end are zeros and the others are not. A copy without `else skip` writes there, so the mutant is killed.
* **`tests/qwen4_group.sh`:** 34.8's check as corrected. Of the 96 chunks of the edges case, those past the end leave both products' rows zeros and the rest do not. Each kernel without `else skip` is killed (chunk 67's 256 and 512 numbers). Its other checks and mutants hold as before. All of it passes on the CPU session (the gate) and on the Metal session (by hand).
* **The real model:** the logits after 700 ids of section 32's prompt of 2,565, at the server's settings (passes of 128 and then tails of 16), are `main`'s bytes: 5,322,475 bytes of them, and the new id 220 in both.
* **The server**, `main` (its code is 096e7c3's) and P10 in turn, three times each, the load average 0.2 to 1.2:

| | `main` | P10 |
|---|---|---|
| the prompt of 24,508 to 24,511, six runs | 60.41 to 60.71 s, mean 60.52, **405 tokens a second** | 54.80 to 55.40 s, mean 55.12, **445** |
| the prompt of 2,589 to 2,592, six runs | 6.18 to 6.39 s, mean 6.32 | 5.70 to 5.88 s, mean 5.83 |
| an answer of 257 to 23, three runs | 6.10 s each | 5.71, 6.10, 6.11 s |

* **The long prompt takes 8.9 % less time**, the slowest run of P10 is faster than the fastest of `main`, and the mid prompt takes 7.7 % less. This is 34.4's prototype to within the noise, and it meets 34.8's 7 %. Generating does not change, as 34.4 said.
* **All six 257-token answers are the same bytes** (`e6b256e8b21609548b1dbd464d27f5bf`), the same as 34.4's.
