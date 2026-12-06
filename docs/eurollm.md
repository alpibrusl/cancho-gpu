# EuroLLM on the GPU: the 1.7B first, and a Llama step any of the three can use (design, 2026-12-05)

> **Status: E0 to E7 built (sections 3 to 7): the 1.7B and the 9B run on the Metal GPU and are served (`scripts/llama-serve`), for any `llama` GGUF of Q8_0, Q4_K, Q6_K; the 22B too, after disk was freed (section 10). None of the three writes cancho with the guide: 0 of 9 tasks each (section 11).** The log-probabilities against Ollama and the time a token on an idle machine are not measured. What was **read** (the GGUF's header and tensors with this repository's `cancho-gpu gguf`, the kernels and model files named) is marked **[read]**; what was run, **[measured]**, on one Apple M4 Max with 64 GB; arithmetic or judgment, **[reckoned]**. A claim that turns out false is corrected in place.

`docs/roadmap-models.md` section 11.1 put the three EuroLLM models in the backlog: dense Llama decoders, G12's generic runner rather than a new kind of layer. This document takes up the smallest, **EuroLLM-1.7B-Instruct**, from a GGUF file, and lays out the step so that the 9B and the 22B are the same model file with other numbers.

**Why a GGUF and not the safetensors:** the GGUF carries the weights, the tokenizer and the chat template in one file, and this repository already reads GGUF (`src/gguf.cho`, Kolibri's host in `tests/kolibri_gpu.cho`). The safetensors are bf16 and would need a format chosen here; the GGUF's Q8_0 is already one the kernels nearly read (section 4).

## 1. The file **[read]**

`EuroLLM-1.7B-Instruct.Q8_0.gguf` of `mradermacher/EuroLLM-1.7B-Instruct-GGUF`: 1,763,775,712 bytes, SHA-256 `2a8567f5247eb288dd7cd19efe541fa1c34f9a689ba7ed2974264499255b73f0`, the repository listing's. It is in `~/.cache/cancho-media/eurollm-1.7b-gguf/`. GGUF v3, 219 tensors, 44 keys.

| | |
|---|---|
| architecture | `llama`: 24 layers, 2,048 wide; an RMS norm (eps 1e-5) before the attention and before the MLP; a final norm; no biases |
| attention | 16 query heads over 8 key/value heads of 128; rotary on all 128 dimensions, base 10,000; scale 1/sqrt(128); no norm on the heads |
| MLP | SwiGLU of 5,632 |
| vocabulary | 128,000; the embedding and the head are separate matrices (`token_embd`, `output`), not tied |
| context | 8,192 (`llama.context_length`; `config.json` says 4,096) |
| formats | Q8_0 for all 170 matrices (blocks of 32: an f16 scale and 32 signed bytes, value `code x scale`); F32 for the 49 norms |
| tokenizer | `tokenizer.ggml.model` is **`llama`**: SentencePiece, a score a piece, `add_space_prefix` true, `add_bos_token` true (`<s>`, id 1); ids 0 to 4 are `<unk>`, `<s>`, `</s>`, `<|im_start|>`, `<|im_end|>`, and `eos_token_id` is 4, `<|im_end|>` (read from the file's bytes: the dump prints an array's first four) |
| chat template | ChatML: `<|im_start|>system\n{system}<|im_end|>\n`, then each message as `<|im_start|>{role}\n{content}<|im_end|>\n`. The template does not add the assistant's opening; the server adds `<|im_start|>assistant\n` as it does for Qwen |

**The file's metadata names the wrong base model** (`general.name` "EuroLLM 1B Annealed Fw", `general.size_label` "1B"); `general.source.url` names `utter-project/EuroLLM-1.7B-Instruct`, and the shapes are the 1.7B's of section 11.1. Nothing reads `general.name`.

The weights a token reads: 24 layers of 47.2 M (q 4.2 M, k and v 2.1 M each, o 4.2 M, the MLP 34.6 M) and the head's 262 M: **1.39 billion, 1.48 GB as Q8_0** (34 bytes a block of 32). The embedding is a row picked, not read whole **[reckoned]**.

## 2. The reference: Ollama, on the same file **[measured]**

The file was imported into Ollama as `eurollm-1.7b-q8-ref` (`FROM` the GGUF, temperature 0; Ollama 0.40.21, which runs it with llama.cpp's engine). That is an implementation that is not this reader's: a misreading of the format here is not in it.

* **Greedy, raw (no template), 24 tokens:** "The capital of France is" continues **" Paris.\nThe capital of France is Paris.\n..."**; "Berlin ist die Hauptstadt von Deutschland. Die Stadt liegt an der Spree und hat" continues **" 3,4 Millionen Einwohner. Berlin ist eine der größten Städte in Europa.\nBerlin ist eine moderne Stadt, aber"**; "La capital de España es" continues **" Madrid.\nLa ciudad más poblada es Madrid.\n..."**.
* **It gives the log-probabilities** of each chosen token and of the next best (`logprobs`, `top_logprobs` up to 20): " Paris" at -0.464, " Madrid" at -0.752 with " una" second at -2.42. These are what the step is held to, not only the text.
* **It gives the prompt's length in tokens** (`prompt_eval_count`: 6 for "The capital of France is", which is `<s>` and five pieces) **but not the ids**: `POST /api/tokenize` answers 404, and `context` is not returned. Section 3 says what the tokenizer is held to instead.
* **Its speed on this file: 130 to 135 tokens a second** decoding 24 tokens, with the machine's load average at 60 to 75 from other work. To be measured again on an idle machine before any comparison is claimed.

## 3. E1: the tokenizer, SentencePiece from the GGUF

`cancho-gpu tokenize` refuses this file: `error[tok-gguf-model]: the GGUF tokenizer is not byte-level BPE (tokenizer.ggml.model gpt2)` **[measured]**. `src/bpe.cho` is byte-level BPE with Qwen's splits; nothing here does SentencePiece **[read]**.

What llama.cpp's `llama` tokenizer does, and what E1 writes in `src/spm.cho` **[read: `llm_tokenizer_spm_session`, `tokenizer_st_partition`, `tokenize` and `byte_to_token` of llama.cpp's `src/llama-vocab.cpp`, master of 2026-12-06; this list was first written from memory and is corrected here where the code says otherwise]**:

1. The special tokens, `token_type` **2, 3 and 4** (unknown, control, user-defined: `<unk>`, `<s>`, `<|im_start|>`), are taken out of the text first, **the longest first**, each at every place it occurs in what is left, and become their ids. (Written first as "control and user-defined, matched in the text": the unknown token is one of them too, and the order is by length, not by place.)
2. Every space becomes `▁` (U+2581), and a `▁` is put **before the first stretch of text and before each stretch that follows a special token** (`add_space_prefix`, and the prepend scheme "never", the default of a file that names none). So `<|im_start|>user` is `<|im_start|>`, `▁user`.
3. The stretch is split into UTF-8 characters by the lead byte's length; then, repeatedly, the adjacent pair whose concatenation is a token of the vocabulary **with the highest score** is joined (ties to the leftmost), until no pair is a token. The vocabulary is every id's text, of any type; a text two ids share is the last id's.
4. A symbol that is not a token becomes its bytes, each the token `<0xXX>` (`token_type` 6), or the one-byte token if there is no `<0xXX>`.
5. `<s>` before it all when `add_bos_token`, `</s>` after when `add_eos_token`.

**Held to**, since Ollama gives no ids: (a) `prompt_eval_count` on a corpus of lines in the European languages EuroLLM is trained on, with code, numbers and emoji among them, equal to the number of ids here, line by line (both count `<s>`); (b) `detokenize` of the ids giving the line back, byte for byte; (c) section 6's stage, where a prompt tokenized wrong moves the first logits away from Ollama's. A merge order that differs from llama.cpp's on a tie can give the same count and the same text with other ids: (a) and (b) do not catch that, (c) does when it matters to the model. **[open]** whether `tokenizer.json` (Hugging Face's form of the same vocabulary, as merges) should be read as a second oracle of ids.

Refusals, each with a rule tag: a `llama` tokenizer with no scores or a score that is not a number (`tok-spm-scores`), a byte a symbol needs that has no token (`tok-spm-byte`), a `token_type` other than 1 to 6 (`tok-spm-type`), a prepend scheme other than "never" (`tok-spm-scheme`), a pre-tokenizer other than "default" (`tok-gguf-pre`), a start or end token to add that is not in the vocabulary (`tok-spm-special`).

**Built (E1).** `src/spm.cho` (624 lines): the record shares `bpe`'s first three fields (the number of ids, each id's text) and its hash table; the scores are compared as the order of their f32 bits, so no float is computed; the pairs wait in a binary heap ordered as llama.cpp's priority queue is (the highest score, then the leftmost), and a pair one of whose symbols has been joined since it was queued is dropped when it comes up, as there. `cancho-gpu tokenize` and `detokenize` take a GGUF whose model is `llama` to it and any other tokenizer to `bpe` as before. `detokenize` leaves a leading `<s>` out, turns `▁` back into spaces and byte tokens into their bytes, writes special tokens as their text, and drops the one space the encoder put first; a `▁` the encoder put after a special token stays, as in llama.cpp's own detokenizer, so `<|im_start|>user` comes back as `<|im_start|> user`. Not done: llama.cpp's `clean_spaces` pass of its detokenizer, and the LSTRIP and RSTRIP attributes it gives some special tokens by name (none of this file's).

**Measured (E1)** (2026-12-06, the 1.7B's GGUF, Ollama 0.40.21 on the same file):

* **(a): 108 of 108 lines have as many ids as Ollama's `prompt_eval_count`**: 33 sentences in European and other scripts (Greek polytonic, Arabic, Chinese, Japanese, Korean, Devanagari), runs of spaces and tabs, code, JSON and HTML, numbers and dates, emoji and flags, rare characters that fall back to bytes (Egyptian hieroglyphs, Ugaritic, a CJK extension B character, a private-use one), the chat template's lines with `<|im_start|>` and `<|im_end|>`, the literal texts `<s>`, `</s>`, `<unk>`, `<0x0A>` and `<0xFF>`, and near-misses of special tokens. (Ollama's count is the whole prompt's: a prompt sharing a beginning with the one before it is still counted whole, checked.) The three prompts of section 2 are 6, 17 and 6 ids, as Ollama's.
* **(b): 104 of the 108 come back byte for byte**; the other 4 are the lines with special tokens, which come back with the `▁` after each special token as a space, as above.
* **What (a) catches, by breaking a rule once each**: joining the lowest score first changes the count of 52 lines; the rightmost of equal scores first, 1 line; no `▁` after a special token, 2 lines. So the count catches each of them, the tie only barely.
* **The gate's check, `tests/spm.sh`** (no model, no Ollama): a toy vocabulary of 281 tokens written by awk, byte by byte, as a GGUF, whose 11 records each turn on one rule, against ids written by hand; `detokenize`; eight variants of the toy refused, one for each rule tag above and `tok-gguf-model` for a tokenizer that is neither kind. **Ten mutants of `src/spm.cho` were each killed by it**: the lowest score first, the rightmost tie, no `▁` after a special token, the scores compared as raw bits (a positive score below a negative one), the first id of a shared text, the shortest special token first, no byte fallback, the left pair not queued again after a join, stale pairs not dropped, and a four-byte character taken as four (this one survived the first toy, whose four-byte character was no token either way; a token `🙂` was added for it).
* **Time:** 200,000 copies of one letter, 50,003 ids, 0.23 s; 44 KB of the corpus's sentences, 12,161 ids, 0.04 s.

## 4. E2: Q8_0 is a kernel that exists, with another group **[read]**

Kolibri's head (Q6_K) is unpacked by the host to a signed byte a weight and an f32 scale a group of 16, and `tests/chx/matvec_i8_rows.chx` multiplies by it with `dequant_i8 q s g 16` (`docs/kolibri.md` section 25). Q8_0 is the same thing with a group of 32: the byte is the code, the f16 scale becomes an f32 exactly, the row scale `g` is ones. **`code x scale` is exact in f32** (8 bits times 11), so the product reads the file's numbers, not a rounding of them. No new operation of the language.

* **Kernels:** `matvec_i8_rows` with the group a parameter (32 here, 16 for Kolibri's head, which must not change: its goldens stay), and its prefill form `matmul_i8_pass` after Kolibri's `matmul_q4_pass`.
* **f16 is not used for these weights.** A Q8_0 weight has up to 18 significant bits; Kolibri measured what rounding its Q4_0 weights to f16 did (logits moved by up to 0.79, one choice of 25 changed: `docs/kolibri.md` section 3). Not measured again here; not taken.
* **Memory:** the codes are 1.39 GB and the scales, as f32, 0.17 GB a token's matrices; the embedding stays on the host and a row is picked as Kolibri's is.

**Built (E2)** `[2026-12-06]`. **Corrected:** "the group a parameter" needed a change of the language, not only of the kernel: the group of `dequant_i8` (and of `dequant_fp4`, `dequant_q4`) was a number written in the kernel, and the parser refused a name there. It is now a number or a constant of the algo, folded where the other constants are (`src/parser.cho`, `src/elab.cho`, about 10 lines), and refused if it is not a whole number above zero then: by the scales' shape `k / gs` first (rule `offset`, the case `gs=0`), by the operation otherwise (rule `shape`). **All 749 recorded goldens agreed with the change made and no kernel changed.** Then:

* `matvec_i8_rows(n, k, gs)`: the one kernel for Kolibri's head (`gs=16` in `models/kolibri_step.model`) and Q8_0 (`gs=32`). Kolibri's three recorded cases were recorded again under their new names; **their kernels and runs are the old ones byte for byte but for the kernel's name**, which now carries the 16.
* `matmul_i8_pass(m, n, k, bm, gs)`, its form for a pass, after `matmul_q4_pass`.
* Cases (`tests/cases.txt`, E2): the 1.7B's products, fused q/k/v (4,096 x 2,048), gate and up (11,264 x 2,048), down (2,048 x 5,632), one row and a pass of 16 at 4 rows a threadgroup; small ones run with groups of 32 and 16; a group of 0 refused. `tests/given_emu.sh` section 2b: Q8_0's codes of either sign and two scales a row through both kernels on both emulators, against the interpreter and against awk's sums.
* **Two mutants of the lowering, each killed by section 2b on both emulators**: the several-row form's scale read with a group of 16 whatever the kernel says (`matmul_i8_pass` faults or answers other numbers), and the one-row form's the same (`matvec_i8_rows` with `gs=32` the same). Kolibri's model file names `gs=16` on its head; the six recorded expansions of it (`golden/model/kolibri_step.*.sha256`) changed in that line alone, diffed and recorded again.
* The product of 11,264 x 2,048 is too large for the interpreter, so the emulator stage has no reference for it (`tests/cuda-emu-known.txt`, as the other large cases); its smaller relatives are compared.
* Not yet measured: their time on the Metal GPU at the model's sizes, and the f16 scale's conversion, which is the host's (E5).

## 5. E3: the rotary, as the file stores it

The kernels rotate as Hugging Face's Llama does, **`rotate_half`**: the halves of a head are the pairs (`dec_post.chx`, `dec_post_g.chx`) **[read]**. llama.cpp's converter **reorders the rows of `attn_q` and `attn_k`** so that its own rotary, on adjacent pairs, gives the same result **[open: from memory of `convert_hf_to_gguf.py`'s `LlamaModel.permute`, not read for this document; E3 reads it, and the first logits settle it]**. Two ways to meet:

* **The host undoes the reordering** when it writes the weights: within each head of 128 rows, row `2i` of the file is row `i` and row `2i + 1` is row `64 + i`. Then the kernels stay as they are. Chosen.
* A kernel that rotates adjacent pairs. Not chosen: a second kernel to keep for the same arithmetic.

**Held to:** the first logits of section 2's prompts. A reordering done wrong (or not at all) still gives a model that runs and a wrong text; a mutant of the host's reordering must move them, and the gate kills it.

`dec_post_g` divides each q and k head by its root mean square (Kolibri's heads have norms); EuroLLM's do not, so the step uses **`dec_post` with the head counts as parameters and no norm**: `dec_post.chx` is written for Qwen2's 12 + 2 heads with a bias. A form `dec_post_h(r, nq, nkv)` with the bias kept (zeros here: adding 0 changes nothing, to the bit). **[Corrected when built, below: no bias, and the head's size a parameter.]**

**Built (E3)** `[2026-12-06]`. `tests/chx/dec_post_h.chx`, `dec_post_h(r, nq, nkv, hd)`: `dec_post_g` without the heads' norm, **without a bias** (a `llama` GGUF's attention has none; a family with one, as Qwen2, is another model file's), and **with the head's size `hd` a constant**, so the Llama models whose heads are 64 or 128 are one kernel. Cases for the 1.7B, a step and a pass of 16.

**`tests/llama_rope.sh`** (in the gate, the interpreter, no model): rows of 4 q, 2 k and 2 v heads of 16 at positions 5 and 1,000, as the file stores them, rotated two ways: llama.cpp's rotary of adjacent pairs `(x[2i], x[2i+1])` by `p * base^(-2i / hd)`, written in awk; and the rows put back in the halves' order (above), then `dec_post_h`. **They agree to 5e-7, the values copied.** Killed: the rows left in the file's order (1.7 apart), the halves' order the other way round (1.4), a rotation the other way in the kernel (1.4). This holds the kernel and the reordering's rule to llama.cpp's arithmetic as written above; **it does not settle that the rule is the converter's**: llama.cpp's source was read for it and the converter's `permute` and the `llama` architecture's rotary type were not found in what was read (`convert_hf_to_gguf.py` now imports its model classes from a package). **[open, still: E4's first logits against Ollama settle it]**; the host writes the reordering (E5) with a switch to leave it out, so a wrong guess costs a flag, not a kernel.

**Settled (E4)** `[2026-12-06, measured]`: the 1.7B with the rows reordered gives Ollama's greedy text on section 2's three prompts (section 6); with them left in the file's order (`llama_gpu weights ... keep`), "The capital of France is" continues " Paris.\nThe capital of France.\nThe capital of France." and the Spanish prompt " Madrid, la capital de España.", neither Ollama's. The reordering is the converter's.

## 6. E4: the step, `models/llama_step.model`

**Generic for any `llama` GGUF [the user's decision, 2026-12-06].** Kolibri's and Qwen4's hosts are each a program of their own (1,199 and 1,429 lines) and their model files 736 and 380 **[measured: `wc -l`]**; that, not the kernels, is what a new model costs here. So E4 and E5 are written once for the architecture, not for EuroLLM: nothing in the model file or the host names EuroLLM, every size comes from the file, and a GGUF the two cannot run is refused with a rule tag that names what is missing (a tensor's type, a key, a rotary scaling). The 9B, the 22B and other `llama` GGUFs (the older Llamas, Mistral's dense models) are then a kernel for their weights' type where there is none (section 8), not a new host. Held to: the 1.7B against Ollama, and the toy model of the gate at sizes other than the 1.7B's (another head size, another ratio of heads), so that a size written in where it should be read fails a test.

One model file for the Llama family, every number from the GGUF's `llama.*` keys: `NL`, `D`, `NQ`, `NKV`, `HD` (the head's size: the key length, or `D / NQ`), `F` (the MLP), `EPS`, the rotary base, the vocabulary, and the weights' kind (`Q8_0` here; a kind is the product kernel and its group, a definition of the model file). Kolibri's step is the template for everything but the experts and the indexed layers **[read: `models/kolibri_step.model` uses `rmsnorm_rows`, `matvec_q4_rows`, `dec_post_g`, `attention_scores_p`, `attention_pvl_p`, `swiglu`, `step_add`, the sampler's kernels]**:

| piece | from |
|---|---|
| the norms, the residuals, SwiGLU | `rmsnorm_rows`, `step_add`, `swiglu`, as Kolibri |
| q, k, v and o, gate, up and down | `matvec_i8_rows` with group 32, the q/k/v rows fused as one product |
| rotary, the key and value cache | `dec_post_h`, then the cache as Kolibri's sliding layers but **without the ring**: EuroLLM attends to every position, so the cache is `T` positions long |
| attention | `attention_scores_p` and `attention_pvl_p` with 16 over 8 heads |
| the head and the choice | `matvec_i8_rows` on 128,000 rows, then the arg max or the sampler, as Kolibri |

**Held to Ollama, as a whole:** for section 2's three prompts and a fourth of 300 tokens, teacher-forced on Ollama's greedy ids (from its tokens' text through E1), the arg max at every position equal to Ollama's choice wherever Ollama's two best are at least 0.05 apart in log-probability, and the log-probabilities of the two best within **[open: a bound set after the first run, from what Q8_0 in llama.cpp does to the activations; its Metal product keeps them f32, to be read before the bound is written]**. There is no per-layer reference: Ollama gives none, and a reference written here would be this reader's again. A wrong layer moves the logits; the mutants (a layer's norm, the rotary's reordering, the group of 32, one head of the eight's key) show that it does.

**In the gate (no GPU, no model)**: as `tests/kstep.sh` does for Kolibri, small Llama layers of the model file on the CPU session against awk's arithmetic: the norm, the rotary, grouped-query attention, SwiGLU, Q8_0's codes and scales; with mutants.

**Built (E4)** `[2026-12-06]`. `models/llama_step.model` (344 lines; Kolibri's is 736): nothing in it names a model, and its sizes are the definitions `llama_gpu sizes` prints from the file. **Corrected** from the table above:

* **One form for every weight kind, a group of 16 and an offset.** Not "`matvec_i8_rows` with group 32": the 9B's and 22B's files mix Q4_K and Q6_K, and which matrices are which changes from layer to layer, so the host writes every matrix as a signed byte a weight, an f32 scale a 16 and (where the file has a Q4_K matrix, `OFF=1`) an f32 offset a 16: Q8_0's scale written for both 16s of its 32, Q6_K's codes and scales as Kolibri's head, Q4_K's 4-bit code with `d sc` and `-dmin m`. Each is exactly the file's number in f32. The product is `matvec_i8_rows` (`gs=16`) and, with `OFF=1`, the 16-sums of the row (`group_sum.chx`) times the offsets added (`matvec_res.chx`): Kolibri's Q4_1 arithmetic. The pass's are `matmul_i8_pass`, `group_sum`, `matmul_res_pass`.
* **The embedding is f32 rows**, picked by the id into a `step_add` with zeros: no kernel of its own (1 GB for the 1.7B, 3.1 GB for the 22B).
* **The attention is the long form over the whole cache** (`attention_scores_ps`, `attention_stats`, `attention_pvl_p`; the pass's `attention_scores_pbs`, new, a pass's scores with the scale a parameter), under a mask of `NS` rows of `T`: it **grows with the square of the positions** (256 MB at 8,192), and every step scans all `T` keys. Kolibri's rule against the square is not kept here; past 8,192 positions it is the next thing to change.
* `dec_post_h` (E3) does the rotary; no bias, no norm of the heads.

**Held to Ollama** `[measured, 2026-12-06, Metal]`: greedy from section 2's three prompts, the 1.7B's text is Ollama's word for word: " Paris.\nThe capital of France is Paris.\nThe capital", " 3,4 Millionen Einwohner. Berlin ist eine der größten Städte in Europa.\nBerlin ist eine moderne Stadt, aber auch", " Madrid.\nLa ciudad más poblada es Madrid.\nLa moneda oficial es el". **Not done:** the teacher-forced log-probabilities and the bound above; the text is the whole comparison so far.

**`tests/llama_step.sh`** (in the gate): two layers 64 wide, 4 over 2 heads of 32, an MLP of 96, a vocabulary of 128, every matrix with codes, scales and offsets, text files on the CPU session, against awk's double arithmetic of a Llama decoder. Greedy from 6 ids and 4 steps more: each id awk's, the last logits within 3.2e-6; a pass of 16 ids, then a step and 3 more: awk's ids, the logits within 4.9e-6. Killed: the offsets left out (`OFF=0`, the logits 4.3 apart), the scale of heads of 128 for heads of 32 (4.3), the pass's mask read a row for all 16, the pass's angles read a row for all 16.

## 7. E5 to E7: the host, generation, serving

* **E5, the host** (`tests/llama_gpu.cho`, after `tests/kolibri_gpu.cho`, **for any `llama` GGUF**, section 6): the sizes and the weights' kind read from the file and written as the model file's definitions; the GGUF's Q8_0 blocks into codes and f32 scales (each weight kind a function: Q8_0 now, Q4_K when section 8 decides); the q/k reordering of section 5 (a switch leaves it out); the norms, the rotary tables from the file's base, the prompt through E1, the chat template from the file. Refused with a rule tag: a matrix of a kind with no function, a `llama` key missing, a rotary scaling (`llama.rope.scaling.*`, as Llama 3.1's) not done, a head size the kernels do not take, a vocabulary larger than the head.
* **E6, generation:** the step feeding itself, the end at `<|im_end|>` or `</s>` (the template's end, and the file's `eos_token_id` 4, are read, not assumed), the sampler as Kolibri's. Equal to Ollama's greedy text on section 2's prompts, raw and through the chat template.
* **E7, serving:** a runner for the front (`docs/serving.md`), `scripts/eurollm-serve`, after `scripts/kolibri-serve`; the chat template from the file; the time a token against Ollama's on the same file on an idle machine.

**Built (E5 to E7)** `[2026-12-06]`.

* **E5, `tests/llama_gpu.cho`** (975 lines, for any `llama` GGUF; Kolibri's host is 1,199 for one model), built by `scripts/build-llama.sh`. `sizes` prints the model file's definitions, the context, the end and start tokens and the template's form; `weights` the files of section 6 (the q/k reordering, `keep` to leave it out); `inputs` the angles, the mask, the zeros. Refused with a rule tag: an architecture other than `llama` and a missing or unusable size (`llama-meta`), a matrix of a type other than Q8_0, Q4_K, Q6_K (`llama-kind`), a rotary scaling or a rotary on part of a head (`llama-rope`), a tensor not of the file's sizes (`llama-tensor`). Measured: the 1.7B's weights 2.6 GB in 19 s, the 9B's 14 GB in 45 s.
* **E6, generation:** the step feeding itself, as Kolibri's (the request `1 ID MASK`, the arg max or the sampler of models/kolibri_step.model with a top-k of 40). Greedy is what was compared (section 6); the sampler is the same kernels as Kolibri's and was not measured here.
* **E7, the server: not a new one.** `kolibri/kserve.cho` already drives any session file of the same requests; it gains `--chat chatml|chatml-sys` (`llama/lchat.cho`, 86 lines: the 9B's and 22B's ChatML, each message trimmed, and the 1.7B's, a system block always written), the SentencePiece tokenizer where the GGUF's is `llama` (`src/spm.cho`, E1), and Ollama's `POST /api/chat` (with `stream: false`) beside `/api/generate` and OpenAI's `/v1/chat/completions`: 93 lines added. Tools are refused under ChatML (the template has none). **`scripts/llama-serve <gguf>`** writes the weights once, the tables, and starts `build/cancho-gpu-kolibri` with `models/llama_step.model`, the definitions, the template's form and passes of 16; the context is the file's but at most 8,192 (`--ctx`). **[read, not measured]** the 1.7B's template leaves out the newline after each message's `<|im_end|>`; `lchat` writes it (one token).
* Measured on the 1.7B through `/api/chat` (Metal, the machine loaded by other work): "What is the capital of France? Answer in one sentence." answered "The capital of France is Paris." in 0.5 s; 2,275 new tokens in 31.4 s (72 a second) after a prompt mostly kept from the request before.

## 8. What to expect, and the 9B and 22B **[reckoned]**

* **Time a token.** 1.48 GB of weights at this machine's 546 GB/s is 2.7 ms at best; Qwen4's step measured about 9 ms a token that is not the GPU's work (host round trip, launches; `docs/qwen4.md`). With about 12 launches a layer (290 a token), **10 to 15 ms, 65 to 100 tokens a second**, under Ollama's 130. The step-loop work planned for Qwen4 (the steps chained on the device) is what closes that, and serves this model as much.
* **The 9B and the 22B** are the same model file: 42 layers of 4,096 with 32 over 8 heads for the 9B, if its GGUF says so (its `config.json` is behind the gate; its GGUF is not: its header settles it); 54 layers of 6,144, 48 over 8, rotary base 1,000,000 for the 22B. Their files are Q4_K_M: **Q4_K has no kernel here**. Either the host unpacks Q4_K's two-level scales into `dequant_q4`'s form (a scale and an offset a group of 32, exact in f32: Q4_1's form, which Kolibri reads), or a Q8_0 file is taken. Decided when the 1.7B runs, not here. **Decided (E4): the first, in section 6's one form** (a byte a code, a scale and an offset a 16, both f32), with Q6_K beside it. The cost is memory: about 1.5 bytes a weight against Q4_K's 0.56. **[measured]** The 9B's file says 42 layers of 4,096, 32 over 8 heads of 128, an MLP of 12,288, a context of 4,096, `add_space_prefix` false; its weights are 14 GB, and it runs (greedy, " Paris.\nThe capital of France is Paris.\n..." and a German continuation in grammatical German), with **no reference to hold it to**: Ollama has only the 1.7B. The 22B's says 54 layers of 6,144, 48 over 8, an MLP of 16,384, a context of 32,768, base 1,000,000, no start token; **[reckoned]** its weights are 36 GB (21.9 billion weights: 21.9 GB of codes, 5.5 of scales, 5.5 of offsets, 3.1 of the embedding), not written: the disk has 31 GB free (section 10). **[measured]** 33 GiB (35.5 GB) written in 81 s, once disk was freed; it answers "The capital of France is Paris." through `/api/chat`.

## 9. Stages, each a gate

* **E0. The reference** **[done, section 2]**.
* **E1. The tokenizer** **[done, section 3]**.
* **E2. `matvec_i8_rows` with its group a parameter, and `matmul_i8_pass`** (section 4) **[done]**: the group a constant in the language; against the interpreter and awk on the emulators, with mutants; Kolibri's kernels unchanged but for their name. (Written first "against float64": no new Python, so awk's sums.)
* **E3. `dec_post_h` and the host's reordering** (section 5) **[done: the kernel, and the rule against llama.cpp's rotary; that the rule is the converter's, E4]**.
* **E4. The step** (section 6), teacher-forced against Ollama's log-probabilities. **[done: greedy text equal to Ollama's, and tests/llama_step.sh; the log-probabilities not compared]**
* **E5. The host** (section 7). **[done]**
* **E6. Generation**, greedy then sampled. **[greedy done; sampling built, not measured]**
* **E7. Serving and the time a token.** **[served; the time against Ollama's on an idle machine not measured]**

**Not in this plan:** contexts past 8,192, more than one sequence, a prefill on the matrix unit (G12's second half, after E7). (The 9B and 22B's Q4_K was here; it is done, section 8.)

## 10. What needs a yes before it happens

* **Nothing else is downloaded for the 1.7B.** The 9B's and the 22B's Q4_K_M files are downloaded (asked for on 2026-12-05; 5.58 GB and 13.66 GB, done 2026-12-06) in `~/.cache/cancho-media/eurollm-9b-gguf/` and `eurollm-22b-gguf/`; they are not used before section 8's choice.
* **The reference lives in Ollama** as `eurollm-1.7b-q8-ref` (1.8 GB). Removing it is the user's call.
* **The 22B's weights need disk** `[2026-12-06]`: about 36 GB (section 8) with 31 GB free. What to free (the other models' weights as the device reads them are written again from their files on their first run) is the user's call. **Done:** the user had Kolibri's (`kolibri-w`, 41 GB, written again from its GGUF on its next serve) deleted; the 22B's are 33 GiB.

## 11. Writing cancho with the guide **[measured, 2026-12-06]**

The question asked: can the three write cancho with the context they would be given? The test is the cancho repository's own harness (`eval/harness/run.py`, run unchanged, its `ollama` provider pointed at `scripts/llama-serve` through `/api/chat`): nine tasks (crc32, sha256, base64, sort_numbers, word_freq, hmac_sha256, csv_sum, dns_query_name, mqtt_connect_encode), the guide as the system prompt (condition A), the checker's refusal sent back for up to 3 tries, greedy, seed 1. The machine was loaded by other work throughout (load average about 27), so no time here is a speed.

**The context window is the first limit.** `cancho agent-guidelines` is 13,586 tokens by EuroLLM's tokenizer; a cut of it (sections 0 to 3.1, 4 to the start of 7, and 8: 5,660 tokens) was tried first. Over 4,096 positions both models stop answering. **The server is not the cause**: greedy through `/api/generate` with `raw`, the 1.7B's text from our server and from Ollama on the same file are the same word for word at 2,260, 4,299, 4,724 and 5,528 prompt tokens, and at 4,724 both continue the guide instead of answering. The files say 8,192 (1.7B) and 4,096 (9B) positions; **[not read here]** the 1.7B's model card says it was trained on sequences of 4,096. So the guide given was a tight one of 2,641 tokens: the title, sections 0 to 2 (the loop, ownership, a `res` value consumed once), 6 (five things that cost a compile) and 8 (what the language does not have). It leaves out the library (section 7), which is the larger loss.

| | tasks passed | how they failed |
|---|---|---|
| **1.7B**, 5,660-token guide | 0 of 9 | Each first answer ran to the 8,192 positions (about 2,400 tokens of `"` and `//`, past 4,500 positions); the second try had no room (HTTP 400). |
| **1.7B**, tight guide | 0 of 3 (stopped) | The answer is the guide copied back, section by section, without a program, and does not end: 5,400 tokens to the window's end. Stopped after 3 tasks. |
| **22B**, the whole guide (13,747 tokens), 20,480 positions | **0 of 9** | All 9 gave up after 3 tries. The program's frame is right (`split`, `release` of each capability, `borrow mut io as &!i in`), the library is invented: `import std.zlib`, `writefln(i, "%08x", crc)`, a `crc32` that is not there (`cancho check`: `no module std.zlib`). |
| **9B**, tight guide | **0 of 9** | 7 gave up after 3 tries; 2 answers ran until the window ended. The programs are cancho's shape (`fn main(world: World) -> [] int`, `split`, `release`) with Rust inside: `let mut`, `?`, `println!`, methods on slices (`cancho check`: `unexpected character ?`). |

**What this says.** The 1.7B is not a code model at this size: with the guide it copies the guide back. The 9B has read the guide's shape but writes Rust in it, and three tries with the checker's words do not move it. The 22B, given the whole guide (library included), writes the frame the guide teaches and invents the rest, and the checker's words over three tries do not bring it to a program that builds. **None of the three is a model to write cancho with**, at greedy and with condition A. The 22B's weights: 33 GiB, written in 81 s; its first request (the guide read 16 tokens a pass, each pass over all 20,480 positions) took 17 minutes, and every later one kept the guide and answered in 0.5 to 2 minutes (about 5 tokens a second at 14,000 positions, the machine loaded). Not tried: condition B (five example programs: about 9,000 tokens more, too long for the two smaller ones), and sampling.

**Found by this test and fixed:** the server dropped the first space of an answer (`spm.decode` drops the space the encoder puts first, which is right for the text of `encode` and wrong for an answer that continues a prompt: Ollama's answer began with four spaces, ours with three). `spm.decode_more` keeps it, the server uses it, and `cancho-gpu detokenize --more` is checked in `tests/spm.sh` (the mutant that drops it again is killed).
