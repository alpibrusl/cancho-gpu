# EuroLLM on the GPU: the 1.7B first, and a Llama step any of the three can use (design, 2026-12-05)

> **Status: a design, written before the code.** Nothing below is built. What was **read** (the GGUF's header and tensors with this repository's `cancho-gpu gguf`, the kernels and model files named) is marked **[read]**; what was run, **[measured]**, on one Apple M4 Max with 64 GB; arithmetic or judgment, **[reckoned]**. A claim that turns out false is corrected in place.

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

What llama.cpp's `llama` tokenizer does, and what E1 writes in `src/spm.cho` **[open: from memory of llama.cpp's `llm_tokenizer_spm`, not read for this document; E1 reads it before the code]**:

1. The control and user-defined tokens (`token_type` 3 and 4, e.g. `<|im_start|>`) are matched in the text first and become their ids; the text between them goes on.
2. A space is prefixed to each such stretch (`add_space_prefix`), and every space becomes `▁` (U+2581).
3. The stretch is split into UTF-8 characters; then, repeatedly, the adjacent pair whose concatenation is a piece of the vocabulary **with the highest score** is merged (ties to the leftmost), until no pair is a piece.
4. A symbol that is not a piece becomes its bytes, each the piece `<0xXX>` (`token_type` 6).
5. `<s>` (1) before it all.

**Held to**, since Ollama gives no ids: (a) `prompt_eval_count` on a corpus of a few hundred lines in the European languages EuroLLM is trained on, with code, numbers and emoji among them, minus one for `<s>`, equal to the number of ids here, line by line; (b) `detokenize` of the ids giving the line back, byte for byte; (c) section 5's stage, where a prompt tokenized wrong moves the first logits away from Ollama's. A merge order that differs from llama.cpp's on a tie can give the same count and the same text with other ids: (a) and (b) do not catch that, (c) does when it matters to the model. **[open]** whether `tokenizer.json` (Hugging Face's form of the same vocabulary, as merges) should be read as a second oracle of ids.

Refusals, each with a rule tag: a `llama` tokenizer with no scores (`tok-spm-scores`), a byte that has no `<0xXX>` piece (`tok-spm-byte`), a `token_type` other than 1 to 6 (`tok-spm-type`).

## 4. E2: Q8_0 is a kernel that exists, with another group **[read]**

Kolibri's head (Q6_K) is unpacked by the host to a signed byte a weight and an f32 scale a group of 16, and `tests/chx/matvec_i8_rows.chx` multiplies by it with `dequant_i8 q s g 16` (`docs/kolibri.md` section 25). Q8_0 is the same thing with a group of 32: the byte is the code, the f16 scale becomes an f32 exactly, the row scale `g` is ones. **`code x scale` is exact in f32** (8 bits times 11), so the product reads the file's numbers, not a rounding of them. No new operation of the language.

* **Kernels:** `matvec_i8_rows` with the group a parameter (32 here, 16 for Kolibri's head, which must not change: its goldens stay), and its prefill form `matmul_i8_pass` after Kolibri's `matmul_q4_pass`.
* **f16 is not used for these weights.** A Q8_0 weight has up to 18 significant bits; Kolibri measured what rounding its Q4_0 weights to f16 did (logits moved by up to 0.79, one choice of 25 changed: `docs/kolibri.md` section 3). Not measured again here; not taken.
* **Memory:** the codes are 1.39 GB and the scales, as f32, 0.17 GB a token's matrices; the embedding stays on the host and a row is picked as Kolibri's is.

## 5. E3: the rotary, as the file stores it

The kernels rotate as Hugging Face's Llama does, **`rotate_half`**: the halves of a head are the pairs (`dec_post.chx`, `dec_post_g.chx`) **[read]**. llama.cpp's converter **reorders the rows of `attn_q` and `attn_k`** so that its own rotary, on adjacent pairs, gives the same result **[open: from memory of `convert_hf_to_gguf.py`'s `LlamaModel.permute`, not read for this document; E3 reads it, and the first logits settle it]**. Two ways to meet:

* **The host undoes the reordering** when it writes the weights: within each head of 128 rows, row `2i` of the file is row `i` and row `2i + 1` is row `64 + i`. Then the kernels stay as they are. Chosen.
* A kernel that rotates adjacent pairs. Not chosen: a second kernel to keep for the same arithmetic.

**Held to:** the first logits of section 2's prompts. A reordering done wrong (or not at all) still gives a model that runs and a wrong text; a mutant of the host's reordering must move them, and the gate kills it.

`dec_post_g` divides each q and k head by its root mean square (Kolibri's heads have norms); EuroLLM's do not, so the step uses **`dec_post` with the head counts as parameters and no norm**: `dec_post.chx` is written for Qwen2's 12 + 2 heads with a bias. A form `dec_post_h(r, nq, nkv)` with the bias kept (zeros here: adding 0 changes nothing, to the bit).

## 6. E4: the step, `models/llama_step.model`

One model file for the Llama family, every number from the GGUF's `llama.*` keys: `NL`, `D`, `NQ`, `NKV`, `F` (the MLP), `EPS`, the rotary base, the vocabulary. Kolibri's step is the template for everything but the experts and the indexed layers **[read: `models/kolibri_step.model` uses `rmsnorm_rows`, `matvec_q4_rows`, `dec_post_g`, `attention_scores_p`, `attention_pvl_p`, `swiglu`, `step_add`, the sampler's kernels]**:

| piece | from |
|---|---|
| the norms, the residuals, SwiGLU | `rmsnorm_rows`, `step_add`, `swiglu`, as Kolibri |
| q, k, v and o, gate, up and down | `matvec_i8_rows` with group 32, the q/k/v rows fused as one product |
| rotary, the key and value cache | `dec_post_h`, then the cache as Kolibri's sliding layers but **without the ring**: EuroLLM attends to every position, so the cache is `T` positions long |
| attention | `attention_scores_p` and `attention_pvl_p` with 16 over 8 heads |
| the head and the choice | `matvec_i8_rows` on 128,000 rows, then the arg max or the sampler, as Kolibri |

**Held to Ollama, as a whole:** for section 2's three prompts and a fourth of 300 tokens, teacher-forced on Ollama's greedy ids (from its tokens' text through E1), the arg max at every position equal to Ollama's choice wherever Ollama's two best are at least 0.05 apart in log-probability, and the log-probabilities of the two best within **[open: a bound set after the first run, from what Q8_0 in llama.cpp does to the activations; its Metal product keeps them f32, to be read before the bound is written]**. There is no per-layer reference: Ollama gives none, and a reference written here would be this reader's again. A wrong layer moves the logits; the mutants (a layer's norm, the rotary's reordering, the group of 32, one head of the eight's key) show that it does.

**In the gate (no GPU, no model)**: as `tests/kstep.sh` does for Kolibri, small Llama layers of the model file on the CPU session against awk's arithmetic: the norm, the rotary, grouped-query attention, SwiGLU, Q8_0's codes and scales; with mutants.

## 7. E5 to E7: the host, generation, serving

* **E5, the host** (`tests/llama_gpu.cho`, after `tests/kolibri_gpu.cho`): the GGUF's Q8_0 blocks into codes and f32 scales, the q/k reordering of section 5, the norms, the rotary tables, the prompt through E1. Refused with a rule tag: a matrix that is not Q8_0 or F32, a `llama` key missing, a head size other than 128, a vocabulary larger than the head.
* **E6, generation:** the step feeding itself, the end at `<|im_end|>` or `</s>` (the template's end, and the file's `eos_token_id` 4, are read, not assumed), the sampler as Kolibri's. Equal to Ollama's greedy text on section 2's prompts, raw and through the chat template.
* **E7, serving:** a runner for the front (`docs/serving.md`), `scripts/eurollm-serve`, after `scripts/kolibri-serve`; the chat template from the file; the time a token against Ollama's on the same file on an idle machine.

## 8. What to expect, and the 9B and 22B **[reckoned]**

* **Time a token.** 1.48 GB of weights at this machine's 546 GB/s is 2.7 ms at best; Qwen4's step measured about 9 ms a token that is not the GPU's work (host round trip, launches; `docs/qwen4.md`). With about 12 launches a layer (290 a token), **10 to 15 ms, 65 to 100 tokens a second**, under Ollama's 130. The step-loop work planned for Qwen4 (the steps chained on the device) is what closes that, and serves this model as much.
* **The 9B and the 22B** are the same model file: 42 layers of 4,096 with 32 over 8 heads for the 9B, if its GGUF says so (its `config.json` is behind the gate; its GGUF is not: its header settles it); 54 layers of 6,144, 48 over 8, rotary base 1,000,000 for the 22B. Their files are Q4_K_M: **Q4_K has no kernel here**. Either the host unpacks Q4_K's two-level scales into `dequant_q4`'s form (a scale and an offset a group of 32, exact in f32: Q4_1's form, which Kolibri reads), or a Q8_0 file is taken. Decided when the 1.7B runs, not here.

## 9. Stages, each a gate

* **E0. The reference** **[done, section 2]**.
* **E1. The tokenizer** (section 3).
* **E2. `matvec_i8_rows` with its group a parameter, and `matmul_i8_pass`** (section 4): against float64 with mutants; Kolibri's goldens unchanged.
* **E3. `dec_post_h` and the host's reordering** (section 5).
* **E4. The step** (section 6), teacher-forced against Ollama's log-probabilities.
* **E5. The host** (section 7).
* **E6. Generation**, greedy then sampled.
* **E7. Serving and the time a token.**

**Not in this plan:** contexts past 8,192, more than one sequence, the 9B and 22B's Q4_K (section 8), a prefill on the matrix unit (G12's second half, after E7).

## 10. What needs a yes before it happens

* **Nothing else is downloaded for the 1.7B.** The 9B's and the 22B's Q4_K_M files are downloading (asked for on 2026-12-05) into `~/.cache/cancho-media/eurollm-9b-gguf/` and `eurollm-22b-gguf/`; they are not used before section 8's choice.
* **The reference lives in Ollama** as `eurollm-1.7b-q8-ref` (1.8 GB). Removing it is the user's call.
