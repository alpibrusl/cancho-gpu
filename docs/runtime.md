# The runtime core: reading a model (slice 9a)

> **Read this document after `native.md` N2f.** It was written when lex-gpu's `lex-rt` Rust was the oracle of every reader here, and says so
> where it describes how they were first built. That has changed:
>
> * **GGUF, sampler:** the Rust oracles are retired. `tools/gguf_dump.py` (an independent reader) and `tools/sampler_dump.py` (a Python
>   implementation of the algorithm) reproduce the goldens the Rust made, byte for byte (`tests/oracles.py`), and the GGUF dump is also
>   identical to `cancho-gpu`'s on six real models (0.27 to 5.6 GB).
> * **Tokenizer:** the oracle is Hugging Face `tokenizers`. Against it `cancho-gpu tokenize` **differed** on real Qwen tokenizers while it
>   was held to the Rust (issue [#51](https://github.com/alpibrusl/cancho-gpu/issues/51)); that is fixed (§9), and now no record of 37
>   hand-written, 500 + 3,000 random and 800 real prose and code records differs. The "identical with lex-rt's" figures below are history.
> * **Unicode tables:** from Python's `unicodedata`; no Rust tool is left in the repository.

> **Status: all four stages built and measured: GGUF headers (§2–§5),
> safetensors headers (§7–§8), the BPE tokenizer (§9) and the sampler
> (§10), each on fixtures and, where there are real files, on those.** What
> is left is §6. Issue
> [#5](https://github.com/alpibrusl/cancho-gpu/issues/5).

Slice 9a ports the model-facing core of lex-gpu's `lex-rt` into cancho:
the part that reads a checkpoint and turns text into tokens and logits
into a token. It is pure CPU; nothing here needs a device. The Rust is the
oracle, as it is for the compiler (`docs/design.md` §1): a result is
accepted when it is **byte-identical** with what `lex-rt` produces for the
same input, and a refusal when `lex-rt` refuses the same input, or is
stricter in a way §3 lists.

Order, as the issue gives it, each stage its own pull request with its own
fixtures and gate:

1. GGUF headers: metadata and the tensor directory. *(built)*
2. Safetensors headers. *(built)*
3. The BPE tokenizer. *(built)*
4. The sampler. *(built)*

## 1. Why headers first, and what a header is

A GGUF file is a header and then tensor bytes. The header is the magic
`GGUF`, a version, the two counts, the metadata (key, type, value; arrays
and strings nest) and the tensor directory (name, dimensions, ggml type,
offset). The tokenizer lives in the metadata, as arrays of tens of
thousands of strings, so the header is both the smallest thing worth
getting exactly right and the bulk of what stages 3 and 4 read.

## 2. The reader

`src/gguf.cho` reads the first 32 MiB of the file (`gguf_cap`, more than
any header) straight into the text pool, as `main.cho` reads a `.chx`
source, and keeps **positions**: a key is `(start, length)`, a value is
the position after its type, a tensor's dimensions are the position of the
first. `parse` allocates only the small records naming those positions
(in `m`), so a vocabulary of 150,000 strings costs a count and a skip, not
150,000 copies. `skip` steps over any value, nested arrays included, and
is what both `parse` and the dump use.

It has no input that traps. Every length read from the file is a 64-bit
pattern, checked as a value against the bytes left (`room`) before it is
used; a metadata count is checked against the smallest record it could
describe (13 bytes), a tensor count against 24; an array of strings is
checked against its 8-byte minimum before the loop. `tests/gguf/fuzz.py`
feeds it every prefix of a header and 1,000 byte-mutated copies of it
(2,696 files): each answers a dump or `error[gguf-…]`, none traps or
hangs.

## 3. Where it is stricter than the Rust, and where it is the same

`lex-rt` accepts several things a reader of untrusted files should not.
This reader refuses them, each with a rule tag and a fixture in
`tests/gguf/reject/`, and in that direction by design: it adds refusals and removes none.
That every file it accepts `lex-rt` reads the same way is checked on the
fixtures (§5), not proved; the hostile files below are not compared with
the Rust.

| Rule | Refuses | `lex-rt` |
|---|---|---|
| `gguf-magic`, `gguf-truncated`, `gguf-value-type` | the same inputs | refuses (a string, not a tag) |
| `gguf-version` | version < 2 (as `lex-rt`) and version > 3 | accepts any version ≥ 2 |
| `gguf-duplicate` | a metadata key or tensor name twice | the later silently replaces the earlier |
| `gguf-alignment` | `general.alignment` that is not an integer in 1..1048576 | not an integer: uses 32; 0: panics |
| `gguf-block` | a tensor whose element count is not a whole number of blocks | rounds the byte count down |
| `gguf-tensor-offset` | an offset that is not a multiple of the alignment | accepts |
| `gguf-dims` | more than 8 dimensions, or a dimension or element count past 2^62 | accepts, and can overflow `usize` |
| `gguf-depth` | arrays nested more than 8 deep | recurses without a bound |
| `gguf-string` | a key or tensor name of 16 MiB or longer (a text-pool handle holds 24 bits of length) | accepts |
| `gguf-tensor-range` | `--sum` on a tensor whose bytes were not all read | `raw` fails the same way |

One difference is in the other direction and is stated, not hidden:
`lex-rt` reads strings with `from_utf8_lossy`; this keeps the file's
bytes. They agree on valid UTF-8; for invalid UTF-8 `lex-rt`'s value
contains U+FFFD and this reader's contains the original bytes (no fixture
covers it, because the dump escapes every byte past ASCII).

## 4. The dump, and how it is held to the oracle

`cancho-gpu gguf <file> [--sum]` prints a canonical text of the header
(`src/gguf_dump.cho`); `tools/gguf_dump.rs` prints the same text from
`lex-rt`'s `Gguf`. `tests/gguf.sh` compares them on every fixture:

```
gguf v3 tensors=6 kv=31 alignment=32
kv f32.third float 0x3fd5555560000000
kv str.escapes str "q\"uote \\ back\x09tab\x0a\x01 \xc3\xb1 end"
kv arr.strs array n=5 [str "a", str "bb", str "ccc", str "", ...]
tensor blk.0.ffn.weight type=Q8_0 dims=[64] bytes=68 sum=40d93799
```

* Keys and names are sorted byte-wise, because `lex-rt` holds them in a
  hash map and has no order to compare.
* A float is its binary64 bits. An f32 is widened **in integers** (the
  language has no f32 and the dump must not depend on a rounding), with
  subnormals normalised and a NaN given its quiet bit, as the hardware's
  conversion does. `lex-rt` stores both f32 and f64 as `f64`, so the dump
  cannot tell them apart and does not try.
* An array is its length and its first four elements.
* `--sum` is the 32-bit FNV-1a of each tensor's bytes. A wrong data offset
  or block size changes it, which is what makes it a test of the
  *directory*, not only of the metadata.

The goldens in `golden/gguf/` are `lex-rt`'s output, never this program's
(`scripts/regen-gguf-golden.sh <lex-gpu checkout>`, which copies the
example into the checkout for the build and removes it).

## 5. Measured

* Three fixtures (`tests/gguf/*.gguf`, made by `make_fixtures.py`) cover
  every scalar type with its extremes (`u64::MAX` as −1, `i64::MIN`, f32
  subnormals, ±0, ±inf, a quiet NaN, the largest f32), booleans, strings
  with quotes, backslashes, controls and non-ASCII, empty and nested
  arrays, every tensor type `lex-rt` knows the layout of and one it does
  not, versions 2 and 3, and alignments 32 (explicit and default) and 64.
  **All three dump byte-identically with `lex-rt`'s** (`lex-gpu`
  `851497d`).
* 17 hostile fixtures are each refused with the rule their name starts
  with and nothing written.
* 2,696 hostile files: no trap, no hang.
* **Five real models** from an Ollama store (`scripts/gguf-real.sh`):
  llama3.2:1b (147 tensors, 30 metadata keys, a 128k-entry vocabulary),
  qwen3:8b, qwen3.5:4b, qwen3.5:9b and ministral-3:3b (up to 458 tensors
  and 51 keys). The dump is **byte-identical with `lex-rt`'s on all five**,
  and takes about 10 ms for a 1.2 GB file (it reads the first 32 MiB).
  `--sum` was not run on them: it needs the tensor bytes, which are past
  that prefix.
* Not covered: a file whose header is larger than 32 MiB (none seen; it is
  refused as `gguf-truncated`), and any GGUF not from these five.

## 6. What is left of the slice

The four stages are built. Not ported, on purpose: `verify_draft` and
`verify_proposal`, the accept/reject rules of speculative decoding, which
belong with a decode loop that drafts (they are written over `nucleus` and
`draw`, which are here). Not in this slice: the tensors' *values*, below.

Loading the tensors' *values* (dequantising Q8_0, Q4_K and Q6_K to what
the kernels take) belongs to the model adapters of slice 12 (issue #10),
which need the tensor directory this stage builds.

## 7. The safetensors reader (stage 2)

`src/safetensors.cho`. A file is an 8-byte little-endian length N, N bytes
of JSON, then the tensor bytes: for each tensor a dtype, a shape and a
`data_offsets` pair, and an optional `__metadata__` object of strings. Both
Qwen3.8 27B layouts on this machine have it: three 5 GB shards from
Hugging Face (`mlx-community/Qwen3.8-27B-4bit`, 2,180 tensors in all), and
Ollama's one-blob-per-tensor store (`lex-rt/src/qwen.rs`).

**The oracle is the `safetensors` library**, whose Rust reader validates a
file as the format defines it, not `lex-rt`: `qwen.rs` takes five dtypes
and checks no range. The format's checks are made here too: the length
fits the file, the header is JSON starting with `{`, every dtype is one of
the 15 of library version 0.5.3, a shape is non-negative integers, the byte range
of a tensor is exactly its element count times the dtype's size, and the
ranges, taken in order, **tile the data section**: no hole, no overlap, no
byte left after the last (`st-hole`, `st-overlap`, `st-data-short`,
`st-data-long`).

The JSON is `std.json`'s tape parser, strict (RFC 8259), into a tape in
`m`; names and metadata are decoded (escapes, surrogate pairs) into the
text pool. Nothing else is copied.

**The file's size, and reading part of a file.** `src/fileio.cho` opens
the file (`open_read`), asks its size (`file_size`) and reads the first
32 MiB with `file_pread`, which takes an offset and leaves no cursor. So a
15 GB shard costs what a small file does, its size is exact, and the checks
that compare the tensors with the file's end are always made. (An earlier
version of this stage read with `fs_read` and needed `size=<bytes>` for
files over 32 MiB, on the belief that cancho had no `file_size` and no
positioned read: `cancho/docs/large-files.md` says so, and it is stale;
both verbs are in the pinned compiler, measured against Python on a 988 MB
file. The tensor *bytes* can now be read by offset too; this stage does
not do it yet.)

Where it differs from the library (each has a rule tag and a fixture):

| Rule | This reader | The library (0.5.3) |
|---|---|---|
| `st-header-size` | refuses a header over 1 MiB (the tape is three words a byte) | up to 100,000,000 |
| `st-duplicate` | refuses a tensor name twice | the later replaces the earlier |

Fields in an entry that the format does not define are ignored, as the
library does (`extra-field.safetensors`).

Like the GGUF reader it has no input that traps: the header length is
checked before the header is read, and the tape is sized by
`json.tape_len`. `tests/safetensors/fuzz.py` runs every prefix of a file
and 1,000 mutated copies of its header (1,541 files): each answers a dump
or `error[st-…]`, none traps or hangs.

## 8. The dump, and how it is held to the oracle

```
safetensors header=312 tensors=4 data=224
meta format "mlx"
tensor layer.scales F16 shape=[8,1] range=[128,144]
```

`cancho-gpu safetensors <file>` and
`tools/safetensors_dump.py` print it; names and metadata are sorted
byte-wise. The shapes and dtypes come from the library, and the byte
ranges, which it does not expose, from Python's `json` over the raw header.
`tests/safetensors.sh` (in the gate) compares them on the three fixtures
(`golden/safetensors/`, recorded from the library, version in `ORACLE`),
and each of 21 hostile fixtures is refused with the rule its name starts
with.

`tests/safetensors/differential.py` (not in the gate: it needs the library
and torch) runs the mutated files through both and compares verdicts and
dumps: on 941 files (every prefix and 400 mutations) there was no file one
reader accepted and the other refused, and the 10 both accepted dumped
identically. Mutations rarely leave a valid file, so this is evidence for
the refusals more than for the dump.

### Measured on real files

* **Five real files, byte-identical with the library**, with the size from
  `file_size`: `Qwen2.5-0.5B-Instruct` (290 tensors) and `Qwen2.5-1.5B-Instruct`
  (338), and the three shards of `mlx-community/Qwen3.8-27B-4bit` (847, 720
  and 613 tensors; headers of 104,654, 94,306 and 80,125 bytes). Each takes
  under 10 ms, though the files are 1 to 5 GB: only the first 32 MiB is read.
  (Measured twice: first with `size=` from `stat`, then with the size from
  `file_size`; the dumps are the same.)
* **Ollama's `qwen3.8:27b-mlx`, every blob** (1,207 named layers, 18.2 GB):
  the 1,199 tensor blobs are **byte-identical with the library**, and the 8
  JSON files of the manifest (`config.json`, `tokenizer.json`, ...) are
  refused by both, as they are not safetensors. This is the format
  `lex-rt/src/qwen.rs` reads (NVFP4 codes as `U32`, scales as `U8`, a
  global scale as `F32`).
* Not measured here: reading a tensor's bytes, and any model run (the runners read the tensors and run models since: `docs/inference.md`, `docs/qwen35.md`).

## 9. The BPE tokenizer (stage 3)

`src/bpe.cho`, `src/unicode.cho`, `src/jstr.cho`; the command is
`cancho-gpu tokenize <tokenizer.json | model.gguf> <corpus>`. It began as a port of
lex-rt's `tokenizer.rs` and was written to match it, narrowness included; **comparing it
with Hugging Face `tokenizers` (issue #51, `docs/native.md` N2f) showed that the narrowness
was wrong, and it was fixed.** The oracle is now that library, and the two agree on the real
Qwen2.5 and Qwen3.8 tokenizers (see Measured). What the splitter is:

* the split before merging is the file's own `pre_tokenizer`: a `Split` that isolates its
  matches, with one of **two regexes** (Qwen3's `[\p{L}\p{M}]` letters, and Qwen2's `\p{L}`;
  `src/bpe.cho` `pattern_of`), then a `ByteLevel` that does not apply a regex of its own. A file
  with a different pre-tokenizer is refused (`tok-pre-tokenizer`) instead of being split wrongly;
  a file with none gets Qwen3's (the toy fixtures'). The regex is emulated exactly, alternative by
  alternative, including the backtracking of `\s*[\r\n]+` (it ends at the last newline of a
  whitespace run) and `\s+(?!\S)` (it leaves the run's last character); a stretch no alternative
  matches is one piece;
* the classes are the Unicode general categories `\p{L}`, `\p{M}`, `\p{N}` and the White_Space
  property, from Python's `unicodedata` (Unicode 16.0, `tools/unicode_tables.py`);
* NFC is complete: canonical decomposition (singletons such as U+2126 and U+212B included, Hangul by
  arithmetic), ordering and composition;
* the added tokens are looked for **in the text as it is**, and each stretch between them is
  normalised and split; so `<|im_start|>` followed by U+0338 is still the token. An added token
  with `normalized`, `lstrip`, `rstrip` or `single_word` set is refused (`tok-added`): none of the
  real ones has them;
* a GGUF is accepted only with `tokenizer.ggml.model = gpt2` and
  `tokenizer.ggml.pre = qwen35`, or `qwen2` (`tok-gguf-model`, `tok-gguf-pre`). Under `qwen2` the pattern is Qwen2's
  and the text is split as it is, with no NFC (`docs/kolibri.md` section 12: Kolibri 1.1's file). A GGUF whose model is
  `llama` (SentencePiece, a score a token) is not this tokenizer's: it is `src/spm.cho`'s, llama.cpp's SentencePiece
  tokenizer written again, with its own refusals (`docs/eurollm.md` section 3, EuroLLM's file).

Not implemented, and not seen to matter: the `(?i:` group's Unicode case folding (`'ſ` is not a
contraction here), and any pre-tokenizer but the two.

**How it is built.** A token's text is `(start, length)` in the text pool: in
place in the file where it is plain (a GGUF string, a JSON string with no
escape), decoded once where it is not (`jstr.cho`). The vocabulary and the
merge ranks are open-addressing hash tables in `m` over those positions, so
248,000 tokens and 247,000 merges cost about four million words and no copies.
A merge is looked up by its two halves' bytes; the pieces of a word are
contiguous ranges of one scratch string, so joining two is adding two lengths.
The `std.json` tape is sized by a count of the bytes that start a node
(`jstr.node_bound`), not by `tape_len`'s node-per-byte bound, which for the 20 MB
Qwen3.8 file was sixty million words of `m`.

**Decoding ids** (`cancho-gpu detokenize <tokenizer> <ids>`, for cancho-rl's sampler, `docs/decode.md`): the ids file has one record a line (ids in decimal, spaces between; an empty line is an empty record) and the output one `dec "..."` line each, `bpe.decode`'s text in the quoting above; an id outside the vocabulary or a non-number is refused (`tok-id`). `python3 tests/detokenize_hf.py` (in the gate) holds it to `Tokenizer.decode` with the special tokens kept over 400 random id sequences (tokens that end inside a character, added tokens, bytes below 32), 60 real texts and the empty record: 0 of 461 differ.

**The Unicode tables** (`src/unicode_data.cho`) are generated by `scripts/regen-unicode-data.sh` from
`tools/unicode_tables.py` and Python's `unicodedata` (the version is in the file's header, 16.0.0 when this was
written): the letter, mark, numeric and White_Space ranges, the combining classes, and the canonical decomposition and
composition tables. They replaced tables of Rust's `is_alphabetic`/`is_numeric` and an NFC table without decompositions
(the causes of issue #51). They are `static` items built at compile time from hex strings.

**Differences from lex-rt** (the Rust tokenizer this began as), each with a tag and a fixture where it refuses:

| | This reader | lex-rt |
|---|---|---|
| JSON | `std.json`, strict (RFC 8259): a trailing comma or `NaN` is `tok-json` | lenient |
| an added token with empty content | `tok-added` | loops forever in `encode` |
| a vocab id that is not an integer in 0..2^24 | `tok-vocab` | `5.0` is accepted, a huge id allocates |
| text that is not UTF-8 | `tok-utf8` | cannot be given one (`&str`) |
| a GGUF token that is not UTF-8 | its bytes, kept | replaced by U+FFFD when read |
| a `pre_tokenizer` that is not one of the two Qwen regexes | `tok-pre-tokenizer` | ignored |
| an added token with `normalized`, `lstrip`, `rstrip` or `single_word` | `tok-added` | ignored |
| an id with no token (a hole in the vocabulary) | dropped silently | dropped, with a line on stderr |

**Measured, against Hugging Face `tokenizers` (issue #51, `docs/native.md` N2f).**

* **Before the fix** (`cancho-gpu` held to the Rust): on the real Qwen2.5-0.5B and Qwen3.8-27B tokenizers it differed in 3 of the 37
  hand-written records and in 234 and 211 of the 500 random ones (first differing character by category, Qwen3.8: Lu 107, Zs 73,
  Mn 27, Cc 2, Mc 1, Ll 1).
* **After:** `python3 tests/tokenizer_hf.py` (in the gate): 0 of 37, 0 of 500 and 0 of 1,000 (a second random corpus, seed 424242, not
  tuned against) differ, on both tokenizers. A further 3,000 random records and 800 real prose and code records (2.17 million
  characters; this repository's and its neighbours' sources and documents), also on both: 0 differ. The toy fixtures, now complete
  `tokenizer.json` files the library can read: 0 of 537 records differ, for each of the three variants, and their goldens are the
  library's output. The GGUF fixture agrees with the library's output on the equivalent JSON toy except for the ids given to
  added tokens (which a GGUF numbers after the vocabulary).
* **Speed unchanged** (Qwen3.8, one run each): 800 prose records 0.50 s (0.71 s before), 3,000 random records 0.18 s (0.17 s before).
* Four causes were found and fixed (the count of records each explained is in the issue): NFC had no decomposition; `\s*[\r\n]+` did not
  end at the last newline of a whitespace run; `\p{L}`, `\p{M}`, `\p{N}` were not the general categories; and added tokens were looked for
  after NFC (so `<|im_start|>` + U+0338 composed `>` into U+226F first). A fifth was found by the 500th record and not before:
  the pre-tokenizer was not read from the file.

**Measured against the Rust tokenizer it began as (history).**

* Four tokenizers made by `tests/tokenizer/make_fixtures.py` (a toy BPE trained
  on the corpus: merges as pairs, as strings with `ignore_merges`, every key
  `\uXXXX`-escaped, and a GGUF with control, user-defined and unused tokens) give
  **exactly lex-rt's ids and decoded text** over a hand-written corpus (37
  records: contractions, every kind of space, composed and decomposed accents,
  Hangul jamo, CJK, Arabic, Devanagari, Thai, emoji and ZWJ sequences, the added
  tokens and their prefixes, control bytes, very long words) and over 500 random
  records (47,757 tokens) built from the places the split and NFC care about.
* **Four real tokenizers, identical with lex-rt's (the Rust oracle, now retired, whose deviations the fix of issue #51 removed) over 3,811 records (about
  830,000 to 875,000 tokens each)**: `Qwen2.5-0.5B-Instruct`'s `tokenizer.json`
  (151,665 ids), `Qwen3.8-27B-4bit`'s (248,077 ids, 20 MB, merges as pairs),
  Ollama's own `tokenizer.json` for `qwen3.8:27b-mlx` (a different 12.8 MB
  serialisation, same ids), and the GGUFs of `qwen3.5:4b` and `:9b` (248,320
  ids). The corpus (`scripts/tokenizer-real.sh`) is prose and source from the
  neighbouring repositories cut into records, a record of very long text, and
  3,000 random records. The GGUFs of `llama3.2:1b`, `qwen3:8b` and
  `ministral-3:3b` are refused by both, for the `pre` they carry.
* 750 hostile files (mutated tokenizers, GGUFs and corpora): no trap, no hang;
  12 hostile fixtures refused with their rule, and text that is not UTF-8.
* **Speed, one run each**: loading the 20 MB Qwen3.8 `tokenizer.json` and
  tokenizing the 3,811 records takes 0.64 s and 565 MB resident; lex-rt's
  *release* build takes 51.8 s for the same (nearly all of it loading the
  JSON). That is one machine and one run, and a statement about this oracle's
  loader, not about Rust.
* Not covered: a tokenizer whose `pre_tokenizer` is not one of the two (refused now, `tok-pre-tokenizer`), a
  `tokenizer.json` in a format other than `BPE`, and invalid UTF-8 inside a
  GGUF token.

## 10. The sampler (stage 4)

`src/sampler.cho`; the command is `cancho-gpu sample <logits.f32> <vocab>
<temperature> <top_p> <top_k> <seed>`, which reads rows of little-endian f32
logits and prints, for each, the nucleus and the draw, the sampler's stream
running across the rows as it does in generation. The oracle is
`lex-rt/src/sample.rs`: temperature, then top-k, then top-p, renormalised;
a xorshift64* stream seeded through splitmix64; temperature 0 or top-k 1 is
the argmax (the last of equal maxima, as `max_by` takes it).

**What the language made of it.** `int` multiplication traps on overflow
(measured: exit 132), so the generator's wrapping products are schoolbook over
16-bit limbs and its sums over 32-bit halves, with unsigned shifts by masking.
There is no f32, so each operation is done in binary64 and rounded once to f32
(`f32.cho`, which is exact for `+ - * /`). The logits stay as the bytes they
arrived in, read where they lie: only the `k` that survive top-k are touched
again. `f32::total_cmp` is an integer key on the bit pattern, so NaN, infinities
and signed zeros order as the oracle orders them. Above `k = 64` lex-rt selects
and sorts; here the row is merge-sorted and cut, which gives the same list
because the order (value descending, index ascending) is total.

**What cannot be bit-exact, and why.** lex-rt's `exp` is the platform's
`expf`. cancho computes the correctly rounded f32 of the exact value. Measured
with a Rust program over 60,000,000 inputs in [-40, 0], macOS's `expf` differs
from that in **372,569 (0.62%)**, by one unit in the last place. So the picks and
the nuclei's ids are the same, and the probabilities agree to a few units in
the last place rather than to the bit. The goldens are the oracle's on this
platform (`golden/sampler/PLATFORM`); another platform's `expf` would differ
from them in the same few places, and this program would not change.
`tests/sampler/compare.py` requires the picks and ids to be equal and the
probabilities to be within 8 ulps.

**Differences.** A seed is below 2^63 (the oracle's `u64` has one more bit); a
NaN probability prints as `nan`, because its bits are not portable; `top_k` 0
is 1, as the oracle's `max(1)` has it.

**Measured.**

* 75 cases (`tests/sampler/cases.txt`) over ordinary, flat, tied, peaked and
  "special" rows (infinities, NaN, signed zeros, subnormals, the largest f32,
  all `-inf`), temperatures from 0 to 5, `top_p` from 0 to 1, `top_k` from 0
  to 100,000 across the 64 boundary, six seeds, vocabularies of 1, 2, 40 to
  5,000: **2,269 rows, every pick and every nucleus id identical with
  lex-rt's; of 191,630 probabilities 190,372 (99.3%) are bit-identical and the
  worst differs by 3 ulps.**
* Three runs of 20,000 rows each (vocabulary 50; not in the gate): the same,
  with the worst difference 5 ulps (60,000 rows, 1.34 million probabilities,
  98.8 to 99.4% bit-identical).
* Not measured here: a real model's logits (the decode loops are in `docs/inference.md` and `docs/qwen35.md`); the
  speculative rules; a seed of 2^63 or more.

## 11. A path the file verbs stop the program on

**Found** while building `scripts/kolibri` (`kolibri.md` sections 15 and 16): `kolibri_gpu ends dir/../file.gguf` and
`cancho-gpu gguf dir/../file.gguf` ended with an illegal instruction, status 132, nothing on standard error. A crash on an
input is what `CLAUDE.md` rules out, and a script that builds a path from `$(dirname "$0")/..` meets it at once.

**The cause is the language's, by design.** A cancho `Fs` traps on a path outside its bound, and a path is outside when it
has two dots in a row anywhere in it (so `a..b` as well as `a/../b`) or is 4,096 bytes or more (cancho's
`docs/processes.md` section 4.13, which has the whole rule). For a program that wants to refuse and go on, edition 9 has
`fs_covers(fs, path)`: `true` exactly when the file verbs would take the path. It is emitted from the same check the trap
uses, so the two cannot drift.

**Measured before the change** (this repository at `941bd9b`, macOS arm64; `tests/paths.sh` of this section run on that
commit's programs): of its 35 paths with `..` or of 5,000 bytes, **34 ended with status 132**, in `cancho-gpu` (every
command that reads a file, and `emit`'s output directory), `cancho-gpu-session`, `cancho-gpu-device`,
`cancho-gpu-metal-device`, `cancho-gpu-metal-session`, `kolibri_gpu` and `qsw`. The one that did not is a session file's
`resident` path, which `session.cho` checks, as it does a `save` path, with its own copy of the rule (`unsafe_path`: a
rule tag `session`). `build/media` did the same on a `--root` with `..` in it. Already safe: `studio/` and the speech
and recognition programs, which ask `files.path_ok` (`studio/files.cho`, itself `fs_covers`) of every path.

**What was chosen.** `fileio.covers(fs, path)` is `fs_covers` (`src/fileio.cho`, now edition 9, the edition that has it),
and every open, whole-file read and whole-file write of a path a caller gave asks it first. On `false` the call fails the
way it does for a file that is not there, so each program's refusal is the one it already had, with its rule tag:
`error[io]: cannot read <path>` for most. The sources of `tools/qsw` and `tests/wan_enc/st.cho` are edition 9 and ask
`fs_covers` themselves.

| Where | What is asked first |
|---|---|
| `fileio.prefix`, `fileio.read_at` | every header, tensor and table read through them: GGUF, safetensors, tokenizer, logits, the session's residents and tables, the weights of the engines |
| `src/main.cho`, `src/runcmd.cho` | the kernel file of `emit`, `check` and `run`; the files `emit` writes |
| `src/session.cho` | the kernel file a `program` line names |
| `session/main.cho`, `device/main.cho`, `device/metal-main.cho`, `device/metal-session-main.cho` | the file on the command line |
| `tests/kolibri_gpu.cho` | every file it writes |
| `tools/qsw` | the files it reads, the files it writes, and its two "is this file there" questions |
| `tests/wan_enc/st.cho` | the safetensors file and the raw files it reads |
| `media/media.cho`, `media/pathx.cho` | `--root`, under which `scripts/` and `build/` are opened; the directory `make_all` makes |

**Chosen over:**

| Alternative | Why not |
|---|---|
| The rule written in each program (as `session.cho`'s `unsafe_path` is) | a copy of a rule the compiler owns: it is right until the rule changes. `unsafe_path` is left as it is: its lines refuse before any file is opened and name the line of the session file |
| Normalising the path (`a/../b` to `b`) | not the same file when `a` is a symbolic link, and `a..b` is a name with nothing to normalise |
| A refusal of its own, saying why | 49 messages in these sources say "cannot read" or "cannot write"; the reason would be a second argument to each. Not done: see the last paragraph |

**How it is held.** `tests/paths.sh`, in the gate, no model and no GPU: each program is run with a path that has `..` in
it at each place a path is taken, and one with 5,000 bytes of path; it must end with a status under 128 and a first line
of standard error that carries the rule tag: 35 such cases (34 since `kolibri_gpu ids` was removed with the file it read, `docs/kolibri.md` section 17.6; 36 with the two files the server of its section 18 is started with). Six fixtures that must succeed sit beside them, so a case is
refused for its path and for nothing before it. The Metal programs are tried where they are built and passed over where
they are not. `build/media` has its two cases in `tests/media_stage.sh`, which has the tree it needs: a `--root` with
`..`, and an output directory named `a..b` (the Python this program replaced makes that directory; this one cannot open
it, and says `cannot create the output directory`).

**Mutants, by hand: 19 of the 21 questions taken out in turn, 18 killed** (17 by `tests/paths.sh`, each by a status 132; `media`'s two by
`tests/media_stage.sh`). The survivor is `data.save` in `tools/qsw`: `qsw write` writes its kernel files to the output
directory before it, so that question is never the first to meet the path; `qsw decode`, where it could be, needs a
model of Qwen2.5-1.5B's shape.

**Not done.**

* The refusal does not say why. `cannot read /a/../f` is printed for a file that is there; the reader has to know the rule.
* A path **built** by a program from a clean one (a directory and a name) is covered where it goes through the places
  above; nothing checks a path once at the edge of each program.
* `tests/wan_enc/st.cho`'s two questions are in no gate test: the programs that use it are not built by the gate.
