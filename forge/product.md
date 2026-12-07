# cancho-gpu: what Forge is told of this product

Status: draft. Started by `forge product init` (cancho-forge `docs/product-folder.md` section 6). Nothing here is
confirmed by the board, and Forge acts on no product whose status is draft.

## What it is for

- Runs language models on the Apple Silicon Metal GPU from kernels written in the `.chx` language, with the sampler and tokenizer in the same program (from #287, #333, `README.md`)
- Serves local models on an OpenAI-compatible chat endpoint and on Ollama's `/api/generate`, so agent tools can use them in place of a hosted model (from #300, #313)
- Compiles typed tile kernels to CUDA and Metal and reports, in a checked authority file, what the compiler may do (from `authority`, `README.md`)
- Trains and fine-tunes small models on the same Metal sessions, held to torch [README only, for the board] (from `README.md`) — README only; the README is 28 code commits behind

## Whom it serves first

- Agents, through cancho-code's agent loop, which reaches Kolibri's server and reads tool calls out of its answers (from #300, #305)
- People on a Mac who want several local models behind one endpoint, through cancho-gpu-front with one runner per model (from #314, #333)
- cancho-rl, which samples with the on-device batched decode [README only, for the board] (from `README.md`) — README only; the README is 28 code commits behind

## What it will not do

- The compiler holds no network and no foreign code; only the device program calls foreign code, and it says so (from `authority`, `README.md`)
- The front listens on 127.0.0.1 only and never on another address (from #317, `authority`)
- Session programs write files only on save and on checkpoint, a write the owner approved (from `authority`)
- A bad path or a hostile byte is refused with a tag, never allowed to crash the program (from #298, `README.md`)

## Intents, in order (draft)

1. Serve Qwen4-35B-A3B from the server with the 32,768-position context its Metal steps reached (from #334, #335, #326)
2. Match Ollama on the 27B with a batched forward and MTP speculative decoding, the benchmark gap that remains (from #26, #301)
3. Let the server take concurrent requests and batch them, since it still serves one request at a time (from #7, #313)
4. Cut the small launches in the Metal NVFP4 matvec, which the Qwen4 barrier work only partly reduced (from #24, #331)
5. Add text-to-image from a free prompt to the media CLI, the one generation path still open (from #169)

## Facts

Derived by the program from the repository's own files; each says where it came from.

- README.md: last changed at `4ddbf7e` (2026-12-05); 28 commits after it touch code, outside `docs/` and `*.md`, merges not counted
  (from the operator's `git log`, cancho-forge `spike/product-init/run.sh`). A drafted line only the README says is marked so.
- The effects of each program (`cancho authority`) were handed to the question; a line naming `authority` comes from
  that report, which the pull request that started this folder quotes.
- Compiler pin: `a49ea779d01207bfe83337ee79f4f003319c5f06` (from `cancho.toml`).
- What CI runs, from `.github/workflows/ci.yml`:
    - `` echo "rev=$(sed -n 's/^cancho = "\([0-9a-f]*\)".*/\1/p' cancho.toml)" >> "$GITHUB_OUTPUT" ``
    - `` cd cancho ``
    - `` cargo build --release -p cancho ``
    - `` mkdir -p ~/cancho-bin ``
    - `` cp target/release/cancho ~/cancho-bin/ ``
    - `` sudo apt-get install -y python3-jinja2 ``
    - `` python3 -m venv ~/media-oracle ``
    - `` ~/media-oracle/bin/pip install -q pillow numpy ``
    - `` echo "web=$(sed -n 's/^CANCHO_WEB_REV=//p' front/deps/revs)" >> "$GITHUB_OUTPUT" ``
    - `` echo "schema=$(sed -n 's/^CANCHO_SCHEMA_REV=//p' front/deps/revs)" >> "$GITHUB_OUTPUT" ``
    - `` CANCHO=~/cancho-bin/cancho MEDIA_ORACLE_PY=~/media-oracle/bin/python ``
    - `` FRONT_REQUIRED=1 CANCHO_DIR=$PWD/deps/cancho WEB_DIR=$PWD/deps/cancho-web SCHEMA_DIR=$PWD/deps/cancho-schema ``
    - `` scripts/gate.sh ``
- Siblings ([`siblings.tsv`](siblings.tsv)), each line and the file that gave it (a sibling's file is named within
  that sibling's repository):
    - cancho needs from cancho.toml
    - cancho-quantum feeds from cancho-quantum: scripts/build_site.py
    - cancho-rl feeds from cancho-rl: scripts/chat_check.py
    - cancho-forge beside from rule 4 (Forge works beside every product)
