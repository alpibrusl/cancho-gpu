# cancho-gpu: what Forge is told of this product

Status: draft. Started by `forge product init` (cancho-forge `docs/product-folder.md` section 6). Nothing here is
confirmed by the board, and Forge acts on no product whose status is draft.

## What it is for

- It checks typed tile kernels written in the `.chx` language (every tile consumed exactly once, bounds, shapes, the threadgroup budget) and lowers them to CUDA C and Metal. (from `README.md`)
- It runs language models on a Metal GPU: Qwen2.5-0.5B agrees with Hugging Face transformers, and Qwen3.8-27B agrees with a reference implementation's golden log-probabilities. (from `README.md`)
- It trains and fine-tunes networks on a Metal GPU, including a GPT, a CIFAR-10 CNN and Qwen2.5 LoRA and full fine-tuning, each compared with torch or peft. (from `README.md`)
- It generates images and video on the GPU, including an edit of a photograph end to end. (from `README.md`)

## Whom it serves first

- cancho-rl, which samples with its batched decode and on-device sampler. (from `README.md`)
- cancho-robot, for whose vision a ResNet-18-class backbone is trained. (from `README.md`)
- cancho-code, whose job is the subject of the M8 fine-tuning experiment. (from `README.md`)

## What it will not do

- It never reaches the network: `cancho authority`, checked in CI, names no network and no foreign code for the compiler. (from `README.md`)
- It links nothing but libc. (from `README.md`)
- Only the device program calls foreign code, and it says so. (from `README.md`)
- Regenerating its goldens needs no reference runtime, only `python3` and this compiler. (from `README.md`)

## Intents, in order (draft)

1. Batch the 27B server and keep a prefix cache, since it serves one request at a time now. (from #7, `README.md`)
2. Bring 27B decoding toward Ollama's speed with a batched forward and speculative decoding, from 27.9 tokens a second against Ollama's 45.5. (from #26, `README.md`)
3. Build the online-softmax merge so attention runs past 1,024 positions in the decode runners. (from #6, `README.md`)
4. Add an index-valued load, `i32` and `rowargmax` to the language, so `head_ops.metal` can be retired. (from #34, `README.md`)
5. Run the AMD path on real hardware, since AMD's tools have never compiled or run it. (from #9, `README.md`)

## Facts

Derived by the program from the repository's own files; each says where it came from.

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
