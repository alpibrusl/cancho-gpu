#!/bin/sh
# The gate: everything that must pass before a change is called done.
#
#     CANCHO=<path to the pinned cancho> scripts/gate.sh
#
# Canonical formatting, the file budget, the build, the unit tests, the
# goldens (regression records of this compiler: scripts/record-golden.sh), the
# refusal fixtures, the kernels against float64 references (tests/kernels.py), the diffusion attention kernels and their mutants (tests/dit_attention.py, docs/diffusion.md D1) and the matrix-unit ones (tests/dit_attention_mma.py, D8), the VAE decoder's pieces and their mutants (tests/vae_pieces.py, D4b), the vision tower's (tests/vit_pieces.py, D9b),
# the cloud scripts' guard rails against a stub gcloud (tests/gcp.sh, docs/cloud.md), the device path against a mock driver, the Metal session's launches marked to overlap against the mock (tests/overlap.sh, docs/qwen4.md section 16, P3), the Metal shim's advice of ranges about to be read (tests/advise.sh, section 21; macOS only), several ranges of a file read under one open (tests/ranges.sh, section 30), and against an emulating one that runs the emitted CUDA on the CPU (docs/device.md 5, 5b) and the emitted HIP at 64 lanes (tests/hip-emu.sh, docs/amd.md 7), the scripts for the first AMD run against stub commands (tests/amd-cloud.sh, docs/amd.md 10), the sessions
# (tests/session.py), the weight-space harness and its gradient arm (tests/weightspace.py, docs/weight-space.md), W1's weight diff and verdict rule (tests/w1.py), the Hugging Face reference goldens for Qwen3.5-0.8B (tests/hf08.py, golden/hf08/) and the readers against their recorded oracles
# (docs/runtime.md; external tools, docs/native.md N2f) the Qwen3.5-0.8B weight loader on a toy checkpoint (tests/qwen08_load.sh) and its engine's build and refusals against the mock driver (tests/qwen08_engine.sh, docs/weight-space.md 14), the W1 generator's front door (tests/w1_driver.sh) and the cancho behaviour backend against a fake engine (tests/w1_cancho.py, T9), and W4's pure parts: KL/perplexity, the null-space projection, the repetition measures, the corpus rules and the gates, on toy data (tests/w4.py, docs/weight-space-w4.md; skipped without numpy) and its checkpoint writer on a toy checkpoint (tests/w4_ckpt.py, docs/weight-space-w4.md 13; skipped without numpy), E2c's pure parts (tests/w4_e2c.py, docs/weight-space-w4.md 14; skipped without numpy) and T12's (tests/w1_t12.py, docs/weight-space.md 14.15), the edit search on planted cases (tests/w4_search.py, docs/weight-space-w4-search.md; skipped without numpy), the edit screen and the patch evidence verifier on toy data (tests/w4_screen.py, docs/weight-space-w4.md 15; skipped without numpy) and the loader's `--require-evidence` (tests/qwen08_load.sh), and the gradient search's pure parts and its capture on a toy model (tests/w4_grad.py, docs/weight-space-w4-r4.md; skipped without numpy, its torch part without torch) and the R4b scale selection's pure parts (tests/w4_scale.py, docs/weight-space-w4-r4.md 9; skipped without numpy).
# The optimiser's clip, decay groups, schedule and accumulation against torch, and its mutants (tests/optim.py, docs/optimizer.md; skipped without numpy and torch). The same optimiser on the CNN, ResNet and Qwen LoRA sessions (tests/optim_sessions.py).
# The edit patch (tests/w1_patch.py, docs/weight-space.md 14.13) is held beside them.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CANCHO=${CANCHO:-cancho}
cd "$ROOT"
"$CANCHO" fmt --check src tests device tools media front qwen4
tests/files.sh
"$CANCHO" build
"$CANCHO" test
tests/golden.sh
tests/reject.sh
tests/run.sh
tests/q4.sh
tests/q2k.sh
CANCHO="$CANCHO" tests/device.sh
CANCHO="$CANCHO" tests/device-io.sh
CANCHO="$CANCHO" tests/overlap.sh
CANCHO="$CANCHO" tests/advise.sh
CANCHO="$CANCHO" tests/ranges.sh
tests/gcp.sh
python3 tests/cuda_static.py
scripts/build-emu.sh
python3 tests/cuda_emu_selftest.py
CANCHO="$CANCHO" tests/cuda-emu.sh
CANCHO="$CANCHO" tests/hip-emu.sh
tests/given_emu.sh
CANCHO="$CANCHO" tests/amd-cloud.sh
tests/gguf.sh
tests/safetensors.sh
CANCHO="$CANCHO" tests/wan_enc.sh
CANCHO="$CANCHO" tests/qwen3_asr_audio.sh
CANCHO="$CANCHO" tests/qwen3_asr_text.sh
CANCHO="$CANCHO" tests/qwen3_asr_step.sh
CANCHO="$CANCHO" tests/kolibri_host.sh
CANCHO="$CANCHO" tests/qwen4_host.sh
CANCHO="$CANCHO" tests/nemochonk_host.sh
CANCHO="$CANCHO" tests/kolibri_cmd.sh
CANCHO="$CANCHO" tests/kolibri_serve.sh
CANCHO="$CANCHO" tests/paths.sh
CANCHO="$CANCHO" tests/qwen3_asr_front.sh
CANCHO="$CANCHO" tests/qwen3_tts_decoder.sh
CANCHO="$CANCHO" tests/qwen3_tts_lm.sh
CANCHO="$CANCHO" tests/qwen3_tts_step.sh
CANCHO="$CANCHO" tests/qwen3_tts_front.sh
tests/tokenizer.sh
tests/spm.sh
tests/llama_rope.sh
python3 tests/tokenizer_hf.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/detokenize_hf.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/chat_w1.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/oracles.py
python3 tests/m8.py
python3 tests/m8_loops.py
tests/sampler.sh
python3 tests/sampler_penalty.py "${CANCHO_GPU:-build/cancho-gpu}"
CANCHO="$CANCHO" tests/qwen08_load.sh
CANCHO="$CANCHO" tests/qwen08_engine.sh
CANCHO="$CANCHO" tests/w1_driver.sh
tests/chat.sh
python3 tests/kernels.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_attention.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_attention.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
python3 tests/dit_block.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_block.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
python3 tests/dit_attention_mma.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_attention_mma.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
python3 tests/vae_pieces.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/vae_pieces.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
python3 tests/vit_pieces.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/vit_pieces.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
python3 tests/dit_cat.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_cat.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
CANCHO="$CANCHO" sh tests/media_diff.sh
CANCHO="$CANCHO" sh tests/media_stage.sh
CANCHO="$CANCHO" sh tests/media_video.sh
CANCHO="$CANCHO" sh tests/media_transcribe.sh
CANCHO="$CANCHO" sh tests/media_speak.sh
CANCHO="$CANCHO" sh tests/png_diff.sh
python3 tests/dit_attention_seg.py "${CANCHO_GPU:-build/cancho-gpu}"
python3 tests/dit_attention_seg.py "${CANCHO_GPU:-build/cancho-gpu}" --mutants
CANCHO="$CANCHO" scripts/build-session.sh
python3 tests/session.py build/cancho-gpu-session
tests/pick.sh build/cancho-gpu-session
tests/seek.sh build/cancho-gpu-session
tests/roll.sh build/cancho-gpu-session
tests/choose.sh build/cancho-gpu-session
tests/phase.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/given.sh build/cancho-gpu-session
tests/names.sh build/cancho-gpu-session
tests/qwen4_dense.sh
tests/qwen4_group.sh
tests/qwen4_rec.sh build/cancho-gpu-session
tests/qwen4_pxs.sh build/cancho-gpu-session
tests/moe.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/qwen4_mlp.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/nemochonk_mlp.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/qwen4_attn.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/qwen4_step.sh build/cancho-gpu-session
CANCHO="$CANCHO" tests/qwen4_serve.sh
CANCHO="$CANCHO" tests/qwen4_draw.sh
tests/kstep.sh build/cancho-gpu-session
tests/llama_step.sh build/cancho-gpu-session
sh tests/model.sh build/cancho-gpu-session
python3 tests/samp_dev.py build/cancho-gpu-session
python3 tests/carry_dev.py build/cancho-gpu-session
python3 tests/train.py build/cancho-gpu-session
python3 tests/optim.py build/cancho-gpu-session
python3 tests/optim.py build/cancho-gpu-session --mutants
python3 tests/optim_sessions.py build/cancho-gpu-session
python3 tests/optim_sessions.py build/cancho-gpu-session --mutants
python3 tests/cnn.py build/cancho-gpu-session
python3 tests/probes.py build/cancho-gpu build/cancho-gpu-session
python3 tests/weightspace.py build/cancho-gpu-session
python3 tests/w1.py
python3 tests/w1_patch.py
python3 tests/w1_cancho.py
python3 tests/w4.py
python3 tests/w4_ckpt.py
python3 tests/w4_e2c.py
python3 tests/w1_t12.py
python3 tests/w4_search.py
python3 tests/w4_grad.py
python3 tests/w4_scale.py
python3 tests/w4_screen.py
python3 tests/hf08.py
python3 tests/resnet.py build/cancho-gpu-session
if python3 -c 'import numpy' 2>/dev/null; then
  python3 examples/qwen/quant.py validate
else
  echo "skip quant.py validate: numpy is not installed"
fi
python3 tests/gdn.py
python3 tests/qwen.py build/cancho-gpu-session
python3 tests/qwen_quant.py build/cancho-gpu-session
CANCHO="$CANCHO" scripts/build-qsw.sh
python3 tests/qsw.py build/qsw
CANCHO="$CANCHO" tests/authority.sh
# cancho-gpu-front against fake runners (docs/one-server.md 7; tests/front.sh says what it needs)
CANCHO="$CANCHO" tests/front.sh
# the Qwen runner takes the GPU lock, against a stub server (docs/one-server-media.md section 7, slice 0)
tests/runner_lock.sh
echo "gate: ok"
