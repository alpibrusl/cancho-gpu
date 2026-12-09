# The emitted CUDA under the real NVRTC, in the gate (design, 2026-12-10, written before the code)

> **Status: a design; nothing of it is built.** Claims are tagged **[measured]**, **[read]** or **[reckoned]**. A claim that turns out false is corrected in place.

What it is for: `docs/device.md` section 5b lists what the CPU emulator cannot catch, and the first two are *NVRTC accepting the source* and what `ptxas` makes of it. Both were checked once, by hand, on a rented L4 (`docs/cloud.md`, 2026-11-04): **246 of 246 goldens compiled, and one spilled: `batch_fp4_b=16_n=128_k=4096` at 255 registers and 1,172 B of spill stores [measured there]**. Nothing has checked either since, and the goldens are now 765 **[measured: `ls golden/*/*.cu`]**. A kernel can give the right numbers on the emulator, match its golden, and still be refused by NVRTC, spill, or have lost the tensor-core path it was written for. This design puts three checks on every golden in the gate, none of which needs a GPU.

(Prompted by a reading of `alesha-pro/llm.asm`, which checks its hand-written SM86 machine code statically: a scoreboard audit, a list of instructions each kernel family must contain, alignment **[read: `audit_sass.py`, `quant-lab/check_sass.py`]**. Its checks run on its authors' machine and not in its CI, and exist in four copies that already disagree. What is taken is the idea of holding the compiled code, not the code; what is not taken is a check outside the gate.)

## 1. The three checks

For each `golden/*/*.cu`:

1. **NVRTC accepts it**, for `compute_89` (the Ada target the goldens are written for). A refusal is a finding, with NVRTC's log.
2. **Its budget holds**, from `ptxas`'s own report: registers a thread, spill stores, spill loads, and the stack frame. The stack frame matters as much as the spills: an array the emitter indexes at run time lives in local memory and is not counted as a spill **[read: ptxas's `-v` output names the two apart]**.
3. **Its PTX has what it must, and nothing it must not.** Per family, from `tests/cuda-audit.txt` (section 3): instructions that must appear (`mma.sync` in a kernel written for the tensor cores) and that must not (`ld.local` and `st.local` anywhere, `.f64` arithmetic outside the families that ask for it). This is what catches the emitter quietly taking a slow path: the numbers still agree and the golden is re-recorded with the change, but `mma.sync` is gone.

What it does not do: run anything; check Metal (Metal reports no registers or spills, `docs/cloud.md`); check the SASS (that needs `nvdisasm`, a tool of NVIDIA's run as a program; PTX and ptxas's report are what NVRTC gives itself).

## 2. How, in cancho

**No Python and no tool run as a program.** The shim (`shim/canchogpu.c`) already loads NVRTC by `dlopen` (`CANCHOGPU_LIBNVRTC`), but only behind `cgpu_open`, which needs a CUDA driver and a device. It gains one entry that needs neither:

* **`cgpu_rtc(src, arch, out)`**: NVRTC alone (no `cuInit`), the program compiled for `arch` with `--ptxas-options=--verbose`; `out` gets the log, then the PTX. With `arch` a real one (`sm_89`), NVRTC runs ptxas itself and its report is in the log **[read: NVRTC's documentation lists `--ptxas-options`; to be measured in A1, with the version that prints it]**. Whether PTX is still given for a real `arch` is not known **[to be measured in A1]**; if not, the entry compiles twice, `compute_89` for the PTX and `sm_89` for the report.

**`cancho-gpu-audit`** (`device/audit-main.cho`, with `device/audit.cho`): for each golden, `cgpu_rtc`, then the log read for `ptxas info : Used N registers`, the spill and stack lines, and the PTX read for the instruction rules, against `tests/cuda-audit.txt`. One line per finding, each with a rule tag: `audit-nvrtc`, `audit-registers`, `audit-spill`, `audit-stack`, `audit-must`, `audit-must-not`, `audit-unlisted` (a golden no line of the file covers). Exit 1 on any finding. All in one module: one place holds the rules (llm.asm's four copies are the warning).

**It must refuse the emulator.** `libnvrtc_emu` accepts a superset of CUDA and prints no ptxas report, so an audit run against it would pass everything. The program asks for `nvrtcVersion` and refuses (`audit-not-nvrtc`) a library that is not NVIDIA's.

## 3. The budgets, `tests/cuda-audit.txt`

One line a family, read in order, the first that matches a golden's name wins:

    <name regex>  regs <= N  spill 0  stack 0  [must INSTR ...]  [must-not INSTR ...]

**The first numbers are measured, not chosen:** A1 runs the audit with no budget and prints every golden's registers, spills and stack; each family's budget is then its largest, as found. From then on a budget is raised only with a line in this document saying which change raised it and why. A spill or a stack frame is 0 for every family. The one known spill is listed in `tests/cuda-audit-known.txt` with its diagnosis, as `tests/cuda-emu-known.txt` lists the emulator's: it must keep failing (a fixed one is a stale line), and nothing else may fail.

**Pinned:** register counts change with the compiler, so the CI job installs one NVRTC by exact version (the wheel `nvidia-cuda-nvrtc-cu12`, its version written in the workflow and printed by the audit), and a new version is its own change, with the budgets measured again.

## 4. Where it runs

**In the gate, on Linux.** `scripts/gate.sh` gains a stage `cuda-audit` after `cuda_static`. It needs NVRTC: CI installs it (section 3); on a machine without it (every Mac: the local gate) the stage prints `cuda-audit: skipped, no NVRTC (it runs in CI)` and passes. **That is a stage the local gate cannot run**, the first; the alternative, a Linux container on the Mac for this stage alone, is left until the stage has a reason to be run locally (CI is Linux and the local gate macOS, so CI is waited for before every merge in any case).

**What it costs [reckoned]:** 765 compiles with ptxas, about 0.1 to 0.5 s each, so 1.5 to 6 minutes of CI. The wheel's size is measured in A1 and written here.

## 5. How it is held

* **It can go red**, self-tests in `tests/cuda_audit_selftest.sh`, each a hand-written kernel that must be refused for its reason: one NVRTC refuses (`audit-nvrtc`), one that spills under `__launch_bounds__` with a large local array (`audit-spill`), one with a local array indexed at run time (`audit-stack`), a tensor-core family's kernel with the `wmma` calls removed (`audit-must`), a kernel with a `double` accumulator (`audit-must-not`), a golden no line covers (`audit-unlisted`), and the emulator's NVRTC (`audit-not-nvrtc`).
* **Mutants of the emitter**, by `CANCHOGPU_EMU_MUTATE` as `tests/cuda-emu.sh` uses it, each to be caught here and not by the emulator: `gemm_mma` emitted without its `wmma` path; a shared tile moved to a local array.

## 6. Slices

* **A1.** `cgpu_rtc` and `cancho-gpu-audit` with no budgets: the table of every golden's registers, spills and stack, measured in CI and written here; the open questions of section 2 answered.
* **A2.** `tests/cuda-audit.txt` and the known list from A1's table; the self-tests; the stage in the gate and the CI job.
* **A3.** The instruction rules (`must`, `must-not`) and the emitter's mutants.

## 7. What it will not be

A check of Metal or HIP (hipRTC has no ptxas; AMD's compiler reports registers in its own form, a design of its own if the AMD target asks for it); a SASS audit; a timing model or roofline; a replacement for `tests/cuda_static.py` (that stays, and is Python the removal plan may port separately).
