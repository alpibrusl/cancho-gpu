# The `.chx` language

> **Status: the specification of the language, first edition.** The language began as
> [lex-gpu](https://github.com/alpibrusl/lex-gpu)'s and this document replaces that Rust implementation
> as its definition ([`native.md`](native.md) N2). **How it was written:** §2 and §3 (the lexical
> structure and the grammar) are read off `src/lexer.cho` and `src/parser.cho` and are complete for
> what those accept; §4 and §5 (types and operations) take each operation's meaning from the places that
> already pin it: the elaborator and checker for shapes and linearity (`src/elab.cho`, `src/check.cho`),
> the float64 references of `tests/kernels.py` for what is computed. **Anything this document does not
> say, it does not specify**, and §7 lists what is open on purpose. A reader who finds the implementation
> doing something this document contradicts has found a bug in one of them.

## 1. What a `.chx` file is

One file is one **algo**: a typed tile program that says what each program instance computes from windows
of its inputs, plus one **schedule** for each target that says how it is cut (threads, tile extents). It is
compiled for a target with **constants** (the sizes, `n=4096`) into a GPU kernel: CUDA C for `nvidia-ada`, Metal
for `apple-m-series`. It can also be *interpreted* on the CPU, over tensors the caller gives, which is the
meaning the compiled kernels are held to.

## 2. Lexical structure

* White space separates tokens; `//` starts a comment that runs to the end of the line. A lone `/` divides.
* A **name** is an ASCII letter, `_` or any non-ASCII byte, followed by more of those and digits. The words `in`, `out`,
  `over`, `with`, `let`, `store`, `grid`, `yield`, `for`, `tile`, `schedule` and the operation names are recognised where the
  grammar expects them.
* A **number** is a decimal literal with an optional fraction and exponent (`16`, `0.00001`, `1e-5`). It is read to
  binary64 and, where a value is computed, rounded once to binary32.
* **Punctuation:** `( ) { } [ ] , : ; = * + - / & @`, and the two-character `->` and `..`.
* A target name may contain `-` (`apple-m-series`), which is not one token; the schedule rule joins the parts.

## 3. Grammar

```
file      := algo schedule*
algo      := 'algo' NAME [ '(' [NAME {',' NAME}] ')' ]      // the constants a caller supplies
             param+ [ 'tile' NAME {',' NAME} ] '{' block '}'
param     := ('in' | 'out') NAME ':' type
type      := DTYPE '[' dim {',' dim} ']'                      DTYPE := f16 | f32 | i8
dim       := ce                                               // a constant expression
ce        := ce ('+'|'-') ce | ce ('*'|'/') ce | '(' ce ')' | NUMBER | NAME      // * and / bind tighter

block     := { stmt } '}'
stmt      := 'let' NAME {',' NAME} '=' expr                    // several names only for a loop that carries as many tiles
           | 'store' expr '->' NAME [ '[' ce {',' ce} ']' ]    // a window of an output at these offsets
           | 'grid' NAME 'over' ce {',' NAME 'over' ce}        // the program instance's coordinates
           | 'pick' NAME 'under' ce 'from' NAME '[' ce ']' [ 'else' 'skip' ]   // an index read from a parameter
           | 'yield' expr {',' expr}                           // the value(s) of a loop body

expr      := expr ('+'|'-') expr | expr ('*'|'/') expr | atom   // * and / bind tighter than + and -
atom      := '&' NAME                                          // a borrow: the tile is read, not consumed
           | '(' expr ')'  |  NUMBER  |  NAME                 // a name is a move (it consumes the tile)
           | 'load' NAME                                       // the whole tensor
           | 'load' NAME '[' ce {',' ce} ';' dim {',' dim} ']' [space]   // a window: offsets ; extents
           | 'zeros' type [space]
           | ('mma'|'mma_nn'|'mma_tn'|'mma_tt') atom atom atom   // acc a b
           | 'matmul' atom atom | 'matmul_nt' atom atom | 'gather' atom atom
           | 'dequant_fp4' atom atom atom NUMBER               // q scales g group
           | 'dequant_q4' atom atom atom NUMBER                // q scales g group
           | 'dequant_q2k' atom atom atom NUMBER               // q sm dd 16
           | 'dequant_i8' atom atom atom NUMBER                // q scales g group
           | 'add_window' atom NAME '[' ce {',' ce} ']'
           | 'stage' ('f16'|'f32') atom
           | ('rowsum'|'rowmax'|'rsqrt'|'sigmoid'|'softplus'|'exp'|'log'|'relu'|'step'|'tanh'|'sin') atom
           | 'for' NAME 'in' ce '..' ce [ 'with' NAME {',' NAME} ] '{' block '}'
space     := '@' ('reg' | 'shared' | 'frag')

schedule  := 'schedule' NAME 'for' TARGET '{' { key } '}'      // NAME is the algo's; TARGET: nvidia-ada | apple-m-series
key       := 'threads' N | 'chunk' N | 'pad' N | 'warps' N N | 'frag' N | TILE N      // TILE: a name the algo declared with 'tile'
```

Commas between schedule keys are allowed and mean nothing. A schedule must set `threads`, and every `tile` the algo
declares; a target may have only one schedule; a file with no schedule for the target asked for is refused
(`no-schedule`). A call has no parentheses: `rowsum sq`, `rsqrt t`. **Anything the grammar does not derive is refused
as `syntax`** (and its message names the position, `line:col`).

## 4. Types, shapes and values

* **Element types:** `f32` (IEEE binary32), `f16` (IEEE binary16) and `i8` (a signed byte). A *tile* is a value of one
  element type and a shape of one or two dimensions, living in a **memory space**: `reg` (the default; the instance's
  registers), `shared` (the threadgroup's memory, counted against the target's budget: rule `budget`) or `frag` (the
  matrix-multiply fragment layout, for `mma`).
* **Tensors** are the algo's parameters (`in` read-only, `out` written). They are row-major; a `load` window is
  `[offsets ; extents]` and every offset must be an *affine function of the instance's coordinates and loop indices*
  that keeps the window inside the tensor on every iteration (rules `offset`, `bounds`).
* **Constants** are integers given at compile time (`n=4096`) or, for the ones that appear as values (`eps`), decimal
  numbers, rounded to binary32. Dimensions and offsets are constant expressions over the constants, `tile` extents,
  loop indices and `grid` coordinates, evaluated with integer arithmetic.
* **Broadcasting:** a binary operation takes two tiles of the same shape, **or** a 2-D left operand with a 1-D right operand
  whose length is the left's row count (each row of the left meets one value of the right), **or** a 2-D left operand with a
  right operand of shape `[rows, 1]` (a loaded column: the same, and tested by `tests/chx/colbcast.chx`), **or** a 2-D left operand with a
  right operand of shape `[1, n]` (each column meets one value). There are no other broadcasts (`shape`). A number
  literal takes the shape of the other operand: `ms + eps`, `2 * q`.
* **Conversions** are never implicit: storing a wider type into a narrower tensor, or combining dtypes, is refused
  (`narrowing`, `type`); arithmetic on `i8` is refused (`type`).

## 5. Operations

All arithmetic on `f32` is IEEE binary32 and **each operation is correctly rounded**: `+ - * /` are the exact result
rounded to nearest, ties to even, with overflow to infinity and gradual underflow. `f16` and `i8` values are rounded to
their type where they are stored into a tensor of that type or staged (`stage f16`): `f16` to nearest even; `i8` to the nearest
integer, saturated to -128..127, NaN to 0 (the tie rule is §7).

| Form | Meaning |
|---|---|
| `load x` / `load x[o ; e]` | the tensor, or the window of extents `e` at offsets `o`, as a tile of the tensor's dtype |
| `zeros T` | a tile of zeros |
| `a + b`, `a - b`, `a * b`, `a / b` | elementwise, with the broadcasts of §4, `f32` unless both are another type |
| `sigmoid`, `softplus`, `exp`, `log`, `rsqrt` | elementwise: `1/(1+e^-x)`, `ln(1+e^x)`, `e^x`, `ln x`, `1/sqrt(x)`; accuracy is §7 |
| `relu`, `step` | elementwise: `max(x, 0)` and `1 if x > 0 else 0` (the derivative of `relu`, with the value 0 at 0). Exact in f32, so no accuracy question |
| `tanh` | elementwise hyperbolic tangent (GELU's tanh form is built from it); accuracy is §7 |
| `sin` | elementwise sine, the argument in radians (the Snake activation of an audio decoder is built from it, `tests/chx/snake.chx`); accuracy is §7 |
| `rowsum a`, `rowmax a` | the sum / maximum of each row of a 2-D tile: a 1-D tile of the row count |
| `matmul a b` | `a b`, `[m,k] x [k,n]` to `[m,n]` |
| `matmul_nt a b` | `a b^T`, `[m,k] x [n,k]` to `[m,n]` |
| `dequant_i8 q s g G` | weights that are a signed byte a code: `[r,c]` i8 codes, `[r,c/G]` f32 scales and `[r]` f32 row scales to `[r,c]`, `code * s[group] * g[row]`. Lazy, its operands as they are loaded; a one-row `matmul_nt` reads a group's scale once. `G` here, and in `dequant_fp4` and `dequant_q4`, is a number or a constant of the algo (`matvec_i8_rows.chx`'s `gs`: 16 for Kolibri's head, 32 for ggml's Q8_0), a whole number above zero once the constants are put in: a group that is not is refused, by the scales' shape (rule `offset`, as `gs=0`) or by the operation (rule `shape`) |
| `pick p under N from prm[E]` (a statement, outside any loop) | an index `p` whose value the kernel reads: element `E` of the f32 parameter `prm`, which it does not write, as a whole number held to `0 .. N - 1` (under 0 or no number: 0; a fraction: the whole number below). An offset may use it as it uses a grid's index, `p * n + i * bn`, and the bounds are checked for `0 .. N - 1`. `E` is a constant or affine in the grid's indices (`ids[b]`, token `b`'s id: `docs/qwen4.md` section 22.2), never in another picked index; every element it takes over the grid must be one `prm` has (rule `bounds`). With `else skip` after it, an instance whose number is `N` or more runs nothing and writes nothing: its output tiles hold what they held (`docs/qwen4-experts.md` section 34.5; every thread of an instance reads the same element and an instance is one threadgroup or block, so it returns before any barrier). Nothing but `skip` follows `else` (rule `syntax`) |
| `gather a ix` | the rows of the 2-D f32 tile `a` that the row `ix` (`[1,n]`, f32) names: `[t,c]` and `[1,n]` to `[n,c]`, row `e` the row `ix[e]` of `a`. An index is a whole number in an f32 (a fraction is the whole number below); one under 0 or no number reads row 0, one past the last row the last: never outside `a` |
| `mma c a b`, `mma_nn`, `mma_tn`, `mma_tt` | `c + a b^T`, accumulated (`mma`: `a` is `[m, k]`, `b` is `[n, k]`); the other spellings say that the operands are stored the other way round, so no transposed copy is needed: `mma_nn` is `c + a b` with `b` stored `[k, n]` (a layer's input gradient `dz w`), `mma_tn` is `c + a^T b` with `a` stored `[k, m]` and `b` `[k, n]` (a weight gradient `dz^T x`, summed over the batch `k`), `mma_tt` is `c + a^T b^T`. The operand tiles are as below; `a`, `b` are 2-D `f16` or `f32` tiles in `shared` memory (each its own type: f32 activations by f16 weights is `tests/chx/gemm_mma_f.chx`; **an f32 operand is lowered on Metal only** and refused on CUDA with `lowering`, whose `wmma` multiplies halves: `docs/diffusion.md` section 6, V3c; on the M4 Max it costs 1.5 to 1.9 times the f16 product, and a warp should hold half the fragments it holds in f16) and `c` an `f32` fragment (`frag`) tile; a fragment can be accumulated into, stored, or carried through a loop, and nothing else (`type`) |
| `dequant_fp4 q s g G` | `[n,k]` weights from `q: i8[n,k/2]` (two NVFP4 e2m1 codes a byte, low nibble first), `s: i8[n,k/G]` (one e4m3 scale per group of `G`), `g: f32[n]` (one scale per row): `e2m1(code) * e4m3(scale) * g[row]` |
| `dequant_q4 q s g G` | `[n,k]` weights from `q: i8[n,k/2]` (two 4-bit codes a byte, low nibble first), `s: f16[n,k/G]` (one scale per group of `G`), `g: f32[n]` (one scale per row): `(code - 8) * s[group] * g[row]`, ggml's Q4_0 with `G` 32 and `g` ones, exact in f32. Lazy like `dequant_fp4`; a product takes its expression element by element (no path of its own in the reduction) |
| `dequant_q2k q sm dd 16` | `[n,k]` weights from `q: i8[n,k/4]` (four 2-bit codes a byte, value `c` in bits `2 (c % 4)`), `sm: i8[n,k/16]` (a byte a 16: the scale `sc` in the low nibble, the minimum `m` in the high one), `dd: f32[n,k/128]` (`d` and `dmin` of each 256): `(d * sc) * q - dmin * m`, ggml's Q2_K, its products exact in f32 and its subtraction rounded once, so equal to ggml's to the bit. The group is 16 and `k` a multiple of 256, or `shape`. Lazy; a product takes its expression element by element (docs/nemochonk.md section 10) |
| `stage T a` | a copy of `a` in `shared` memory, rounded to `T` |
| `add_window acc x[o]` | `acc` plus the window of `x` at offsets `o`, of `acc`'s shape |
| `store e -> y[o]` | write `e` into the window of `y` at `o` (the origin if no offsets), rounding to `y`'s dtype |
| `spill acc` | a matrix-unit accumulator (`@frag`) written to threadgroup memory as an **ordinary tile** of the same shape and type: after it every operation on tiles is allowed (a mask added, `rowmax`, `exp`, `stage`, a store), which the accumulator itself does not allow. Each warp stores its fragments and a barrier makes the tile visible to all. Costs the tile's bytes of the threadgroup budget (`budget`) and the traffic through it. `docs/diffusion.md` D15 |
| `for i in a .. b with c { ... yield e }` | run the body for `i = a, a+1, ..., b-1`, with the carried tile `c` bound to the previous iteration's `yield` (to `c`'s initial value at first); the loop's value is the last yield. **Several tiles may be carried** (`for i in a .. b with x, y { ... yield p, q }`): the loop then has as many values, bound by `let u, v = for ...` (one name for each carried tile, in order); each carried tile is consumed once an iteration, as with one, and every iteration yields one tile for each, in order, with the type that carry had (`carry`). A loop carries at least one tile. The first user is an online softmax: `tests/chx/dit_stats_o.chx` carries the running maximum and the running normaliser (`docs/diffusion.md` D14) |
| `grid i over e, j over f, k over g` | the instance's coordinates: the kernel is run for every `(i, j, k)` in `0..e x 0..f x 0..g`, instances independent; **at most three axes** (the third is folded into the launch's second dimension, which the kernel splits again: `gid2 = y % f`, `gid3 = y / f`), not inside a loop (`grid`). **A kernel with no `grid` is one instance, which runs on one threadgroup: a core of the GPU.** Parallelism is only what the grid says (`native.md` N4: two products of 2 MB took 150 us without one and 10 us with) |

### Reductions: the order is not specified

`rowsum`, the contraction in `matmul` / `matmul_nt` / `mma`, and the accumulation across loop iterations are **sums of
`f32` values whose order this document does not fix.** An implementation may sum in any order and with any grouping
(sequentially, in blocks, with several accumulators, in a threadgroup tree), and a program must not depend on the bits
of a result. The CPU interpreter sums in program order today; the GPU kernels do not. What is specified is the
*mathematical* result and a tolerance: a conforming implementation's result differs from the exact sum by no more than
the rounding of a reduction of that length (the references of `tests/kernels.py` allow 1e-5 for sums of up to a few
hundred terms and 1e-4 for 4096). `rowmax` has no such freedom: a maximum is exact in any order.

## 6. Linearity: a tile is consumed exactly once

A **name used as a value moves the tile** (`let y = f x` consumes `x`); `&x` reads it without consuming it. Every tile
must be consumed exactly once on every path, and the checker refuses what breaks that: use after a move
(`use-after-move`), one operation that moves a tile and also uses it (`moved-while-borrowed`), a tile never consumed
(`leak`), a loop body that consumes a tile defined outside it (`consume-outer`), a variable out of scope (`scope`). The
other refusals, in `docs/rules.md`, are `syntax`, `unbound`, `offset`, `shape`, `carry`, `grid`, `chunk`, `no-schedule`, `type`,
`narrowing`, `bounds`, `budget` and `lowering`. **Every refusal has a rule tag and a fixture in `tests/reject/`, and refusal
is by tag**: the message is for a person and is not part of the language.

## 7. Targets, and what is open

* **Targets:** `nvidia-ada` (CUDA C) and `apple-m-series` (Metal). The schedule keys have the meaning each backend gives
  them (`threads` per threadgroup, `warps r c` the warp grid of an `mma`, `bm bn bk` tile extents, `chunk` a 1-D split, `pad` a
  threadgroup row padding, `frag` the number of 8-row tiles a simdgroup owns in a register-fragment product); the
  budgets are the target's threadgroup memory and thread limits (`docs/kernels.md`, `docs/design.md`). A schedule affects
  performance and the order of reductions, never the mathematical result.
* **Open: the accuracy of `exp`, `log`, `rsqrt`, `sigmoid`, `softplus`, `tanh` and `sin`.** The interpreter computes them in binary64
  and rounds once to binary32; the GPU backends use their libraries' functions. This document specifies no ulp bound for
  them; the references check results to 1e-5 relative. A bound should be chosen, written here, and measured. Measured for `sin` (`docs/audio.md` section 19): over arguments in [-128, 128) the Metal GPU's `precise::sin` is within 1.2e-7 of the interpreter's value (one unit in the last place at 1); larger arguments were not tried.
* **Open: NaN and infinity.** `rowmax` of a row with a NaN, and `exp` overflow, are as the implementations give them. Not specified.
* **Open: the tie rule of `i8` rounding** (`stage`/`store` to `i8`): the implementation (`src/f32.cho` `round_i8`) uses `std.math.round`; whether
  that is half away from zero or to even has not been checked against a case, and the backends' behaviour is not specified.
* **Open: an arithmetic *semantics* as a document of its own** (a formal one): this edition is prose and tables.

## 8. How an implementation is held to this

1. **The grammar and the checker:** `tests/reject/` has one fixture for every rule tag the sources can raise
   (`tests/reject.sh` fails on a tag without one, and on a fixture the compiler accepts).
2. **What is computed:** `tests/kernels.py` holds the interpreter, on both targets, to a float64 reference written from the
   mathematics, for every one of the 41 numeric kernel families in `tests/cases.txt`, and `--mutants` makes one deliberate change
   to nine of them that their references must catch. On a Mac, `scripts/metal-io.py` and `scripts/metal-kernels.sh` hold the
   GPU to the interpreter.
3. **The emitted text:** `golden/`, recorded by `scripts/record-golden.sh`, is a **regression record**, not an answer:
   it says what this compiler wrote when the other checks passed. For CUDA, which no machine here can run, it is the only
   check on the text, and it is a weak one.
4. **Not held:** the CUDA kernels have never run on a GPU (`docs/device.md`); the exact-rounding claims of §5 are
   those of the interpreter (cancho's `f32` is bit-identical to a correctly rounded operation: cancho `docs/f32.md` F1) and are
   not checked on a device.

## 9. Where this differs from the implementation it began as

The language was ported from lex-gpu's `.chx` and every case in `tests/cases.txt` first agreed with that implementation
byte for byte (218 cases, `golden/PROVENANCE`). Two differences are on purpose. The schedule key `frag` (the register-fragment
product) does not exist in the Rust. And §5 leaves the **order of a reduction unspecified**, where the Rust's `Sum for f32` fixed
program order: this edition frees it, but the interpreter still sums in program order, so nothing computed has changed yet;
`native.md` N3 is what would use the freedom.
