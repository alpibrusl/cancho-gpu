# One server for every model: images, video and audio (design, written before the code, 2026-11-29)

> **Status: design; slice 0 built and measured (section 9).** It extends [`one-server.md`](one-server.md), whose section 6 left out "models other than these
> two". Marks: **[read]** (in the code or a document of this repository), **[measured]** (with where), **[estimate]**, **[choice]**.
> A claim that turns out false is corrected here, in place.

## 1. Why

`cancho-gpu-front` (`front/front.cho`) serves the two language models and nothing else: `/v1/chat/completions`, `/api/generate`,
the model lists, `/health`, `/openapi.json` **[read]**. The other models of this repository are reached two other ways **[read]**:

| | image | edit | video | speech | transcript |
|---|---|---|---|---|---|
| `scripts/media` (`build/media`, `tools/media.py`; `docs/cli.md`) | yes | yes | yes | yes | yes |
| `cancho-studio` (`studio/studio.cho`, `POST /api/jobs`) | yes | yes | yes | no | no |
| `cancho-gpu-front` | no | no | no | no | no |

So a client that wants a picture and an answer talks to two servers, and speech and transcripts have no server at all. And the GPU,
which holds one of these at a time, is guarded twice and not everywhere **[read]**: `scripts/media` and `scripts/kolibri-serve` take
`gpu.lock` in the cache directory and refuse when another live process holds it; `cancho-gpu-serve` (the Qwen runner,
`front/runners/qwen3.8`) takes no lock. So today a studio job started while the front has Qwen up is not refused, and both load onto
the GPU together (not measured: the 27B with its caches is about 19 GB **[measured, one-server.md 7]**, a video job's weights 10 GB and
its decoder the rest of the memory **[read: docs/cli.md]**).

## 2. What decides the shape

The rule of `one-server.md` holds unchanged: **the program that answers the network cannot touch the GPU, and the program that holds
the GPU does not face the network.** The front has no `ffi` and keeps none. Each GPU user is a process the front starts and ends.

What is new is that a media task is not a conversation. It takes from 2 s (a transcript) to minutes (a video). It reads one input
(a prompt, a picture, a clip) and writes files (`image.png`, `video.mp4`, `speech.wav`, `transcript.txt`). And `build/media` is a
command, not a server: it starts its Metal sessions, runs, writes, exits **[read: media/media.cho]**. So a media model is not a runner
that listens on a port, as the two language models are, but a **job**: a program started with its arguments, its files written beneath
a directory, its exit code the verdict.

## 3. The shape

```
client --HTTP-->  front (cancho-web, no ffi)  --HTTP on 127.0.0.1-->  runner: cancho-gpu-serve (Qwen3.8-27B)
                  routes, checks, key,                                runner: cancho-gpu-kolibri (Kolibri 1.1)
                  the one GPU slot,          --argv, exit code-->     job: front/runners/media -> scripts/media <task> ...
                  the jobs, their files                               (one GPU holder at a time, runner or job)
```

* **One slot for the GPU** [choice]. The front already ends one runner before it starts another. A job takes the same slot: a job
  asked for while Qwen is up waits for Qwen's request in flight, then the front ends Qwen and starts the job; the next chat request
  waits for the job, then starts its runner again. Requests and jobs wait in one queue, in the order they came. So the front is the one
  place that decides what is on the GPU.
* **A job is started as a runner is**: a program in the runner directory (`front/runners/media`, a script of three lines that `exec`s
  `scripts/media`), beneath that directory (`exec_spawn_detached_under`, as the runners are **[read: front/front.cho]**), so a cap or
  the front's end stops its whole process group. Its arguments are a `\0` list (`std.process.add`, which refuses a NUL), never a shell
  line; the prompt is an argument after `--` (as the studio's worker passes it, so a prompt starting with `-` is a prompt **[read:
  docs/studio.md]**).
* **The front checks the shape; `media` checks the rest** [choice]. The front refuses what is about the request (no such task or model,
  a field missing or of the wrong type, a prompt over 1,000 bytes or with a NUL, a body over its limit). What is about the model (a size
  that is not a multiple of 32, too many frames, an unknown voice, a clip over 152 s) is `media`'s refusal, exit 2 and one line
  `media: ...` on its standard error **[read: docs/cli.md]**, which the front passes on as a `422` with that line. The words are written
  once, in `media`, and not copied into the front.
* **The jobs' files are beneath one data directory given at start** (`--data DIR`). The job writes `out/<id>/`; the front writes the
  job's input (`in/<id>.wav`, `in/<id>.png`, ...) and its state (`<id>.state`), and reads the results to send them, all beneath a `Dir`
  opened once (`dir_read`, `dir_write`), never a path from the client: a file is named by the job's id and a closed list of names, as the
  studio's `GET /files/{id}/{name}` is **[read: docs/studio.md]**.

## 4. The routes

Two kinds, one mechanism underneath.

**Jobs, for everything** [choice]:

| route | what |
|---|---|
| `POST /v1/jobs` | `{task: "image"\|"edit"\|"video"\|"speech"\|"transcript", model?, prompt?, size?, frames?, seed?, voice?, language?}`, and for `edit` and `transcript` the input as the body's second part (section 5): `202 {id}` |
| `GET /v1/jobs/{id}` | `{id, task, state: "queued"\|"running"\|"done"\|"failed", reason?, files: [...]}` |
| `GET /v1/jobs/{id}/files/{name}` | a result, from a closed list per task (`image.png`, `edited.png`, `video.mp4`, `video.gif`, `speech.wav`, `transcript.txt`, `prompt.txt`), with `Range` |

**The forms clients already speak, for the short tasks** [choice]: OpenAI's `POST /v1/audio/speech` (`{model, input, voice}` → the
audio's bytes), `POST /v1/audio/transcriptions` (a multipart file → `{text}`) and `POST /v1/images/generations` (`{prompt, size}` →
`{data: [{b64_json}]}`). Each is a job the front makes and holds the request for (`http.server`'s `hold`, as it holds a chat request
for its runner **[read: one-server.md 3]**), answering when the job ends. They are kept because clients speak them, not as a design to
follow, as `one-server.md` keeps the chat routes. Video has no such form and is a job only.

`/v1/models` lists every model the front serves, with the task of each **[choice]**: the two language models and the media models.
`media models`' registry (`MODELS` in `tools/media.py`) holds only the video, edit and image models (`fastwan2.2-ti2v-5b`,
`wan2.2-ti2v-5b-base`, `qwen-image-2.1-turbo`) **[read]**: the transcript's (Qwen3-ASR-1.7B) and the speech's (Qwen3-TTS-12Hz-1.7B) are
fixed in `media/transcribe.cho` and `media/speak.cho` **[read: docs/cli.md]**, so the front lists them from its own table until the
registry has them.

## 5. What has to be measured or chosen before the code

* **Bodies.** The front holds a waiting request in a slot of 2 MiB (`slot_bytes`) **[read: front/front.cho]**. A picture to edit (the
  studio allows 16 MiB **[read: docs/studio.md]**) and a clip to transcribe (152 s at most; 4.9 MB of 16-bit mono at 16 kHz, 58 MB of
  float stereo at 48 kHz **[estimate: the arithmetic]**) do not fit. Chosen: an input is written to `in/<id>.*` as it arrives, never held
  in a slot, and a body over a stated limit (to be set from those numbers) is a `413`. To be measured: that a 16 MiB body costs the
  front its size and no more (the studio's 1.4 MB idle, 11.8 MB after a 10 MB upload **[measured, docs/studio.md]** is the model).
* **Multipart.** `studio/upload.cho` parses a multipart body in cancho, the parts found by their `name="..."` headers and a picture's
  kind from its first bytes **[read]**. It moves to a module both programs import, not a copy.
* **Files out.** `studio/range.cho` and `studio/files.cho` stream a file in 64 KiB pieces with `Range`, 8 at once, none held whole
  **[read, measured in docs/studio.md]**. The same: a shared module.
* **The lock.** The front's slot decides among its own runners and jobs; `gpu.lock` still guards against a GPU user the front did not
  start (a `scripts/media` run by hand, the studio's worker). Chosen: **every GPU holder takes the lock itself**, so the Qwen runner
  takes it too (the one that does not today), and the front, finding it held by a process it did not start, answers `503` with
  `Retry-After` instead of starting anything. The front itself takes no lock (it holds no GPU).
* **Time.** A job has a cap (`--job-seconds`, default from the measured times: video 27 to 93 s, edit 90 s, image 23 to 63 s,
  transcript 2 to 3 s, speech half to two thirds of real time **[measured, docs/cli.md]**); past it the job's group is ended and the job
  is `failed` with the reason `time`. A chat request queued behind a video waits for it: that is the cost of one GPU, and its wait is
  measured, not hidden.
* **Size of the front.** `front/front.cho` is 1,294 lines **[read]**: the jobs go in a module of their own (`front/jobs.cho`), the
  shared upload and file code in theirs, so no file nears the 2,000 of `tests/files.sh`.
* **Its authority.** `front/authority.txt` grows by `dir_read` and `dir_write` beneath the data directory, and nothing else: no `ffi`,
  no `fs` outside that `Dir`, no `exec` but beneath the runner directory **[choice; to be measured with `cancho authority`]**.
* **The prompt rewriter.** `media --rewrite` asks a language model (`qwen3.8:27b-mlx`) at Ollama's `127.0.0.1:11434` and nowhere
  else, inside the GPU lock **[read: tools/media.py, docs/cli.md]**. Through the front, that model is the front's own Qwen runner, which
  cannot be up while the job holds the slot. Chosen for the first slices: `--rewrite` is refused through the front (a `422`), and a
  client that wants it asks `/v1/chat/completions` first; the rewriter as a step of the job is a later design.
* **State across a restart.** The queue is the front's memory, as its waiting requests are today; a job's state and files are on disk.
  Chosen: a restart forgets queued jobs and marks a job that was running `failed` (`reason: "restart"`) when asked; done jobs stay.

## 6. Held to

* **Against a fake job program**, in the gate (as `front/check.sh` holds the runners with `front/fake_runner.cho`): a job queued, run,
  `done`, its files byte for byte (`cmp`), `Range`; a job refused by the program (exit 2) is a `422` with its line; a job past its cap
  `failed time` and its process group gone; a job's prompt with quotes, `;`, a leading `-` and UTF-8 reaches the program as one argument.
* **The slot**: a job asked for while a runner is up ends the runner first and only one is up (`pgrep`), a chat request after it starts
  the runner again; a chat request and a job asked for together are served in the order they came.
* **The lock**: a lock held by another live process gives `503`; a stale one (its process gone) does not.
* **The forms**: `/v1/audio/speech`, `/v1/audio/transcriptions` and `/v1/images/generations` answer what `scripts/media` writes for the
  same input and seed (`cmp` on the wav and the png; the transcript's text).
* **For real, once each, on the Mac**: an image, a speech, a transcript and a video through the front; then a swap between Qwen and a
  job and back, with the times (the swap to Qwen 4.6 to 4.8 s **[measured, one-server.md 7]**; a media job's cold start, to be measured).
* **The authority report**, held by `front/check.sh`.

## 7. Slices

0. **The Qwen runner takes `gpu.lock`** (`front/runners/qwen3.8`, as `scripts/kolibri-serve` does), measured: a `scripts/media` run
   while Qwen is up through the front is refused. This closes the collision of section 1 before any media goes through the front.
1. **Jobs in the front, against a fake program**: `POST /v1/jobs`, `GET /v1/jobs/{id}`, the files (with the shared file module), the one
   slot with the runners, the cap, the lock's `503`. Prompt-only tasks first (`image`, `video`, `speech`).
2. **Inputs**: the shared multipart module, `edit` and `transcript`, the body limit and the `413`.
3. **The real `scripts/media`** through `front/runners/media`, once per task, with the times.
4. **The forms clients speak**: `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/images/generations`.
5. Later, its own design: the studio's worker sends its jobs to the front instead of running `scripts/media` itself, so the studio is a
   client of the one server and its pages stay its own.

## 8. Not in it

Two GPU holders at once; a media model kept loaded between jobs (each job loads its weights, as the command line does: a resident
session is `docs/resident.md`'s kind of work, measured first); a video streamed while it is made; uploading a video; TLS (terminated in
front, as `one-server.md` says); the studio's pages, sessions and gallery, which stay the studio's.

## 9. Slice 0, as built (2026-11-29)

* **`front/runners/qwen3.8` takes `gpu.lock`** as `scripts/kolibri-serve` does: the lock holds the runner shell's pid while the server
  runs, and the shell stays (no `exec`) so that its `EXIT` trap removes the lock when the server ends or the front ends the group. A
  live holder is refused with **exit 75** (`EX_TEMPFAIL`), and so is it now in `scripts/kolibri-serve` (it was 2, which is also a usage
  error); a stale lock (its process gone) is taken over.
* **Found while measuring: the front dialed a runner that had already ended.** A runner that exits before it listens (as one finding the
  lock held now does) left the request held for 900 s, the front trying `127.0.0.1:PORT` every 100 ms, and then a `504` **[measured: the
  request timed out at 120 s with the front still dialing]**. The front now sees the end of the runner's standard error (`relay_errors`
  says when the stream ends), reaps it (`reap`, its exit code), and answers at once: **`503` with `Retry-After: 5`** for exit 75
  (`another process holds the GPU: try again later`), **`502`** for any other (`the runner of that model ended before it listened`).
  The front's authority report is unchanged (`front/authority.txt`).
* **Held to** **[measured]**:
  * `tests/runner_lock.sh` (in the gate), 14 checks against a stub server: the arguments as the front passes them, the lock's pid while
    it runs, exit 75 and the line for a live holder with the server not started, a stale lock taken over, the server's code as the
    runner's, the lock gone after it and after TERM to the group. Also under `dash` (CI's `/bin/sh`). The runner as it was fails 6 of
    them; one with the lock but `exec` fails 3 (the lock left behind).
  * `front/check.sh`, 31 checks (7 new): runners that exit 75 and 1 before they listen are answered 503 (with `Retry-After`, in each
    API's form) and 502 within 3 s, and the front goes on serving. Two mutants are caught: the end of the runner's standard error
    ignored (7 checks fail, each request timing out), and another code taken for the held lock (3 fail).
  * On the Mac, with the real models and `scripts/media`, one run each:

    | | |
    |---|---|
    | Qwen up through the front, then `scripts/media speak` | refused: `another media job is running (pid <the runner's shell>)`, nothing written |
    | the front ended (TERM), then the same job | the lock gone, no process left, the job runs (`speech.wav` in 4.7 s) |
    | Kolibri, Qwen, Kolibri through the front | each answered (26 s, 5 s, 22 s); the lock passes to each new runner's shell, nothing refused |
    | a chat request while `scripts/media speak` holds the GPU | `503`, `Retry-After: 5`, in 119 ms |
    | the same request after the job | `200` in 2.5 s |

* **Not measured:** a `scripts/media image` job as the holder (on this machine its Python stage fails before it takes the lock: no
  `diffusers.pipelines.qwenimage21`, which is the environment's, not this change's).

