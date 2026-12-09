# Progress

## Phase 0: Setup and verification ✅ approved 2026-11-24

**What was built**

- Repo skeleton per CLAUDE.md section 5. Git on branch `phase-0`.
- `ml/`: uv project (Python 3.12, exact pins, `uv.lock`) with package `sanket`:
  - `sanket.spec`: reads `spec/keypoints.json` and fetches the pinned MediaPipe models
    (refuses a sha256 mismatch).
  - `sanket.data.zenodo`, `sanket.data.remote_zip`, `sanket.data.splits`,
    `sanket.data.inventory`: dataset inventory computed from metadata only (Zenodo API plus
    zip tables of contents over HTTP Range), with no 57 GB download.
  - Official split files and label maps vendored in `ml/data/splits/` (provenance + pinned hashes).
  - Manifests in `ml/data/manifests/`: md5 per zip, and every video per zip.
- `spec/keypoints.json`: extractor pins (MediaPipe 1.2.3, three model files by URL + bytes + sha256).
- `web/`: Next.js 16 app (App Router, TS, Tailwind, pnpm, exact pins) with
  `@mediapipe/tasks-vision@1.2.3` and `onnxruntime-web@1.31.1`. Placeholder home page with the
  honest framing.
- Tests: 37 offline pytest + 1 network pytest (MediaPipe smoke), 4 Vitest, 1 Playwright
  (MediaPipe smoke in Chromium).
- `Makefile` (`make help`) and GitHub Actions CI (lint, types, unit tests, both smoke tests,
  production build).
- ADRs 001–004 in `docs/decisions/` (001 and 003 accepted, 002 and 004 proposed).
- `reports/phase0.md` (findings) and `reports/phase0_inventory.md` (generated numbers).

**How to verify**

```bash
make setup        # uv sync --locked + pnpm install --frozen-lockfile
make ci           # lint, typecheck, offline tests, models + both MediaPipe smoke tests, build
make inventory    # regenerates reports/phase0_inventory.* from Zenodo (~1 min, metadata only)
```

If `pnpm` is not on PATH: `make PNPM="npx -y pnpm@12.23.0" ci`. The local corepack is too old
for pnpm 12. Installing `npm i -g pnpm@12.23.0` also works.

**Measured numbers** (from `make inventory` and the smoke tests)

- Zenodo: 44 zips, 56.75 GB, 4,284 videos, 262 classes present (263 in the label map).
- Splits: INCLUDE 3,475 train+val / 817 test. INCLUDE-50 766 / 192. 0 train/test overlap
  within each benchmark.
- 8 split videos (class "Second (Number)") missing from Zenodo. 605 `.MOV`/`.MP4` mismatches.
- Cross-benchmark leakage risk: 146 INCLUDE-50 train+val videos are in INCLUDE test.
- MediaPipe 1.2.3 Holistic/Hand/Pose run in both Python and Chromium with identical model
  bytes.

**Open questions** (details in `reports/phase0.md`, "Open questions")

1. License: Zenodo says CC BY 4.0, CLAUDE.md says CC BY-NC-SA 4.0. Confirm.
2. Signer ids are not recoverable. Proposed: session-held-out split + email the authors.
3. Approve a video decoding library (opencv-contrib-python, already transitive) for Phase 1.
4. Approve `pyyaml` for experiment configs.
5. ADR 002: decide Holistic vs Hand+Pose with a browser benchmark at the start of Phase 1.
6. ADR 004: TensorBoard.
7. Kaggle setup (Python version, API token) needs your account.

## Phase 1: Data pipeline and keypoint extraction ⏳ pipeline ready; ADR 002 (b) rerun pending

Phase 0 decisions applied: CC BY 4.0 credit (CLAUDE.md section 6, ADR 003), "session-independent"
wording everywhere, leakage and 262/263 reporting rules (ADR 003), TensorBoard (ADR 004),
`opencv-contrib-python` + `pyyaml` pinned, Kaggle token paths gitignored.

**Pre-checks (all reproducible: `make samples check-video-metadata check-extractor`)**

| Check | Result | Where |
|---|---|---|
| License sources | Zenodo + official HF card: CC BY 4.0. GitHub: MIT (code only). Derived IEEE DataPort set says CC BY-NC-SA 4.0 | ADR 003 |
| 30 .MOV (+ 8 .MP4) decode | All H.264 1920×1080 at 25 fps constant. 0 rotated, 0 VFR, 0 mishandled by OpenCV (frames and timestamps exact). **PyAV not needed** | `reports/phase1_video_metadata.md` |
| Session spot-check (10 runs) | One run = one signer/setting: 10/10. The sitting continues into other classes: 9/9. Runs within a class differ: 10/10. **Sessions span categories**, so blocks must be cut across classes | ADR 005 |
| ADR 002 (a), 50 videos | Holistic: 0 L/R swaps vs 1.08 per 100 for Hand+Pose. Detection 85.8% vs 84.4% (not significant) | `reports/phase1_extractor_compare.md`, ADR 002 |
| ADR 002 (b), browser fps | **Waiting for Mukund's run** on his laptop | `/dev/extractor-bench` |
| Privacy | `@mediapipe/tasks-vision` 1.2.3 POSTs usage metrics to Google. Blocked by `connect-src 'self'` CSP, enforced by an e2e test | ADR 006 |

**How to verify**

```bash
make test lint typecheck                         # 54 pytest, 7 vitest
make PNPM="npx -y pnpm@12.23.0" e2e              # 2 Playwright tests incl. fake-camera benchmark
make samples check-video-metadata check-extractor   # ~1.1 GB of sampled videos, then both reports
```

**Open items before full extraction**

1. Mukund runs ADR 002 (b) and sends the JSON. Then the choice is made and approved.
2. Approve ADR 006 (CSP) and the proposed block-boundary procedure in ADR 005.
3. Disk: only 16 GB free on the laptop (it was 23 GB earlier the same day). Extraction stays
   one zip at a time (largest zip 1.85 GB), but keep at least 10 GB free.

**Approvals received 2026-11-24:** ADR 002 rule, ADR 005 (+ inferred-signer split), ADR 006, Kaggle CLI.

**Pipeline (built and tested; real run not started)**

- `make extract` (`sanket.pipeline.extract`): one zip at a time. Resumable md5-verified
  download → stream frames through a fresh extractor per video → `.npz` per video + one cached
  frame → log → delete video → delete zip. Refuses to start until `extractor` is set in
  `ml/configs/extract.yaml` (ADR 002), and refuses a dirty git tree. Aborts below 10 GB free
  and deletes its partial download.
- Stored layout is in `spec/keypoints.json` 0.2.0: pose 0–24 × (x,y,z,visibility), 21 × (x,y,z)
  per hand, presence flags, t_ms. Pose names are tested against MediaPipe's enum.
- `make upload KAGGLE_DATASET=user/slug`: private dataset, CC-BY-4.0, refuses incomplete or
  media-containing folders.
- `python -m sanket.data.report` → `reports/data.md`: class counts, lengths, detection rates,
  split sizes vs missing, errors, review list, sha256 duplicates.
- Determinism (acceptance) on a real INCLUDE-50 video: both extractors bit-identical across
  runs (`ml/tests/test_extraction_real.py`, network marker, runs in CI).
- Dry run on `Adjectives_8of8.zip` (63 videos, Holistic): 63 ok / 0 errors, 24.2 ms/frame,
  peak RSS 430 MB, download ≈2.6 MB/s. Outputs deleted afterwards.
- **Projected full run: ≈6 h download + ≈1.7 h compute ≈ 8 h. Output ≈200 MB, frame cache ≈46 MB.**

**Disk investigation (2026-11-24)**

- The 7 GB drop came mostly from **macOS swap**: 14 × 1 GB swap files created between
  10:00 and 12:00 (now 21.5 GB of swap), under memory pressure from builds, Playwright and the
  1080p comparison script, plus Chrome, VS Code and Ollama. Swap isn't ours to delete. It
  shrinks as pressure drops, and a reboot clears it.
- Ours, created today: sample videos 1.1 GB and scratch 0.56 GB (both **deleted**), tool caches
  (uv 0.8, pnpm 1.1, Playwright 0.6, npm 0.4 GB; kept, needed or shared). No stray `.part` files.
- Free space after cleanup: 21–24 GB (it moves with swap).

**ADR 002 measure (b), run 1 (2026-11-24): invalid** (Mukund: hand rate < 80% everywhere).
Investigation (2026-11-25, details and evidence in ADR 002):

- Hand+Pose's 9% / 0% is **not a code bug**. On identical frames, browser and Python MediaPipe
  give identical hand rates (88.0 / 68.7%), and the real bench page in the new file mode matches
  Python (89.4 vs 88.0%, 67.2 vs 68.7%). Cause: HandLandmarker needs its palm detector to find
  small hands in the whole frame (0 hands on a full 1080p INCLUDE frame, 1 on a crop, in both
  runtimes). Holistic finds hands from the pose. Run 1's live scene defeated the palm detector.
- New tests: `extractor-parity.spec.ts` (frame-by-frame Python vs browser on an INCLUDE-50
  video) and `extractor-bench-file.spec.ts` (real page, file mode). The fixture is built by
  `make parity-fixture`; INCLUDE frames stay in the gitignored cache.
- Bench: COOP/COEP (cross-origin isolated, asserted in e2e), INCLUDE-file and "both" modes,
  warm-up ≥ 8 s and ≥ 60 frames, first-frame times recorded, seeded random order over rounds,
  on-screen hand overlay.
- fps evidence (`make check-fps`): hand tracking holds down to 10 fps, and lost motion is flat
  (median 0.008 shoulder widths) from 20 to 12.5 fps. **Proposal: 15 fps rule** instead of 30
  (ADR 002), to be confirmed with accuracy in Phase 2.

**Approved 2026-11-25:**

- ADR 002 speed rule: ≥ 15 fps floor on mid-range devices, ≥ 20 fps with p95 ≤ 50 ms on the M3 Pro,
  judged on the faster delegate. The rule changed after run 1, justified by the frame-rate ablation
  (not by any benchmark result). The bench page now shows both bars (`meetsBar`, unit-tested).
- Speed is pass/fail only. A vs B is decided on quality (ADR 002, with scopes stated: swaps
  0 vs 1.08 per 100 over 50 videos; hand rate 85.8 vs 84.4% over 50, not significant, so not
  claimed. Single-video rates are not quoted).
- CLAUDE.md section 3: "≥ 15 fps end-to-end on a mid-range laptop (25 stretch); report measured
  fps and device name". Phase 5 acceptance and the Definition of Done follow it. The README must
  name the device next to every fps number.

**Open before Phase 5:** test the live app on at least one cheaper device (a friend's laptop or
an Android phone) and report fps with the device name.

**Next:** Mukund's benchmark rerun (file + camera). If A clears the M3 Pro bar, set
`extractor: holistic` in `ml/configs/extract.yaml`, commit, and start `make extract` (≈ 8 h).

**ADR 002 run 2 (2026-11-25, M3 Pro, valid):** camera mode, both extractors' GPU configs clear the
M3 Pro bar (A 30.0 / 29.2 fps, p95 34–36 ms). File mode (1920×1088 input): A fails both rounds
(17.0 / 16.5 fps), B fails round 2 (p95 51.6 ms). **Case 3 under the approved rule: neither clears
in both modes → Mukund decides** (options in ADR 002; recommended: re-run file mode at 640 px,
rule unchanged). Also found: first GPU frame of a session takes 9.4 s (warm up at load in Phase
5), and Chrome reports the file as 1920×1088 vs 1080 (Phase 4 parity must handle it).

**2026-11-25, items from Mukund's review:**

- ADR 002 run 3 setup fixed before the run: file copy at **854×480** (camera height, 16:9,
  1.33× the camera's pixels), rule unchanged.
- Aspect ratio: normalization step 1 (`sanket.keypoints.normalize`) converts to aspect-correct
  units with the **processed** frame size before shoulder-centring and scaling. Tests: the same
  body at 1920×1080, padded 1920×1088, 640×480 and 854×480 gives identical features; the wrong
  size is detected. Chrome on macOS delivers 1920×1088 for this 1080p file, with 8 padding rows
  at the bottom and content unmoved (verified against OpenCV). Each `.npz` now stores
  `frame_size` (as processed). Spec 0.3.0.
- ADR 007 (proposed): extract at **480 rows** (854×480). Native 1080p differs from 480-row
  keypoints by ≈0.010 shoulder widths (median), with detection unchanged. `extract_height: 480`
  is set in the config.
- CLAUDE.md: GPU warm-up at page load (Phase 5), true-frame-size/aspect rule (section 8).
- Fix: network retries with backoff for Zenodo Range fetches (a TLS handshake timeout killed
  one run).

**ADR 007 accepted (2026-11-25), plus matching downscales:** offline uses `cv2.INTER_AREA`. The
browser uses `createImageBitmap(..., resizeQuality: "high")`, the closest match (pixel MAE 0.29 in
both Chromium and Chrome; canvas paths differ between browsers). Shared size rule in the spec
(0.4.0; even width, halves round up), tested in both languages. Parity test 4 now has a 480-row
mode (each side downscales its own way): Holistic presence 96.4%, landmark median 0.00098 / p95
0.0070. The app must always feed MediaPipe 480-row frames (CLAUDE.md Phase 5).

**Signed-offset check (parity test 4, 2026-11-25):** mean browser − Python landmark offset, with a
moving-block bootstrap CI (shoulder widths). Holistic at 480 rows: x +0.00076 [+0.00007, +0.00141],
y −0.00171 [−0.00323, −0.00060]. **The CIs exclude zero, so this is flagged in ADR 007.** Size ≤ 0.0017
(≈ 0.6 mm), below tracking jitter. Partly a runtime effect (an x offset also appears on identical
pixels). One video only, so Phase 4 repeats it on several. Hand+Pose: no offset measured.

**ADR 002 run 3 (2026-11-25, M3 Pro, file at 854×480): case 3 again.** Holistic GPU: camera
30.0 fps (p95 34 ms) in both rounds. File 19.2 / 17.8 fps (p95 41 ms passes), failing on processed
fps only. Hand+Pose fails file mode too. Holistic CPU file rows are invalid (hand rate 0.71 vs
0.88 ± 0.15). The playback-based file mode couples processed fps to the 25 fps cadence (a step
over 40 ms skips a frame) and can stall. Options are in ADR 002 (recommended: pre-decoded,
back-to-back frames with the rule unchanged). Waiting on Mukund.

**ADR 002 decided (2026-11-25): Holistic, GPU in the browser.** The speed rule was revised after run 3
to judge speed on camera mode only (file-mode fps is limited by the playback clock). Evidence:
A GPU kept up with the 30 fps camera in all 4 camera rounds (450/450, 438/439, 450/450, 451/451;
p95 33.6–36.1 ms), and its per-frame p95 on the 854×480 file was 40.8 / 40.9 ms (< 50 ms). Config:
`extractor: holistic`, `extract_height: 480`. A back-to-back file-mode throughput test is noted as
a possible later improvement.

## Phase 2: Normalization, augmentation, baseline ⏳ started early (Mukund, 2026-11-25), in parallel with extraction

Built without the full data (synthetic inputs only). Nothing touches the running extraction:
separate `ml/.venv-train`, `uv run --no-sync`, `nice -n 19`, torch at 2 threads, and the
extraction config and pipeline modules are unchanged.

- **Features v1** (ADR 008, accepted with changes 2026-11-25): 197 features per frame (13 pose points incl. nose, eyes, mouth corners; both hands
  body-relative and hand-local, presence flags). Short-gap fill (≤ 3 frames) on raw landmarks,
  fixed T = 64 by timestamp, optional velocities. Python reference `sanket.keypoints.features`;
  TypeScript mirror `web/src/lib/inference/features.ts`.
- **Golden file** `spec/golden/features_v1.json` (synthetic): Python has no drift
  (`test_golden.py`), and **TypeScript equals Python to < 1e-9** with and without velocities
  (`features.test.ts`). Aspect and padding invariance are tested in both languages.
- **Augmentations** `sanket.augment.transforms`: rotation, anisotropic scale, time warp, temporal
  crop, frame drop, hand dropout, jitter, mirror (ablation, off). Tests **prove** that isotropic scale,
  translation and uniform time stretch are exact no-ops under our normalization (they're
  implemented as CLAUDE.md lists them, but they change nothing). Time transforms keep float
  timestamps (integer rounding broke the no-op).
- **BiGRU baseline + training loop** (`sanket.train`): AdamW, warmup + cosine, label smoothing,
  early stopping on val (never test), a checkpoint every epoch with atomic writes, TensorBoard,
  config and git SHA in the run dir. Tested on synthetic signs (`make test-train`, 4.7 s): learns
  (val ≥ 90%), same seed gives the same history, **an interrupted and resumed run gives
  bit-identical weights**, early stopping, val never augmented.
- Not done yet: swap correction (safety net), the real INCLUDE-50 run (needs extraction),
  CI job for the training env.

**ADR 008 accepted with changes (2026-11-25):** gap rule in milliseconds (`max_gap_ms` = 120,
(t_b − t_a)·k/(k+1) ≤ 120: 1 frame at 15 fps, 3 at 25/30 fps; tested in Python and TS). Eyes added →
13 pose points incl. nose, eyes and mouth corners, **197 features**. T = 64 is provisional until set
from `reports/data.md` (≈ p90 of lengths), resampling by timestamp. z is a Phase 3 ablation. The no-op
augmentations (isotropic scale, translation, uniform stretch) are removed from defaults and CLAUDE.md;
their tests remain as documentation. Golden file regenerated (4 clips incl. 15 fps); TS == Python to < 1e-9.

**2026-11-25 (later), while extraction runs:**

- **Hips dropped** from features (seated desk users vs standing INCLUDE signers). 11 pose points,
  **193 features**, shoulders are the body reference (ADR 008). Golden regenerated; TS == Python.
- **Phase 6 recorder** at `/dev/record` (docs and consent form in `tools/record/`). It is in the web app so it
  uses the app's exact path: 480-row downscale → Holistic (GPU, CPU fallback) → the stored layout.
  Keypoints only, consent screen before the camera starts, anonymous `P-XXXXXX` participant code,
  "no sign" clips, per-clip quality checks, local JSON file (`spec/recording_v1.json`). Python
  `sanket.data.recorded` validates the same rules and converts to `.npz` (gitignored). e2e: full
  consent → record → accept → save cycle, no foreign requests, and **frames reach MediaPipe
  unmirrored** (CLAUDE.md section 8). Vocabulary with display names: `spec/vocab_include50.json`.
- **CI `train` job**: CPU build of the pinned torch, mypy over torch code, training tests. The `ml`
  job type-checks everything else.
- **Evaluation** `sanket.evaluate` (top-1/top-5/per-class from the best-val checkpoint) and the
  **Kaggle notebook** `ml/notebooks/kaggle_include50_gru.ipynb` (thin, pinned commit, split-count
  checks, train → evaluate). Structure-tested.
- Open: how participants learn the signs without showing dataset videos (tools/record/README.md);
  the repo needs a GitHub remote for the notebook to clone.

## Demo track (2026-11-26): INCLUDE-50 → GRU → Transformer → ONNX → Live page → Vercel

Scope set by Mukund: INCLUDE-50 only; everything else goes under "Future work". Minor decisions are
logged here in one line each.

- Extraction switched to INCLUDE-50 only (`make extract-include50`): the 958 split videos pulled one by
  one from their zips by HTTP Range (CRC-checked), same `process_video` code as the full run, so the
  .npz files are identical (tested against a local zip). ~13 GB instead of 57 GB. The full 44-zip run
  (4 zips done) is stopped and marked in `_runs.jsonl`; its .npz files are kept.
- `make upload ONLY=include50` checks that every INCLUDE-50 split video has a .npz (no 44-zip requirement).
- Kaggle notebook: repo URL set, `GIT_SHA` defaults to `phase-1` (the resolved SHA is printed and saved in
  `git_sha.txt`), cell 5 stops unless the GPU is a T4, and the checks run via subprocess (IPython would
  substitute `{...}` in `!` lines).
- Paper consent form (`tools/record/CONSENT.md`) now matches the on-screen text: 18+, keypoints only,
  accuracy measurement only (so no fine-tuning on this data), private and never published, withdrawal by code.
- Repo public at github.com/octotat-bot/sanket; MIT license for code (dataset keeps CC BY 4.0).
- From 2026-11-26 all work is committed and pushed straight to `main` (Mukund's call); no branches or PRs unless asked.
- INCLUDE-50 extraction downloads 4 videos in parallel (Zenodo caps each connection at ~0.55 MB/s, measured; 3 parallel connections each kept that rate) while MediaPipe processes them in order (~1.3 s/video). Per-video code unchanged; network-failure test added.
- Transformer (`ml/src/sanket/models/transformer.py`, `configs/transformer_include50.yaml`): CLS token, learned positions, 4 pre-norm layers, d=128, 4 heads (570,292 params vs the GRU's 533,172; measured); same data/augmentations/schedule family as the GRU so the rows compare models. `model.arch` picks the class.
- ONNX export (`make export-onnx`): TorchScript exporter (`dynamo=False`, opset 17; the dynamo path would need onnxscript, a new dependency), dynamic batch, fixed T; dynamic int8 via onnxruntime; parity tests 1–2 on the test split → `reports/export_<name>.json`; `<name>.labels.json` carries labels + sha256 for the web app's label check.
- Parity test 4 gates on Holistic only (the extractor in use). Hand+Pose 480-row p95 measured 0.0134 on the Linux CI runner vs 0.01 tolerance (passed on the M3 Pro); it runs with `SANKET_PARITY_ALL=1`.
- **Live page** (`/`): camera → 480 rows → Holistic → spotter → features (golden-tested TS) → model worker → rejection → word, top-3 bars, history, performance panel; warm-up before the camera, tab-hidden pause, camera error states, vocabulary list, limitations, privacy and INCLUDE credit. ADR 009 (spotting, rejection, runtime). Fonts: Bricolage Grotesque (the word) + Atkinson Hyperlegible Next (legibility), self-hosted by next/font.
- Live e2e uses a tiny **untrained** fixture model (`web/tests/fixtures/model`, `sanket.export.fixture`) routed in place of `/models/include50.*`: page warms up, camera runs, no foreign requests, label-drift guard refuses a mismatched model. 6/6 on repeat locally; one earlier local run reported "camera in use" and didn't reproduce.
- Recorder e2e frame-count check lowered to ≥ 3 (the GPU-less CI runner recorded 6 frames in 3 s).
- Export fits a softmax temperature on INCLUDE-50 **val** (NLL grid search, tested to recover a known temperature) and writes it with the rejection thresholds into `<name>.labels.json`; the app uses it.
- Kaggle notebook renamed `ml/notebooks/kaggle_include50.ipynb`: trains the GRU baseline, then the Transformer, in one T4 session (both resumable), evaluates both on val and test, and deletes the code checkout so the output is only `runs/`.
- Vercel prep: `web/scripts/fetch-models.mjs` (prebuild) downloads the pinned .task files and fails the build on a sha256 mismatch (tested). The Live page now loads only the Holistic model (13.7 MB), not all three (31 MB).
- `make report` (`sanket.results`): results table with 95% bootstrap CIs (evaluate now saves per-video correctness) → `reports/latest.md` and the README block; `make collect-run` copies a run's small result files into `reports/runs/`. README rewritten for the demo (results, how it works, ADRs, limitations, reproduce, future work).
- Extraction complete 2026-11-26 11:40 (INCLUDE-50, 0 errors, nothing on the review list, no duplicates); INCLUDE-50 loads 689/77/192 with 0 missing. **T = 84** = p90 of INCLUDE-50 train lengths (spec 0.8.0, ADR 008).
- Model selection rule (fixed before any test number was seen): the exported model is the one with higher INCLUDE-50 **val** accuracy, ties broken by lower val loss. Val saturated for the GRU (77/77 at epoch 23), so the tie-break may decide.
- **Trained on the M3 Pro CPU** at 531a45f (Mukund's call: no Kaggle for the demo). GRU: early stop at epoch 38, best epoch 23; Transformer (572,852 params at T = 84): early stop at epoch 53, best epoch 28; ~3 s per epoch. Both 100% on val (77/77), so the tie-break picked the Transformer (val loss 0.088 vs 0.175). **INCLUDE-50 official test: Transformer 97.9% (188/192), GRU 98.4% (189/192)**; CIs and parity in `reports/latest.md`. No train/val/test overlap by key or sha256. Errors: boy→girl (both models), good→good morning, thank you→hot, big→house, fan→black.
- Export: fp32 2.40 MB, int8 0.80 MB, fp32-vs-int8 agreement 100%. Temperature not fitted: val has no errors, so the NLL optimum runs to the grid edge (0.236), which would make rejection never fire; the export now keeps T = 1 and says why.
- Gap: `train.py` records the commit but not whether the tree was dirty (only PROGRESS.md was, for the Transformer run).
- Live page end to end with the shipped model: an INCLUDE-50 **test** video (Bird, MVI_2988) fed as Chromium's fake camera is recognised as "Bird" (`web/tests/e2e/live-video.spec.ts`, skips without the local .y4m). Headless Chromium: 3.6 fps, tracker 266 ms/frame (software GPU, not representative), model 3.0 ms/sign on WebAssembly int8.
- **Reference-clip panel (dev only)** on the Live page: word picker + looping INCLUDE-50 **train** clip beside the camera, "INCLUDE (CC BY 4.0)" credit, optional mirror. `make reference-clips` pulls one train clip per word by HTTP Range (no full zips, fetched in parallel), transcodes to 854×480 H.264 (CRF 28, preset slow, no audio) into gitignored `ml/.cache/reference/`: **50 clips, 4.2 MB total (47–129 KB each)**; sources deleted. The panel is imported only when `NODE_ENV === "development"`; `live.spec.ts` scans the production build for its marker (none found) and checks `/dev/reference` is 404; `live-dev.spec.ts` (with `SANKET_DEV_SERVER=1` against `next dev -p 3100`) checks it plays.

### Live diagnosis (2026-11-26): "mostly not sure, often not detected"

- Debug panel now shows the spotter live (state, hands seen, raised, shoulders, speed vs thresholds) and the last 6 segments: end reason (incl. "too short, dropped"), frames, duration, and the model's top-3 with probabilities even when it says "not sure" (or "skipped, model busy").
- Recorder: "Words" setting (reproducible random subset; 10 × 2 takes for the diagnosis), "Seconds per clip" default 4 (p90 sign is 3.36 s), reference clips **mirrored by default** (recorded in the session file as `reference_mirrored`). Live reference panel also mirrored by default.
- `make eval-recorded SESSIONS=…` (`sanket.evaluate_recorded`): the shipped ONNX fp32 model on recorder clips with no spotter; variants recorded / mirrored / trimmed to the hands-visible span / trimmed+mirrored; accuracy, "not sure" rate, no-sign rejection. `make import-recordings` now takes relative paths.
- **Mirroring sensitivity, measured on INCLUDE-50 test (192 clips, shipped model): as is 97.9% top-1; left/right flipped 42.2% (top-5 49.0%).** On flipped clips 77% would still be accepted at 48.6% accuracy, so the threshold does not catch this. Trimming changes nothing on INCLUDE (hands always in view).

### Phase 4 verification on the INCLUDE-50 demo (2026-11-29)

- Added `make verify-shipped` to compare the two ONNX files served by the app against the local best-validation checkpoint. It checks model hashes, label order, input shape and coverage of the official test split. It also checks that the published overall and per-class accuracies reproduce. Run it after `make setup-train` with the extracted INCLUDE-50 keypoints and the trained run in `ml/runs/transformer_include50/`.
- All 192 test clips loaded. Maximum PyTorch–fp32 logit difference was 2.8610e-6 (limit 1e-4). The fp32 and int8 models agreed on 192/192 predictions (minimum 99%) and both recognized 188/192 words. The README and ADR 009 now match the 84-frame input in the spec and model metadata.
- `make test test-train` passed, including the shared Python and TypeScript preprocessing fixtures. For the extractor check, generate the fixture with `make parity-fixture`, build with `make build`, then run `cd web && pnpm exec playwright test extractor-parity.spec.ts --workers=1`. Chromium passed on native and 480-row frames. At 480 rows the hand-presence decisions agreed 96.39% of the time and the p95 hand landmark distance was 0.00697 in normalized image coordinates (limits 95% and 0.01).
- CI exercises export on synthetic models and runs the shared preprocessing and browser extractor checks. The full shipped-model replay runs locally because it reads the training checkpoint and extracted test keypoints.
- Phase 5 still needs a cheaper physical device's model name and measured live fps. The saved M3 Pro extractor runs and headless Chromium results measure different conditions.

### Phase 5 model latency (2026-11-29)

Mukund deferred the lower-cost device run. Its live FPS remains unmeasured.
The Live page now links to `/benchmark`, which uses the same worker, verified model files and
runtime selection. Each run times 100 seeded synthetic input windows, one at a time, after the
worker's three warm-up windows. It reports worker-side model latency. Camera capture, tracking,
feature generation and worker messaging are outside the timed interval.

On an Apple M3 Pro in foreground Chrome 158.0.8127.38, WebGPU fp32 measured 4.37 ms median
and 6.64 ms p95. WASM int8 measured 1.35 ms median and 3.74 ms p95. The saved run is in
`reports/bench/2026-11-29-model-latency.json`. To repeat, start the production build, open
`/benchmark`, enter the hardware model and run once with Automatic and once with WebAssembly.

Verification: web lint, type checking, production build and 51 unit tests passed. The benchmark
Playwright test ran the shipped WASM model. The Live-page fake-camera test recognized Bird from
the held-out dataset clip. Real-webcam accuracy and lower-cost device throughput remain open.

`make report` now writes the saved classifier timing rows into both the README and
`reports/latest.md`, including the device, browser, model file and sample count. The report
test covers the absence of timings and excludes extractor-only runs. The offline ML suite
passed (145 tests), and regenerating twice produced byte-identical outputs.

### Phase 5 live throughput and portfolio evidence (2026-12-08)

The new `/benchmark/live` page times the production camera, tracker, spotter and worker together. It counts processed frames and completed classifier decisions over wall time, after warm-up. Interrupted and empty runs produce no result. The measurement JSON contains device information and counts. See [ADR 010](docs/decisions/010-live-throughput.md).

On a MacBook Pro (Apple M3 Pro), foreground Chrome 158.0.8127.108 processed 683 frames in 30.01 seconds with five completed predictions, **22.8 fps**. Input was the held-out INCLUDE-50 Bird clip looping through a virtual camera. The test waited for the word Bird before starting the timer. The GPU tracker and WebGPU classifier were active. This measures replay throughput. Physical-webcam throughput on a mid-range laptop and real-webcam accuracy remain open. Mukund previously deferred the lower-cost device run.

To reproduce with the production build on a machine with Chrome installed:

```bash
make setup models parity-fixture build
cd web
SANKET_BENCH_DEVICE="<your hardware model>" SANKET_BENCH_OUTPUT="$PWD/replay.json" pnpm exec playwright test live-benchmark.spec.ts --workers=1
```

The fixture target generates the virtual-camera input from the same held-out frames as the extractor parity test. CI now generates this input before Playwright runs the Live-page recognition test. The [saved run](reports/bench/2026-12-08-live-throughput.json) feeds `make report`. [Resume and portfolio copy](docs/portfolio.md) uses the official test result and named-device measurements.

Phase 5 is awaiting Mukund's review. Phase 6 requires consented participant recordings and an untouched evaluation set.

**Camera recovery and verification (2026-12-09).** Live retries a temporary `NotReadableError` once. It releases a stream if the user leaves during startup. Playwright exercised successful recovery, persistent busy, missing camera and denied permission, and checked outgoing requests for uploads. To repeat these checks, run `cd web && pnpm exec playwright test live.spec.ts --workers=1` after building.

The offline Python suite passed 146 tests, the training suite passed 16, and the web unit suite passed 51. Lint, type checks and the production build passed. `make verify-shipped` reproduced 188/192 correct predictions and 192/192 fp32–int8 agreement. `make report` reproduced both Markdown outputs byte-for-byte.

**Software-rendered browser follow-up.** The first Linux CI run completed the Python and training jobs but timed out waiting for Bird on both Live routes. On the M3 Pro, headless Chromium reported SwiftShader while foreground Chrome reported the Apple GPU. Live and the keypoint recorder now prefer CPU tracking on explicitly software-rendered WebGL. The held-out clip produced Bird locally with the CPU tracker and the shipped WASM classifier. The spotter thresholds, feature spec, models and official accuracy results are unchanged. The production build, lint and 56 web unit tests passed. Use `cd web && pnpm exec playwright test live-video.spec.ts live-benchmark.spec.ts` after `make parity-fixture build` to exercise both replay paths. See [ADR 009](docs/decisions/009-live-spotting-rejection-runtime.md).

### Phase 6 evaluation pipeline (2026-12-09)

Mukund approved the remaining phases together and kept the lower-cost device run deferred. The private recorder is ready. Save consented participant JSONs in the gitignored `data/realworld/inbox/`. `make real-world-report` checks consent text and extractor compatibility, deduplicates partial saves, evaluates the frozen classifier on original clips and regenerates the public aggregate results. It emits no participant identifiers. The consent limits these recordings to evaluation. The pooled-report test passes with synthetic sessions. Real recordings and failure analysis remain pending. See [real-world evaluation](reports/real_world.md).

### Phase 7 demo app (2026-12-09)

Live, Practice, Dictionary, Model card and Benchmark now share navigation. `make skeletons` regenerates one timed 2D animation per INCLUDE-50 word exclusively from training clips. The reference provenance test validates every shipped animation. Dictionary supports search, category filtering, mirror and pause. Practice evaluates attempts through the Live model, displays feedback and stores a streak locally. The model-card page reads committed evaluation files, including actual confusion pairs and webcam-measurement status. [ADR 011](docs/decisions/011-practice-references.md) records the choices.

A held-out Bird clip exercised dictionary → practice → camera → accepted match → streak after reload. The mobile viewport, reduced-motion and empty-search test passed. Phase 6 participant collection and physical-device measurements remain open.

### Phase 8 portfolio release (2026-12-09)

The INCLUDE-50 demo is [live on Vercel Hobby](https://sanket-isl-psi.vercel.app). The repository includes the [two-minute skeleton-only walkthrough](docs/media/walkthrough.mp4), [model card](docs/model-card.md), [engineering write-up](docs/writeup.md) and [résumé bullets](docs/portfolio.md). The README links to the app and the generated measurements. `make record-page` serves the private recorder and training references on loopback.

[Release verification](reports/release.md) documents the browser matrix, remaining physical-device gaps and reproduction commands. The 30-minute replay remained within its memory bound. Lighthouse accessibility scored 100 on the five main pages. Live mobile performance scored 71 under simulated throttling. Public webcam accuracy awaits Mukund's consented recordings. The agreed INCLUDE-50 demo scope leaves the full-vocabulary model, session and inferred-signer evaluations and feature ablations as future work.
