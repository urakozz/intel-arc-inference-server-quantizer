# Quantising a model

This page covers what the recipes need, the command for each model, what a run writes, and how an export is checked.

- [Requirements](#requirements)
- [The export format](#the-export-format)
- [Running a recipe](#running-a-recipe)
- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [Qwen3.8-27B](#qwen38-27b)
- [Drafters: DFlash 2 and DSpine](#drafters-dflash-2-and-dspine)
- [d1-Omni-2B and d1-2B](#d1-omni-2b-and-d1-2b)
- [Checking an export](#checking-an-export)
- [AutoRound version](#autoround-version)

## Requirements

| | |
|---|---|
| System | Linux with systemd (a run is capped in memory through `systemd-run --user --scope`) and git |
| Card | one Intel Arc Pro card with 32 GB; d1 runs on the CPU by default |
| Python | 3.11 or newer, a virtual environment with PyTorch for XPU, `transformers`, `accelerate`, `datasets`, `py-cpuinfo` and `pydantic` |
| AutoRound | a local git clone, see [AutoRound version](#autoround-version) |
| Models and data | in the Hugging Face cache before a run starts; the recipes work offline |

`B70_DATA` names the directory that holds runs, logs and scratch files. The recipes for Qwen4-35B-A3B, Qwen3.8-Flash-Next, the
drafters and d1 stop without it.

Calibration for the large models uses [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct),
rendered with the model's own chat template. All 50 parquet shards (6.4 GB) must be in the cache:

```sh
hf download nvidia/OpenCodeInstruct --repo-type dataset
```

Memory and disk each recipe needs:

| Recipe | Free RAM | Free disk |
|---|---|---|
| Qwen4-35B-A3B | 64 GB to start, capped at 100 GB | 150 GB for the run, 45 GB on a fast SSD |
| Qwen3.8-Flash-Next | 100 GB to start, capped at 115 GB | 300 GB for the run, 110 GB on a fast SSD |
| Qwen3.8-27B, `rtn` | 64 GB | the export |
| Drafters | 40 GB to start, capped at 64 GB; 20 GB for Qwen4-35B-A3B's | 20 GB; 8 GB for Qwen4-35B-A3B's |
| d1 | 64 GB | the export |

A recipe checks these before it starts and refuses with the figure that is missing.

## The export format

The int4 exports are GPTQ-format safetensors (`auto_round:auto_gptq`), symmetric, one scale for each group of 64 weights:

| Tensor | Type and shape | Meaning |
|---|---|---|
| `<linear>.qweight` | I32 [K/8][N] | eight 4-bit codes a word |
| `<linear>.scales` | F16 [K/64][N] | the group's scale |
| `<linear>.qzeros` | I32 [K/64][N/8] | the zero point 8 in every field: each word is `0x77777777` |

A weight is `(code - 8) * scale`. Routers, norms, embeddings and vision towers stay in bf16. The int8 export of
Qwen4-35B-A3B has the same layout with 8-bit codes, and the int3 experts of Qwen3.8-Flash-Next with 3-bit codes.

Two exports carry more than linears:

- **The n-gram table** of Qwen4-35B-A3B and Qwen3.8-Flash-Next is stored in int8, one scale a row, in `ple-int8/`. The
  server reads the table only from there.
- **d1** is one file, `d1-w8a8.safetensors`, in the server's own layout: see [d1-Omni-2B and d1-2B](#d1-omni-2b-and-d1-2b).

## Running a recipe

The recipes for Qwen4-35B-A3B, Qwen3.8-Flash-Next, the drafters and d1 share the same commands:

| Command | What it does |
|---|---|
| `start` | checks inputs, memory and disk, then runs in the background; on an unfinished run it resumes |
| `status` | finished stages, progress and the result |
| `stop` | ends the run; `start` continues it |
| `run [--only S \| --from S]` | the stages in the foreground, or one stage, or from one stage on |

The Qwen4-35B-A3B commands take `rtn` or `tuned` after the command's name.

A run is a sequence of stages. A finished stage leaves `.done-<stage>` in the run directory, and a rerun skips it. AutoRound
saves its state after every decoder block of Qwen4-35B-A3B and Qwen3.8-Flash-Next, so a stopped run continues at the first
unfinished block. The last line of a run says `OK` with the export's path, or `FAIL`, and is also in the file `RESULT`.

Settings are environment variables. The ones every recipe reads:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | the recipe's model | a Hugging Face id in the cache or a snapshot directory |
| `OUT` | a dated directory under `QUANT_ROOT` | the run directory |
| `QUANT_ROOT` | `$B70_DATA/quant`; `$B70_DATA/hdd/quant` for Qwen4-35B-A3B | where runs are written |
| `CARD` | `1` | the card to use, counted from 0; on a machine with one card set `CARD=0` |
| `B70_CARD_RUN` | unset | a wrapper that reserves the card, called as `<wrapper> <card> -- <command>` |
| `ITERS`, `NSAMPLES`, `SEQLEN`, `BATCH` | 200, 128, 2048, 8 | tuning steps a block, calibration samples, tokens a sample, samples a step |
| `VENVPY` | `~/auto-round/.venv/bin/python` | the Python to run AutoRound with |

For the drafters `MODEL` is a short name instead, and `DRAFTER` and `TARGET` name the checkpoints. Each script's header lists
the rest.

## Qwen4-35B-A3B

```sh
tools/quantize/quantize_qwen4.sh dry-run        # checks every input, quantises nothing
tools/quantize/quantize_qwen4.sh start tuned    # AutoRound tuning on the calibration data
tools/quantize/quantize_qwen4.sh status tuned
```

`start rtn` rounds to the nearest code without calibration data. `BITS=8` makes the W8A16 export with either.

The recipe needs transformers 5.26 and looks for the original (`Qwen/Qwen4-35B-A3B`, 113.6 GB) in `HF_HUB`, by default
`$B70_DATA/hdd/hf-hub`

| Stage | What it does |
|---|---|
| `quant` | quantises the experts, the attention and the gated-delta projections, block by block |
| `scales` | stores every scale in f16 |
| `bf16` | checks that every tensor left in bf16 equals the original's bytes |
| `files` | adds the tokenizer, processor and remote-code files |
| `ple` | writes the int8 n-gram table to `ple-int8/` (20.8 GB) |
| `drop` | removes the bf16 n-gram shards (41 GB); the W8A16 export keeps them |
| `check` | checks the export and writes how it was made to its README |

The int4 export is about 41 GB, the W8A16 export 101.7 GB. While `quant` runs, the n-gram table is a 41 GB file in `PLE_DIR`
(`$B70_DATA/scratch/qwen4-35b-a3b-ple`), which belongs on a fast SSD and can be removed after the run.

`quantize_qwen4.sh mtp <run or export directory>` replaces only the MTP head's weights, for an original whose head has changed.

## Qwen3.8-Flash-Next

```sh
tools/quantize/quantize_qwen4exp.sh check-download    # is the original complete?
tools/quantize/quantize_qwen4exp.sh start
tools/quantize/quantize_qwen4exp.sh status
```

`check-download --sha` also verifies the checksums. `selftest` runs the whole recipe on a small random model.

| Stage | What it does |
|---|---|
| `quant` | quantises the experts, the attention and the gated-delta projections, block by block; about two days on one card |
| `scales` | stores every scale in f16 |
| `bf16` | checks that every tensor left in bf16 equals the original's bytes |
| `ple` | writes the int8 n-gram table (51.8 GB) |
| `check` | checks the export and the table, and writes how it was made to its README |
| `drop` | removes the bf16 n-gram shards (102 GB) |

The original (`Qwen/Qwen3.8-Flash-Next`) is 360 GB. While `quant` runs, the n-gram table is a 102 GB file in `PLE_DIR`
(`$B70_DATA/scratch/flash-next-ple`), which belongs on a fast SSD and can be removed after the run. `HEAD=int4` also
quantises the output head; by default it stays in bf16 and the server builds its int8 head at load.

The export with int3 experts, the one the server's documentation uses, is made from the int4 export and the original:

```sh
export OUT=$B70_DATA/quant/flash-next-int3
for stage in calib quant package check; do
  tools/quantize/quantize_qwen4exp.sh int3 run --only $stage || break
done
```

It quantises the experts with GPTQ after a Hadamard rotation of their inputs, and copies every other tensor of the int4 export
unchanged; the result is in `$OUT/export`. `EXPORT` names the int4 export, by default the one in the Hugging Face cache.
Besides OpenCodeInstruct the recipe calibrates on
[NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1).

## Qwen3.8-27B

```sh
bash tools/quantize_qwen38_tuned.sh    # AutoRound tuning on the calibration data
bash tools/quantize_qwen38_rtn.sh      # round to nearest, no calibration data
```

Both run in the foreground, quantise the output head too, and refuse an export that fails the check. `OUT` is the output
directory (`~/models/qwen38-27b-w4g64-tuned` or `-rtn`), `DEVICE` the card (default 1), `DATASET` the tuned recipe's
calibration set, and `EXTRA` adds AutoRound flags. The `rtn` recipe holds the whole bf16 model in RAM; `RTN_MIN_RAM_GB` sets
the free memory it asks for.

## Drafters: DFlash 2 and DSpine

A drafter is tuned on the hidden states its target model produces, so this recipe runs the server's own programs:
`B70_ENGINE` names a built checkout of the server (default: `../intel-arc-inference-server`), or `DECODE` and `PROBE` name the
two programs.

```sh
MODEL=qwen4 tools/quantize/quantize_dflash.sh start
MODEL=qwen4 tools/quantize/quantize_dflash.sh status
```

| `MODEL` | Drafter | Target |
|---|---|---|
| `qwen` (default) | `z-lab/Qwen3.8-27B-DFlash2` | Qwen3.8-27B |
| `dspine` | `tencent/Qwen3.8-27B-DSpine-b16` | Qwen3.8-27B |
| `qwen4` | `incoai/Qwen4-35B-A3B-DFlash2` | Qwen4-35B-A3B |
| `inkling` | `incoai/Inkling-2-Mini-DFlash2` | Inkling 2 Mini |

| Stage | What it does |
|---|---|
| `sources` | takes the calibration requests from recorded sessions (`RECORDINGS`, a list of directories) |
| `taps` | runs the target on each request and stores the hidden states the drafter reads (about 8 GB) |
| `quant` | tunes the drafter with AutoRound |
| `export` | writes the checkpoint, its recipe and its README |
| `check` | checks the export against the original drafter |

`dry-run` checks the inputs, and `selftest` runs the recipe on a small random drafter.

## d1-Omni-2B and d1-2B

```sh
tools/quantize/quantize_d1.sh start                             # LiquidAI/d1-Omni-2B
MODEL=LiquidAI/d1-2B tools/quantize/quantize_d1.sh start         # LiquidAI/d1-2B
```

The result is `d1-w8a8.safetensors`, which the server loads for the W8A8 pass beside the original bf16 checkpoint. The recipe
needs transformers 5.19.0 (`tools/oracle/d1_requirements.txt`) in `VENVPY`, by default `$B70_DATA/venvs/d1/bin/python`. It
runs on the CPU; `DEVICE=xpu` runs it on a card. The calibration set is generated: requests over JSON and text states with 1 to
16 questions of every type d1 answers. `quantize_d1.sh calib` prints its summary.

Each linear's input is rotated by a Hadamard matrix with random signs, which spreads outliers before the int8 rounding. The
server applies the same rotation to the activations. For each linear the file holds:

| Tensor | Type and shape | Meaning |
|---|---|---|
| `<linear>.w8` | I8 [K/4][N][4] | the rotated weights, K and N padded to a multiple of 1024 |
| `<linear>.ws` | F32 [N] | one scale for each output channel |

The JSON header under the `b70` key names the source repository and revision, the rotation, the AutoRound version and the
calibration set's checksum. The server refuses a file made from another model.

## Checking an export

`check_gptq_export.py` applies the server's loading rules to an export without loading it. Every recipe runs it last:

```sh
python3 tools/quantize/check_gptq_export.py <export> --lm-head keep --source <original> --skip-prefix model.visual.
```

| Option | Meaning |
|---|---|
| `--lm-head quant` or `keep` | the output head must be quantised, or must be left in bf16 |
| `--source DIR` | every linear of the original must be quantised, or listed as left out in the export's config |
| `--skip-prefix P` | leaves the original's tensors under `P` out of that comparison, such as a vision tower |
| `--bits 3` or `8` | an export with int3 experts, or an int8 one |
| `--dflash` | a drafter |

It checks the tensor names, types and shapes, that every scale is finite, that every zero point is the symmetric one, and that
the config describes the tensors. d1 has its own check, `tools/quantize/d1/d1_w8a8.py check`, which the recipe runs.

## AutoRound version

The recipes build [AutoRound](https://github.com/intel/auto-round) from a local clone, beside the virtual environment and
without changing it:

| Variable | Default | Meaning |
|---|---|---|
| `AR_REPO` | `~/auto-round` | the clone |
| `AR_REF` | `local-patches-v2` | the branch to build; `AR_REF=main` builds upstream's |
| `AR_COMMIT` | the branch's newest commit | one exact commit |

A run keeps the commit it started with, in the file `ar_commit`, and refuses to resume on another: set `AR_COMMIT` to the
recorded one. The export's README records the commit.
