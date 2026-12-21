# intel-arc-inference-server-quantizer

The quantizers that make the engine-ready model exports for
[intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server), the inference server for Intel
Arc Pro B70, B65 and B60 cards. Each export on Hugging Face under `urakozz/` was made with the scripts here; its
model card names the tag of this repo it came from.

| Script | Makes |
|---|---|
| `tools/quantize/quantize_qwen4.sh` | Qwen4-35B-A3B W4A16 g64 (AutoRound, GPTQ format) |
| `tools/quantize/quantize_qwen4exp.sh` | Qwen3.8-Flash-Next: int4 export, and the int3-experts export (`int3 run`: GPTQ on Hadamard-128-rotated experts) |
| `tools/quantize/quantize_dflash.sh` | the DFlash 2 and DSpine drafters W4A16 g64 |
| `tools/quantize/quantize_d1.sh` | d1-2B / d1-Omni-2B W8A8 |
| `tools/quantize/quantize_ripple.sh`, `quantize_nemotron.sh`, `quantize_nemochonk.sh` | the other models' exports |
| `tools/quantize_qwen38_rtn.sh`, `quantize_qwen38_tuned.sh`, `quantize_kolibri1.sh`, `quantize_bienenelfe11.sh` | older exports, kept to reproduce them |

`tools/quantize/README.md` is the full guide: the AutoRound pin and its local patch (`auto-round-local.patch`), the
venvs, the calibration data, each export's command and its checks (`check_gptq_export.py`).

## Layout

The paths are the engine repository's, so every script runs from this repository's root as it did there:

- `tools/quantize/` - the quantizers, one folder a model family.
- `tools/oracle/` - the CPU reference models the quantizers run their calibration and checks through (`*_ref.py`,
  `int8_sim.py`, `cpu_lock.py`, the tiny-checkpoint makers). They are copies of the engine's `tools/oracle` files of
  the same names.

The drafter calibration in `quantize_dflash.sh` runs the engine itself (`b70-decode`, `probe_dflash_iter`): set
`B70_ENGINE` to a built engine checkout (default: `../intel-arc-inference-server` beside this one), or `DECODE` and
`PROBE` to the two programs.

## Licence

AGPL-3.0-only, or a commercial licence: the same terms as the engine (`LICENSE`, `LICENSES/`).
