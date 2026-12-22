# intel-arc-inference-server-quantizer

The quantisation recipes for [intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server), the
inference server for Intel Arc Pro B70, B65 and B60 cards. Each script turns an original checkpoint into an export the
server loads, checks the result against the server's loading rules, and records in the export how it was made.

The ready-made exports are on [Hugging Face](https://huggingface.co/urakozz). To run a model, download one of those: this
repository is for making an export yourself.

| Model | Script | Export |
|---|---|---|
| Qwen4-35B-A3B | `tools/quantize/quantize_qwen4.sh` | int4 weights (W4A16), or int8 with `BITS=8` (W8A16) |
| Qwen3.8-Flash-Next | `tools/quantize/quantize_qwen4exp.sh` | int4 weights, or int4 with int3 experts (`int3 run`) |
| Qwen3.8-27B | `tools/quantize_qwen38_tuned.sh`, `tools/quantize_qwen38_rtn.sh` | int4 weights (W4A16) |
| DFlash 2 and DSpine drafters | `tools/quantize/quantize_dflash.sh` | int4 weights (W4A16) |
| d1-Omni-2B, d1-2B | `tools/quantize/quantize_d1.sh` | int8 weights and activations (W8A8) |

[tools/quantize/README.md](tools/quantize/README.md) is the guide: requirements, commands, disk and memory needs, output and
checks.

## Layout

- `tools/quantize/`: the recipes, one folder a model family, and `check_gptq_export.py`, the export check.
- `tools/oracle/`: the CPU reference models the recipes calibrate and check with.

Run every script from the root of this repository.

## Licence

AGPL-3.0-only, or a commercial licence: the same terms as the server, see [LICENSING.md](LICENSING.md). The models you
make with these scripts are not covered by it: they carry the licence of the model they come from.
