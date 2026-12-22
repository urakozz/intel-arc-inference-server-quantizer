#!/usr/bin/env bash
# One command: quantize Qwen3.8-27B optimally for the Intel Arc B70 engine.
# Mode: rtn (plain round-to-nearest, no calibration)
#
# Recipe:
#   - auto-round = the latest of our clone (tools/quantize/ar_latest.sh: branch
#     local-patches-v2 of ~/auto-round, intel/auto-round main + our local
#     commits), with --disable_low_cpu_mem_usage: with the default
#     low_cpu_mem_usage the RTN (zero-shot) loop quantises lm_head as a
#     "remaining layer" but never packs it, and the export ships the plain
#     lm_head.weight while config.json's extra_config declares lm_head bits 4
#     (seen on 0.17.0 and still on 0.18.0, 3ae68f72, 2026-12-22;
#     tools/quantize/README.md, "AutoRound version"). The flag's price: the
#     whole bf16 model in RAM (~54 GB for the 27B), so the script refuses below
#     RTN_MIN_RAM_GB (64) of available memory. The checker below refuses an
#     export whose lm_head is not packed either way.
#   - W4A16, group_size 64, symmetric  -> matches the b70 kernels' g64 tiles
#     and the dequant contract w = (q-8)*scale, qzeros 0x77777777.
#   - --quant_lm_head + format auto_round:auto_gptq -> int4 lm_head, the
#     single biggest remaining perf item (2.54 GB -> 0.68 GB read per token).
#   - Note on XMX: W4A16-g64 IS the optimal decode format for the B70
#     (decode is bandwidth-bound). XMX/MXFP4 only matters for compute-bound
#     prefill later; same checkpoint, no format change needed.
#   - The export is refused unless tools/quantize/check_gptq_export.py (the
#     engine loader's rules) passes, and README.md in the export records the
#     auto-round version and commit.
#
# Usage (on the GPU machine, from the repo):  bash tools/quantize_qwen38_rtn.sh
#   overridables: MODEL, OUT, DEVICE (default 1 = second B70), VENVPY,
#                 AR_REPO (the clone, ~/auto-round), AR_REF (its branch), AR_COMMIT (exactly that commit),
#                 RTN_MIN_RAM_GB (64), EXTRA (more auto_round flags; recorded in the README)
set -euo pipefail

# --- expected console noise (harmless, do not chase) ------------------------
echo "NOTE: two messages you may see and can ignore:"
echo "  1) '[transformers] The fast path is not available ... fla / causal-conv1d'"
echo "     Expected on XPU: those fused GDN kernels are CUDA-oriented"
echo "     (causal-conv1d has no XPU build). transformers falls back to the"
echo "     pure-torch path - quantization math is IDENTICAL, tuned runs are"
echo "     just somewhat slower. Nothing to install."
echo "  2) 'Download complete: ... 0.00B' - the model resolved from the local"
echo "     HF cache; zero bytes were downloaded. Cosmetic progress-bar artifact."

HERE="$(cd "$(dirname "$0")" && pwd)"
CHECK="$HERE/quantize/check_gptq_export.py"
[ -f "$CHECK" ] || { echo "missing $CHECK - run this script from the repo tree" >&2; exit 2; }
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
DEVICE="${DEVICE:-1}"
VENVPY="${VENVPY:-$HOME/auto-round/.venv/bin/python}"   # torch-2.13+xpu venv; NOT modified
OUT="${OUT:-$HOME/models/qwen38-27b-w4g64-rtn}"
MODE_FLAGS="--iters 0 --disable_opt_rtn --disable_low_cpu_mem_usage"   # RTN: minutes, format-identical, lower accuracy

# --- RAM: --disable_low_cpu_mem_usage holds the whole bf16 model -------------
if [ -r /proc/meminfo ]; then
  avail=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  [ "$avail" -ge "${RTN_MIN_RAM_GB:-64}" ] || {
    echo "only ${avail} GB available; RTN holds the whole bf16 model (~54 GB for the 27B)." >&2
    echo "Free memory, or set RTN_MIN_RAM_GB lower for a smaller MODEL." >&2; exit 2; }
fi

# --- the latest auto-round of our clone, beside the venv (built once a commit); cd /tmp
. "$HERE/quantize/ar_latest.sh"
ar_resolve || exit 2
. "$HERE/quantize/ar_pin.sh"

# --- quantize (from /tmp, so no source checkout is on sys.path) -------------
PYTHONPATH="$PKG" "$VENVPY" -m auto_round "$MODEL" \
  --scheme W4A16 --group_size 64 --quant_lm_head \
  --format "auto_round:auto_gptq" \
  $MODE_FLAGS ${EXTRA:-} \
  --device "$DEVICE" --low_gpu_mem_usage \
  --output_dir "$OUT"

# --- verify: refuse to succeed unless the artifact is B70-ready -------------
"$VENVPY" "$CHECK" "$OUT" --group 64 --lm-head quant

# --- provenance: the export's README records what made it -------------------
D="$(dirname "$(find "$OUT" -name config.json | head -n 1)")"
cat >> "$D/README.md" <<EOF

## Quantisation provenance

- tool: auto-round at \`$AR_COMMIT\` (our fork, branch \`$AR_REF\`: intel/auto-round main \`$AR_BASE\` + our local commits; version string $(PYTHONPATH="$PKG" "$VENVPY" -c 'import auto_round; print(auto_round.__version__)'))
- recipe: \`tools/quantize_qwen38_rtn.sh\` - \`--scheme W4A16 --group_size 64 --quant_lm_head
  --format auto_round:auto_gptq $MODE_FLAGS --low_gpu_mem_usage ${EXTRA:-}\`
- source: \`$MODEL\`; made $(date -u +%Y-%m-%dT%H:%MZ)
- checked by \`tools/quantize/check_gptq_export.py\`: int4 g64 sym, lm_head packed, qzeros 0x77777777
EOF
echo "provenance -> $D/README.md"
