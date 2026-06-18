# Ad hoc 512 damage-ratio plots (soft / calibrated variants).

submit_default_paths

submit_log_header "PLOT: ADHOC 512 DAMAGE-RATIO (CACHE + OPTIONAL RECOMPUTE)"

"${PYTHON_EXE}" ml/adhoc_plot_damage_ratio_512.py "$@"

if [ "${ADHOC_RECOMPUTE:-0}" = "1" ]; then
  "${PYTHON_EXE}" ml/adhoc_plot_damage_ratio_512.py --recompute --dual-plot --device "${DEVICE}" "$@"
fi
