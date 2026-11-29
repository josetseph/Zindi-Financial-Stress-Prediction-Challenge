#!/usr/bin/env bash
# One command from raw data to our two final submissions (ADR-0009). Needs data/Train.csv and data/Test.csv
# (README -> "Getting the data") and uv. The finals are deterministic (no training randomness) and take seconds:
#   submissions/m69_probit7_snap15.csv  (public 0.744516, Zindi id BBT42gzf)
#   submissions/m68_probit7_test15.csv  (public 0.744426, Zindi id YeQaFr6P)
# ./reproduce.sh --all also rebuilds every earlier final (Stages 6-10 blends): about 8 h on 8 cores, fixed seeds and
# thread counts because torch results can depend on them.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen
mkdir -p submissions logs
uv run python src/structural.py --m69     # per-snapshot z and 15% intercept. OOF 0.74048
uv run python src/structural.py --m68     # all-row caps/z, one 15% test intercept, no row order
echo "Finals: submissions/m69_probit7_snap15.csv + submissions/m68_probit7_test15.csv"
[[ "${1:-}" == "--all" ]] || exit 0

run() { uv run python src/explore.py "$@" --force --jobs 1 >> "logs/reproduce.log" 2>&1; }
M="c2_ord_rsm_0.5= c2_ord_allnew_top150= a6_ft_l2= n2_k32= e4_t30_lr005="

# Final A (m61) members on 5 CV seeds, one seed per process, at most 4 at once
run n5_r20_plr64= --seed 42 --threads 1 &   # the original seed-42 run used 1 thread
run n4_rfe20= n4_t30_plr32= e4_rfe30= --seed 42 --threads 2 &   # only Final B needs these
wait
export -f run; export M
printf '%s\n' 42 43 44 45 46 | xargs -P 4 -I{} bash -c 'run $M --seed {} --threads 2'
printf '%s\n' 43 44 45 46 | xargs -P 4 -I{} bash -c 'run n5_r20_plr64= --seed {} --threads 2'

# Final A: 6-model blend per seed, averaged across seeds. Held-out seeds 45/46 0.73670, averaged OOF 0.73727
uv run python src/seedblend.py m61_blend6_5seed 42,43,44,45,46 c2_ord_rsm_0.5+c2_ord_allnew_top150+a6_ft_l2+n5_r20_plr64+n2_k32+e4_t30_lr005
# Final B: 6-model blend on seed 42 only. Nested 0.73676, public LB 0.740731
uv run python src/blend.py m60_blend6 x_c2_ord_rsm_0.5_s42 x_c2_ord_allnew_top150_s42 x_n4_rfe20_s42 x_n4_t30_plr32_s42 x_e4_rfe30_s42 x_n2_k32_s42

# Final C: five old members plus EBMs and EBM-taught nets on zero-aware features, per seed, averaged. Held-out seeds 45/46 +0.00144/+0.00127 over m61's recipe, averaged OOF 0.73854
export N="w_ebm_seg= v_sel30= u_seg= u_plr64="
printf '%s\n' 42 43 44 45 46 | xargs -P 4 -I{} bash -c 'run $N --seed {} --threads 2'
uv run python src/seedblend.py m64_blend9_5seed 42,43,44,45,46 c2_ord_rsm_0.5+c2_ord_allnew_top150+a6_ft_l2+n5_r20_plr64+n2_k32+w_ebm_seg+v_sel30+u_seg+u_plr64

# Final D: Final C's recipe on 10 CV seeds (adds 47-51). Averaged OOF 0.73859 (C: 0.73854), test corr with C 0.99998
printf '%s\n' 47 48 49 50 51 | xargs -P 4 -I{} bash -c 'run c2_ord_rsm_0.5= c2_ord_allnew_top150= a6_ft_l2= n2_k32= n5_r20_plr64= $N --seed {} --threads 2'
uv run python src/seedblend.py m65_blend9_10seed 42,43,44,45,46,47,48,49,50,51 c2_ord_rsm_0.5+c2_ord_allnew_top150+a6_ft_l2+n5_r20_plr64+n2_k32+w_ebm_seg+v_sel30+u_seg+u_plr64

# Final E (ADR-0009): structural 7-factor probit, seconds to run. OOF 0.74008
uv run python src/structural.py
uv run python src/structural.py --fixed   # m67: integer weights, sd 0.35. OOF 0.74024

echo "Earlier finals: m67_probit7_fixed.csv, m66_probit7.csv, m65_blend9_10seed.csv, m64_blend9_5seed.csv, m61_blend6_5seed.csv and m60_blend6.csv"
