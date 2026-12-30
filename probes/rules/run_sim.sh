# sh run_sim.sh <ax-tinyc> <axrun> <rows> <inputs> <outputs> <fp32>: the same steps as on the chip.
set -e
cd "$(dirname "$0")"; d=${AXRULES:-/tmp/axrules}/m$3_$4_$5_$6; cores=4; [ "$5" -le 384 ] && cores=1
python3 check_matmul.py make $d $3 $4 $5 $6
"$1" build matmul_bf16.axk $d/k.axmodel -D n_cores=$cores -D batch=$3 -D inputs=$4 -D outputs=$5 -D rows=$3 -D fp32_inputs=$6 -D fp32_results=$6 >/dev/null
"$2" $d/k.axmodel $d >/dev/null
python3 check_matmul.py check $d $3 $4 $5 $6 sim_
