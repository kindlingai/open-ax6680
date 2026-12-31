# sh run_heads.sh <ax-tinyc> <axrun> [<case>...]: the same steps as on the chip.
set -e
cd "$(dirname "$0")"; tinyc=$1 run=$2; shift 2
for c in ${@:-append_1 append_64 rope_1 rope_64 attention_1 attention_9 attention_64}; do
    d=${AXRULES:-/tmp/axrules}/$c
    python3 check_heads.py make $d $c
    cp rope.axk append.axk attention.axk ids.axk $d/
    "$tinyc" build $d/$(cat $d/kernel).axk $d/k.axmodel $(cat $d/defines) >/dev/null
    "$run" $d/k.axmodel $d >/dev/null
    python3 check_heads.py check $d $c sim_
done
