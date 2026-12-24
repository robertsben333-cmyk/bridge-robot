# run.sh NAME A N : N boards from A over 4 workers, options (comp=0,...)
mkdir -p uit; s=$(( $3 / 4 )); for w in 0 1 2 3; do RDD_MSOLVER_THREADS=1 OMP_NUM_THREADS=1 python3 match.py play $(( $2 + w*s )) $(( $2 + (w+1)*s )) uit/$1.$w.pkl $4 > uit/$1.$w.log 2>&1 & done; wait; tail -qn 2 uit/$1.?.log | grep -i error; python3 match.py score uit/$1.?.pkl
