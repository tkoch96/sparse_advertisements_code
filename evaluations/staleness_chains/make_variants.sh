#!/bin/bash
# OVH ratio pools under different noise treatments, from the cached daily p95 table (no pickle needed)
cd ~/onnet && P=~/onnet/venv312/bin/python; D=~/onnet/runs/ovh/ovh_daily_p95.csv.gz; O=~/onnet/runs/ovh
run() { tag=$1; shift; $P ovh_link_drift.py --from-daily $D --out $O --no-plot --dump-ratios --tag _$tag "$@" > $O/variant_$tag.log 2>&1 && echo "ok $tag" || echo "FAIL $tag"; }
run raw1 --smooth 1 &
run mean3 --smooth 3 &
run median3 --smooth 3 --filter median &
run deseason --smooth 1 --deseason &
run deseason_p3 --smooth 1 --deseason --persist 3 &
wait
ls -la $O/*.npz
for t in raw1 mean3 median3 deseason deseason_p3 smooth7; do echo "== $t"; grep -E "^(all),(1|3|7|30)," -n $O/ovh_link_drift_$t.csv 2>/dev/null | head -0; $P - <<PY
import csv
for r in csv.DictReader(open('$O/ovh_link_drift_$t.csv')):
    if r['role']=='all' and r['variant']=='raw' and r['horizon_days'] in ('1','3','7','30'):
        print('  h=%3s  |move| median %5.1f%%  p90 %5.1f%%  share>25%% %4.1f%%' % (r['horizon_days'], 100*(2**float(r['abs_median'])-1), 100*(2**float(r['abs_q90'])-1), 100*float(r['share_beyond_25pct'])))
PY
done
