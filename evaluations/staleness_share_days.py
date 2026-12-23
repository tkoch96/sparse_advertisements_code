"""Share of OVH draws on which a strategy is >= THR% (of OPP's fresh value) worse than its own day 0,
at given horizons. usage: share_days.py <root> <prefix> <thr> <horizons e.g. 3,9> <units ug,ingress>"""
import csv, sys, os
root, pref = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]); HS = [int(x) for x in sys.argv[4].split(',')]; units = sys.argv[5].split(',')
names = [('one_per_peering','OPP'),('sparse','SCULPTOR'),('painter','PAINTER'),('anyopt','AnyOpt'),('one_per_pop','Unicast'),('anycast','Anycast')]
objs = ['avg_latency','max_util','per_site_cost','frac_beyond_optimal','joint_priority','frozen_prefix']
for unit in units:
    print('\n== %s drift: %% of draws >= %g%% of OPP fresh value worse, at %s days' % (unit, thr, '/'.join(map(str, HS))))
    print('%-20s %s' % ('objective', ' '.join('%-11s' % n for _, n in names)))
    for obj in objs:
        fn = os.path.join(root, '%s%s_%s' % (pref, obj, unit), 'staleness.csv')
        if not os.path.exists(fn): continue
        rows = list(csv.DictReader(open(fn)))
        d0 = {r['strategy']: r for r in rows if r['horizon'] == '0'}
        try: opp0 = abs(float(d0['one_per_peering']['measured_objective']))
        except Exception: continue
        cells = []
        for k, n in names:
            out = []
            for h in HS:
                v = []
                for r in rows:
                    if r['strategy'] != k or int(r['horizon']) != h: continue
                    try: v.append(100*(float(r['measured_objective']) - float(d0[k]['measured_objective'])) / opp0)
                    except (ValueError, ZeroDivisionError): pass
                out.append('%.0f' % (100.0*sum(1 for x in v if x >= thr)/len(v)) if v else '-')
            cells.append('%-11s' % '/'.join(out))
        print('%-20s %s' % (obj, ' '.join(cells)))
