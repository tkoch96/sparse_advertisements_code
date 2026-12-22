"""aggregate time_to_rebalance.csv over objectives: median days until the trained objective is 5% worse."""
import csv, sys, os, collections
root = sys.argv[1]; thr = sys.argv[2] if len(sys.argv) > 2 else '5.0'
names = [('sparse','SCULPTOR'),('painter','PAINTER'),('anyopt','AnyOpt'),('one_per_peering','OPP'),('one_per_pop','Unicast'),('anycast','Anycast')]
objs = ['avg_latency','max_util','per_site_cost','frac_beyond_optimal','joint_priority','frozen_prefix']
for metric in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['measured_objective', 'measured_vs_fresh', 'measured_rel_opp']):
    for drift in ['ug', 'ingress']:
        print('\n== %s, %s drift, >%s%% worse: days (10%% risk / median)' % (metric, drift, thr))
        print('%-20s' % 'objective' + ''.join('%14s' % n for _, n in names))
        for obj in objs:
            fn = os.path.join(root, 'stale_objs_report_%s' % obj, 'time_to_rebalance.csv')
            if not os.path.exists(fn): print('%-20s missing' % obj); continue
            v = {}
            for d, m, s, t, r10, med in csv.reader(open(fn)):
                if d == drift and m == metric and t == thr: v[s] = (r10, med)
            print('%-20s' % obj + ''.join('%14s' % ('%s / %s' % v.get(k, ('-', '-'))) for k, _ in names))
