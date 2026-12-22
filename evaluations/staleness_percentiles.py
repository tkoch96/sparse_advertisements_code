"""days until P(objective relative to re-solved OPP is >= THR% worse) reaches p, for several p."""
import csv, sys, os, math, collections

root, pref = sys.argv[1], sys.argv[2]          # e.g. stale_obj10  stale_obj_
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
units = sys.argv[4].split(',') if len(sys.argv) > 4 else ['ug']
PS = [10, 25, 50, 75, 90]
names = [('one_per_peering','OPP'),('sparse','SCULPTOR'),('painter','PAINTER'),('anyopt','AnyOpt'),('one_per_pop','Unicast'),('anycast','Anycast')]
objs = ['avg_latency','max_util','per_site_cost','frac_beyond_optimal','joint_priority','frozen_prefix']
def cross(hs, p, th):
    p = list(p)
    if not any(x >= th for x in p): return ">365"
    i = next(j for j, x in enumerate(p) if x >= th)
    if i == 0: return '<=1'
    h0, h1, p0, p1 = hs[i-1], hs[i], p[i-1], p[i]
    return '%.0f' % math.exp(math.log(h0) + (th - p0) / max(p1 - p0, 1e-12) * (math.log(h1) - math.log(h0)))
for unit in units:
    print('\n== %s drift: days until a share p of OVH draws is >=%g%% worse, in units of OPP fresh value (%%)' % (unit, thr))
    for obj in objs:
        fn = os.path.join(root, '%s%s_%s' % (pref, obj, unit), 'staleness.csv')
        if not os.path.exists(fn): continue
        rows = list(csv.DictReader(open(fn)))
        d0 = {r['strategy']: r for r in rows if r['horizon'] == '0'}
        hs = sorted({int(r['horizon']) for r in rows if r['horizon'] != '0'})
        print('\n%s   (p = %s)' % (obj, ' / '.join('%d%%' % p for p in PS)))
        for k, n in names:
            share = []
            for h in hs:
                v = []
                for r in rows:
                    if r['strategy'] != k or int(r['horizon']) != h: continue
                    try:
                        opp0 = float(d0['one_per_peering']['measured_objective'])
                        v.append(100*(float(r['measured_objective']) - float(d0[k]['measured_objective'])) / abs(opp0))
                    except (ValueError, ZeroDivisionError): pass
                share.append(100.0*sum(1 for x in v if x >= thr)/len(v) if v else 0)
            print('  %-9s %s' % (n, ' / '.join('%5s' % cross(hs, share, p) for p in PS)))
