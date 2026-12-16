"""compare_tables.py [--allow-unpinned] <table dir> <table dir> [<table dir> ...]
Cell-by-cell comparison of paper tables (evaluations/generate_paper_table.py output directories).
Reads only CSV and JSON. Refuses (exit 3) when the settings fingerprints recorded next to the
tables (paper_table_settings.json) differ or are missing: such tables were not produced under the
same settings and a difference between them says nothing about the measurement backends.
Exit 0: comparable and identical. Exit 1: comparable and different."""
import csv, json, os, sys
args = [a for a in sys.argv[1:] if not a.startswith('--')]
allow = '--allow-unpinned' in sys.argv
if len(args) < 2:
	print(__doc__); sys.exit(2)
st = []
for d in args:
	try:
		st.append(json.load(open(os.path.join(d, 'paper_table_settings.json'))))
	except (OSError, ValueError):
		st.append(None)
print('settings:')
for d, s in zip(args, st):
	print('  {:<50s} {}'.format(d, 'NO paper_table_settings.json' if s is None else '{} ({})'.format(s['fingerprint'],
		', '.join(sorted(set(c.get('backend', '?') for c in s['cells'].values()))))))
fps = set(None if s is None else s['fingerprint'] for s in st)
pinned = len(fps) == 1 and None not in fps and not any(str(f).startswith(('NONE', 'MIXED', 'UNPARSED', 'ERROR')) for f in fps)
if not pinned:
	print('NOT COMPARABLE: the tables were not produced under the same settings.')
	cells = [next(iter(s['cells'].values()), {}).get('settings', {}) if s else {} for s in st]
	for k in sorted(set().union(*[set(c) for c in cells])):
		vals = [json.dumps(c.get(k), sort_keys=True) for c in cells]
		if len(set(vals)) > 1:
			print('  {} differs: {}'.format(k, ' | '.join(v[:120] for v in vals)))
	if not allow:
		sys.exit(3)
tot = diff = 0; worst = (0.0, None)
ref = args[0]
for fn in ('paper_table_full.csv', 'paper_table.csv', 'paper_table_winrate.csv', 'paper_table_full_stats.csv'):
	ra = list(csv.reader(open(os.path.join(ref, fn))))
	for other in args[1:]:
		rb = list(csv.reader(open(os.path.join(other, fn))))
		n = d = 0
		if len(ra) != len(rb):
			print(fn, 'ROW COUNT', len(ra), len(rb)); diff += 1
		for x, y in zip(ra, rb):
			if len(x) != len(y):
				diff += 1
			for i, (u, v) in enumerate(zip(x, y)):
				n += 1
				if u != v:
					d += 1
					try:
						e = abs(float(u.split('|')[0]) - float(v.split('|')[0]))
					except ValueError:
						e = float('inf')
					if e >= worst[0]:
						worst = (e, (fn, x[0], ra[0][i] if i < len(ra[0]) else i, u, v, other))
		print('{:<28s} {} vs {}: cells {} different {}'.format(fn, os.path.basename(ref.rstrip('/')), os.path.basename(other.rstrip('/')), n, d))
		tot += n; diff += d
print('TOTAL cells {} different {}{}'.format(tot, diff, '' if not diff else ' largest {}'.format(worst)))
print('TABLES_IDENTICAL' if diff == 0 and pinned else ('TABLES_DIFFER' if pinned else 'UNPINNED_COMPARISON'))
sys.exit(0 if diff == 0 and pinned else 1)
