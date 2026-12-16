import csv, sys, os
a, b = sys.argv[1], sys.argv[2]
tot = diff = 0; worst = (0, None)
for fn in ('paper_table_full.csv', 'paper_table.csv', 'paper_table_winrate.csv', 'paper_table_full_stats.csv'):
	ra = list(csv.reader(open(os.path.join(a, fn)))); rb = list(csv.reader(open(os.path.join(b, fn))))
	n = d = 0
	if len(ra) != len(rb): print(fn, 'ROW COUNT', len(ra), len(rb))
	for x, y in zip(ra, rb):
		for i, (u, v) in enumerate(zip(x, y)):
			n += 1
			if u != v:
				d += 1
				try:
					e = abs(float(u) - float(v))
					if e > worst[0]: worst = (e, (fn, x[0], i, u, v))
				except ValueError: worst = (float('inf'), (fn, x[0], i, u, v))
	print(fn, 'cells', n, 'different', d); tot += n; diff += d
print('TOTAL cells', tot, 'different', diff, 'largest', worst)
for r in list(csv.reader(open(os.path.join(a, 'paper_table.csv'))))[:8]: print(r)
