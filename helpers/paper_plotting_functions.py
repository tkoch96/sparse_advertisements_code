"""Paper-quality plot styling primitives.

Sets up matplotlib rcParams for paper-grade PDFs (TrueType fonts, proper
sizes, etc.), and provides helpers used across the various
`make_*_plots.py` files. Imported, not run directly.
"""
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import os

def get_figure(l=7,h=3):
	plt.clf()
	plt.close()

	font = {'size'   : 14}
	matplotlib.rc('font', **font)
	f,ax = plt.subplots(1)
	f.set_size_inches(l,h)
	return f,ax

def save_figure(fn, tight=True):
	"""tight=False (Tom 2026-09-15): save the canvas at its exact figure size, no bbox
	cropping, so a row of figures shares identical dimensions (the caller reserves margins
	with subplots_adjust)."""
	if 'penalty' not in fn: ## Spammy, not using them
		# SCULPTOR_FIG_SUBDIR namespaces a run's figures (the dpsweep
		# driver sets it from --figures-subdir); this helper ignoring it
		# meant make_paper_plots always wrote figures/paper/ and the
		# dash's per-run copies never updated (Tom 2026-08-25)
		_sub = os.environ.get('SCULPTOR_FIG_SUBDIR')
		_dir = os.path.join('figures', _sub) if _sub else \
			os.path.join('figures', 'paper')
		os.makedirs(_dir, exist_ok=True)
		plt.savefig(os.path.join(_dir, fn), bbox_inches=('tight' if tight else None))
	plt.clf()
	plt.close()

# shared geometry for the micro-evaluation row (Tom 2026-09-15: 'flatter, .5 the height,
# all the same dimensions'): 3.5 x 1.0 in, fixed margins, saved without bbox cropping
# 2026-09-15 late: vertical stack at full column width (Tom: the row squished too much) ->
# a little taller, same fixed margins so the three PDFs keep identical dimensions
ROW_FIG_SIZE = (3.5, 0.875)   # Tom 2026-09-16: 30% flatter than 1.25
ROW_MARGINS = dict(left=.19, right=.87, bottom=.36, top=.96)
ROW_FONT = dict(label=7.5, tick=7, legend=5.5)
# the two deployment-size / prefix-budget figures sit side by side at .48\columnwidth under the
# flat MIP figure (Tom 2026-09-16): square-ish canvas, fixed margins, identical dimensions
SQUARE_FIG_SIZE = (3.5, 1.5)   # Tom 2026-09-16: 50% flatter than 3.0, bigger fonts
SQUARE_MARGINS = dict(left=.23, right=.97, bottom=.27, top=.80)   # top strip = the two-row legend above (b)
SQUARE_FONT = dict(label=13, ylabel=10.5, tick=11, legend=6.5)
# y axis of the micro-evaluation stack (Tom 2026-09-15 late): 'relative' = every figure shows
# (metric - one-per-peering) / one-per-peering on the shared log axis below; 'absolute' = the
# previous per-figure axes (ms sub-optimality; 1 - opp/obj for the MIP figure). Switch back with
# SCULPTOR_MICROEVAL_Y=absolute.
MICROEVAL_Y = os.environ.get('SCULPTOR_MICROEVAL_Y', 'absolute').strip().lower()   # Tom: 'keep it at latency' (2026-09-16)
REL_YLABEL = 'Relative Difference\nFrom One-Per-Peering'
REL_TICKS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
REL_LABELS = ['0', '.001', '.01', '.1', '1']
REL_YLIM = (6e-5, 3.0)


def relative_axis(ax, ylabel=REL_YLABEL, fontsize=8):
	"""the shared micro-eval y axis: log, '0' at the bottom (values floored at REL_TICKS[0])."""
	import matplotlib.ticker as _mt
	ax.set_yscale('log'); ax.set_yticks(REL_TICKS); ax.set_yticklabels(REL_LABELS)
	ax.yaxis.set_minor_locator(_mt.NullLocator()); ax.set_ylim(*REL_YLIM)
	ax.set_ylabel(ylabel, fontsize=fontsize, labelpad=1)

solution_to_plot_label = {
	'sparse': 'SCULPTOR',
	'painter': 'PAINTER',
	'anyopt': 'AnyOpt',
	'anycast': 'Anycast',
	'one_per_pop': 'Unicast',
	'one_per_peering': 'One per Peering',
	'straight_mip': 'MIP Solver',   # evaluations/evaluate_over_popp_count.py
}

solution_to_line_color = {
	'sparse': 'magenta',
	'painter': 'black',
	'anyopt': 'orange',
	'anycast': 'midnightblue',
	'one_per_pop': 'red', 
	'one_per_peering': 'lawngreen',
	'straight_mip': 'darkcyan',
}

some_colors = sorted(list(solution_to_line_color.values()))

solution_to_marker = {
	'sparse': '*',
	'painter': 'o',
	'anyopt': '>',
	'anycast': 'D',
	'one_per_pop': '+',
	'one_per_peering': '_',
	'straight_mip': 'x',
}

markers = sorted(list(solution_to_marker.values()))