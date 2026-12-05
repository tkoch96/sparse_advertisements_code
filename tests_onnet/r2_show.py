"""Pretty-print r2_run.py summary lines read from stdin."""
import sys, json
for l in sys.stdin:
	try:
		r = json.loads(l)
	except Exception:
		print(l.rstrip()[:600]); continue
	print(r['label'], '| err', r['err'][:70], '| wall', r['wall'], 'iters', r['iters'], '| calls', r['calls'], r['per_call'], 'h', r['hours'],
		'| restarts', r['restarts'], 'edits', r['edit_updates'], '| reload', r['reload'], '| rebuild', r['rebuild'],
		'| D/P/R', r['D'], r['P'], r['R'], 'wrong', r['D_wrong'], r['R_wrong'], r['catch_wrong'],
		'| inv', r['inv_ok'], r['inv_problems'], r['rt_inv'], '| again', r['again'], 'implicit', r.get('implicit'), '| traj', r['traj'], '| restart', r['restart'], r.get('score_error') or '')
