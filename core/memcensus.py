"""Whole-process memory census (opt-in, SCULPTOR_MEMCENSUS=N: report on every Nth call).

Answers "what holds this process's memory" in one block of `[census]` lines:
  * what the OS sees (anonymous rss) and what the allocator says (in use / freed-but-held / big blocks)
  * every numpy array reachable from any container (exhaustive, not sampled), biggest ones listed
  * every Python object's own size, by type
  * every HiGHS model alive in the process (columns / rows / non-zeros)
  * the owner's largest attributes (sampled deep size), so the arrays get names
  * the residual = rss - arrays - python objects - freed-but-held  (native solver memory and the rest)

Added 2026-12-03 for the per-objective memory accounting. No effect unless the variable is set.
"""
import gc
import os
import sys
import time

EVERY = int(os.environ.get('SCULPTOR_MEMCENSUS', '0'))
_N = {}


def _status():
	out = {}
	try:
		for l in open('/proc/self/status'):
			if l.startswith(('RssAnon', 'RssFile', 'RssShmem', 'VmRSS', 'VmHWM')):
				out[l.split(':')[0]] = int(l.split()[1]) // 1024
	except Exception:
		pass
	return out


def _mallinfo():
	try:
		import ctypes

		class MI(ctypes.Structure):
			_fields_ = [(n, ctypes.c_size_t) for n in (
				'arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks', 'fsmblks', 'uordblks', 'fordblks', 'keepcost')]
		libc = ctypes.CDLL('libc.so.6')
		libc.mallinfo2.restype = MI
		m = libc.mallinfo2()
		return {'heap_mb': m.arena >> 20, 'heap_in_use_mb': m.uordblks >> 20, 'heap_free_mb': m.fordblks >> 20,
			'big_blocks_mb': m.hblkhd >> 20, 'big_blocks_n': m.hblks}
	except Exception:
		return {}


def _highs_stats(h):
	try:
		return (h.getNumCol(), h.getNumRow(), h.getNumNz())
	except Exception:
		return None


def report(tag, owner=None, extra_roots=None):
	if not EVERY:
		return
	_N[tag] = _N.get(tag, 0) + 1
	if (_N[tag] - 1) % EVERY:
		return
	t0 = time.time()
	import numpy as np
	pid = os.getpid()
	P = lambda s: print('[census pid {} {}] {}'.format(pid, tag, s), flush=True)
	st = _status()
	mi = _mallinfo()
	P('os: anon {} MB, file {} MB, shared {} MB, peak rss {} MB | allocator: {}'.format(
		st.get('RssAnon', -1), st.get('RssFile', -1), st.get('RssShmem', -1), st.get('VmHWM', -1), mi))

	seen = set()
	arr_bytes = 0
	arrs = []
	by_type = {}
	highs = []
	objs = gc.get_objects()
	seen.add(id(objs))
	seen.add(id(seen))

	def visit(o):
		nonlocal arr_bytes
		i = id(o)
		if i in seen:
			return
		seen.add(i)
		if isinstance(o, np.ndarray):
			if o.base is None and o.flags.owndata:
				arr_bytes += o.nbytes
				if o.nbytes > (8 << 20):
					arrs.append((o.nbytes, str(o.dtype), o.shape))
			b = sys.getsizeof(o) - (o.nbytes if o.flags.owndata else 0)
			tn = 'ndarray(header)'
		else:
			try:
				b = sys.getsizeof(o)
			except Exception:
				b = 0
			tn = type(o).__name__
			if tn in ('Highs', '_Highs'):
				highs.append(o)
		e = by_type.get(tn)
		if e is None:
			by_type[tn] = [b, 1]
		else:
			e[0] += b
			e[1] += 1

	# gc only lists tracked containers; a dict/list/tuple holding only plain values is untracked,
	# so descend through untracked containers by hand.
	_cont = (dict, list, tuple, set, frozenset)
	for o in objs:
		visit(o)
		stack = [o]
		while stack:
			c = stack.pop()
			try:
				refs = gc.get_referents(c)
			except Exception:
				continue
			for r in refs:
				if id(r) in seen:
					continue
				visit(r)
				if isinstance(r, _cont) and not gc.is_tracked(r):
					stack.append(r)
	n_obj = len(seen)
	del objs
	py_bytes = sum(v[0] for v in by_type.values())
	P('numpy arrays (own data): {} MB | python objects: {} MB in {:,} objects'.format(arr_bytes >> 20, py_bytes >> 20, n_obj))
	top = sorted(by_type.items(), key=lambda kv: -kv[1][0])[:10]
	P('python by type: ' + ', '.join('{} {} MB x{:,}'.format(k, v[0] >> 20, v[1]) for k, v in top))
	arrs.sort(reverse=True)
	agg = {}
	for nb, dt, sh in arrs:
		k = (nb, dt, sh)
		agg[k] = agg.get(k, 0) + 1
	P('arrays over 8 MB: {} totalling {} MB; largest: '.format(len(arrs), sum(a[0] for a in arrs) >> 20) + ', '.join(
		'{} MB {}{} x{}'.format(k[0] >> 20, k[1], list(k[2]), n) for k, n in sorted(agg.items(), key=lambda kv: -kv[0][0] * kv[1])[:14]))

	hs = [s for s in (_highs_stats(h) for h in highs) if s]
	try:
		fpp = sys.modules.get('core.frozen_prefix_persistent')
		fm = list(fpp._MODELS.values()) if fpp is not None else []
	except Exception:
		fm = []
	P('solver models: {} HiGHS objects, total cols {:,} rows {:,} non-zeros {:,} | frozen-prefix persistent models {}'.format(
		len(hs), sum(s[0] for s in hs), sum(s[1] for s in hs), sum(s[2] for s in hs), len(fm)))

	if owner is not None:
		try:
			from core.path_distribution_computer import _deep_size
			rows = []
			items = list(getattr(owner, '__dict__', {}).items())
			for name, mod in (extra_roots or {}).items():
				items.append((name, mod))
			# expand plain objects (e.g. the calc cache) one and two levels so their contents get names
			def _expand(pairs, depth):
				out = []
				for name, val in pairs:
					d = getattr(val, '__dict__', None)
					if isinstance(d, dict) and not isinstance(val, type) and type(val).__module__ not in ('builtins', 'numpy'):
						sub = [(name + '.' + str(k), v) for k, v in d.items()]
						out.extend(_expand(sub, depth + 1) if depth < 2 else sub)
					elif isinstance(val, dict) and 0 < len(val) <= 12 and depth < 3 and all(isinstance(v, (dict, list)) for v in val.values()):
						out.extend((name + '[' + str(k)[:30] + ']', v) for k, v in val.items())
					else:
						out.append((name, val))
				return out
			items = _expand(items, 0)
			for name, val in items:
				try:
					b = _deep_size(val)
				except Exception:
					continue
				if b > (10 << 20):
					try:
						n = len(val)
					except Exception:
						n = ''
					rows.append((b, name, type(val).__name__, n))
			rows.sort(reverse=True)
			P('owner attributes over 10 MB (sampled, may double count shared data): ' + ', '.join(
				'{} {} MB ({} n={})'.format(nm, b >> 20, tn, n) for b, nm, tn, n in rows[:30]))
		except Exception as e:
			P('owner census failed: {}'.format(e))

	anon = st.get('RssAnon', 0)
	resid = anon - (arr_bytes >> 20) - (py_bytes >> 20) - mi.get('heap_free_mb', 0)
	P('ACCOUNT anon {} = arrays {} + python {} + freed-but-held {} + residual(native/solver/other) {} MB  [census took {:.1f}s]'.format(
		anon, arr_bytes >> 20, py_bytes >> 20, mi.get('heap_free_mb', 0), resid, time.time() - t0))
