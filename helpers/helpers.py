import os
"""Cross-module utilities.

Catch-all for things used everywhere: file paths,
IP / prefix / ASN parsing, memory snapshots (`log_mem(tag, worker_i, **)`),
the standard `[mem]` log format, dpsize → n_workers heuristics, and
miscellaneous one-off helpers.

`log_mem` is the canonical driver-side mem-snapshot helper; the
worker-side equivalent is `_log_mem_worker` in
path_distribution_computer.py. Both emit the same parseable format so
post-hoc analysis (e.g. logs/session_10_forensics/parse_mem.py) can grep
both with a single regex.
"""
import numpy as np, csv, socket, struct, os, re, sys, pickle, time, copy
from helpers.lazy_import import LazyModule as _LazyModule
# imported on first use: every Ray worker imports this module and never plots
plt = _LazyModule('matplotlib.pyplot')
from bisect import bisect_left
from helpers.constants import *

geopy = _LazyModule('geopy', submodules=('distance',))   # imported on first use
try:
	import geoip2.database
	from azure.kusto.data import KustoClient, KustoConnectionStringBuilder
	from azure.kusto.data.helpers import dataframe_from_result_table
except:
	pass

private_ips = [("0.0.0.0", 8), ("10.0.0.0", 8), ("100.64.0.0", 10), ("127.0.0.0",8), ("169.254.0.0",16),
	("172.16.0.0", 12), ("192.0.0.0", 24), ("192.0.2.0", 24), ("192.88.99.0", 24), ("192.168.0.0", 16), ("198.18.0.0", 15),
	("198.51.100.0", 24), ("203.0.113.0", 24), ("240.0.0.0",4), ("255.255.255.255", 32), ("224.0.0.0",4),
	("25.0.0.0",8)]


### This file contains helper functions. I use these helper functions in all my projects
### so some of them might be irrelevant.

# Linux-only memory snapshot (reads /proc); no-op on macOS. Gated by SCULPTOR_LOG_MEM
# (default ON). Output is grepable as `[mem]` (driver) or `[mem-worker]` (worker_i set).
def log_mem(tag, worker_i=None, **extra):
	if os.environ.get('SCULPTOR_LOG_MEM', '1') == '0':
		return
	rss_kb = vms_kb = peak_kb = sys_avail_kb = -1
	try:
		with open('/proc/self/status', 'r') as f:
			for line in f:
				if line.startswith('VmRSS:'):    rss_kb    = int(line.split()[1])
				elif line.startswith('VmSize:'): vms_kb    = int(line.split()[1])
				elif line.startswith('VmPeak:'): peak_kb   = int(line.split()[1])
		with open('/proc/meminfo', 'r') as f:
			for line in f:
				if line.startswith('MemAvailable:'):
					sys_avail_kb = int(line.split()[1]); break
	except (FileNotFoundError, PermissionError):
		return
	prefix = '[mem]' if worker_i is None else f'[mem-worker idx={worker_i}]'
	bits = [f'tag={tag}',
	        f'rss_mb={rss_kb//1024}',
	        f'vms_mb={vms_kb//1024}',
	        f'peak_mb={peak_kb//1024}',
	        f'sys_avail_mb={sys_avail_kb//1024}',
	        f'pid={os.getpid()}',
	        f't={time.time():.2f}']
	for k, v in extra.items():
		bits.append(f'{k}={v}')
	print(prefix + ' ' + ' '.join(bits), flush=True)


def pref_to_ip(pref):
	return ".".join(pref.split(".")[0:3]) + ".1"

def deployment_to_prefixes(deployment):
	# SCULPTOR_N_PREFIXES: plan with exactly this many prefixes (on-Internet bring-up: PEERING allocated two)
	_ov = os.environ.get('SCULPTOR_N_PREFIXES', '').strip()
	if _ov:
		return max(2, int(_ov))
	if deployment['dpsize'] == 'small':
		return 6
	elif deployment['dpsize'] == 'actual_first_prototype':
		return 6
	elif deployment['dpsize'] == 'actual_second_prototype':
		return 12
	elif deployment['dpsize'] == 'actual_third_prototype':
		return 12

	# Prefix budget ~ 1.5*sqrt(|popps|), capped at |popps|//3, floor 4.
	# (Tom 2026-08-22: the old 3*2*log2 form was too generous -- ~100 popps
	# got 36 prefixes; targets are ~100->10-20, ~300->20-30, ~500->30-40.
	# This gives 100->15, 300->26, 500->34.)
	# Old form, for provenance: 3 * clamp(2*log2(P), ..., P//3), then
	# max with P/10 -- i.e. 36 across the whole P in [64,127] band.
	P = len(deployment['popps'])
	n_prefixes = int(np.round(1.5 * np.sqrt(P)))
	n_prefixes = min(P // 3, n_prefixes)
	n_prefixes = max(4, n_prefixes)

	return n_prefixes

def parse_lat(lat_str):
	lat = float(lat_str) * 1000
	if lat < MIN_LATENCY:
		lat = MIN_LATENCY
	elif lat > MAX_LATENCY:
		lat = MAX_LATENCY
	return lat

def ip32_to_24(ip):
	return ".".join(ip.split(".")[0:3]) + ".0"

class Ing_Obj:
	def __init__(self, ing):
		self.id = ing
		self.parents = {}
		self.children = {}
		self.alive = True

	def is_leaf(self):
		return len(self.children) == 0

	def add_parent(self, parent):
		self.parents[parent.id] = parent

	def add_child(self, child):
		self.children[child.id] = child

	def has_child(self, potential_children):
		return len(get_intersection(self.children, potential_children)) > 0

	def has_parent(self, potential_parents):
		return len(get_intersection(self.parents, potential_parents)) > 0

	def has_info(self):
		return len(self.parents) > 0 or len(self.children) > 0

	def print(self):
		print("Node : {}, parents: {}, children: {}, alive: {}".format(
			self.id, list(self.parents), list(self.children), self.alive))

	def kill(self):
		self.alive = False

# --- cache usage statistics (SCULPTOR_CACHE_STATS=1; Tom 2026-08-20) ---
# Records per-key hit counts between clears ("epochs") so we can measure
# hot/cold key concentration and cross-epoch key re-occurrence — the two
# numbers that tell us whether a usage-aware (LRU/LFU) eviction policy
# beats the current clear-everything behavior. Stats-only: no timing, no
# behavior change; default-off.
import hashlib as _hashlib
import json as _json
import atexit as _atexit

_CACHE_STATS = os.environ.get('SCULPTOR_CACHE_STATS', '0') == '1'
_CACHE_STATS_DIR = os.environ.get('SCULPTOR_CACHE_STATS_DIR', 'cache_stats')

def _key_id(k):
	try:
		b = repr(k).encode()
	except Exception:
		b = str(type(k)).encode()
	return _hashlib.md5(b).hexdigest()[:12]

class _StatsDict(dict):
	"""dict that counts per-key get-hits and misses."""
	def __init__(self, name):
		super().__init__()
		self.name = name
		self.hits = {}
		self.misses = 0

	def __getitem__(self, k):
		try:
			v = super().__getitem__(k)
		except KeyError:
			self.misses += 1
			raise
		self.hits[_key_id(k)] = self.hits.get(_key_id(k), 0) + 1
		return v

	def get(self, k, default=None):
		try:
			return self[k]
		except KeyError:
			return default

	def snapshot_and_reset(self):
		import pickle as _p
		n = len(self)
		size_sample = 0
		for i, (k, v) in enumerate(self.items()):
			if i >= 5: break
			try:
				size_sample = max(size_sample, len(_p.dumps(v, -1)))
			except Exception:
				pass
		rec = {'cache': self.name, 'n_keys': n, 'misses': self.misses,
			   'entry_bytes_max_sampled': size_sample,
			   'hits_by_key': self.hits,
			   'resident_keys': [_key_id(k) for k in self.keys()]}
		self.hits = {}
		self.misses = 0
		return rec

class _CacheStatsWriter:
	def __init__(self):
		self.fh = None
		self.epoch = 0

	def dump(self, caches, reason):
		if not _CACHE_STATS:
			return
		if self.fh is None:
			os.makedirs(_CACHE_STATS_DIR, exist_ok=True)
			self.fh = open(os.path.join(
				_CACHE_STATS_DIR, 'cache_stats_{}.jsonl'.format(os.getpid())), 'a')
			_atexit.register(self._final)
		self.epoch += 1
		for c in caches:
			if isinstance(c, _StatsDict):
				rec = c.snapshot_and_reset()
				rec.update({'epoch': self.epoch, 'reason': reason,
							'pid': os.getpid(), 't': time.time()})
				self.fh.write(_json.dumps(rec) + '\n')
		self.fh.flush()

	def _final(self):
		try:
			self.dump(getattr(self, '_registered', []), 'process_exit')
		except Exception:
			pass

_cache_stats_writer = _CacheStatsWriter()
# --- end cache usage statistics ---

class Calc_Cache():
	### For caching results to computationally intensive tasks
	def __init__(self):
		## VARIOUS CACHES
		self.all_caches = self._fresh_caches()
		# self.disallowed_caches = ['gti', 'ing_prob', 'lb'] ## wont be transferred among processes
		self.disallowed_caches = []

	@staticmethod
	def _fresh_caches():
		mk = (lambda nm: _StatsDict(nm)) if _CACHE_STATS else (lambda nm: {})
		return {
			'gti': mk('gti'), # ground truth ingresses for UGs given advertisements
			'lb': mk('lb'), # latency benefit by advertisement (very small)
			'ing_prob': mk('ing_prob'), # ingress probabilities by active ingresses, each entry is npopp x nug
			'distance': mk('distance'), # geographic distances between UGs and PoPs, (very small)
			'parents_on': mk('parents_on'), # stores indices of parent tracker that should be set to 'on'
		}


	def clear_new_measurement_caches(self):
		## Clear the caches that should be cleared when we execute a new measurement
		if _CACHE_STATS:
			_cache_stats_writer.dump(
				[self.all_caches[k] for k in ('lb', 'ing_prob')], 'new_measurement')
		fresh = self._fresh_caches()
		for k in ['lb', 'ing_prob']:
			self.all_caches[k] = fresh[k]

	def clear_all_caches(self):
		if _CACHE_STATS:
			_cache_stats_writer.dump(list(self.all_caches.values()), 'clear_all')
		del self.all_caches
		self.all_caches = self._fresh_caches()

	def update_cache(self, new_cache_obj):
		## Just update each entry
		for cache_key in self.all_caches:
			if cache_key in self.disallowed_caches: continue
			current_cache, new_cache = self.all_caches[cache_key], new_cache_obj.all_caches[cache_key]
			for entry_key in get_difference(new_cache, current_cache):
				self.all_caches[cache_key][entry_key] = new_cache[entry_key]

	def get_cache(self):
		cc = Calc_Cache()
		for cache_key in self.all_caches:
			if cache_key in self.disallowed_caches: continue
			cc.all_caches[cache_key] = self.all_caches[cache_key]
		return cc

	def print_summary(self):
		print("\n")
		for _id,cache in self.all_caches.items():
			print("Cache {} has {} entries, {} mem.".format(_id, len(cache), round(sys.getsizeof(pickle.dumps(cache,-1))/1e6)))
			# if _id == 'gti':
			# 	adv = list(cache.keys())[np.random.randint(len(cache))]
			# 	print("Key is {}, val 1 is {} val 2 is {}".format(len(adv), len(cache[adv][0]), len(cache[adv][1])))
		print("\n")


def save_fig(fn, lgd=None, abs_path=False):
	"""Write a figure under figures/, or under figures/<SCULPTOR_FIG_SUBDIR>/.

	SCULPTOR_FIG_SUBDIR (2026-08-21) namespaces a whole run's output without
	every plotting call having to know about it. Integration tests set it to
	`integration_tests/<case>` so their throwaway figures never mix with real
	sweep output; a real sweep can set it to anything (`--figures-subdir` on
	the evaluate_over_* drivers) to keep that run's figures together.

	Unset -> figures/<fn>, exactly as before.
	"""
	if abs_path:
		save_fn = fn
	else:
		subdir = os.environ.get('SCULPTOR_FIG_SUBDIR', '')
		save_fn = os.path.join("figures", subdir, fn) if subdir \
			else os.path.join("figures", fn)
		_d = os.path.dirname(save_fn)
		if _d and not os.path.exists(_d):
			os.makedirs(_d, exist_ok=True)
	if lgd is None:
		plt.savefig(save_fn, bbox_inches='tight')
	else:
		plt.savefig(save_fn, bbox_extra_artists=(lgd,), bbox_inches='tight')
	plt.clf()
	plt.close()

def haversine(loc1,loc2):
	"""
	Calculate the great circle distance between two points 
	on the earth (specified in decimal degrees)
	"""
	lat1,lon1 = loc1
	lat2,lon2 = loc2
	# convert decimal degrees to radians 
	lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
	# haversine formula 
	dlon = lon2 - lon1 
	dlat = lat2 - lat1 
	a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
	c = 2 * np.arcsin(np.sqrt(a)) 
	# Radius of earth in kilometers is 6371
	km = 6371* c
	return km

def edit_distance(path1, path2, v=False):
	"""Excluding destinations, how many add-remove ops to go from one IP path to the other?"""
	# remove destinations
	path1 = path1[0:-1]
	path2 = path2[0:-1]
	if v:
		print(path1)
		print(path2)
	
	# vote on most common hop
	paths = [path1,path2]
	for i, p in enumerate(paths):
		new_path = []
		for hops in p:
			hops = [h for h in hops if h != "*"]
			if hops == []: continue
			if len(set(hops)) > 1:
				# vote on most common one
				uniques, counts = np.unique(hops,return_counts=True)
				max_c = max(counts)
				new_path.append(uniques[np.where(counts==max_c)[0][0]])
			else:
				new_path.append(hops[0])
		if i == 0: path1 = new_path
		if i == 1: path2 = new_path
	if v:
		print(path1)
		print(path2)
	# now its just an intersection argument
	ed = len(get_difference(path1, path2)) + len(get_difference(path2,path1))
	if v:
		print(ed)
	return ed

def hausdorff(path1, path2):
	"""Returns max-min distance between points on paths 1 and 2. Points are in lat-lon space."""
	# get distances between all points
	# do it once for path 1, once for path 2
	min_distances = []
	try:
		for i in range(len(path1)):
			this_pt = path1[i]
			if this_pt == "?": continue
			try:
				all_distances = []
				for hop2 in path2:
					if hop2 == "?": continue
					all_distances.append(geopy.distance.geodesic(this_pt, hop2).km)
			except:
				print(path1)
				print(path2)
				exit(0)
			min_distance = min(all_distances)
			min_distances.append(min_distance)
		for i in range(len(path2)):
			this_pt = path2[i]
			if this_pt == "?": continue
			try:
				all_distances = []
				for hop1 in path1:
					if hop1 == "?": continue
					all_distances.append(geopy.distance.geodesic(this_pt, hop1).km)
			except:
				print(path1)
				print(path2)
				exit(0)
			min_distance = min(all_distances)
			min_distances.append(min_distance)
	except:
		import traceback
		traceback.print_exc()
		exit(0)
	return max(min_distances)

def get_maxmind_reader():
	fn = os.path.join(DATA_DIR, "GeoLite2-City.mmdb")
	reader = geoip2.database.Reader(fn)
	return reader

def get_ip_loc(ip_addr, ip_to_loc, reader, tolerance=500):
	"""Gets locations of IP address. We could add more methods in here, with different priorities. If 
		the location of ip is already in ip_to_loc, doesn't do anything. Else, tries to find it."""
	try:
		# either we already looked it up, or its in RIPE OpenIP Map project
		ip_to_loc[ip_addr] 
		return ip_to_loc
	except KeyError:
		pass
	
	# As a last resort, try MaxMind
	try:
		response = reader.city(ip_addr)
		# ip_to_loc[ip_addr] = (response.city.name, response.country.name)
		if response.location.accuracy_radius is None:
			ip_to_loc[ip_addr] = "?"
		else:
			if float(response.location.accuracy_radius) <= tolerance: # make sure its accurate enough
				ip_to_loc[ip_addr] = (response.location.latitude, response.location.longitude)
			else:
				ip_to_loc[ip_addr] = "?"
	except geoip2.errors.AddressNotFoundError:
		ip_to_loc[ip_addr] = "?"

	return ip_to_loc

def get_kusto_client(cluster, database, table):
	AAD_TENANT_ID = "72f988bf-86f1-41af-91ab-2d7cd011db47"
	KUSTO_CLUSTER = "https://{}.kusto.windows.net/".format(cluster)
	KUSTO_DATABASE = database
	KCSB = KustoConnectionStringBuilder.with_aad_device_authentication(
		KUSTO_CLUSTER)
	KCSB.authority_id = AAD_TENANT_ID
	KUSTO_CLIENT = KustoClient(KCSB)

	return KUSTO_CLIENT

def temporal_split_kusto_query(cluster, database, table, query, total_time_hours, 
		start_ago=24, out_dir=None, pre_defs=None, time_keyword="['time']", delta=1, save_to_file=True, build_auth=True,
		kusto_client=None, verb=True):
	base_results_dir = KUSTO_RESULTS_DIR
	if build_auth:
		kusto_client = get_kusto_client(cluster, database, table)
	else:
		assert kusto_client is not None
	time_blocks = np.linspace(start_ago, start_ago + total_time_hours, int(total_time_hours/delta)+1)

	# Create dir in which to store all the results
	from subprocess import call
	from datetime import datetime
	if out_dir is not None:
		results_dir = os.path.join(base_results_dir, out_dir)
	else:
		results_dir = os.path.join(base_results_dir, "query_{}".format(datetime.now().strftime("%m%d%Y")))
	if not os.path.exists(results_dir): call("mkdir {}".format(results_dir),shell=True)
	for tbi in range(len(time_blocks) - 1):
		results_fn = os.path.join(results_dir, "{}.csv".format(tbi))
		if os.path.exists(results_fn): continue

		s,e = round(time_blocks[tbi],3), round(time_blocks[tbi+1],3)
		this_timestep_query = "{} | where {} <= ago({}h) and {} > ago({}h) {}".format(
			table, time_keyword, s, time_keyword, e, query)
		if pre_defs is not None:
			this_timestep_query = pre_defs + "\n" + this_timestep_query
		if verb:
			print("\n\n\n{}\n\n\n\n".format(this_timestep_query))
		kusto_response = kusto_client.execute(database, this_timestep_query)
		df = dataframe_from_result_table(kusto_response.primary_results[0])
		if save_to_file:
			df.to_csv(open(results_fn,'w'))
		else:
			yield df

def get_fe_from_device(device_name):
	# Gets the three letter front-end code, which is encoded in device names
	# they should really get a system of global UIDs for all of this...
	try:
		if "ier" in device_name:
			return re.search(r"ier\d+\.(\D+)\d?", device_name).group(1).replace("-","")
		elif "ter" in device_name:
			return re.search(r"ter\d+\.(\D+)\d?", device_name).group(1).replace("-","")
		return re.search("^(\D{2,3}).?", device_name).group(1).replace("-","")
	except AttributeError:
		print(device_name); exit(0)

def multi_max(arr):
	"""Arr is a dict k->N, where N is the number of k. Returns key(s) with max number."""
	ks = list(arr.keys())
	all_N = [arr[k] for k in arr]
	most_popular_i = np.argmax(all_N)
	return [k for k,v in arr.items() if v == all_N[most_popular_i]]

def is_bad_ip(ip_address):
	"""Returns true if the ip address is in the private IP space."""
	for net in private_ips:
		try:
			# private IP addresses are bad
			if address_in_network(dotted_quad_to_num(ip_address),dotted_quad_to_num(net[0]),make_mask(net[1])):
				return True
		except:
			# malformed IP addresses are bad
			return True
	return False

def remove_digits(_str):
	# removes digits from a string
	return ''.join([i for i in _str if not i.isdigit()])

def split_seq(seq, n_pieces):
	# splits seq into n_pieces chunks of approximately equal size
	# useful for splitting things to divide among processors
	newseq = []
	splitsize = 1.0/n_pieces*len(seq)
	for i in range(n_pieces):
		newseq.append(seq[int(round(i*splitsize)):int(round((i+1)*splitsize))])
	return newseq

def make_mask(n):
	"""return a mask of n bits as a long integer"""
	return (2<<n-1) - 1

def dotted_quad_to_num(ip):
	"""convert decimal dotted quad string to long integer"""
	return struct.unpack('<L',socket.inet_aton(ip))[0]

def network_mask(ip,bits):
	"""Convert a network address to a long integer"""
	return dotted_quad_to_num(ip) & make_mask(bits)

def address_in_network(ip, net, netmask):
	"""Is an address in a network"""
	return ip & netmask == net

def get_subnet_str(ip_int):
	"""Assuming ip_int is an integer representation of a /24, get the corresponding dotted quad .0/24."""
	msb = int(np.floor(ip_int/(2**16)))
	ip_int -= (msb*2**16)
	mid_sb = int(np.floor(ip_int/2**8))
	ip_int -= (mid_sb*2**8)
	lsb = int(ip_int)
	return str(".".join([str(msb),str(mid_sb),str(lsb), "0"]))

def find_closest_city_from_loc(loc, cities_data):
	# Input is (lat,lon) and cities data from load_cities_data
	# Output is human readable (city, country)
	all_ks = [(c,cn) for c in cities_data for cn in cities_data[c]]
	all_locs = np.array([cities_data[c][cn] for c,cn in all_ks])[:,0:10]
	dists = np.linalg.norm(all_locs - np.array(loc),axis=1)
	closest_k = all_ks[np.argmin(dists)]

	return closest_k

def load_cities_data(us_states=False):
	"""Useful cities data to use in whatever project you need some locations for. The data isn't perfect or complete."""
	cities_data = {} # city -> country -> lat, lon or city -> state is us_stats is True
	with open(os.path.join("data", "world_cities.csv"), 'r',encoding='latin1') as f:
		for i, row in enumerate(f):
			fields = row.replace("\"", "").split(',')
			if i == 0: # header
				continue

			city = fields[1].lower().strip()
			country = fields[4].lower().strip()

			if us_states and country == "united states":
				state = fields[7].lower()
				try:
					cities_data[city]
				except KeyError:
					cities_data[city] = {}
				try:
					cities_data[city][state]
					raise ValueError("Multiple values for US City State pair: {} {}".format(city, state))
				except KeyError:
					cities_data[city][state] = (float(fields[2]), float(fields[3]))
				continue

			try:
				cities_data[city]
				try:
					cities_data[city][country]
					#case by case
					state = fields[7].lower()

					if city == "miami" and state != "florida":
						continue
					elif city == "dallas" and state != "texas":
						continue
					elif city == "atlanta" and state != "georgia":
						continue
					elif city == "philadelphia" and state != "pennsylvania":
						continue
					elif city == "washington" and state != "district of columbia":
						continue
					elif city == "jacksonville" and state != "florida":
						continue
					elif city == "montgomery" and state != "alabama":
						continue
					elif city == "newark" and state != "new jersey":
						continue
					elif city == "richmond" and state != "virginia":
						continue
					elif city == "santa fe" and state != "new mexico":
						continue
					elif city == "columbus" and state != "ohio":
						continue
					elif city == "las vegas" and state != "new mexico":
						continue
					elif city == "cleveland" and state != "ohio":
						continue
					elif city == "trenton" and state != "new jersey":
						continue
					#print("Duplicate city, country: %s, %s"%(city, country))
					cities_data[city][country] = (float(fields[2]), float(fields[3]))
				except KeyError:
					cities_data[city][country] = (float(fields[2]), float(fields[3]))

			except KeyError:
				cities_data[city] = {}
				cities_data[city][country] = (float(fields[2]), float(fields[3]))
	return cities_data

class discrete_cdf:
	# Adapted from https://tinyurl.com/y6dlvbsb
	def __init__(self, data,weighted=False):
		self.weighted=weighted
		if weighted:
			# assume data is tuple (value, count of value)
			self._data = [el[0] for el in data]
			self._counts = [el[1] for el in data]
			self._data_len = float(np.sum(self._counts)) # "length" is number of everything
		else:
			self._data = data
			self._data_len = float(len(data))

	def __call__(self, point):
		if self.weighted:
			return np.sum(self._counts[:bisect_left(self._data, point)]) / self._data_len
		else:
			return (len(self._data[:bisect_left(self._data, point)]) /
				self._data_len)

def save_to_csv(data, data_type, fname):
	if data_type == "aggregate":
		# key -> numerical value
		# create list of lists
		csv_out_structure = [[k,v] for k,v in data.items()]
	elif data_type == "distribution":
		# key -> array of values
		tmp = [[k] for k in data.keys()]
		for i in range(len(tmp)):
			[tmp[i].append(el) for el in data[tmp[i][0]]]
		csv_out_structure = tmp
	elif data_type == "msft_data":
		csv_out_structure = [[k, v["client"], v["volume"]] for k,v in data.items()]
	elif data_type == "generic":
		# already in the correct format
		csv_out_structure = data
	else:
		raise ValueError("Data type: %s not recognized."%(data_type))
	with open(fname, 'w') as csv_file:
		writer = csv.writer(csv_file)
		writer.writerows(csv_out_structure)

def load_from_csv(data_type, fname):
	data = {}
	with open(fname, 'r') as f:
		if data_type == "aggregate":
			for row in f:
				fields = row.split(",")
				try:
					data[int(fields[0])] = float(fields[1])
				except ValueError: # v6, or not aggregating
					data[fields[0]] = float(fields[1])
		elif data_type == "distribution":
			for row in f:
				fields = row.split(",")
				try:
					data[int(fields[0])] = np.array([float(el) for el in fields[1:]])
				except ValueError: # v6, or not aggregating
					data[fields[0]] = np.array([float(el) for el in fields[1:]])
		elif data_type == "msft_data":
			for row in f:
				fields = row.split(",")
				data[fields[0]] = {"client": float(fields[1]), "volume": float(fields[2])}
		elif data_type == "generic":
			data = []
			for row in f:
				data.append(row.strip())
		else:
			raise ValueError("Data type: %s not recognized."%(data_type))
	return data

def get_intersection(set1, set2):
	"""Gets intersection of two sets."""
	return list(set(set1) & set(set2))

def get_difference(set1, set2):
	"""Gets set1 - set2."""
	set1 = set(set1); set2 = set(set2)
	return list(set1.difference(set2))

def prune_v6(data, is_dict=True):
	"""Gets rid of v6 IP entries in either the list or dictionary."""
	def test_v6(ip):
		try:
			# v4
			[int(el) for el in ip.split(".")]
			return False
		except ValueError:
			# v6
			return True
		except AttributeError:
			# integer, so its pre-encoded v4
			return False
	if is_dict:
		return {ip: val for ip,val in data.items() if not test_v6(ip)}
	else:
		return [ip for ip in data if not test_v6(ip)]

def aggregate_list_by_subnet(ip_list, subnet=24, discard_v6=False):
	# Just returns a list of the subnets that encompass this list of ip's
	if subnet == 24:
		def get_subnet_int(ip):
			try:
				# v4
				sub_fields = [int(el) for el in ip.split(".")][0:3]
				# MSB -> LSB
				return sub_fields[0] * (2**16) + sub_fields[1] * (2**8) + sub_fields[2]
			except ValueError:
				# v6 or hashed IP -- dont do subnet stuff (we assume this is a small percentage)
				if discard_v6:
					return None
				else:
					return ip

	else:
		raise ValueError("Subnet of %d not yet supported."%subnet)

	output_with_potential_null_values = list(np.unique([get_subnet_int(ip) for ip in ip_list]))
	return [el for el in output_with_potential_null_values if el]

def aggregate_by_subnet(ip_dict, aggregator=None, subnet=24, discard_v6=False):
	"""It is reasonable to asssume that IP's within a subnet generally represent the same client,
		and for a number of reasons its useful to aggregate this information."""

	# ip_dict is a dictionary of IP -> value pairs where value is some number
	# wish to return subnet dict: subnet -> aggregate values

	if subnet == 24:
		def get_subnet_int(ip):
			try:
				# v4
				sub_fields = [int(el) for el in ip.split(".")][0:3]
				# MSB -> LSB
				return sub_fields[0] * (2**16) + sub_fields[1] * (2**8) + sub_fields[2]
			except ValueError:
				# v6 or hashed IP -- dont do subnet stuff (we assume this is a small percentage)
				if discard_v6: 
					return None
				else:
					return ip

	else:
		raise ValueError("Subnet of %d not yet supported."%subnet)

	aggregate_ip_dict = {}

	for ip, value in ip_dict.items():
		subnet = get_subnet_int(ip)
		if subnet is None:
			continue
		try:
			if aggregator is None:
				aggregate_ip_dict[subnet] += value
			else:
				# some other way of managing this information
				aggregate_ip_dict[subnet] = aggregator(aggregate_ip_dict[subnet], value)
		except KeyError:
			aggregate_ip_dict[subnet] = value

	return aggregate_ip_dict

def get_cdf_xy(data, logx=False, logy=False, n_points = 500, weighted=False,
	cutoff=None, default_log_low = -1, x=None):
	"""Returns x, cdf for your data on either log-lin or lin-lin plot."""

	# sort it
	if weighted:
		data.sort(key = lambda val : val[0]) # sort by the value, not the weight of the value
	else:
		data.sort()
	if cutoff:
		# trim off some values
		if not weighted:
			weighted = True
			data = [(el,1) for el in data] # this just allows for more code reuse
		weights = [el[1] for el in data]
		cutoff_weight = sum(weights) * cutoff["p_ile"]
		if cutoff["sym"]:
			# find when the cum weight exceeds the cutoff
			c_s = 0
			for lower_ind, weight in enumerate(weights):
				c_s += weight
				if c_s > cutoff_weight:
					break
		else:
			lower_ind = 0
		c_s = 0
		for i, weight in enumerate(reversed(weights)):
			c_s += weight
			if c_s > cutoff_weight:
				break
		upper_ind = len(weights) - i - 1
		data = data[lower_ind:upper_ind]

	if logx:
		if weighted:
			if data[0][0] <= 0:
				log_low = default_log_low; 
			else:
				log_low = np.floor(np.log10(data[0][0]))
			log_high = np.ceil(np.log10(data[-1][0]))
		else:
			if data[0] <= 0: # check for bad things before you pass them to log
				log_low = default_log_low
			else:
				log_low = np.floor(np.log10(data[0]))
			log_high = np.ceil(np.log10(data[-1]))
		if x is None:
			x = np.logspace(log_low,log_high,num=n_points)
	elif logy:
		# Do an inverted log scale on the y axis to get an effect like
		# .9, .99, .999, etc
		# not implemented
		log_low = -5
		log_high = 0
		if x is None:
			x = np.linspace(data[0], data[-1], num=n_points)
	else:
		if x is None:
			if weighted:
				x = np.linspace(data[0][0], data[-1][0], num=n_points)
			else:
				x = np.linspace(data[0], data[-1],num=n_points)

	# Generate the CDF
	cdf_data_obj = discrete_cdf(data, weighted=weighted)
	cdf_data = [cdf_data_obj(point) for point in x]

	return [x, cdf_data]

from cymruwhois import Client
def lookup_asn(ips):
	"""Looks up ASNs for IP addresses using the cymruwhois Python library."""
	print("Looking up ASN for {} IP addresses".format(len(ips)))
	ips = [ip for ip in ips if not is_bad_ip(ip)]
	ip_to_asn = {}
	def perform_lookup(ip_chunk):
		c = Client()
		this_r = c.lookupmany_dict(ip_chunk)
		return this_r
	n_chunks = len(ips) // 5000 + 1 # don't grab too many at once
	ip_chunks = split_seq(ips, n_chunks)
	r = {}
	for i, ip_chunk in enumerate(ip_chunks):
		if i > 0 and np.random.random() > .9:
			print("{} percent done looking up ASNs.".format(i*100.0/len(ip_chunks)))
		done = False
		max_n_retries, n_retries = 3, 0
		while not done and n_retries < max_n_retries:
			try:
				this_r = perform_lookup(ip_chunk)
				for ans in this_r:
					r[ans] = this_r[ans]
				done = True
			except:
				print("Failed to fetch, retrying.")
				print(ip_chunk)
				n_retries += 1
				continue
	for ip,v in r.items():
		ip_to_asn[ip] = v.asn
	return ip_to_asn

def get_as_path(raw_as_path, as_siblings, v=False):
	# The input is an AS path 
	# This function removes doubles, collapses siblings, and removes loops


	# Remove doubles and collapse siblings
	as_path = []
	prev_as = None
	for i, hop in enumerate(raw_as_path):
		try:
			# alias siblings together
			org_hop = as_siblings[hop]
		except KeyError:
			org_hop = hop
		if prev_as is None and org_hop not in ["None", "NA"]:
			as_path.append({
				"actual":hop,
				"org":org_hop,
			})
			prev_as = org_hop
			continue
		elif prev_as is None:
			continue
		if v:
			print("P AS: {} AS: {}".format(prev_as, hop))

		if org_hop == prev_as: continue
		as_path.append({
			"actual": hop,
			"org": org_hop,
			})
		if org_hop not in [None, "None", "NA"]:
			prev_as = org_hop

	as_path = [hop for hop in as_path if hop["org"] not in ["None", "NA"]]

	# Now remove loops
	# loops are likely due to siblings we don't have data for, or load balancing on paths
	max_i,i=5,0
	while len(set([hop['org'] for hop in as_path])) != len(as_path) and i<max_i:
		org_path = np.array([hop['org'] for hop in as_path])
		unique_hops,counts = np.unique(org_path, return_counts=True)
		for u,c in zip(unique_hops,counts):
			if c > 1:
				try:
					assert c == 2 # TODO -- implement
				except AssertionError:
					return as_path # just don't remove the loops
				# loop
				first_occurence = np.where(org_path == u)[0][0]
				second_occurence = np.where(org_path == u)[0][1]
				as_path = as_path[0:first_occurence] + as_path[second_occurence:]
				break
		i = i + 1
	return as_path


# This doesn't really work
def execute_kusto_query(kusto_client, kusto_database, q, cache, probe_id):
	print('executing q {} '.format(np.random.random()))
	kusto_response = kusto_client.execute(kusto_database, q)
	df = dataframe_from_result_table(kusto_response.primary_results[0])
	
	cache[probe_id] = {
		"prefixes": [],
		"next_hops": [],
		"timestamps": [],
		"timestamp_fetched": time.time(),
	}
	if len(df['Prefix']) == 0:
		print("No routes for probe {}".format(probe_id))
		del cache[probe_id]
	for prefix, next_hop, timestamp_route in zip(df['Prefix'], df['NextHop'], 
		df['most_recent_timestamp']):
		cache[probe_id]["prefixes"].append(prefix)
		cache[probe_id]["next_hops"].append(next_hop)
		cache[probe_id]["timestamps"].append(timestamp_route)