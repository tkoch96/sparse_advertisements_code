from ripe.atlas.cousteau import Traceroute, AtlasSource, AtlasCreateRequest, AtlasResultsRequest, AtlasLatestRequest, AtlasRequest
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse
import pprint, json, time, ipaddress, pickle
import csv, numpy as np, os

# ---- configuration: environment only. No key, no path is written in this file. ----------------
#   RIPE_ATLAS_API_KEY_ENV   name of the environment variable holding the key (default RIPE_ATLAS_API_KEY)
#   RIPE_ATLAS_API_KEY_FILE  or: a file (mode 600, NOT in git) whose first line is the key
#   RIPE_ATLAS_SERVER        API host[:port] (default atlas.ripe.net; the dry run points it at its fake)
#   RESILIENT_ADVERTISEMENT_TMP_DIR   scratch directory (default <this directory>/tmp)
#   RIPE_ATLAS_CAREFUL=1     never create a measurement (everything else runs)
MAX_PROBES_COUNT = 1000
MAX_MEASUREMENTS_COUNT = 25

BASE_DIR = os.environ.get('RESILIENT_ADVERTISEMENT_BASE') or os.path.dirname(os.path.abspath(__file__))
TMP_DIR = os.environ.get('RESILIENT_ADVERTISEMENT_TMP_DIR') or os.path.join(BASE_DIR, 'tmp')


def netguard_require(what, level='active'):
	"""[onnet] no Atlas call unless inside the dry run's empty network namespace, in a confirmed live
	run, or (level 'operator') on the operator's word: sparse_advertisements_code/onnet/netguard.py."""
	try:
		from onnet import netguard as _ng
	except ImportError as e:
		raise RuntimeError("REFUSED: {}: needs sparse_advertisements_code/onnet/netguard.py on the Python path ({})".format(what, e))
	_ng.require(what, level)


netguard_require('importing the RIPE Atlas wrapper', 'operator')


class AtlasError(RuntimeError):
	"""An Atlas API call failed. `.response` holds what the API returned."""
	def __init__(self, what, response=None):
		RuntimeError.__init__(self, "{}: {}".format(what, str(response)[:500]))
		self.response = response


class AtlasNoCredits(AtlasError):
	pass


class AtlasKeyMissing(AtlasError):
	pass


def careful():
	return os.environ.get('RIPE_ATLAS_CAREFUL', '0') == '1'


def atlas_server():
	return os.environ.get('RIPE_ATLAS_SERVER') or 'atlas.ripe.net'


def atlas_api_key():
	"""The API key, read at call time. Never print or log the return value."""
	k = os.environ.get(os.environ.get('RIPE_ATLAS_API_KEY_ENV') or 'RIPE_ATLAS_API_KEY')
	if k and k.strip():
		return k.strip()
	fn = os.environ.get('RIPE_ATLAS_API_KEY_FILE')
	if fn and os.path.exists(fn):
		k = open(fn).readline().strip()
		if k:
			return k
	raise AtlasKeyMissing("no RIPE Atlas API key: set the environment variable named by RIPE_ATLAS_API_KEY_ENV "
		"(default RIPE_ATLAS_API_KEY) or RIPE_ATLAS_API_KEY_FILE")


def _error_texts(response):
	"""(HTTP status or None, every human-readable text of an Atlas error answer, lower case).
	The API answers {"error": {"detail", "status", "title", "code"[, "errors": [{"source", "detail"}]]}};
	a refused measurement has the reason in errors[].detail, the top-level detail only says
	"There was a problem with your request". cousteau hands over the body text when it is not JSON
	(a proxy's 502/503 page) and the exception's args when the request itself failed."""
	if isinstance(response, dict):
		e = response.get('error', response)
		if not isinstance(e, dict):
			return None, str(e).lower()
		texts = [e[k] for k in ('detail', 'message', 'title') if isinstance(e.get(k), str)]
		for x in e.get('errors') or []:
			if isinstance(x, dict) and isinstance(x.get('detail'), str):
				texts.append(x['detail'])
		status = e.get('status') if isinstance(e.get('status'), int) else None
		return status, " | ".join(texts).lower()
	return None, str(response).lower()


def classify_error(response):
	"""Why Atlas refused: 'credits' (balance too low), 'daily_limit' (daily spending / results quota),
	'concurrent' (too many measurements running, in total or towards one target), 'rate_limit' (429),
	'auth' (key missing / unknown / without permission), 'invalid' (the request itself), 'server'
	(5xx or a non-JSON answer), 'network' (no HTTP answer at all) or 'other'."""
	if isinstance(response, (tuple, list)):
		return 'network'
	status, s = _error_texts(response)
	if 'enough credit' in s or 'insufficient credit' in s:
		return 'credits'
	if ('daily' in s and 'limit' in s) or 'per day' in s or 'not permitted to spend' in s or 'result limit' in s:
		return 'daily_limit'
	if 'concurrent measurement' in s or 'simultaneous measurement' in s or 'overlimit' in s:
		return 'concurrent'
	if status == 429 or 'throttled' in s or 'too many requests' in s:
		return 'rate_limit'
	if status in (401, 403):
		return 'auth'
	if 'credit' in s:
		return 'credits'
	if status == 400:
		return 'invalid'
	if (status is not None and status >= 500) or not isinstance(response, dict):
		return 'server'
	return 'other'


def is_credit_error(response):
	"""True when waiting (for credits to arrive, for the day to roll over) can help."""
	return classify_error(response) in ('credits', 'daily_limit')


#Write the "content" to the csv file with "filename"
def write_to_file(filename, content):
	with open(filename, mode = 'w', newline = '') as file:
		writer = csv.writer(file)
		writer.writerows(content)
	print("Data written successfully")

class Ilgar_Prober():
	def __init__(self):
		self.file_content = [["Target", "Measurement_ID", "Sources", "Start_time"]]
		self.result_content = [["Destination", "Source", "Probe_ID", "Hops", "ASN"]]
		self.Results_file = "Test_results_1.csv"
		self.Details_file = "Test_details_1.csv"
		self.ASN_results_file = "test.csv"
		self.last_error = None
		self.last_error_kind = None      # classify_error(last_error) of the last refused create

	def _get(self, path, **params):
		netguard_require('RIPE Atlas API read', 'operator')
		request = AtlasRequest(url_path=path, key=atlas_api_key(), server=atlas_server())
		(is_success, response) = request.get(**params)
		if not is_success:
			self.last_error = response
			raise AtlasError("GET {} failed".format(path.split('?')[0]), response)
		return response

	def get_active_measurements(self):
		"""Gets currently running measurements. Raises AtlasError when the API does not answer
		(it used to print the response and exit(0), which the caller could not tell from success)."""
		results = []
		response = self._get("/api/v2/measurements/my/", status="0,1,2", page_size=500)   # Specified, Scheduled, Ongoing: a one-off is 0/1 until its start time
		while True:
			for el in response['results']:
				results.append(el)
			if response["next"] is None: break
			u = urlparse(response["next"])
			response = self._get(u.path + ('?' + u.query if u.query else ''))
		return results

	def credits(self):
		"""Account credit summary ({'current_balance': ..., 'past_day_credits_spent': ...})."""
		return self._get("/api/v2/credits/")

	#Fetch results from ATLAS with specified measurement ID, start_time and source IDs   
	def fetch_results(self, msm_id, start_time, probe_ids):

		print("Fetching measurement with ID {} from {} probes".format(msm_id, len(probe_ids)))

		kwargs = {
			"msm_id": msm_id,
			"start": start_time,
			"probe_ids": probe_ids,
			"key": atlas_api_key(),
			"server": atlas_server(),
		}
		
		(is_success, response) = AtlasLatestRequest(**kwargs).create()
		if is_success:
			return response
		else:
			self.last_error = response
			pprint.pprint(response)
			return None

	#Once measurements are complete, get results and add to an array to save to CSV file
	def results_obtain(self, measurement_infos):
		all_results = []
		for measurement_set in measurement_infos:
			these_results = []
			for measurement in measurement_set:
				print(measurement)
				try:
					results = self.fetch_results(measurement["id"], datetime(measurement["start_time"].year, measurement["start_time"].month, measurement["start_time"].day), measurement["sources"])
					results_by_probe = {}
					if(results != None):
						for result in results:
							prbid = result['prb_id']
							addrs = []
							# a hop can be {"hop": n, "error": "..."} without "result" (seen on the live API);
							# it used to raise KeyError and throw away the results of the whole chunk
							for hops in result.get("result") or []:
								for hop in hops.get('result') or []:
									try:
										addrs.append(hop['from'])
									except KeyError:
										addrs.append("*")
							if len(addrs) > 0:
								results_by_probe[prbid] = addrs
					these_results.append(results_by_probe)
				except (KeyError, TypeError, ValueError) as e:
					# a malformed result: this chunk yields nothing, the others are kept
					self.last_error = repr(e)
					these_results.append({}) 
			all_results.append(these_results)
		return all_results

	#get active probe IDs from ATLAS database
	def get_probe_ids(self, filename, all_targets_list):
		all_sources_list = []
		with open(filename, "r") as file:
			data = json.load(file)
		for i in range(0, len(data["objects"])):
			if(data["objects"][i]["address_v4"] != None and data["objects"][i]["status_name"] == 'Connected'):
				all_sources_list.append(data["objects"][i]["id"])
		self.multiple_source_destination_measurement(all_sources_list, all_targets_list)
		
		
	#Run measurement to all targets specified in "main"
	def multiple_source_destination_measurement(self, all_sources_list, all_targets_list):
		# if os.path.exists(os.path.join(TMP_DIR, 'tmp_measurement_infos.pkl')):
		# 	return pickle.load(open(os.path.join(TMP_DIR, 'tmp_measurement_infos.pkl'), 'rb'))
		all_measurement_info = []
		for these_sources,target in zip(all_sources_list, all_targets_list):
			this_target_measurement_infos = []
			for i in range(int(np.ceil(len(these_sources) / MAX_PROBES_COUNT))):
				sources_list = these_sources[MAX_PROBES_COUNT*i : MAX_PROBES_COUNT * (i+1)]
				is_success, _msmt_info = self.start_traceroute_measurement(target, sources_list)
				if not is_success:
					# measurements already created in this call stay recorded so the caller can
					# account for (and need not pay twice for) them
					self.partial_measurement_info = all_measurement_info + [this_target_measurement_infos]
					return None
				this_target_measurement_infos = this_target_measurement_infos + _msmt_info
			all_measurement_info.append(this_target_measurement_infos)
		os.makedirs(TMP_DIR, exist_ok=True)
		pickle.dump(all_measurement_info, open(os.path.join(TMP_DIR, 'tmp_measurement_infos.pkl'),'wb'))
		return all_measurement_info

	#start traceroute measurement from given list of sources to a specific target        
	def start_traceroute_measurement(self, target, source_ids):
		netguard_require('creating a RIPE Atlas measurement')
		print("Issuing probe measurement from {} sources to {}".format(len(source_ids), target))
		if careful():
			# same shape as a real answer: (is_success, measurement_info)
			self.last_error = 'RIPE_ATLAS_CAREFUL=1: no measurement created'
			return False, []

		measurement_info = []
		traceroute = Traceroute(af = 4, target = target, description = "Sparse Deployment Testing", protocol = "ICMP", packets=2)
		sources_string = ",".join(str(source) for source in source_ids)
		source = AtlasSource(type = "probes", value = sources_string, requested = 3)
		current_time = datetime.now(timezone.utc)
		current_time = datetime(current_time.year, current_time.month, current_time.day)
		atlas_request = AtlasCreateRequest(
			start_time = datetime.now(timezone.utc) + timedelta(seconds = 30),
			key = atlas_api_key(),
			server = atlas_server(),
			measurements = [traceroute],
			sources = [source],
			is_oneoff = True
		)
		(is_success, response) = atlas_request.create()
		if is_success:
			measurement_info.append({"sources" : source_ids, "target" : target, "start_time": current_time, "id":response["measurements"][0]})
		else:
			self.last_error = response
			self.last_error_kind = classify_error(response)
			self.last_error_is_credits = self.last_error_kind in ('credits', 'daily_limit')
			print("Didn't successfully start measurements: {}, {}".format(is_success,response))
		
		return is_success, measurement_info
		
	# Load ASN database into memory for faster lookups
	def load_asn_database(self, filename):
		asn_db = {}
		with open(filename, mode='r') as file:
			csv_reader = csv.reader(file)
			for row in csv_reader:
				binary_prefix = row[0][0:int(row[1])]
				asn_num = row[2]
				if binary_prefix not in asn_db or len(binary_prefix) > len(asn_db[binary_prefix][0]):
					asn_db[binary_prefix] = (binary_prefix, asn_num)
		return asn_db


	def decimal_ip_to_binary(self, decimal_ip):
		return bin(int(ipaddress.IPv4Address(decimal_ip)))[2:].zfill(32)

	def find_asn_number(self, binary_ip):
		for prefix_length in range(32, 0, -1):  # Start with longest prefixes
			prefix = binary_ip[:prefix_length]
			if prefix in ASN_DATABASE:
				return ASN_DATABASE[prefix][1]
		return "0"  # If no match found

	def read_test_result(self, filename):
		arr = [["target", "source", "hop", "address", "asn"]]
		with open(filename, mode='r') as file:
			csv_reader = csv.reader(file)
			next(csv_reader)  # Skip header row
			for row in csv_reader:
				if not row:
					break
				binary_ip = decimal_ip_to_binary(row[3])
				asn_number = find_asn_number(binary_ip)
				arr.append([row[0], row[1], row[2], row[3], asn_number])
		return arr

	def write_to_file_asn(self, input_filename, output_filename):
		with open(output_filename, mode='w', newline='') as file:
			writer = csv.writer(file)
			writer.writerows(read_test_result(input_filename))
		print("Data written successfully")


if __name__ == "__main__":
	
	all_targets_list = ["www.google.com"] #Give the list of targets to "all_targets_list"
	get_probe_ids("20240313.json", all_targets_list)      #Get the active source IDs from ripe database
	filename = Details_file                       #CSV Filename to store target, measurement ID, source IDs, and start time
	write_to_file(filename, file_content)                 #write measurement details to CSV file
	write_to_file(Results_file, result_content)   #Write measurement results to CSV file
	
	ASN_DATABASE = load_asn_database("csv_files/binary_ip_asn_database.csv")
	write_to_file_asn(Results_file, ASN_results_file)
	
	
	
