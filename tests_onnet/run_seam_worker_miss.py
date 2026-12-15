"""[onnet seam] Real Ray actors: a worker asked for an advertisement nobody learned must fail loudly
(Worker_Learn_Miss inside a RuntimeError on the driver) and must not measure. Prints RESULT lines."""
import os, sys, shutil, time
if os.environ.get('PYTHONHASHSEED') != '0':
	os.environ['PYTHONHASHSEED'] = '0'; os.execv(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
os.environ.update({'SCULPTOR_DEPLOYMENT_SEED':'1','RAY_ADDRESS':'local','SCULPTOR_N_WORKERS':'2','SCULPTOR_LP_BACKEND':'flow','SCULPTOR_LP_FAST':'1',
	'SCULPTOR_DISABLE_PARALLEL_STRATEGIES':'1','SCULPTOR_SEAM_DIR':os.path.join(ROOT,'runs','_seam','worker_miss')})
import numpy as np, ray
ray.init(address='local', num_cpus=3, object_store_memory=150*1024*1024, include_dashboard=False, ignore_reinit_error=True, log_to_driver=True)
from core.deployment_setup import get_random_deployment
from helpers.helpers import deployment_to_prefixes
from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
from core.worker_comms import Worker_Manager
dep = get_random_deployment('shim-actual-3')
sas = Sparse_Advertisement_Solver(dep, verbose=False, lambduh=0, with_capacity=True, using_resilience_benefit=False, gamma=0,
	n_prefixes=deployment_to_prefixes(dep), save_run_dir='onnet_seam_worker_miss')
wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment()); wm.start_workers(); sas.set_worker_manager(wm)
rng = np.random.RandomState(3)
d = sas.output_deployment()
known = (rng.rand(sas.n_popps, sas.n_prefixes) < .5).astype(float)
r = sas.solve_lp_with_failure_catch_mp([(known, d, False)], cache_res=False, light_result=True)
print('RESULT known ok', type(r[0]).__name__, flush=True)
unknown = (rng.rand(sas.n_popps, sas.n_prefixes) < .5).astype(float)
seam = sas._seam; sas._seam = None      # bypass the driver's prefetch on purpose
st = seam._world.clock.state; before = st['n_advertisements']
t0 = time.time()
try:
	r = sas.solve_lp_with_failure_catch_mp([(unknown, d, False)], cache_res=False, light_result=True)
	print('RESULT unknown: NO EXCEPTION, got', type(r[0]).__name__, str(r[0])[:300], flush=True)
except BaseException as e:
	import traceback; traceback.print_exc(); print("RESULT unknown raised", type(e).__name__, flush=True)
print('RESULT measured during miss:', st['n_advertisements'] - before, 'wall', round(time.time()-t0,1), flush=True)
sas._seam = seam
try: wm.stop_workers()
except Exception: pass
ray.shutdown()
shutil.rmtree(os.environ['SCULPTOR_SEAM_DIR'], ignore_errors=True); shutil.rmtree(os.path.join(ROOT,'runs','onnet_seam_worker_miss'), ignore_errors=True)
