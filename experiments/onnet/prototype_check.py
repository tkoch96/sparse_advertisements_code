"""proto_check.py <prototype> : load '<dryrun->prototype' as an emulated deployment and print the report."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = os.environ.get('SCULPTOR_DEPLOYMENT_SEED', '31415')
os.environ['SCULPTOR_SEAM_EMULATOR'] = '1'
from onnet import netguard
netguard.require('proto_check')
from core.deployment_setup import get_random_deployment
dep = get_random_deployment('dryrun-' + sys.argv[1])
print('PROTO_CHECK', json.dumps({'simulated': dep['simulated'], 'ugs': len(dep['ugs']), 'popps': len(dep['popps']),
	'sites': sorted(set(p[0] for p in dep['popps'])), 'backend': dep.get('measurement_backend'), 'report': dep['prototype_2024']}))
