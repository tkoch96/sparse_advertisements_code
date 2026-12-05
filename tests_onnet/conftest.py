"""A live (non-replay) measurement appends to data/vultr_ingress_latencies_by_dst.csv by design.
Tests with noisy fake testbeds trigger that; put the file back the way the session found it."""
import os, pytest

_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'vultr_ingress_latencies_by_dst.csv')


@pytest.fixture(scope='session', autouse=True)
def _restore_data_csv():
	had = os.path.exists(_CSV)
	keep = open(_CSV).read() if had else None
	yield
	if had:
		open(_CSV, 'w').write(keep)
	elif os.path.exists(_CSV):
		os.remove(_CSV)
