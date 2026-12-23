"""onnet/settings.py declares every on-Internet environment variable the code reads."""
import os, re, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIXES = ('SCULPTOR_ONNET_', 'SCULPTOR_DRYRUN_', 'SCULPTOR_SEAM_', 'SCULPTOR_FAKE_TESTBED', 'SCULPTOR_MEAS_STORE', 'SCULPTOR_REALBIN_')
NOT_SETTINGS = {'SCULPTOR_DRYRUN_UNUSED_KEY_ENV'}     # a deliberately unset variable NAME handed to the Atlas client


def _referenced():
	files = glob.glob(os.path.join(ROOT, 'onnet', '**', '*.py'), recursive=True) + glob.glob(os.path.join(ROOT, 'onnet', '**', '*.sh'), recursive=True) \
		+ glob.glob(os.path.join(ROOT, 'core', '*.py'))
	names = set()
	for fn in files:
		for m in re.finditer(r'\b(SCULPTOR_[A-Z0-9_]*[A-Z0-9])\b', open(fn, errors='replace').read()):
			if m.group(1).startswith(PREFIXES):
				names.add(m.group(1))
	return names - NOT_SETTINGS


def test_every_onnet_variable_is_declared():
	from onnet import settings
	missing = sorted(n for n in _referenced() if n not in settings.SETTINGS)
	assert missing == [], 'declare these in onnet/settings.py: {}'.format(missing)


def test_every_declared_variable_is_used():
	from onnet import settings
	used = _referenced()
	unused = sorted(n for n in settings.SETTINGS if n.startswith(PREFIXES) and n not in used)
	assert unused == [], 'declared but read nowhere: {}'.format(unused)


def test_effective_reports_sources(monkeypatch):
	from onnet import settings
	monkeypatch.setenv('SCULPTOR_ONNET_FAST', '1')
	monkeypatch.setenv('SCULPTOR_LIVE_CONFIRM', 'secret-phrase')
	for n in ('SCULPTOR_ONNET_RELOAD_ONCE', 'SCULPTOR_MEAS_STORE'):   # other tests in the run may have set them
		monkeypatch.delenv(n, raising=False)
	rows = {r[0]: r for r in settings.effective()}
	assert rows['SCULPTOR_ONNET_FAST'][1:3] == ('1', 'environment')
	assert rows['SCULPTOR_ONNET_RELOAD_ONCE'][1:3] == ('1', 'SCULPTOR_ONNET_FAST')
	assert rows['SCULPTOR_LIVE_CONFIRM'][1] == 'set'
	assert rows['SCULPTOR_MEAS_STORE'][1:3] == ('0', 'default')
