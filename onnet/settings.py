"""Switches for the on-Internet (real-mode) path. Stdlib only.

fast(name)   -> opt-in speed-up `name`: on when SCULPTOR_ONNET_<NAME>=1, or when the umbrella
                SCULPTOR_ONNET_FAST=1 is set and SCULPTOR_ONNET_<NAME> is not '0'.
legacy(name) -> re-enable a FIXED defect, for before/after tests only:
                SCULPTOR_ONNET_LEGACY_BUGS=all  or a comma list of names.
"""
import os

def fast(name):
	v = os.environ.get('SCULPTOR_ONNET_' + name)
	if v is not None:
		return v == '1'
	return os.environ.get('SCULPTOR_ONNET_FAST', '0') == '1'

def legacy(name):
	v = os.environ.get('SCULPTOR_ONNET_LEGACY_BUGS', '')
	if not v:
		return False
	return v == 'all' or name in v.split(',')

def env_float(name, default=None):
	v = os.environ.get(name)
	return default if v in (None, '') else float(v)
