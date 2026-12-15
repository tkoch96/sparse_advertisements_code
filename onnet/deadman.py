"""Dead-man switch: a system timer that withdraws everything unless it is pushed back.

    python -m onnet deadman arm [--hours H]     sudo systemd-run --on-active=<s> --unit=sculptor-onnet-deadman ... withdraw-all --blanket
    python -m onnet deadman status
    python -m onnet deadman disarm

The backend re-arms it at the start of every measurement call (safety.deadman_hours), so the
timer only fires when the driver has been silent for that long: killed, hung, machine half-dead.
A transient systemd timer survives the death of the process that armed it. It does not survive a
reboot: after a reboot the tunnels are down and nothing is exported, but run withdraw-all anyway
once they are back up.
"""
import os, sys, subprocess

from onnet import config as _config

UNIT = 'sculptor-onnet-deadman'


def _run(cmd):
	try:
		r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
		return r.returncode, (r.stdout.decode(errors='replace') + r.stderr.decode(errors='replace')).strip()
	except (OSError, subprocess.TimeoutExpired) as e:
		return 127, str(e)


def is_armed():
	rc, out = _run(['systemctl', 'is-active', UNIT + '.timer'])
	return rc == 0 and out.split("\n")[0].strip() == 'active'


def command(cfg):
	"""What the timer runs: withdraw-all with this configuration and, in a dry run, this sandbox."""
	cmd = [sys.executable, '-m', 'onnet']
	if os.environ.get('SCULPTOR_DRYRUN_DIR'):
		cmd += ['--dryrun', os.environ['SCULPTOR_DRYRUN_DIR']]
	else:
		cmd += ['--config', cfg['_file']]
	return cmd + ['withdraw-all', '--blanket']


def disarm():
	rc, out = _run(['sudo', '-n', 'systemctl', 'stop', UNIT + '.timer'])
	return rc == 0


def arm(cfg, hours=None, refresh=False):
	"""Arm (or, with refresh, push back) the timer. Raises RuntimeError when it cannot be armed."""
	hours = float(cfg['safety']['deadman_hours'] if hours is None else hours)
	if hours <= 0:
		raise RuntimeError("safety.deadman_hours is {}: the dead-man switch is disabled".format(hours))
	if is_armed():
		if not refresh:
			return False
		disarm()
	cmd = ['sudo', '-n', 'systemd-run', '--on-active={}'.format(int(hours * 3600)), '--unit=' + UNIT,
		'--working-directory=' + _config.REPO, '--setenv=PYTHONPATH=' + _config.REPO] + command(cfg)
	rc, out = _run(cmd)
	if rc != 0 or not is_armed():
		raise RuntimeError("could not arm the dead-man timer (exit {}): {}".format(rc, out[:300]))
	return True
