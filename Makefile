# One entry point for the tests. PY defaults to the python on PATH (the repo venv when activated).
PY ?= python3

.PHONY: test test-unit test-onnet selftest integration integration-onnet integration-quick

test: test-unit test-onnet                  ## everything fast: unit tests + the on-Internet suite

test-unit:                                  ## unit_tests/ under pytest (pytest.ini)
	$(PY) -m pytest

test-onnet:                                 ## tests_onnet/ fast tests, inside the dry run's empty network namespace (Linux)
	onnet/dryrun/isolate.sh $(PY) -m pytest tests_onnet -q -o addopts="" -m "not integration and not slow" -p no:cacheprovider

selftest:                                   ## the six-step on-Internet selftest (refusals, fast tests, runbook CLI, two rounds, resume)
	$(PY) -m onnet selftest --quick

integration-quick:                          ## every integration case at its quick setting (--quick where the script has one)
	@for f in integration_tests/verify_*.py; do echo "== $$f"; q=; grep -q -- "'--quick'" $$f && q=--quick; $(PY) $$f $$q || exit 1; done

integration:                                ## every integration case at its default setting (hours)
	@for f in integration_tests/verify_*.py; do echo "== $$f"; $(PY) $$f || exit 1; done

integration-onnet:                          ## on-Internet cases only: equivalence, paper table, bring-up rehearsal, selftest
	$(PY) integration_tests/verify_onnet.py
