# docs/onnet

Documentation of SCULPTOR's on-Internet experiment: the code in `onnet/`, its tests in
`tests_onnet/`, its studies in `experiments/onnet/`, and the testbed code in `testbed/`.
Start with `RUNBOOK.md` to operate it and `ARCHITECTURE.md` to read the code.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `RUNBOOK.md` | How to operate the experiment: offline rehearsal, the live run on PEERING, stopping and cleaning up. | operators; every command is checked by `tests_onnet/runbook_cli.sh` |
| `DRYRUN.md` | How the dry run works, then the dated decision log of the on-Internet work (what was decided, when and why). | readers |
| `RESULTS.md` | Every result table and measured number of the on-Internet work, with date, run and command. | readers; tables come from `experiments/onnet/` and `tests_onnet/` |
| `ARCHITECTURE.md` | Modules, call graph, settings. | readers |
| `CHANGES.md` | What the 2026-12-23 restructure changed and kept. | readers |
| `REFACTOR_BRIEF.md` | The brief given for the 2026-12-23 restructure. | readers |
| `onnet_port_20261205.patch` | The diff of the 2026-12-05 port of the on-Internet changes into the repository's existing files (`core/`, `README.md`); kept so the port can be reversed (`patch -R -p1`, see `DRYRUN.md`). | by hand |
| `README.md` | This file. | |
