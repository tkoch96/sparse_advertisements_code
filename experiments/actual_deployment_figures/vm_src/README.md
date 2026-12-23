# experiments/actual_deployment_figures/vm_src/

Code pulled read-only from the old flat-layout repo on the campus VM
(`~/sparse_advertisements_code`), kept so the real-deployment figures can be
regenerated exactly. It uses flat imports (`from constants import *`), so it
only works with this directory on `PYTHONPATH`, as `../run_plots.sh` sets it.
Do not edit or import it from the rest of the repo; it is a frozen snapshot.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `constants.py` | The old repo's constants (directories, colours, latency constants). | `../make_actual_deployment_plots.py` | frozen copy |
| `helpers.py` | The old repo's helpers; the `cymruwhois` import is guarded (the only local change). | `../make_actual_deployment_plots.py` | frozen copy |
| `paper_plotting_functions.py` | The old figure-styling helpers (`get_figure`, fonts). | `../make_actual_deployment_plots.py` | frozen copy |
| `wrapper_eval.py` | The old eval phases (failure resilience, etc.). | `eval_latency_failure.py` | frozen copy; reference only |
| `eval_latency_failure.py` | The old monolithic evaluation driver. Imports the old solver stack, which is not here, so it cannot run in this repo. | the original `make_actual_deployment_plots.py` only | frozen copy; reference only |
| `make_actual_deployment_plots.py` | The original plot script as it was on the VM. The edited copy one level up is the one that runs. | nothing | superseded by `../make_actual_deployment_plots.py` |
