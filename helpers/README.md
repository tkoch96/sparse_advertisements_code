# helpers/

Constants and general utilities. No SCULPTOR logic lives here — if something
needs the solver, it belongs in `core/`.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `constants.py` | Project-wide constants: `NO_ROUTE_LATENCY` (30000, the no-route sentinel, also used in LP arithmetic), `NON_SIMULATED_LINK_CAPACITY`, `RUN_DIR`, `CACHE_DIR`, the dpsize → PoP-count mapping. The most depended-on file in the repo. | `from helpers.constants import *` nearly everywhere | |
| `helpers.py` | Catch-all utilities: file paths, IP / prefix / ASN parsing, `log_mem` (the standard `[mem]` line), dpsize → worker-count heuristics, CDF and figure helpers. | `from helpers.helpers import *` nearly everywhere | |
| `figpaths.py` | `fig_path`: routes dashboard figures to `figures/dashboards/<dashboard>/` by filename prefix (most specific rule first; unmatched names go to `dashboards/misc/`). | `dashboard/`, `evaluations/objectives/_objective_eval_base.py`, `experiments/eods/` | |
| `lazy_import.py` | Import-on-first-use proxies for matplotlib, geopy and scipy.signal/ndimage, so Ray workers that never plot do not pay ~70 MB each for them. | `helpers.py`, `core/test_polyphase.py` | |
| `paper_plotting_functions.py` | Paper-quality matplotlib styling (TrueType fonts, sizes) and `get_figure`. | imported by plotting code | |
| `timelog.py` | Startup call-graph timing, activated by `SCULPTOR_STARTUP_TIMELOG=1`; prints `[tl]` lines for slow calls. | `experiments/eods/run_eods_cell.py`, the Ray actor `__init__` | |

`from helpers.helpers import *` reads awkwardly but is deliberate — the package
is `helpers`, the module inside it is `helpers.py`.

**`NO_ROUTE_LATENCY` is a sentinel, not a latency.** Using it as an axis bound
(`set_xlim([-NO_ROUTE_LATENCY/2, 0])`) made every real curve collapse onto x=0
and read as an empty panel. Fit axes to the data.
