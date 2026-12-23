# cluster/

VM and cluster management: start a box, push the repo, run an experiment,
watch it, pull everything back, stop the box.

## The interface

Four commands cover the whole loop. Everything else in this directory is
either a helper of these or an older campaign-specific script.

```bash
python -m cluster.vmctl  list                       # what exists, what it costs
python -m cluster.vmctl  start head --disk 300      # start + grow the disk
python -m cluster.expctl push   head                # rsync the code
python -m cluster.expctl launch head --preset dpsweep --label smoke \
        --dpsizes 3,5,10 --nsim 1 --max-iter 10 --plot \
        --probe-n prefixes            # optional measurement budget
python -m cluster.expctl watch  <run_id>            # pulls every tick
python -m cluster.vmctl  stop   head                # harvest-gated
```

`head`, `preflight`, `oldhead` are aliases from `vms.json`. Two instances
share the Name tag `ray-sculptor-head`, which is why the alias file
exists.

## The two contracts these tools enforce

**1. A log is never left on a box that gets stopped.**

Too many experiments have been paid for and then never read. So the pull
happens on every path, not on the path someone remembers to take:

| when | what pulls |
|---|---|
| `expctl status` | pulls before it reports (`--no-pull` opts out) |
| `expctl watch` | every tick, plus once more when the process exits |
| `expctl kill` | after the kill |
| the dashboard refresh loop | `cluster.harvest_all` every 180 s, unattended |
| `vmctl stop` | pulls all live runs, then **refuses to stop** if any bytes are still only on the VM |
| `.claude` PreToolUse hook | blocks `aws ec2 stop-instances`, `ray down`, `teardown.sh` and points at `vmctl stop` |
| `.claude` Stop hook | won't let a turn end silently while the alert JSON says a VM is up |

`vmctl stop --force` still exists for the genuine "yes, abandon it" case,
and prints exactly what it is abandoning.

`vmctl stop` distinguishes two cases, because a live log grows between the
harvest and the byte check — comparing bytes against a running process
always shows a gap, and a gate that always blocks just teaches everyone to
type `--force`:

- **process alive** → refuse on those grounds (stopping the VM kills a
  running experiment). `--kill` ends it deliberately, then harvests.
- **process dead** → harvest, compare bytes, retry once to absorb a
  process that exited mid-harvest. A gap then is real.

The Stop hook can be *satisfied* rather than merely repeated:

```bash
python -m cluster.expctl ack <run_id> --minutes 30 --reason "why"
```

It expires, it is tied to one run id, and it is void the moment the run
stops — a finished or failed run alarms immediately regardless.

Do **not** pipe `expctl watch` (`watch ... | tail`): the pipe hands you
`tail`'s exit code, which reported 0 for a FAILED run on 2026-08-21.


**2. `rc == 0` is not success.**

On 2026-08-20 a cell exited 0 in six seconds after a silently-failed
hot-start; the queue read that as success and `rmtree`'d eleven hours of
checkpoints. `expctl.verdict()` therefore judges from the log:

| verdict | meaning |
|---|---|
| `done` | completion banner present, rc 0, nothing in the log to read |
| `done-dirty` | finished, but there are tracebacks / a disk warning / a failed size |
| `suspect` | **rc 0 with no completion banner** — the 08-20 shape. Do not trust the numbers |
| `failed` | nonzero rc |
| `running` | still going |

The dashboard card shows the verdict, not the exit code.

## Disk

`vmctl start` grows the root volume to `SCULPTOR_VM_MIN_DISK_GB` (default
300) and extends the partition and filesystem, so the space is usable
rather than merely allocated. gp3 is $0.08/GB-month: 50 → 300 GB costs
about **$0.03/hr against a $3.83/hr box**. A full disk killed an 11-hour
actual-32 run at iteration 125 and destroyed its checkpoints on the way
down — this is a default, not a flag to remember.

Note EBS allows one resize per volume per 6 hours; `vmctl` reports that
and carries on rather than retrying.

The launcher also samples free disk every 60 s into `sysmon.jsonl` and
shouts `DISKLOW` into the log once when it drops under `--disk-floor`
(25 GB default). It does not kill anything — it makes the death
predictable, and the dashboard plots the slope.

## Running the actual experiment

`expctl launch --preset dpsweep` drives
`evaluations/evaluate_over_deployment_sizes.py`. Its flags, the
result-cache trap, and the env knobs that change what you measure are
documented in
[../evaluations/RUNNING_THE_DEPLOYMENT_SWEEP.md](../evaluations/RUNNING_THE_DEPLOYMENT_SWEEP.md).

## Dashboards

Every launched run gets a dashboard section automatically. There is no
per-experiment registry entry to write: `dashboard/cluster_runs.py`
discovers whatever `expctl` has harvested and builds the **Cluster runs**
tab (first tab) on the next refresh cycle.

Each section shows the status card (verdict, VM, elapsed, cost so far,
disk, last-harvest time), a per-deployment-size progress table with wall
time and sec/sim, the timing figures, and the tail of the log — so a
failure is readable in the browser instead of needing an ssh.

Served by the loop already running: `python -m dashboard.refresh --loop 180`
→ http://localhost:8643 (the `Cluster runs` tab).

## Files

Status: blank = in use; "campaign-era" = written for the 2026-08 AWS campaigns, no boxes run today (see "The boxes").

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `vmctl.py` | VM lifecycle: list, start (grows the disk), stop (harvest-gated), terminate, df, grow-disk, ssh, status. | `python -m cluster.vmctl <verb> <alias>` | |
| `expctl.py` | Experiment lifecycle: push code, launch a preset, status, watch, pull, kill, ack, finish; judges runs from the log (`verdict()`). | `python -m cluster.expctl <verb> ...` | |
| `vmlib.py` | Shared plumbing for `vmctl` and `expctl`: EC2 lookup, ssh/rsync, the local run registry, the alert-JSON contract. | imported by the two CLIs | |
| `harvest_all.py` | Pulls every live run's logs and results; a no-op when nothing runs, safe from cron. | `python -m cluster.harvest_all [--quiet]`; the dashboard refresh loop | |
| `dashloop.py` | Fast refresh loop for the dashboard's Cluster runs tab only (every 30 s), separate from the full `dashboard/refresh.py` loop. | `python -m cluster.dashloop [--interval N \| --once]` | |
| `depstorectl.py` | Ops for the global deployment/eval store (`core/depstore.py`): ls, fsck, why-miss, mirror to S3, ingest a legacy pickle. | `python -m cluster.depstorectl <verb>` | |
| `vms.json` | Friendly aliases (`head`, `preflight`, `oldhead`) for instance ids, with notes. | read by `vmlib.py` | instances terminated 2026-10-03 |
| `queue_governor.json` | Live-tunable RAM governor settings for `run_n_sweep_queue` (max active cells, RAM target); the live copy sits at `~/queue_governor.json` on the head. | read by `experiments/ablation/run_n_sweep_queue.py` | template |
| `ray-cluster.yaml` | Ray autoscaler config. **Last touched 2026-05-23** — verify before any `ray up`. The tools above do not use it. | `ray up cluster/ray-cluster.yaml` | stale |
| `teardown.sh` | Last-resort cost control: tears down the Ray cluster and checks nothing tagged `project=sculptor` is still billing. | `./cluster/teardown.sh [yaml]` | |
| `cluster_dashboard.py` | Older ops dashboard: pulls cluster logs, stores timing stats in SQLite under `~/sculptor_dashboard/`, redraws plots. | `sculptor_dashboard_refresh.sh` (cron, every 10 min) | campaign-era |
| `sculptor_dashboard_refresh.sh` | Cron wrapper that runs `cluster_dashboard.py` and regenerates its `index.html`. Hard-codes an old checkout path. | cron | campaign-era |
| `plot_phase_timings.py` | Parses `[mem]` tags from sweep logs into per-phase timing plots. | `cluster_dashboard.py`; by hand | |
| `kill_zombie_workers.py` | Kills Ray actor processes left running on a worker node after the driver died. | by hand on the cluster | campaign-era |
| `hooks/` | Claude Code hooks: block unguarded VM stops, do not end a turn while a VM is up. See [hooks/README.md](hooks/README.md). | `.claude/settings.json` | |
| `manifests/` | Queue manifests of past campaigns. See [manifests/README.md](manifests/README.md). | `run_n_sweep_queue --manifest` | archival |
| `fleet/` | Multi-VM share-nothing bootstrap (SCALE-500). See [fleet/README.md](fleet/README.md). | `python -m cluster.fleet.<module>` | campaign-era |

`watch_v3.sh`, `chain_v3.sh` and `send_report.py`, listed here before, are no longer in this directory.

## The boxes

> **2026-10-03: there are no boxes.** After the paper submission Tom asked for all VMs off and for storage to cost
> $5-10/month without deleting anything. Decision taken (Tom: "go", 2026-10-03): image every stopped box as an
> AMI, terminate the instances (their three 300 GB root volumes were $72/month, billed stopped or not), deregister
> the AMIs, and keep the snapshots in the **EBS Snapshot Archive tier** ($0.0125/GB-month, 90-day minimum).
> The three snapshots store 718 GB -> ~$9/month total. Nothing was deleted; restoring takes 24-72 h.

| former alias | former instance | snapshot (archive tier) | stored | what is on it |
|---|---|---|---|---|
| `head` / storage box | `i-0428c395787bc3ca0` (m8g.4xlarge, was 107.22.173.189) | `snap-0fd2729bc0c6e93aa` | 245 GB | repo, `cache/` (incl. the 4.5 GB latency CSV, APNIC shards), `depstore/`, `paper_artifacts/`, `backups/`, the public dash, everything in `STORAGE_BOX_PICKLES.md` |
| `preflight` / compute | `i-04d7439fa93efaf2a` (m8g.48xlarge) | `snap-0eaeebd08482a3785` | 178 GB | APNIC chain 3/5 training run dirs (`runs/`), their logs |
| `oldhead` (other session) | `i-09a6ff2823b0bb304` (r8g.24xlarge) | `snap-0c79916426ad91adc` | 294 GB | ablation/probe campaign boxes' state |

**To bring a box back** (any of them):

1. `aws ec2 restore-snapshot-tier --snapshot-id <snap> --permanent-restore` (or `--temporary-restore-days N`);
   wait until `describe-snapshots` shows `StorageTier: standard` (24-72 h; restore fee ~$0.03/GB).
2. Register an AMI from it: `aws ec2 register-image --name sculptor-restore --architecture arm64 --virtualization-type hvm
   --ena-support --boot-mode uefi --root-device-name /dev/sda1 --block-device-mappings
   'DeviceName=/dev/sda1,Ebs={SnapshotId=<snap>,VolumeType=gp3}'`
3. Launch it with `python -m cluster.vmctl` (new public IP; the old Elastic IP was released). Pick a root volume no
   larger than needed: the 300 GB defaults are what made storage expensive.

Still registered, deliberately: `ami-03a43f84a805ef267` (`sculptor-fleet-1787000106`, the `fleet/` bootstrap image,
50 GB standard-tier snapshot `snap-069eec4e638428246`, ~$2.50/month). Archiving it would save ~$2/month but needs the
AMI deregistered first; not done without Tom's say-so.

Billing visibility: the `ray-cluster` IAM user cannot call Cost Explorer or CloudTrail (AccessDenied); spend has
to be read in the Billing console by the account owner.

## Live cron

```
*/10 * * * * .../cluster/sculptor_dashboard_refresh.sh >> ~/sculptor_dashboard/refresh.log
*/3  * * * * ~/sculptor_dashboard/eods_dash_autocheck.sh
*/10 * * * * ~/.sculptor_cluster_alert/liveness_check.py
0 */3 * * * ~/.sculptor_cluster_alert/heartbeat.py
```

The 3-minute autocheck restarts `python -m dashboard.refresh --loop 180`
if it dies, so **the refresh loop self-heals** — stop the cron before
doing surgery on dashboard code, or it will resurrect a half-migrated loop.

`~/.sculptor_cluster_alert/active_cluster.json` is the contract the
liveness cron watches: it pages Tom when the file disagrees with AWS.
`vmctl` writes it on every start and stop, so nothing else should need to.

## SSH

The boxes are reachable **directly from the Mac** — the subnet
auto-assigns a public IP on start and the security group allows `:22`.
The two-hop-via-head recipe in older notes is a fallback, not a
requirement. Public IPs change on stop/start (the Elastic IP `head` used to hold was
released on 2026-10-03); the tools always re-resolve, and nothing caches an
address across a stop.
