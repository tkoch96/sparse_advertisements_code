# cluster/hooks/

Claude Code hooks that enforce the cluster contracts in `cluster/README.md`
(a VM is never stopped over unharvested logs, and an agent never ends a turn
while a VM is quietly running). Both are wired up in `.claude/settings.json`
and read the Claude Code hook JSON on stdin; exit code 2 blocks.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `guard_vm_stop.py` | PreToolUse(Bash) hook: blocks `aws ec2 stop-instances`, `ray down`, `teardown.sh` and similar unguarded stops, and points at `vmctl stop`, which harvests first. | Claude Code, before each Bash call | |
| `remind_live_vm.py` | Stop hook: if `~/.sculptor_cluster_alert/active_cluster.json` says a VM is up, blocks the end of the turn once with what is running, its hourly cost and any unharvested bytes. Offline (no EC2 or ssh calls). | Claude Code, at the end of each turn | |
