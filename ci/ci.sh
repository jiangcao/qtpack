#!/bin/bash
# Local CI: test a commit (or the working tree) of this repo on a GPU host, from the dev host.
#   ci/ci.sh [-t attelas1|attelas2|daint] [-r REF | -w] [-s STAGES] [-d] [-k]
#   ci/ci.sh -t TARGET --wait ID           wait for / collect a run started with -d
#   -t  target (default attelas1); settings in ci/config.sh
#   -r  commit, branch or tag to test (default HEAD); -w: the working tree (tracked files, uncommitted changes included)
#   -s  stages, comma list (default per target): unit (pytest tests/), release (pytest of release/qtx_modespace and
#       release/qtxmg), mpi (tests/dist_mpi.py cpu / mpi / nccl on 4 ranks, daint), regress (MoS2/HfO2 2808a against
#       release/qtxmg/tests/regression/ref/2808a.json: T, N and iterations; Sigma and bases built from scratch)
#   -d  start and return; -k keep the snapshot on the target after a pass (always kept after a failure)
# The code under test is a `git archive` snapshot of the commit (+ the current ci/ folder, so older commits run the same
# stages) at <SNAPS>/<ID> on the target; venv and inputs come from the target's checkout. attelas: started over ssh, runs
# on the host itself (GPU 0); daint: one sbatch job (1 node, 4 GPUs, normal partition, 1 h, by default).
# Results: results_ms/ci/<ID>/ (summary.tsv, one log per stage, regress_2808a.json), one line per run in
# results_ms/ci/history.tsv. Exit code 0 when every stage passed.
set -euo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$REPO"
CI_TARGET=attelas1 ref=HEAD worktree=0 stages= detach=0 keep=0 waitid=
while [ $# -gt 0 ]; do
  case $1 in
    -t) CI_TARGET=$2; shift ;;
    -r) ref=$2; shift ;;
    -w) worktree=1 ;;
    -s) stages=$2; shift ;;
    -d) detach=1 ;;
    -k) keep=1 ;;
    --wait) waitid=$2; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
source ci/config.sh
RES=$REPO/results_ms/ci
mkdir -p "$RES"
rsh() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$SSH" "$@"; }

start() {
  local sha desc tmp
  if [ $worktree = 1 ]; then
    sha=$(git stash create); [ -n "$sha" ] || sha=$(git rev-parse HEAD)
    desc="working tree on $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
    ID=$(date +%Y%m%d-%H%M%S)-$(git rev-parse --short HEAD)-wt-$CI_TARGET
  else
    sha=$(git rev-parse --verify "$ref^{commit}")
    desc="$ref $(git log -1 --format='%h %s' "$sha")"
    ID=$(date +%Y%m%d-%H%M%S)-$(git rev-parse --short "$sha")-$CI_TARGET
  fi
  STAGES=${stages:-$STAGES}
  [ ! -e "$RES/$ID" ] || { echo "run $ID exists" >&2; exit 3; }
  mkdir -p "$RES/$ID"
  printf 'target=%s\nsha=%s\nstages=%s\ndesc=%q\nt0=%s\n' "$CI_TARGET" "$sha" "$STAGES" "$desc" "$(date +%s)" > "$RES/$ID/meta"
  if [ -n "$LSNAPS" ]; then tmp=$LSNAPS/$ID; else tmp=$(mktemp -d); fi
  mkdir -p "$tmp/ci-out"
  git archive "$sha" | tar -x -C "$tmp"
  mkdir -p "$tmp/ci"; cp ci/stages.sh ci/daint.sbatch "$tmp/ci/"
  echo "$sha $desc" > "$tmp/ci-out/commit"
  if [ -z "$LSNAPS" ]; then
    tar -c -C "$tmp" . | rsh "mkdir -p $SNAPS/$ID && tar -x -C $SNAPS/$ID"
    rm -rf "$tmp"
  fi
  local env="CI_ROOT=$ROOT CI_PY=$PY CI_CACHE=$CACHE CI_GPUS=$GPUS CI_ID=$ID"
  if [ "$KIND" = direct ]; then
    rsh "bash -c 'cd $SNAPS/$ID && $env nohup bash ci/stages.sh $STAGES > ci-out/stages.log 2>&1 < /dev/null &'"
    echo "jid=" >> "$RES/$ID/meta"
  else
    local jid
    jid=$(rsh "cd $SNAPS/$ID && sbatch --parsable -A $ACCOUNT -p $PARTITION -t $TIME --export=ALL,${env// /,} ci/daint.sbatch $STAGES")
    echo "jid=$jid" >> "$RES/$ID/meta"
    echo "daint job $jid"
  fi
  echo "ci $ID on $CI_TARGET: $desc; stages $STAGES"
}

finished() {   # prints PASS / FAIL once the run is over, nothing before
  if [ "$KIND" = direct ]; then
    cat "$LSNAPS/$ID/ci-out/done" 2>/dev/null || true
  else
    local s
    s=$(rsh "sacct -j $jid -X -n -P -o State" 2>/dev/null | head -1) || return 0
    case $s in ""|PENDING|RUNNING|REQUEUED|CONFIGURING|COMPLETING|RESIZING|SUSPENDED) ;;
      *) rsh "cat $SNAPS/$ID/ci-out/done 2>/dev/null || echo 'FAIL (job $s)'" ;; esac
  fi
}

collect() {
  if [ "$KIND" = direct ]; then cp -r "$LSNAPS/$ID/ci-out/." "$RES/$ID/"
  else rsh "tar -c -C $SNAPS/$ID/ci-out ." | tar -x -C "$RES/$ID"; fi
}

wait_run() {
  source <(grep -E '^(target|sha|stages|desc|t0|jid)=' "$RES/$ID/meta")
  local r= n=0 seen=0 dt=15
  if [ "$KIND" = slurm ]; then dt=60; fi
  while [ -z "$r" ]; do
    sleep $dt
    r=$(finished)
    if [ "$KIND" = direct ] && [ -f "$LSNAPS/$ID/ci-out/summary.tsv" ]; then   # stages as they finish
      n=$(wc -l < "$LSNAPS/$ID/ci-out/summary.tsv")
      if [ "$n" -gt "$seen" ]; then sed -n "$((seen + 1)),${n}p" "$LSNAPS/$ID/ci-out/summary.tsv"; seen=$n; fi
    fi
    if [ -z "$r" ] && [ $(( $(date +%s) - t0 )) -gt "${CI_TIMEOUT:-14400}" ]; then r="FAIL (no result after ${CI_TIMEOUT:-14400} s)"; fi
  done
  collect
  echo "=== $ID ($target, $desc): $r after $(( $(date +%s) - t0 )) s"
  cat "$RES/$ID/summary.tsv" 2>/dev/null || true
  local s
  for s in $(awk '$2 == "FAIL" {print $1}' "$RES/$ID/summary.tsv" 2>/dev/null); do
    echo "--- $s.log (last 30 lines)"; tail -30 "$RES/$ID/$s.log"
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ID" "$target" "${sha:0:12}" "$stages" "${r%% *}" "$(( $(date +%s) - t0 ))" "$desc" >> "$RES/history.tsv"
  if [ "${r%% *}" = PASS ] && [ $keep = 0 ]; then
    if [ -n "$LSNAPS" ]; then rm -rf "${LSNAPS:?}/${ID:?}"; else rsh "rm -rf $SNAPS/${ID:?}"; fi
  else
    echo "snapshot kept: $SSH:$SNAPS/$ID"
  fi
  echo "results: $RES/$ID"
  [ "${r%% *}" = PASS ]
}

{   # one block, parsed before it runs: editing this file during a run does not disturb the run
if [ -n "$waitid" ]; then
  ID=$waitid
  [ -f "$RES/$ID/meta" ] || { echo "no run $ID in $RES" >&2; exit 2; }
  grep -q "^target=$CI_TARGET$" "$RES/$ID/meta" || { echo "run $ID is not on $CI_TARGET" >&2; exit 2; }
  wait_run; exit
fi
exec 9> "$RES/.lock-$CI_TARGET"
flock -n 9 || { echo "another CI run on $CI_TARGET is active (results_ms/ci/.lock-$CI_TARGET)" >&2; exit 3; }
start
if [ $detach = 1 ]; then echo "collect with: ci/ci.sh -t $CI_TARGET --wait $ID"; exit 0; fi
wait_run
exit
}
