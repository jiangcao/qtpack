# Targets of the local CI (sourced by ci/ci.sh on the dev host). One block per target; override any variable from the
# environment (e.g. CI_DAINT_ACCOUNT=lp82 ci/ci.sh -t daint).
#   SSH        ssh host alias (~/.ssh/config)
#   KIND       direct: stages run over ssh on the host itself; slurm: stages run in an sbatch job
#   ROOT       repo checkout on the target that holds the venv and the (untracked) inputs
#   SNAPS      where the code snapshots go, as the target sees it
#   LSNAPS     the same folder as the dev host sees it (direct targets on the shared NFS: the driver writes and reads it
#              locally); empty: the snapshot is streamed over ssh
#   PY         python of the target's venv
#   CACHE      folder for the regression's Sigma / bases (per run; deleted when the run passes)
#   STAGES     default stages
#   GPUS       GPUs (= ranks) of the regression
case $CI_TARGET in
attelas1|attelas2)
  SSH=$CI_TARGET KIND=direct
  ROOT=${CI_ATTELAS_ROOT:-/usr/scratch/zijin/jiacao/qtpack}
  SNAPS=${CI_ATTELAS_SNAPS:-/usr/scratch/zijin/jiacao/qtpack_ci}
  LSNAPS=${CI_ATTELAS_LSNAPS:-/scratch/jiacao/qtpack_ci}
  PY=$ROOT/.venv-aarch64/bin/python
  CACHE=${CI_ATTELAS_CACHE:-/scratch/jiacao/qtpack_ci_cache}      # the GH200 host's own /scratch, not the NFS
  STAGES=${CI_STAGES:-unit,release,regress}
  GPUS=1 ;;
daint)
  SSH=daint KIND=slurm
  ROOT=${CI_DAINT_ROOT:-/capstor/scratch/cscs/jcao/mg_modespace}
  SNAPS=${CI_DAINT_SNAPS:-$ROOT/ci}
  LSNAPS=
  PY=$ROOT/.venv-daint/bin/python
  CACHE=${CI_DAINT_CACHE:-$ROOT/cache_daint/ci}
  STAGES=${CI_STAGES:-unit,release,mpi,regress}
  GPUS=4
  ACCOUNT=${CI_DAINT_ACCOUNT:-c33}
  PARTITION=${CI_DAINT_PARTITION:-normal}
  TIME=${CI_DAINT_TIME:-01:00:00} ;;
*)
  echo "unknown target '$CI_TARGET' (attelas1, attelas2, daint)" >&2; exit 2 ;;
esac
