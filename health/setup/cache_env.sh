# Sourced by the health/ scripts. Keeps model caches inside the repo instead of ~/.cache
# (home quotas are small, and compute nodes must find what the login node downloaded).
_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HF_HOME="$_repo/.cache/huggingface"
export TORCH_HOME="$_repo/.cache/torch"
export XDG_CACHE_HOME="$_repo/.cache"
export NEW_INSTALL_TRIGGER=no   # never wipe an installed pipeline from inside a job
# The login node's /tmp sits on a 25 GB system disk shared by everyone; pip builds there filled it
# ("No space left on device"). Outside Slurm jobs, keep temp files in the repo (home has ~800 GB).
if [ -z "$SLURM_JOB_ID" ]; then
  export TMPDIR="$_repo/.cache/tmp"
  mkdir -p "$TMPDIR"
fi
# DKUCC cannot reach huggingface.co; the public mirror works directly (checked 2026-11-04).
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
unset _repo
