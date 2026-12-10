#!/bin/bash
# Update the CLUSTER's code from GitHub (Donik04/Voice-Privacy-for-Health, main) without touching the
# cluster's patched installers. Run on the LOGIN node, from inside the repo, in an SSH session with the laptop
# proxy tunnel, after `source health/cluster/offline/proxy_env.sh` (the cluster cannot reach GitHub by itself).
#
#   First time (this script is not on the cluster yet):
#     git remote add vph https://github.com/Donik04/Voice-Privacy-for-Health.git && git fetch vph
#     git show vph/main:health/cluster/cluster_pull.sh > /tmp/cluster_pull.sh && bash /tmp/cluster_pull.sh
#   Every later update:
#     bash health/cluster/cluster_pull.sh
#   Without a GitHub login on the cluster: push from the LAPTOP over SSH instead (repo root, Git Bash)
#     git push dkucc:STATS-402/Voice-Privacy-Challenge-2026 HEAD:refs/remotes/vph/main
#   then on the cluster:  NO_FETCH=1 bash health/cluster/cluster_pull.sh   (first time: git show ... as above)
#
# What it does:
#  * Installers (install.sh, 00_install.sh, requirements.txt) keep the cluster's exact bytes, whatever the repo
#    has. Changing them changes their install hash, and env.sh would then wipe and reinstall assets that cannot
#    be downloaded on the offline compute nodes. They are marked skip-worktree, so `git status` ignores them.
#    Installers that differ from the repo version are listed at the end (apply such changes by hand, if ever).
#  * Other files changed by hand on the cluster (copies from old fix bundles) that this update also changes are
#    replaced by the repo version; untracked files that the update adds (e.g. hand-copied health/ scripts) too.
#  * Everything replaced is copied to ~/git_sync_backups/<time>/ first.
#  * Refuses while you have queued or running Slurm jobs (they would run half-updated code): ALLOW_RUNNING=1
#    overrides that, except for updates that move or delete files.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
REMOTE=${REMOTE:-vph}; BRANCH=${BRANCH:-main}; LOCAL=${LOCAL:-health-study}
URL=${URL:-https://github.com/Donik04/Voice-Privacy-for-Health.git}

git remote get-url "$REMOTE" >/dev/null 2>&1 || git remote add "$REMOTE" "$URL"
if [ -n "${NO_FETCH:-}" ]; then
  # the laptop pushed the code straight into this repo over SSH (no GitHub login or proxy needed here):
  #   laptop:  git push dkucc:STATS-402/Voice-Privacy-Challenge-2026 HEAD:refs/remotes/vph/main
  echo "NO_FETCH: using $REMOTE/$BRANCH as pushed from the laptop: $(git log -1 --format='%h %cd %s' --date=format:'%F %R' "$REMOTE/$BRANCH")"
else
  git fetch "$REMOTE"
fi
target="$REMOTE/$BRANCH"

# Queued jobs keep a copy of their batch script, but that copy calls other scripts by path when it runs
# (or restarts after a requeue). An update that moves or deletes files therefore waits for an empty queue,
# even with ALLOW_RUNNING=1.
jobs=$(command -v squeue >/dev/null && squeue -h -u "$USER" -t PENDING,RUNNING,CONFIGURING,SUSPENDED -o %i 2>/dev/null || true)
if [ -n "$jobs" ]; then
  gone=$(git diff --name-only --diff-filter=DR HEAD "$target")
  if [ -n "$gone" ]; then
    echo "STOP: this update moves or deletes $(wc -l <<<"$gone") files, e.g. $(head -1 <<<"$gone"),"
    echo "and you have queued or running Slurm jobs (squeue -u $USER) that may still call them. Update when they are done."
    exit 1
  elif [ -z "${ALLOW_RUNNING:-}" ]; then
    echo "STOP: you have queued or running Slurm jobs (squeue -u $USER). Update when they are done,"
    echo "or rerun with ALLOW_RUNNING=1."; exit 1
  fi
fi
before=$(git rev-parse --short HEAD)
bk=~/git_sync_backups/$(date +%Y%m%d-%H%M%S)
save() { mkdir -p "$bk/$2/$(dirname "$1")"; cp -p "$1" "$bk/$2/$1"; }
# the VPC installers (health/requirements.txt is ours and is updated like any other file)
is_installer() { [[ $1 =~ (^|/)(install\.sh|00_install\.sh|requirements\.txt)$ && $1 != health/* ]]; }
incoming=$(git diff --name-only HEAD "$target")
in_incoming() { grep -qxF -- "$1" <<<"$incoming"; }

# 1. installers: keep the cluster's bytes (modified ones, earlier skip-worktree ones, and every one the update
#    would change), and let git see them unmodified for the switch
declare -A keep=()
while read -r f; do [ -n "$f" ] && keep[$f]=1; done < <(git ls-files -v | awk '/^S /{print $2}')
while read -r f; do [ -n "$f" ] && is_installer "$f" && keep[$f]=1; done < <(git diff --name-only)
while read -r f; do [ -n "$f" ] && is_installer "$f" && [ -e "$f" ] && keep[$f]=1; done <<<"$incoming"
for f in "${!keep[@]}"; do
  [ -e "$f" ] || { unset "keep[$f]"; continue; }
  git update-index --no-skip-worktree -- "$f" 2>/dev/null || true
  save "$f" installers
  git checkout -- "$f" 2>/dev/null || true
done

# 2. other hand-changed tracked files that the update also changes: the repo version wins
replaced=()
while read -r f; do
  [ -n "$f" ] || continue; is_installer "$f" && continue
  if in_incoming "$f"; then save "$f" replaced; git checkout -- "$f"; replaced+=("$f"); fi
done < <(git diff --name-only)

# 3. untracked files where the update adds a tracked file
while read -r f; do
  [ -n "$f" ] && [ -e "$f" ] || continue
  save "$f" replaced; rm -f "$f"; replaced+=("$f (was untracked)")
done < <(git diff --name-only --diff-filter=A HEAD "$target")

# 4. switch to the repo version
if [ "$(git rev-parse --abbrev-ref HEAD)" = "$LOCAL" ]; then
  git merge --ff-only "$target"
else
  git checkout -B "$LOCAL" "$target"
fi
git branch --set-upstream-to="$target" "$LOCAL" >/dev/null

# 5. put the cluster's installers back and hide them from git
differs=()
for f in "${!keep[@]}"; do
  cp -p "$bk/installers/$f" "$f"
  git update-index --skip-worktree -- "$f"
  cmp -s <(git show "$target:$f" 2>/dev/null) "$f" || differs+=("$f")   # (git diff skips skip-worktree)
done

echo
echo "updated $before -> $(git log -1 --format='%h %s')"
echo "installers kept as they were on the cluster (skip-worktree): ${#keep[@]}"
[ ${#differs[@]} -gt 0 ] && printf '   differs from the repo version: %s\n' "${differs[@]}"
if [ ${#replaced[@]} -gt 0 ]; then
  echo "replaced by the repo version (old copies in $bk/replaced/):"; printf '   %s\n' "${replaced[@]}"
fi
echo "backups: $bk"
git status --short | grep -v '^??' | sed 's/^/   still modified: /' || true
