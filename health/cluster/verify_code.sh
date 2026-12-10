#!/bin/bash
# Is the code here the code on GitHub? Read-only; run on the cluster (or anywhere) from inside the repo:
#     bash health/cluster/verify_code.sh            # compares with the last fetched vph/main
#     FETCH=1 bash health/cluster/verify_code.sh    # fetch first (login node, after source health/cluster/offline/proxy_env.sh)
# Checks: 1) HEAD is the GitHub commit, 2) no tracked file differs from that commit (the cluster's patched
# installers are skip-worktree and listed separately), 3) a marker line of each recent fix is present.
cd "$(git rev-parse --show-toplevel)" || exit 1
REMOTE=${REMOTE:-vph}; BRANCH=${BRANCH:-main}; target=$REMOTE/$BRANCH
bad=0
ok()   { printf '  OK    %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; bad=$((bad + 1)); }

echo "== 1. commit"
[ -n "${FETCH:-}" ] && { git fetch -q "$REMOTE" || echo "  (fetch failed: proxy tunnel up? using the last fetched $target)"; }
head=$(git rev-parse --short HEAD); want=$(git rev-parse --short "$target" 2>/dev/null || echo "?")
echo "  here:   $(git log -1 --format='%h %cd %s' --date=format:'%F %R')"
echo "  GitHub: $(git log -1 --format='%h %cd %s' --date=format:'%F %R' "$target" 2>/dev/null || echo "no $target: git fetch $REMOTE")"
if [ "$head" = "$want" ]; then ok "HEAD is $target"
elif git merge-base --is-ancestor HEAD "$target" 2>/dev/null; then
  fail "behind $target by $(git rev-list --count HEAD.."$target") commit(s): bash health/cluster/cluster_pull.sh"
elif git merge-base --is-ancestor "$target" HEAD 2>/dev/null; then
  fail "ahead of $target by $(git rev-list --count "$target"..HEAD) commit(s) that are not on GitHub (git push)"
else fail "HEAD $head is not $target ($want)"; fi

echo "== 2. files"
dirty=$(git status --porcelain --untracked-files=no)
if [ -z "$dirty" ]; then ok "every tracked file matches commit $head"
else fail "tracked files differ from commit $head:"; echo "$dirty" | sed 's/^/          /'; fi
skipped=$(git ls-files -v | awk '/^S /{print $2}')
[ -n "$skipped" ] && echo "  (cluster-patched installers, kept on purpose: $(echo $skipped | wc -w) skip-worktree files)"

echo "== 3. fixes"
check() {  # file, fixed-string marker, description
  if grep -qF -- "$2" "$1" 2>/dev/null; then ok "$3"; else fail "$3   (no '$2' in $1)"; fi
}
check health/eval/common.py             'def stale_cached'                 'eval caches recompute rows whose audio changed'
check health/eval/common.py             '"--utt_list"'                     'evaluators take --utt_list/--tag subsets'
check health/eval/common.py             'def unit_of'                      'speaker-level scores per labels.csv unit'
check health/eval/eval_vowel.py         'unit_of(labels, u)'               'vowel bootstrap per unit'
check health/eval/eval_diagnosis.py     'n_spk_min < 2'                    'diagnosis skips a feature instead of returning'
check health/eval/check_outputs.py      'voice_mapping'                    'B4 voice-mapping level in checks/summary'
check health/eval/eval.sbatch           'git commit:'                      'eval jobs record the git commit'
check health/anonymize/anon.sbatch                'FORCE_COMPUTE'                    'anon jobs pass FORCE_COMPUTE through'
check anonymization/pipelines/nac/data.py "prefixes = {s.split('-', 1)[0]" 'B4 speaker voices ignore the dataset prefix'
check anonymization/modules/sttts_multi/prosody/extraction/ims_prosody_extraction.py \
      'torch.isfinite(pitch).all()'     'BM2 flat prosody for unvoiced utterances'

echo
if [ $bad -eq 0 ]; then echo "ALL OK: the code here is GitHub commit $head"; else echo "$bad problem(s) above"; fi
exit $bad
