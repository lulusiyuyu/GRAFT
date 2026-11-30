#!/usr/bin/env bash
# Fetch the upstream baseline repositories at the exact commits used in the paper and
# apply our patches. Upstream code is never committed to this repository: most of these
# repositories carry no license (see THIRD_PARTY_LICENSES.md), so we ship only this
# script, our local edits in baselines/patches/, and our own adapters in baselines/adapters/.
#
# Usage (from the repository root):
#   bash baselines/fetch.sh            # all repositories
#   bash baselines/fetch.sh HM4SR ATHWE
#   bash baselines/fetch.sh --list
#   GRAFT_UPSTREAM_DIR=/somewhere bash baselines/fetch.sh   # other destination
#   bash baselines/fetch.sh --no-patch HM4SR                # pristine checkout only
#
# Needs git and network access to github.com (configure a proxy for git yourself if your network needs one).
# Re-running is safe: an existing checkout is verified (commit + patch state) and kept.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${GRAFT_UPSTREAM_DIR:-$HERE/upstream}"
PATCHES="$HERE/patches"

# name | repository URL | commit | patch file (or -)
# The five classic models (GRU4Rec, NARM, SASRec, BERT4Rec, LightSANs) come from the
# pip package recbole==1.2.0 and need nothing here; MQSA-TED is our re-implementation.
REPOS=(
  "UniSRec|https://github.com/RUCAIBox/UniSRec.git|05aa5cba2809112c32808f70d16abc61c05c6538|-"
  "TedRec|https://github.com/RUCAIBox/TedRec.git|e6b3cb9e93b7cd70f96e0a6e772b1104bf01deb7|TedRec.json"
  "LLM-ESR|https://github.com/Applied-Machine-Learning-Lab/LLM-ESR.git|e5dc388c12509c88c65536ecd8d231325993d4ef|llm_esr.patch"
  "SGP4SR|https://github.com/changhongli1/SGP4SR.git|62e894afd23c171a4d43c5a5b2162e57b96baa5c|-"
  "HM4SR|https://github.com/SStarCCat/HM4SR.git|f1c0a15f0193846e6af71c2a02ae324fd647eeaf|HM4SR.json"
  "MCD4SR|https://github.com/Emy-cv/MCD4SR.git|28b380e70b00b8283f4390e95a96daa46a84eaf1|MCD4SR.json"
  "DMMD4SR|https://github.com/luweihai/DMMD4SR.git|f5e00a3ad6cb3325f5e727597fc1f80bf4c4bf2d|-"
  "ATHWE|https://github.com/lulusiyuyu/ATHWE.git|63e747e0ce70cf08db4b8dba5a9ebeb60ab7dce6|-"
  "TMMSRec|https://github.com/wangpp0602/TMMSRec.git|f75f18fccb0d8f7581763a4bf9c87d26880bf671|TMMSRec.json"
  "WEARec|https://github.com/xhy963319431/WEARec_With_RecBole.git|6dd9786fbddbe7b4f3b4d9bf79ff75d7ce21caba|WEARec.json"
)

apply_patch=1
want=()
for a in "$@"; do
  case "$a" in
    --no-patch) apply_patch=0 ;;
    --list) for r in "${REPOS[@]}"; do IFS='|' read -r n u c p <<<"$r"; printf '%-8s %s @ %s  patch=%s\n' "$n" "$u" "${c:0:12}" "$p"; done; exit 0 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) want+=("$a") ;;
  esac
done

mkdir -p "$DEST"
found=0
for r in "${REPOS[@]}"; do
  IFS='|' read -r name url commit patch <<<"$r"
  if [ "${#want[@]}" -gt 0 ]; then
    skip=1; for w in "${want[@]}"; do [ "$w" = "$name" ] && skip=0; done
    [ "$skip" = 1 ] && continue
  fi
  found=$((found + 1))
  dir="$DEST/$name"
  echo "== $name  ($url @ ${commit:0:12})"
  if [ ! -d "$dir/.git" ]; then
    staging="$(mktemp -d "$DEST/.fetch-$name.XXXXXX")"
    trap 'rm -rf -- "$staging"' EXIT
    git -C "$staging" init --quiet
    git -C "$staging" remote add origin "$url"
    git -C "$staging" fetch --quiet --depth 1 origin "$commit"
    git -C "$staging" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
    mv -T -- "$staging" "$dir"
    trap - EXIT
  fi
  head="$(git -C "$dir" rev-parse HEAD)"
  if [ "$head" != "$commit" ]; then
    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
      echo "   ERROR: $dir has local changes and is not at $commit; remove it and re-run" >&2; exit 1
    fi
    git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
  fi
  if [ "$patch" != "-" ] && [ "$apply_patch" = 1 ]; then
    pf="$PATCHES/$patch"
    if [[ "$patch" == *.json ]]; then
      "${PYTHON:-python3}" "$HERE/apply_upstream_edits.py" "$dir" "$pf"
    elif git -C "$dir" apply --check "$pf" 2>/dev/null; then
      git -C "$dir" apply --whitespace=nowarn "$pf"
      echo "   applied $patch"
    elif git -C "$dir" apply --reverse --check "$pf" 2>/dev/null; then
      echo "   $patch already applied"
    else
      echo "   ERROR: $patch neither applies nor is already applied in $dir" >&2; exit 1
    fi
  fi
done
if [ "${#want[@]}" -gt 0 ] && [ "$found" -ne "${#want[@]}" ]; then
  echo "unknown name in: ${want[*]}  (see --list)" >&2; exit 1
fi
echo "done: checkouts in $DEST"
