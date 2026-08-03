#!/usr/bin/env bash
# Sync local doc/paper/ to the linked Overleaf project via Git.
# Auth: OVERLEAF_GIT_TOKEN or repo .overleaf_token (or Plasticity_Multiphysics fallback).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PAPER_DIR="$ROOT/doc/paper"
PROJECT_ID="${OVERLEAF_PROJECT_ID:-69f8eb5d99e743bf450544bb}"
WORKDIR="${OVERLEAF_WORKDIR:-/tmp/overleaf-paper-sync-${PROJECT_ID}}"

# Gate: writing + reference protocols must travel with the manuscript.
for req in WRITING.md REF_CHECK.md; do
  if [[ ! -f "$PAPER_DIR/$req" ]]; then
    echo "error: missing $PAPER_DIR/$req — agents must read these before writing/syncing." >&2
    echo "  WRITING.md  <- MathDT ConvGRU/paper/WRITING.md" >&2
    echo "  REF_CHECK.md <- MathDT Benchmark/paper/REF_CHECK.md" >&2
    exit 1
  fi
done

if [[ -z "${OVERLEAF_GIT_TOKEN:-}" && -f "$ROOT/.overleaf_token" ]]; then
  OVERLEAF_GIT_TOKEN="$(tr -d '[:space:]' <"$ROOT/.overleaf_token")"
fi
if [[ -z "${OVERLEAF_GIT_TOKEN:-}" && -f /home/cai/hzhai/codes/Plasticity_Multiphysics.git/.overleaf_token ]]; then
  OVERLEAF_GIT_TOKEN="$(tr -d '[:space:]' </home/cai/hzhai/codes/Plasticity_Multiphysics.git/.overleaf_token)"
fi
if [[ -z "${OVERLEAF_GIT_TOKEN:-}" ]]; then
  echo "error: set OVERLEAF_GIT_TOKEN or create $ROOT/.overleaf_token" >&2
  exit 1
fi

AUTH_URL="https://git:${OVERLEAF_GIT_TOKEN}@git.overleaf.com/${PROJECT_ID}"
CLEAN_URL="https://git.overleaf.com/${PROJECT_ID}"

export GIT_TERMINAL_PROMPT=0
# Overleaf can be slow; do not abort on low transfer rate.
export GIT_HTTP_LOW_SPEED_LIMIT=0
export GIT_HTTP_LOW_SPEED_TIME=999999

GIT_HTTP_OPTS=(-c http.lowSpeedLimit=0 -c http.lowSpeedTime=999999 -c http.postBuffer=524288000)

if [[ ! -d "$WORKDIR/.git" ]]; then
  rm -rf "$WORKDIR"
  git "${GIT_HTTP_OPTS[@]}" clone --depth=1 "$AUTH_URL" "$WORKDIR"
else
  git -C "$WORKDIR" remote set-url origin "$AUTH_URL"
  git -C "$WORKDIR" "${GIT_HTTP_OPTS[@]}" fetch --depth=1 origin main
  git -C "$WORKDIR" checkout -B main origin/main
fi
git -C "$WORKDIR" remote set-url origin "$CLEAN_URL"

# Mirror local paper into the Overleaf worktree. Keep --delete so local is source of
# truth, but required assets (e.g. schematic PDFs) must live under doc/paper/.
rsync -a --delete --exclude '.git' --exclude '.panfs.*' --exclude '**/.panfs.*' \
  "$PAPER_DIR/" "$WORKDIR/"

cd "$WORKDIR"
if git diff --quiet && git diff --cached --quiet && [[ -z "$(git ls-files --others --exclude-standard)" ]]; then
  echo "Overleaf already up to date with doc/paper/."
  exit 0
fi

git add -A
MSG="${1:-Sync doc/paper from PhFF-GeoMat.}"
NAME="$(git -C "$ROOT" config user.name 2>/dev/null || true)"
EMAIL="$(git -C "$ROOT" config user.email 2>/dev/null || true)"
git -c "user.name=${NAME:-Hanfeng Zhai}" -c "user.email=${EMAIL:-hzhai@stanford.edu}" \
  commit -m "$MSG"

git remote set-url origin "$AUTH_URL"
GIT_TERMINAL_PROMPT=0 git "${GIT_HTTP_OPTS[@]}" push origin HEAD:main
git remote set-url origin "$CLEAN_URL"
echo "Synced doc/paper/ -> Overleaf project ${PROJECT_ID}"
echo "https://www.overleaf.com/project/${PROJECT_ID}"
