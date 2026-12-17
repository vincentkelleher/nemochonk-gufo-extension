#!/usr/bin/env bash
# Rebuild this repository's history as atomic conventional commits.
#
# One commit per concern, in dependency order, each building or describing a
# single thing. Ends by verifying the resulting tree is byte-identical to the
# tree that existed before the rewrite, so nothing is lost.
set -euo pipefail
cd "$(dirname "$0")/.."

EXPECTED_TREE=$(git rev-parse HEAD^{tree})
BRANCH=$(git rev-parse --abbrev-ref HEAD)
OLD_HEAD=$(git rev-parse HEAD)

AUTHOR_NAME="Vincent Kelleher"
AUTHOR_EMAIL="vincentkelleher@users.noreply.github.com"
export GIT_AUTHOR_NAME="$AUTHOR_NAME" GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL"
export GIT_COMMITTER_NAME="$AUTHOR_NAME" GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL"

git checkout -q --orphan build-history
git read-tree --empty   # clear the index without touching the working tree

commit() {  # commit <message> <file...>
  local msg=$1; shift
  if [ -z "$(git status --porcelain -- "$@")" ]; then
    echo "FATAL: '$msg' would commit nothing (files already committed)" >&2
    exit 1
  fi
  git add -- "$@"
  git commit -q -m "$msg"
}

commit "chore: add MIT license" LICENSE
commit "chore: ignore build outputs and weight artifacts" .gitignore
commit "build: declare the nemochonk_nano extension manifest" extension.json
commit "build: compile host loader, engine, runner and tests" extension.cmake

# The loader verifies and indexes the pinned checkpoint and reads its four
# shards concurrently in one implementation; they are not separable commits.
commit "feat(loader): verify the pinned checkpoint and read its shards concurrently" \
  src/nano.hpp src/checkpoint.cpp
commit "feat(tokenizer): implement Tekken v15 encode, decode and chat prompts" \
  src/tokenizer.cpp

commit "feat(engine): declare device, state and engine interfaces" \
  src/device.hpp src/engine.hpp
commit "feat(engine): add HIP matrix-vector kernels for dense and packed weights" \
  src/gemv.hip
commit "feat(engine): implement the 40-block forward pass" src/engine.cpp

commit "feat(provider): register the tool dialect" src/extension.cpp
commit "feat(cache): add component-cache adapter for rows and private state" \
  src/cache.hpp src/cache.cpp
commit "feat(runner): wire the Gufo text runner, scheduling and resource claims" \
  src/runner.cpp

commit "test: assert the block schedule, tokenizer goldens and manifest probe" \
  tests/host.cpp
commit "test: verify the packed MXFP4 expert against a CPU decode" tests/forward.cpp
commit "test: check cache capture, restore and invalidation" tests/cache.cpp
commit "test: add matched-token quality comparison" \
  tests/quality_test.py tools/compare.py

commit "feat(tools): account per-token weight reads for the bandwidth roofline" \
  tools/bytes_per_token.py
commit "feat(tools): measure decode bandwidth against the theoretical peak" \
  tests/bwbench.cpp
commit "feat(tools): attribute decode time per engine phase" tests/phases.cpp

commit "test(functional): drive a private loopback server end to end" \
  tests/functional/live_nano.py tests/functional/run_local.py

commit "feat(tools): prove both disks are read when loading" tools/dual_disk_load.py
commit "chore(tools): add the atomic-history rebuild script" tools/rebuild-history.sh

commit "docs: record quality evidence and outstanding gates" \
  docs/QUALITY.md docs/evidence/bench-32-16.log docs/evidence/http-disk.log \
  docs/evidence/http-eos.log docs/evidence/prompt.log docs/evidence/trace.ids
commit "docs: record bring-up benchmarks" docs/BENCHMARKS.md
commit "docs: record implementation decisions and failures" docs/EXPERIMENTS.md
commit "docs: describe the model, build, usage and limits" README.md

# Every file must be committed; the tree must equal the pre-rewrite tree.
test -z "$(git status --porcelain)" || { echo "uncommitted files remain"; git status --short; exit 1; }
NEW_TREE=$(git rev-parse HEAD^{tree})
if [ "$NEW_TREE" != "$EXPECTED_TREE" ]; then
  echo "TREE MISMATCH: expected $EXPECTED_TREE, got $NEW_TREE"; exit 1
fi
git branch -f "$BRANCH" HEAD
git checkout -q "$BRANCH"
git branch -D build-history >/dev/null
echo "history rebuilt: $(git rev-list --count HEAD) atomic commits; tree $NEW_TREE matches pre-rewrite"
git log --oneline
