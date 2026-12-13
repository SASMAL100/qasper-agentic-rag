#!/usr/bin/env bash
# Overnight runner: index -> retrieval evals -> LLM check -> end-to-end evals (dev, test) -> report.
# Resumable: re-running skips finished embeddings and cached LLM calls. Logs go to logs/.
#   tmux new -s rag ; bash run_all.sh        (detach: Ctrl+b then d)
set -uo pipefail
cd "$(dirname "$0")"
[ -f .env ] && { set -a; . ./.env; set +a; }       # tmux does not inherit your shell's exports: put keys in .env
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

PY=${PY:-python}
TOY=${TOY:-0}                  # TOY=1 -> offline smoke test of this script
DEV_N=${DEV_N:-300}            # questions sampled for the dev end-to-end run   (0 = all)
TEST_N=${TEST_N:-500}          # questions sampled for the test end-to-end run  (0 = all)
WORKERS=${WORKERS:-4}          # parallel LLM calls
JUDGE=${JUDGE:-1}              # 1 = LLM-as-judge correctness + faithfulness
FLAGS=""; [ "$TOY" = 1 ] && FLAGS="--toy"
JUDGE_ARGS=""
[ "$JUDGE" = 1 ] && JUDGE_ARGS="--judge"
[ "${FAITHFUL:-1}" = 0 ] && JUDGE_ARGS="$JUDGE_ARGS --no-faithfulness"
[ -n "${JUDGE_PROVIDER:-}" ] && JUDGE_ARGS="$JUDGE_ARGS --judge-provider $JUDGE_PROVIDER"
[ -n "${JUDGE_MODEL:-}" ] && JUDGE_ARGS="$JUDGE_ARGS --judge-model $JUDGE_MODEL"

mkdir -p logs
TS=$(date +%Y%m%d_%H%M%S); LOG="logs/run_$TS.log"; SUM="logs/SUMMARY_$TS.txt"
exec > >(tee -a "$LOG") 2>&1

STEPS=()
run() {  # run <name> <command...>  -> logs status + duration, returns the command's exit code
  local name=$1; shift; local t0; t0=$(date +%s)
  echo; echo "=== [$(date +%H:%M:%S)] $name"
  "$@"; local rc=$?
  STEPS+=("$(printf '%-38s exit=%s  %ss' "$name" "$rc" "$(( $(date +%s) - t0 ))")")
  return $rc
}
finish() {
  echo; echo "================ SUMMARY ($(date)) ================"
  printf '%s\n' "${STEPS[@]}" | tee "$SUM"
  [ -f results/RESULTS.md ] && [ "$TOY" != 1 ] && { echo; echo "--- results/RESULTS.md written ---"; }
  echo "log: $LOG"; sleep 1
}

echo "start: $(date)"
echo "provider=${LLM_PROVIDER:-anthropic} model=${LLM_MODEL:-<default>} DEV_N=$DEV_N TEST_N=$TEST_N WORKERS=$WORKERS JUDGE=$JUDGE TOY=$TOY"
$PY -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU (will be slow)')" \
  || echo "(torch not importable)"

# 1) data ---------------------------------------------------------------------------------------
if [ "$TOY" != 1 ]; then
  need=0; for s in train dev test; do [ -f "data/raw/qasper-$s-v0.3.json" ] || need=1; done
  [ $need = 1 ] && { run "download qasper" $PY -m qasper_rag download --include-test || { echo "FATAL: no data"; finish; exit 1; }; }
fi

# 2) index (the long GPU step; skipped automatically if embeddings already exist) ----------------
run "build-index" $PY -m qasper_rag $FLAGS build-index || { echo "FATAL: index build failed"; finish; exit 1; }

# 3) retrieval evaluation - needs no LLM ------------------------------------------------------------
run "retrieval dev  paper"  $PY -m qasper_rag $FLAGS eval-retrieval --eval-split dev  --scope paper
run "retrieval dev  corpus" $PY -m qasper_rag $FLAGS eval-retrieval --eval-split dev  --scope corpus
run "retrieval test paper"  $PY -m qasper_rag $FLAGS eval-retrieval --eval-split test --scope paper

# 4) can we reach the LLM? one real question before spending hours on e2e --------------------------
PID=$($PY - <<PYEOF
import json
from qasper_rag.config import Config
from qasper_rag.indexing import index_path
cfg = Config(toy=($TOY == 1))
print(json.loads(open(index_path(cfg, ["train", "dev", "test"]) + "/chunks.jsonl").readline())["paper_id"])
PYEOF
)
LLM_OK=0
if run "LLM sanity check" $PY -m qasper_rag $FLAGS ask --paper-id "$PID" "What datasets or corpora do the authors use?"; then LLM_OK=1; fi

# 5) end-to-end (needs LLM) ---------------------------------------------------------------------------
if [ $LLM_OK = 1 ]; then
  run "e2e dev  (n=$DEV_N)"   $PY -m qasper_rag $FLAGS eval-e2e --eval-split dev  --n "$DEV_N"  --workers "$WORKERS" $JUDGE_ARGS
  run "e2e test (n=$TEST_N)"  $PY -m qasper_rag $FLAGS eval-e2e --eval-split test --n "$TEST_N" --workers "$WORKERS" $JUDGE_ARGS
else
  echo "!! LLM check failed (API key / Ollama not running?). Skipping end-to-end; retrieval results are still saved."
  echo "   Fix .env, then run:  bash run_all.sh   (finished steps are skipped/cached)"
fi

# 6) report ----------------------------------------------------------------------------------------------
run "report" $PY -m qasper_rag $FLAGS report --update-readme
finish
