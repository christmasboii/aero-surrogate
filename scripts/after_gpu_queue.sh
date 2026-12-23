#!/usr/bin/env bash
# Waits for the shared GPU queue (LedgerLens eval done, GPU free), then reruns the headline scores and marks the slot done.
cd /c/ML/aero-surrogate
Q=/c/ML/gpu-queue
busy() { nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qiE 'python|llama|ollama'; }
echo "$(date +'%F %T') waiting for $Q/2-recommender.done and a real (not skipped) $Q/3-ledgerlens-eval.done"
until [ -f $Q/2-recommender.done ] && [ -f $Q/3-ledgerlens-eval.done ] && ! grep -qi skip $Q/3-ledgerlens-eval.done; do sleep 30; done
free=0; until [ $free -ge 4 ]; do if busy; then free=0; else free=$((free+1)); fi; sleep 15; done
echo "$(date +'%F %T') GPU free, starting headline rerun"
D=runs/transolver_nearwall_drag_full_s
OMP_NUM_THREADS=2 .venv/Scripts/python.exe -u -m aerosurrogate.uncertainty --task full --ckpts ${D}0/model.pt ${D}1/model.pt ${D}2/model.pt --out runs/rerun_full_20261223 > runs/rerun_full_20261223.log 2>&1
rc=$?; echo "$(date +'%F %T') rerun exit $rc"
echo "aerosurrogate done $(date +'%F %T') exit $rc" > $Q/4-aerosurrogate.done
