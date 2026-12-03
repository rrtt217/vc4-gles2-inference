#!/bin/sh
mode=$1
for m in $(find ../models -name '*.mmcf' | sort); do
  if [ "$mode" = split ]; then envs="LOGITS_SPLIT=1"; else envs=""; fi
  out=$(env $envs MODEL=$m GPU_LAYER=1 KV=q16 KG_TRACE=1 timeout 60 ./engine_mm3 --prompt hello --gen 1 2>&1 >/dev/null)
  bad=$(printf '%s\n' "$out" | grep 'gen=unsupported' | sed 's/.*key=//' | sort -u)
  err=$(printf '%s\n' "$out" | grep -E 'unsupported spec for' | head -1)
  if [ -n "$bad" ]; then
    echo "## $m"
    printf '%s\n' "$bad" | sed 's/^/SPEC /'
    [ -n "$err" ] && echo "FATAL $err"
  fi
done
