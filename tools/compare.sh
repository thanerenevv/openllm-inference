#!/bin/sh
# Compare greedy output of openllm and llama.cpp (CPU) on the same model and prompt.
# usage: tools/compare.sh model.gguf "prompt" [n_tokens]
M="$1"; P="$2"; N="${3:-48}"
OURS=$(./target/release/openllm run -m "$M" -p "$P" --temp 0 --repeat-penalty 1 -n "$N" --quiet 2>/dev/null)
REF=$(llama-completion -m "$M" -p "$P" -n "$N" --temp 0 --repeat-penalty 1 -ngl 0 -t 4 -no-cnv --no-display-prompt 2>/dev/null)
printf 'openllm : %s\n' "$OURS" | head -c 600; echo
printf 'llama   : %s\n' "$REF" | head -c 600; echo
if [ "$(printf %s "$OURS" | tr -d '\n' | sed 's/[[:space:]]*$//')" = "$(printf %s "$REF" | tr -d '\n' | sed 's/[[:space:]]*$//')" ]; then echo "MATCH"; else echo "DIFFER"; fi
