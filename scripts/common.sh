# Shared setup for the phase experiment scripts (sourced, not run).
#
# Dataset size is adjustable. Both settings are caps: a run that already asks for fewer
# vectors (e.g. a scaling sweep) keeps its smaller size.
#
#   VS_MAX_BASE=10000                 at most this many base vectors (10k, 1M, ... accepted).
#                                     Default 10000; VS_MAX_BASE=all removes the cap.
#   VS_MAX_QUERIES=200                use at most this many queries
#
#   scripts/phase3_experiments.sh glove                     # 10,000 vectors (default)
#   VS_MAX_BASE=all scripts/phase3_experiments.sh glove     # full dataset
#
# Capped runs write to results/n<base>-q<queries>/ so they never mix with full-size results.
# Exact ground truth for a capped base set is computed once and cached next to the dataset.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V="$ROOT/build/vsearch"
PY="$ROOT/.venv/bin/python"

# "10k" -> 10000, "1M" -> 1000000, "500" -> 500
to_count() {
    local v="$1"
    case "$v" in
        *[kK]) echo $((${v%[kK]} * 1000)) ;;
        *[mM]) echo $((${v%[mM]} * 1000000)) ;;
        *) echo "$v" ;;
    esac
}

# Every run uses at most 10,000 base vectors unless VS_MAX_BASE says otherwise ("all" = no cap).
VS_MAX_BASE="${VS_MAX_BASE:-10000}"
if [[ "$VS_MAX_BASE" == all ]]; then MAX_BASE=""; else MAX_BASE="$(to_count "$VS_MAX_BASE")"; fi
MAX_QUERIES="${VS_MAX_QUERIES:+$(to_count "$VS_MAX_QUERIES")}"
R="$ROOT/results"
if [[ -n "$MAX_BASE$MAX_QUERIES" ]]; then
    R="$ROOT/results/n${MAX_BASE:-all}-q${MAX_QUERIES:-all}"
    echo "capped run: base <= ${MAX_BASE:-all}, queries <= ${MAX_QUERIES:-all}; results in $R"
fi
mkdir -p "$R"
cd "$ROOT"

# min(requested, cap) for a --max-base / --max-queries value
cap() {
    local value cap_value="$2"
    value="$(to_count "$1")"
    if [[ -n "$cap_value" && "$value" != all && "$value" -gt "$cap_value" ]]; then echo "$cap_value"; else echo "$value"; fi
}

# vsearch bench with the size caps applied; prints only errors and warnings.
bench() {
    local args=() saw_base=0 saw_queries=0 a
    for a in "$@"; do
        case "$a" in
            --max-base=*) saw_base=1; a="--max-base=$(cap "${a#*=}" "$MAX_BASE")" ;;
            --max-queries=*) saw_queries=1; a="--max-queries=$(cap "${a#*=}" "$MAX_QUERIES")" ;;
        esac
        args+=("$a")
    done
    if [[ $saw_base == 0 ]]; then args+=("--max-base=${MAX_BASE:-all}"); fi  # vsearch caps by default too
    if [[ -n "$MAX_QUERIES" && $saw_queries == 0 ]]; then args+=("--max-queries=$MAX_QUERIES"); fi
    "$V" bench "${args[@]}" 2>&1 | grep -E "^error|^warning" || true
}

# Size flags for scripts/compare_libs.py.
lib_size_args() {
    if [[ -n "$MAX_BASE" ]]; then echo -n "--max-base=$MAX_BASE "; else echo -n "--max-base=0 "; fi
    if [[ -n "$MAX_QUERIES" ]]; then echo -n "--max-queries=$MAX_QUERIES"; fi
}

# Run the requested sections of the calling script (each is a shell function).
run_sections() {
    local default=("$@")
    local sections=("${SECTIONS[@]}")
    [[ ${#sections[@]} -gt 0 ]] || sections=(all)
    [[ "${sections[0]}" == all ]] && sections=("${default[@]}")
    for s in "${sections[@]}"; do
        echo "== $s  $(date +%H:%M:%S)"
        "$s"
    done
    echo "== finished $(date +%H:%M:%S)"
}
