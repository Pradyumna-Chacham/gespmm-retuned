# Shared by run_all.sh, run_nov2026.sh and resubmit_failed.sh (sourced, not run). Needs campaign.env loaded and
# CDIR (results/campaign/<run id>) set. Bookkeeping lives in $CDIR:
#   jobs.tsv        one line per submission: name jobid kind exp manifest ntasks env_file submitted
#   env/NAME.env    everything a job needs (exported variables), reused verbatim on resubmission
#   NAME.done       single (non-array) steps: written by step.sbatch on success

script_for() {
  case "$1" in
    gpu) echo scripts/slurm/gpu_array.sbatch ;;
    cpu) echo scripts/slurm/cpu_array.sbatch ;;
    ncu) echo scripts/slurm/ncu_array.sbatch ;;
    single) echo scripts/slurm/step.sbatch ;;
    *) echo "unknown job kind $1" >&2; return 1 ;;
  esac
}

# envval FILE VAR: the value VAR has after sourcing FILE
envval() { bash -c "source '$1'; printf '%s' \"\${$2:-}\""; }

# Latest job id submitted under NAME (empty if none).
jobid_of() { awk -F'\t' -v n="$1" '$1 == n { id = $2 } END { print id }' "$CDIR/jobs.tsv" 2>/dev/null; }

# "afterany:X2,afterok:BEST" (job names) -> "afterany:123:afterok:456" style Slurm dependency.
resolve_deps() {
  local spec=$1 out="" part type name id
  [ -n "$spec" ] || return 0
  IFS=',' read -ra parts <<< "$spec"
  for part in "${parts[@]}"; do
    type=${part%%:*}
    name=${part#*:}
    id=$(jobid_of "$name")
    [ -n "$id" ] || { echo "dependency $name was never submitted" >&2; return 1; }
    out="${out:+$out,}$type:$id"
  done
  echo "$out"
}

# submit_job NAME KIND EXP MANIFEST DEPS CAP "SBATCH ARGS" [VAR=value ...] -> prints the job id
#   MANIFEST "-" for single steps; DEPS by job name ("afterany:X2" or ""); CAP = array concurrency.
submit_job() {
  local name=$1 kind=$2 exp=$3 manifest=$4 deps=$5 cap=$6 sbargs=$7
  shift 7
  local envf="$CDIR/env/$name.env" kv
  mkdir -p "$CDIR/env" logs
  {
    echo "# $name ($kind), written by run_all.sh / run_nov2026.sh $(date -Iseconds)"
    echo "export EXP='$exp' GESPMM_RUN_ID='$RUN_ID'"
    [ "$manifest" != "-" ] && echo "export MANIFEST='$manifest'"
    echo "export CAMPAIGN_KIND='$kind' CAMPAIGN_CAP='$cap' CAMPAIGN_SBATCH='$sbargs' CAMPAIGN_DEPS='$deps'"
    for kv in "$@"; do printf "export %s='%s'\n" "${kv%%=*}" "${kv#*=}"; done
  } > "$envf"
  submit_env "$name" "$envf" "$deps" ""
}

# submit_env NAME ENV_FILE DEPS ARRAY_SPEC -> prints the job id (ARRAY_SPEC "" = whole manifest)
submit_env() {
  local name=$1 envf=$2 deps=$3 spec=$4 jobid ntasks=1 dep kind cap sbargs manifest exp
  local args=()
  kind=$(envval "$envf" CAMPAIGN_KIND)
  cap=$(envval "$envf" CAMPAIGN_CAP)
  sbargs=$(envval "$envf" CAMPAIGN_SBATCH)
  manifest=$(envval "$envf" MANIFEST)
  exp=$(envval "$envf" EXP)
  if [ "$kind" != single ]; then
    ntasks=$(wc -l < "$manifest" | tr -d ' ')
    [ -n "$spec" ] || spec="0-$((ntasks - 1))"
    args+=("--array=${spec}%${cap}")
  fi
  dep=$(resolve_deps "$deps") || return 1
  [ -n "$dep" ] && args+=("--dependency=$dep" "--kill-on-invalid-dep=yes")
  # shellcheck disable=SC2206  # flag lists are meant to be word-split
  local excl="${EXCLUDE_NODES:-}${AUTO_EXCLUDE:+,$AUTO_EXCLUDE}"
  excl="${excl#,}"
  [ -n "$excl" ] && [[ "$sbargs" != *"-w "* ]] && args+=("--exclude=$excl")  # (a pinned job keeps its node)
  args+=(-J "gespmm-$name" $SBATCH_TIME $sbargs)  # job-specific flags last: they win
  if [ "${DRY:-0}" = 1 ]; then
    DRY_N=$(( $(wc -l < "$CDIR/jobs.tsv" 2>/dev/null || echo 0) + 1 ))
    jobid="dry$DRY_N"
    echo "[dry-run] $name: sbatch ${args[*]} $(script_for "$kind")" >&2
  else
    jobid=$(set -a; source "$envf"; set +a; sbatch --parsable --export=ALL "${args[@]}" "$(script_for "$kind")") || return 1
    jobid=${jobid%%;*}
  fi
  # (a dry run of run_all.sh records into a throw-away directory; resubmit_failed.sh --dry-run records nothing)
  [ "${DRY_NO_RECORD:-0}" = 1 ] || printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$jobid" "$kind" "$exp" \
    "${manifest:--}" "$ntasks" "$envf" "$(date -Iseconds)" >> "$CDIR/jobs.tsv"
  echo "$jobid"
}

# The run id of the latest `run_all.sh phase1` (MINI=1: of the latest rehearsal).
current_run() {
  local ptr="results/campaign/CURRENT"
  [ "${MINI:-0}" = 1 ] && ptr="results/campaign/CURRENT_mini"
  [ -s "$ptr" ] || { echo "no $ptr: run scripts/run_all.sh or scripts/run_nov2026.sh phase1 first" >&2; return 1; }
  cat "$ptr"
}
