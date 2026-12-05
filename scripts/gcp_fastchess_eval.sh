#!/usr/bin/env bash
# Launch a large-scale (e.g. 1,500-game) color-balanced Stockfish + fastchess
# certification match for ChessFM v2 checkpoints on a Google Cloud Spot CPU VM.
#
# All cloud identifiers are strictly parameterized via environment variables:
#   GCP_PROJECT    (required) Google Cloud project ID
#   CHECKPOINT_URI (required) gs:// URI or HTTPS URL to a .safetensors checkpoint
#   GCP_ZONE       (default: us-central1-a)
#   VM_NAME        (default: chessfm-fastchess-eval)
#   MACHINE_TYPE   (default: c2-standard-16)
#   PRESET         (default: loop_50m; e.g. scale_50m, loop_50m)
#   LOOPED         (default: 1 for loop_* presets, 0 for dense)
#   LOOP_REGIME    (default: ouro_halt)
#   NUM_LOOPS      (default: 8)
#   NODES          (default: 1; 0-search deterministic argmax)
#   SF_ELO         (default: 2200; Stockfish UCI_Elo anchor)
#   SF_TC          (default: 10+0.1; Stockfish time control)
#   GAMES          (default: 1500; 750 reversed-color opening pairs)
#   CONCURRENCY    (default: 8)
#   RESULTS_BUCKET (optional) gs://bucket/prefix to archive PGN & JSON results
#   DRY_RUN        (default: 0; set to 1 to print gcloud command without executing)
#
# Example:
#   GCP_PROJECT=my-gcp-project \
#   CHECKPOINT_URI=gs://my-bucket/checkpoints/loop_50m.safetensors \
#   PRESET=loop_50m NUM_LOOPS=8 SF_ELO=2200 GAMES=1500 \
#   ./scripts/gcp_fastchess_eval.sh

set -euo pipefail

GCP_PROJECT="${GCP_PROJECT:-}"
CHECKPOINT_URI="${CHECKPOINT_URI:-${CHECKPOINT_GCS:-}}"
GCP_ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-chessfm-fastchess-eval}"
MACHINE_TYPE="${MACHINE_TYPE:-c2-standard-16}"
REPO_URL="${REPO_URL:-https://github.com/ArmaanSethi/chess-fm.git}"
PRESET="${PRESET:-loop_50m}"
LOOPED="${LOOPED:-}"
LOOP_REGIME="${LOOP_REGIME:-ouro_halt}"
NUM_LOOPS="${NUM_LOOPS:-8}"
NODES="${NODES:-1}"
SF_ELO="${SF_ELO:-2200}"
SF_TC="${SF_TC:-10+0.1}"
GAMES="${GAMES:-1500}"
CONCURRENCY="${CONCURRENCY:-8}"
RESULTS_BUCKET="${RESULTS_BUCKET:-}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

if [[ -z "${GCP_PROJECT}" ]]; then
  echo "ERROR: GCP_PROJECT is required (export GCP_PROJECT=<your-gcp-project-id>)." >&2
  exit 1
fi
if [[ -z "${CHECKPOINT_URI}" ]]; then
  echo "ERROR: CHECKPOINT_URI is required (e.g. gs://<bucket>/loop_50m.safetensors)." >&2
  exit 1
fi

# Auto-default LOOPED from PRESET when unset (1 for loop_* presets, 0 for dense)
if [[ -z "${LOOPED}" ]]; then
  if [[ "${PRESET}" == loop_* ]]; then
    LOOPED=1
  else
    LOOPED=0
  fi
fi

# Strict input validation to prevent shell injection or gcloud metadata splitting
validate_re() {
  local name="$1"
  local value="$2"
  local pattern="$3"
  if [[ ! "${value}" =~ ${pattern} ]]; then
    echo "ERROR: Invalid ${name}='${value}' (must match /${pattern}/)." >&2
    exit 1
  fi
}

validate_re "GCP_PROJECT" "${GCP_PROJECT}" '^[a-zA-Z0-9._-]+$'
validate_re "GCP_ZONE" "${GCP_ZONE}" '^[a-zA-Z0-9-]+$'
validate_re "VM_NAME" "${VM_NAME}" '^[a-z][a-z0-9-]{0,62}$'
validate_re "MACHINE_TYPE" "${MACHINE_TYPE}" '^[a-zA-Z0-9-]+$'
validate_re "REPO_URL" "${REPO_URL}" '^https://[a-zA-Z0-9._/@:+-]+$'
validate_re "CHECKPOINT_URI" "${CHECKPOINT_URI}" '^(gs://|https?://)[a-zA-Z0-9._/@:+-]+$'
validate_re "PRESET" "${PRESET}" '^[a-zA-Z0-9_.-]+$'
validate_re "LOOPED" "${LOOPED}" '^[01]$'
validate_re "LOOP_REGIME" "${LOOP_REGIME}" '^[a-zA-Z0-9_.-]+$'
validate_re "NUM_LOOPS" "${NUM_LOOPS}" '^[1-9][0-9]*$'
validate_re "NODES" "${NODES}" '^[1-9][0-9]*$'
validate_re "SF_ELO" "${SF_ELO}" '^[1-9][0-9]*$'
validate_re "SF_TC" "${SF_TC}" '^[0-9]+(\.[0-9]+)?(\+[0-9]+(\.[0-9]+)?)?$'
validate_re "GAMES" "${GAMES}" '^[1-9][0-9]*$'
validate_re "CONCURRENCY" "${CONCURRENCY}" '^[1-9][0-9]*$'
validate_re "DRY_RUN" "${DRY_RUN}" '^[01]$'
if [[ -n "${RESULTS_BUCKET}" ]]; then
  validate_re "RESULTS_BUCKET" "${RESULTS_BUCKET}" '^gs://[a-zA-Z0-9._/@:+-]+$'
fi
if (( GAMES < 2 )); then
  echo "ERROR: GAMES must be >= 2 (got ${GAMES})." >&2
  exit 1
fi

if [[ "${LOOPED}" == "1" ]]; then
  UCI_ARGS="--preset ${PRESET} --looped --loop-regime ${LOOP_REGIME} --loops ${NUM_LOOPS} --nodes ${NODES} --no-gumbel-noise --device cpu"
  ENGINE_NAME="ChessFM-${PRESET}-R${NUM_LOOPS}"
else
  UCI_ARGS="--preset ${PRESET} --nodes ${NODES} --no-gumbel-noise --device cpu"
  ENGINE_NAME="ChessFM-${PRESET}"
fi

STARTUP_FILE="$(mktemp "${TMPDIR:-/tmp}/chessfm-gcp-startup.XXXXXX.sh")"
trap 'rm -f "${STARTUP_FILE:-}"' EXIT

cat <<REMOTE_EOF > "${STARTUP_FILE}"
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/chessfm-fastchess.log) 2>&1

apt-get update -qq
apt-get install -y -qq git python3-venv python3-pip build-essential cmake stockfish curl

WORKDIR=/opt/chessfm-eval
mkdir -p "\${WORKDIR}/results"
cd "\${WORKDIR}"

if [[ ! -d chess-fm ]]; then
  git clone --depth 1 "${REPO_URL}" chess-fm
fi
cd chess-fm
python3 -m venv venv
./venv/bin/pip install -q --upgrade pip
./venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install -q -e .

# Build fastchess from source for pentanomial SPRT / reversed-color match management
if ! command -v fastchess >/dev/null 2>&1; then
  git clone --depth 1 https://github.com/Disservin/fastchess.git /opt/fastchess
  make -C /opt/fastchess -j"\$(nproc)"
  cp /opt/fastchess/fastchess /usr/local/bin/fastchess
fi

# Fetch checkpoint
CKPT_LOCAL="\${WORKDIR}/model.safetensors"
if [[ "${CHECKPOINT_URI}" == gs://* ]]; then
  gsutil cp "${CHECKPOINT_URI}" "\${CKPT_LOCAL}"
else
  curl -fsSL "${CHECKPOINT_URI}" -o "\${CKPT_LOCAL}"
fi

# Create UCI wrapper for fastchess (deterministic zero-noise inference)
cat <<'WRAPPER' > "\${WORKDIR}/run_chessfm_uci.sh"
#!/usr/bin/env bash
exec /opt/chessfm-eval/chess-fm/venv/bin/chessfm-uci \
  --checkpoint /opt/chessfm-eval/model.safetensors \
  ${UCI_ARGS}
WRAPPER
chmod +x "\${WORKDIR}/run_chessfm_uci.sh"

PAIRS=\$(( ${GAMES} / 2 ))
fastchess \
  -engine cmd="\${WORKDIR}/run_chessfm_uci.sh" name="${ENGINE_NAME}" tc=inf nodes="${NODES}" \
  -engine cmd=/usr/games/stockfish name="Stockfish-Elo${SF_ELO}" tc="${SF_TC}" \
    option.Threads=1 option.Hash=32 option.UCI_LimitStrength=true option.UCI_Elo="${SF_ELO}" \
  -each proto=uci \
  -rounds "\${PAIRS}" -repeat -recover \
  -concurrency "${CONCURRENCY}" \
  -pgnout file="\${WORKDIR}/results/match_elo${SF_ELO}.pgn" \
  | tee "\${WORKDIR}/results/fastchess_summary.txt"

if [[ -n "${RESULTS_BUCKET}" ]]; then
  gsutil -m cp -r "\${WORKDIR}/results/*" "${RESULTS_BUCKET%/}/"
fi

# Auto-shutdown Spot VM after archiving results to avoid idle charges
shutdown -h now
REMOTE_EOF

CMD=(
  gcloud compute instances create "${VM_NAME}"
  --project="${GCP_PROJECT}"
  --zone="${GCP_ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --provisioning-model=SPOT
  --instance-termination-action=DELETE
  --image-family=debian-12
  --image-project=debian-cloud
  --boot-disk-size=40GB
  --scopes=storage-rw
  --metadata-from-file="startup-script=${STARTUP_FILE}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Would execute:"
  printf '  %q' "${CMD[@]:0:${#CMD[@]}-1}"
  echo " --metadata-from-file=startup-script=<temp-file>"
  echo "[dry-run] Resolved config: PRESET=${PRESET} LOOPED=${LOOPED} ENGINE_NAME=${ENGINE_NAME} NODES=${NODES} SF_ELO=${SF_ELO} SF_TC=${SF_TC} GAMES=${GAMES}"
  echo "[dry-run] chessfm-uci args: ${UCI_ARGS}"
  echo "[dry-run] fastchess engine specs:"
  echo "  -engine cmd=\"\${WORKDIR}/run_chessfm_uci.sh\" name=\"${ENGINE_NAME}\" tc=inf nodes=\"${NODES}\""
  echo "  -engine cmd=/usr/games/stockfish name=\"Stockfish-Elo${SF_ELO}\" tc=\"${SF_TC}\" option.Threads=1 option.Hash=32 option.UCI_LimitStrength=true option.UCI_Elo=\"${SF_ELO}\""
  exit 0
fi

"${CMD[@]}"
echo "Launched Spot VM '${VM_NAME}' in ${GCP_ZONE} (project=${GCP_PROJECT})."
echo "Monitor logs: gcloud compute ssh ${VM_NAME} --project=${GCP_PROJECT} --zone=${GCP_ZONE} --command='tail -f /var/log/chessfm-fastchess.log'"
