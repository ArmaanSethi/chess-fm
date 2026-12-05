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
#   GAMES          (default: 1500; 750 reversed-color opening pairs)
#   CONCURRENCY    (default: 8)
#   RESULTS_BUCKET (optional) gs://bucket/prefix to archive PGN & JSON results
#   DRY_RUN        (default: 0; set to 1 to print gcloud command without executing)
#
# Example:
#   GCP_PROJECT=my-gcp-project \
#   CHECKPOINT_URI=gs://my-bucket/checkpoints/loop_50m.safetensors \
#   PRESET=loop_50m LOOPED=1 NUM_LOOPS=8 SF_ELO=2200 GAMES=1500 \
#   ./scripts/gcp_fastchess_eval.sh

set -euo pipefail

GCP_PROJECT="${GCP_PROJECT:-}"
CHECKPOINT_URI="${CHECKPOINT_URI:-}"
GCP_ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-chessfm-fastchess-eval}"
MACHINE_TYPE="${MACHINE_TYPE:-c2-standard-16}"
REPO_URL="${REPO_URL:-https://github.com/ArmaanSethi/chess-fm.git}"
PRESET="${PRESET:-loop_50m}"
LOOPED="${LOOPED:-1}"
LOOP_REGIME="${LOOP_REGIME:-ouro_halt}"
NUM_LOOPS="${NUM_LOOPS:-8}"
NODES="${NODES:-1}"
SF_ELO="${SF_ELO:-2200}"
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

LOOP_FLAGS=""
if [[ "${LOOPED}" == "1" ]]; then
  LOOP_FLAGS="--looped --loop-regime ${LOOP_REGIME} --loops ${NUM_LOOPS}"
fi

STARTUP_SCRIPT="$(cat <<REMOTE_EOF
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

# Create UCI wrapper for fastchess
cat <<'WRAPPER' > "\${WORKDIR}/run_chessfm_uci.sh"
#!/usr/bin/env bash
exec /opt/chessfm-eval/chess-fm/venv/bin/chessfm-uci \
  --checkpoint /opt/chessfm-eval/model.safetensors \
  --preset "${PRESET}" ${LOOP_FLAGS} --nodes "${NODES}" --device cpu
WRAPPER
chmod +x "\${WORKDIR}/run_chessfm_uci.sh"

PAIRS=\$(( ${GAMES} / 2 ))
fastchess \
  -engine cmd="\${WORKDIR}/run_chessfm_uci.sh" name="ChessFM-${PRESET}-R${NUM_LOOPS}" \
  -engine cmd=/usr/games/stockfish name="Stockfish-Elo${SF_ELO}" \
    option.Threads=1 option.Hash=32 option.UCI_LimitStrength=true option.UCI_Elo="${SF_ELO}" \
  -each tc=10+0.1 \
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
)"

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
  --metadata="startup-script=${STARTUP_SCRIPT}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Would execute:"
  printf '  %q' "${CMD[@]:0:${#CMD[@]}-1}"
  echo " --metadata=startup-script=<embedded>"
  exit 0
fi

"${CMD[@]}"
echo "Launched Spot VM '${VM_NAME}' in ${GCP_ZONE} (project=${GCP_PROJECT})."
echo "Monitor logs: gcloud compute ssh ${VM_NAME} --project=${GCP_PROJECT} --zone=${GCP_ZONE} --command='tail -f /var/log/chessfm-fastchess.log'"
