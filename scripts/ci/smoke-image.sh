#!/usr/bin/env bash
# Smoke-tests a dcgaimodel image the way the demo runs it, then sends one fixed prediction.
#
#   scripts/ci/smoke-image.sh <image> [--out <response.json>]
#
# 1. rust-toolchain.toml channel matches the Dockerfile build-stage tag.
# 2. Starts the image hardened: read-only root fs, all capabilities dropped, no-new-privileges.
# 3. Waits up to 60 s for GET /health/ready == 200, then for Docker to report it `healthy`
#    (that is the image's own HEALTHCHECK: `dcgaimodel healthcheck`), and checks it runs non-root.
# 4. POSTs /v1/shadow/predict with the fixture used by the Rust test
#    http_facade_matches_persisted_external_evaluation_predictions (Kubernetes HTTPIngressPath,
#    v1.21.0 -> v1.22.0), and asserts 3 seeds 20260826/27/28, labels in SAFE|WARNING|BREAKING,
#    and probabilities summing to 1 within 1e-9.
# 5. Writes the response JSON to --out (default: smoke-response.json) for the cross-arch parity job.
#
# Needs: docker, curl, jq, python3. Runs from the repository root (CI and macOS alike).
set -euo pipefail

usage() { echo "usage: $0 <image> [--out <response.json>]" >&2; exit 2; }
[ $# -ge 1 ] || usage
IMAGE="$1"; shift
OUT="smoke-response.json"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ $# -ge 2 ] || usage; OUT="$2"; shift 2 ;;
    *) usage ;;
  esac
done

cd "$(dirname "$0")/../.."
FIXTURE_MANIFEST="data/external/kubernetes-openapi-v1/scored-accepted-v1/kubernetes-accepted-external-manifest-v3.json"
FIXTURE_RECORD="kubernetes.prescreen.v1.21.0-to-v1.22.0.io.k8s.api.networking.v1.HTTPIngressPath"
READY_TIMEOUT=60

log() { printf '[smoke] %s\n' "$*"; }
fail() { printf '[smoke] FAIL: %s\n' "$*" >&2; exit 1; }

# 1. Toolchain pin consistency.
channel="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"
build_tag="$(sed -n 's/^FROM rust:\([^ ]*\) AS build/\1/p' Dockerfile)"
[ "${build_tag}" = "${channel}-bookworm" ] \
  || fail "Dockerfile builds with rust:${build_tag} but rust-toolchain.toml pins ${channel}"
log "toolchain pin ${channel} matches Dockerfile rust:${build_tag}"

# 2. Start hardened.
name="dcgaimodel-smoke-$$"
cleanup() {
  status=$?
  if [ $status -ne 0 ]; then
    echo "----- container logs -----" >&2
    docker logs "$name" >&2 2>&1 || true
  fi
  docker rm -f "$name" >/dev/null 2>&1 || true
  exit $status
}
trap cleanup EXIT

docker run -d --name "$name" \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1::8080 "$IMAGE" >/dev/null
port="$(docker port "$name" 8080/tcp | head -n1 | sed 's/.*://')"
base="http://127.0.0.1:${port}"
log "started ${IMAGE} as ${name} on ${base} (read-only rootfs, cap-drop ALL)"

# 3. Readiness, Docker health, non-root.
deadline=$((SECONDS + READY_TIMEOUT))
until curl -fsS -o /dev/null "${base}/health/ready" 2>/dev/null; do
  [ "$(docker inspect -f '{{.State.Running}}' "$name")" = "true" ] || fail "container exited"
  [ $SECONDS -lt $deadline ] || fail "/health/ready not 200 within ${READY_TIMEOUT}s"
  sleep 1
done
log "/health/ready 200 after $((SECONDS - deadline + READY_TIMEOUT))s: $(curl -fsS "${base}/health/ready")"

deadline=$((SECONDS + READY_TIMEOUT))
while :; do
  health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$name")"
  [ "$health" = "healthy" ] && break
  [ "$health" != "none" ] || fail "image has no HEALTHCHECK"
  [ "$health" != "unhealthy" ] || fail "Docker reports unhealthy"
  [ $SECONDS -lt $deadline ] || fail "Docker health still '${health}' after ${READY_TIMEOUT}s"
  sleep 1
done
log "Docker health: healthy"

uid="$(docker exec "$name" id -u)"
[ "$uid" != "0" ] || fail "container runs as root"
docker exec "$name" /usr/local/bin/dcgaimodel healthcheck \
  || fail "in-container healthcheck exited non-zero"
if docker exec "$name" /usr/local/bin/dcgaimodel healthcheck --url http://127.0.0.1:8080/does-not-exist 2>/dev/null; then
  fail "healthcheck should exit 1 on a non-200 response"
fi
log "runs as uid ${uid}; healthcheck exits 0 when ready and 1 on non-200"

# 4. Fixed prediction.
request="$(mktemp)"
response="$(mktemp)"
jq -c --arg id "$FIXTURE_RECORD" \
  '.transitions[] | select(.record_id == $id) | {base_schema, candidate_schema, policy_pack}' \
  "$FIXTURE_MANIFEST" >"$request"
[ -s "$request" ] || fail "fixture ${FIXTURE_RECORD} not found in ${FIXTURE_MANIFEST}"

code="$(curl -sS -o "$response" -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary "@${request}" "${base}/v1/shadow/predict")"
[ "$code" = "200" ] || { cat "$response" >&2; fail "/v1/shadow/predict returned HTTP ${code}"; }

python3 - "$response" <<'PY'
import json, sys
body = json.load(open(sys.argv[1]))
predictions = body["predictions"]
seeds = [str(p["seed"]) for p in predictions]
assert sorted(seeds) == ["20260826", "20260827", "20260828"], f"seeds {seeds}"
for p in predictions:
    assert p["label"] in ("SAFE", "WARNING", "BREAKING"), f"label {p['label']}"
    probs = p["probabilities"]
    total = probs["safe"] + probs["warning"] + probs["breaking"]
    assert abs(total - 1.0) <= 1e-9, f"seed {p['seed']} probabilities sum to {total!r}"
    assert all(0.0 <= v <= 1.0 for v in (probs["safe"], probs["warning"], probs["breaking"]))
    print(f"[smoke] seed {p['seed']}: {p['label']} "
          f"safe={probs['safe']!r} warning={probs['warning']!r} breaking={probs['breaking']!r} "
          f"|sum-1|={abs(total - 1.0):.3e}")
PY

mkdir -p "$(dirname "$OUT")"
cp "$response" "$OUT"
rm -f "$request" "$response"
log "PASS: response saved to ${OUT}"
