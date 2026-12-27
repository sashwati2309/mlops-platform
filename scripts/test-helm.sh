#!/usr/bin/env bash
# Installs the Helm chart on the current Kubernetes context and checks that it works. Meant for a
# throwaway kind cluster that already holds the driftwise/*:local images (CI does this):
#
#   docker compose build && kind create cluster
#   kind load docker-image driftwise/backend:local driftwise/mlflow:local driftwise/frontend:local
#   scripts/test-helm.sh
#
# SKIP_NETWORK_POLICY=1 leaves out the isolation check, for clusters whose network plugin does not
# enforce NetworkPolicy.
set -euo pipefail
cd "$(dirname "$0")/.."

chart=deploy/helm/driftwise
ns=driftwise-test
name=dw-driftwise
context=$(kubectl config current-context)
case "$context" in
  kind-*) ;;
  *) [ "${ALLOW_ANY_CONTEXT:-0}" = 1 ] || {
       echo "Refusing to run on '$context': not a kind cluster (ALLOW_ANY_CONTEXT=1 overrides)." >&2
       exit 1
     } ;;
esac

step() { printf '\n==> %s\n' "$*"; }
diagnose() {
  echo "FAILED — state of the namespace:"
  kubectl -n "$ns" get pods,pvc -o wide || true
  kubectl -n "$ns" get events --sort-by=.lastTimestamp | tail -30 || true
  kubectl -n "$ns" logs -l app.kubernetes.io/instance=dw --all-containers --prefix --tail 25 || true
}
trap diagnose ERR

values=(-f "$chart/ci/bundled-values.yaml" --set image.registry=driftwise --set image.tag=local)

step "Install (namespace enforces the 'restricted' pod security standard)"
kubectl create namespace "$ns"
kubectl label namespace "$ns" pod-security.kubernetes.io/enforce=restricted
helm install dw "$chart" -n "$ns" "${values[@]}" --wait --timeout 10m >/dev/null

step "helm test: console, sign-in and health through the web pod"
helm test dw -n "$ns" --timeout 2m | grep Phase

step "The api and the worker get the dedicated encryption key from the Secret"
for deploy in api worker; do
  kubectl -n "$ns" exec "deploy/$name-$deploy" -- python -c \
    "from driftwise.config import get_settings as s; assert s().encryption_key, 'no key'; print('ok')"
done

step "A model trains: worker, MLflow and object store work together"
# shellcheck disable=SC2016 # the variables are Python's
kubectl -n "$ns" exec -i "deploy/$name-api" -- python - <<'PY'
import json, os, time, urllib.request

BASE = "http://127.0.0.1:8000/api/v1"


def call(path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(BASE + path, data, headers), timeout=30) as r:
        return json.load(r)


token = call("/auth/login", {"email": os.environ["DRIFTWISE_ADMIN_EMAIL"],
                             "password": os.environ["DRIFTWISE_ADMIN_PASSWORD"]})["access_token"]
job = call("/jobs", {"type": "train", "model_name": "iris-classifier", "params": {}}, token)
deadline = time.time() + 180
while job["status"] in ("queued", "running") and time.time() < deadline:
    time.sleep(2)
    job = call(f"/jobs/{job['id']}", token=token)
print("training", job["status"], job["result"])
assert job["status"] == "succeeded"
row = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
answer = call("/models/iris-classifier/predict", {"instances": [row]}, token)
print("prediction", answer["predictions"][0]["prediction"])
PY

if [ "${SKIP_NETWORK_POLICY:-0}" = 1 ]; then
  step "SKIPPED: network isolation (SKIP_NETWORK_POLICY=1)"
else
  step "Only this release's pods reach MLflow, Postgres, the object store and the API"
  kubectl -n "$ns" apply -f - >/dev/null <<YAML
apiVersion: v1
kind: Pod
metadata: { name: stranger }
spec:
  restartPolicy: Never
  securityContext: { runAsNonRoot: true, runAsUser: 10001, seccompProfile: { type: RuntimeDefault } }
  containers:
    - name: stranger
      image: driftwise/backend:local
      imagePullPolicy: Never
      securityContext: { allowPrivilegeEscalation: false, capabilities: { drop: [ALL] } }
      command:
        - python
        - -c
        - |
          import socket, sys, time
          time.sleep(5)  # policies apply shortly after a pod starts
          wrong = []
          for part, port, expected in (("web", 80, True), ("mlflow", 5000, False), ("api", 8000, False),
                                       ("postgres", 5432, False), ("objectstore", 9000, False)):
              try:
                  socket.create_connection((f"$name-{part}", port), 4).close()
                  reachable = True
              except OSError:
                  reachable = False
              print(part, "reachable" if reachable else "blocked", flush=True)
              if reachable != expected:
                  wrong.append(part)
          sys.exit(f"unexpected: {wrong}" if wrong else 0)
YAML
  for _ in $(seq 40); do
    phase=$(kubectl -n "$ns" get pod stranger -o 'jsonpath={.status.phase}')
    case "$phase" in Succeeded|Failed) break ;; esac
    sleep 2
  done
  kubectl -n "$ns" logs stranger
  [ "$phase" = Succeeded ]
fi

step "Upgrade: a new secret restarts the pods that use it, and an extra worker joins"
before=$(kubectl -n "$ns" get pod -l app.kubernetes.io/component=api -o 'jsonpath={.items[0].metadata.name}')
helm upgrade dw "$chart" -n "$ns" "${values[@]}" --set worker.extraReplicas=1 \
  --set secrets.secretKey=ci-only-another-key-0123456789abcdef0123 --wait --timeout 6m >/dev/null
kubectl -n "$ns" rollout status "deploy/$name-api" --timeout=3m
kubectl -n "$ns" wait --for=delete "pod/$before" --timeout=2m
[ "$(kubectl -n "$ns" get deploy "$name-worker-extra" -o 'jsonpath={.status.readyReplicas}')" = 1 ]
helm test dw -n "$ns" --timeout 2m | grep Phase

step "Uninstall keeps the datasets"
helm uninstall dw -n "$ns" --wait >/dev/null 2>&1
kubectl -n "$ns" get pvc "$name-data" -o name
kubectl delete namespace "$ns" --wait=false >/dev/null
printf '\nHelm chart test passed%s.\n' "$([ "${SKIP_NETWORK_POLICY:-0}" = 1 ] && echo ' (network isolation not checked)')"
