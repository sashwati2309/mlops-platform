# Kubernetes

The Helm chart in [`deploy/helm/driftwise`](../deploy/helm/driftwise) runs the same images as
Docker Compose on a cluster. For a single server, [Docker Compose](deployment.md) is simpler.

**Contents**

* [What gets installed](#what-gets-installed)
* [Build and push the images](#build-and-push-the-images)
* [Try it out](#try-it-out)
* [Production](#production)
* [Scaling](#scaling)
* [Security](#security)
* [Upgrade, back up, uninstall](#upgrade-back-up-uninstall)
* [Test the chart](#test-the-chart)
* [Troubleshooting](#troubleshooting)

You need Kubernetes with a default storage class, Helm 3, and a registry the cluster can pull from.

## What gets installed

| Part | Kind | Notes |
|---|---|---|
| `web` | Deployment | nginx with the console; the only part an ingress talks to |
| `api` | Deployment | Runs database migrations when it starts |
| `worker` | Deployment | Jobs, the scheduler and alerts; always one |
| `worker-extra` | Deployment | Optional workers that only run jobs |
| `mlflow` | Deployment | Tracking server and registry |
| `postgres`, `objectstore` | StatefulSets | Optional; for trying it out, not for production |
| `data` | PersistentVolumeClaim | Uploaded datasets, shared by the api and the workers |

## Build and push the images

The project does not publish images yet, so build them and push them to your own registry:

```bash
REGISTRY=registry.example.com/driftwise
TAG=1.0.0
for part in backend mlflow frontend; do
  docker build -f docker/$part.Dockerfile -t $REGISTRY/$part:$TAG .
  docker push $REGISTRY/$part:$TAG
done
```

Pass `image.registry` and `image.tag` to Helm as shown below. For a private registry, also set
`imagePullSecrets`.

## Try it out

This installs everything in the cluster, with demo models and two weeks of history:

```bash
helm install driftwise deploy/helm/driftwise -n driftwise --create-namespace \
  --set image.registry=$REGISTRY --set image.tag=$TAG \
  --set admin.email=you@example.com --set admin.password='<at least 8 characters>' \
  --set secrets.secretKey="$(openssl rand -hex 32)" \
  --set postgresql.password="$(openssl rand -hex 16)" \
  --set objectStore.secretKey="$(openssl rand -hex 16)" \
  --set demo.enabled=true --timeout 10m
helm test driftwise -n driftwise
kubectl -n driftwise port-forward svc/driftwise-web 3000:80
```

Open <http://localhost:3000>. Keep the generated values: Helm needs the same ones on every upgrade
(`helm get values driftwise -n driftwise` shows them).

## Production

Use a managed Postgres and S3-compatible storage. Create two databases (`driftwise` and `mlflow`),
a bucket, and a Secret with these keys:

```bash
kubectl -n driftwise create secret generic driftwise-credentials \
  --from-literal=secret-key="$(openssl rand -hex 32)" \
  --from-literal=admin-password='<at least 8 characters>' \
  --from-literal=database-url='postgresql+psycopg://user:password@db.example.com:5432/driftwise?sslmode=require' \
  --from-literal=mlflow-database-url='postgresql+psycopg://user:password@db.example.com:5432/mlflow?sslmode=require' \
  --from-literal=s3-access-key='<key>' \
  --from-literal=s3-secret-key='<secret>' \
  --from-literal=encryption-key="$(openssl rand -hex 32)"   # optional, see below
```

`values-production.yaml`:

```yaml
image:
  registry: registry.example.com/driftwise
  tag: 1.0.0
admin:
  email: you@example.com
secrets:
  existingSecret: driftwise-credentials
postgresql:
  enabled: false
objectStore:
  enabled: false
externalObjectStore:
  endpoint: ""              # empty = AWS S3
artifacts:
  bucket: my-models
  region: eu-central-1
  createBucket: false
ingress:
  enabled: true
  className: nginx
  host: driftwise.example.com
  tlsSecretName: driftwise-tls
web:
  trustedProxies: 10.0.0.0/8   # where the ingress controller runs
```

```bash
helm install driftwise deploy/helm/driftwise -n driftwise -f values-production.yaml
```

Without `existingSecret` the chart writes a Secret from your values; the keys for external storage
are then `objectStore.accessKey` and `objectStore.secretKey`. Pods do not notice changes to a
Secret you manage: run `kubectl -n driftwise rollout restart deployment` after a change.

`web.trustedProxies` lets the sign-in limit see the real client address. The upload limit
(`web.maxUploadMb`) may also have to be raised on the ingress controller. Every value is explained
in [`values.yaml`](../deploy/helm/driftwise/values.yaml); application settings go into `config`
(see [configuration.md](configuration.md)).

### Encryption key

Secrets that Driftwise stores, such as the AI provider's key, are encrypted with
`DRIFTWISE_ENCRYPTION_KEY`. It is optional: without it the key is derived from `secrets.secretKey`,
which then can't be changed without entering those secrets again. A dedicated key keeps the two
apart, so set one when you install:

* with the chart's Secret: `--set secrets.encryptionKey="$(openssl rand -hex 32)"` (at least 32
  characters; the schema refuses shorter ones);
* with `existingSecret`: the optional key `encryption-key` in your Secret.

Left empty, neither the Secret nor the pods get the variable. Keep both keys out of `config`: it
becomes a ConfigMap, and the schema refuses secret settings there.

To rotate (or to add a dedicated key later), follow
[the rotation steps](configuration.md#rotating-the-encryption-key) with these values:

1. Set the new key in `secrets.encryptionKey` and the old one in `secrets.encryptionOldKeys`
   (comma-separated; keys `encryption-key` and `encryption-old-keys` with `existingSecret`). The
   first time, leave `encryptionOldKeys` empty: the key derived from `secretKey` is always tried.
2. `helm upgrade` (pods restart by themselves when the chart's Secret changes; after changing your
   own Secret run `kubectl -n driftwise rollout restart deployment`), then
   `kubectl -n driftwise exec deploy/driftwise-api -- driftwise rotate-secrets`.
3. Empty `secrets.encryptionOldKeys` and upgrade again.

## Scaling

* **api and web:** raise `api.replicas` and `web.replicas`. The sign-in limit is counted per API
  replica.
* **worker:** raise `worker.extraReplicas` to run more jobs at once.
* **Storage:** the api and the workers share the dataset volume. With `ReadWriteOnce` (the default)
  they are kept on one node and updates stop the old pods first, which means a short pause. With
  `data.accessMode: ReadWriteMany` (NFS, EFS, Azure Files, ...) they spread over nodes and roll out
  without a pause. The access mode of an existing volume cannot be changed.

## Security

* Every pod meets the `restricted` pod security standard: no root, no privileges, read-only root
  file system. No pod gets a Kubernetes API token.
* MLflow, Postgres and the object store have no Driftwise login. Network policies let only this
  release's pods reach them. **They work only if the cluster's network plugin enforces
  NetworkPolicy**; check yours.
* `/metrics` is closed to other pods until you name your Prometheus in
  `networkPolicy.metricsFrom`.

To open the MLflow UI, use
`kubectl -n driftwise port-forward svc/driftwise-mlflow 5000:5000`. If you publish it behind your
own login, set `config.DRIFTWISE_MLFLOW_UI_URL` and the console links to it.

## Upgrade, back up, uninstall

```bash
helm upgrade driftwise deploy/helm/driftwise -n driftwise -f values-production.yaml
```

The api migrates the database when it starts. Back up Postgres, the bucket and the dataset volume
first; they belong together.

`helm uninstall driftwise -n driftwise` keeps the dataset volume and the volumes of the bundled
Postgres and object store. Delete the claims yourself when you no longer need the data.

## Test the chart

[`scripts/test-helm.sh`](../scripts/test-helm.sh) installs the chart on a
[kind](https://kind.sigs.k8s.io) cluster in a namespace that enforces the `restricted` standard. It
signs in, trains a model, predicts, checks that other pods cannot reach the internal parts,
upgrades and uninstalls. CI runs it on every pull request, together with `helm lint` and a schema
check of the rendered files.

```bash
docker compose build
kind create cluster
kind load docker-image driftwise/backend:local driftwise/mlflow:local driftwise/frontend:local
scripts/test-helm.sh
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImagePullBackOff` | The images are not in `image.registry`, or `imagePullSecrets` is missing. |
| Helm stops with a message about a secret | A required value is missing or too short; the message names it. |
| `data` claim stays `Pending` | No default storage class; set `data.storageClassName` (and those of the bundled services). |
| api restarts a few times on the first install | It waits for the database. It should settle within a minute or two. |
| api or worker stays `Pending` after an update | The `ReadWriteOnce` volume ties them to one node and that node is full. |
| Everyone shares one sign-in limit | Set `web.trustedProxies` to the ingress controller's addresses. |
