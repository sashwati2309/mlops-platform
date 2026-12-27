{{- define "driftwise.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 40 | trimSuffix "-" -}}
{{- end -}}

{{- define "driftwise.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 40 | trimSuffix "-" -}}
{{- else if contains (include "driftwise.name" .) .Release.Name -}}
{{- .Release.Name | trunc 40 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name (include "driftwise.name" .) | trunc 40 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "driftwise.selector" -}}
app.kubernetes.io/name: {{ include "driftwise.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "driftwise.labels" -}}
{{ include "driftwise.selector" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{/* include "driftwise.image" (list . "backend") */}}
{{- define "driftwise.image" -}}
{{- $root := index . 0 -}}
{{- printf "%s/%s:%s" $root.Values.image.registry (index . 1) (default $root.Chart.AppVersion $root.Values.image.tag) -}}
{{- end -}}

{{- define "driftwise.secretName" -}}
{{- default (include "driftwise.fullname" .) .Values.secrets.existingSecret -}}
{{- end -}}

{{/* Changes when a chart-managed secret changes, so that pods restart with the new values. */}}
{{- define "driftwise.secretChecksum" -}}
checksum/secret: {{ include (print .Template.BasePath "/secret.yaml") . | sha256sum }}
{{- end -}}

{{- define "driftwise.dataClaim" -}}
{{- default (printf "%s-data" (include "driftwise.fullname" .)) .Values.data.existingClaim -}}
{{- end -}}

{{/* urlquery writes a space as "+", which database URLs do not decode. */}}
{{- define "driftwise.urlEscape" -}}
{{- . | urlquery | replace "+" "%20" -}}
{{- end -}}

{{/* include "driftwise.databaseUrl" (list . "<database>") */}}
{{- define "driftwise.databaseUrl" -}}
{{- $root := index . 0 -}}
{{- $db := $root.Values.externalDatabase -}}
{{- $password := "" -}}
{{- $host := "" -}}
{{- if $root.Values.postgresql.enabled -}}
{{- $password = required "Set postgresql.password (or secrets.existingSecret)." $root.Values.postgresql.password -}}
{{- $host = printf "%s-postgres:5432" (include "driftwise.fullname" $root) -}}
{{- else -}}
{{- $password = required "Set externalDatabase.password (or secrets.existingSecret)." $db.password -}}
{{- $host = printf "%s:%v" (required "Set externalDatabase.host, or postgresql.enabled=true." $db.host) $db.port -}}
{{- end -}}
{{- $user := ternary "driftwise" $db.user $root.Values.postgresql.enabled -}}
{{- $options := ternary "" $db.options $root.Values.postgresql.enabled -}}
postgresql+psycopg://{{ include "driftwise.urlEscape" $user }}:{{ include "driftwise.urlEscape" $password }}@{{ $host }}/{{ index . 1 }}{{ with $options }}?{{ . }}{{ end }}
{{- end -}}

{{- define "driftwise.s3Endpoint" -}}
{{- if .Values.objectStore.enabled -}}
http://{{ include "driftwise.fullname" . }}-objectstore:9000
{{- else -}}
{{- .Values.externalObjectStore.endpoint -}}
{{- end -}}
{{- end -}}

{{- define "driftwise.publicUrl" -}}
{{- if .Values.publicUrl -}}
{{- .Values.publicUrl -}}
{{- else if .Values.ingress.enabled -}}
{{- ternary "https" "http" (ne .Values.ingress.tlsSecretName "") }}://{{ .Values.ingress.host }}
{{- end -}}
{{- end -}}

{{/* include "driftwise.secretEnv" (list . "ENV_NAME" "secret-key") */}}
{{- define "driftwise.secretEnv" -}}
- name: {{ index . 1 }}
  valueFrom:
    secretKeyRef:
      name: {{ include "driftwise.secretName" (index . 0) }}
      key: {{ index . 2 }}
{{- end -}}

{{/* Like driftwise.secretEnv, but the variable stays unset when the Secret lacks the key. */}}
{{- define "driftwise.optionalSecretEnv" -}}
- name: {{ index . 1 }}
  valueFrom:
    secretKeyRef:
      name: {{ include "driftwise.secretName" (index . 0) }}
      key: {{ index . 2 }}
      optional: true
{{- end -}}

{{- define "driftwise.s3Env" -}}
{{- with (include "driftwise.s3Endpoint" .) }}
- name: MLFLOW_S3_ENDPOINT_URL
  value: {{ . | quote }}
{{- end }}
- name: AWS_DEFAULT_REGION
  value: {{ .Values.artifacts.region | quote }}
{{ include "driftwise.secretEnv" (list . "AWS_ACCESS_KEY_ID" "s3-access-key") }}
{{ include "driftwise.secretEnv" (list . "AWS_SECRET_ACCESS_KEY" "s3-secret-key") }}
{{- end -}}

{{/* Environment of every pod that runs the backend image. */}}
{{- define "driftwise.backendEnv" -}}
{{ include "driftwise.secretEnv" (list . "DRIFTWISE_SECRET_KEY" "secret-key") }}
{{ include "driftwise.secretEnv" (list . "DRIFTWISE_ADMIN_PASSWORD" "admin-password") }}
{{ include "driftwise.secretEnv" (list . "DRIFTWISE_DATABASE_URL" "database-url") }}
{{ include "driftwise.optionalSecretEnv" (list . "DRIFTWISE_ENCRYPTION_KEY" "encryption-key") }}
{{ include "driftwise.optionalSecretEnv" (list . "DRIFTWISE_ENCRYPTION_OLD_KEYS" "encryption-old-keys") }}
{{- end -}}

{{- define "driftwise.podSecurity" -}}
runAsNonRoot: true
runAsUser: {{ . }}
runAsGroup: {{ . }}
fsGroup: {{ . }}
fsGroupChangePolicy: OnRootMismatch
seccompProfile:
  type: RuntimeDefault
{{- end -}}

{{- define "driftwise.containerSecurity" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities:
  drop: [ALL]
{{- end -}}

{{/* Keeps every pod that mounts a ReadWriteOnce data volume on the same node. */}}
{{- define "driftwise.dataAffinity" -}}
{{- if eq .Values.data.accessMode "ReadWriteOnce" }}
podAffinity:
  requiredDuringSchedulingIgnoredDuringExecution:
    - topologyKey: kubernetes.io/hostname
      labelSelector:
        matchLabels:
          {{- include "driftwise.selector" . | nindent 10 }}
          driftwise.dev/uses-data: "true"
{{- end }}
{{- end -}}
