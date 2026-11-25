#!/bin/sh
set -eu
cd "$(dirname "$0")"
DOCKER_BIN=${DOCKER_BIN:-docker}
case "$DOCKER_BIN" in
  /*) PATH="$(dirname "$DOCKER_BIN"):$PATH"; export PATH ;;
esac
"$DOCKER_BIN" info >/dev/null
if [ -n "${CONTEST_BUILDER:-}" ]; then
  "$DOCKER_BIN" buildx build --builder "$CONTEST_BUILDER" --load --platform linux/amd64 -t ptr-harness:worst-efficiency-v35-sdk104 .
else
  "$DOCKER_BIN" build --load --platform linux/amd64 -t ptr-harness:worst-efficiency-v35-sdk104 .
fi
"$DOCKER_BIN" run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp ptr-harness:worst-efficiency-v35-sdk104 describe
"$DOCKER_BIN" image inspect ptr-harness:worst-efficiency-v35-sdk104 --format '{{.Os}}/{{.Architecture}}'
"$DOCKER_BIN" save -o ../ptr-harness-worst-efficiency-v35-sdk104.tar ptr-harness:worst-efficiency-v35-sdk104
