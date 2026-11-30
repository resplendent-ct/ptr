#!/bin/sh
set -eu
cd "$(dirname "$0")"
DOCKER_BIN=${DOCKER_BIN:-docker}
case "$DOCKER_BIN" in
  /*) PATH="$(dirname "$DOCKER_BIN"):$PATH"; export PATH ;;
esac
BASE_IMAGE=ptr-harness:conditional-recovery-v55-sdk104
EXPECTED_BASE=sha256:dadf55ceadce90af919e8c67b669d932e9e7b7c49dc425187e0a50f343587cd6
if ! "$DOCKER_BIN" image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  "$DOCKER_BIN" load -i ../ptr-harness-conditional-recovery-v55-sdk104.tar
fi
ACTUAL_BASE=$("$DOCKER_BIN" image inspect "$BASE_IMAGE" --format '{{.Id}}')
[ "$ACTUAL_BASE" = "$EXPECTED_BASE" ] || { echo 'The local v55 base differs from the qualified B/C lock.' >&2; exit 1; }
"$DOCKER_BIN" build --load --platform linux/amd64 -t ptr-harness:efficient-runtime-v79-sdk104 .
"$DOCKER_BIN" run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp ptr-harness:efficient-runtime-v79-sdk104 describe
"$DOCKER_BIN" image inspect ptr-harness:efficient-runtime-v79-sdk104 --format '{{.Os}}/{{.Architecture}}'
"$DOCKER_BIN" save -o ../ptr-harness-efficient-runtime-v79-sdk104.tar ptr-harness:efficient-runtime-v79-sdk104
