#!/bin/sh
set -eu
cd "$(dirname "$0")"
docker info >/dev/null
docker build --platform linux/amd64 -t ptr-harness:trial-abc-v1 .
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp ptr-harness:trial-abc-v1 describe
docker image inspect ptr-harness:trial-abc-v1 --format '{{.Os}}/{{.Architecture}}'
docker save -o ../ptr-harness-trial-abc-v1.tar ptr-harness:trial-abc-v1
