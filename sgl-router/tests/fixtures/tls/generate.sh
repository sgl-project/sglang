#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0
#
# Regenerates the TLS test fixtures in this directory: a private CA, a server
# certificate for localhost / 127.0.0.1 and a client certificate, all valid for
# ten years. The keys are test-only and public; the CA key is discarded, so
# rerun this script to replace the whole set rather than to extend it.
set -euo pipefail
cd "$(dirname "$0")"

key() { openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$1" 2>/dev/null; }
sign() { # name, subject, extensions, signing arguments...
  local name="$1" subject="$2" extensions="$3"
  shift 3
  openssl req -new -key "$name.key" -subj "$subject" -out "$name.csr"
  openssl x509 -req -in "$name.csr" -days 3650 -sha256 \
    -extfile <(printf '%b' "$extensions") "$@" -out "$name.pem" 2>/dev/null
}

key ca.key
sign ca "/CN=sgl-router test CA" \
  "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\n" \
  -signkey ca.key

key server.key
sign server "/CN=localhost" \
  "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n" \
  -CA ca.pem -CAkey ca.key -CAcreateserial

key client.key
sign client "/CN=sgl-router test client" \
  "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=clientAuth\n" \
  -CA ca.pem -CAkey ca.key -CAcreateserial

rm -f ca.key ca.srl ./*.csr
