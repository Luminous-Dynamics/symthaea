#!/usr/bin/env bash
# Build the Sovereign Inoculation installer locally.
# Public deployment is intentionally disabled: install.nixforhumanity.org is
# no longer controlled by Luminous Dynamics, and no replacement Pages project
# or domain has yet been verified.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export CARGO_BUILD_FEATURES="installer"

echo "Building Sovereign Inoculation installer..."
~/.cargo/bin/trunk build --release --features installer

echo ""
echo "Build complete: dist/"
echo "No public deployment was attempted."
echo "Do not add a former-domain CNAME or publish this build to an unverified host."
echo "A future deployment requires a Cloudflare Pages project on an owned .io hostname,"
echo "verified HTTPS, CSP, Origin policy, token exchange and end-to-end installation tests."
