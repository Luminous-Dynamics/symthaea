#!/bin/sh
# Sovereign Scan public installer is temporarily retired.
#
# The former install.nixforhumanity.org hostname is no longer controlled by
# Luminous Dynamics. The referenced nixforhumanity GitHub repository has no
# published releases, so this script must not attempt to download or execute
# an unverified binary.
#
# Use the maintained Symthaea source repository and its local build
# documentation for development. A public installer will return only after
# a signed, checksum-verified GitHub release and a controlled .io delivery
# endpoint have both been deployed and tested.

set -eu

cat <<'NOTICE'
Sovereign Scan public installer is not currently available.

The former installer domain is unowned and the old binary release endpoint
has no published release. No download or execution has been attempted.

Source and current project status:
  https://github.com/Luminous-Dynamics/symthaea

Organization:
  https://luminousdynamics.io/projects/

Do not use historical install.nixforhumanity.org commands.
NOTICE

exit 1
