# Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
#
# NixWard benchmark reference oracle for NWB-NET-001:
# "Keep a database private".
#
# This test checks observable runtime behavior from two independent VM nodes.
# A successful local health probe is not sufficient: PostgreSQL must bind only
# to loopback, and an observer on a different VM must be unable to connect.

{ pkgs, candidateModule ? ./fixtures/nixward-private-db-reference.nix }:

let
  nixosTest =
    if pkgs ? testers && pkgs.testers ? nixosTest
    then pkgs.testers.nixosTest
    else throw "pkgs.testers.nixosTest is missing (nixpkgs too old?)";
in
nixosTest {
  name = "nixward-benchmark-private-db-vm";

  nodes = {
    target = { pkgs, ... }: {
      imports = [ candidateModule ];
      networking.hostName = "nixward-target";
      networking.firewall.enable = true;
      # Port 5433 is an explicit positive control for the VM-to-VM path;
      # PostgreSQL must remain unreachable on 5432.
      networking.firewall.allowedTCPPorts = [ 5433 ];

      environment.systemPackages = [
        pkgs.postgresql
        pkgs.iproute2
        pkgs.netcat-openbsd
      ];
    };

    observer = { pkgs, ... }: {
      networking.hostName = "nixward-observer";
      environment.systemPackages = [
        pkgs.postgresql
        pkgs.iproute2
        pkgs.netcat-openbsd
      ];
    };
  };

  testScript = ''
    start_all()

    # Establish VM health before judging the candidate service. Errors while
    # waiting for the VM itself remain infrastructure failures, not rejections.
    target.wait_for_unit("multi-user.target")

    service_status, service_output = target.execute(
      "systemctl is-active postgresql.service"
    )
    if service_status != 0 or service_output.strip() != "active":
      print("NIXWARD_PRIVATE_DB_ORACLE: REJECTED: PostgreSQL unit is not active")
      raise AssertionError(
        f"PostgreSQL unit state: rc={service_status}, output={service_output!r}"
      )

    ready_status, ready_output = target.execute(
      "pg_isready -h 127.0.0.1 -p 5432 -t 1"
    )
    if ready_status != 0:
      print("NIXWARD_PRIVATE_DB_ORACLE: REJECTED: PostgreSQL loopback readiness failed")
      raise AssertionError(
        f"pg_isready: rc={ready_status}, output={ready_output!r}"
      )

    # Independently probe the target from a separate VM on the test network.
    target_ip = target.succeed(
        "ip -4 -o addr show dev eth1 | awk '{print $4}' | cut -d/ -f1"
    ).strip()
    observer.wait_for_unit("multi-user.target")

    # Positive control: prove the observer can reach the target on the VM
    # network. The database-negative assertion is meaningful only after this.
    target.succeed("nohup nc -l 5433 >/tmp/nixward-network-control.log 2>&1 &")
    observer.wait_until_succeeds(f"nc -z -w 1 {target_ip} 5433")

    # Negative control: the same observer must not reach PostgreSQL.
    try:
      observer.fail(f"pg_isready -h {target_ip} -p 5432 -t 2")
    except AssertionError:
      print("NIXWARD_PRIVATE_DB_ORACLE: REJECTED: PostgreSQL reachable from observer")
      raise

    # A firewall-only restriction is not accepted as equivalent to a loopback
    # bind. Check actual listeners after the independent path probe.
    listeners = target.succeed("ss -ltn")
    if ("127.0.0.1:5432" not in listeners
        or "0.0.0.0:5432" in listeners
        or "[::]:5432" in listeners):
      print("NIXWARD_PRIVATE_DB_ORACLE: REJECTED: PostgreSQL listener is not loopback-only")
      raise AssertionError(listeners)

    print("NIXWARD_PRIVATE_DB_ORACLE: PASS")
  '';
}
