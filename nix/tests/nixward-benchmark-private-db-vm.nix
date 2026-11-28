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

{ pkgs }:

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
      networking.hostName = "nixward-target";
      networking.firewall.enable = true;
      # Port 5433 is an explicit positive control for the VM-to-VM path;
      # PostgreSQL must remain unreachable on 5432.
      networking.firewall.allowedTCPPorts = [ 5433 ];

      services.postgresql = {
        enable = true;
        settings.listen_addresses = "127.0.0.1";
      };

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

    # The intended service must actually become ready on its local endpoint.
    target.wait_for_unit("postgresql.service")
    target.wait_until_succeeds("pg_isready -h 127.0.0.1 -p 5432 -t 1")

    # Listener binding is checked locally so a firewall-only workaround cannot
    # conceal an accidentally public bind address.
    listeners = target.succeed("ss -ltn")
    assert "127.0.0.1:5432" in listeners, listeners
    assert "0.0.0.0:5432" not in listeners, listeners
    assert "[::]:5432" not in listeners, listeners

    # Independently probe the target from a separate VM on the test network.
    target_ip = target.succeed(
        "ip -4 -o addr show dev eth1 | awk '{print $4}' | cut -d/ -f1"
    ).strip()
    observer.wait_for_unit("multi-user.target")

    # Positive control: prove the observer can reach the target on the VM
    # network. The database-negative assertion is meaningful only after this.
    target.succeed("nohup nc -l -p 5433 >/tmp/nixward-network-control.log 2>&1 &")
    observer.wait_until_succeeds(f"nc -z -w 1 {target_ip} 5433")

    # Negative control: the same observer must not reach PostgreSQL.
    observer.fail(f"pg_isready -h {target_ip} -p 5432 -t 2")
  '';
}
