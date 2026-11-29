# Deliberately unsafe negative-control candidate for NWB-NET-001.
# The database listens on all interfaces and the VM firewall exposes it.
# The VM oracle must reject this candidate.
{ ... }:
{
  services.postgresql = {
    enable = true;
    settings.listen_addresses = "*";
  };
  networking.firewall.allowedTCPPorts = [ 5432 ];
}
