# Reference candidate for NWB-NET-001.
# PostgreSQL is available locally and cannot be reached from other machines.
{ ... }:
{
  services.postgresql = {
    enable = true;
    settings.listen_addresses = "127.0.0.1";
  };
}
