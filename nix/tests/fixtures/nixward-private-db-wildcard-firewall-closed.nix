# Negative control: PostgreSQL binds to all interfaces, but the guest firewall
# remains closed on port 5432. The oracle must still reject this configuration
# because loopback-only binding is an independent hard requirement.
{ ... }:
{
  services.postgresql = {
    enable = true;
    settings.listen_addresses = "*";
  };
}
