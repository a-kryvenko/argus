from clio.ouroboros.scouts._donki import _DonkiScout


class NasaDonkiIpsScout(_DonkiScout):
    ENDPOINT = "IPS"
    SERVICE = "NASA CCMC DONKI"
    DESCRIPTION = "Interplanetary shock events"
