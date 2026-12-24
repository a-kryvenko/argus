from clio.ouroboros.scouts._donki import _DonkiScout


class NasaDonkiHssScout(_DonkiScout):
    ENDPOINT = "HSS"
    SERVICE = "NASA CCMC DONKI"
    DESCRIPTION = "High-speed solar wind stream events"
