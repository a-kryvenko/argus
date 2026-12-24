from clio.ouroboros.scouts._donki import _DonkiScout


class NasaDonkiCmeScout(_DonkiScout):
    ENDPOINT = "CME"
    SERVICE = "NASA CCMC DONKI"
    DESCRIPTION = "Coronal mass ejection events"
