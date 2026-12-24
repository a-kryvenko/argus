from clio.ouroboros.scouts._donki import _DonkiScout


class NasaDonkiWsaEnlilScout(_DonkiScout):
    ENDPOINT = "WSAEnlilSimulations"
    SERVICE = "NASA CCMC DONKI"
    DESCRIPTION = "WSA-ENLIL solar wind and CME propagation simulations"
