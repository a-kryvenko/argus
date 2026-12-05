"""Extract the archived L1 NetCDF member from the tail of NOAA's full3D tar.gz objects."""

import argparse
import hashlib
import json
import re
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from enlil import BASE, STORE, listing, session

MIB = 1024**2
RAW = STORE / "tar_members"


def get_member(decoded: bytes) -> bytes | None:
    for found in re.finditer(rb"/evo\.l1\.nc\x00", decoded):
        # A POSIX tar pathname starts within 100 bytes of the terminating NUL.
        for start in range(max(0, found.end() - 100), found.start()):
            header = decoded[start : start + 512]
            if header[257:262] != b"ustar":
                continue
            try:
                info = tarfile.TarInfo.frombuf(header, "ascii", "strict")
            except (tarfile.HeaderError, ValueError, UnicodeError):
                continue
            if (
                not info.isfile()
                or not info.name.endswith("/evo.l1.nc")
                or not 1e4 <= info.size <= 5e6
            ):
                continue
            payload = decoded[start + 512 : start + 512 + info.size]
            if len(payload) == info.size and payload.startswith((b"CDF", b"\x89HDF")):
                return payload
    return None


def block_candidates(aligned: bytes) -> np.ndarray:
    # RFC 1951 dynamic Huffman blocks start with a complete code-length tree.
    # Checking its Kraft sum eliminates most false block starts before inflation.
    octets = np.frombuffer(aligned[:90012], np.uint8).astype(np.int32)
    candidates = np.flatnonzero((octets[:90000] & 7) == 4)
    words = (
        octets[candidates]
        | (octets[candidates + 1] << 8)
        | (octets[candidates + 2] << 16)
    )
    keep = ((words >> 3) & 31) <= 29
    pos = candidates[keep]
    count = ((words[keep] >> 13) & 15) + 4
    kraft = np.zeros(len(pos), dtype=int)
    for i in range(19):
        byte, bit = divmod(17 + i * 3, 8)
        lens = ((octets[pos + byte] | (octets[pos + byte + 1] << 8)) >> bit) & 7
        kraft += np.where((i < count) & (lens > 0), 128 >> lens, 0)
    return pos[kraft == 128]


def extract(raw: bytes) -> bytes | None:
    # A gzip file ends with an eight-byte trailer. Start at an interior dynamic
    # DEFLATE block, checking an actual stream end rather than accepting a prefix.
    a = np.frombuffer(raw[:-8], np.uint8)
    for shift in range(8):
        aligned = (
            bytes(a)
            if shift == 0
            else bytes((a[:-1] >> shift) | (a[1:] << (8 - shift)))
            + bytes([int(a[-1]) >> shift])
        )
        for pos in block_candidates(aligned):
            try:
                inf = zlib.decompressobj(-15, zdict=bytes(32768))
                prefix = inf.decompress(aligned[pos : pos + 1800])
                if len(prefix) < 1100:
                    continue
                decoded = prefix + inf.decompress(aligned[pos + 1800 :])
                if not inf.eof or len(decoded) < 100000:
                    continue
                member = get_member(decoded)
                if member is None:
                    # This valid stream suffix did not include a complete L1 member.
                    break
                # Bytes copied from the inaccessible 32 KiB dictionary must not reach
                # any part of the tar header or NetCDF payload we publish.
                alternate = zlib.decompressobj(-15, zdict=b"\xff" * 32768)
                if (
                    get_member(alternate.decompress(aligned[pos:])) != member
                    or not alternate.eof
                ):
                    continue
                return member
            except zlib.error:
                continue
    return None


def fetch(
    obj: dict, lengths: tuple[int, ...] = (4 * MIB, 12 * MIB, 32 * MIB, 64 * MIB)
) -> dict:
    key = obj["key"]
    stem = hashlib.sha256((key + obj["etag"]).encode()).hexdigest()
    receipt = RAW / (stem + ".json")
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if r.get("file") and (RAW / (stem + ".nc")).is_file():
            return r
    for length in lengths:
        n = min(length, obj["size"])
        with session().get(
            BASE + key,
            headers={"Range": f"bytes=-{n}", "Accept-Encoding": "identity"},
            timeout=(12, 90),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            if (
                resp.status_code != 206
                or resp.headers.get("Content-Range")
                != f"bytes {obj['size'] - n}-{obj['size'] - 1}/{obj['size']}"
                or resp.headers.get("ETag") != obj["etag"]
            ):
                raise ValueError(f"Range or version mismatch for {key}")
            raw = resp.content
        if len(raw) != n:
            raise ValueError(f"Incomplete byte range for {key}")
        member = extract(raw)
        if member:
            path = RAW / (stem + ".nc")
            path.write_bytes(member)
            r = dict(
                **obj,
                file=str(Path("data/mnt/accuracy_reach/enlil/tar_members") / path.name),
                sha256=hashlib.sha256(member).hexdigest(),
                suffix_bytes=n,
                suffix_sha256=hashlib.sha256(raw).hexdigest(),
            )
            receipt.write_text(json.dumps(r) + "\n")
            return r
    r = dict(
        **obj, error=f"complete L1 member not found in last {max(lengths) // MIB} MiB"
    )
    receipt.write_text(json.dumps(r) + "\n")
    return r


def run() -> None:
    RAW.mkdir(exist_ok=True, parents=True)
    dirs = []
    for year in ["202312", "2024", "2025", "2026"]:
        _, folders = listing("wsa_enlil." + year, "/")
        dirs.extend(
            p
            for p in folders
            if re.fullmatch(r"wsa_enlil\.\d{8}/", p) and p[10:18] <= "20261204"
        )
    with ThreadPoolExecutor(max_workers=10) as pool:
        objs = [
            o
            for items, _ in pool.map(listing, sorted(dirs))
            for o in items
            if o["key"].lower().endswith("full3d.tgz")
        ]
    # Even identical runs can have different public timestamps in the two layouts.
    todo = list(reversed(objs))

    def collect_one(obj: dict) -> dict:
        try:
            return fetch(obj)
        except (OSError, ValueError, RuntimeError) as err:
            return dict(**obj, error=str(err))

    print("full archives", len(objs), "unrepresented", len(todo), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        result = []
        for i, r in enumerate(pool.map(collect_one, todo), 1):
            result.append(r)
            if i % 50 == 0:
                print(
                    i,
                    "/",
                    len(todo),
                    "success",
                    sum("file" in x for x in result),
                    flush=True,
                )
    (STORE / "tar_inventory_all.json").write_text(
        json.dumps(
            dict(
                listed=len(objs),
                runs=[r for r in result if "file" in r],
                failures=[r for r in result if "file" not in r],
            ),
            indent=1,
        )
    )
    print(
        "scanned",
        len(result),
        "extracted",
        sum("file" in r for r in result),
        flush=True,
    )


def retry_missing() -> None:
    path = STORE / "tar_inventory_all.json"
    inventory = json.loads(path.read_bytes())
    failures = []
    for obj in inventory["failures"]:
        obj.pop("error", None)
        item = fetch(obj, (64 * MIB,))
        if "file" in item:
            inventory["runs"].append(item)
        else:
            failures.append(item)
    inventory["failures"] = failures
    path.write_text(json.dumps(inventory, indent=1))
    print("retained", len(inventory["runs"]), "unavailable", len(failures), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-missing", action="store_true")
    if parser.parse_args().retry_missing:
        retry_missing()
    else:
        run()
