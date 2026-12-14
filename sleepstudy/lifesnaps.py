"""Extract only the public daily table from the pinned Zenodo archive."""

import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

DAILY = Path("data/lifesnaps/daily.csv")
URL = "https://zenodo.org/api/records/7229547/files/rais_anonymized.zip/content"
SIZE = 615037493


def read_range(start, stop):
    request = Request(URL, headers={"Range": f"bytes={start}-{stop - 1}"})
    with urlopen(request, timeout=90) as response:
        if response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{SIZE}":
            raise RuntimeError("Archive version or range support changed")
        return response.read()


def download():
    if DAILY.exists():
        return
    tail = read_range(SIZE - 65536, SIZE)
    with tempfile.TemporaryFile() as buf:
        buf.seek(SIZE - len(tail))
        buf.write(tail)
        with zipfile.ZipFile(buf) as index:
            info = index.getinfo(
                "rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv"
            )
            start = info.header_offset
            stop = min(x.header_offset for x in index.infolist() if x.header_offset > start)
            buf.seek(start)
            buf.write(read_range(start, stop))
            table = index.read(info)  # includes CRC verification
    DAILY.parent.mkdir(exist_ok=True, parents=True)
    DAILY.write_bytes(table)


if __name__ == "__main__":
    download()
