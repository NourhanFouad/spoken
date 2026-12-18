"""Fetch the Free Spoken Digit Dataset recordings (CC BY-SA 4.0)."""

import pathlib
import urllib.request
import zipfile

URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"


def main():
    base = pathlib.Path(__file__).resolve().parent
    target = base / "recordings"
    if target.exists() and any(target.glob("*.wav")):
        print("have %s" % target)
        return
    archive = base / "fsdd.zip"
    print("fetching %s" % URL)
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.endswith(".wav"):
                bundle.extract(name, base / "_unpack")
    target.mkdir(parents=True, exist_ok=True)
    for wav in (base / "_unpack").rglob("*.wav"):
        wav.replace(target / wav.name)
    print("done: %d recordings in %s" % (len(list(target.glob("*.wav"))), target))


if __name__ == "__main__":
    main()
