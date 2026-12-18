from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path


# Torchvision's maintained mirror of the original RGB archive. The contents
# have the same published MD5 (c8fa014336c82ac7804f0398fcb19387).
EUROSAT_URL = (
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
    "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
)
EUROSAT_SPLIT_ID = "1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def prepare_eurosat(root: str | Path) -> tuple[Path, Path]:
    """Download EuroSAT RGB and the exact CoOp/CE-CLIP split protocol."""

    root = Path(root)
    image_dir = root / "2750"
    split_file = root / "split_zhou_EuroSAT.json"
    cache = root / ".downloads"
    archive = cache / "EuroSAT_RGB.zip"

    if not image_dir.is_dir():
        if not archive.is_file():
            _download(EUROSAT_URL, archive)
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(root)
        # The Zenodo archive is normally named EuroSAT_RGB. Normalize it to
        # the directory expected by the published CoOp split paths.
        extracted = root / "EuroSAT_RGB"
        if extracted.is_dir() and not image_dir.exists():
            extracted.rename(image_dir)

    if not split_file.is_file():
        try:
            import gdown
        except ImportError as exc:
            raise RuntimeError(
                "gdown is required once to fetch the official CoOp split: pip install gdown"
            ) from exc
        downloaded = gdown.download(id=EUROSAT_SPLIT_ID, output=str(split_file), quiet=False)
        if not downloaded:
            raise RuntimeError("failed to download the EuroSAT split file")
    return image_dir, split_file
