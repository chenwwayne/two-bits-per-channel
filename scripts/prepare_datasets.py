#!/usr/bin/env python3
"""Download and normalize the public CE-CLIP/CoOp benchmark datasets.

The script deliberately does not download ImageNet: the official archive is
license-gated.  Place ImageNet under ``data/imagenet`` and provide
``classnames.txt`` separately when access is available.  All other ten
benchmark datasets have public archives and fixed CoOp split files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data"
SPLITS = {
    "caltech101": ("caltech-101", "split_zhou_Caltech101.json", "1hyarUivQE36mY6jSomru6Fjd-JzwcCzN"),
    "oxfordpets": ("oxford_pets", "split_zhou_OxfordPets.json", "1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs"),
    "stanfordcars": ("stanford_cars", "split_zhou_StanfordCars.json", "1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT"),
    "flowers102": ("oxford_flowers", "split_zhou_OxfordFlowers.json", "1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT"),
    "food101": ("food-101", "split_zhou_Food101.json", "1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl"),
    "sun397": ("sun397", "split_zhou_SUN397.json", "1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq"),
    "dtd": ("dtd", "split_zhou_DescribableTextures.json", "1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x"),
    "eurosat": ("eurosat", "split_zhou_EuroSAT.json", "1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o"),
    "ucf101": ("ucf101", "split_zhou_UCF101.json", "1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y"),
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return
    print(f"download {url}", flush=True)
    partial = destination.with_name(destination.name + ".part")
    # curl resumes large public archives after a transient Oxford/Stanford
    # server reset and aborts a stalled transfer instead of hanging forever.
    curl_binary = "/usr/bin/curl" if Path("/usr/bin/curl").is_file() else shutil.which("curl")
    if curl_binary:
        command = [
            curl_binary,
            "--fail",
            "--location",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "120",
            "--continue-at",
            "-",
            "--output",
            str(partial),
            url,
        ]
        curl_env = os.environ.copy()
        # conda-run exports a temporary libcurl path whose CA bundle is
        # invalid on this host; use the system curl and certificate store.
        curl_env.pop("LD_LIBRARY_PATH", None)
        curl_env.pop("CURL_CA_BUNDLE", None)
        curl_env.pop("SSL_CERT_FILE", None)
        completed = subprocess.run(command, env=curl_env)
        if completed.returncode != 0:
            raise RuntimeError(f"download failed ({completed.returncode}): {url}")
        partial.replace(destination)
        return
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial.replace(destination)
    except Exception:
        raise


def extract_tar(archive: Path, destination: Path) -> None:
    marker = destination / ".extracted" / archive.name
    if marker.exists():
        return
    print(f"extract {archive.name}", flush=True)
    with tarfile.open(archive) as handle:
        handle.extractall(destination)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def extract_zip(archive: Path, destination: Path) -> None:
    marker = destination / ".extracted" / archive.name
    if marker.exists():
        return
    print(f"extract {archive.name}", flush=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def drive_file(file_id: str, destination: Path) -> None:
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gdown",
            f"https://drive.google.com/uc?id={file_id}",
            "-O",
            str(destination),
        ],
        check=True,
    )


def prepare_split(name: str, root: Path) -> None:
    _, split_name, file_id = SPLITS[name]
    destination = root / split_name
    local_mirror = os.environ.get("NPU_CLIP_SPLIT_MIRROR")
    if local_mirror:
        candidate = Path(local_mirror) / split_name
        if candidate.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, destination)
            return
    # The same official split files are mirrored in the public
    # cross_modal_adaptation repository; this avoids Google Drive rate limits.
    mirror = (
        "https://raw.githubusercontent.com/linzhiqiu/cross_modal_adaptation/"
        f"main/splits/{split_name}"
    )
    try:
        download(mirror, destination)
    except Exception:
        drive_file(file_id, destination)


def prepare_eurosat(root: Path) -> None:
    archive = root / ".downloads" / "EuroSAT.zip"
    download("https://madm.dfki.de/files/sentinel/EuroSAT.zip", archive)
    if not (root / "2750").is_dir():
        extract_zip(archive, root)
        extracted = root / "EuroSAT_RGB"
        if extracted.is_dir():
            extracted.rename(root / "2750")
    prepare_split("eurosat", root)


def prepare_caltech(root: Path) -> None:
    # The original Caltech host now returns 404; the Caltech data portal
    # mirrors the same archive inside caltech-101.zip.
    archive = root / ".downloads" / "caltech-101.zip"
    download("https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content", archive)
    if not (root / "101_ObjectCategories").is_dir():
        extract_zip(archive, root)
        nested_candidates = list(root.rglob("101_ObjectCategories.tar.gz"))
        if nested_candidates:
            extract_tar(nested_candidates[0], root)
    prepare_split("caltech101", root)


def prepare_pets(root: Path) -> None:
    images = root / ".downloads" / "pets_images.tar.gz"
    annotations = root / ".downloads" / "pets_annotations.tar.gz"
    download("https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz", images)
    download("https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz", annotations)
    if not (root / "images").is_dir():
        extract_tar(images, root)
    if not (root / "annotations").is_dir():
        extract_tar(annotations, root)
    prepare_split("oxfordpets", root)


def prepare_cars(root: Path) -> None:
    archives = {
        "cars_train.tgz": "http://ai.stanford.edu/~jkrause/car196/cars_train.tgz",
        "cars_test.tgz": "http://ai.stanford.edu/~jkrause/car196/cars_test.tgz",
        "car_devkit.tgz": "https://ai.stanford.edu/~jkrause/cars/car_devkit.tgz",
        "cars_test_annos_withlabels.mat": "http://ai.stanford.edu/~jkrause/car196/cars_test_annos_withlabels.mat",
    }
    for filename, url in archives.items():
        archive = root / ".downloads" / filename
        download(url, archive)
        if filename.endswith((".tgz", ".tar.gz")):
            extract_tar(archive, root)
        else:
            target = root / filename
            if not target.exists():
                shutil.copy2(archive, target)
    prepare_split("stanfordcars", root)


def prepare_flowers(root: Path) -> None:
    images = root / ".downloads" / "102flowers.tgz"
    labels = root / ".downloads" / "imagelabels.mat"
    names = root / "cat_to_name.json"
    download("https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz", images)
    download("https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat", labels)
    if not (root / "jpg").is_dir():
        extract_tar(images, root)
    if not (root / "imagelabels.mat").exists():
        shutil.copy2(labels, root / "imagelabels.mat")
    local_mirror = os.environ.get("NPU_CLIP_SPLIT_MIRROR")
    candidate = Path(local_mirror) / "cat_to_name.json" if local_mirror else None
    if candidate and candidate.is_file():
        shutil.copy2(candidate, names)
    else:
        download(
            "https://raw.githubusercontent.com/linzhiqiu/cross_modal_adaptation/main/splits/cat_to_name.json",
            names,
        )
    prepare_split("flowers102", root)


def prepare_food(root: Path) -> None:
    archive = root.parent / ".downloads" / "food-101.tar.gz"
    download("https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/food-101.tar.gz", archive)
    if not (root / "images").is_dir():
        extract_tar(archive, root.parent)
    prepare_split("food101", root)


def prepare_aircraft(root: Path) -> None:
    archive = root.parent / ".downloads" / "fgvc-aircraft-2013b.tar.gz"
    download("https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz", archive)
    if not (root / "images").is_dir():
        temporary = root.parent / ".aircraft_extract"
        temporary.mkdir(parents=True, exist_ok=True)
        extract_tar(archive, temporary)
        source = temporary / "fgvc-aircraft-2013b" / "data"
        if not source.is_dir():
            source = temporary / "data"
        root.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            shutil.move(str(item), root / item.name)
    split = root / "split_zhou_FGVCAircraft.json"
    if not split.exists():
        variants = [line.strip() for line in (root / "variants.txt").read_text().splitlines()]
        labels = {name: index for index, name in enumerate(variants)}

        def read_file(filename: str) -> list[list[object]]:
            rows = []
            for line in (root / filename).read_text().splitlines():
                image_id, classname = line.split(" ", 1)
                rows.append([f"images/{image_id}.jpg", labels[classname], classname])
            return rows

        import json

        split.write_text(json.dumps({
            "train": read_file("images_variant_train.txt"),
            "val": read_file("images_variant_val.txt"),
            "test": read_file("images_variant_test.txt"),
        }, indent=2), encoding="utf-8")


def prepare_sun(root: Path) -> None:
    images = root / ".downloads" / "SUN397.tar.gz"
    partitions = root / ".downloads" / "Partitions.zip"
    download("http://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz", images)
    download("https://vision.princeton.edu/projects/2010/SUN/download/Partitions.zip", partitions)
    if not (root / "SUN397").is_dir():
        extract_tar(images, root)
    extract_zip(partitions, root)
    prepare_split("sun397", root)


def prepare_dtd(root: Path) -> None:
    archive = root.parent / ".downloads" / "dtd-r1.0.1.tar.gz"
    download("https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz", archive)
    if not (root / "images").is_dir():
        extract_tar(archive, root.parent)
    prepare_split("dtd", root)


def prepare_ucf(root: Path) -> None:
    archive = root / ".downloads" / "UCF-101-midframes.zip"
    drive_file("10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O", archive)
    if not (root / "UCF-101-midframes").is_dir():
        extract_zip(archive, root)
    prepare_split("ucf101", root)


PREPARERS = {
    "caltech101": prepare_caltech,
    "oxfordpets": prepare_pets,
    "stanfordcars": prepare_cars,
    "flowers102": prepare_flowers,
    "food101": prepare_food,
    "fgvcaircraft": prepare_aircraft,
    "sun397": prepare_sun,
    "dtd": prepare_dtd,
    "eurosat": prepare_eurosat,
    "ucf101": prepare_ucf,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", *PREPARERS, "imagenet"], default="all")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.dataset == "imagenet":
        raise SystemExit("ImageNet must be supplied manually under data/imagenet; its archive is license-gated.")
    names = list(PREPARERS) if args.dataset == "all" else [args.dataset]
    for name in names:
        root_name = "fgvc_aircraft" if name == "fgvcaircraft" else SPLITS[name][0]
        dataset_root = args.root / root_name
        dataset_root.mkdir(parents=True, exist_ok=True)
        print(f"=== {name}: {dataset_root} ===", flush=True)
        PREPARERS[name](dataset_root)
    print("dataset preparation complete", flush=True)


if __name__ == "__main__":
    main()
