from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class _ConvertToRGB:
    """Picklable callable for transforms.Lambda on Windows spawn workers."""

    def __call__(self, image):
        return image.convert("RGB")


@dataclass(frozen=True)
class SplitItem:
    path: Path
    label: int
    classname: str


def clip_transform(
    training: bool,
    image_size: int = 224,
    random_resized_crop_scale: tuple[float, float] = (0.08, 1.0),
) -> Callable:
    if training:
        geometry = [
            transforms.RandomResizedCrop(
                image_size,
                scale=random_resized_crop_scale,
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        geometry = [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ]
    return transforms.Compose(
        [
            *geometry,
            transforms.Lambda(_ConvertToRGB()),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


class CoOpSplitDataset(Dataset):
    """Dataset reader for the split_zhou_*.json protocol used by CoOp."""

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        split: str,
        *,
        transform: Callable | None = None,
        shots: int | None = None,
        seed: int = 1,
    ) -> None:
        self.root = Path(root)
        self.split_file = Path(split_file)
        self.transform = transform
        with self.split_file.open("r", encoding="utf-8") as handle:
            protocol = json.load(handle)
        if split not in protocol:
            raise KeyError(f"split {split!r} not present in {self.split_file}")

        items = [self._parse_item(entry) for entry in protocol[split]]
        missing = [item.path for item in items if not item.path.is_file()]
        if missing:
            examples = ", ".join(str(path) for path in missing[:3])
            raise FileNotFoundError(
                f"{len(missing)} images from {self.split_file} are missing; "
                f"check --data-root (examples: {examples})"
            )
        if shots is not None:
            items = self._fewshot(items, shots, seed)
        self.items = items
        classnames: dict[int, str] = {}
        for item in items:
            classnames[item.label] = item.classname
        self.classnames = [classnames[index] for index in sorted(classnames)]

    def _parse_item(self, entry: list) -> SplitItem:
        relative_path, label, classname = entry
        path = self.root / str(relative_path)
        if not path.is_file():
            # Some mirrors place paths under 2750 but omit that prefix in JSON.
            fallback = self.root / "2750" / str(relative_path)
            if fallback.is_file():
                path = fallback
        return SplitItem(path, int(label), str(classname))

    @staticmethod
    def _fewshot(items: list[SplitItem], shots: int, seed: int) -> list[SplitItem]:
        by_label: dict[int, list[SplitItem]] = defaultdict(list)
        for item in items:
            by_label[item.label].append(item)
        rng = random.Random(seed)
        selected: list[SplitItem] = []
        for label in sorted(by_label):
            candidates = by_label[label]
            if len(candidates) < shots:
                raise ValueError(
                    f"class {label} has {len(candidates)} examples, fewer than {shots}"
                )
            selected.extend(rng.sample(candidates, shots))
        return selected

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        with Image.open(item.path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, item.label, str(item.path)


class ImageNetDataset(Dataset):
    """ImageNet train/validation reader for the optional large benchmark.

    Unlike the other CoOp datasets, ImageNet has no JSON split: the official
    train and validation directories are the protocol.  ``shots`` samples a
    deterministic 16-shot subset from the training directory.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        transform: Callable | None = None,
        shots: int | None = None,
        seed: int = 1,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        classnames_file = self.root / "classnames.txt"
        if not classnames_file.is_file():
            raise FileNotFoundError(
                f"ImageNet classnames.txt is required at {classnames_file}"
            )
        classnames = {}
        for line in classnames_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                folder, classname = line.split(" ", 1)
                classnames[folder] = classname
        image_root = self.root / "images" / split
        if not image_root.is_dir():
            raise FileNotFoundError(f"ImageNet split directory not found: {image_root}")
        folders = sorted(path.name for path in image_root.iterdir() if path.is_dir())
        missing = [folder for folder in folders if folder not in classnames]
        if missing:
            raise ValueError(f"classnames.txt is missing {len(missing)} synsets")
        label_by_folder = {folder: index for index, folder in enumerate(folders)}
        items: list[SplitItem] = []
        for folder in folders:
            for path in sorted(image_root.joinpath(folder).iterdir()):
                if path.is_file():
                    items.append(SplitItem(path, label_by_folder[folder], classnames[folder]))
        if shots is not None:
            items = CoOpSplitDataset._fewshot(items, shots, seed)
        self.items = items
        self.classnames = [classnames[folder] for folder in folders]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        with Image.open(item.path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, item.label, str(item.path)
