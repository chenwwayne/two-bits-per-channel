from pathlib import Path

from PIL import Image

from npu_clip.data import ImageNetDataset


def test_imagenet_reader_uses_synset_order_and_fewshot(tmp_path: Path) -> None:
    root = tmp_path / "imagenet"
    (root / "images" / "train" / "n000").mkdir(parents=True)
    (root / "images" / "train" / "n001").mkdir(parents=True)
    for folder in ("n000", "n001"):
        for index in range(2):
            Image.new("RGB", (8, 8), color=(index, 0, 0)).save(
                root / "images" / "train" / folder / f"{index}.jpg"
            )
    (root / "classnames.txt").write_text(
        "n001 class one\nn000 class zero\n", encoding="utf-8"
    )
    dataset = ImageNetDataset(root, "train", shots=1, seed=7)
    assert len(dataset) == 2
    assert dataset.classnames == ["class zero", "class one"]
