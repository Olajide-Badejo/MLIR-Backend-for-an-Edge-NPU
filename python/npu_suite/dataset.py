# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The evaluation dataset: an interface, an Imagenette backend, the labels.

ADR 0031 (proposed) records the choice the owner has to make: Imagenette,
which anyone can download, or a subset of the ImageNet validation set the
owner provides. This module is the interface both would sit behind, and the
Imagenette backend.

**Nothing here is committed but code.** The archive is downloaded at run
time into its own directory of the suite cache, its sha256 is checked
against `IMAGENETTE.sha256` before it is opened, and it is extracted with
the `data` filter, which refuses absolute paths, links out of the target
and device files. Images are never committed.

**The labels are ImageNet-1K class indices**, so a classifier's 1000-way
output is scored directly: Imagenette's ten folders are WordNet ids
(`wnid`), and `IMAGENETTE_CLASSES` maps each to its index in the standard
ImageNet-1K order (the sorted list of the 1000 wnids). The table was checked
against two sources, and the check is a test (`test_dataset.py`): timm's
`imagenet_synsets.txt` (wnid to index) and torchvision's category names
(index to name). Written from memory, it had the parachute as `n03888605`,
which is "parallel bars"; the archive's folder is `n03888257`.

Decoding needs Pillow, which `requirements-suite.txt` carries.
"""

from __future__ import annotations

import tarfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np

from .manifest import sha256_file

USER_AGENT = "npu-mlir-fetch-suite"


@dataclass(frozen=True)
class Sample:
    path: Path
    #: The ImageNet-1K class index.
    label: int
    wnid: str


@dataclass(frozen=True)
class Preprocessing:
    """A model's evaluation transform: resize, center crop, normalise."""

    resize: int
    crop: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str
    source: str


class EvaluationDataset(Protocol):
    """What the accuracy evaluation needs from a dataset."""

    # Read only, so a frozen dataclass satisfies the protocol.
    @property
    def name(self) -> str: ...

    @property
    def licence(self) -> str: ...

    @property
    def licence_source(self) -> str: ...

    def fetch(self, cache: Path) -> Path:
        """Download (if needed), verify by hash and unpack; the data root."""
        ...

    def samples(self, cache: Path) -> list[Sample]:
        """Every evaluation image with its ImageNet-1K label, in a fixed order."""
        ...


#: Imagenette's ten classes: wnid, ImageNet-1K index, the ImageNet name.
IMAGENETTE_CLASSES: Final[dict[str, tuple[int, str]]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

#: Each trained model's evaluation transform, as its library defines it.
PREPROCESSING: Final[dict[str, Preprocessing]] = {
    "resnet18": Preprocessing(
        256,
        224,
        _IMAGENET_MEAN,
        _IMAGENET_STD,
        "bilinear",
        "torchvision ResNet18_Weights.IMAGENET1K_V1.transforms()",
    ),
    "mobilenet_v2": Preprocessing(
        232,
        224,
        _IMAGENET_MEAN,
        _IMAGENET_STD,
        "bilinear",
        "torchvision MobileNet_V2_Weights.IMAGENET1K_V2.transforms()",
    ),
    "mobilenet_v3_small": Preprocessing(
        256,
        224,
        _IMAGENET_MEAN,
        _IMAGENET_STD,
        "bilinear",
        "torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()",
    ),
    "efficientnet_b0": Preprocessing(
        256,
        224,
        _IMAGENET_MEAN,
        _IMAGENET_STD,
        "bicubic",
        "torchvision EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()",
    ),
    # timm's pretrained_cfg: crop_pct 0.9, so the resize is floor(224 / 0.9).
    "vit_tiny_patch16_224": Preprocessing(
        248,
        224,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        "bicubic",
        "timm vit_tiny_patch16_224.augreg_in21k_ft_in1k pretrained_cfg",
    ),
}


def preprocess(path: Path, transform: Preprocessing) -> np.ndarray:
    """One image as a float32 `(1, 3, crop, crop)` tensor, as the model expects.

    The same steps as torchvision's `ImageClassification` on a PIL image:
    resize the shorter side, center crop (offsets rounded half to even, as
    there), scale to [0, 1], normalise per channel.
    """
    from PIL import Image

    resample = {
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    scale = transform.resize / min(width, height)
    size = (
        (transform.resize, int(height * scale))
        if width <= height
        else (int(width * scale), transform.resize)
    )
    image = image.resize(size, resample[transform.interpolation])
    left = int(round((size[0] - transform.crop) / 2.0))
    top = int(round((size[1] - transform.crop) / 2.0))
    image = image.crop((left, top, left + transform.crop, top + transform.crop))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array(transform.mean, np.float32)) / np.array(
        transform.std, np.float32
    )
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def _download(url: str, sha256: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit("/", 1)[-1]
    if not target.is_file():
        partial = target.with_name(target.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response:
            with partial.open("wb") as stream:
                while block := response.read(1 << 20):
                    stream.write(block)
        partial.replace(target)
    actual = sha256_file(target)
    if actual != sha256:
        rejected = target.with_name(target.name + ".rejected")
        target.replace(rejected)
        raise ValueError(
            f"{url} has sha256 {actual} and {sha256} is pinned; the file was "
            f"moved to {rejected} and not opened"
        )
    return target


@dataclass(frozen=True)
class Imagenette:
    """fast.ai's Imagenette, the 320 pixel version, validation split.

    320 rather than 160 pixels on the shorter side: every model's transform
    resizes to between 232 and 256, and a 160 pixel image would be scaled up
    first, which is not the input the reported accuracies were measured on.
    """

    name: str = "imagenette2-320"
    url: str = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
    #: Pinned from the first download (2026-12-23, 341,663,724 bytes, the
    #: server's Content-Length). No second source publishes a hash of this
    #: archive, so the pin is trust on first use; ADR 0031 records it.
    sha256: str = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
    split: str = "val"
    licence: str = (
        "Imagenette: Apache-2.0 (fastai/imagenette). Its images are a subset "
        "of ImageNet, whose terms of access allow non-commercial research and "
        "educational use only (https://image-net.org/download.php)."
    )
    licence_source: str = "https://github.com/fastai/imagenette/blob/master/LICENSE"

    def fetch(self, cache: Path) -> Path:
        root = cache / "datasets" / self.name
        if (root / self.split).is_dir():
            return root
        archive = _download(self.url, self.sha256, cache / "downloads" / self.name)
        target = cache / "datasets"
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(target, filter="data")
        if not (root / self.split).is_dir():
            raise ValueError(f"{archive} did not unpack to {root / self.split}")
        return root

    def samples(self, cache: Path) -> list[Sample]:
        split = self.fetch(cache) / self.split
        folders = sorted(path.name for path in split.iterdir() if path.is_dir())
        if folders != sorted(IMAGENETTE_CLASSES):
            raise ValueError(
                f"{split} has the class folders {folders}, not Imagenette's ten"
            )
        found = []
        for wnid in folders:
            label = IMAGENETTE_CLASSES[wnid][0]
            for path in sorted((split / wnid).glob("*.JPEG")):
                found.append(Sample(path, label, wnid))
        return found


DATASETS: Final[dict[str, EvaluationDataset]] = {"imagenette": Imagenette()}


def top1(logits: Sequence[np.ndarray], labels: Sequence[int]) -> float:
    """The fraction of samples whose largest logit is at their label."""
    hits = sum(
        int(np.argmax(row) == label) for row, label in zip(logits, labels, strict=True)
    )
    return hits / len(labels)
