# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The evaluation datasets: an interface, its backends, the labels.

ADR 0031 records the owner's choice: accuracy is evaluated on ImageNetV2
matched frequency, and INT8 calibration reads Imagenette's train split,
never an evaluation image. This module holds the interface and three
backends:

- `Imagenette`, the validation split, P3's smoke check;
- `ImageNetV2`, the evaluation set (P7, ADR 0051), pinned by size, sha256
  and a committed listing of its 10,000 files;
- `ListedImages`, a fixed selection of an unpacked tree named by a
  committed listing: the calibration and selection splits drawn from
  Imagenette (`CALIBRATION`, `SELECTION`). The optional local ImageNet
  validation backend of spec Section 19 would be one more of these, a
  local folder and its listing; it is not built.

A **listing** is a TSV file under `models/datasets/`: comment lines
starting with `#`, then one row per image, `relative path<TAB>sha256<TAB>
ImageNet-1K index`. A backend that reads a listed tree refuses it unless
every listed file is there with its hash (and, for ImageNetV2, nothing
else is).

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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np

from .manifest import sha256_file

USER_AGENT = "npu-mlir-fetch-suite"

#: Where the committed listings live.
LISTINGS: Final[Path] = Path(__file__).resolve().parents[2] / "models" / "datasets"


def imagenet_wnids() -> list[str]:
    """The 1000 ImageNet-1K wnids in class index order (`imagenet1k_wnids.txt`)."""
    text = (LISTINGS / "imagenet1k_wnids.txt").read_text(encoding="utf-8")
    wnids = [line for line in text.splitlines() if line and not line.startswith("#")]
    if len(wnids) != 1000 or wnids != sorted(wnids):
        raise ValueError("imagenet1k_wnids.txt is not the 1000 sorted wnids")
    return wnids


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


def _download(url: str, sha256: str, directory: Path, size: int | None = None) -> Path:
    """The file at `url` in `directory`, verified by `size` (when given) and
    `sha256` before anything opens it; a file that fails either is moved
    aside as `.rejected`."""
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
    if size is not None and target.stat().st_size != size:
        actual_size = target.stat().st_size
        rejected = target.with_name(target.name + ".rejected")
        target.replace(rejected)
        raise ValueError(
            f"{url} is {actual_size} bytes and {size} are pinned; the file was "
            f"moved to {rejected} and not opened"
        )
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


# =============================================================================
# Listings.
# =============================================================================


@dataclass(frozen=True)
class ListedFile:
    path: str
    """Relative to the tree's root, with forward slashes."""
    sha256: str
    label: int


def read_listing(path: Path) -> list[ListedFile]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 3 or len(fields[1]) != 64:
            raise ValueError(f"{path.name} line {number} is not path, sha256, label")
        rows.append(ListedFile(fields[0], fields[1], int(fields[2])))
    return rows


def write_listing(
    path: Path, rows: Sequence[ListedFile], header: Sequence[str]
) -> None:
    # The listing's own header, not this file's: REUSE-IgnoreStart
    lines = [
        "# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>",
        "#",
        "# SPDX-License-Identifier: MIT",
        "#",
        # REUSE-IgnoreEnd
        *(f"# {h}" if h else "#" for h in header),
        "#",
        "# path\tsha256\tImageNet-1K index",
        *(f"{r.path}\t{r.sha256}\t{r.label}" for r in rows),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def listing_sha256(path: Path) -> str:
    return sha256_file(path)


def verify_tree(root: Path, rows: Sequence[ListedFile], *, exhaustive: bool) -> None:
    """Refuse `root` unless every listed file is there with its hash, and,
    when `exhaustive`, no other file is."""
    for row in rows:
        file = root / row.path
        if not file.is_file():
            raise ValueError(f"{file} is listed and missing")
        if sha256_file(file) != row.sha256:
            raise ValueError(f"{file} does not have its listed sha256 {row.sha256}")
    if exhaustive:
        listed = {row.path for row in rows}
        extra = sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p.relative_to(root).as_posix() not in listed
        )
        if extra:
            raise ValueError(f"{root} holds {len(extra)} unlisted files: {extra[:3]}")


def _samples(root: Path, rows: Sequence[ListedFile]) -> list[Sample]:
    wnids = imagenet_wnids()
    return [Sample(root / r.path, r.label, wnids[r.label]) for r in rows]


@dataclass(frozen=True)
class ImageNetV2:
    """ImageNetV2, matched frequency (Recht et al. 2019): 10,000 images, ten
    per ImageNet-1K class, ADR 0051.

    The archive is pinned by its size and sha256, the same pin in the
    Hugging Face LFS etag and in TensorFlow Datasets' `checksums.tsv`
    (ADR 0031). Despite its `.tar.gz` name it is an uncompressed POSIX tar
    (measured 2026-12-24), so it is opened with `r:*`, which reads either.
    Its class folders are named by the ImageNet-1K class index, 0 to 999,
    in the sorted wnid order the suite's models output (ADR 0051 records
    the check). The unpacked tree must match the committed listing exactly.
    """

    name: str = "imagenetv2-matched-frequency"
    url: str = (
        "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
        "imagenetv2-matched-frequency.tar.gz"
    )
    size: int = 1_264_079_360
    sha256: str = "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"
    folder: str = "imagenetv2-matched-frequency-format-val"
    listing: Path = LISTINGS / "imagenetv2-matched-frequency.tsv"
    licence: str = (
        "ImageNetV2 code: MIT (modestyachts/ImageNetV2), which does not cover "
        "the images; they are Flickr photos under their own licences, fetched "
        "at run time and never redistributed."
    )
    licence_source: str = "https://github.com/modestyachts/ImageNetV2"

    def fetch(self, cache: Path) -> Path:
        root = cache / "datasets" / self.name
        if (root / self.folder).is_dir():
            return root / self.folder
        archive = _download(
            self.url, self.sha256, cache / "downloads" / self.name, self.size
        )
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:*") as bundle:
            bundle.extractall(root, filter="data")
        if not (root / self.folder).is_dir():
            raise ValueError(f"{archive} did not unpack to {root / self.folder}")
        return root / self.folder

    def samples(self, cache: Path) -> list[Sample]:
        tree = self.fetch(cache)
        rows = read_listing(self.listing)
        verify_tree(tree, rows, exhaustive=True)
        return _samples(tree, rows)


def imagenetv2_label(relative: str) -> int:
    """The class index of a file in the ImageNetV2 tree: its folder's name."""
    folder = relative.split("/", 1)[0]
    if not folder.isdigit() or not 0 <= int(folder) < 1000:
        raise ValueError(f"{relative} is not in a class folder 0 to 999")
    return int(folder)


@dataclass(frozen=True)
class ListedImages:
    """A fixed selection of an unpacked tree, named by a committed listing.

    `tree` fetches (and verifies) the tree the listing's paths are relative
    to. The selection is refused unless every listed file is in it with its
    hash; files not listed are ignored, since a selection is a subset.
    """

    name: str
    listing: Path
    tree: Callable[[Path], Path]
    licence: str
    licence_source: str

    def fetch(self, cache: Path) -> Path:
        return self.tree(cache)

    def samples(self, cache: Path) -> list[Sample]:
        root = self.fetch(cache)
        rows = read_listing(self.listing)
        verify_tree(root, rows, exhaustive=False)
        return _samples(root, rows)


def _imagenette_root(cache: Path) -> Path:
    return Imagenette().fetch(cache)


#: The calibration images: Imagenette train, 30 per class, seeded (ADR 0048).
CALIBRATION: Final[ListedImages] = ListedImages(
    "imagenette-calibration",
    LISTINGS / "imagenette-calibration.tsv",
    _imagenette_root,
    Imagenette().licence,
    Imagenette().licence_source,
)

#: The selection split: Imagenette validation, 50 per class, seeded, disjoint
#: from the calibration images; the only data that chooses a setting
#: (ADR 0052).
SELECTION: Final[ListedImages] = ListedImages(
    "imagenette-selection",
    LISTINGS / "imagenette-selection.tsv",
    _imagenette_root,
    Imagenette().licence,
    Imagenette().licence_source,
)


def select_imagenette(
    root: Path, split: str, per_class: int, seed: int
) -> list[ListedFile]:
    """`per_class` images of each Imagenette class from `split`, drawn by a
    seeded permutation of the class's sorted file names, listed in sorted
    order: the same seed always gives the same files."""
    rng = np.random.default_rng(seed)
    rows = []
    for wnid in sorted(IMAGENETTE_CLASSES):
        files = sorted(p.name for p in (root / split / wnid).glob("*.JPEG"))
        if len(files) < per_class:
            raise ValueError(f"{split}/{wnid} has {len(files)} images, not {per_class}")
        chosen = sorted(files[i] for i in rng.permutation(len(files))[:per_class])
        for name in chosen:
            relative = f"{split}/{wnid}/{name}"
            rows.append(
                ListedFile(
                    relative, sha256_file(root / relative), IMAGENETTE_CLASSES[wnid][0]
                )
            )
    return rows


DATASETS: Final[dict[str, EvaluationDataset]] = {
    "imagenette": Imagenette(),
    "imagenetv2": ImageNetV2(),
    "imagenette-calibration": CALIBRATION,
    "imagenette-selection": SELECTION,
}


def top1(logits: Sequence[np.ndarray], labels: Sequence[int]) -> float:
    """The fraction of samples whose largest logit is at their label."""
    hits = sum(
        int(np.argmax(row) == label) for row, label in zip(logits, labels, strict=True)
    )
    return hits / len(labels)
