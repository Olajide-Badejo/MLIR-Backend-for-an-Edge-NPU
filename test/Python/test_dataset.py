# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The evaluation dataset loaders (ADR 0031, ADR 0051).

The label table is checked against timm's and torchvision's ImageNet lists
where those are installed (the suite lock); the download, the hash check and
the unpacking are checked offline on small archives built here; the real
Imagenette archive is checked when the suite cache holds it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import tarfile
from collections import Counter
from importlib import resources
from pathlib import Path

import pytest
from npu_suite import dataset, manifest


def test_the_labels_follow_the_sorted_wnid_order() -> None:
    """ImageNet-1K's index order is the sorted wnid order, so the ten
    indices must rise with the wnids."""
    indices = [
        dataset.IMAGENETTE_CLASSES[w][0] for w in sorted(dataset.IMAGENETTE_CLASSES)
    ]
    assert indices == sorted(indices)
    assert len(set(indices)) == 10


def test_the_labels_match_timm_s_synset_list() -> None:
    pytest.importorskip("timm", reason="timm (requirements-suite.txt) is not installed")
    synsets = (
        resources.files("timm.data._info").joinpath("imagenet_synsets.txt").read_text()
    ).split()
    assert len(synsets) == 1000
    for wnid, (index, _) in dataset.IMAGENETTE_CLASSES.items():
        assert synsets.index(wnid) == index, wnid


def test_the_labels_match_torchvision_s_names() -> None:
    models = pytest.importorskip(
        "torchvision.models",
        reason="torchvision (requirements-suite.txt) is not installed",
    )
    categories = models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    for wnid, (index, name) in dataset.IMAGENETTE_CLASSES.items():
        assert categories[index] == name, wnid


def _archive(path: Path, members: dict[str, bytes]) -> str:
    with tarfile.open(path, "w:gz") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return manifest.sha256_file(path)


def _fake_imagenette(tmp_path: Path) -> tuple[Path, str]:
    source = tmp_path / "source" / "fake.tgz"
    source.parent.mkdir()
    members = {
        f"fake/val/{wnid}/{n}.JPEG": b"not an image"
        for wnid in dataset.IMAGENETTE_CLASSES
        for n in ("b", "a")
    }
    return source, _archive(source, members)


def test_a_verified_archive_unpacks_with_its_labels(tmp_path: Path) -> None:
    source, digest = _fake_imagenette(tmp_path)
    backend = dataset.Imagenette(name="fake", url=source.as_uri(), sha256=digest)
    samples = backend.samples(tmp_path / "cache")
    assert len(samples) == 20
    assert [s.path.name for s in samples[:2]] == ["a.JPEG", "b.JPEG"]
    assert {s.label for s in samples} == {
        i for i, _ in dataset.IMAGENETTE_CLASSES.values()
    }
    assert (tmp_path / "cache" / "downloads" / "fake" / "fake.tgz").is_file()


def test_an_archive_with_the_wrong_hash_is_not_opened(tmp_path: Path) -> None:
    source, _ = _fake_imagenette(tmp_path)
    backend = dataset.Imagenette(name="fake", url=source.as_uri(), sha256="0" * 64)
    with pytest.raises(ValueError, match="not opened"):
        backend.fetch(tmp_path / "cache")
    downloads = tmp_path / "cache" / "downloads" / "fake"
    assert [p.name for p in downloads.iterdir()] == ["fake.tgz.rejected"]
    assert not (tmp_path / "cache" / "datasets").exists()


def test_an_archive_that_escapes_its_directory_is_refused(tmp_path: Path) -> None:
    """The `data` extraction filter refuses a member outside the target."""
    source = tmp_path / "source" / "evil.tgz"
    source.parent.mkdir()
    digest = _archive(source, {"../escaped.txt": b"x"})
    backend = dataset.Imagenette(name="evil", url=source.as_uri(), sha256=digest)
    with pytest.raises(tarfile.FilterError):
        backend.fetch(tmp_path / "cache")
    assert not (tmp_path / "cache" / "escaped.txt").exists()


@pytest.mark.suite
def test_the_real_imagenette_validation_split() -> None:
    backend = dataset.Imagenette()
    cache = manifest.cache_root()
    if (
        not (cache / "datasets" / backend.name / "val").is_dir()
        and not (cache / "downloads" / backend.name / "imagenette2-320.tgz").is_file()
    ):
        pytest.skip(f"Imagenette is not in the suite cache {cache}")
    pytest.importorskip(
        "PIL", reason="Pillow (requirements-suite.txt) is not installed"
    )
    samples = backend.samples(cache)
    assert len(samples) == 3925
    tensor = dataset.preprocess(samples[0].path, dataset.PREPROCESSING["resnet18"])
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype.name == "float32"


# =============================================================================
# P7: the ImageNet-1K wnid list, ImageNetV2, and the listed selections.
# =============================================================================


def test_the_wnid_list_is_timm_s() -> None:
    pytest.importorskip("timm", reason="timm (requirements-suite.txt) is not installed")
    synsets = (
        resources.files("timm.data._info").joinpath("imagenet_synsets.txt").read_text()
    ).split()
    assert dataset.imagenet_wnids() == synsets


def test_the_imagenette_labels_are_their_wnid_positions() -> None:
    wnids = dataset.imagenet_wnids()
    for wnid, (index, _) in dataset.IMAGENETTE_CLASSES.items():
        assert wnids[index] == wnid


def _tar(path: Path, members: dict[str, bytes]) -> tuple[int, str]:
    """An uncompressed tar, as the real ImageNetV2 archive is."""
    with tarfile.open(path, "w") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return path.stat().st_size, manifest.sha256_file(path)


def _fake_v2(tmp_path: Path) -> tuple[dataset.ImageNetV2, dict[str, bytes]]:
    source = tmp_path / "source" / "v2.tar.gz"
    source.parent.mkdir()
    images = {
        f"{label}/{n}.jpeg": f"{label}{n}".encode() for label in (0, 7) for n in "ab"
    }
    size, digest = _tar(source, {f"v2-format-val/{k}": v for k, v in images.items()})
    listing = tmp_path / "v2.tsv"
    rows = [
        dataset.ListedFile(
            k, hashlib.sha256(v).hexdigest(), dataset.imagenetv2_label(k)
        )
        for k, v in sorted(images.items())
    ]
    dataset.write_listing(listing, rows, ["a test listing"])
    backend = dataset.ImageNetV2(
        url=source.as_uri(),
        size=size,
        sha256=digest,
        folder="v2-format-val",
        listing=listing,
    )
    return backend, images


def test_imagenetv2_unpacks_and_matches_its_listing(tmp_path: Path) -> None:
    backend, _ = _fake_v2(tmp_path)
    samples = backend.samples(tmp_path / "cache")
    assert [(s.path.name, s.label) for s in samples] == [
        ("a.jpeg", 0), ("b.jpeg", 0), ("a.jpeg", 7), ("b.jpeg", 7)
    ]  # fmt: skip
    assert samples[2].wnid == dataset.imagenet_wnids()[7]


def test_imagenetv2_refuses_a_changed_file(tmp_path: Path) -> None:
    backend, _ = _fake_v2(tmp_path)
    tree = backend.fetch(tmp_path / "cache")
    (tree / "7" / "a.jpeg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="listed sha256"):
        backend.samples(tmp_path / "cache")


def test_imagenetv2_refuses_an_unlisted_file(tmp_path: Path) -> None:
    backend, _ = _fake_v2(tmp_path)
    tree = backend.fetch(tmp_path / "cache")
    (tree / "7" / "c.jpeg").write_bytes(b"extra")
    with pytest.raises(ValueError, match="unlisted"):
        backend.samples(tmp_path / "cache")


def test_imagenetv2_refuses_a_missing_file(tmp_path: Path) -> None:
    backend, _ = _fake_v2(tmp_path)
    tree = backend.fetch(tmp_path / "cache")
    (tree / "0" / "b.jpeg").unlink()
    with pytest.raises(ValueError, match="missing"):
        backend.samples(tmp_path / "cache")


def test_an_archive_of_the_wrong_size_is_not_opened(tmp_path: Path) -> None:
    backend, _ = _fake_v2(tmp_path)
    wrong = dataclasses.replace(backend, size=backend.size + 1)
    with pytest.raises(ValueError, match="bytes and .* are pinned"):
        wrong.fetch(tmp_path / "cache")
    assert not (tmp_path / "cache" / "datasets").exists()


def test_a_label_must_be_a_class_folder() -> None:
    assert dataset.imagenetv2_label("999/x.jpeg") == 999
    for bad in ("1000/x.jpeg", "n01440764/x.jpeg", "x.jpeg"):
        with pytest.raises(ValueError):
            dataset.imagenetv2_label(bad)


def test_a_listed_selection_refuses_a_changed_file(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "train" / "n01440764").mkdir(parents=True)
    image = root / "train" / "n01440764" / "x.JPEG"
    image.write_bytes(b"one")
    listing = tmp_path / "sel.tsv"
    dataset.write_listing(
        listing,
        [dataset.ListedFile("train/n01440764/x.JPEG", manifest.sha256_file(image), 0)],
        ["test"],
    )
    selection = dataset.ListedImages("sel", listing, lambda cache: root, "l", "s")
    assert [s.label for s in selection.samples(tmp_path)] == [0]
    image.write_bytes(b"two")
    with pytest.raises(ValueError, match="listed sha256"):
        selection.samples(tmp_path)


def test_the_selection_is_seeded(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    for wnid in dataset.IMAGENETTE_CLASSES:
        folder = root / "train" / wnid
        folder.mkdir(parents=True)
        for n in range(6):
            (folder / f"{n}.JPEG").write_bytes(f"{wnid}{n}".encode())
    first = dataset.select_imagenette(root, "train", 3, seed=5)
    assert first == dataset.select_imagenette(root, "train", 3, seed=5)
    assert first != dataset.select_imagenette(root, "train", 3, seed=6)
    assert len(first) == 30


def test_the_committed_listings() -> None:
    """Law 4: calibration reads only Imagenette train images, the selection
    split only Imagenette validation images, the two share none, and the
    evaluation listing is ImageNetV2's 10,000 files, ten per class."""
    v2 = dataset.read_listing(dataset.ImageNetV2().listing)
    assert len(v2) == 10_000
    assert Counter(r.label for r in v2) == {label: 10 for label in range(1000)}
    assert all(r.label == dataset.imagenetv2_label(r.path) for r in v2)
    calibration = dataset.read_listing(dataset.CALIBRATION.listing)
    selection = dataset.read_listing(dataset.SELECTION.listing)
    assert len(calibration) == 300 and len(selection) == 500
    assert all(r.path.startswith("train/") for r in calibration)
    assert all(r.path.startswith("val/") for r in selection)
    indices = {i for i, _ in dataset.IMAGENETTE_CLASSES.values()}
    assert Counter(r.label for r in calibration) == {i: 30 for i in indices}
    assert Counter(r.label for r in selection) == {i: 50 for i in indices}
    hashes = [r.sha256 for r in v2 + calibration + selection]
    assert len(set(hashes)) == len(hashes)


@pytest.mark.suite
def test_the_real_listings_match_their_trees() -> None:
    cache = manifest.cache_root()
    if not (cache / "datasets" / dataset.ImageNetV2().name).is_dir():
        pytest.skip(f"ImageNetV2 is not unpacked in the suite cache {cache}")
    assert len(dataset.ImageNetV2().samples(cache)) == 10_000
    assert len(dataset.CALIBRATION.samples(cache)) == 300
    assert len(dataset.SELECTION.samples(cache)) == 500
