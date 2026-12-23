# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The evaluation dataset loader (ADR 0031, proposed).

The label table is checked against timm's and torchvision's ImageNet lists
where those are installed (the suite lock); the download, the hash check and
the unpacking are checked offline on small archives built here; the real
Imagenette archive is checked when the suite cache holds it.
"""

from __future__ import annotations

import io
import tarfile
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
