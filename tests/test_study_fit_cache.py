"""Tests for the on-disk fit cache that lets selection resume inside a setting."""

import numpy as np

from pipeline.study_fit_cache import PersistentFitCache

KEY = (0, 1, ("aaaa", "bbbb"))
OTHER_KEY = (1, 3, ("cccc",))


def _cache(path, fingerprint="f1") -> PersistentFitCache:
    return PersistentFitCache(path, fingerprint)


def test_fits_survive_a_restart(tmp_path):
    first = _cache(tmp_path / "cache")
    first[KEY] = np.array([0, 1, 1], dtype=np.int16)
    first[OTHER_KEY] = None  # a failed fit is remembered too

    second = _cache(tmp_path / "cache")

    assert np.array_equal(second[KEY], [0, 1, 1])
    assert second[KEY].dtype == np.int16
    assert OTHER_KEY in second
    assert second[OTHER_KEY] is None


def test_a_different_fingerprint_discards_the_saved_fits(tmp_path):
    _cache(tmp_path / "cache", "f1")[KEY] = np.array([0, 1], dtype=np.int16)

    assert KEY not in _cache(tmp_path / "cache", "f2")
    # the stale files are gone, so the old fingerprint does not bring them back
    assert KEY not in _cache(tmp_path / "cache", "f1")


def test_an_unreadable_file_is_skipped(tmp_path):
    cache = _cache(tmp_path / "cache")
    cache[KEY] = np.array([0, 1], dtype=np.int16)
    cache[OTHER_KEY] = np.array([1, 0], dtype=np.int16)
    victim = sorted((tmp_path / "cache").glob("*.npz"))[0]
    victim.write_bytes(b"killed while writing")

    reloaded = _cache(tmp_path / "cache")

    assert len(reloaded) == 1


def test_discard_saved_clears_the_disk_but_keeps_memory(tmp_path):
    cache = _cache(tmp_path / "cache")
    cache[KEY] = np.array([0, 1], dtype=np.int16)

    cache.discard_saved()

    assert KEY in cache
    assert KEY not in _cache(tmp_path / "cache")


def test_remove_deletes_the_directory(tmp_path):
    cache = _cache(tmp_path / "cache")
    cache[KEY] = np.array([0, 1], dtype=np.int16)

    cache.remove()

    assert not (tmp_path / "cache").exists()
