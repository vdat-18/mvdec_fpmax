"""An on-disk fit cache, so forward selection resumes inside an interrupted setting.

One setting of the study can take hours, nearly all of it spent fitting candidate
column sets. The in-memory ``FitCache`` of a run is saved fit by fit, so a run killed
mid-setting repeats only the fit it was in: selection is deterministic, and the
saved fits answer every earlier question at once. The files of a setting are
discarded when its rows are saved (they are then redundant), so the directory stays
small.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

FitKey = tuple[int, int, tuple[str, ...]]
_FINGERPRINT_FILE = "fingerprint.txt"


def _encode(key: FitKey) -> str:
    seed, restarts, fingerprints = key
    return json.dumps([int(seed), int(restarts), list(fingerprints)])


def _decode(text: str) -> FitKey:
    seed, restarts, fingerprints = json.loads(text)
    return (seed, restarts, tuple(fingerprints))


class PersistentFitCache(dict):
    """A ``FitCache`` that also writes each new fit to ``directory``.

    ``fingerprint`` identifies what the fits depend on besides their key (the data
    and the fitting options); saved fits of another fingerprint are deleted, since
    they could answer a different question. Files that cannot be read (a run killed
    while writing) are skipped.
    """

    def __init__(self, directory: Path, fingerprint: str) -> None:
        super().__init__()
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        marker = self._directory / _FINGERPRINT_FILE
        if not marker.exists() or marker.read_text(encoding="utf-8") != fingerprint:
            self.discard_saved()
            marker.write_text(fingerprint, encoding="utf-8")
        for path in sorted(self._directory.glob("*.npz")):
            try:
                with np.load(path) as archive:
                    key = _decode(str(archive["key"]))
                    labels = archive["labels"] if bool(archive["valid"]) else None
            except (OSError, ValueError, KeyError, EOFError):
                continue
            super().__setitem__(key, labels)

    def __setitem__(self, key: FitKey, labels: np.ndarray | None) -> None:
        super().__setitem__(key, labels)
        encoded = _encode(key)
        name = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32]
        path = self._directory / f"{name}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                key=np.array(encoded),
                valid=np.array(labels is not None),
                labels=np.empty(0, np.int16) if labels is None else labels,
            )
        os.replace(temporary, path)

    def discard_saved(self) -> None:
        """Delete the saved fits; the in-memory ones stay."""

        for path in self._directory.glob("*.npz"):
            path.unlink()
        for path in self._directory.glob("*.tmp"):
            path.unlink()

    def remove(self) -> None:
        """Delete the whole directory (the run is complete)."""

        shutil.rmtree(self._directory, ignore_errors=True)
