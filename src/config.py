"""Load ``config.yaml`` into a lightweight, attribute-accessible object.

Everything tunable in the pipeline lives in ``config.yaml`` (paths, seed, splits,
feature bins, model hyper-parameters, scenario size). Code reads from the object
returned by :func:`load_config` so there are no magic numbers scattered around.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import yaml

# Project root = one level above this file's ``src/`` directory.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _to_namespace(obj: Any) -> Any:
    """Recursively convert nested dicts to ``SimpleNamespace`` for dot access."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


class Config(SimpleNamespace):
    """Attribute-accessible config with a couple of convenience helpers."""

    # Raw parsed dict is kept so we can re-serialise (e.g. into metrics.json).
    _raw: dict

    def as_dict(self) -> dict:
        return self._raw

    def path(self, *parts: str) -> str:
        """Absolute path rooted at the project directory."""
        return os.path.join(ROOT, *parts)

    @property
    def raw_dir(self) -> str:
        return self.path(self.data.raw_dir)

    @property
    def processed_dir(self) -> str:
        return self.path(self.data.processed_dir)

    @property
    def figures_dir(self) -> str:
        return self.path(getattr(self.data, "figures_dir", "figures"))

    @property
    def models_dir(self) -> str:
        return self.path(getattr(self.data, "models_dir", "models"))


def load_config(path: str | None = None) -> Config:
    """Read ``config.yaml`` (default: project root) into a :class:`Config`."""
    if path is None:
        path = os.path.join(ROOT, "config.yaml")
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)

    ns = _to_namespace(raw)
    cfg = Config(**vars(ns))
    cfg._raw = raw

    # Make sure output directories exist so downstream stages can just write.
    for d in (cfg.processed_dir, cfg.figures_dir, cfg.models_dir, cfg.raw_dir):
        os.makedirs(d, exist_ok=True)
    return cfg


if __name__ == "__main__":  # pragma: no cover - manual sanity check
    c = load_config()
    print("seed:", c.seed)
    print("n_loans:", c.data.n_loans)
    print("raw_dir:", c.raw_dir)
    print("holdout_vintages:", c.split.holdout_vintages)
