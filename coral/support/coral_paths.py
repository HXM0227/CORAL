"""Coral paths."""
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

@lru_cache(maxsize=1)
def _sources():
    files = {}
    for group in ('coral', 'experiments', 'baselines', 'tests'):
        for p in (ROOT / group).rglob('*.py'):
            if p.name in files or not p.resolve().is_relative_to(ROOT):
                raise ValueError(f'Ambiguous or external source file: {p.name}')
            files[p.name] = p
    return files

def source_path(name):
    if name not in _sources():
        raise FileNotFoundError(f'Unknown CORAL source: {name}')
    return _sources()[name]
