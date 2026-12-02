from __future__ import annotations

import os
from pathlib import Path

from .format import PCAResult, SCData
from .thermo import load_thermo_data

_LOADER_BY_TYPE = {
    'thermo': load_thermo_data,
}

_SUFFIX_BY_TYPE = {
    'thermo': {'.raw', '.txt'},
}


def _is_supported(path: str, data_type: str) -> bool:
    return Path(path).suffix.lower() in _SUFFIX_BY_TYPE[data_type]


def _name_from_path(path: str) -> str:
    return Path(path).stem


def load_data(path: str, name: str | None = None, data_type: str = 'thermo') -> dict[str, SCData]:
    if data_type not in _LOADER_BY_TYPE:
        raise ValueError("data_type must be 'thermo'")

    loader = _LOADER_BY_TYPE[data_type]

    if os.path.isdir(path):
        paths = sorted(
            os.path.join(path, file_name)
            for file_name in os.listdir(path)
            if _is_supported(file_name, data_type)
        )
        if not paths:
            raise ValueError(f'No supported {data_type} files found in: {path}')
        return {_name_from_path(p): loader(_name_from_path(p), p) for p in paths}

    if os.path.isfile(path) and _is_supported(path, data_type):
        dataset_name = name or _name_from_path(path)
        return {dataset_name: loader(dataset_name, path)}

    raise ValueError('Please provide a valid path')


__all__ = ['SCData', 'PCAResult', 'load_data']
