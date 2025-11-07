from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import yaml

_cache: Dict[str, Dict[str, Any]] = {}

def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def _get_cached(path: str | Path) -> Dict[str, Any]:
    abspath = str(Path(path).resolve())
    if abspath not in _cache:
        _cache[abspath] = load_yaml(path)
    return _cache[abspath]

def get_prompt(path: str, section: str, key: str) -> str:
    """
    Eski stil: get_prompt(yaml, 'extractive_no_wrap', 'system')
    Yeni stil (root): get_prompt(yaml, '__root__', 'prompt')
    """
    data = _get_cached(path)

    # Yeni tek-prompt desteği
    if section == "__root__":
        try:
            out = data[key]
        except Exception:
            raise KeyError(f"Root prompt yok: key='{key}' in {path}")
        if not isinstance(out, str) or not out.strip():
            raise ValueError(f"Root prompt boş: key='{key}' in {path}")
        return out

    # Eski bölümlü kullanım
    try:
        out = data[section][key]
    except Exception:
        raise KeyError(f"Prompt bulunamadı: {section}.{key} in {path}")
    if not isinstance(out, str) or not out.strip():
        raise ValueError(f"Prompt boş: {section}.{key}")
    return out

def has_section(path: str, section: str) -> bool:
    data = _get_cached(path)
    return section in data

def has_root_prompt(path: str) -> bool:
    data = _get_cached(path)
    return isinstance(data.get("prompt"), str) and bool(data.get("prompt").strip())
