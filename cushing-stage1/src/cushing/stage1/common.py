from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[3]
RESOURCES = Path(__file__).with_name("resources")


def resource_path(relative: str) -> Path:
    local = ROOT / relative
    return local if local.is_file() else RESOURCES / relative


def config():
    return yaml.safe_load(resource_path("configs/stage1.yaml").read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def session():
    client = requests.Session()
    client.headers['User-Agent'] = 'CushingStage1Research/0.1 (public geospatial research)'
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=['GET', 'POST'], respect_retry_after_header=True)
    client.mount('https://', HTTPAdapter(max_retries=retry))
    return client


def fetch_json(url, **kwargs):
    with session() as client:
        response = client.get(url, timeout=120, **kwargs)
        response.raise_for_status()
        return response.json()
