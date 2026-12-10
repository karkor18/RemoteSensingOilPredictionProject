"""Resumable public Azure COG downloads with fresh signing between bounded ranges."""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import planetary_computer
import requests

from .common import save_json, session, sha256

CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_WORKERS = 4


def validate_range(status, content_range, start, end, total, payload_size):
    expected=f'bytes {start}-{end}/{total}'
    if status!=206 or content_range!=expected or payload_size!=end-start+1:
        raise ValueError(f'Invalid range response: status={status}, range={content_range}, bytes={payload_size}; expected {expected}')


def download_asset(href, target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    metadata_path=target.with_suffix('.download.json')
    part=target.with_suffix('.download.part')
    state=json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if target.exists() and state and not state.get('complete') and not part.exists():
        # Recover a shutdown between atomic file promotion and journal promotion.
        if state['source_href']==href and state['committed_bytes']==state['total_bytes']==target.stat().st_size:
            state.update(complete=True,sha256=sha256(target));save_json(metadata_path,state)
    if target.exists() and state and state.get('complete') and state['source_href']==href:
        if target.stat().st_size==state['total_bytes'] and sha256(target)==state['sha256']:
            return target
        raise RuntimeError('Completed source cache failed validation; preserve it for inspection')
    with session() as client:
        head=client.head(planetary_computer.sign(href),timeout=(15,45))
        head.raise_for_status()
        total=int(head.headers['Content-Length']);etag=head.headers['ETag']
        if state and (state['source_href']!=href or state['etag']!=etag or state['total_bytes']!=total):
            raise RuntimeError('Remote source changed; refusing to combine different asset revisions')
        if state is None:
            state={'source_href':href,'etag':etag,'total_bytes':total,'committed_bytes':0,'complete':False}
            save_json(metadata_path,state)
        committed=state['committed_bytes']
        if committed and (not part.exists() or part.stat().st_size<committed):
            raise RuntimeError('Download checkpoint exceeds bytes on disk')
        def read_range(bounds):
            start,end=bounds
            for attempt in range(4):
                try:
                    # Independent bounded connections; no shared mutable Session.
                    response=requests.get(planetary_computer.sign(href),
                        headers={'Range':f'bytes={start}-{end}','If-Match':etag},timeout=(15,45))
                    response.raise_for_status()
                    validate_range(response.status_code,response.headers.get('Content-Range'),
                                   start,end,total,len(response.content))
                    return end,response.content
                except (requests.RequestException,ValueError) as exc:
                    if attempt==3:
                        raise RuntimeError(f'Range download failed at byte {start}; cache remains resumable ({type(exc).__name__})') from None
                    time.sleep(2**attempt)
        with part.open('r+b' if part.exists() else 'w+b') as output, ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            output.truncate(committed);output.seek(committed)
            while committed<total:
                ranges=[(start,min(total-1,start+CHUNK_BYTES-1))
                        for start in range(committed,min(total,committed+DOWNLOAD_WORKERS*CHUNK_BYTES),CHUNK_BYTES)]
                # map preserves order, so checkpoints always describe a contiguous prefix.
                for end,payload in pool.map(read_range,ranges):
                    output.write(payload);output.flush();os.fsync(output.fileno())
                    committed=end+1;state['committed_bytes']=committed
                    save_json(metadata_path,state)
                    if committed//(128*1024*1024)!=(committed-len(payload))//(128*1024*1024) or committed==total:
                        print(f'{target.name}: {committed/1e6:.0f}/{total/1e6:.0f} MB cached',flush=True)
        part.replace(target)
        state.update(complete=True,sha256=sha256(target));save_json(metadata_path,state)
    return target
