"""Download the mouth-shape model's pinned inference files.

Default (Fast): Qwen-Image-2.1-Turbo's transformer as unsloth's GGUF (Q6_K for 12 GB cards, Q8_0 for 16 GB and up),
Qwen-Image-2.1's text encoder as unsloth's FP8 file, and Qwen-Image-2.1's VAE, processor and configs: about 17 GB.
--best: the whole Qwen-Image-2.1 (its 40-step transformer and full-precision text encoder): about 33 GB.

Plain HTTP with resume: each file downloads into a .part file, and a stalled or dropped connection continues from
where it stopped (huggingface_hub restarts a file from zero after an interruption, which never finishes on a slow,
stalling line). Big files are checked against the SHA-256 the Hub publishes. Safe to stop and run again.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers

ROOT=Path(__file__).resolve().parent
REPO='Qwen/Qwen-Image-2.1'
REVISION='d26bb61231c349cf6b7896fa83353113880e1ba3'
TARGET=ROOT/'models/Qwen-Image-2.1'
BASE_PATTERNS=['model_index.json','LICENSE','README.md','processor/*','scheduler/*','vae/*','transformer/config.json',
               'text_encoder/config.json','text_encoder/generation_config.json']
BEST_PATTERNS=BASE_PATTERNS+['transformer/*','text_encoder/*']
FP8_REPO='unsloth/Qwen-Image-2.1-FP8'
FP8_REVISION='bb21a8ba7f0371c19ad1f72c82a5e8fc10f39939'
FP8_TARGET=ROOT/'models/Qwen-Image-2.1-text_encoder-FP8'
FP8_FILE='Qwen-Image-2.1-text_encoder-FP8.safetensors'
TURBO_REPO='unsloth/Qwen-Image-2.1-Turbo-GGUF'
TURBO_REVISION='5d1f9f759ea877ae556cda88dbec958b62ad3809'
TURBO_TARGET=ROOT/'models/Qwen-Image-2.1-Turbo-GGUF'
TURBO_FILES={'Q6_K':'qwen-image-2.1-turbo-Q6_K.gguf','Q8_0':'qwen-image-2.1-turbo-Q8_0.gguf'}
# A finished copy to link or copy from instead of the internet: <downloads>\mouth-model\<folder>\<file>
LOCAL=Path(os.environ.get('MEYOUTALK_DOWNLOADS') or ROOT.parent/'downloads')/'mouth-model'
TRIES=200                                           # per file; each try resumes
CHUNK=1<<20

done_bytes=0
lock=threading.Lock()


def keep_awake():
    """Ask Windows not to sleep while this runs (released when it exits)."""
    if sys.platform=='win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000|0x00000001)


def card_gb():
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory/2**30 if torch.cuda.is_available() else 0
    except Exception:
        return 0


def turbo_variant(choice='auto'):
    """Q6_K fits 12 GB cards with room to spare; Q8_0 for 16 GB and up."""
    return choice if choice in TURBO_FILES else ('Q8_0' if card_gb()>=15 else 'Q6_K')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<24),b''):
            h.update(block)
    return h.hexdigest()


def fetch(item):
    global done_bytes
    repo,revision,target,name,size,digest=item
    final=target/name
    local=LOCAL/target.name/name
    if not (final.is_file() and final.stat().st_size==size) and local.is_file() and local.stat().st_size==size:
        final.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(local,final)                        # same drive: no extra space
        except OSError:shutil.copy2(local,final)
        print(f'  from {local}',flush=True)
    if final.is_file() and final.stat().st_size==size:
        with lock:
            done_bytes+=size
        return
    part=target/'.parts'/(name.replace('/','__')+'.part')
    part.parent.mkdir(parents=True,exist_ok=True)
    url=hf_hub_url(repo,name,revision=revision)
    counted=0
    for attempt in range(1,TRIES+1):
        have=part.stat().st_size if part.exists() else 0
        if have>size:
            part.unlink()
            have=0
        with lock:
            done_bytes+=have-counted
        counted=have
        if have<size:
            try:
                headers={**build_hf_headers(),'Range':f'bytes={have}-'}
                with httpx.Client(follow_redirects=True,timeout=httpx.Timeout(30,read=60)) as client:
                    with client.stream('GET',url,headers=headers) as r:
                        if r.status_code==200 and have:   # the server ignored the range: start again
                            part.unlink()
                            continue
                        r.raise_for_status()
                        with open(part,'ab') as f:
                            for block in r.iter_bytes(CHUNK):
                                f.write(block)
                                with lock:
                                    done_bytes+=len(block)
                                counted+=len(block)
            except (httpx.HTTPError,OSError) as e:
                print(f'  {name}: {type(e).__name__} at {counted/1e9:.2f} GB, resuming (try {attempt})',flush=True)
                time.sleep(min(5*attempt,60))
                continue
            if part.stat().st_size<size:
                continue
        if digest and sha256(part)!=digest:
            print(f'  {name}: checksum mismatch, downloading it again',flush=True)
            part.unlink()
            with lock:
                done_bytes-=counted
            counted=0
            continue
        final.parent.mkdir(parents=True,exist_ok=True)
        part.replace(final)
        print(f'  done: {name}',flush=True)
        return
    raise RuntimeError(f'{name} did not download after {TRIES} tries')


def listing(repo,revision,target,patterns):
    info=HfApi().model_info(repo,revision=revision,files_metadata=True)
    return [(repo,revision,target,s.rfilename,s.size,s.lfs.sha256 if s.lfs else None) for s in info.siblings
            if any(fnmatch.fnmatch(s.rfilename,p) for p in patterns)]


def report(total,stop):
    last=done_bytes
    while not stop.wait(30):
        now=done_bytes
        rate=(now-last)/30
        left=(total-now)/rate/3600 if rate>0 else float('inf')
        print(f'{now/1e9:.1f} of {total/1e9:.1f} GB, {rate/1e6:.1f} MB/s, about {left:.1f} h left',flush=True)
        last=now


def space_needed(items):
    """Bytes still to download: files not finished, minus what their .part files already hold, minus finished
    copies in the local downloads folder (linked, or copied from another drive)."""
    need=0
    for _,_,target,name,size,_ in items:
        final,local=target/name,LOCAL/target.name/name
        if (final.is_file() and final.stat().st_size==size) or (local.is_file() and local.stat().st_size==size):
            continue
        part=target/'.parts'/(name.replace('/','__')+'.part')
        need+=size-(part.stat().st_size if part.is_file() and part.stat().st_size<=size else 0)
    return need


def check_space(items):
    """Stops before downloading when the drive is too full (with 2 GB to spare)."""
    need=space_needed(items)
    ROOT.joinpath('models').mkdir(exist_ok=True)
    free=shutil.disk_usage(ROOT/'models').free
    if need and free<need+2e9:
        msg=(f'Not enough free disk space: the mouth-shape model needs about {need/1e9:.0f} GB more and '
             f'{free/1e9:.0f} GB is free on {ROOT.anchor or ROOT}. Free up about {(need+2e9-free)/1e9:.0f} GB and '
             'try again (what has downloaded so far is kept).')
        print(msg,flush=True)
        if not sys.stdout.isatty():
            print(json.dumps({'error':msg}),flush=True)  # Settings shows this
        sys.exit(1)


def tidy(target):
    if (target/'.parts').is_dir() and not any((target/'.parts').iterdir()):
        (target/'.parts').rmdir()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--best',action='store_true',help="the whole Qwen-Image-2.1 (40 steps; ~33 GB) instead of Fast")
    ap.add_argument('--turbo',default='auto',choices=['auto',*TURBO_FILES],help='which Turbo GGUF (auto: by card)')
    a=ap.parse_args()
    keep_awake()
    variant=turbo_variant(a.turbo)
    if a.best:
        print(f'Downloading {REPO} at {REVISION} (Best: the whole model)',flush=True)
        items=listing(REPO,REVISION,TARGET,BEST_PATTERNS)
    else:
        print(f'Downloading the Fast mouth-shape model: {TURBO_REPO} {TURBO_FILES[variant]}, {FP8_REPO} '
              f'{FP8_FILE} and {REPO} (VAE, processor, configs)',flush=True)
        items=listing(REPO,REVISION,TARGET,BASE_PATTERNS)
        items+=listing(TURBO_REPO,TURBO_REVISION,TURBO_TARGET,[TURBO_FILES[variant]])
        items+=listing(FP8_REPO,FP8_REVISION,FP8_TARGET,[FP8_FILE])
    total=sum(i[4] for i in items)
    check_space(items)
    stop=threading.Event()
    threading.Thread(target=report,args=(total,stop),daemon=True).start()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,sorted(items,key=lambda i:-i[4])))
    stop.set()
    for target in (TARGET,TURBO_TARGET,FP8_TARGET):
        tidy(target)
    (TARGET/'provenance.json').write_text(json.dumps({'repo':REPO,'revision':REVISION},indent=2))
    if not a.best:
        (TURBO_TARGET/'provenance.json').write_text(json.dumps({'repo':TURBO_REPO,'revision':TURBO_REVISION,
                                                                'base':'Qwen/Qwen-Image-2.1-Turbo'},indent=2))
        (FP8_TARGET/'provenance.json').write_text(json.dumps({'repo':FP8_REPO,'revision':FP8_REVISION},indent=2))
    print('Mouth-shape model ready ('+('Best' if a.best else 'Fast')+')',flush=True)
