"""MeYouTalk's downloads (run by setup.bat): the word aligner (Qwen3-ForcedAligner-0.6B, about 1.8 GB) and Rhubarb
Lip Sync (its pronunciation dictionary and timing guide, about 90 MB). It lists them and asks you to agree to their
licences first. Safe to run again: what's there is kept.

    .venv\\Scripts\\python.exe tools\\setup_models.py [--accept-licences]

A finished copy in downloads\\<folder> (or MEYOUTALK_DOWNLOADS) is used instead of the internet.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
ROOT = Path(__file__).resolve().parent.parent
LOCAL = Path(os.environ.get("MEYOUTALK_DOWNLOADS") or ROOT / "downloads")

ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
RHUBARB = ("https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/Rhubarb-Lip-Sync-1.14.0-Windows.zip",
           "62fa416a8d5e382a3828ee4bef358ce520d0b4cabdeaea75a7ac266d098d1fe3")

NOTICE = ("MeYouTalk downloads and runs AI models and tools made by other developers. They are not part of MeYouTalk "
          "and are not covered by MeYouTalk's licence: each one comes with its own licence and terms from its "
          "developer. It is up to you to read, agree to and follow the licence of every model and tool you download "
          "or use with MeYouTalk, including any changes its developer makes later. MeYouTalk's authors make no "
          "statement about any model's licence and accept no responsibility for how you use a model.")
HOW_TO_FIND = ("How to find a licence: for a Hugging Face model, go to huggingface.co, search for its name and read "
               "the licence on its model page. For code from GitHub, read the LICENSE file in its repository.")
DOWNLOADS = [("Qwen3-ForcedAligner-0.6B", "times each spoken word", f"Hugging Face: {ALIGNER}"),
             ("Rhubarb Lip Sync 1.14.0", "pronunciation dictionary and timing guide",
              "GitHub: DanielSWolf/rhubarb-lip-sync")]


def retry(what, fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:                    # network hiccups: try again, then give up with the reason
            if i == tries - 1:
                raise RuntimeError(f"{what} couldn't be downloaded: {e}") from e
            print(f"   {what}: {e} - trying again", flush=True)
            time.sleep(5 * (i + 1))


def link_or_copy(src, dst):
    if os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return dst
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def from_local(name, target):
    src = LOCAL / name
    if not src.is_dir():
        return False
    print(f"   from {src}", flush=True)
    shutil.copytree(src, target, copy_function=link_or_copy, dirs_exist_ok=True)
    return True


def aligner():
    target = ROOT / "models" / "Qwen3-ForcedAligner-0.6B-hf"
    if (target / "model.safetensors").is_file():
        print("   already there", flush=True)
        return
    if not from_local(target.name, target):
        from huggingface_hub import snapshot_download
        retry(ALIGNER, lambda: snapshot_download(ALIGNER, local_dir=str(target)))


def rhubarb():
    target = ROOT / "tools" / "Rhubarb-Lip-Sync-1.14.0-Windows"
    if (target / "rhubarb.exe").is_file() and (target / "res" / "sphinx" / "cmudict-en-us.dict").is_file():
        print("   already there", flush=True)
        return
    if from_local(target.name, target):
        return
    data = retry("Rhubarb Lip Sync", lambda: urllib.request.urlopen(RHUBARB[0], timeout=300).read())
    if hashlib.sha256(data).hexdigest() != RHUBARB[1]:
        raise RuntimeError("Rhubarb Lip Sync's download doesn't match its published release")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(ROOT / "tools")


def agree(accept):
    print("\n==== Third-party models and their licences ====\n")
    print(NOTICE)
    print("\nSetup is about to download these. Each comes with its own licence from its developer:\n")
    for name, used, where in DOWNLOADS:
        print(f"  - {name} ({used})\n      from {where}")
    print("\n" + HOW_TO_FIND)
    if accept:
        print("\n(--accept-licences: agreed)")
        return True
    while True:
        try:
            answer = input("\n  1 = I have read and agree to these licences: download them\n"
                           "  2 = I don't agree: stop setup\n  Your choice (1 or 2): ").strip()
        except EOFError:
            print("\nSetup needs your answer here (or run it with --accept-licences once you have read them).")
            return False
        if answer in ("1", "2"):
            return answer == "1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accept-licences", action="store_true", help="you have read and agree to the licences")
    a = ap.parse_args()
    if not agree(a.accept_licences):
        print("\nNothing was downloaded.")
        return 1
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "licences_agreed.json").write_text(json.dumps(
        {"agreed": time.strftime("%Y-%m-%d %H:%M:%S"), "downloads": [d[2] for d in DOWNLOADS]}, indent=1),
        encoding="utf-8")
    print("\n[1/2] The word aligner (about 1.8 GB)", flush=True)
    aligner()
    print("\n[2/2] Rhubarb Lip Sync (about 90 MB)", flush=True)
    rhubarb()
    print("\nDownloads finished.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
