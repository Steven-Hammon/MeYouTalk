"""Make a MeYouTalk mouth pack for video mode from an idle video, the 37 mouth-transition videos and the still
mouth-shape pictures, all framed like the supplied base set (a 512x512 close-up of the face).

    python image_creator/make_video_pack.py --idle Idle.mp4 --images <stills folder> --videos <videos folder>
        --out <friend>/lipsync-library

Without --images the 13 still shapes are taken from the videos themselves (each sound's first frame; see
STILL_FRAMES), so the 37 videos are all a pack needs. FriendAlly does this for Settings > Lip-sync > Mouth pack
to use > "Their own mouth videos", then places the pack at the dots and adds the in-betweens (mids_from_videos.py).

Writes <out>/avatar-calibration.json, <out>/images/ (the 13 still shapes, for Standard quality and as the colour
reference) and <out>/MeYouTalk Video/ (the videos, copied with their exact names).

How it lines up: the videos' own 512 frame is mapped onto the pack's canonical 512 canvas (mouth centre 263,223,
142 px wide) by a fixed similarity transform (BASE_MOUTH_*: where the mouth is in the supplied base framing), and
the canvas onto the idle video's first frame by finding the closed-mouth picture in it (scale + position). The
nose is the tracking template, as in the other packs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_mouths import STEMS, BASE_MOUTH_CENTER, BASE_MOUTH_WIDTH, base_to_canonical  # noqa: E402

CANON_CENTER, CANON_WIDTH = (263.0, 223.0), 142.0
# The 13 still slots, filled from the base pictures (named by the spec's reference labels; "[" and case ignored).
STILLS = {"rest": "Closed", "closed": "Me-Moo-Peep-Pop", "ee": "Vowel-Eat", "eh": "Vowel-Ket-Aych",
          "ah": "Vowel-Art", "oh": "Vowel-No", "oo": "Vowel-Who", "fv": "Fat", "l": "Lem",
          "neutral": "Neutral-ee2", "sz": "See-Zee", "th": "Thin", "sh": "Chee-she"}
# Without pictures: each still from a video frame (1 = the full sound; -1 = the last, relaxed neutral frame)
STILL_FRAMES = {"rest": ("Neutral-Ee_Closed", 1), "closed": ("Neutral-Ee_M", 1), "ee": ("Neutral-Ee_Ee,I", 1),
                "eh": ("Neutral-Ee_At", 1), "ah": ("Neutral-Oh_Uh", 1), "oh": ("Neutral-Oh_Oh", 1),
                "oo": ("Neutral-Oh_Oo", 1), "fv": ("Neutral-Ee_F", 1), "l": ("Neutral-Ee_L", 1),
                "neutral": ("Neutral-Ee_Ee,I", -1), "sz": ("Neutral-Ee_S", 1), "th": ("Neutral-Ee_Thi", 1),
                "sh": ("Neutral-Oh_Ch", 1)}
# Canonical geometry for video mode: the crop and blend oval reach lower than the still packs' (the jaw moves).
MOUTH_CROP = [136, 116, 256, 256]
MASK_CENTER, MASK_RADII, FEATHER = [263, 266], [114, 100], 16


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_picture(folder, label):
    want = label.lower().lstrip("[")
    for p in sorted(Path(folder).glob("*.png")):
        if p.stem.lower().lstrip("[") == want:
            return p
    raise FileNotFoundError(f"No picture named like {label}.png in {folder}")


def first_frame(video):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Cannot read {video}")
    return frame


def video_frame(path, n):
    """Frame n (1-based; -1 = the last) of a video, at the base set's 512 x 512."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"Cannot read the mouth video {Path(path).name}")
    f = frames[-1] if n < 0 else frames[min(n, len(frames)) - 1]
    return cv2.resize(f, (512, 512), interpolation=cv2.INTER_AREA) if f.shape[:2] != (512, 512) else f


def stills_from_videos(videos):
    """{slot: 512x512 picture} from the videos (STILL_FRAMES); a clear error naming any video that's missing."""
    missing = sorted({stem for stem, _ in STILL_FRAMES.values() if not (Path(videos) / f"{stem}.mp4").is_file()})
    if missing:
        raise FileNotFoundError("These mouth videos are needed and missing: " + ", ".join(f"{m}.mp4" for m in missing))
    return {slot: video_frame(Path(videos) / f"{stem}.mp4", n) for slot, (stem, n) in STILL_FRAMES.items()}


def locate(idle0, base_closed):
    """(scale, x, y): where the base-framed closed-mouth picture sits in the idle frame (coarse-to-fine search
    on the face from the eyebrows to the chin)."""
    g = cv2.cvtColor(idle0, cv2.COLOR_BGR2GRAY)
    face = cv2.cvtColor(base_closed, cv2.COLOR_BGR2GRAY)[40:400, 90:422]       # eyes, nose, mouth, chin
    best = None
    for scales in (np.arange(0.3, 2.0, 0.02), None):
        if scales is None:
            s0 = best[1]
            scales = np.arange(s0 - 0.02, s0 + 0.0201, 0.002)
        for s in scales:
            t = cv2.resize(face, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1]:
                continue
            r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, m, _, loc = cv2.minMaxLoc(r)
            if best is None or m > best[0]:
                best = (m, float(s), loc)
    score, s, (x, y) = best
    # the template started at (90, 40) of the base frame
    return score, s, x - 90 * s, y - 40 * s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idle", required=True)
    ap.add_argument("--images", default="", help="the still mouth pictures (base framing, 512x512); "
                    "without it they are taken from the videos")
    ap.add_argument("--videos", required=True, help="the 37 Neutral-Ee_*/Neutral-Oh_* videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    idle0 = first_frame(a.idle)

    if a.images:
        pictures = {slot: cv2.resize(cv2.imread(str(find_picture(a.images, label))), (512, 512),
                                     interpolation=cv2.INTER_AREA) for slot, label in STILLS.items()}
        sources = {slot: f"{label}.png" for slot, label in STILLS.items()}
    else:
        pictures = stills_from_videos(a.videos)
        sources = {slot: f"{stem}.mp4 frame {'last' if n < 0 else n}" for slot, (stem, n) in STILL_FRAMES.items()}
    base_closed = pictures["rest"]
    score, s, x, y = locate(idle0, base_closed)
    print(f"closed mouth found in the idle frame: match {score:.3f}, scale {s:.3f}, at ({x:.1f}, {y:.1f})")
    if score < 0.8:
        print("WARNING: weak match; check that the pictures are framed like the base set and show this face")
    base_to_idle = np.array([[s, 0, x], [0, s, y], [0, 0, 1]])
    canon_to_base = np.linalg.inv(np.vstack([base_to_canonical(), [0, 0, 1]]))
    ref_to_frame = (base_to_idle @ canon_to_base)[:2]

    # nose tracking template in the idle frame: canonical nose tip ~ 40 px above the mouth centre
    nose = ref_to_frame @ np.array([CANON_CENTER[0], CANON_CENTER[1] - 62, 1.0])
    k = float(np.hypot(*ref_to_frame[:, 0]))
    w, h = int(round(64 * k)), int(round(40 * k))
    roi = [int(round(nose[0] - w / 2)), int(round(nose[1] - h / 2)), w, h]

    images = {}
    for slot, src in pictures.items():
        canon = cv2.warpAffine(src, base_to_canonical(), (512, 512), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(out / "images" / f"{slot}.png"), canon)
        images[slot] = {"file": f"{slot}.png", "source": sources[slot],
                        "sha256": sha256(out / "images" / f"{slot}.png")}
    (out / "images" / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "avatar": a.name or out.parent.name, "pose_profile": "expanded13",
        "generator": "make_video_pack.py (base-framed " + ("stills" if a.images else "video frames") + ", no generation)",
        "normalization": f"512 reference canvas, mouth_crop {MOUTH_CROP}", "images": images}, indent=2),
        encoding="utf-8")

    vdir = out / "MeYouTalk Video"
    vdir.mkdir(exist_ok=True)
    copied = 0
    for p in sorted(Path(a.videos).glob("*.mp4")):
        if p.stem in STEMS:
            shutil.copy2(p, vdir / p.name)
            copied += 1
    missing = [s for s in STEMS if not (vdir / f"{s}.mp4").is_file()]

    cal = {"reference_size": 512, "mouth_crop": MOUTH_CROP, "mask_center": MASK_CENTER, "mask_radii": MASK_RADII,
           "feather_pixels": FEATHER, "reference_to_first_frame": ref_to_frame.tolist(),
           "tracking_roi": roi, "tracking_search_pixels": 24,
           "video_to_reference": base_to_canonical().tolist(),
           "video_crop": [0, 0, 512, 512],          # Video quality may draw and blend over the whole canvas
           "notes": (f"Made by make_video_pack.py: base framing found in the idle's first frame at scale {s:.3f}, "
                     f"({x:.1f}, {y:.1f}), match {score:.3f}. Base mouth centre {BASE_MOUTH_CENTER}, "
                     f"width {BASE_MOUTH_WIDTH}."),
           "video_sha256": sha256(a.idle)}
    (out / "avatar-calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"pack written to {out}: 13 stills, {copied} videos" + (f", MISSING {missing}" if missing else ""))
    print(json.dumps({"done": True, "match": round(float(score), 3), "videos": copied, "missing": missing}))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:      # FriendAlly shows the last JSON line's error
        print(json.dumps({"error": str(e)}))
        sys.exit(1)
