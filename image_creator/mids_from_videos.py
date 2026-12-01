"""Replace a pack's 10 in-between shapes (mid_*.png, Transitions quality) with frames from its own mouth videos,
and with --full its 12 full shapes too (each video's first frame), so all 23 come from the recordings.

    python image_creator/mids_from_videos.py --pack <friend>/lipsync-library [--frame 11] [--full] [--restore]

With --full each picture is the whole recorded face (where the videos show real picture), exactly what Video
quality draws; without it only the mouth oval goes onto the rest picture (to sit next to generated shapes).
Only the in-betweens from videos look wrong next to generated full shapes when the recorded mouth opens more than
the generated one (the "halfway" frame is then more open than the sound it leads into): use --full with them.

Each video starts on the full sound shape and relaxes towards neutral, so a frame about a third to a half of the
way in (8-15 of 24) is a real, recorded in-between of that sound. The frame is lined up and colour-matched exactly
as Video quality does it (video_mouths.VideoClips), and only its mouth area (the pack's blend oval, feathered) is
put onto the pack's rest picture, like the generated shapes, so everything outside the mouth stays the same.
The generated shapes it replaces are kept in work/generated/ (--restore puts them back). Needs the pack's
"MeYouTalk Video" folder and its video_to_reference (packs made in FriendAlly carry both over).
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from video_mouths import VideoClips, video_crop  # noqa: E402

# in-between pose -> the video of that sound (the wide Ee family for consonants; SH rounds, so the Oh one)
MID_CLIPS = {"ee": "Neutral-Ee_Ee,I", "eh": "Neutral-Ee_At", "ah": "Neutral-Oh_Uh", "oh": "Neutral-Oh_Oh",
             "oo": "Neutral-Oh_Oo", "fv": "Neutral-Ee_F", "l": "Neutral-Ee_L", "sz": "Neutral-Ee_S",
             "th": "Neutral-Ee_Thi", "sh": "Neutral-Oh_Ch"}
# full shape -> video, first frame (the full sound); neutral: the relaxed end of the Ee,I video
FULL_CLIPS = {"closed": ("Neutral-Ee_M", 1), "ee": ("Neutral-Ee_Ee,I", 1), "eh": ("Neutral-Ee_At", 1),
              "ah": ("Neutral-Oh_Uh", 1), "oh": ("Neutral-Oh_Oh", 1), "oo": ("Neutral-Oh_Oo", 1),
              "fv": ("Neutral-Ee_F", 1), "l": ("Neutral-Ee_L", 1), "neutral": ("Neutral-Ee_Ee,I", -1),
              "sz": ("Neutral-Ee_S", 1), "th": ("Neutral-Ee_Thi", 1), "sh": ("Neutral-Oh_Ch", 1)}
HALFWAY_RANGE = (8, 15)           # 1-based frames the automatic halfway frame is chosen from
FEATHER = 1.6                     # x the pack's feather: a softer edge, the recorded mouth meets the idle's skin


def halfway(frames, inside):
    """The frame whose mouth area is as far from the first frame (the full sound) as from the last (neutral):
    the clips hold the sound a while before relaxing, so a fixed frame number lands at different points."""
    m = frames[:, inside].astype(np.float32)
    to_sound = np.abs(m - m[0]).mean(axis=(1, 2))
    to_neutral = np.abs(m - m[-1]).mean(axis=(1, 2))
    lo, hi = HALFWAY_RANGE                          # where the halfway point sits in the supplied videos; it also
    lo, hi = min(lo, len(frames)) - 1, min(hi, len(frames))     # keeps clips that barely change from extremes
    return lo + int(np.argmin(np.abs(to_sound - to_neutral)[lo:hi]))


def video_folder(pack):
    for d in (pack / "MeYouTalk Video", pack / "images" / "MeYouTalk Video"):
        if d.is_dir() and any(d.glob("*.mp4")):
            return d
    raise SystemExit(f"No mouth videos in {pack}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--frame", type=int, default=0, help="1-based frame of each video for the in-betweens; 0 (the default): each video's own halfway frame")
    ap.add_argument("--full", action="store_true", help="the 12 full shapes from the videos too")
    ap.add_argument("--restore", action="store_true", help="put the generated shapes back")
    a = ap.parse_args()
    pack = Path(a.pack)
    images, keep = pack / "images", pack / "work" / "generated"
    if a.restore:
        for f in keep.glob("*.png"):
            shutil.copy2(f, images / f.name)
        print(f"restored {len(list(keep.glob('*.png')))} generated shapes")
        return
    cfg = json.loads((pack / "avatar-calibration.json").read_text(encoding="utf-8-sig"))
    if not cfg.get("video_to_reference"):
        raise SystemExit("The pack's calibration has no video_to_reference (how its videos sit on the canvas)")
    size = cfg["reference_size"]
    rest = cv2.resize(cv2.imread(str(images / "rest.png")), (size, size), interpolation=cv2.INTER_AREA)
    clips = VideoClips(video_folder(pack)).load({**cfg, "video_crop": [0, 0, size, size]}, rest, print,
                                                crop=(0, 0, size, size))
    for e in clips.errors:
        print("WARNING:", e)
    yy, xx = np.mgrid[0:size, 0:size]
    (cx, cy), (rx, ry) = cfg["mask_center"], cfg["mask_radii"]
    radius = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    alpha = np.clip((1 - radius) / (FEATHER * cfg["feather_pixels"] / min(rx, ry)), 0, 1)[..., None]
    inside = alpha[..., 0] > .5                      # the mouth area (the halfway frame is judged on it)
    if a.full:
        # all 23 from the recordings: the whole recorded face (as far as the videos show real picture), like
        # Video quality draws it, so no small oval of recorded mouth shows inside the big blend
        alpha = clips.coverage[..., None].astype(np.float32)
    keep.mkdir(parents=True, exist_ok=True)
    report = {}
    jobs = [(f"mid_{pose}", stem, a.frame) for pose, stem in MID_CLIPS.items()]
    if a.full:
        jobs += [(pose, stem, n) for pose, (stem, n) in FULL_CLIPS.items()]
    for pose, stem, n in jobs:
        name = f"{pose}.png"
        if (images / name).exists() and not (keep / name).exists():
            shutil.copy2(images / name, keep / name)
        frames = clips.frames[stem]
        if n == 0:                                   # auto: the frame halfway (by look) from the sound to neutral
            i = halfway(frames, inside)
        else:
            i = len(frames) - 1 if n < 0 else min(max(n, 1), len(frames)) - 1
        out = (frames[i].astype(np.float32) * alpha + rest.astype(np.float32) * (1 - alpha)).round()
        cv2.imwrite(str(images / name), out.clip(0, 255).astype(np.uint8))
        report[pose] = {"video": stem + ".mp4", "frame": i + 1}
        print(f"{name:12s} <- {stem}.mp4 frame {i + 1} of {len(frames)}")
    manifest = json.loads((images / "manifest.json").read_text(encoding="utf-8"))
    manifest["from_videos"] = {"shapes": report, "made_by": "image_creator/mids_from_videos.py"}
    manifest.setdefault("intermediate_poses", {"B": "mid_ee", "C": "mid_eh", "D": "mid_ah", "E": "mid_oh",
                                               "F": "mid_oo", "G": "mid_fv", "H": "mid_l", "J": "mid_sz",
                                               "K": "mid_th", "L": "mid_sh"})
    (images / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
