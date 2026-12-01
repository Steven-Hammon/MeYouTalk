"""Make the mouth-shape reference set create_pack.py shows the image model (its "Image 2": how each sound's mouth
looks) from a folder of still mouth pictures framed like the supplied base set (512x512 close-ups of one face,
named by the spec's labels, as make_video_pack.py reads them).

    python image_creator/make_references.py --images <stills folder> [--name realistic-expanded13]

Writes references/<name>/crops/<pose>.png: each picture moved onto the pack's canonical 512 canvas (mouth centre
263,223, 142 px wide) and cut to the generator's mouth crop (pack_geometry.CROP), the same framing as the source
crop it edits. The shipped set, realistic-expanded13, is made from a photo-real face, so packs come out
photographic for real people and cartoons alike (the older poppy-expanded13 set is a cartoon and pulled the lips
towards a glossy cartoon look).
"""
import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from make_video_pack import STILLS, find_picture, sha256  # noqa: E402
from pack_geometry import CROP  # noqa: E402
from video_mouths import base_to_canonical  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="the still mouth pictures (base framing, 512x512)")
    ap.add_argument("--name", default="realistic-expanded13")
    a = ap.parse_args()
    out = ROOT / "references" / a.name / "crops"
    out.mkdir(parents=True, exist_ok=True)
    x, y, w, h = CROP
    sources = {}
    for pose, label in STILLS.items():
        src_path = find_picture(a.images, label)
        src = cv2.resize(cv2.imread(str(src_path)), (512, 512), interpolation=cv2.INTER_AREA)
        canon = cv2.warpAffine(src, base_to_canonical(), (512, 512), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(out / f"{pose}.png"), canon[y:y + h, x:x + w])
        sources[pose] = {"source": src_path.name, "sha256": sha256(out / f"{pose}.png")}
        print(f"{pose:8s} <- {src_path.name}")
    (out.parent / "provenance.json").write_text(json.dumps({
        "made_by": "image_creator/make_references.py", "crop": list(CROP),
        "framing": "base set -> canonical 512 (video_mouths.base_to_canonical), then the mouth crop",
        "crops": sources}, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
