"""Make a complete MeYouTalk mouth pack for any idle video: calibration + 13 mouth shapes (+ 10 in-betweens).

    python image_creator/create_pack.py --video Idle.mp4 --out <pack folder> [--corners x1,y1,x2,y2]
                                        [--style photo|stylised] [--subject person|woman|man] [--transitions]
    python image_creator/create_pack.py --video Idle.mp4 --detect          only find the lip corners (JSON)

The source picture is the idle video's first frame, so the calibration needs no separate still or feature match
(reference_to_first_frame is simply the inverse of the normalization). The lip corners come from --corners (a
setup UI) or a face-landmark detector, checked for sense (it fails on cartoon faces: then the corners must be set
by hand). The nose tracking area is chosen automatically: the candidate that tracks best through the whole idle.
Generation uses a tested recipe (512 px, CFG 1, prompt v2 / v3 for AH, seeds 4192 + pose index;
in-betweens 7110/7111 and 8120 + index) with Qwen-Image-2.1-Turbo by default (unsloth's GGUF, 8 steps: Q6_K for
12 GB cards, Q8_0 for 16 GB+; the base model's NF4 text encoder and VAE), or --best: Qwen-Image-2.1 itself (NF4 +
component CPU offload, 40 steps, about twice as slow). The masked export
keeps every pixel outside the mouth exact, and the engine itself loads the pack before it is called done.
Progress lines on stdout are JSON: {"progress": 0-100, "stage": "..."}; the last line is {"done": ...} or
{"error": ...}.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORKSPACE))
from pack_geometry import CROP, POSES, normalized_transform  # noqa: E402

BASE_POSES = ["closed", "th", "oo", "ee", "eh", "ah", "oh", "fv", "l", "neutral", "sz", "sh"]   # POSE_DESCRIPTION order
SEED_ORDER = ["closed", "th", "oo", "ee", "eh", "ah", "oh", "fv", "l", "neutral", "sz", "sh"]
MID_ORDER = ["ee", "eh", "ah", "oh", "oo", "fv", "l", "sz", "th", "sh"]
MID_KEYS = {"ee": "B", "eh": "C", "ah": "D", "oh": "E", "oo": "F", "fv": "G", "l": "H", "sz": "J", "th": "K", "sh": "L"}
MASK = dict(mask_center=[263, 247], mask_radii=[100, 96], feather_pixels=13)   # encloses every pose incl. AH's
# The mouth-shape examples shown to the model ("Image 2"). realistic: a photo-real face (make_references.py), so
# the lips stay photographic for anyone; poppy: the original cartoon set (it pulled lips towards a glossy cartoon).
# Each shape's sound, said plainly at the start of its prompt (and "halfway into" it for the in-betweens): it names
# what the mouth is doing, so the model aims at that sound rather than only a described geometry.
SOUNDS = {"closed": "'mmm' as in 'me' (M, B, P: lips pressed together)", "th": "'th' as in 'think'",
          "oo": "'oo' as in 'moon'", "ee": "'ee' as in 'see'", "eh": "'eh' as in 'bed'",
          "ah": "'ah' as in 'father'", "oh": "'oh' as in 'go'",
          "fv": "'fff' as in 'fat' (F, V: upper teeth resting on the lower lip)", "l": "'lll' as in 'lemon'",
          "neutral": "a soft, relaxed 'uh' as in 'the', between words", "sz": "'sss' as in 'see'",
          "sh": "'sh' as in 'she'"}
REFERENCES = {"realistic": "references/realistic-expanded13/crops", "poppy": "references/poppy-expanded13/crops"}


def say(**event):
    print(json.dumps(event), flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_frame(video):
    cap = cv2.VideoCapture(str(video))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"Could not read the first frame of {video}")
    return frame


# ---- lip corners ------------------------------------------------------------------------------------------------
def detect_corners(frame):
    """{"corners": [[x, y], [x, y]], "nose": [x, y], "ok": bool, "why": str} from a face-landmark detector. ok is
    False when the result doesn't look like a mouth (no face, tilted line, nose not above it, implausible size):
    stylised / cartoon faces usually end here and need the corners set by hand."""
    try:
        import face_alignment
    except ImportError:
        return {"ok": False, "why": "the face-landmark detector (face-alignment) isn't installed"}
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", compile=False)
    marks = fa.get_landmarks_from_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not marks:
        return {"ok": False, "why": "no face was found"}
    lm = marks[0]
    left, right, nose = lm[48], lm[54], lm[30]
    out = {"corners": [left.round(1).tolist(), right.round(1).tolist()], "nose": nose.round(1).tolist()}
    width = float(np.linalg.norm(right - left))
    face_w = float(lm[:, 0].max() - lm[:, 0].min())
    angle = abs(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])))
    centre = (left + right) / 2
    above = float(centre[1] - nose[1])
    if right[0] <= left[0] or angle > 20:
        return {**out, "ok": False, "why": f"the mouth line found is tilted {angle:.0f} degrees"}
    if not 0.2 * face_w <= width <= 0.7 * face_w:
        return {**out, "ok": False, "why": "the mouth found is an implausible size for the face"}
    if not 0.25 * width <= above <= 1.6 * width:
        return {**out, "ok": False, "why": "the nose found isn't above the mouth"}
    return {**out, "ok": True, "why": ""}


# ---- nose tracking area -------------------------------------------------------------------------------------------
def read_gray(video, step=1):
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return frames[::step]


def track_quality(frames, roi, search=20):
    """Lowest match score of the frame-0 template through the idle (as mouth_library.Avatar.prepare tracks it), or
    -1 if it leaves the picture or hits the search border."""
    x, y, w, h = roi
    first = frames[0]
    H, W = first.shape
    if x - search < 0 or y - search < 0 or x + w + search > W or y + h + search > H:
        return -1.
    template = first[y:y + h, x:x + w]
    if template.std() < 4:
        return -1.                                   # a flat patch: nothing to follow
    worst = 1.
    for frame in frames:
        region = frame[y - search:y + h + search, x - search:x + w + search]
        res = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(res)
        if px in (0, res.shape[1] - 1) or py in (0, res.shape[0] - 1):
            return -1.
        worst = min(worst, peak)
    return float(worst)


def choose_tracking_roi(video, corners, nose=None):
    """The nose-area square that tracks best through the whole idle (template from frame 0, as the engine does).
    Candidates sit above the mouth, around the nose (or where a nose usually is), and avoid the eyes."""
    (lx, ly), (rx, ry) = corners
    cx, cy, mw = (lx + rx) / 2, (ly + ry) / 2, float(np.hypot(rx - lx, ry - ly))
    frames = read_gray(video, step=2)
    centres = [(nose[0], nose[1] - 0.1 * mw)] if nose else []
    centres += [(cx + dx * mw, cy - dy * mw) for dy in (0.6, 0.75, 0.9) for dx in (0, -0.12, 0.12)]
    best = (-2., None, 20)
    for search in (20, 32, 48):                     # a wider search only if the head moves further than that
        for size in sorted({int(np.clip(round(f * mw), 24, 72)) for f in (0.45, 0.55)}):
            for ncx, ncy in centres:
                roi = [int(round(ncx - size / 2)), int(round(ncy - size / 2)), size, size]
                q = track_quality(frames, roi, search)
                if q > best[0]:
                    best = (q, roi, search)
        if best[0] >= 0.75:
            break
    if best[0] < 0.75:
        raise ValueError("No nose area tracks reliably through this idle video (best match "
                         f"{best[0]:.2f}): it may move or turn too much for MeYouTalk's tracking.")
    return best[1], best[0], best[2]


def calibration_corners(cal):
    """The lip corners (frame-0 pixels) a calibration places the canonical mouth at: inverse of
    normalized_transform, whose canonical corners are its centre -/+ half the mouth width."""
    m = np.asarray(cal["reference_to_first_frame"], dtype=np.float64)
    return [(m @ np.array([x, 223.0, 1.0])).round(1).tolist() for x in (263.0 - 71.0, 263.0 + 71.0)]


def calibrate(video, corners, nose=None):
    """The pack's avatar-calibration.json for this video and these lip corners (frame-0 pixels)."""
    transform = normalized_transform(corners)
    canonical_to_first = np.linalg.inv(np.vstack([transform, [0, 0, 1]]))
    roi, quality, search = choose_tracking_roi(video, corners, nose)
    return dict(reference_size=512, mouth_crop=list(CROP), **MASK,
                reference_to_first_frame=canonical_to_first[:2].tolist(), tracking_roi=roi,
                tracking_search_pixels=search,
                notes=f"Made by create_pack.py from the idle's first frame; lip corners {corners}; nose tracking "
                      f"worst match {quality:.3f}.",
                video_sha256=digest(video)), transform


# ---- prompts (the accepted ones; subject and style made general) -------------------------------------------------
def base_prompt(pose, style, subject, reference="realistic"):
    import generator as pilot
    # AH uses the restrained v3 (v2's "tall oval" gapes). With the cartoon's exaggerated AH it also asks for half of
    # Image 2's opening; the photo AH is already conversational, so then it asks to match it.
    version = "v3" if pose == "ah" else "v2"
    template = {"v2": pilot.COMMON_V2, "v3": pilot.COMMON_V3}[version]
    descriptions = {"v2": pilot.POSE_DESCRIPTION_V2, "v3": pilot.POSE_DESCRIPTION_V3}[version]
    prompt = template.format(pose=f"The mouth is making the sound {SOUNDS[pose]}. " + descriptions[pose])
    if reference != "poppy":                        # Image 2 is another real person, not a cartoon
        prompt = (prompt.replace("Use about HALF the vertical opening shown in Image 2.",
                                 "Match the vertical opening shown in Image 2.")
                  .replace("but NOT its exaggerated opening size. Use", "and its opening size. Use"))
        prompt = prompt.replace("Do not copy the cartoon skin, lip style or identity from <image2>.",
                                "<image2> is a different person: do not copy their skin, lip colour, teeth or "
                                "identity.")
    if style == "stylised":                         # as for Poppy
        prompt = prompt.replace("realistic photograph of the person", "rendering of the same stylized character")
        prompt = prompt.replace("human", "stylized character").replace("cartoon character, ", "reference character, ")
        prompt = prompt.replace("cartoon skin, lip style or identity", "skin, lip style or identity")
    return neutral_words(prompt, subject), version


def neutral_words(text, subject):
    """The tested prompts say "her" / "woman"; for anyone else, the subject's own words."""
    if subject == "woman":
        return text
    pron = "his" if subject == "man" else "their"
    return (text.replace("this same woman", f"this same {subject}").replace("this SAME woman", f"this SAME {subject}")
            .replace("her accepted", f"{pron} accepted").replace("retaining her own", f"retaining {pron} own")
            .replace("her own", f"{pron} own"))


MID_PILOT = {
    "ah": ("Image 1 shows the starting neutral softly parted lips. Image 2 shows her accepted full AH "
           "articulation. Edit ONLY the mouth in Image 1 to be HALFWAY between these two mouth geometries. "
           "The dark opening should be approximately HALF as tall as in Image 2, clearly more open than "
           "Image 1 but substantially less open than Image 2. Relaxed conversational lips, a small coherent "
           "upper tooth glimpse and low tongue. Keep the width close to Image 2. No tall gape or smile."),
    "oo": ("Image 1 shows the starting neutral softly parted lips. Image 2 shows her accepted full OO "
           "articulation. Edit ONLY the mouth in Image 1 to be HALFWAY in lip rounding between these two "
           "mouth geometries. Draw the corners inward moderately, about halfway toward Image 2, and "
           "make a small oval opening. Less puckered and wider than Image 2, but clearly rounder than "
           "Image 1. No teeth and no exaggerated kiss or smile."),
}
MID_PILOT_COMMON = (" Preserve this same woman, exact mouth center, lip colour and texture, skin, lighting, nose, "
                    "cheeks, chin outline and framing. Generate ONE coherent mouth with a single clean lip contour. "
                    "This is a real intermediate pronunciation pose, NOT a dissolve, transparency, double exposure "
                    "or overlapping copies. Return only the edited Image 1 at the same framing.")


# the in-between shapes' prompts (tested wording, kept verbatim)
MID_DESCRIPTIONS = {'ee': 'Move the lip corners halfway toward the EE articulation. Show about half its narrow front-tooth band, with a shallow clean opening. Less spread and less tooth exposure than Image 2. No smile.', 'eh': 'Open into a relaxed horizontal oval approximately halfway in height between the neutral mouth and the EH in Image 2. A small upper-tooth glimpse and relaxed low tongue. Clearly smaller than full EH; no broad grin.', 'oh': 'Round the lips halfway toward the OH articulation. An oval opening about half as tall as full OH, modestly brought-in corners and gentle rounding. No exaggerated pucker, no teeth.', 'fv': 'Lift the lower lip halfway toward the upper front incisors. A very small upper-tooth glimpse, with the lower lip approaching but not yet fully touching it. Much less gap than a normal open vowel. No tongue or new tooth rows.', 'l': 'Lift the tongue moderately inside the mouth, halfway toward the gum ridge behind the upper front teeth. Tongue stays behind the teeth. Show less lifted tongue and a smaller opening than full L. Do not stick the tongue between the teeth.', 'sz': 'Bring the upper and lower teeth gently closer, halfway toward full S/Z. A very narrow opening and just a small coherent front-tooth glimpse. Neutral corners, no smile, less visible tooth band than full S/Z.', 'th': 'Bring the tongue tip gently forward from inside the mouth toward the front incisors. A tiny tongue-tip hint immediately behind their edge, not yet the full between-teeth contact in Image 2. A modest narrow opening; no protruding tongue-out expression.', 'sh': 'Gently round the lip corners inward halfway toward full SH. A shallow softly rounded slit, a little more rounded than neutral and less puckered than Image 2. Tongue hidden, at most a tiny tooth hint, no broad teeth band.'}
MID_COMMON = 'Image 1 is the starting NEUTRAL mouth and edit target. Image 2 is the FULL pronunciation pose of this SAME woman. Edit only the mouth of Image 1 into a real HALFWAY articulation between the two. {description} Preserve the exact mouth center, her own lip colour and texture, skin, lighting, nose, cheeks, chin outline and framing. Generate ONE coherent mouth with a single clean contour, not an opacity dissolve, overlapping copies or double exposure. Keep jaw/head position fixed. Return only edited Image 1.'


def mid_prompt(pose, subject):
    sound = f"The mouth is halfway into the sound {SOUNDS[pose]}, just starting to make it. "
    if pose in MID_PILOT:
        return neutral_words(sound + MID_PILOT[pose] + MID_PILOT_COMMON, subject)
    return neutral_words(MID_COMMON.format(description=sound + MID_DESCRIPTIONS[pose]), subject)


# ---- generation ---------------------------------------------------------------------------------------------------
def generate(pack, video, corners, nose=None, style="photo", subject="person", transitions=True, steps=40,
             quantization="nf4-offload", model=None, reference="realistic"):
    import torch
    from PIL import Image
    from generator import MemoryProbe, export_pose, load_pipeline
    pack = Path(pack)
    images = pack / "images"
    work = pack / "work"
    for d in (images, work / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    say(progress=1, stage="Finding where to track the face")
    cal, transform = calibrate(video, corners, nose)
    frame = first_frame(video)
    canonical = cv2.warpAffine(frame, transform, (512, 512), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    x, y, w, h = CROP
    cv2.imwrite(str(images / "rest.png"), canonical)
    rest = Image.open(images / "rest.png").convert("RGB")
    source = rest.crop((x, y, x + w, y + h))
    reference_name, reference = reference, ROOT / REFERENCES[reference]
    model = Path(model or ROOT / "models/Qwen-Image-2.1")
    if not (model / "model_index.json").is_file():
        raise RuntimeError("The mouth-shape model (Qwen-Image-2.1) isn't downloaded yet")
    report = dict(product="MeYouTalk", creator="create_pack.py", video=str(video), video_sha256=cal["video_sha256"],
                  corners=corners, style=style, subject=subject, reference=reference_name,
                  quantization=quantization, steps=steps,
                  resolution=512, model=json.loads((model / "provenance.json").read_text())
                  if (model / "provenance.json").is_file() else {"repo": "Qwen/Qwen-Image-2.1"}, results=[])
    total = len(BASE_POSES) + (len(MID_ORDER) if transitions else 0)
    torch.set_num_threads(4)
    began = time.perf_counter()
    probe = MemoryProbe(torch).start()
    torch.cuda.reset_peak_memory_stats()
    say(progress=3, stage="Loading the mouth-shape model (about a minute)")
    pipe = load_pipeline(model, quantization)
    report["load_seconds"] = time.perf_counter() - began
    report["load_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    done = 0

    def edit(prompt, images_in, seed):
        with torch.inference_mode():
            return pipe(prompt=prompt, image=images_in, width=512, height=512, output_resolution=512,
                        num_inference_steps=steps, true_cfg_scale=1., use_kv_cache=True,
                        generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    try:
        for pose in BASE_POSES:
            say(progress=8 + int(88 * done / total), stage=f"Making the mouth shape {pose.upper()} ({done + 1} of {total})")
            prompt, version = base_prompt(pose, style, subject, reference_name)
            seed = 4192 + SEED_ORDER.index(pose)
            t = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            raw = edit(prompt, [source, Image.open(reference / (pose + ".png")).convert("RGB")], seed)
            raw.save(work / "raw" / (pose + ".png"))
            canvas = rest.copy()
            canvas.paste(export_pose(source, raw, pose), (x, y))
            canvas.save(images / (pose + ".png"))
            report["results"].append(dict(pose=pose, seed=seed, prompt_version=version, prompt=prompt,
                                          seconds=time.perf_counter() - t,
                                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
            done += 1
        mids = {}
        if transitions:
            neutral = Image.open(images / "neutral.png").convert("RGB").crop((x, y, x + w, y + h))
            for pose in MID_ORDER:
                say(progress=8 + int(88 * done / total),
                    stage=f"Making the in-between shape for {pose.upper()} ({done + 1} of {total})")
                full = Image.open(images / (pose + ".png")).convert("RGB").crop((x, y, x + w, y + h))
                seed = {"ah": 7110, "oo": 7111}.get(pose) or 8120 + list(MID_DESCRIPTIONS).index(pose)
                prompt = mid_prompt(pose, subject)
                t = time.perf_counter()
                raw = edit(prompt, [neutral, full], seed)
                raw.save(work / "raw" / ("mid_" + pose + ".png"))
                canvas = rest.copy()
                canvas.paste(export_pose(source, raw), (x, y))
                canvas.save(images / ("mid_" + pose + ".png"))
                mids[MID_KEYS[pose]] = "mid_" + pose
                report["results"].append(dict(pose="mid_" + pose, seed=seed, prompt=prompt,
                                              seconds=time.perf_counter() - t))
                done += 1
    finally:
        report["memory"] = probe.stop()
        report["generation_seconds"] = time.perf_counter() - began
        (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        pipe = None                                  # the model leaves the graphics card
        torch.cuda.empty_cache()
    manifest = dict(schema_version=2, avatar=pack.name, pose_profile="expanded13",
                    generator="native Qwen-Image-2.1 / Diffusers (create_pack.py)", model=report["model"],
                    normalization="512 reference canvas, mouth_crop [136,100,256,256]",
                    images={p: {"file": p + ".png", "sha256": digest(images / (p + ".png"))} for p in POSES},
                    protected_pixels_unchanged=True, product="MeYouTalk", generation_report="../work/report.json")
    if mids:
        manifest["intermediate_poses"] = mids
    (images / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (pack / "avatar-calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    say(progress=97, stage="Checking the pack with the engine")
    check(pack, video)
    contact_sheet(pack)
    return report


def check(pack, video):
    """The engine itself prepares the pack on this video: tracking through every frame, every pose inside the
    prepared mouth support. Raises if it can't."""
    from mouth_library import Avatar
    images = Path(pack) / "images"
    quality = "transitions" if "intermediate_poses" in json.loads((images / "manifest.json").read_text()) else "standard"
    avatar = Avatar(Path(video), images, Path(pack) / "avatar-calibration.json", retain_layers=True, quality=quality)
    try:
        avatar.prepare(lambda *a: None)
    finally:
        avatar.close()


def contact_sheet(pack):
    from PIL import Image, ImageDraw
    images = Path(pack) / "images"
    names = [p for p in POSES] + sorted(p.stem for p in images.glob("mid_*.png"))
    x, y, w, h = CROP
    cols = 6
    board = Image.new("RGB", (cols * 200, ((len(names) + cols - 1) // cols) * 224), "#17202c")
    draw = ImageDraw.Draw(board)
    for i, name in enumerate(names):
        im = Image.open(images / (name + ".png")).convert("RGB").crop((x, y, x + w, y + h)).resize((200, 200))
        board.paste(im, ((i % cols) * 200, (i // cols) * 224 + 22))
        draw.text(((i % cols) * 200 + 6, (i // cols) * 224 + 4), name.upper(), fill="white")
    board.save(Path(pack) / "mouths.png")


def choose_model(best=False, turbo="auto"):
    """Fast: the Turbo GGUF that suits this card (or the one that's there) with a text encoder (unsloth's FP8 file
    or the base one); else Best: Qwen-Image-2.1's own 40-step model."""
    from download_models import turbo_variant
    from generator import FP8_TEXT_ENCODER, TURBO_DIR, TURBO_FILES
    base = ROOT / "models/Qwen-Image-2.1"
    full_encoder = any((base / "text_encoder").glob("*.safetensors"))
    whole = full_encoder and any((base / "transformer").glob("*.safetensors"))
    if best:
        if not whole:
            raise RuntimeError("The Best mouth-shape model isn't downloaded: run Download Mouth Model.bat best")
        return "nf4-offload"
    have = [v for v in TURBO_FILES if (TURBO_DIR / TURBO_FILES[v]).is_file()]
    if have and (full_encoder or (FP8_TEXT_ENCODER / "Qwen-Image-2.1-text_encoder-FP8.safetensors").is_file()):
        want = turbo_variant(turbo)
        if want in have:
            return f"nf4-turbo-{want}"
        if turbo == "auto":
            return f"nf4-turbo-{have[0]}"
    if whole:
        return "nf4-offload"
    raise RuntimeError("The mouth-shape model isn't downloaded yet: run Download Mouth Model.bat")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out")
    ap.add_argument("--corners", help="x1,y1,x2,y2: the lip corners in the video's first frame")
    ap.add_argument("--style", choices=["photo", "stylised"], default="photo")
    ap.add_argument("--subject", default="person", help="person / woman / man (words used in the prompts)")
    ap.add_argument("--transitions", action="store_true", help="also make the 10 in-between shapes")
    ap.add_argument("--reference", choices=sorted(REFERENCES), default="realistic",
                    help="the mouth-shape examples shown to the model: realistic (default) or poppy (cartoon)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--turbo", choices=["auto", "Q6_K", "Q8_0"], default="auto",
                    help="Qwen-Image-2.1-Turbo GGUF, 8 steps (the default): Q6_K for 12 GB cards, Q8_0 for 16 GB+")
    ap.add_argument("--best", action="store_true", help="Qwen-Image-2.1 itself, 40 steps: about twice as slow")
    ap.add_argument("--detect", action="store_true", help="only find the lip corners and print them")
    ap.add_argument("--calibrate-only", action="store_true", help="only write the calibration")
    ap.add_argument("--base-calibration", help="with --calibrate-only: re-place this pack's mouth (keep its mask, "
                                               "crop and notes; only the position, size and nose tracking change)")
    a = ap.parse_args()
    try:
        video = Path(a.video).resolve()
        if a.detect:
            say(detected=detect_corners(first_frame(video)))
            return 0
        nose = None
        if a.corners:
            v = [float(s) for s in a.corners.split(",")]
            corners = [[v[0], v[1]], [v[2], v[3]]]
        else:
            found = detect_corners(first_frame(video))
            if not found["ok"]:
                raise ValueError(f"The lip corners couldn't be found automatically ({found['why']}): set them by hand")
            corners, nose = found["corners"], found["nose"]
        if not a.out:
            raise ValueError("--out is needed")
        out = Path(a.out).resolve()
        if a.calibrate_only:
            out.mkdir(parents=True, exist_ok=True)
            cal, _ = calibrate(video, corners, nose)
            if a.base_calibration:                       # keep the pack's own mask / crop (its pictures fit them)
                base = json.loads(Path(a.base_calibration).read_text(encoding="utf-8-sig"))
                cal = {**base, **{k: cal[k] for k in ("reference_to_first_frame", "tracking_roi", "tracking_search_pixels", "video_sha256")},
                       "placed": f"lip corners {corners} (re-placed by create_pack.py)"}
            (out / "avatar-calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
            say(done=str(out), calibration=cal)
            return 0
        if (out / "images" / "manifest.json").exists():
            raise ValueError(f"{out} already holds a pack: choose a new folder")
        quantization = choose_model(a.best, a.turbo)
        report = generate(out, video, corners, nose, a.style, a.subject, a.transitions,
                          a.steps if quantization == "nf4-offload" else 8, quantization, reference=a.reference)
        say(done=str(out), seconds=round(report["generation_seconds"], 1))
        return 0
    except Exception as e:
        say(error=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.exit(main())
