"""How the generated mouth is graded and blended onto the idle video (per-video settings, editable in Settings).

MuseTalk regenerates the lower half of a 256x256 face crop for every frame; the result is pasted back through a
blend mask. "auto" uses MuseTalk's own mask (the lower face from face parsing, heavily blurred: it reaches the
cheeks); "custom" is a feathered shape around the mouth (tracked per frame), sized relative to the face, from a
box (roundness 0) to an oval (roundness 1).
Pure numpy / OpenCV so it can be tested without the models. OpenCV is imported inside the functions: the main
app (no OpenCV) imports this file only for the defaults.
"""
import numpy as np

# Defaults = starter Poppy's look, which worked best in testing (also on human faces about her size in the frame):
# a marked mouth zone, a smaller mouth, a little less contrast and colour, full sharpening, a soft oval blend.
DEFAULT_LOOK = {
    "zone": {"left": 0.28, "right": 0.92, "top": 0.63, "bottom": 0.85},   # mouth zone (fractions of the face box)
    "auto_color": True,      # match MuseTalk's darker / redder face to the video (fitted per video)
    "brightness": 0.0,       # LAB lightness offset, -40..40
    "contrast": 0.8,         # 0.5..1.5, around the face's mean lightness
    "saturation": 0.8,       # 0..2, colourfulness
    "sharpen": 2.0,          # 0..2, unsharp mask (MuseTalk's mouth is soft)
    "opacity": 1.0,          # 0..1, how strongly the generated mouth replaces the video
    "area": "custom",        # "auto" = MuseTalk's mask, "custom" = the box below
    "size_x": 0.60,          # full-strength width, fraction of the face width
    "size_y": 0.14,          # full-strength height, fraction of the face height
    "falloff_x": 0.12,       # fade to nothing over this much more (fraction of face width)
    "falloff_y": 0.10,       # ... and of face height
    "offset_x": 0.0,         # move the box (fraction of face width / height)
    "offset_y": 0.0,
    "roundness": 0.8,        # corners of the custom shape: 0 = box, 1 = oval
    "mouth_size": 0.4,       # how big MuseTalk draws the mouth (changes the prepared crop: re-prepares)
    "mouth_dx": 0.0,         # slide the generated mouth inside the blend: + right / - left (share of face width)
    "mouth_dy": 0.0,         # ... + up / - down (share of face height); the blend's edges stay where they are
    "keep_in_face": True,    # custom box never reaches outside the face outline
}
RANGES = {"brightness": (-40, 40), "contrast": (0.5, 1.5), "saturation": (0.0, 2.0), "sharpen": (0.0, 2.0),
          "opacity": (0.0, 1.0), "size_x": (0.05, 1.2), "size_y": (0.05, 1.0), "falloff_x": (0.0, 0.6),
          "falloff_y": (0.0, 0.6), "offset_x": (-0.5, 0.5), "offset_y": (-0.5, 0.5),
          "roundness": (0.0, 1.0), "mouth_size": (0.1, 3.0), "mouth_dx": (-0.4, 0.4), "mouth_dy": (-0.4, 0.4)}
PREP_KEYS = ("zone", "mouth_size")   # changing these re-prepares the video (the crop changes)


def clean(look):
    """Defaults for anything missing, numbers clamped to their ranges."""
    out = dict(DEFAULT_LOOK)
    out["zone"] = clean_zone(DEFAULT_LOOK["zone"])      # its own copy, with the centre and width filled in
    for k, v in (look or {}).items():
        if k == "zone":
            out[k] = clean_zone(v)
            continue
        if k not in DEFAULT_LOOK:
            continue
        if k in RANGES:
            try:
                lo, hi = RANGES[k]
                out[k] = float(min(hi, max(lo, float(v))))
            except (TypeError, ValueError):
                pass
        elif k == "area":
            out[k] = v if v in ("auto", "custom") else "auto"
        else:
            out[k] = bool(v)
    return out


def clean_zone(z):
    """The mouth zone: left/right/top/bottom as fractions of the detected face box (0 = its left/top edge,
    1 = its right/bottom edge), plus the centre and width the crop is built from. None = automatic."""
    try:
        z = {k: float(z[k]) for k in ("left", "right", "top", "bottom")}
    except (TypeError, KeyError, ValueError):
        return None
    if not (z["right"] - z["left"] > 0.01 and z["bottom"] - z["top"] > 0.005):
        return None
    z.update(cx=(z["left"] + z["right"]) / 2, cy=(z["top"] + z["bottom"]) / 2, w=z["right"] - z["left"])
    return z


def neutral(look, color_fix):
    return ((not look["auto_color"] or color_fix is None) and look["brightness"] == 0 and look["contrast"] == 1
            and look["saturation"] == 1 and look["sharpen"] == 0)


def grade(face, look, color_fix):
    """Colour-correct one generated 256x256 BGR face: the automatic per-video match, then the user's sliders."""
    import cv2
    face = np.ascontiguousarray(face).astype(np.uint8)
    if neutral(look, color_fix):
        return face
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    if look["auto_color"] and color_fix is not None:
        gm, scale, om, med, pg, red_k, lip_dl = color_fix
        lab = (lab - gm) * scale + om
        w = np.clip((lab[..., 1] - med) / max(pg - med, 1.0), 0, 1)              # 0 = skin .. 1 = lip red
        lab[..., 1] += w * (red_k - 1) * (lab[..., 1] - med)
        lab[..., 0] += w * lip_dl
    if look["contrast"] != 1 or look["brightness"] != 0:
        mean_l = lab[128:, :, 0].mean()                                          # the generated (lower) half
        lab[..., 0] = (lab[..., 0] - mean_l) * look["contrast"] + mean_l + look["brightness"]
    if look["saturation"] != 1:
        lab[..., 1:] = (lab[..., 1:] - 128) * look["saturation"] + 128
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if look["sharpen"] > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 2.0)
        out = cv2.addWeighted(out, 1 + look["sharpen"], blur, -look["sharpen"], 0)
    return out


def _shape(w, h, cx, cy, rx, ry, fx, fy, roundness):
    """Feathered superellipse: full strength inside radii (rx, ry), fading to 0 at (rx + fx, ry + fy), with
    separate X and Y fall-off. |x/a|^n + |y/b|^n = 1 is an oval for n = 2 and approaches a box as n grows;
    roundness 1 -> n = 2, 0.5 -> 4, 0.2 -> 10, 0 -> 20."""
    m = np.zeros((h, w), np.float32)
    ox, oy = rx + fx, ry + fy
    xa, xb = max(0, int(np.floor(cx - ox))), min(w, int(np.ceil(cx + ox)) + 1)
    ya, yb = max(0, int(np.floor(cy - oy))), min(h, int(np.ceil(cy + oy)) + 1)
    if xa >= xb or ya >= yb:
        return m
    n = 2.0 / max(roundness, 0.1)
    dx = np.abs(np.arange(xa, xb, dtype=np.float32) - cx)[None, :]
    dy = np.abs(np.arange(ya, yb, dtype=np.float32) - cy)[:, None]

    def level(t):                  # <= 1 inside the shape whose radii are t of the way to the outer edge
        with np.errstate(over="ignore"):
            return (dx / (rx + t * fx + 1e-3)) ** n + (dy / (ry + t * fy + 1e-3)) ** n

    lo = np.zeros((yb - ya, xb - xa), np.float32)
    hi = np.ones_like(lo)
    for _ in range(10):            # find t where the pixel sits on the edge (bisection, ~0.1% precision)
        mid = (lo + hi) / 2
        on = level(mid) <= 1
        hi, lo = np.where(on, mid, hi), np.where(on, lo, mid)
    t = 1 - hi
    v = t * t * (3 - 2 * t)        # smoothstep: soft both ends of the fade
    v[level(0.0) <= 1] = 1.0
    v[level(1.0) > 1] = 0.0
    m[ya:yb, xa:xb] = v
    return m


def blend_mask(look, base_mask, coords, crop_box, mouth):
    """uint8 mask in crop_box coordinates for one frame."""
    base = base_mask if base_mask.ndim == 2 else base_mask[..., 0]
    if look["area"] == "auto":
        m = base.astype(np.float32)
    else:
        x1, y1, x2, y2 = coords
        xs, ys = crop_box[0], crop_box[1]
        fw, fh = max(x2 - x1, 1), max(y2 - y1, 1)
        cx = mouth[0] + look["offset_x"] * fw - xs
        cy = mouth[1] + look["offset_y"] * fh - ys
        h, w = base.shape[:2]
        m = _shape(w, h, cx, cy, look["size_x"] * fw / 2, look["size_y"] * fh / 2, look["falloff_x"] * fw,
                   look["falloff_y"] * fh, look["roundness"]) * 255.0
        if look["keep_in_face"]:
            m *= np.clip(base.astype(np.float32) / 255.0 * 1.5, 0, 1)        # face outline, not its blur
    return np.clip(m * look["opacity"], 0, 255).astype(np.uint8)


def mouth_move(look, face_box):
    """(dx, dy) pixels to slide the generated mouth by (Mouth left/right, up/down), from the face's size."""
    fx1, fy1, fx2, fy2 = face_box
    return (int(round(look.get("mouth_dx", 0.0) * (fx2 - fx1))),
            int(round(-look.get("mouth_dy", 0.0) * (fy2 - fy1))))     # + = up on screen


def slide(img, dx, dy):
    """The generated face moved by (dx, dy) inside its own box; the uncovered edge repeats the nearest pixels (the
    blend's soft edge hides it). The blend mask doesn't move, so the mouth lands somewhere else inside it."""
    if not dx and not dy:
        return img
    import cv2
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)


def estimate_mouth(coords):
    """Mouth centre from MuseTalk's face box when no landmarks were stored: the box runs from above the eyes
    to just below the chin, and the mouth sits at about 78% of its height."""
    x1, y1, x2, y2 = coords
    return [(x1 + x2) / 2, y1 + 0.78 * (y2 - y1)]


def show_area(frame, mask, crop_box, mouth=None, moved=None):
    """Preview helper: tint the blend area green, a blue dot where the (moved) mouth will appear and the red dot (on
    top) where MuseTalk draws it."""
    import cv2
    out = frame.copy()
    xs, ys = crop_box[0], crop_box[1]
    # MuseTalk's blend box can run past the frame edges (close-ups): only draw the part inside the frame.
    x0, y0 = max(xs, 0), max(ys, 0)
    x1, y1 = min(xs + mask.shape[1], out.shape[1]), min(ys + mask.shape[0], out.shape[0])
    if x0 < x1 and y0 < y1:
        mk = mask[y0 - ys:y1 - ys, x0 - xs:x1 - xs]
        a = (mk.astype(np.float32) / 255.0)[..., None] * 0.55
        region = out[y0:y1, x0:x1].astype(np.float32) * (1 - a) + np.array([60, 220, 60], np.float32) * a
        region = region.astype(np.uint8)
        region[cv2.Canny((mk > 8).astype(np.uint8) * 255, 50, 150) > 0] = (40, 255, 40)
        out[y0:y1, x0:x1] = region
    if moved is not None and mouth is not None and (moved[0] or moved[1]):
        cv2.circle(out, (int(mouth[0] + moved[0]), int(mouth[1] + moved[1])), 4, (255, 60, 0), -1)
    if mouth is not None:
        cv2.circle(out, (int(mouth[0]), int(mouth[1])), 3, (0, 0, 255), -1)
    return out
