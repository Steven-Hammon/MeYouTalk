"""Video mouth mode: sampling, shared articulation frame, neutral-side fades, blur, sound choice, timing.
Run from the MeYouTalk folder:  python -m unittest test_video_mouths -v"""
import unittest

import numpy as np

import video_mouths as V

FPS = 24
LEN = {s: 24 for s in V.STEMS}


def cue(a, b, value, phone=None):
    c = {"start": a / FPS, "end": b / FPS, "value": value}
    if phone:
        c["phone"] = phone
    return c


def anchors(plan):
    return [i for i, f in enumerate(plan) if f and len(f.layers) == 1 and f.layers[0][1] == 0]


class Sampling(unittest.TestCase):
    def test_spec_table(self):
        one = lambda n: [i + 1 for i in V.sample(24, n)]
        self.assertEqual(one(1), [1])
        self.assertEqual(one(2), [1, 13])
        self.assertEqual(one(3), [1, 9, 17])
        self.assertEqual(one(4), [1, 7, 13, 19])
        self.assertEqual(one(6), [1, 5, 9, 13, 17, 21])
        self.assertEqual(one(17), [1, 3, 4, 6, 7, 9, 10, 11, 13, 14, 16, 17, 18, 20, 21, 23, 24])
        self.assertEqual(one(24), list(range(1, 25)))
        self.assertEqual(one(0), [])

    def test_other_lengths(self):
        for length in (10, 25, 30):
            for n in range(1, 40):
                s = V.sample(length, n)
                self.assertEqual(s[0], 0)                    # the sound shape first
                self.assertTrue(all(0 <= i < length for i in s))
                self.assertEqual(s, sorted(s))


class Blur(unittest.TestCase):
    def test_progression(self):
        s = V.VideoSettings(blur_strength=12, blur_frame_cap=3)
        self.assertEqual(V.blur_amount(s, 1, 1), 12)
        self.assertEqual([V.blur_amount(s, i, 2) for i in (1, 2)], [3, 6])
        self.assertEqual([round(V.blur_amount(s, i, 3), 2) for i in (1, 2, 3)], [1.33, 2.67, 4])
        self.assertEqual(V.blur_amount(s, 1, 4), 0)
        self.assertEqual(V.blur_amount(V.VideoSettings(blur_strength=0), 1, 1), 0)
        self.assertEqual(V.blur_amount(V.VideoSettings(blur=False), 1, 1), 0)

    def test_reverse_keeps_source_order(self):
        # a 3-frame sound between two long ones: its incoming portion (reversed) has the bigger blur first
        s = V.VideoSettings(blur_strength=12, blur_frame_cap=3, fade_frames=0, edge_frames=0)
        cues = [cue(0, 20, "D", "AA"), cue(20, 21, "G", "F"), cue(21, 41, "D", "AA")]
        p = V.plan(cues, 41, FPS, LEN, s)
        self.assertEqual(p[20].layers[0][0], "Neutral-Oh_F")
        self.assertEqual(p[20].blur, 12)                      # single-frame sound: full blur, not faded
        self.assertEqual(len(p[20].layers), 1)

    def test_vertical_blur_only_below_line(self):
        patch = np.zeros((256, 256, 3), np.float32)
        patch[::8] = 255
        out = V.vertical_blur(patch, 8, 0.5, 0.05)
        np.testing.assert_array_equal(out[:100], patch[:100])
        self.assertTrue(np.abs(out[200:] - patch[200:]).max() > 50)
        np.testing.assert_array_equal(V.vertical_blur(patch, 0, .5, .1), patch)

    def test_vertical_blur_stays_in_mouth_window(self):
        patch = np.zeros((512, 512, 3), np.float32)
        patch[::8] = 255
        out = V.vertical_blur(patch, 8, 0.5, 0.05, window=(136, 116, 256, 256))
        np.testing.assert_array_equal(out[:, :136], patch[:, :136])          # hair / ears left alone
        np.testing.assert_array_equal(out[:, 392:], patch[:, 392:])
        np.testing.assert_array_equal(out[372:], patch[372:])                # below the window too
        np.testing.assert_array_equal(out[:236], patch[:236])                # above the line (and its soft edge)
        self.assertTrue(np.abs(out[320:360, 240:280] - patch[320:360, 240:280]).max() > 50)

    def test_video_crop(self):
        self.assertEqual(V.video_crop({"reference_size": 512}), (0, 0, 512, 512))
        self.assertEqual(V.video_crop({"reference_size": 512, "video_crop": [10, 0, 400, 500]}), (10, 0, 400, 500))
        with self.assertRaises(ValueError):
            V.video_crop({"reference_size": 512, "video_crop": [100, 0, 500, 500]})


class Plan(unittest.TestCase):
    def test_frame_count_and_idle_outside(self):
        cues = [cue(0, 10, "X"), cue(10, 20, "D", "AA"), cue(20, 30, "B", "IY"), cue(30, 48, "X")]
        p = V.plan(cues, 48, FPS, LEN, V.VideoSettings(edge_frames=4))
        self.assertEqual(len(p), 48)
        self.assertTrue(all(f is None for f in p[:6]))         # idle until 4 frames before speech
        self.assertEqual(p[6].layers[0][:2], ("Neutral-Oh_Closed", 0))   # starts closed (Uh is rounded)
        self.assertTrue(all(f is not None for f in p[6:34]))  # no gaps while talking
        self.assertEqual(p[33].layers[0][:2], ("Neutral-Ee_Closed", 0))  # ends closed (Ee,I is wide)
        self.assertTrue(all(f is None for f in p[34:]))

    def test_anchor_inside_sound_and_once(self):
        cues = [cue(0, 5, "X"), cue(5, 12, "D", "AA"), cue(12, 13, "I", "T"), cue(13, 20, "B", "IY"),
                cue(20, 30, "X")]
        p = V.plan(cues, 30, FPS, LEN, V.VideoSettings(fade_frames=0))
        shapes = {f: p[f].layers[0][0] for f in anchors(p) if p[f].note not in ("open", "close")}
        self.assertEqual(shapes, {8: "Neutral-Oh_Uh", 12: "Neutral-Oh_T,D,Y", 16: "Neutral-Ee_Ee,I"})

    def test_shared_frame_two_each(self):
        # one sound of 3 frames, silence-free neighbours: [13, 1, 13] (one-based) around the shape
        cues = [cue(0, 20, "D", "AA"), cue(20, 23, "B", "IY"), cue(23, 43, "D", "AA")]
        p = V.plan(cues, 43, FPS, LEN, V.VideoSettings(fade_frames=0, edge_frames=0))
        self.assertEqual([(p[f].layers[0][0], p[f].layers[0][1] + 1) for f in (20, 21, 22)],
                         [("Neutral-Ee_Ee,I", 13), ("Neutral-Ee_Ee,I", 1), ("Neutral-Ee_Ee,I", 13)])

    def test_single_frames_share_one_frame(self):
        cues = [cue(0, 1, "D", "AA"), cue(1, 2, "B", "IY"), cue(2, 3, "D", "AA")]
        p = V.plan(cues, 3, FPS, LEN, V.VideoSettings(edge_frames=0))
        self.assertEqual([f.layers for f in p], [[("Neutral-Oh_Uh", 0, 1.0)], [("Neutral-Ee_Ee,I", 0, 1.0)],
                                                 [("Neutral-Oh_Uh", 0, 1.0)]])

    def test_fade_weights(self):
        for k, expect in ((1, [.5]), (2, [2 / 3, 1 / 3]), (3, [.75, .5, .25])):
            cues = [cue(0, 20, "D", "AA"), cue(20, 40, "B", "IY")]
            p = V.plan(cues, 40, FPS, LEN, V.VideoSettings(fade_frames=k, edge_frames=0))
            faded = [f for f in p if f and len(f.layers) == 2]
            self.assertEqual(len(faded), k)
            got = [dict((st, w) for st, _, w in f.layers)["Neutral-Oh_Uh"] for f in faded]
            np.testing.assert_allclose(got, expect)
            # the faded frames are neutral-facing samples, never the sound shapes
            self.assertTrue(all(i > 0 for f in faded for _, i, _ in f.layers))

    def test_no_fade_on_one_frame_portions(self):
        cues = [cue(0, 2, "D", "AA"), cue(2, 4, "B", "IY")]
        p = V.plan(cues, 4, FPS, LEN, V.VideoSettings(fade_frames=3, edge_frames=0))
        self.assertTrue(all(len(f.layers) == 1 for f in p if f))

    def test_cross_family_join_same_mechanism(self):
        cues = [cue(0, 12, "F", "UW"), cue(12, 24, "B", "IY")]
        p = V.plan(cues, 24, FPS, LEN, V.VideoSettings(fade_frames=2, edge_frames=0))
        faded = [f for f in p if f and len(f.layers) == 2]
        self.assertEqual(len(faded), 2)
        self.assertEqual({st for f in faded for st, _, _ in f.layers}, {"Neutral-Oh_Oo", "Neutral-Ee_Ee,I"})

    def test_sustained_m_does_not_open(self):
        cues = [cue(0, 30, "A")]
        p = V.plan(cues, 30, FPS, LEN)
        self.assertTrue(all(f.layers == [("Neutral-Ee_M", 0, 1.0)] for f in p))

    def test_speech_starting_on_m_has_no_opening(self):
        cues = [cue(0, 6, "X"), cue(6, 10, "A", "M"), cue(10, 20, "D", "AA"), cue(20, 30, "X")]
        p = V.plan(cues, 30, FPS, LEN)
        self.assertTrue(all(f is None for f in p[:6]))
        self.assertEqual(p[6].layers[0][:2], ("Neutral-Oh_M", 0))

    def test_no_silence_inside_a_chunk_is_closed(self):
        cues = [cue(0, 10, "D", "AA"), cue(10, 20, "X"), cue(20, 30, "B", "IY")]
        p = V.plan(cues, 30, FPS, LEN, V.VideoSettings(edge_frames=0))
        self.assertTrue(all(f is not None and "Closed" not in f.layers[0][0] for f in p[4:26]))


class Sounds(unittest.TestCase):
    def stems(self, cues, n=None):
        n = n or max(round(c["end"] * FPS) for c in cues)
        return [(r.base, r.stem_in, r.stem_out) for r in V.sounds(cues, n, FPS)]

    def test_all_stems_exist(self):
        self.assertEqual(len(V.STEMS), 37)
        self.assertIn("Neutral-Ee_Ee,I", V.STEMS)
        self.assertIn("Neutral-Oh_T,D,Y", V.STEMS)

    def test_family_in_from_previous_out_from_next(self):
        # "oo-s-ee": S entered from a rounded vowel, left into a wide one
        cues = [cue(0, 4, "F", "UW"), cue(4, 8, "J", "S"), cue(8, 12, "B", "IY")]
        self.assertEqual(self.stems(cues)[1], ("S", "Neutral-Oh_S", "Neutral-Ee_S"))

    def test_edges_use_the_other_side(self):
        cues = [cue(0, 4, "J", "S"), cue(4, 8, "F", "UW")]
        self.assertEqual(self.stems(cues)[0], ("S", "Neutral-Oh_S", "Neutral-Oh_S"))

    def test_phone_details(self):
        cues = [cue(0, 2, "I", "HH"), cue(2, 6, "E", "OW"), cue(6, 8, "I", "K"), cue(8, 12, "F", "UW"),
                cue(12, 14, "K", "DH"), cue(14, 18, "B", "IY"), cue(18, 22, "D", "AY"), cue(22, 26, "B", "AY")]
        bases = [b for b, _, _ in self.stems(cues)]
        self.assertEqual(bases, ["Oh", "Goo", "Oo", "DH", "EeI", "Uh", "EeI"])
        self.assertEqual(self.stems(cues)[3][1:], ("Neutral-Oh_Th", "Neutral-Ee_The"))

    def test_state_only_cues(self):
        cues = [cue(0, 4, "C"), cue(4, 8, "L"), cue(8, 12, "E")]
        self.assertEqual([b for b, _, _ in self.stems(cues)], ["At", "Ch", "Oh"])


if __name__ == "__main__":
    unittest.main()
