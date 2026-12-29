"""Unit and visual verification tests for cloudflare/darkroom.py."""
from __future__ import annotations

import copy
import io
import os
import struct
import time
import unittest

import cv2
import numpy as np
from PIL import Image, ImageCms

import tempfile
from cloudflare import darkroom

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_PORTRAIT_PATH = os.environ.get("DARKROOM_TEST_PORTRAIT", "")
CONTACT_SHEET_OUT = os.environ.get(
    "DARKROOM_CONTACT_SHEET_OUT",
    os.path.join(tempfile.gettempdir(), "v2_contact_sheet_preview.jpg"),
)


def _fallback_backlit_portrait_bytes() -> bytes:
    """Build a deterministic backlit portrait from the repo's CC0 face fixture."""
    fixture = os.path.join(REPO_ROOT, "conformance", "fixtures", "video", "face.mp4")
    cap = cv2.VideoCapture(fixture)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    crop = cv2.resize(frame[50:140, 45:135], (320, 320), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((1024, 768, 3), (220, 225, 232), np.uint8)
    canvas[220:540, 224:544] = np.clip(crop.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    ok_enc, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok_enc
    return buf.tobytes()


def _valid_srgb_icc() -> bytes:
    """Create a genuine valid sRGB ICC profile via Pillow ImageCms."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


class TestDarkroom(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if REAL_PORTRAIT_PATH and os.path.isfile(REAL_PORTRAIT_PATH):
            with open(REAL_PORTRAIT_PATH, "rb") as f:
                cls.portrait_raw = f.read()
        else:
            cls.portrait_raw = _fallback_backlit_portrait_bytes()
        cls.portrait_bgr, cls.portrait_alpha, cls.portrait_icc = darkroom.read_image_bytes(cls.portrait_raw)

    def test_empty_recipe_is_pixel_exact_noop(self) -> None:
        small = darkroom.resize_preview(self.portrait_bgr, 256)
        for empty in (None, {}, {"exposure": 0, "contrast": 0.0, "hsl": {"red": {"hue": 0}}, "split_tone": {"highlights_sat": 0}}):
            out = darkroom.develop_image(small, empty)
            self.assertIsNot(out, small)
            self.assertTrue(np.array_equal(out, small), f"Recipe {empty!r} altered pixels")

    def test_read_write_roundtrip_alpha_icc_and_exif_orientation(self) -> None:
        # 1. Lossless PNG with alpha + ICC
        bgr = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr[:, :32] = (30, 120, 210)
        bgr[:, 32:] = (200, 90, 40)
        alpha = np.full((48, 64), 180, dtype=np.uint8)
        alpha[:24, :] = 255
        icc = _valid_srgb_icc()

        png_bytes = darkroom.write_image_bytes(bgr, alpha, icc, fmt="png")
        out_bgr, out_alpha, out_icc = darkroom.read_image_bytes(png_bytes)
        self.assertTrue(np.array_equal(out_bgr, bgr))
        self.assertIsNotNone(out_alpha)
        self.assertTrue(np.array_equal(out_alpha, alpha))
        self.assertEqual(out_icc, icc)

        # 2. JPEG preserves ICC
        jpg_bytes = darkroom.write_image_bytes(bgr, None, icc, fmt="jpeg", quality=92)
        j_bgr, j_alpha, j_icc = darkroom.read_image_bytes(jpg_bytes)
        self.assertEqual(j_bgr.shape, bgr.shape)
        self.assertIsNone(j_alpha)
        self.assertEqual(j_icc, icc)

        # 3. EXIF Orientation=6 (90 deg CW): stored 60x40 becomes 40x60 (width x height) -> shape (60, 40, 3)
        im = Image.new("RGB", (60, 40), (10, 20, 30))
        exif = Image.Exif()
        exif[0x0112] = 6  # Rotate 90 CW
        buf = io.BytesIO()
        im.save(buf, format="JPEG", exif=exif.tobytes())
        rot_bgr, _, _ = darkroom.read_image_bytes(buf.getvalue())
        self.assertEqual(rot_bgr.shape[:2], (60, 40))

    def test_merge_recipe_deep_merge_alias_clamp_and_validation(self) -> None:
        base = {
            "exposure": 0.4,
            "temperature": 12,
            "hsl": {
                "red": {"hue": -10, "luminance": -30},
                "green": {"saturation": -20},
            },
            "split_tone": {"highlights_hue": 45, "highlights_sat": 18},
            "grain": None,
        }
        overrides = {
            "temperature_shift": -300,  # -300 / 20 = -15.0, must override base temperature
            "exposure": 5.0,            # clamped to 2.0
            "fade": -5.0,               # clamped to 0.0
            "hsl": {
                "red": {"saturation": -25, "hue": None},  # None stripped, keeps base hue -10 & lum -30
                "blue": {"luminance": -15},
            },
            "split_tone": {"shadows_hue": 215, "shadows_sat": 14},
            "vignette": None,
        }
        base_copy = copy.deepcopy(base)
        over_copy = copy.deepcopy(overrides)

        merged = darkroom.merge_recipe(base, overrides)

        # Inputs untouched
        self.assertEqual(base, base_copy)
        self.assertEqual(overrides, over_copy)

        self.assertAlmostEqual(merged["temperature"], -15.0)
        self.assertNotIn("temperature_shift", merged)
        self.assertAlmostEqual(merged["exposure"], 2.0)
        self.assertAlmostEqual(merged["fade"], 0.0)
        self.assertNotIn("grain", merged)
        self.assertNotIn("vignette", merged)
        self.assertEqual(
            merged["hsl"],
            {
                "red": {"hue": -10.0, "luminance": -30.0, "saturation": -25.0},
                "green": {"saturation": -20.0},
                "blue": {"luminance": -15.0},
            },
        )
        self.assertEqual(
            merged["split_tone"],
            {"highlights_hue": 45.0, "highlights_sat": 18.0, "shadows_hue": 215.0, "shadows_sat": 14.0},
        )

        # Validation errors on non-numeric / invalid values
        for bad in (
            {"exposure": "bright"},
            {"exposure": True},
            {"contrast": float("nan")},
            {"shadows": float("inf")},
            {"hsl": "red"},
            {"hsl": {"infrared": {"hue": 10}}},
            {"hsl": {"red": {"hue": "warm"}}},
            {"split_tone": {"highlights_hue": "gold"}},
            {"face_selector": "0"},
            {"protect_skin_in_hsl": "yes"},
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                darkroom.merge_recipe(None, bad)

    def test_analyze_photo_real_backlit_portrait_and_safe_exif(self) -> None:
        t0 = time.perf_counter()
        report = darkroom.analyze_photo(self.portrait_bgr, raw_bytes=self.portrait_raw)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"analyze_photo took {elapsed:.3f}s (>0.5s)")

        # Dimensions
        dims = report["dimensions"]
        self.assertEqual(dims["width"], self.portrait_bgr.shape[1])
        self.assertEqual(dims["height"], self.portrait_bgr.shape[0])
        self.assertGreater(dims["megapixels"], 0.5)

        # Exposure & histogram
        exp = report["exposure"]
        self.assertEqual(len(exp["luma_histogram_16"]), 16)
        self.assertAlmostEqual(sum(exp["luma_histogram_16"]), 1.0, delta=0.02)
        self.assertEqual(set(exp["tone_zones"].keys()), {"blacks", "shadows", "midtones", "highlights", "whites"})
        self.assertAlmostEqual(sum(exp["tone_zones"].values()), 1.0, delta=0.02)
        self.assertLessEqual(exp["p05"], exp["median_luminance"])
        self.assertLessEqual(exp["median_luminance"], exp["p95"])

        # Color
        col = report["color"]
        self.assertGreaterEqual(len(col["dominant_colors"]), 3)
        self.assertAlmostEqual(sum(c["percent"] for c in col["dominant_colors"]), 100.0, delta=1.0)
        for c in col["dominant_colors"]:
            self.assertRegex(c["hex"], r"^#[0-9a-f]{6}$")
        self.assertEqual(set(col["hue_band_presence"].keys()), set(darkroom.HSL_BAND_NAMES))

        # Portrait: must detect the face and identify backlit lighting (face darker than background)
        port = report["portrait"]
        self.assertGreaterEqual(port["faces"], 1)
        subj = port["subjects"][0]
        self.assertEqual(subj["index"], 1)
        self.assertEqual(len(subj["bbox_norm"]), 4)
        self.assertLess(
            subj["face_vs_bg_luma_diff"],
            0.0,
            f"Expected backlit face_vs_bg_luma_diff < 0, got {subj}",
        )
        self.assertTrue(any("backlit" in note.lower() or "face" in note.lower() for note in report["notes"]))

        # Sharpness
        self.assertIn(report["sharpness"]["rating"], ("soft", "moderate", "sharp"))
        self.assertGreater(report["sharpness"]["laplacian_var"], 0.0)

        # Safe EXIF: camera tags extracted, GPS strictly stripped
        im = Image.new("RGB", (64, 64), (100, 120, 140))
        exif = Image.Exif()
        exif[0x010F] = "Fujifilm"
        exif[0x0110] = "X-T5"
        exif[0x0132] = "2026:03:15 17:42:00"
        exif[0x8825] = {1: "N", 2: (37.0, 46.0, 30.0)}  # GPS IFD — must NOT appear
        buf = io.BytesIO()
        im.save(buf, format="JPEG", exif=exif.tobytes())
        raw_exif_jpg = buf.getvalue()
        synth_bgr, _, _ = darkroom.read_image_bytes(raw_exif_jpg)
        exif_report = darkroom.analyze_photo(synth_bgr, raw_bytes=raw_exif_jpg)["exif"]
        self.assertEqual(exif_report.get("make"), "Fujifilm")
        self.assertEqual(exif_report.get("model"), "X-T5")
        self.assertEqual(exif_report.get("date_time"), "2026:03:15 17:42:00")
        for key in exif_report:
            self.assertNotIn("gps", key.lower())
            self.assertNotIn("lat", key.lower())
            self.assertNotIn("lon", key.lower())

    def test_hsl_8_band_isolation_red_burgundy_preserves_white_and_orange_skin(self) -> None:
        # Synthetic 120x360 image with 4 patches (RGB -> stored as BGR):
        # 0: Pure vivid red      RGB(220,  22,  22)  H = 0 deg
        # 1: Orange skin tone    RGB(224, 152,  92)  H = 27.3 deg (near Lightroom orange center 28 deg)
        # 2: Neutral white       RGB(255, 255, 255)  C = 0
        # 3: Neutral mid grey    RGB(128, 128, 128)  C = 0
        canvas = np.zeros((120, 360, 3), dtype=np.uint8)
        red_bgr = np.array([22, 22, 220], dtype=np.uint8)
        skin_bgr = np.array([92, 152, 224], dtype=np.uint8)
        white_bgr = np.array([255, 255, 255], dtype=np.uint8)
        grey_bgr = np.array([128, 128, 128], dtype=np.uint8)

        canvas[:, 0:90] = red_bgr
        canvas[:, 90:180] = skin_bgr
        canvas[:, 180:270] = white_bgr
        canvas[:, 270:360] = grey_bgr

        recipe = {"hsl": {"red": {"hue": -15, "saturation": -25, "luminance": -35}}}
        out = darkroom.develop_image(canvas, recipe)

        # 1. Neutral white & neutral grey must remain 100% untouched (chroma gate = 0)
        self.assertTrue(np.array_equal(out[:, 180:270], canvas[:, 180:270]), "Neutral white shifted!")
        self.assertTrue(np.array_equal(out[:, 270:360], canvas[:, 270:360]), "Neutral grey shifted!")

        # 2. Orange skin patch must remain nearly untouched (raised-cosine window hits 0 at 28 deg)
        skin_after = out[60, 135].astype(np.int32)
        skin_delta = np.abs(skin_after - skin_bgr.astype(np.int32)).max()
        self.assertLessEqual(
            int(skin_delta),
            3,
            f"Orange skin patch drifted too much: before={skin_bgr.tolist()} after={skin_after.tolist()}",
        )

        # 3. Red patch shifts deeply into burgundy (darker, less saturated, cooler crimson blue > green)
        red_after = out[60, 45]  # BGR
        b_out, g_out, r_out = int(red_after[0]), int(red_after[1]), int(red_after[2])
        self.assertLess(r_out, 185, f"Expected deep burgundy red < 185, got RGB=({r_out},{g_out},{b_out})")
        self.assertGreater(r_out, 110, f"Red became too dark/black: RGB=({r_out},{g_out},{b_out})")
        self.assertGreater(b_out, g_out + 4, f"Expected cool burgundy crimson shift (B > G), got RGB=({r_out},{g_out},{b_out})")

    def test_protect_skin_in_hsl_shields_face_during_red_shift(self) -> None:
        preview = darkroom.resize_preview(self.portrait_bgr, 512)
        base_hsl = {"hsl": {"red": {"hue": -60, "saturation": -50, "luminance": -60}}}
        protected = darkroom.develop_image(preview, {**base_hsl, "protect_skin_in_hsl": True})
        unprotected = darkroom.develop_image(preview, {**base_hsl, "protect_skin_in_hsl": False})

        # Measure drift inside detected face bounding box (where cheeks/lips sit)
        subj = darkroom.analyze_photo(preview)["portrait"]["subjects"][0]
        h, w = preview.shape[:2]
        bx, by, bw, bh = subj["bbox_norm"]
        x0, x1 = int(bx * w), int((bx + bw) * w)
        y0, y1 = int(by * h), int((by + bh) * h)

        drift_prot = float(np.abs(protected[y0:y1, x0:x1].astype(np.float32) - preview[y0:y1, x0:x1].astype(np.float32)).mean())
        drift_unprot = float(np.abs(unprotected[y0:y1, x0:x1].astype(np.float32) - preview[y0:y1, x0:x1].astype(np.float32)).mean())
        self.assertLess(
            drift_prot,
            drift_unprot,
            f"protect_skin_in_hsl should reduce face drift: protected={drift_prot:.3f}, unprotected={drift_unprot:.3f}",
        )

    def test_develop_combined_determinism_highlight_rolloff_and_face_lift(self) -> None:
        preview = darkroom.resize_preview(self.portrait_bgr, 1024)
        recipe = {
            "exposure": 0.25,
            "contrast": 14,
            "highlights": -30,
            "shadows": 28,
            "whites": 6,
            "blacks": -8,
            "fade": 12,
            "temperature_shift": 180,
            "tint": 4,
            "vibrance": 15,
            "saturation": -4,
            "hsl": {
                "orange": {"luminance": 8, "saturation": -5},
                "yellow": {"hue": -12, "saturation": -18},
            },
            "split_tone": {
                "highlights_hue": 42,
                "highlights_sat": 14,
                "shadows_hue": 212,
                "shadows_sat": 12,
            },
            "clarity": 12,
            "texture": 10,
            "sharpen": 18,
            "vignette": -18,
            "face_brighten": 0.50,
            "face_warmth": 0.08,
            "background_exposure": -0.15,
            "grain": 16,
        }

        out1 = darkroom.develop_image(preview, recipe)
        out2 = darkroom.develop_image(preview, recipe)
        self.assertTrue(np.array_equal(out1, out2), "develop_image is not deterministic!")

        # Verify face brightness actually increased vs original
        before_skin = darkroom.analyze_photo(preview)["portrait"]["subjects"][0]["skin_luminance"]
        after_skin = darkroom.analyze_photo(out1)["portrait"]["subjects"][0]["skin_luminance"]
        self.assertGreater(
            after_skin,
            before_skin + 0.04,
            f"Expected face skin_luminance to rise: before={before_skin}, after={after_skin}",
        )

        # Verify exposure highlight shoulder roll-off prevents flat clipping on bright gradient
        ramp_vals = np.linspace(180, 252, 73, dtype=np.uint8)
        ramp = np.repeat(ramp_vals[None, :, None], 32, axis=0)
        ramp = np.repeat(ramp, 3, axis=2)
        lifted = darkroom.develop_image(ramp, {"exposure": 1.0})
        row = lifted[16, :, 0].astype(np.int32)
        # Strictly non-decreasing and retains tonal separation near top end (not all slammed to 255)
        self.assertTrue(np.all(np.diff(row) >= 0), "Exposure shoulder violated monotonicity")
        self.assertLess(int(row[-1]), 254, "Shoulder should roll off highlights below hard clip 255")
        self.assertGreater(int(row[-1] - row[30]), 5, "Highlights lost tonal gradient")

    def test_contact_sheet_4_variants_on_real_portrait_and_benchmark(self) -> None:
        preview = darkroom.resize_preview(self.portrait_bgr, 1024)

        styles: list[tuple[str, dict]] = [
            (
                "1 · Warm Editorial Film",
                {
                    "exposure": 0.12,
                    "highlights": -32,
                    "shadows": 28,
                    "contrast": 10,
                    "fade": 14,
                    "temperature_shift": 220,
                    "tint": 4,
                    "vibrance": 14,
                    "hsl": {"yellow": {"hue": -10, "saturation": -15}, "orange": {"luminance": 6}},
                    "split_tone": {"highlights_hue": 42, "highlights_sat": 12, "shadows_hue": 205, "shadows_sat": 8},
                    "clarity": 8,
                    "sharpen": 14,
                    "vignette": -14,
                    "face_brighten": 0.48,
                    "face_warmth": 0.08,
                    "grain": 18,
                },
            ),
            (
                "2 · Crisp Magazine Neutral",
                {
                    "exposure": 0.10,
                    "highlights": -38,
                    "shadows": 32,
                    "whites": 10,
                    "blacks": -10,
                    "contrast": 16,
                    "temperature_shift": -200,
                    "tint": 2,
                    "vibrance": 10,
                    "saturation": -4,
                    "hsl": {"orange": {"luminance": 10, "saturation": -8}, "yellow": {"saturation": -22}},
                    "clarity": 14,
                    "texture": 10,
                    "sharpen": 22,
                    "vignette": -10,
                    "face_brighten": 0.52,
                    "face_warmth": -0.02,
                    "background_exposure": -0.18,
                },
            ),
            (
                "3 · Golden Hour Cinema",
                {
                    "exposure": 0.05,
                    "highlights": -24,
                    "shadows": 18,
                    "contrast": 22,
                    "blacks": -12,
                    "temperature_shift": 340,
                    "vibrance": 18,
                    "hsl": {"orange": {"hue": -4, "saturation": 8, "luminance": 6}, "blue": {"saturation": 20}},
                    "split_tone": {"highlights_hue": 38, "highlights_sat": 22, "shadows_hue": 208, "shadows_sat": 20},
                    "clarity": 15,
                    "vignette": -26,
                    "face_brighten": 0.45,
                    "face_warmth": 0.12,
                    "background_exposure": -0.12,
                    "grain": 14,
                },
            ),
            (
                "4 · Moody Tokyo Matte",
                {
                    "exposure": -0.05,
                    "highlights": -42,
                    "shadows": 22,
                    "contrast": 12,
                    "fade": 28,
                    "temperature_shift": -320,
                    "tint": -6,
                    "saturation": -16,
                    "vibrance": 12,
                    "hsl": {"yellow": {"hue": -15, "saturation": -30}, "orange": {"saturation": -12, "luminance": 8}},
                    "split_tone": {"highlights_hue": 48, "highlights_sat": 8, "shadows_hue": 195, "shadows_sat": 22},
                    "clarity": 10,
                    "vignette": -22,
                    "face_brighten": 0.46,
                    "face_warmth": 0.04,
                    "grain": 24,
                },
            ),
        ]

        t0 = time.perf_counter()
        panels: list[tuple[str, np.ndarray]] = [("Original", preview)]
        for label, recipe in styles:
            graded = darkroom.develop_image(preview, recipe)
            panels.append((label, graded))
        t_develop = time.perf_counter() - t0

        t1 = time.perf_counter()
        sheet_bytes = darkroom.render_contact_sheet(panels, max_cell_side=768)
        t_sheet = time.perf_counter() - t1

        self.assertGreater(len(sheet_bytes), 50_000)
        sheet_bgr, _, _ = darkroom.read_image_bytes(sheet_bytes)
        self.assertGreater(sheet_bgr.shape[1], 1200)
        self.assertGreater(sheet_bgr.shape[0], 1000)

        os.makedirs(os.path.dirname(CONTACT_SHEET_OUT), exist_ok=True)
        with open(CONTACT_SHEET_OUT, "wb") as f:
            f.write(sheet_bytes)
        self.assertTrue(os.path.isfile(CONTACT_SHEET_OUT))

        print(
            f"\n[benchmark] 4 variants @ {preview.shape[1]}x{preview.shape[0]}: "
            f"{t_develop:.3f}s ({t_develop / 4:.3f}s/variant), "
            f"contact sheet render: {t_sheet:.3f}s, "
            f"total: {t_develop + t_sheet:.3f}s, "
            f"sheet={sheet_bgr.shape[1]}x{sheet_bgr.shape[0]} ({len(sheet_bytes) // 1024} KB)"
        )

    def test_four_portrait_panels_use_4x1_horizontal_strip_and_dark_hair_stays_neutral(self) -> None:
        # 1. 4 portrait panels (2:3) -> 4x1 wide horizontal strip; 4 landscape panels -> 2x2 grid.
        portrait_tile = np.full((300, 200, 3), (80, 90, 100), dtype=np.uint8)
        sheet_p, _, _ = darkroom.read_image_bytes(
            darkroom.render_contact_sheet([(f"{i} · Look", portrait_tile) for i in range(1, 5)], max_cell_side=360)
        )
        self.assertGreater(sheet_p.shape[1], sheet_p.shape[0] * 2.0, f"Expected 4x1 strip, got {sheet_p.shape}")

        landscape_tile = np.full((200, 300, 3), (80, 90, 100), dtype=np.uint8)
        sheet_l, _, _ = darkroom.read_image_bytes(
            darkroom.render_contact_sheet([(f"{i} · Look", landscape_tile) for i in range(1, 5)], max_cell_side=360)
        )
        self.assertLess(sheet_l.shape[1], sheet_l.shape[0] * 1.8, f"Expected 2x2 grid, got {sheet_l.shape}")

        # 2. Deep dark neutral hair pixels stay clean without strong cyan/green cast under cool WB + blue shadows.
        hair = np.full((64, 64, 3), (28, 28, 28), dtype=np.uint8)
        graded = darkroom.develop_image(
            hair,
            {
                "temperature": -35,
                "split_tone": {"shadows_hue": 210, "shadows_sat": 14},
            },
        )
        b_mean, g_mean, r_mean = [float(graded[..., c].mean()) for c in range(3)]
        self.assertLess(g_mean - r_mean, 4.0, f"Green/cyan cast too strong on dark hair: BGR=({b_mean:.1f},{g_mean:.1f},{r_mean:.1f})")


if __name__ == "__main__":
    unittest.main()
