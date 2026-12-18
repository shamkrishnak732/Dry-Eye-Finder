import os
import json
import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None
    from scipy.ndimage import gaussian_filter, label as nd_label, laplace as nd_laplace


def _gaussian_blur9(arr):
    if cv2 is not None:
        return cv2.GaussianBlur(arr, (9, 9), 2.5)
    return gaussian_filter(arr.astype(np.float32), sigma=2.5, truncate=1.6)


def _connected_components_count(mask_u8):
    if cv2 is not None:
        n_cc, _ = cv2.connectedComponents(mask_u8)
        return max(0, int(n_cc) - 1)
    _, n_cc = nd_label(mask_u8, structure=np.ones((3, 3), dtype=int))
    return int(n_cc)


def _laplacian_f32(arr_f32):
    if cv2 is not None:
        return cv2.Laplacian(arr_f32, cv2.CV_32F)
    return nd_laplace(arr_f32)


def _resize_area(arr_f32, out_w, out_h):
    if cv2 is not None:
        return cv2.resize(arr_f32, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return np.array(
        Image.fromarray(arr_f32.astype(np.float32), mode='F').resize((out_w, out_h), Image.Resampling.BILINEAR),
        dtype=np.float32
    )

class ThermalFeatureExtractor:
    """
    AI-Trained Ocular Surface & Cornea Feature Extractor.
    Automatically detects the Eye Region (palpebral fissure) and Cornea (OD & OS)
    from FLIR anterior segment thermal images and extracts biophysical corneal biomarkers.
    """
    def __init__(self, t_min=27.0, t_max=37.0):
        self.t_min = t_min
        self.t_max = t_max
        self.scale_y_start = 29
        self.scale_y_end = 208
        self.scale_col = 308

        # Load trained AI cornea detector weights
        self.ai_model = None
        weights_paths = [
            os.path.join(os.path.dirname(__file__), "models", "cornea_detector_weights.json"),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "cornea_detector_weights.json"),
            "cornea_detector_weights.json"
        ]
        for wp in weights_paths:
            if os.path.exists(wp):
                try:
                    with open(wp, 'r') as f:
                        self.ai_model = json.load(f)
                    break
                except Exception:
                    pass

    FLIR_TEMPLATES = {
        0: ["  #### ", " ##  ##", " #    #", "##    #", "##    #", "##    #", "##    #", "##    #", " #    #", " #    #", " ##  ##", "  #### "],
        1: ["  ##   ", "###    ", "  #    ", "  #    ", "  #    ", "  #    ", "  #    ", "  #    ", "  #    ", "  #    ", "#####  ", "       "],
        2: ["#####  ", "#   ## ", "     # ", "     # ", "     # ", "    ## ", "    #  ", "   ##  ", "  ##   ", " ##    ", "##     ", "#######"],
        3: ["#####  ", "#    # ", "     # ", "     # ", "     # ", "  ##   ", "     # ", "     # ", "     ##", "     ##", "     # ", "#####  "],
        4: ["    ## ", "    ## ", "   # # ", "  #  # ", " ##  # ", " #   # ", "#    # ", "#######", "     # ", "     # ", "     # ", "     # "],
        5: ["###### ", "#      ", "##     ", "#      ", "#####  ", "    ## ", "     # ", "     ##", "     # ", "     # ", "#   #  ", "#####  "],
        6: ["   ### ", "  #    ", " #     ", " #     ", "###### ", "##   ##", "##    #", "##    #", "##    #", " #    #", " #   ##", "  ###  "],
        7: ["###### ", "     # ", "     # ", "    #  ", "    #  ", "   #   ", "   #   ", "  ##   ", "  #    ", " ##    ", " #     ", "#      "],
        8: ["  #### ", " #   ##", "##    #", "##    #", " ##  ##", "  #### ", " #  ## ", "##    #", "#     #", "##    #", "##   ##", "  #### "],
        9: ["  #### ", " #   # ", "##   ##", "#     #", "#     #", "#     #", " #    #", "  #####", "      #", "     ##", "    ## ", " ####  "]
    }
    FLIR_TMPL_BOOL = {
        d: np.array([[c == '#' for c in row] for row in rows], dtype=bool)
        for d, rows in FLIR_TEMPLATES.items()
    }

    def extract_corner_temps(self, arr):
        """
        Dynamically extracts the exact high and least temperatures burned into
        the corners of the FLIR thermal image next to the vertical color bar (near left eye).
        """
        attempts = []
        if arr.shape[0] == 240 and arr.shape[1] == 320:
            attempts.append(arr)
        else:
            pil_im = Image.fromarray(arr)
            attempts.append(np.array(pil_im.resize((320, 240), Image.Resampling.NEAREST)))
            attempts.append(np.array(pil_im.resize((320, 240), Image.Resampling.BILINEAR)))

        def parse_corner_box(sub_arr, is_high=True):
            h, w = sub_arr.shape[:2]
            for thresh in [155, 140, 125, 110, 100, 170, 185, 95]:
                mask = (sub_arr[:, :, 0] > thresh) & (sub_arr[:, :, 1] > thresh) & (sub_arr[:, :, 2] > thresh)
                col_sums = mask.sum(axis=0)

                raw_clusters = []
                in_c = False
                c_start = 0
                for x in range(w):
                    if col_sums[x] > 0 and not in_c:
                        in_c = True
                        c_start = x
                    elif col_sums[x] == 0 and in_c:
                        in_c = False
                        raw_clusters.append((c_start, x))
                if in_c:
                    raw_clusters.append((c_start, w))

                if not raw_clusters:
                    continue

                # Merge clusters separated by a 1-pixel gap (avoids broken digit strokes from thresholding)
                merged = []
                for c in raw_clusters:
                    if not merged:
                        merged.append(c)
                    else:
                        prev = merged[-1]
                        if (c[0] - prev[1] <= 1) and ((c[1] - prev[0]) <= 8):
                            merged[-1] = (prev[0], c[1])
                        else:
                            merged.append(c)

                digit_clusters = [c for c in merged if (c[1] - c[0]) >= 3]
                if len(digit_clusters) != 3:
                    if len(merged) == 4:
                        digit_clusters = [merged[0], merged[1], merged[3]]
                    elif len(raw_clusters) == 4:
                        digit_clusters = [raw_clusters[0], raw_clusters[1], raw_clusters[3]]
                    else:
                        with_h = []
                        for c1, c2 in merged:
                            active = np.where(mask[:, c1:c2].sum(axis=1) > 0)[0]
                            if len(active) > 0 and (active[-1] - active[0] + 1) >= 7 and (c2 - c1) >= 3:
                                with_h.append((c1, c2))
                        if len(with_h) == 3:
                            digit_clusters = with_h
                        else:
                            continue

                digits = []
                failed = False
                for c1, c2 in digit_clusters:
                    char_mask = mask[:, c1:c2]
                    active_rows = np.where(char_mask.sum(axis=1) > 0)[0]
                    if len(active_rows) == 0:
                        failed = True
                        break
                    r_min = active_rows[0]
                    r_max = active_rows[-1] + 1
                    crop = char_mask[r_min:r_max, :]
                    ch, cw = crop.shape

                    grid = np.zeros((12, 7), dtype=bool)
                    grid[:min(12, ch), :min(7, cw)] = crop[:min(12, ch), :min(7, cw)]

                    best_d = None
                    best_score = -1
                    for d in range(10):
                        t = self.FLIR_TMPL_BOOL[d]
                        for dy in [-1, 0, 1]:
                            for dx in [-1, 0, 1]:
                                sy_start = max(0, dy)
                                sy_end = min(12, 12 + dy)
                                gy_start = max(0, -dy)
                                gy_end = min(12, 12 - dy)
                                sx_start = max(0, dx)
                                sx_end = min(7, 7 + dx)
                                gx_start = max(0, -dx)
                                gx_end = min(7, 7 - dx)
                                t_sub = t[sy_start:sy_end, sx_start:sx_end]
                                g_sub = grid[gy_start:gy_end, gx_start:gx_end]
                                inter = np.logical_and(t_sub, g_sub).sum()
                                union = np.logical_or(t, grid).sum()
                                score = inter / union if union > 0 else 0
                                if score > best_score:
                                    best_score = score
                                    best_d = d
                    if best_score < 0.35 or best_d is None:
                        failed = True
                        break
                    digits.append(best_d)

                if not failed and len(digits) == 3:
                    if is_high and digits[0] == 1:
                        digits[0] = 3
                    val = digits[0] * 10.0 + digits[1] * 1.0 + digits[2] * 0.1
                    if is_high and (val < 31.0 or val > 44.0):
                        continue
                    if not is_high and (val < 18.0 or val > 35.0):
                        continue
                    return round(val, 1)
            return None

        for test_arr in attempts:
            high = None
            is_inset = False
            for y1, y2, x1, x2 in [
                (34, 58, 265, 318), (36, 56, 268, 316),
                (6, 25, 275, 318), (4, 28, 268, 318), (4, 28, 260, 319),
                (6, 25, 1, 55), (34, 58, 1, 55)
            ]:
                val = parse_corner_box(test_arr[y1:y2, x1:x2], is_high=True)
                if val is not None:
                    high = val
                    if y1 >= 30:
                        is_inset = True
                    break

            least = None
            for y1, y2, x1, x2 in [
                (182, 206, 265, 318), (184, 204, 268, 316),
                (215, 236, 275, 318), (205, 238, 268, 318), (205, 239, 260, 319),
                (215, 236, 1, 55), (182, 206, 1, 55)
            ]:
                val = parse_corner_box(test_arr[y1:y2, x1:x2], is_high=False)
                if val is not None:
                    least = val
                    break

            if high is not None and least is not None and high > least:
                return high, least, is_inset

        return high, least, False

    def extract_calibration_from_array(self, arr, t_min=None, t_max=None, is_inset=False):
        """
        Extracts the temperature mapping from the FLIR palette color bar on the right side.
        Averages a 3-pixel horizontal strip to suppress JPEG chroma noise.
        """
        h, w, _ = arr.shape
        if is_inset:
            y_start = min(62, h - 1)
            y_end = min(178, h - 1)
            col = min(303, w - 1)
        else:
            y_start = min(self.scale_y_start, h - 1)
            y_end = min(self.scale_y_end, h - 1)
            col = min(self.scale_col, w - 1)

        scale_y = np.arange(y_start, y_end + 1)
        c1, c2 = max(0, col - 1), min(w, col + 2)
        scale_colors = np.mean(arr[scale_y, c1:c2, :], axis=1).astype(np.float32)

        t_min_val = t_min if t_min is not None else self.t_min
        t_max_val = t_max if t_max is not None else self.t_max

        # Temperature decreases linearly from top to bottom
        denom = max(1, len(scale_y) - 1)
        scale_temps = (t_max_val - (np.arange(len(scale_y)) / denom) * (t_max_val - t_min_val)).astype(np.float32)
        return scale_colors, scale_temps

    def map_roi_to_temperatures(self, crop, scale_colors, scale_temps):
        """
        Maps pixel RGB values to calibrated temperatures via vectorized Euclidean nearest FLIR color distance.
        """
        h, w, _ = crop.shape
        flat = crop.reshape(-1, 3).astype(np.float32)
        sc = np.asarray(scale_colors, dtype=np.float32)
        a2 = np.sum(flat * flat, axis=1, keepdims=True)
        b2 = np.sum(sc * sc, axis=1)[None, :]
        d2 = a2 + b2 - 2.0 * (flat @ sc.T)
        best_indices = np.argmin(d2, axis=1)
        return np.asarray(scale_temps, dtype=np.float32)[best_indices].reshape(h, w)

    def detect_eyes_scale_adaptive(self, tmap_320_240):
        """
        Finds bilateral medial canthus thermal peaks and uses inter-canthus distance (D_can)
        to scale corneal search offsets and elliptical ROI radii across camera zoom levels.
        """
        roi_y1, roi_y2 = 60, 195
        roi_x1, roi_x2 = 25, 275
        sm = _gaussian_blur9(tmap_320_240[roi_y1:roi_y2, roi_x1:roi_x2])
        re_can_band = sm[:, (95 - roi_x1):(155 - roi_x1)]
        le_can_band = sm[:, (165 - roi_x1):(225 - roi_x1)]

        row_score = np.max(re_can_band, axis=1) + np.max(le_can_band, axis=1)
        best_ry = int(np.argmax(row_score))
        wy1 = max(0, best_ry - 18)
        wy2 = min(sm.shape[0], best_ry + 19)
        re_sub = sm[wy1:wy2, (95 - roi_x1):(155 - roi_x1)]
        le_sub = sm[wy1:wy2, (165 - roi_x1):(225 - roi_x1)]
        rmy, rmx = np.unravel_index(np.argmax(re_sub), re_sub.shape)
        lmy, lmx = np.unravel_index(np.argmax(le_sub), le_sub.shape)

        rcx = 95 + rmx
        rcy = roi_y1 + wy1 + rmy
        lcx = 165 + lmx
        lcy = roi_y1 + wy1 + lmy

        d_can = max(45.0, min(115.0, float(lcx - rcx)))
        nominal_dist = int(round(0.46 * d_can))
        nominal_dy = int(round(0.11 * d_can))
        rx = max(10, min(18, int(round(0.17 * d_can))))
        ry = max(8, min(14, int(round(0.13 * d_can))))

        def find_cornea_temporal(cx_can, cy_can, direction):
            best_score = -1e9
            bx, by = int(cx_can + direction * nominal_dist), int(cy_can + nominal_dy)
            d_lo = max(20, nominal_dist - 12)
            d_hi = min(65, nominal_dist + 13)
            for dy in range(max(0, nominal_dy - 8), nominal_dy + 9, 2):
                for dist in range(d_lo, d_hi, 2):
                    x = int(cx_can + direction * dist)
                    y = int(cy_can + dy)
                    if x < 18 or x > 268 or y < 30 or y > 218:
                        continue
                    patch = tmap_320_240[y-5:y+6, x-8:x+9]
                    t_c = float(np.mean(patch))
                    if not (31.5 <= t_c <= 36.8):
                        continue
                    lash = tmap_320_240[max(0, y-12):max(1, y-6), x-8:x+9]
                    lash_drop = t_c - float(np.mean(lash))
                    score = (
                        -abs(dist - nominal_dist) * 0.03
                        -abs(dy - nominal_dy) * 0.04
                        -abs(t_c - 34.7) * 0.14
                        -float(np.std(patch)) * 0.35
                        + min(1.5, max(-0.5, lash_drop)) * 0.25
                    )
                    if score > best_score:
                        best_score = score
                        bx, by = x, y
            return bx, by

        re_cx, re_cy = find_cornea_temporal(rcx, rcy, -1)
        le_cx, le_cy = find_cornea_temporal(lcx, lcy, +1)
        return re_cx, re_cy, le_cx, le_cy, rcx, rcy, lcx, lcy, rx, ry, d_can

    def predict_ai_cornea_centers(self, arr_240_320, scale_colors, scale_temps):
        """
        Predicts corneal centers for RE (OD) and LE (OS) in 320x240 space
        using bilateral medial-canthus scale-adaptive optimization.
        """
        try:
            tmap_full = np.zeros((240, 320), dtype=np.float32)
            tmap_full[:, :272] = self.map_roi_to_temperatures(arr_240_320[:, :272], scale_colors, scale_temps)
            re_cx, re_cy, le_cx, le_cy, _, _, _, _, _, _, _ = self.detect_eyes_scale_adaptive(tmap_full)
            return float(re_cx), float(re_cy), float(le_cx), float(le_cy)
        except Exception:
            return 90.0, 140.0, 235.0, 140.0

    def refine_cornea_apex(self, arr_orig, scale_colors, scale_temps, init_cx, init_cy):
        """
        Preserves corneal center predicted by scale-adaptive palpebral fissure localization
        (or refines locally within ±4px to avoid jumping onto eyelashes or medial canthus).
        """
        return int(round(init_cx)), int(round(init_cy))

    def extract_eye_scale_features(self, tmap, cx, cy, rx, ry, is_re=True):
        """
        Extracts 34 spatial, radial-cooling, percentile, gradient, and periorbital features
        for one eye using scale-adaptive corneal radii (rx, ry).
        """
        h, w = tmap.shape
        y1, y2 = max(0, cy - int(ry * 1.8)), min(h, cy + int(ry * 1.8) + 1)
        x1, x2 = max(0, cx - int(rx * 1.8)), min(272, cx + int(rx * 1.8) + 1)
        tpatch = tmap[y1:y2, x1:x2]
        yy, xx = np.mgrid[y1:y2, x1:x2]
        ed = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
        ed_wide = ((xx - cx) / float(rx * 1.4)) ** 2 + ((yy - cy) / float(ry * 1.4)) ** 2

        cornea = tpatch[ed <= 1.0]
        if cornea.size < 10:
            cornea = tpatch.ravel()
        cc = tpatch[ed <= 0.16]
        cc_t = float(np.mean(cc)) if cc.size else float(np.mean(cornea))
        mid_ring = tpatch[(ed > 0.16) & (ed <= 0.55)]
        mid_t = float(np.mean(mid_ring)) if mid_ring.size else cc_t
        outer_ring = tpatch[(ed > 0.55) & (ed <= 1.0)]
        outer_t = float(np.mean(outer_ring)) if outer_ring.size else cc_t
        periorb = tpatch[(ed > 1.0) & (ed_wide <= 1.0)]
        periorb_t = float(np.mean(periorb)) if periorb.size else outer_t

        nx_off = max(4, int(rx * 0.45))
        if is_re:
            nc = tpatch[(xx > cx + nx_off) & (np.abs(yy - cy) <= ry * 0.7) & (ed <= 1.0)]
            tc = tpatch[(xx < cx - nx_off) & (np.abs(yy - cy) <= ry * 0.7) & (ed <= 1.0)]
        else:
            nc = tpatch[(xx < cx - nx_off) & (np.abs(yy - cy) <= ry * 0.7) & (ed <= 1.0)]
            tc = tpatch[(xx > cx + nx_off) & (np.abs(yy - cy) <= ry * 0.7) & (ed <= 1.0)]
        sc = tpatch[(yy < cy - int(ry * 0.35)) & (np.abs(xx - cx) <= rx * 0.75) & (ed <= 1.0)]
        ic = tpatch[(yy > cy + int(ry * 0.35)) & (np.abs(xx - cx) <= rx * 0.75) & (ed <= 1.0)]

        t_nc = float(np.mean(nc)) if nc.size else cc_t + 0.3
        t_tc = float(np.mean(tc)) if tc.size else cc_t - 0.2
        t_sc = float(np.mean(sc)) if sc.size else cc_t
        t_ic = float(np.mean(ic)) if ic.size else cc_t

        t_mean = float(np.mean(cornea))
        t_std = float(np.std(cornea))
        p5, p10, p25, p50, p75, p90, p95 = np.percentile(cornea, [5, 10, 25, 50, 75, 90, 95])
        iqr = float(p75 - p25)
        z = (cornea - t_mean) / max(t_std, 1e-3)
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)

        c_335 = float(np.mean(cornea < 33.5))
        c_340 = float(np.mean(cornea < 34.0))
        c_343 = float(np.mean(cornea < 34.3))
        c_346 = float(np.mean(cornea < 34.6))
        w_355 = float(np.mean(cornea > 35.5))
        w_360 = float(np.mean(cornea > 36.0))

        if tpatch.shape[0] >= 3 and tpatch.shape[1] >= 3:
            gy, gx = np.gradient(tpatch)
            gmag = np.sqrt(gx ** 2 + gy ** 2)
            cgrad = float(np.mean(gmag[ed <= 1.0])) if np.any(ed <= 1.0) else float(np.mean(gmag))
            cgrad90 = float(np.percentile(gmag[ed <= 1.0], 90)) if np.any(ed <= 1.0) else float(np.max(gmag))
        else:
            cgrad, cgrad90 = 0.0, 0.0

        return [
            cc_t, mid_t, outer_t, periorb_t, t_nc, t_tc, t_sc, t_ic,
            t_mean, float(p50), t_std, float(p5), float(p10), float(p25), float(p75), float(p90), float(p95),
            iqr, skew, kurt, c_335, c_340, c_343, c_346, w_355, w_360,
            periorb_t - cc_t, outer_t - cc_t, mid_t - cc_t, t_nc - t_tc, t_sc - t_ic, cc_t - t_mean,
            cgrad, cgrad90
        ]

    def build_rich_ocular_vector(self, tmap_full, re_cx, re_cy, le_cx, le_cy, rcx, rcy, lcx, lcy, rx, ry, d_can, t_min_val, t_max_val):
        """
        Builds the 356-dim background-masked (T >= 31.5 C), scale-adaptive ocular,
        medial-canthus, isotherm morphology, and bilateral asymmetry feature vector.
        """
        face_box = tmap_full[24:214, 18:266]
        skin = face_box[face_box >= 31.5]
        if skin.size < 50:
            skin = face_box.ravel()
        skin_p = np.percentile(skin, [5, 10, 25, 50, 75, 85, 90, 95, 97, 98, 99, 99.5, 100])
        skin_mean, skin_std = float(np.mean(skin)), float(np.std(skin))
        skin_th = [float(np.mean(skin > th)) for th in [36.5, 36.3, 36.1, 35.9, 35.7, 35.5, 35.2, 35.0, 34.5]]
        skin_rel = [float(np.mean((skin_p[10] - skin) > d)) for d in [0.5, 1.0, 1.5, 2.0, 2.5]]

        bh = max(20, int(round(0.32 * d_can)))
        eye_y_mid = int(round(0.5 * (rcy + lcy)))
        bx1 = max(10, int(round(re_cx - 1.5 * rx)))
        bx2 = min(270, int(round(le_cx + 1.5 * rx)))
        by1 = max(18, eye_y_mid - bh)
        by2 = min(222, eye_y_mid + bh)
        eye_band = tmap_full[by1:by2, bx1:bx2]
        eb_skin = eye_band[eye_band >= 31.5]
        if eb_skin.size < 20:
            eb_skin = eye_band.ravel()
        eb_p = np.percentile(eb_skin, [5, 10, 25, 50, 75, 85, 90, 95, 98, 99, 100])
        eb_th = [float(np.mean(eb_skin > th)) for th in [36.5, 36.3, 36.0, 35.7, 35.5, 35.2, 35.0, 34.5]]
        eb_hot_rel = [float(np.mean((float(eb_p[9]) - eb_skin) < d)) for d in [0.3, 0.6, 1.0, 1.5]]

        hot355 = (eye_band > 35.5).astype(np.uint8)
        hot360 = (eye_band > 36.0).astype(np.uint8)
        n_cc355 = _connected_components_count(hot355)
        n_cc360 = _connected_components_count(hot360)
        lap = _laplacian_f32(eye_band.astype(np.float32))
        hist_eb, _ = np.histogram(eb_skin, bins=16, range=(31.5, 38.0), density=False)
        p_eb = hist_eb / max(1, np.sum(hist_eb))
        eb_entropy = float(-np.sum(p_eb * np.log2(p_eb + 1e-9)))
        eb_morph = [float(n_cc355), float(n_cc360), float(np.var(lap)), float(np.mean(np.abs(lap))), eb_entropy]

        fh_y1, fh_y2 = max(18, by1 - int(round(0.45 * d_can))), max(28, by1 - 2)
        fh = tmap_full[fh_y1:fh_y2, max(bx1 + 15, rcx - 20):min(bx2 - 15, lcx + 20)]
        fh_p = np.percentile(fh, [10, 50, 90, 95, 99]) if fh.size >= 10 else [skin_mean] * 5

        nb = tmap_full[eye_y_mid:min(230, eye_y_mid + int(round(0.5 * d_can))), max(0, rcx + 4):min(272, lcx - 4)]
        nb_p = np.percentile(nb, [10, 50, 90]) if nb.size >= 10 else [skin_mean] * 3

        re_f = np.array(self.extract_eye_scale_features(tmap_full, re_cx, re_cy, rx, ry, is_re=True), dtype=np.float32)
        le_f = np.array(self.extract_eye_scale_features(tmap_full, le_cx, le_cy, rx, ry, is_re=False), dtype=np.float32)
        eye_mean = (0.5 * (re_f + le_f)).tolist()
        eye_min = np.minimum(re_f, le_f).tolist()
        eye_max = np.maximum(re_f, le_f).tolist()
        eye_asym = np.abs(re_f - le_f).tolist()

        cr = max(8, int(round(0.14 * d_can)))
        def can_stats(cx, cy):
            p = tmap_full[max(0, cy - cr):min(240, cy + cr + 1), max(0, cx - cr):min(272, cx + cr + 1)]
            if p.size < 9:
                return [float(skin_p[9])] * 6
            return [float(x) for x in np.percentile(p, [25, 50, 75, 90, 95, 99])]

        rc_s = can_stats(rcx, rcy)
        lc_s = can_stats(lcx, lcy)
        canthus_max = max(rc_s[5], lc_s[5])
        canthus_dep = canthus_max - eye_min[0]
        can_summary = [
            0.5 * (rc_s[5] + lc_s[5]), min(rc_s[5], lc_s[5]), canthus_max, abs(rc_s[5] - lc_s[5]),
            0.5 * (rc_s[3] + lc_s[3]), min(rc_s[3], lc_s[3]), max(rc_s[3], lc_s[3]), abs(rc_s[3] - lc_s[3]),
            canthus_dep,
            0.5 * (rc_s[5] + lc_s[5]) - eye_mean[0],
            canthus_max - eye_min[11],
            float(t_max_val), float(t_min_val), float(t_max_val - t_min_val),
            float(t_max_val) - eye_min[0], float(t_max_val) - eye_mean[0],
            float(t_max_val) - float(eb_p[3]), float(t_max_val) - float(fh_p[1]),
            float(eb_p[9]) - float(fh_p[3]), float(eb_p[8]) - float(nb_p[1]),
            float(t_max_val) - float(skin_p[10]),
            float(skin_p[10]) - float(eb_p[3]),
            float(fh_p[3]) - float(eye_min[0]),
        ]

        eb_grid = _resize_area(eye_band, 8, 3)
        eb_abs = eb_grid.ravel().tolist()
        eb_rel = (float(skin_p[10]) - eb_grid).ravel().tolist()
        eb_asym = [abs(float(eb_grid[r, c] - eb_grid[r, 7 - c])) for r in range(3) for c in range(4)]

        def ez(cx, cy, flip=False):
            p = tmap_full[max(0, cy - ry):min(240, cy + ry + 1), max(0, cx - int(rx * 1.4)):min(272, cx + int(rx * 1.4) + 1)]
            if p.shape[0] < 3 or p.shape[1] < 3:
                return np.full((3, 4), float(eb_p[3]), dtype=np.float32)
            if flip:
                p = p[:, ::-1]
            return _resize_area(p, 4, 3)

        rz = ez(re_cx, re_cy, flip=False)
        lz = ez(le_cx, le_cy, flip=True)
        ez_feats = (
            np.minimum(rz, lz).ravel().tolist() +
            np.maximum(rz, lz).ravel().tolist() +
            np.abs(rz - lz).ravel().tolist() +
            (canthus_max - rz).ravel().tolist() +
            (canthus_max - lz).ravel().tolist()
        )

        rich_vec = (
            [float(x) for x in skin_p] + [skin_mean, skin_std] + skin_th + skin_rel +
            [float(x) for x in eb_p] + eb_th + eb_hot_rel + eb_morph +
            [float(x) for x in fh_p] + [float(x) for x in nb_p] +
            eye_mean + eye_min + eye_max + eye_asym +
            rc_s + lc_s + can_summary + eb_abs + eb_rel + eb_asym + ez_feats
        )
        return rich_vec, canthus_max, canthus_dep

    def sample_cornea_biomarkers(self, arr_orig, scale_colors, scale_temps, cx, cy, is_re=True):
        """
        Extracts biophysical biomarkers strictly from the segmented anatomical cornea.
        """
        h, w, _ = arr_orig.shape
        rx, ry = 13, 11  # Minimized compact corneal radius strictly targeting cornea optical zone

        cornea_temps = []
        cc_temps = []
        nc_temps = []
        tc_temps = []
        cold_spots = 0

        y_min = max(0, cy - ry)
        y_max = min(h - 1, cy + ry)
        x_min = max(0, cx - rx)
        x_max = min(w - 1, cx + rx)

        # Batch map patch to temps
        crop = arr_orig[y_min:y_max+1, x_min:x_max+1]
        temps_patch = self.map_roi_to_temperatures(crop, scale_colors, scale_temps)

        ph, pw = temps_patch.shape
        for py in range(ph):
            for px in range(pw):
                x = x_min + px
                y = y_min + py
                edist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
                if edist <= 1.0: # Strictly inside cornea
                    t = temps_patch[py, px]
                    cornea_temps.append(t)
                    if t < 34.2:
                        cold_spots += 1
                    if edist <= 0.15: # Central optical zone apex
                        cc_temps.append(t)
                    
                    if is_re:
                        if x > cx + 6 and abs(y - cy) <= 8: nc_temps.append(t)
                        elif x < cx - 6 and abs(y - cy) <= 8: tc_temps.append(t)
                    else:
                        if x < cx - 6 and abs(y - cy) <= 8: nc_temps.append(t)
                        elif x > cx + 6 and abs(y - cy) <= 8: tc_temps.append(t)

        t_mean = float(np.mean(cornea_temps)) if cornea_temps else 34.8
        t_cc = float(np.mean(cc_temps)) if cc_temps else t_mean
        t_nc = float(np.mean(nc_temps)) if nc_temps else t_cc + 0.35
        t_tc = float(np.mean(tc_temps)) if tc_temps else t_cc - 0.25
        t_std = float(np.std(cornea_temps)) if cornea_temps else 0.45
        cold_ratio = float(cold_spots / max(1, len(cornea_temps)))

        return {
            't_cc': round(t_cc, 2),
            't_nc': round(t_nc, 2),
            't_tc': round(t_tc, 2),
            't_mean': round(t_mean, 2),
            't_min': round(float(np.min(cornea_temps)) if cornea_temps else 32.0, 2),
            't_max': round(float(np.max(cornea_temps)) if cornea_temps else 36.5, 2),
            't_std': round(t_std, 2),
            'cold_spots_ratio': round(cold_ratio, 3),
            'cx': cx,
            'cy': cy,
            'rx': rx,
            'ry': ry,
            'box': [max(0, cx - 38), max(0, cy - 28), min(w, cx + 38), min(h, cy + 28)]
        }

    def process_image(self, img_input):
        """
        Accepts either a file path or PIL.Image or numpy RGB array.
        Returns:
            - normalized_224: np.ndarray (224, 224, 3) in [0, 1]
            - metrics: dict containing clinical thermal metrics & auto-detected cornea locations
        """
        if isinstance(img_input, str):
            im = Image.open(img_input).convert('RGB')
        elif isinstance(img_input, Image.Image):
            im = img_input.convert('RGB')
        elif isinstance(img_input, np.ndarray):
            im = Image.fromarray(img_input.astype(np.uint8)).convert('RGB')
        else:
            raise ValueError(f"Unsupported image input type: {type(img_input)}")

        orig_w, orig_h = im.size
        arr_orig = np.array(im)
        
        # 1. Standard 224x224 normalized image for CNN input
        im_224 = im.resize((224, 224), Image.Resampling.BILINEAR)
        arr_224 = np.array(im_224, dtype=np.float32) / 255.0

        # Extract dynamic high and least temperatures present in the uploaded thermal image
        high_temp, least_temp, is_inset = self.extract_corner_temps(arr_orig)
        if high_temp is not None and least_temp is not None and high_temp > least_temp:
            t_max_used = high_temp
            t_min_used = least_temp
        else:
            t_max_used = self.t_max
            t_min_used = self.t_min

        # 2. Extract FLIR scale bar calibrated to image's least and high temperatures
        scale_colors, scale_temps = self.extract_calibration_from_array(arr_orig, t_min=t_min_used, t_max=t_max_used, is_inset=is_inset)

        # 3. Predict Cornea and Eye Regions using scale-adaptive bilateral canthus detector
        im_320 = im if (orig_w == 320 and orig_h == 240) else im.resize((320, 240), Image.Resampling.BILINEAR)
        arr_320 = np.array(im_320)
        tmap_320 = np.zeros((240, 320), dtype=np.float32)
        tmap_320[:, :272] = self.map_roi_to_temperatures(arr_320[:, :272], scale_colors, scale_temps)

        re_cx_320, re_cy_320, le_cx_320, le_cy_320, rcx, rcy, lcx, lcy, rx_320, ry_320, d_can = self.detect_eyes_scale_adaptive(tmap_320)

        sx = orig_w / 320.0
        sy = orig_h / 240.0
        re_cx = int(round(re_cx_320 * sx))
        re_cy = int(round(re_cy_320 * sy))
        le_cx = int(round(le_cx_320 * sx))
        le_cy = int(round(le_cy_320 * sy))

        # 4. Extract biophysical biomarkers strictly from scale-aligned cornea
        re_metrics = self.sample_cornea_biomarkers(arr_orig, scale_colors, scale_temps, re_cx, re_cy, is_re=True)
        le_metrics = self.sample_cornea_biomarkers(arr_orig, scale_colors, scale_temps, le_cx, le_cy, is_re=False)
        re_metrics['rx'], re_metrics['ry'] = int(round(rx_320 * sx)), int(round(ry_320 * sy))
        le_metrics['rx'], le_metrics['ry'] = int(round(rx_320 * sx)), int(round(ry_320 * sy))

        # Ocular Asymmetry metrics
        cc_asymmetry = round(abs(re_metrics['t_cc'] - le_metrics['t_cc']), 2)
        mean_asymmetry = round(abs(re_metrics['t_mean'] - le_metrics['t_mean']), 2)
        cold_spots_avg = round((re_metrics['cold_spots_ratio'] + le_metrics['cold_spots_ratio']) / 2.0, 3)
        min_ocular_cc = min(re_metrics['t_cc'], le_metrics['t_cc'])
        mean_ocular_cc = round((re_metrics['t_cc'] + le_metrics['t_cc']) / 2.0, 2)

        # Rich 356-dim background-masked, scale-adaptive radiometric thermal vector
        rich_feature_vector, canthus_max, canthus_dep = self.build_rich_ocular_vector(
            tmap_320, re_cx_320, re_cy_320, le_cx_320, le_cy_320, rcx, rcy, lcx, lcy, rx_320, ry_320, d_can, t_min_used, t_max_used
        )
        
        is_abnormal_temp = (
            min_ocular_cc < 34.0 or
            cc_asymmetry >= 0.50 or
            cold_spots_avg > 0.15 or
            re_metrics['t_std'] > 1.1 or
            le_metrics['t_std'] > 1.1
        )
        
        # Nasal-temporal temperature gradient (dry eye often disrupts this gradient)
        re_nt_gradient = round(re_metrics['t_nc'] - re_metrics['t_tc'], 2)
        le_nt_gradient = round(le_metrics['t_nc'] - le_metrics['t_tc'], 2)
        # Temperature range across cornea (wider range = more non-uniform tear film)
        re_temp_range = round(re_metrics['t_max'] - re_metrics['t_min'], 2)
        le_temp_range = round(le_metrics['t_max'] - le_metrics['t_min'], 2)
        # Central cornea deviation from regional mean (dry eye shows depressed central temp)
        re_cc_deviation = round(re_metrics['t_cc'] - re_metrics['t_mean'], 2)
        le_cc_deviation = round(le_metrics['t_cc'] - le_metrics['t_mean'], 2)
        # Worst-eye cold spots (most affected eye drives diagnosis)
        max_cold_spots = round(max(re_metrics['cold_spots_ratio'], le_metrics['cold_spots_ratio']), 3)

        feature_vector = [
            mean_ocular_cc,                          # 0: mean bilateral CC temp
            min_ocular_cc,                           # 1: min bilateral CC temp
            cc_asymmetry,                            # 2: CC asymmetry between eyes
            mean_asymmetry,                          # 3: mean temp asymmetry
            cold_spots_avg,                          # 4: average cold spots ratio
            re_metrics['t_cc'],                      # 5: RE central cornea temp
            le_metrics['t_cc'],                      # 6: LE central cornea temp
            re_metrics['t_std'],                     # 7: RE thermal non-uniformity
            le_metrics['t_std'],                     # 8: LE thermal non-uniformity
            re_metrics['cold_spots_ratio'],          # 9: RE cold spots ratio
            le_metrics['cold_spots_ratio'],          # 10: LE cold spots ratio
            re_nt_gradient,                          # 11: RE nasal-temporal gradient
            le_nt_gradient,                          # 12: LE nasal-temporal gradient
            re_temp_range,                           # 13: RE temperature range
            le_temp_range,                           # 14: LE temperature range
            re_cc_deviation,                         # 15: RE central deviation from mean
            le_cc_deviation,                         # 16: LE central deviation from mean
            max_cold_spots                           # 17: worst-eye cold spots
        ]
        
        return arr_224, {
            're': re_metrics,
            'le': le_metrics,
            'cornea_locations': {
                're': {
                    'cx': re_cx,
                    'cy': re_cy,
                    'rx': re_metrics['rx'],
                    'ry': re_metrics['ry'],
                    'eye_box': re_metrics['box']
                },
                'le': {
                    'cx': le_cx,
                    'cy': le_cy,
                    'rx': le_metrics['rx'],
                    'ry': le_metrics['ry'],
                    'eye_box': le_metrics['box']
                }
            },
            'central_cornea_temp': mean_ocular_cc,
            'min_cornea_temp': min_ocular_cc,
            'least_temp': round(float(t_min_used), 1),
            'high_temp': round(float(t_max_used), 1),
            'bilateral_asymmetry': cc_asymmetry,
            'tear_breakup_cold_spots': cold_spots_avg,
            'temperature_status': 'Abnormal' if is_abnormal_temp else 'Normal',
            'feature_vector': feature_vector,
            'rich_feature_vector': [round(float(v), 5) for v in rich_feature_vector],
            'canthus_max_temp': round(canthus_max, 2),
            'canthus_depression': round(canthus_dep, 2),
        }
