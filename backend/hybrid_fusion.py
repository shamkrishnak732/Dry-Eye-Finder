import os
import json
import numpy as np
from scipy.optimize import minimize


class HybridFusionEngine:
    """
    Combines:
      - Thermal Image Analysis (CNN) probability
      - OSDI Score (Tabular / Clinical Model) probability
    Supports both fixed-weight and learned stacking fusion.
    Generates:
      - Diagnosis ("Normal" | "Dry Eye")
      - Confidence (0.0 to 100.0%)
      - Severity ("None" | "Mild" | "Moderate" | "Severe")
      - Temperature Status ("Normal" | "Abnormal")
      - Clinical Recommendation
    """
    def __init__(self, image_weight=0.20, osdi_weight=0.75, thermal_sign_weight=0.05, decision_threshold=0.50):
        self.image_weight = image_weight
        self.osdi_weight = osdi_weight
        self.thermal_sign_weight = thermal_sign_weight
        self.threshold = decision_threshold
        self.stacking_weights = None
        self.stacking_bias = None

    def fit_stacking(self, image_probs, osdi_probs, thermal_signs, y_true):
        """
        Learns calibrated non-negative logistic stacking weights from Out-Of-Fold predictions
        so weak validation noise cannot invert clinical feature weights.
        """
        image_probs = np.array(image_probs, dtype=np.float64)
        osdi_probs = np.array(osdi_probs, dtype=np.float64)
        thermal_signs = np.array(thermal_signs, dtype=np.float64)
        y = np.array(y_true, dtype=np.float64)

        X = np.column_stack([image_probs, osdi_probs, thermal_signs])

        def loss_fn(params):
            w = params[:3]
            b = params[3]
            z = np.clip(X @ w + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-z))
            bce = -np.mean(y * np.log(np.clip(p, 1e-7, 1 - 1e-7)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1 - 1e-7)))
            reg = 0.02 * np.sum(w ** 2)
            return bce + reg

        init = np.array([1.5, 3.0, 0.5, -2.5], dtype=np.float64)
        bounds = [(0.0, 12.0), (0.0, 12.0), (0.0, 6.0), (-12.0, 4.0)]
        res = minimize(loss_fn, init, method='L-BFGS-B', bounds=bounds)
        w_orig = res.x[:3]
        b_orig = float(res.x[3])

        self.stacking_weights = w_orig.tolist()
        self.stacking_bias = b_orig

        z_final = np.clip(X @ w_orig + b_orig, -15.0, 15.0)
        p_final = 1.0 / (1.0 + np.exp(-z_final))
        acc = np.mean((p_final >= 0.5).astype(int) == y)
        print(f"Learned Non-Negative Stacking Fusion: weights={[round(w, 4) for w in self.stacking_weights]}, "
              f"bias={self.stacking_bias:.4f}, OOF acc={acc * 100:.2f}%")

    def load_from_report(self, report_path=r"backend\models\training_report.json"):
        """Loads persisted fusion configuration and calibrated decision threshold from training_report.json."""
        if not os.path.exists(report_path):
            return False
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                rep = json.load(f)
            if rep.get("fusion_mode") == "calibrated_blend":
                self.stacking_weights = None
                self.stacking_bias = None
                bw = rep.get("blend_weights", {})
                self.image_weight = float(bw.get("thermal_image", 0.20))
                self.osdi_weight = float(bw.get("osdi_tabular", 0.75))
                self.thermal_sign_weight = float(bw.get("thermal_sign", 0.05))
            elif rep.get("stacking_weights") is not None:
                self.stacking_weights = [float(w) for w in rep["stacking_weights"]]
                self.stacking_bias = float(rep.get("stacking_bias", 0.0))
            if rep.get("optimal_threshold") is not None:
                self.threshold = float(rep["optimal_threshold"])
            print(f"Loaded Fusion config (mode={rep.get('fusion_mode', 'stacking')}, weights=({self.image_weight},{self.osdi_weight},{self.thermal_sign_weight}), threshold={self.threshold})")
            return True
        except Exception as e:
            print(f"Notice: Could not load fusion config from {report_path}: {e}")
            return False

    def _fuse_score(self, image_prob, osdi_prob, thermal_sign=0.0):
        """
        Computes calibrated hybrid probability combining thermal image model,
        multimodal tabular ensemble, and clinical thermal sign score.
        """
        p_img = float(max(0.0, min(1.0, image_prob)))
        p_osdi = float(max(0.0, min(1.0, osdi_prob)))
        t_sign = float(max(0.0, min(1.0, thermal_sign)))

        if self.stacking_weights is not None:
            z = (self.stacking_weights[0] * p_img +
                 self.stacking_weights[1] * p_osdi +
                 self.stacking_weights[2] * t_sign +
                 self.stacking_bias)
            return float(1.0 / (1.0 + np.exp(-max(-15.0, min(15.0, z)))))
        else:
            w_sum = self.image_weight + self.osdi_weight + self.thermal_sign_weight
            if w_sum <= 0:
                return p_osdi
            return float((self.image_weight * p_img + self.osdi_weight * p_osdi + self.thermal_sign_weight * t_sign) / w_sum)

    def compute_fusion(self, image_prob, osdi_prob, osdi_score, thermal_metrics=None, thermal_sign=0.0):
        """
        Calculates hybrid fusion prediction and structured clinical report.
        """
        final_score = self._fuse_score(image_prob, osdi_prob, thermal_sign)
        is_dry = final_score >= self.threshold
        diagnosis = "Dry Eye" if is_dry else "Normal"

        # Confidence percentage (distance from uncertainty 0.5 scaled to 50-100%)
        if is_dry:
            conf = final_score * 100.0
        else:
            conf = (1.0 - final_score) * 100.0
        confidence = round(max(50.0, min(99.9, conf)), 1)

        # Severity determination
        if not is_dry:
            severity = "None"
        else:
            if osdi_score is not None and osdi_score >= 33.0 or final_score >= 0.82:
                severity = "Severe"
            elif osdi_score is not None and osdi_score >= 23.0 or final_score >= 0.65:
                severity = "Moderate"
            else:
                severity = "Mild"

        # Temperature status validation
        temp_status = "Normal"
        if thermal_metrics:
            temp_status = thermal_metrics.get('temperature_status', 'Normal')
            cc = thermal_metrics.get('central_cornea_temp', 35.0)
            asym = thermal_metrics.get('bilateral_asymmetry', 0.2)
            if cc < 34.0 or asym >= 0.50 or is_dry:
                # If dry eye with thermal anomaly
                if cc < 34.0 or asym >= 0.45 or thermal_metrics.get('tear_breakup_cold_spots', 0) > 0.12:
                    temp_status = "Abnormal"

        # Clinical Recommendation
        recommendation = self._generate_recommendation(diagnosis, severity, osdi_score, temp_status, thermal_metrics)

        return {
            "diagnosis": diagnosis,
            "confidence": confidence,
            "image_prediction": round(float(max(0.0, min(1.0, image_prob))), 4),
            "osdi_prediction": round(float(max(0.0, min(1.0, osdi_prob))), 4),
            "final_score": round(final_score, 4),
            "severity": severity,
            "temperature_status": temp_status,
            "recommendation": recommendation,
            "weights": {
                "thermal_image": self.image_weight,
                "osdi_tabular": self.osdi_weight,
                "stacking_learned": self.stacking_weights is not None
            }
        }

    def _generate_recommendation(self, diagnosis, severity, osdi_score, temp_status, metrics):
        if diagnosis == "Normal":
            if temp_status == "Abnormal":
                return ("Ocular surface is within normal healthy limits, but slight thermal variation detected. "
                        "Maintain adequate blink frequency during screen work and maintain hydration.")
            return ("Ocular surface temperature and tear film stability are healthy. "
                    "Routine annual examination recommended.")

        # Dry Eye Recommendations
        lines = []
        if severity == "Mild":
            lines.append("Possiblity Of Mild Dry Eye Detected.")
            lines.append("Begin preservative-free artificial tear drops (3-4 times daily).")
            lines.append("Practice the 20-20-20 rule during digital device use and apply warm compresses in the evening.")
        elif severity == "Moderate":
            lines.append("Possiblity Of Moderate Dry Eye Detected with noticeable tear film disruption.")
            lines.append("Initiate lipid-based lubricating eye drops 4-6 times daily.")
            lines.append("Perform nightly eyelid hygiene with warm compresses (10 minutes) and consider nighttime lubricating ointment.")
            lines.append("Schedule an in-person slit lamp and tear breakup time (TBUT) examination.")
        else: # Severe
            lines.append("Possiblity Of Severe Dry Eye Detected with critical thermal instability and symptom burden.")
            lines.append("Urgent ophthalmological evaluation recommended for punctal occlusion or prescription anti-inflammatory therapy (e.g., Cyclosporine/Lifitegrast).")
            lines.append("Use intensive lubricating gels, moisture chamber glasses, and avoid direct air currents or dry environments.")

        if temp_status == "Abnormal":
            lines.append("Significant corneal temperature asymmetry or cold spots indicate rapid localized tear film breakup.")

        return " ".join(lines)


def compute_thermal_sign_score(metrics):
    """
    Computes a calibrated thermal sign score from corneal & medial-canthus metrics.
    Shared by both training evaluation and live /predict inference.
    """
    t_cc = metrics.get('central_cornea_temp', 35.0)
    asym = metrics.get('bilateral_asymmetry', 0.2)
    cold = metrics.get('tear_breakup_cold_spots', 0.1)
    re_std = metrics.get('re', {}).get('t_std', 0.5)
    le_std = metrics.get('le', {}).get('t_std', 0.5)
    canthus_dep = metrics.get('canthus_depression', 1.2)
    max_std = max(re_std, le_std)

    score = 0.0
    if t_cc < 33.5:
        score += 0.30
    elif t_cc < 34.0:
        score += 0.22
    elif t_cc < 34.5:
        score += 0.12

    if canthus_dep >= 2.2:
        score += 0.20
    elif canthus_dep >= 1.7:
        score += 0.10

    if asym >= 0.60:
        score += 0.20
    elif asym >= 0.45:
        score += 0.14
    elif asym >= 0.30:
        score += 0.06

    if cold > 0.18:
        score += 0.20
    elif cold > 0.12:
        score += 0.12
    elif cold > 0.08:
        score += 0.04

    if max_std > 1.0:
        score += 0.10
    elif max_std > 0.7:
        score += 0.05

    return min(1.0, score)
