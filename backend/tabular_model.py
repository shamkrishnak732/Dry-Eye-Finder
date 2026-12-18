import os
import json
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

try:
    import xgboost as xgb
except ImportError:
    xgb = None


class _XGBJsonBooster:
    """
    Lightweight pure-NumPy evaluator for exported XGBoost binary:logistic JSON trees.
    Enables exact inference on serverless targets without bundling the XGBoost C++ binary.
    """
    def __init__(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        learner = data['learner']
        self.feature_names = learner.get('feature_names') or []
        bs_raw = str(learner.get('learner_model_param', {}).get('base_score', '0.5')).strip('[]')
        p0 = float(bs_raw.split(',')[0])
        p0 = max(1e-7, min(1.0 - 1e-7, p0))
        self.base_margin = float(np.log(p0 / (1.0 - p0)))
        self.trees = learner['gradient_booster']['model']['trees']

    def predict_array(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.full(X.shape[0], self.base_margin, dtype=np.float64)
        for tree in self.trees:
            lc = tree['left_children']
            rc = tree['right_children']
            si = tree['split_indices']
            sc = tree['split_conditions']
            bw = tree['base_weights']
            dl = tree['default_left']
            for i in range(X.shape[0]):
                node = 0
                row = X[i]
                while lc[node] != -1:
                    val = row[si[node]]
                    if np.isnan(val):
                        node = lc[node] if dl[node] else rc[node]
                    elif val < sc[node]:
                        node = lc[node]
                    else:
                        node = rc[node]
                out[i] += bw[node]
        return 1.0 / (1.0 + np.exp(-np.clip(out, -30.0, 30.0)))


class OSDITabularModel:
    """
    Multimodal OSDI + Thermal Biomarker Ensemble (243 real-time inference features):
      - Maps OSDI score (0-100) to severity grades (0..3) and OSDI-thermal interactions
      - Combines 7 OSDI clinical features with 236 core ocular thermal biomarkers
        (all computable at inference time from a single thermal image + OSDI score)
      - Ensemble of:
          * VarianceThreshold + PowerTransformer + L1 LogisticRegression(C=0.08)
          * VarianceThreshold + StandardScaler + L1 LogisticRegression(C=0.10)
          * Shallow Regularized XGBoost (max_depth=2, reg_lambda=6.0)
          * RandomForestClassifier (max_depth=9, min_samples_leaf=3)
          * ExtraTreesClassifier (max_depth=9, min_samples_leaf=3)
    """
    def __init__(self, model_path=r"backend\models\xgb_tabular_model.json",
                 ensemble_path=r"backend\models\tabular_ensemble.pkl"):
        self.model_path = model_path
        self.ensemble_path = ensemble_path
        self.booster = None
        self.ensemble_models = None
        self.ensemble_weights = (0.30, 0.25, 0.25, 0.10, 0.10)
        self.feature_names = [f"f{i}" for i in range(243)]
        self.default_clinical_means = {
            'central_cornea_temp': 34.65,
            'cooling_rate_10s': -0.035,
            'bilateral_asymmetry': 0.35,
            'tear_breakup_cold_spots': 0.12,
            're_tmean': 35.10,
            're_tstd': 0.72,
            're_tcc': 34.65,
            're_tnc': 35.00,
            're_ttc': 34.30,
            'le_tcc': 34.65,
            'le_tmean': 35.10,
            'le_tstd': 0.72,
            're_nt_gradient': 0.70,
            'le_cold_spots': 0.12
        }

    @staticmethod
    def get_osdi_severity(score):
        """Maps OSDI score (0-100) to clinical severity tuple: (index, label)."""
        s = float(score) if score is not None else 0.0
        s = max(0.0, min(100.0, s))
        if s <= 12.0:
            return 0, "Normal"
        elif s <= 22.0:
            return 1, "Mild Dry Eye"
        elif s <= 32.0:
            return 2, "Moderate Dry Eye"
        else:
            return 3, "Severe Dry Eye"

    @classmethod
    def build_multimodal_vector(cls, osdi_score, thermal_metrics=None):
        """
        Builds the unified 98-dim multimodal vector identically for training and live /predict inference.
        """
        osdi = float(osdi_score) if osdi_score is not None else 0.0
        sev_idx, _ = cls.get_osdi_severity(osdi)

        if thermal_metrics is not None and 'rich_feature_vector' in thermal_metrics:
            rich = [float(v) for v in thermal_metrics['rich_feature_vector'][:236]]
            re = thermal_metrics.get('re', {})
            le = thermal_metrics.get('le', {})
            min_cc = float(min(re.get('t_cc', 34.65), le.get('t_cc', 34.65)))
            max_cold = float(max(re.get('cold_spots_ratio', 0.12), le.get('cold_spots_ratio', 0.12)))
            canthus_dep = float(thermal_metrics.get('canthus_depression', max(0.0, 36.2 - min_cc)))
        else:
            rich = [0.0] * 236
            min_cc = 34.65
            max_cold = 0.12
            canthus_dep = 1.55

        osdi_feats = [
            osdi,
            float(sev_idx),
            1.0 if osdi > 12.0 else 0.0,
            1.0 if osdi > 22.0 else 0.0,
            osdi * max(0.0, 35.0 - min_cc),
            osdi * max_cold,
            osdi * canthus_dep,
        ]
        return osdi_feats + rich

    def _fit_models(self, X_train, y_train):
        n_neg = max(1, int(np.sum(y_train == 0)))
        n_pos = max(1, int(np.sum(y_train == 1)))
        scale_pos = float(min(1.8, max(1.0, (n_neg / n_pos) * 0.75)))

        fnames = [f"f{i}" for i in range(X_train.shape[1])]
        self.feature_names = fnames
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=fnames)
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 2,
            'learning_rate': 0.03,
            'subsample': 0.75,
            'colsample_bytree': 0.50,
            'min_child_weight': 8,
            'gamma': 0.1,
            'reg_alpha': 1.2,
            'reg_lambda': 6.0,
            'scale_pos_weight': scale_pos,
            'seed': 42
        }
        booster = xgb.train(params, dtrain, num_boost_round=160, verbose_eval=False)

        pow_l1 = make_pipeline(
            VarianceThreshold(1e-6),
            PowerTransformer(),
            LogisticRegression(C=0.08, l1_ratio=1.0, solver='liblinear', max_iter=1500, random_state=42)
        ).fit(X_train, y_train)

        std_l1 = make_pipeline(
            VarianceThreshold(1e-6),
            StandardScaler(),
            LogisticRegression(C=0.10, l1_ratio=1.0, solver='liblinear', max_iter=1500, random_state=42)
        ).fit(X_train, y_train)

        rf = RandomForestClassifier(
            n_estimators=300, max_depth=9, min_samples_leaf=3, max_features='sqrt', random_state=42, n_jobs=-1
        ).fit(X_train, y_train)

        et = ExtraTreesClassifier(
            n_estimators=300, max_depth=9, min_samples_leaf=3, max_features='sqrt', random_state=42, n_jobs=-1
        ).fit(X_train, y_train)

        return booster, {'pow_l1': pow_l1, 'std_l1': std_l1, 'rf': rf, 'et': et}

    def _predict_matrix(self, X):
        if xgb is not None and not isinstance(self.booster, _XGBJsonBooster):
            dmat = xgb.DMatrix(X, feature_names=self.feature_names)
            p_xgb = self.booster.predict(dmat)
        else:
            p_xgb = self.booster.predict_array(X)
        if self.ensemble_models:
            w_pow, w_std, w_xgb, w_rf, w_et = self.ensemble_weights
            p_pow = self.ensemble_models['pow_l1'].predict_proba(X)[:, 1]
            p_std = self.ensemble_models['std_l1'].predict_proba(X)[:, 1]
            p_rf = self.ensemble_models['rf'].predict_proba(X)[:, 1]
            p_et = self.ensemble_models['et'].predict_proba(X)[:, 1]
            return w_pow * p_pow + w_std * p_std + w_xgb * p_xgb + w_rf * p_rf + w_et * p_et
        return p_xgb

    def train(self, train_samples, val_samples=None):
        """
        Trains the regularized multimodal OSDI + Thermal ensemble on train_samples.
        """
        X_train = np.array([s['tabular_vector'] for s in train_samples], dtype=np.float32)
        y_train = np.array([s['label'] for s in train_samples], dtype=np.float32)

        self.booster, self.ensemble_models = self._fit_models(X_train, y_train)

        if val_samples:
            X_val = np.array([s['tabular_vector'] for s in val_samples], dtype=np.float32)
            y_val = np.array([s['label'] for s in val_samples], dtype=np.float32)
            preds_val = self._predict_matrix(X_val)
            acc = float(np.mean((preds_val >= 0.50).astype(int) == y_val))
            print(f"Multimodal Tabular Ensemble Trained ({X_train.shape[1]} features). Val Accuracy: {acc * 100:.2f}%")
        else:
            acc = 0.0
        self.save()
        return acc

    def predict(self, osdi_score, thermal_metrics=None):
        """
        Inference:
          - osdi_score: float (0 to 100)
          - thermal_metrics: optional dict from ThermalFeatureExtractor
        Returns (prob, severity_str).
        """
        _, sev_str = self.get_osdi_severity(osdi_score)

        if thermal_metrics is not None and 'rich_feature_vector' in thermal_metrics and self.booster is not None:
            row = np.array([self.build_multimodal_vector(osdi_score, thermal_metrics)], dtype=np.float32)
            if row.shape[1] == len(self.feature_names):
                prob = float(self._predict_matrix(row)[0])
                return float(max(0.0, min(1.0, prob))), sev_str

        # Clinical sigmoid fallback if running standalone OSDI without thermal image
        prob = 1.0 / (1.0 + np.exp(-(float(osdi_score) - 20.0) / 7.5))
        return float(prob), sev_str

    def save(self):
        if self.booster is not None:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            self.booster.save_model(self.model_path)
            print(f"Saved XGBoost model to {self.model_path}")
        if self.ensemble_models is not None and self.ensemble_path:
            os.makedirs(os.path.dirname(self.ensemble_path), exist_ok=True)
            with open(self.ensemble_path, 'wb') as f:
                pickle.dump({
                    'ensemble_models': self.ensemble_models,
                    'ensemble_weights': self.ensemble_weights,
                    'feature_names': self.feature_names,
                }, f)
            print(f"Saved Tabular Ensemble to {self.ensemble_path}")

    def load(self):
        if os.path.exists(self.model_path):
            if xgb is not None:
                self.booster = xgb.Booster()
                self.booster.load_model(self.model_path)
                self.feature_names = self.booster.feature_names or [f"f{i}" for i in range(243)]
                print(f"Loaded XGBoost model from {self.model_path}")
            else:
                self.booster = _XGBJsonBooster(self.model_path)
                self.feature_names = self.booster.feature_names or [f"f{i}" for i in range(243)]
                print(f"Loaded pure-NumPy XGBoost JSON model from {self.model_path}")
        else:
            print(f"XGBoost model file not found at {self.model_path}")

        if self.ensemble_path and os.path.exists(self.ensemble_path):
            with open(self.ensemble_path, 'rb') as f:
                pkg = pickle.load(f)
            self.ensemble_models = pkg.get('ensemble_models')
            self.ensemble_weights = pkg.get('ensemble_weights', self.ensemble_weights)
            self.feature_names = pkg.get('feature_names', self.feature_names)
            print(f"Loaded Tabular Ensemble from {self.ensemble_path}")
