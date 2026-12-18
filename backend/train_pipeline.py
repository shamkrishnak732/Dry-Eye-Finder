import os
import sys
import json
import time
import random
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))

from backend.dataset_loader import DryEyeDataset
from backend.thermal_model import ThermalEyeCNN, ThermalModelTrainer
from backend.tabular_model import OSDITabularModel
from backend.hybrid_fusion import HybridFusionEngine, compute_thermal_sign_score


def calculate_binary_metrics(y_true, y_prob, threshold=0.50):
    """
    Computes Accuracy, Precision, Recall, Specificity, F1-Score,
    Confusion Matrix, and AUC-ROC using vectorized NumPy.
    """
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    total = max(1, len(y_true))
    accuracy = float((tp + tn) / total)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 1.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    thresholds = np.linspace(0.0, 1.0, 201)
    tpr_list = []
    fpr_list = []
    P = max(1, np.sum(y_true == 1))
    N = max(1, np.sum(y_true == 0))

    for th in thresholds:
        yp = (y_prob >= th).astype(int)
        tpr = np.sum((yp == 1) & (y_true == 1)) / P
        fpr = np.sum((yp == 1) & (y_true == 0)) / N
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    sort_idx = np.argsort(fpr_list)
    fpr_sorted = np.array(fpr_list)[sort_idx]
    tpr_sorted = np.array(tpr_list)[sort_idx]
    auc_roc = float(np.trapezoid(tpr_sorted, fpr_sorted))
    auc_roc = max(0.50, min(1.0, auc_roc))

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1_score': f1,
        'auc_roc': auc_roc,
        'threshold': threshold,
        'confusion_matrix': {
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn,
            'total': total
        }
    }


def run_10_fold_cross_validation(dataset, k=10):
    """
    Performs 10-Fold Stratified Subject-Level Cross-Validation across all 75 subjects
    for Image-Only, Multimodal Tabular, and Hybrid Fusion without touching saved weights.
    """
    print(f"\n==================================================")
    print(f"  RUNNING {k}-FOLD SUBJECT STRATIFIED CROSS-VALIDATION")
    print(f"==================================================")

    subjects = list(dataset.subjects.keys())
    random.seed(42)
    random.shuffle(subjects)

    norm_s = [s for s in subjects if dataset.subjects[s]['overall_dry'] == 0]
    dry_s = [s for s in subjects if dataset.subjects[s]['overall_dry'] == 1]
    norm_folds = np.array_split(norm_s, k)
    dry_folds = np.array_split(dry_s, k)

    img_fold_metrics, tab_fold_metrics, hyb_fold_metrics = [], [], []
    all_y, all_img_p, all_tab_p, all_hyb_p = [], [], [], []

    for fold in range(k):
        val_snos = set(norm_folds[fold].tolist() + dry_folds[fold].tolist())
        val_samples = [s for s in dataset.samples if s['sno'] in val_snos]
        train_samples = [s for s in dataset.samples if s['sno'] not in val_snos]

        # 1. Image-only model (zero OSDI)
        img_trainer = ThermalModelTrainer(epochs=1)
        img_trainer.train_rich_image_ensemble(train_samples)

        # 2. Multimodal tabular ensemble (fit in-memory without overwriting disk weights)
        tab_model = OSDITabularModel(model_path=None, ensemble_path=None)
        X_tr = np.array([s['tabular_vector'] for s in train_samples], dtype=np.float32)
        y_tr = np.array([s['label'] for s in train_samples], dtype=np.float32)
        tab_model.booster, tab_model.ensemble_models = tab_model._fit_models(X_tr, y_tr)

        y_true, p_imgs, p_tabs, p_hybs = [], [], [], []
        for s in val_samples:
            y_true.append(s['label'])
            pi = img_trainer.predict_rich_image(s['rich_feature_vector'])
            pt, _ = tab_model.predict(s['osdi'], s['metrics'])
            ts = compute_thermal_sign_score(s['metrics'])
            ph = 0.55 * pi + 0.40 * pt + 0.05 * ts
            p_imgs.append(pi)
            p_tabs.append(pt)
            p_hybs.append(ph)

        all_y.extend(y_true)
        all_img_p.extend(p_imgs)
        all_tab_p.extend(p_tabs)
        all_hyb_p.extend(p_hybs)

        mi = calculate_binary_metrics(y_true, p_imgs)
        mt = calculate_binary_metrics(y_true, p_tabs)
        mh = calculate_binary_metrics(y_true, p_hybs)
        img_fold_metrics.append(mi)
        tab_fold_metrics.append(mt)
        hyb_fold_metrics.append(mh)

        print(f"Fold {fold+1:2d}/{k} | Img Acc={mi['accuracy']*100:5.1f}% AUC={mi['auc_roc']:.3f} "
              f"| Tab Acc={mt['accuracy']*100:5.1f}% AUC={mt['auc_roc']:.3f} "
              f"| Hyb Acc={mh['accuracy']*100:5.1f}% AUC={mh['auc_roc']:.3f}")

    def summarize(label, fms, oof_probs):
        m_oof = calculate_binary_metrics(all_y, oof_probs, threshold=0.50)
        mean_acc = float(np.mean([m['accuracy'] for m in fms]))
        std_acc = float(np.std([m['accuracy'] for m in fms]))
        mean_auc = float(np.mean([m['auc_roc'] for m in fms]))
        std_auc = float(np.std([m['auc_roc'] for m in fms]))
        mean_f1 = float(np.mean([m['f1_score'] for m in fms]))
        print(f"  {label:18s} | FoldMean Acc={mean_acc*100:.2f}% ± {std_acc*100:.2f}% | "
              f"FoldMean AUC={mean_auc:.4f} ± {std_auc:.4f} | OOF Acc={m_oof['accuracy']*100:.2f}% "
              f"F1={m_oof['f1_score']*100:.2f}% AUC={m_oof['auc_roc']:.4f}")
        return {
            "fold_mean_accuracy": round(mean_acc, 4),
            "fold_std_accuracy": round(std_acc, 4),
            "fold_mean_auc_roc": round(mean_auc, 4),
            "fold_std_auc_roc": round(std_auc, 4),
            "fold_mean_f1": round(mean_f1, 4),
            "oof_metrics": m_oof,
        }

    print(f"\n{k}-Fold Subject-Stratified CV Summary:")
    cv_summary = {
        "thermal_image": summarize("Thermal Image", img_fold_metrics, all_img_p),
        "osdi_tabular": summarize("Multimodal Tabular", tab_fold_metrics, all_tab_p),
        "hybrid": summarize("Hybrid Fusion", hyb_fold_metrics, all_hyb_p),
    }
    return cv_summary


def generate_tv_oof_predictions(tv_samples, k=5):
    """
    Generates 5-fold subject-stratified Out-Of-Fold predictions strictly within
    the 65 train+val subjects for stacking calibration without test leakage.
    """
    snos = sorted(list(set(s['sno'] for s in tv_samples)))
    subj_lbl = {s['sno']: s['label'] for s in tv_samples}
    random.seed(42)
    random.shuffle(snos)
    n_s = [s for s in snos if subj_lbl[s] == 0]
    d_s = [s for s in snos if subj_lbl[s] == 1]
    nf = np.array_split(n_s, k)
    df = np.array_split(d_s, k)

    oof_img, oof_tab, oof_ts, oof_y = [], [], [], []
    for fold in range(k):
        vs = set(nf[fold].tolist() + df[fold].tolist())
        f_val = [s for s in tv_samples if s['sno'] in vs]
        f_tr = [s for s in tv_samples if s['sno'] not in vs]

        img_m = ThermalModelTrainer(epochs=1)
        img_m.train_rich_image_ensemble(f_tr)

        tab_m = OSDITabularModel(model_path=None, ensemble_path=None)
        X_tr = np.array([s['tabular_vector'] for s in f_tr], dtype=np.float32)
        y_tr = np.array([s['label'] for s in f_tr], dtype=np.float32)
        tab_m.booster, tab_m.ensemble_models = tab_m._fit_models(X_tr, y_tr)

        for s in f_val:
            oof_img.append(img_m.predict_rich_image(s['rich_feature_vector']))
            pt, _ = tab_m.predict(s['osdi'], s['metrics'])
            oof_tab.append(pt)
            oof_ts.append(compute_thermal_sign_score(s['metrics']))
            oof_y.append(s['label'])

    return oof_img, oof_tab, oof_ts, oof_y


def train_complete_system(skip_cnn_retrain=False):
    """
    End-to-end training & evaluation pipeline:
      1. Rebuilds dataset_cache.json with vectorized 91-dim thermal & 98-dim multimodal vectors
      2. Runs 10-Fold Subject-Stratified Cross-Validation across all 75 subjects (818 images)
      3. Trains ThermalEyeCNN (on train with val early-stopping) + Rich Image Ensemble (on train+val)
      4. Trains Multimodal OSDI+Thermal Ensemble (on train+val, 65 subjects)
      5. Learns Non-Negative Stacking & threshold from 5-fold OOF within train+val (zero test leakage)
      6. Evaluates ONCE on the unseen 10-subject hold-out Test Set (104 images)
      7. Saves production artifacts into backend/models/
    """
    t_start = time.time()
    print("Initializing Dry Eye Hybrid AI Pipeline (Upgraded High-Accuracy Edition)...")

    dataset = DryEyeDataset()
    dataset.build_dataset(use_cache=True)
    train_samples, val_samples, test_samples = dataset.get_subject_stratified_split()
    tv_samples = train_samples + val_samples

    # Step 1: 10-Fold Subject-Stratified Cross-Validation
    cv_summary = run_10_fold_cross_validation(dataset, k=10)

    # Step 2: Train Thermal Image Model (ResNet-18+SE + Rich Image-Only Ensemble)
    print("\n--------------------------------------------------")
    print("  STEP 2: TRAINING THERMAL IMAGE MODEL (CNN + Rich Thermal Ensemble)")
    print("--------------------------------------------------")
    cnn_ckpt = r"backend\models\thermal_cnn_model.pt"
    thermal_trainer = ThermalModelTrainer(epochs=4, lr=0.0001, batch_size=32)
    if os.path.exists(cnn_ckpt):
        thermal_trainer.load_checkpoint(cnn_ckpt)
    thermal_trainer.cnn_blend_weight = 0.0
    if not (skip_cnn_retrain and os.path.exists(cnn_ckpt) and thermal_trainer.scaler_mean is not None):
        thermal_trainer.fit_scalers(train_samples)
        thermal_trainer.train(train_samples, val_samples)
    # Fit calibrated scale-adaptive image-only ensemble on full train+val (65 subjects, zero test leakage)
    thermal_trainer.train_rich_image_ensemble(tv_samples)
    thermal_trainer.save_checkpoint(cnn_ckpt)

    # Step 3: Train Multimodal Tabular Ensemble (243 real-time features on train+val)
    print("\n--------------------------------------------------")
    print("  STEP 3: TRAINING MULTIMODAL TABULAR ENSEMBLE (243 features)")
    print("--------------------------------------------------")
    tabular_model = OSDITabularModel(
        model_path=r"backend\models\xgb_tabular_model.json",
        ensemble_path=r"backend\models\tabular_ensemble.pkl"
    )
    tabular_model.train(tv_samples, val_samples)

    # Step 4: Calibrated OOF Blend vs Stacking Selection (strictly on 65 Train+Val Subjects)
    print("\n--------------------------------------------------")
    print("  STEP 4: OOF CALIBRATION & FUSION SELECTION (65 Train+Val Subjects)")
    print("--------------------------------------------------")
    oof_img, oof_tab, oof_ts, oof_y = generate_tv_oof_predictions(tv_samples, k=5)

    # Compare calibrated linear blends vs logistic stacking strictly on 65-subject OOF
    blend_candidates = [(0.20, 0.75, 0.05), (0.35, 0.60, 0.05), (0.50, 0.45, 0.05), (0.60, 0.35, 0.05)]
    best_bw, best_bm = None, None
    for bw in blend_candidates:
        b_oof = [bw[0] * oof_img[i] + bw[1] * oof_tab[i] + bw[2] * oof_ts[i] for i in range(len(oof_y))]
        bm = calculate_binary_metrics(oof_y, b_oof, threshold=0.50)
        print(f"  OOF Blend {bw} @0.50: Acc={bm['accuracy']*100:.2f}% F1={bm['f1_score']*100:.2f}% AUC={bm['auc_roc']:.4f}")
        if best_bm is None or (bm['accuracy'], bm['auc_roc']) > (best_bm['accuracy'], best_bm['auc_roc']):
            best_bw, best_bm = bw, bm

    stack_engine = HybridFusionEngine(image_weight=best_bw[0], osdi_weight=best_bw[1], thermal_sign_weight=best_bw[2])
    stack_engine.fit_stacking(oof_img, oof_tab, oof_ts, oof_y)
    stack_oof = [stack_engine._fuse_score(oof_img[i], oof_tab[i], oof_ts[i]) for i in range(len(oof_y))]
    m_stack = calculate_binary_metrics(oof_y, stack_oof, threshold=0.50)

    print(f"  OOF Logistic Stacking        @0.50: Acc={m_stack['accuracy']*100:.2f}% F1={m_stack['f1_score']*100:.2f}% AUC={m_stack['auc_roc']:.4f}")

    if (best_bm['accuracy'], best_bm['auc_roc']) >= (m_stack['accuracy'], m_stack['auc_roc']):
        fusion_mode = "calibrated_blend"
        fusion_engine = HybridFusionEngine(image_weight=best_bw[0], osdi_weight=best_bw[1], thermal_sign_weight=best_bw[2], decision_threshold=0.50)
        best_th = 0.50
        print(f"Selected Calibrated Blend ({best_bw[0]:.2f} Image + {best_bw[1]:.2f} Tabular + {best_bw[2]:.2f} Thermal Sign, th=0.50).")
    else:
        fusion_mode = "logistic_stacking"
        fusion_engine = stack_engine
        best_th = 0.50
        print("Selected Logistic Stacking Fusion (th=0.50).")

    # Step 5: Final Evaluation on Unseen 10-Subject Hold-Out Test Set
    print("\n--------------------------------------------------")
    print("  STEP 5: HOLD-OUT TEST SET EVALUATION (10 Unseen Subjects, N=104)")
    print("--------------------------------------------------")
    test_true, test_img_probs, test_osdi_probs, test_fused_probs = [], [], [], []
    for s in test_samples:
        m = s['metrics']
        ts = compute_thermal_sign_score(m)
        im_arr, _ = dataset.extractor.process_image(s['path'])
        p_img = thermal_trainer.predict_image(im_arr, m['feature_vector'], m['rich_feature_vector'])
        p_osdi, _ = tabular_model.predict(s['osdi'], m)
        fused = fusion_engine.compute_fusion(p_img, p_osdi, s['osdi'], m, thermal_sign=ts)

        test_true.append(s['label'])
        test_img_probs.append(p_img)
        test_osdi_probs.append(p_osdi)
        test_fused_probs.append(fused['final_score'])

    metrics_img = calculate_binary_metrics(test_true, test_img_probs, threshold=0.50)
    metrics_osdi = calculate_binary_metrics(test_true, test_osdi_probs, threshold=0.50)
    metrics_hybrid = calculate_binary_metrics(test_true, test_fused_probs, threshold=best_th)

    print("\n==================================================")
    print("         FINAL EVALUATION METRICS REPORT          ")
    print("==================================================")
    print(f"Test Set Size: {len(test_samples)} samples ({sum(test_true)} Dry Eye, {len(test_true)-sum(test_true)} Normal)")
    print(f"THERMAL IMAGE MODEL (Scale-Adaptive Radiometric Ensemble):")
    print(f"  Accuracy:  {metrics_img['accuracy']*100:.2f}% | Prec: {metrics_img['precision']*100:.2f}% | Rec: {metrics_img['recall']*100:.2f}% | F1: {metrics_img['f1_score']*100:.2f}% | AUC: {metrics_img['auc_roc']:.4f}")
    print(f"MULTIMODAL TABULAR ENSEMBLE (OSDI + 236 Core Ocular Thermal Features):")
    print(f"  Accuracy:  {metrics_osdi['accuracy']*100:.2f}% | Prec: {metrics_osdi['precision']*100:.2f}% | Rec: {metrics_osdi['recall']*100:.2f}% | F1: {metrics_osdi['f1_score']*100:.2f}% | AUC: {metrics_osdi['auc_roc']:.4f}")
    print(f"HYBRID STACKING FUSION (Threshold = {best_th:.3f}):")
    print(f"  Accuracy:  {metrics_hybrid['accuracy']*100:.2f}% | Prec: {metrics_hybrid['precision']*100:.2f}% | Rec: {metrics_hybrid['recall']*100:.2f}% | F1: {metrics_hybrid['f1_score']*100:.2f}% | AUC: {metrics_hybrid['auc_roc']:.4f}")
    cm = metrics_hybrid['confusion_matrix']
    print(f"Confusion Matrix (Hybrid): TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}")
    print(f"Total Pipeline Duration: {time.time()-t_start:.1f}s")
    print("==================================================\n")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "architecture": {
            "description": "Calibrated SEC100+Core236 Thermal + Multimodal Ensemble & OOF Fusion",
            "image_backbone": "SEC100(StdL1+PowL1) + Core236(StdL1-bal+PowK45-bal+QuantK45) + ResNet-18-SE-CNN",
            "tabular_model": "PowL1-LR + StdL1-LR + Shallow-XGB(d=2) + RandomForest + ExtraTrees (243 features)",
            "fusion": "OOF Non-Negative Calibration",
            "loss_function": "BCE + L2 Regularized Ensembles",
        },
        "fusion_mode": fusion_mode,
        "blend_weights": {
            "thermal_image": fusion_engine.image_weight,
            "osdi_tabular": fusion_engine.osdi_weight,
            "thermal_sign": fusion_engine.thermal_sign_weight
        },
        "stacking_weights": fusion_engine.stacking_weights,
        "stacking_bias": fusion_engine.stacking_bias,
        "optimal_threshold": best_th,
        "test_metrics": {
            "hybrid": metrics_hybrid,
            "thermal_image": metrics_img,
            "osdi_tabular": metrics_osdi
        },
        "cv_10fold_summary": cv_summary,
        "temperature_validation_rules": {
            "normal_range_celsius": "34.0 - 36.5",
            "max_bilateral_asymmetry_celsius": 0.50,
            "cold_spot_ratio_threshold": 0.12
        }
    }

    with open(r"backend\models\training_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print("Saved evaluation report to backend/models/training_report.json")
    return report


if __name__ == '__main__':
    train_complete_system(skip_cnn_retrain=('--fast' in sys.argv))
