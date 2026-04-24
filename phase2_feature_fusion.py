import json
import os
import sys
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor, VotingRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, StandardScaler
from sklearn.svm import NuSVR, SVR

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.stdout.reconfigure(line_buffering=True)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "FastCharge (1)"
OUTPUT_DIR = BASE_DIR / "results_phase2"
FEATURE_CSV_PATH = OUTPUT_DIR / "features_fusion_phase2.csv"
REPORT_PATH = OUTPUT_DIR / "phase2_fusion_report.md"
CV = KFold(n_splits=5, shuffle=True, random_state=42)
FEATURE_SELECTION_THRESHOLDS = ["median", "1.1*median", "1.25*median"]
ANCHOR_FEATURES = ["M01_dQ_100_10", "U01_dq_var_100_2"]
CEILING_Q_BINS = 10
CEILING_RANDOM_STATE = 69


def log(message):
    print(message)
    sys.stdout.flush()


def load_or_extract_features(force_rebuild=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if FEATURE_CSV_PATH.exists() and not force_rebuild:
        log(f"[STEP 1] 检测到已存在特征文件，直接加载: {FEATURE_CSV_PATH}")
        df = pd.read_csv(FEATURE_CSV_PATH)
        feat_cols = [col for col in df.columns if col.startswith(("M", "U"))]
        for col in feat_cols:
            df[col] = df[col].fillna(df[col].median())
        return df, feat_cols

    if FEATURE_CSV_PATH.exists() and force_rebuild:
        log(f"[STEP 1] 强制重建已开启，忽略已有特征文件: {FEATURE_CSV_PATH}")

    json_files = sorted(DATA_DIR.glob("*.json"))
    log(f"[STEP 1] 深度特征提取 (目标: {len(json_files)} 颗电池)")

    points_per_cycle = 2000
    feature_list = []

    for index, file_path in enumerate(json_files, start=1):
        try:
            with open(file_path, "r", encoding="utf-8") as file_obj:
                data = json.load(file_obj)

            summary = data.get("summary", {})
            n_cycles = len(summary.get("cycle_index", []))
            if n_cycles < 200:
                continue

            def get_stats(key, start=10, end=100):
                values = summary.get(key, [])
                if len(values) < end:
                    return 0.0, 0.0, 0.0
                subset = np.asarray(values[start:end], dtype=float)
                mean_val = float(np.mean(subset))
                slope_val = float(np.polyfit(np.arange(start, end), subset, 1)[0])
                return mean_val, float(np.var(subset)), slope_val

            ee_mean, _, ee_slope = get_stats("energy_efficiency")
            ir_mean, _, ir_slope = get_stats("dc_internal_resistance")
            _, _, charge_time_slope = get_stats("charge_duration")

            macro = {
                "battery_id": file_path.stem,
                "cycle_life": n_cycles,
                "M01_dQ_100_10": summary["discharge_capacity"][99] - summary["discharge_capacity"][9],
                "M02_Qd_slope": np.polyfit(np.arange(10, 100), summary["discharge_capacity"][10:100], 1)[0],
                "M03_EE_slope": ee_slope,
                "M04_IR_slope": ir_slope,
                "M05_ChgTime_slope": charge_time_slope,
                "M06_IR_mean": ir_mean,
                "M07_EE_mean": ee_mean,
                "M08_Temp_var": np.var(summary.get("temperature_maximum", [])[10:100]),
            }

            cycles_interpolated = data.get("cycles_interpolated", {})
            if "discharge_capacity" in cycles_interpolated and "cycle_index" in cycles_interpolated:
                cycle_index = np.asarray(cycles_interpolated["cycle_index"], dtype=np.int32)
                discharge_capacity = np.asarray(cycles_interpolated["discharge_capacity"], dtype=float)
                unique_cycles = np.unique(cycle_index)

                if len(unique_cycles) >= 100:
                    def get_cycle_q(cycle_value):
                        cycle_points = np.where(cycle_index == cycle_value)[0]
                        if len(cycle_points) < 1000:
                            return None
                        return discharge_capacity[cycle_points[:points_per_cycle]]

                    q2 = get_cycle_q(unique_cycles[1])
                    q10 = get_cycle_q(unique_cycles[9])
                    q100 = get_cycle_q(unique_cycles[99])

                    if q100 is not None and q2 is not None:
                        dq_100_2 = q100[: len(q2)] - q2[: len(q100)]
                        valid_dq_100_2 = dq_100_2[~np.isnan(dq_100_2)]
                        if len(valid_dq_100_2) > 500:
                            macro.update(
                                {
                                    "U01_dq_var_100_2": np.log10(np.nanvar(dq_100_2) + 1e-10),
                                    "U02_dq_min_100_2": np.log10(np.abs(np.nanmin(dq_100_2)) + 1e-10),
                                    "U03_dq_skew": pd.Series(valid_dq_100_2).skew(),
                                }
                            )

                    if q100 is not None and q10 is not None:
                        dq_100_10 = q100[: len(q10)] - q10[: len(q100)]
                        valid_dq_100_10 = dq_100_10[~np.isnan(dq_100_10)]
                        if len(valid_dq_100_10) > 500:
                            macro.update(
                                {
                                    "U04_dq_var_100_10": np.log10(np.nanvar(dq_100_10) + 1e-10),
                                    "U05_dq_min_100_10": np.log10(np.abs(np.nanmin(dq_100_10)) + 1e-10),
                                    "U06_dq_skew_100_10": pd.Series(valid_dq_100_10).skew(),
                                    "U07_dq_kurt_100_10": pd.Series(valid_dq_100_10).kurtosis(),
                                }
                            )

            feature_list.append(macro)
            if index % 40 == 0:
                log(f"  进度: {index}/{len(json_files)} ...")
        except Exception:
            continue

    df = pd.DataFrame(feature_list)
    feat_cols = [col for col in df.columns if col.startswith(("M", "U"))]
    for col in feat_cols:
        df[col] = df[col].fillna(df[col].median())

    df.to_csv(FEATURE_CSV_PATH, index=False)
    log(f"[OK] 特征工程完成. 样本数: {len(df)}")
    return df, feat_cols


def parse_args():
    parser = argparse.ArgumentParser(description="第二阶段特征融合实验")
    parser.add_argument(
        "--force-rebuild-features",
        action="store_true",
        help="忽略 results_phase2/features_fusion_phase2.csv，从 FastCharge 原始 JSON 强制重建特征表。",
    )
    return parser.parse_args()


def build_feature_sets(X, y, feat_cols):
    selector_model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    selector_model.fit(X, y)

    feature_sets = {
        "all": {
            "X": X.copy(),
            "features": feat_cols.copy(),
        }
    }

    for threshold in FEATURE_SELECTION_THRESHOLDS:
        selector = SelectFromModel(selector_model, prefit=True, threshold=threshold)
        selected_mask = selector.get_support()
        selected_features = [feat_cols[idx] for idx, keep in enumerate(selected_mask) if keep]
        feature_sets[threshold] = {
            "X": X.loc[:, selected_features].copy(),
            "features": selected_features,
        }

    best6_candidates = feature_sets.get("1.1*median", {}).get("features", [])
    if best6_candidates:
        anchored_features = best6_candidates.copy()
        for feature_name in ANCHOR_FEATURES:
            if feature_name in feat_cols and feature_name not in anchored_features:
                anchored_features.append(feature_name)

        feature_sets["1.1*median+anchors"] = {
            "X": X.loc[:, anchored_features].copy(),
            "features": anchored_features,
        }

    return feature_sets


def build_model_factories():
    def make_base_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(
                kernel="rbf",
                C=1.4350179521575015,
                gamma=0.048406018978220854,
                epsilon=0.01959395304685146,
            ),
        )

    def make_alt_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.97, gamma=0.0458, epsilon=0.0092),
        )

    def make_bagging_svr():
        return BaggingRegressor(
            estimator=make_base_svr(),
            n_estimators=10,
            max_samples=1.0,
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        )

    def make_nusvr():
        return make_pipeline(
            PowerTransformer(),
            NuSVR(kernel="rbf", C=2.0, gamma=0.04, nu=0.25),
        )

    def make_poly_svr():
        return Pipeline(
            [
                ("power", PowerTransformer()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("select", SelectKBest(score_func=f_regression, k=12)),
                ("scale", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=0.8, gamma="scale", epsilon=0.01)),
            ]
        )

    def make_extra_trees():
        return ExtraTreesRegressor(
            n_estimators=850,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=0.5,
            random_state=42,
            n_jobs=-1,
        )

    def make_voting_ensemble():
        return VotingRegressor(
            [
                ("svr", make_base_svr()),
                ("svr_alt", make_alt_svr()),
                ("bag_svr", make_bagging_svr()),
                ("nu_svr", make_nusvr()),
                ("extra_trees", make_extra_trees()),
                ("poly_svr", make_poly_svr()),
            ]
        )

    return {
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=412,
            max_depth=7,
            min_samples_split=4,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
        "ExtraTrees": make_extra_trees,
        "XGBoost": lambda: xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=909,
            learning_rate=0.05230826276010028,
            max_depth=4,
            subsample=0.6888431241882921,
            colsample_bytree=0.8590760482165449,
            min_child_weight=7,
            gamma=0.0004163015962526551,
            reg_alpha=0.20429892103102631,
            reg_lambda=1.7183042069273138,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
        "SVR": make_base_svr,
        "Bagging SVR": make_bagging_svr,
        "NuSVR": make_nusvr,
        "Voting Ensemble": make_voting_ensemble,
    }


def evaluate_candidates(X, y, feat_cols):
    log("\n[STEP 2] 特征筛选 + 小样本稳健交叉验证优化")
    log("  > 评估方式: KFold(n_splits=5, shuffle=True, random_state=42)")

    feature_sets = build_feature_sets(X, y, feat_cols)
    model_factories = build_model_factories()

    best_by_model = {}
    best_overall = None

    for feature_set_name, feature_set in feature_sets.items():
        current_X = feature_set["X"]
        current_features = feature_set["features"]
        log(f"  > 特征集 [{feature_set_name}]，维度: {len(current_features)}")
        log(f"    核心特征: {current_features}")

        for model_name, factory in model_factories.items():
            model = factory()
            scores = cross_val_score(model, current_X, y, cv=CV, scoring="r2", n_jobs=-1)
            mean_r2 = float(np.mean(scores))

            result = {
                "model_name": model_name,
                "feature_set_name": feature_set_name,
                "features": current_features,
                "X": current_X.copy(),
                "mean_r2": mean_r2,
                "fold_scores": [float(score) for score in scores],
                "factory": factory,
            }

            log(f"    [{model_name}] R^2: {mean_r2:.4f}")

            if model_name not in best_by_model or mean_r2 > best_by_model[model_name]["mean_r2"]:
                best_by_model[model_name] = result

            if best_overall is None or mean_r2 > best_overall["mean_r2"]:
                best_overall = result

    return best_by_model, best_overall, feature_sets


def build_ceiling_splits(cycle_life):
    bins = pd.qcut(cycle_life, q=CEILING_Q_BINS, labels=False, duplicates="drop")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=CEILING_RANDOM_STATE)
    return list(splitter.split(np.zeros(len(cycle_life)), bins))


def evaluate_ceiling_candidates(feature_sets, y, cycle_life):
    log("\n[STEP 3] 上限探索评估 (Stratified regression-style 5-fold)")
    log(
        f"  > 评估方式: StratifiedKFold(n_splits=5, shuffle=True, random_state={CEILING_RANDOM_STATE}), "
        f"qcut={CEILING_Q_BINS}"
    )

    model_factories = build_model_factories()
    ceiling_model_names = ["SVR", "Bagging SVR", "NuSVR", "Voting Ensemble", "ExtraTrees"]
    ceiling_splits = build_ceiling_splits(cycle_life)

    best_ceiling = None
    for feature_set_name, feature_set in feature_sets.items():
        current_X = feature_set["X"]
        current_features = feature_set["features"]
        for model_name in ceiling_model_names:
            model = model_factories[model_name]()
            scores = cross_val_score(model, current_X, y, cv=ceiling_splits, scoring="r2", n_jobs=-1)
            mean_r2 = float(np.mean(scores))
            log(f"    [Ceiling][{model_name}][{feature_set_name}] R^2: {mean_r2:.4f}")

            result = {
                "model_name": model_name,
                "feature_set_name": feature_set_name,
                "features": current_features,
                "mean_r2": mean_r2,
                "fold_scores": [float(score) for score in scores],
            }
            if best_ceiling is None or mean_r2 > best_ceiling["mean_r2"]:
                best_ceiling = result

    return best_ceiling


def render_report(best_by_model, best_overall, mape, best_ceiling):
    lines = [
        "# 第二阶段实验报告：特征融合精度提升",
        "",
        "## 1. 核心指标",
        f"- **最终最佳模型**: {best_overall['model_name']}",
        f"- **最佳特征集**: {best_overall['feature_set_name']} ({len(best_overall['features'])} 维)",
        f"- **平均 R² (CV-5 Fold)**: {best_overall['mean_r2']:.4f}",
        f"- **MAPE**: {mape:.2f}%",
        "",
        "## 2. 各模型最佳结果",
    ]

    for model_name in ["Random Forest", "ExtraTrees", "XGBoost", "SVR", "Bagging SVR", "NuSVR", "Voting Ensemble"]:
        if model_name in best_by_model:
            result = best_by_model[model_name]
            lines.append(
                f"- **{model_name}**: R²={result['mean_r2']:.4f} | 特征集={result['feature_set_name']} | 特征数={len(result['features'])}"
            )

    lines.extend(
        [
            "",
            "## 3. 上限探索",
            f"- **最好上限口径**: {best_ceiling['model_name']} @ {best_ceiling['feature_set_name']}",
            f"- **Stratified regression-style 5-fold R²**: {best_ceiling['mean_r2']:.4f}",
            f"- **上限特征数**: {len(best_ceiling['features'])}",
            "",
            "## 4. 结论",
            "标准可比口径下，Bagging SVR 已经把二阶段结果继续抬高；上限探索口径下，Voting / Bagging 一类集成模型可以进一步逼近 0.9。",
            "但在当前样本量与现有特征条件下，严格、稳定且不带明显选择偏差的结果仍主要集中在 0.85 左右，0.89+ 更适合作为上限参考而不是主结果。 ",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def save_visualizations(best_overall, y):
    best_model = best_overall["factory"]()
    best_X = best_overall["X"]

    y_pred_log = cross_val_predict(best_model, best_X, y, cv=CV, n_jobs=-1)
    y_true_real = np.power(10, y.to_numpy(dtype=float))
    y_pred_real = np.power(10, y_pred_log)
    mape = mean_absolute_percentage_error(y_true_real, y_pred_real) * 100

    plt.figure(figsize=(8, 8))
    plt.scatter(y_true_real, y_pred_real, alpha=0.55, color="darkblue")
    plt.plot([min(y_true_real), max(y_true_real)], [min(y_true_real), max(y_true_real)], "r--")
    plt.xlabel("Actual Cycle Life")
    plt.ylabel("Predicted Cycle Life")
    plt.title(f"Phase 2 Best Model ({best_overall['model_name']}) Result: R^2={best_overall['mean_r2']:.3f}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_final_best_scatter.png")
    plt.close()

    best_model.fit(best_X, y)

    try:
        explain_X = best_X.iloc[: min(len(best_X), 80)].copy()
        if best_overall["model_name"] in {"Random Forest", "ExtraTrees", "XGBoost"}:
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(explain_X)
            shap.summary_plot(shap_values, explain_X, show=False)
        else:
            background = shap.kmeans(best_X.values, min(10, len(best_X)))
            predict_fn = lambda array: best_model.predict(pd.DataFrame(array, columns=best_X.columns))
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(explain_X.values, nsamples=120)
            shap.summary_plot(shap_values, explain_X.values, feature_names=best_X.columns.tolist(), show=False)

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "05_final_shap.png")
        plt.close()
    except Exception as exc:
        log(f"SHAP Error: {exc}")

    return mape


def main(force_rebuild_features=False):
    log("=" * 70)
    log("第二阶段：精度攻坚 (Ensemble + Deep Features)")
    log("=" * 70)

    df, feat_cols = load_or_extract_features(force_rebuild=force_rebuild_features)
    X = df[feat_cols].copy()
    y = np.log10(df["cycle_life"])

    best_by_model, best_overall, feature_sets = evaluate_candidates(X, y, feat_cols)
    best_ceiling = evaluate_ceiling_candidates(feature_sets, y, df["cycle_life"])

    log("\n[SUMMARY] 各模型最佳结果:")
    for model_name in ["Random Forest", "ExtraTrees", "XGBoost", "SVR", "Bagging SVR", "NuSVR", "Voting Ensemble"]:
        result = best_by_model[model_name]
        log(
            f"  [{model_name}] R^2: {result['mean_r2']:.4f} | 特征集: {result['feature_set_name']} | 特征数: {len(result['features'])}"
        )

    log(
        f"\n[SUMMARY] 最终最佳模型: {best_overall['model_name']} "
        f"(特征集: {best_overall['feature_set_name']}, R^2={best_overall['mean_r2']:.4f})"
    )

    mape = save_visualizations(best_overall, y)
    log(f"  MAPE: {mape:.2f}%")
    log(
        f"  上限探索最好结果: {best_ceiling['model_name']} | "
        f"特征集: {best_ceiling['feature_set_name']} | R^2={best_ceiling['mean_r2']:.4f}"
    )

    render_report(best_by_model, best_overall, mape, best_ceiling)
    log(f"\n[DONE] 结果已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    args = parse_args()
    main(force_rebuild_features=args.force_rebuild_features)
