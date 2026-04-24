from __future__ import annotations

import json
from html import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from predictor import BatteryPredictor


@st.cache_resource
def load_predictor() -> BatteryPredictor:
    return BatteryPredictor()


def format_profile_option(option_map: dict[str, dict], profile_key: str) -> str:
    profile = option_map[profile_key]
    return f"{profile['display_name']} | 至少 {profile['required_cycles']} 圈 | {profile['feature_count']} 维"


def format_reference_value(value: object, digits: int) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def format_reference_percent(value: object) -> str:
    formatted = format_reference_value(value, 2)
    return "-" if formatted == "-" else f"{formatted}%"


def render_sidebar_header() -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-shell">
            <div class="sidebar-eyebrow">CONTROL PANEL</div>
            <div class="sidebar-title">预测控制台</div>
            <div class="sidebar-desc">上传电池 JSON 后，系统会自动识别可用圈数、推荐部署版本，并输出寿命预测结果。</div>
            <div class="sidebar-chip-row">
                <span class="sidebar-chip">v2 部署</span>
                <span class="sidebar-chip">80/100 圈</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_section(title: str, desc: str | None = None) -> None:
    desc_html = f'<div class="sidebar-section-desc">{escape(desc)}</div>' if desc else ""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-section">
            <div class="sidebar-section-title">{escape(title)}</div>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_rows_card(title: str, rows: list[tuple[str, str]], footer: str | None = None) -> None:
    rows_html = "".join(
        f"""
        <div class="sidebar-meta-item">
            <span>{escape(label)}</span>
            <strong>{escape(value)}</strong>
        </div>
        """
        for label, value in rows
    )
    footer_html = f'<div class="sidebar-card-footer">{escape(footer)}</div>' if footer else ""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-title">{escape(title)}</div>
            <div class="sidebar-meta-grid">{rows_html}</div>
            {footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_notice(message: str, kind: str = "info") -> None:
    kind_class = "sidebar-notice-warn" if kind == "warn" else "sidebar-notice-info"
    st.sidebar.markdown(
        f"""
        <div class="sidebar-notice {kind_class}">
            {escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-shell">
            <div class="hero-kicker">PHASE 4 FINAL DEPLOYMENT</div>
            <h1 class="hero-title">电池寿命预测与可解释性分析</h1>
            <p class="hero-subtitle">
                部署入口已升级为 v2，仅保留 100 圈高精度版和 80 圈平衡版两条对外口径。
            </p>
            <div class="hero-tags">
                <span class="hero-tag">双版本部署</span>
                <span class="hero-tag">100 圈高精度</span>
                <span class="hero-tag">80 圈平衡版</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_context_card(
    available_cycles: int,
    recommended_name: str,
    selected_name: str,
    description: str,
) -> None:
    st.markdown(
        f"""
        <div class="context-card">
            <div class="section-kicker">部署概览</div>
            <div class="context-grid">
                <div class="context-item">
                    <span>样本可用圈数</span>
                    <strong>{available_cycles}</strong>
                </div>
                <div class="context-item">
                    <span>推荐部署版本</span>
                    <strong>{escape(recommended_name)}</strong>
                </div>
                <div class="context-item">
                    <span>当前部署版本</span>
                    <strong>{escape(selected_name)}</strong>
                </div>
            </div>
            <div class="context-desc">{escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_profile_card(
    profile: dict,
    *,
    is_recommended: bool,
    is_selected: bool,
    is_available: bool,
) -> None:
    badges = []
    if is_recommended:
        badges.append('<span class="status-badge badge-rec">推荐</span>')
    if is_selected:
        badges.append('<span class="status-badge badge-cur">当前</span>')
    badges.append(
        '<span class="status-badge badge-ok">可用</span>' if is_available else '<span class="status-badge badge-off">不可用</span>'
    )

    wrapper_class = "profile-card-shell"
    if is_selected:
        wrapper_class += " is-selected"
    elif is_recommended:
        wrapper_class += " is-recommended"

    reference_r2 = format_reference_value(profile.get("reference_r2_log10"), 4)
    reference_mape = format_reference_percent(profile.get("reference_mape_percent"))
    reference_html = ""
    if reference_r2 != "-" or reference_mape != "-":
        reference_html = (
            '<div class="profile-reference">'
            f"Phase 4D 留出验证：R2(log10)={escape(reference_r2)}，MAPE={escape(reference_mape)}"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="{wrapper_class}">
            <div class="profile-top">
                <div class="profile-name">{escape(profile['display_name'])}</div>
                <div class="profile-badges">{''.join(badges)}</div>
            </div>
            <div class="profile-metrics">
                <div><span>所需圈数</span><strong>{profile['required_cycles']}</strong></div>
                <div><span>模型</span><strong>{escape(profile['model_name'])}</strong></div>
                <div><span>特征集</span><strong>{escape(str(profile.get('feature_set_name', '-')))}</strong></div>
                <div><span>特征数</span><strong>{profile['feature_count']}</strong></div>
            </div>
            <div class="profile-desc">{escape(profile['description'])}</div>
            {reference_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{escape(title)}</div>
            <div class="metric-value">{escape(value)}</div>
            <div class="metric-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_range_card(low: int, high: int) -> None:
    st.markdown(
        f"""
        <div class="range-card">
            <div class="range-left">
                <div class="metric-title">置信区间</div>
                <div class="range-value">{low} - {high} 圈</div>
                <div class="metric-subtitle">当前模型给出的预测范围，已作为独立结果卡片展示。</div>
            </div>
            <div class="range-right">
                <div class="range-mini">
                    <span>下界</span>
                    <strong>{low}</strong>
                </div>
                <div class="range-mini">
                    <span>上界</span>
                    <strong>{high}</strong>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_actual_note(predicted_cycles: int, actual_cycles: int) -> None:
    delta = predicted_cycles - actual_cycles
    if delta > 0:
        delta_text = f"高估 {abs(delta)} 圈"
    elif delta < 0:
        delta_text = f"低估 {abs(delta)} 圈"
    else:
        delta_text = "完全一致"

    st.markdown(
        f"""
        <div class="actual-note">
            <div class="actual-note-title">样本完整循环寿命记录为 {actual_cycles} 圈</div>
            <div class="actual-note-subtitle">当前预测为 {predicted_cycles} 圈，和完整记录相比：{delta_text}。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def explain_tree_prediction(
    predictor: BatteryPredictor,
    feature_values: dict[str, float],
    feature_labels: dict[str, str],
):
    x_df = pd.DataFrame([feature_values], columns=predictor.feature_names)
    explainer = shap.TreeExplainer(predictor.model)
    shap_values = explainer.shap_values(x_df)
    shap_array = np.asarray(shap_values)
    shap_row = shap_array if shap_array.ndim == 1 else shap_array[0]
    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=x_df.iloc[0].values,
        feature_names=[feature_labels.get(name, name) for name in predictor.feature_names],
    )

    fig, _ = plt.subplots(figsize=(10, 5.6))
    shap.plots.waterfall(explanation, show=False, max_display=min(12, len(predictor.feature_names)))
    plt.title("单样本 SHAP Waterfall（模型输出尺度：log10 寿命）", fontsize=12, pad=14)
    return fig


def explain_generic_prediction(
    predictor: BatteryPredictor,
    feature_values: dict[str, float],
    feature_labels: dict[str, str],
):
    x_df = pd.DataFrame([feature_values], columns=predictor.feature_names)
    background = np.zeros((1, len(predictor.feature_names)))
    explainer = shap.KernelExplainer(
        lambda array: predictor.model.predict(pd.DataFrame(array, columns=predictor.feature_names)),
        background,
    )
    shap_values = explainer.shap_values(x_df.values, nsamples=120)
    shap_row = np.asarray(shap_values)[0]
    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=x_df.iloc[0].values,
        feature_names=[feature_labels.get(name, name) for name in predictor.feature_names],
    )

    fig, _ = plt.subplots(figsize=(10, 5.6))
    shap.plots.waterfall(explanation, show=False, max_display=min(12, len(predictor.feature_names)))
    plt.title("单样本 SHAP Waterfall（通用解释器）", fontsize=12, pad=14)
    return fig


def render_uploaded_result(predictor: BatteryPredictor, data: dict) -> None:
    available_cycles = predictor.detect_available_cycles(data)
    supported_profiles = predictor.get_supported_profiles(available_cycles)
    recommended_profile = predictor.get_recommended_profile(available_cycles)

    profile_map = {item["profile_key"]: item for item in supported_profiles}
    selectable_keys = [item["profile_key"] for item in supported_profiles]

    render_sidebar_section("部署版本", "你可以沿用推荐版本，也可以手动切换到另一个可用口径。")
    selected_profile = st.sidebar.selectbox(
        "选择部署版本",
        options=selectable_keys,
        index=selectable_keys.index(recommended_profile),
        format_func=lambda key: format_profile_option(profile_map, key),
    )
    selected_meta = predictor.get_profile_meta(selected_profile)
    render_sidebar_rows_card(
        "当前选择",
        rows=[
            ("推荐版本", profile_map[recommended_profile]["display_name"]),
            ("当前选择", selected_meta["display_name"]),
            ("所需圈数", str(selected_meta["required_cycles"])),
            ("模型", str(selected_meta.get("model_name", "-"))),
            ("特征集", str(selected_meta.get("feature_set_name", "-"))),
            ("特征数", str(len(selected_meta.get("feature_names", [])))),
            ("验证R2", format_reference_value(selected_meta.get("phase4d_reference_r2_log10"), 4)),
            ("验证MAPE", format_reference_percent(selected_meta.get("phase4d_reference_mape_percent"))),
        ],
        footer=selected_meta["description"],
    )

    render_context_card(
        available_cycles=available_cycles,
        recommended_name=profile_map[recommended_profile]["display_name"],
        selected_name=selected_meta["display_name"],
        description=selected_meta["description"],
    )

    st.markdown('<div class="section-kicker">版本对比</div>', unsafe_allow_html=True)
    profile_cards = predictor.list_profiles()
    profile_cols = st.columns(len(profile_cards))
    for col, item in zip(profile_cols, profile_cards):
        with col:
            render_profile_card(
                item,
                is_recommended=item["profile_key"] == recommended_profile,
                is_selected=item["profile_key"] == selected_profile,
                is_available=item["profile_key"] in profile_map,
            )

    result = predictor.predict_from_data(data, profile=selected_profile, auto_select=False)

    st.markdown('<div class="section-heading">预测总览</div>', unsafe_allow_html=True)
    metric_cols = st.columns(3)
    with metric_cols[0]:
        render_metric_card("预测寿命", f"{result['predicted_cycles']} 圈", "主预测值")
    with metric_cols[1]:
        render_metric_card("使用窗口", f"{result['required_cycles']} 圈", "本次实际采用的早期窗口")
    with metric_cols[2]:
        render_metric_card("实际可用圈数", str(result.get("available_cycles", available_cycles)), "上传样本包含的可用循环数")

    ci_low, ci_high = result["confidence_interval"]
    render_range_card(ci_low, ci_high)

    if result.get("actual_cycles"):
        render_actual_note(result["predicted_cycles"], result["actual_cycles"])

    st.markdown('<div class="section-heading">解释与特征</div>', unsafe_allow_html=True)
    tab_explain, tab_features = st.tabs(["模型解释", "特征明细"])

    with tab_explain:
        feature_labels = result.get("feature_labels", {})
        try:
            with st.spinner("正在生成 SHAP 解释图..."):
                if predictor.deployment_version == "v2" and hasattr(predictor.model, "estimators_"):
                    fig = explain_tree_prediction(predictor, result["feature_values"], feature_labels)
                else:
                    fig = explain_generic_prediction(predictor, result["feature_values"], feature_labels)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("红色表示该特征推高预测寿命，蓝色表示拉低预测寿命。当前部署模型在 log10(寿命) 空间中完成回归。")
        except Exception as exc:
            st.warning(f"SHAP 解释图生成失败：{exc}")

    with tab_features:
        rows = []
        feature_labels = result.get("feature_labels", {})
        for name in predictor.feature_names:
            rows.append(
                {
                    "特征代码": name,
                    "物理含义": feature_labels.get(name, name),
                    "提取数值": round(float(result["feature_values"].get(name, 0.0)), 6),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if result.get("missing_features"):
            st.warning("以下特征在该样本中缺失，系统已用训练集填充值自动补全：" + "，".join(result["missing_features"]))


def main() -> None:
    st.set_page_config(
        page_title="电池寿命预测与可解释性分析",
        page_icon="🔋",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }
        section[data-testid="stSidebar"] {
            background:
                radial-gradient(circle at top left, rgba(59, 130, 246, 0.18), transparent 26%),
                linear-gradient(180deg, #eef5ff 0%, #f8fbff 46%, #f3f7fc 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.22);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2rem;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            border: 1.5px dashed #93c5fd;
            background: rgba(255, 255, 255, 0.9);
            border-radius: 22px;
            padding-top: 1.15rem;
            padding-bottom: 1.15rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.04);
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #2563eb;
            background: rgba(255, 255, 255, 0.96);
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] div {
            color: #334155;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
            color: #64748b;
        }
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
            border-radius: 16px !important;
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid #dbe5ef;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
        }
        section[data-testid="stSidebar"] label {
            color: #334155 !important;
            font-weight: 700 !important;
        }
        .main {
            background:
                radial-gradient(circle at top left, rgba(148, 163, 184, 0.16), transparent 28%),
                linear-gradient(180deg, #f8fafc 0%, #eef3f8 100%);
        }
        .sidebar-shell,
        .sidebar-card,
        .sidebar-section,
        .sidebar-notice {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.05);
            border-radius: 22px;
        }
        .sidebar-shell {
            padding: 1rem 1rem 1.05rem;
            margin-bottom: 0.9rem;
        }
        .sidebar-eyebrow {
            color: #2563eb;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            margin-bottom: 0.45rem;
        }
        .sidebar-title {
            color: #0f172a;
            font-size: 1.55rem;
            line-height: 1.08;
            font-weight: 900;
            letter-spacing: -0.03em;
            margin-bottom: 0.45rem;
        }
        .sidebar-desc {
            color: #516072;
            font-size: 0.93rem;
            line-height: 1.7;
        }
        .sidebar-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.75rem;
        }
        .sidebar-chip {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.3rem 0.65rem;
            background: rgba(37, 99, 235, 0.08);
            color: #1d4ed8;
            font-size: 0.76rem;
            font-weight: 800;
        }
        .sidebar-section {
            padding: 0.85rem 0.95rem;
            margin: 0.8rem 0 0.6rem;
        }
        .sidebar-section-title {
            color: #0f172a;
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.24rem;
        }
        .sidebar-section-desc {
            color: #64748b;
            font-size: 0.88rem;
            line-height: 1.62;
        }
        .sidebar-card {
            padding: 0.95rem;
            margin-top: 0.75rem;
        }
        .sidebar-card-title {
            color: #0f172a;
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.8rem;
        }
        .sidebar-meta-grid {
            display: grid;
            gap: 0.52rem;
        }
        .sidebar-meta-item {
            background: #f8fbff;
            border: 1px solid #dde7f2;
            border-radius: 14px;
            padding: 0.72rem 0.8rem;
        }
        .sidebar-meta-item span {
            display: block;
            color: #64748b;
            font-size: 0.78rem;
            margin-bottom: 0.2rem;
        }
        .sidebar-meta-item strong {
            display: block;
            color: #0f172a;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .sidebar-card-footer {
            color: #516072;
            font-size: 0.87rem;
            line-height: 1.66;
            margin-top: 0.8rem;
        }
        .sidebar-notice {
            padding: 0.85rem 0.95rem;
            margin-top: 0.8rem;
            font-size: 0.87rem;
            line-height: 1.65;
        }
        .sidebar-notice-info {
            background: linear-gradient(135deg, rgba(219, 234, 254, 0.95), rgba(239, 246, 255, 0.95));
            border-color: #bfdbfe;
            color: #1e3a8a;
        }
        .sidebar-notice-warn {
            background: linear-gradient(135deg, rgba(254, 243, 199, 0.96), rgba(255, 251, 235, 0.96));
            border-color: #fcd34d;
            color: #92400e;
        }
        .hero-shell {
            margin-bottom: 1.6rem;
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            color: #2563eb;
            margin-bottom: 0.7rem;
        }
        .hero-title {
            font-size: clamp(2.2rem, 4.3vw, 4rem);
            line-height: 1.04;
            letter-spacing: -0.04em;
            margin: 0;
            color: #0f172a;
        }
        .hero-subtitle {
            margin: 0.9rem 0 0;
            max-width: 900px;
            color: #5b6474;
            font-size: 1.1rem;
            line-height: 1.7;
        }
        .hero-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }
        .hero-tag {
            border: 1px solid rgba(37, 99, 235, 0.16);
            background: rgba(255, 255, 255, 0.75);
            color: #1d4ed8;
            border-radius: 999px;
            padding: 0.4rem 0.8rem;
            font-size: 0.88rem;
            font-weight: 700;
        }
        .section-kicker {
            color: #64748b;
            font-size: 0.86rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin: 0.2rem 0 0.8rem;
        }
        .section-heading {
            color: #0f172a;
            font-size: 2rem;
            font-weight: 800;
            margin: 2rem 0 1rem;
            letter-spacing: -0.03em;
        }
        .context-card,
        .profile-card-shell,
        .metric-card,
        .range-card,
        .actual-note {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #dbe5ef;
            box-shadow: 0 12px 36px rgba(15, 23, 42, 0.05);
            border-radius: 22px;
        }
        .context-card {
            padding: 1.15rem 1.3rem 1.2rem;
            margin-bottom: 1rem;
        }
        .context-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
        }
        .context-item {
            background: #f8fbff;
            border: 1px solid #d9e7f4;
            border-radius: 16px;
            padding: 0.9rem 1rem;
        }
        .context-item span {
            display: block;
            color: #64748b;
            font-size: 0.88rem;
            margin-bottom: 0.42rem;
        }
        .context-item strong {
            color: #0f172a;
            font-size: 1.32rem;
            line-height: 1.3;
        }
        .context-desc {
            color: #475569;
            font-size: 1rem;
            line-height: 1.85;
        }
        .profile-card-shell {
            padding: 1rem 1.05rem;
            min-height: 228px;
            margin-bottom: 0.5rem;
        }
        .profile-card-shell.is-selected {
            border-color: #2563eb;
            box-shadow: 0 16px 36px rgba(37, 99, 235, 0.12);
        }
        .profile-card-shell.is-recommended {
            border-color: #93c5fd;
        }
        .profile-top {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.8rem;
            margin-bottom: 0.9rem;
        }
        .profile-name {
            color: #0f172a;
            font-size: 1.48rem;
            font-weight: 800;
            line-height: 1.18;
            letter-spacing: -0.03em;
        }
        .profile-badges {
            display: flex;
            flex-wrap: wrap;
            justify-content: flex-end;
            gap: 0.35rem;
        }
        .status-badge {
            border-radius: 999px;
            padding: 0.26rem 0.62rem;
            font-size: 0.74rem;
            font-weight: 800;
            white-space: nowrap;
        }
        .badge-rec {
            background: rgba(251, 191, 36, 0.18);
            color: #b45309;
        }
        .badge-cur {
            background: rgba(37, 99, 235, 0.14);
            color: #1d4ed8;
        }
        .badge-ok {
            background: rgba(22, 163, 74, 0.14);
            color: #15803d;
        }
        .badge-off {
            background: rgba(148, 163, 184, 0.16);
            color: #64748b;
        }
        .profile-metrics {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
            margin-bottom: 0.95rem;
        }
        .profile-metrics div {
            background: #f8fafc;
            border-radius: 14px;
            padding: 0.75rem 0.8rem;
        }
        .profile-metrics span {
            display: block;
            color: #64748b;
            font-size: 0.82rem;
            margin-bottom: 0.28rem;
        }
        .profile-metrics strong {
            color: #0f172a;
            font-size: 1rem;
        }
        .profile-desc {
            color: #526072;
            line-height: 1.75;
            font-size: 0.97rem;
        }
        .profile-reference {
            margin-top: 0.85rem;
            border-top: 1px solid #e2e8f0;
            padding-top: 0.75rem;
            color: #1d4ed8;
            font-size: 0.9rem;
            line-height: 1.6;
            font-weight: 800;
        }
        .metric-card {
            padding: 1.2rem 1.3rem;
            min-height: 160px;
            margin-bottom: 0.75rem;
        }
        .metric-title {
            color: #64748b;
            font-size: 0.96rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }
        .metric-value {
            color: #0f172a;
            font-size: 3rem;
            line-height: 1.06;
            font-weight: 900;
            letter-spacing: -0.04em;
            word-break: break-word;
        }
        .metric-subtitle {
            color: #64748b;
            font-size: 0.92rem;
            line-height: 1.65;
            margin-top: 0.75rem;
        }
        .range-card {
            padding: 1.2rem 1.3rem;
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: center;
            margin: 0.45rem 0 1rem;
        }
        .range-left {
            flex: 1 1 auto;
            min-width: 0;
        }
        .range-value {
            color: #0f172a;
            font-size: clamp(2.3rem, 4vw, 3.6rem);
            line-height: 1.08;
            font-weight: 900;
            letter-spacing: -0.05em;
            word-break: break-word;
        }
        .range-right {
            display: flex;
            gap: 0.7rem;
            flex-shrink: 0;
        }
        .range-mini {
            background: #f8fbff;
            border: 1px solid #d9e7f4;
            border-radius: 16px;
            padding: 0.9rem 1rem;
            min-width: 108px;
        }
        .range-mini span {
            display: block;
            color: #64748b;
            font-size: 0.82rem;
            margin-bottom: 0.28rem;
        }
        .range-mini strong {
            color: #0f172a;
            font-size: 1.4rem;
        }
        .actual-note {
            padding: 1rem 1.15rem;
            background: linear-gradient(135deg, rgba(219, 234, 254, 0.95), rgba(239, 246, 255, 0.95));
            border-color: #bfdbfe;
            margin-bottom: 1rem;
        }
        .actual-note-title {
            color: #0f172a;
            font-size: 1.14rem;
            font-weight: 800;
            margin-bottom: 0.35rem;
        }
        .actual-note-subtitle {
            color: #334155;
            font-size: 0.98rem;
            line-height: 1.7;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 48px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid #dbe5ef;
            padding: 0 1rem;
            font-weight: 700;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(37, 99, 235, 0.1) !important;
            color: #1d4ed8 !important;
            border-color: rgba(37, 99, 235, 0.24) !important;
        }
        @media (max-width: 960px) {
            .context-grid,
            .profile-metrics {
                grid-template-columns: 1fr;
            }
            .range-card {
                flex-direction: column;
                align-items: flex-start;
            }
            .range-right {
                width: 100%;
            }
            .range-mini {
                flex: 1 1 0;
                min-width: 0;
            }
            .metric-value {
                font-size: 2.4rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    predictor = None
    load_error = None
    try:
        with st.spinner("正在加载部署模型..."):
            predictor = load_predictor()
    except Exception as exc:  # pragma: no cover
        load_error = exc

    render_hero()
    render_sidebar_header()
    render_sidebar_section("数据入口", "上传一个 FastCharge 风格的电池 JSON 文件，系统会自动完成特征提取和版本推荐。")
    uploaded_file = st.sidebar.file_uploader("上传电池 JSON 数据", type=["json"])

    if predictor is not None:
        default_meta = predictor.get_profile_meta()
        render_sidebar_rows_card(
            "默认模型信息",
            rows=[
                ("部署版本", str(predictor.deployment_version)),
                ("默认口径", str(default_meta.get("display_name", "-"))),
                ("模型", str(default_meta.get("model_name", "-"))),
                ("所需圈数", str(default_meta.get("required_cycles", "-"))),
                ("特征集", str(default_meta.get("feature_set_name", "-"))),
                ("特征数", str(len(default_meta.get("feature_names", [])))),
                ("验证R2", format_reference_value(default_meta.get("phase4d_reference_r2_log10"), 4)),
            ],
        )
        if predictor.load_notes:
            render_sidebar_notice("检测到模型与当前环境不兼容，系统已自动重建并继续加载。", kind="info")
            for note in predictor.load_notes[-2:]:
                st.sidebar.caption(note)
    else:
        render_sidebar_notice("模型加载失败", kind="warn")

    if load_error is not None:
        st.error(f"加载预测器失败：{load_error}")
        return

    if not uploaded_file:
        st.markdown(
            """
            <div class="context-card">
                <div class="section-kicker">开始使用</div>
                <div class="context-desc">
                    请在左侧上传一个 FastCharge 风格的电池 JSON 文件。上传后，系统会自动识别可用圈数、
                    推荐部署版本、输出寿命预测，并生成对应的 SHAP 解释图。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-heading">交付口径</div>', unsafe_allow_html=True)
        profile_cards = predictor.list_profiles()
        profile_cols = st.columns(len(profile_cards))
        for col, item in zip(profile_cols, profile_cards):
            with col:
                render_profile_card(
                    item,
                    is_recommended=bool(item.get("is_default")),
                    is_selected=False,
                    is_available=True,
                )
        st.caption("Battery Life Predictor v2 | Phase 4 Final Deployment | 80/100 圈双入口")
        return

    try:
        raw_bytes = uploaded_file.getvalue()
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        st.error(f"无法读取上传的 JSON 文件：{exc}")
        return

    try:
        render_uploaded_result(predictor, data)
    except Exception as exc:
        st.error(f"当前样本暂不满足部署入口要求：{exc}")
        return

    st.markdown("---")
    st.caption("Battery Life Predictor v2 | Phase 4 Final Deployment | 80/100 圈双入口")


if __name__ == "__main__":
    main()
