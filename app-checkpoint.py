import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="КомпозитAI — Прогнозирование свойств композитов",
    page_icon="⚗",
    layout="wide",
)

TARGET_MODULUS = "Модуль упругости при растяжении, ГПа"
TARGET_STRENGTH = "Прочность при растяжении, МПа"
TARGET_RATIO = "Соотношение матрица-наполнитель"

UI_FEATURES = [
    ("angle", "Угол нашивки, град", 0.0, 90.0, 1.0, 0),
    ("pitch", "Шаг нашивки", 0.0, 15.0, 0.1, 1),
    ("stitch_density", "Плотность нашивки", 0.0, 90.0, 1.0, 0),
    ("density", "Плотность, кг/м3", 1700.0, 2250.0, 1.0, 0),
    ("modulus_in", "Модуль упругости, ГПа", 2.5, 1911.5, 0.5, 1),
    ("hardener", "Количество отвердителя, м.%", 10.0, 190.0, 0.5, 1),
    ("epoxy", "Содержание эпоксидных групп, %_2", 15.5, 33.0, 0.1, 1),
    ("flash_temp", "Температура вспышки, С_2", 100.0, 413.0, 1.0, 0),
    ("areal_density", "Поверхностная плотность, г/м2", 0.0, 1400.0, 1.0, 0),
    ("resin_cons", "Потребление смолы, г/м2", 30.0, 450.0, 1.0, 0),
]

PRESETS = {
    "typical": {
        "label": "Типовой углепластик",
        "values": {
            "angle": 0.0,
            "pitch": 7.0,
            "stitch_density": 45.0,
            "density": 1980.0,
            "modulus_in": 720.0,
            "hardener": 115.0,
            "epoxy": 22.0,
            "flash_temp": 280.0,
            "areal_density": 500.0,
            "resin_cons": 230.0,
        },
        "rec_low": (
            "Пониженная доля связующего: повышенная жёсткость конструкции "
            "при необходимости контроля пропитки армирующих волокон."
        ),
        "rec_balanced": (
            "Сбалансированное соотношение связующего и наполнителя обеспечивает "
            "стабильную пропитку волокон и воспроизводимые механические свойства."
        ),
    },
    "high_strength": {
        "label": "Высокопрочный режим",
        "values": {
            "angle": 45.0,
            "pitch": 6.5,
            "stitch_density": 58.0,
            "density": 1975.0,
            "modulus_in": 740.0,
            "hardener": 110.5,
            "epoxy": 22.4,
            "flash_temp": 285.0,
            "areal_density": 480.0,
            "resin_cons": 218.0,
        },
        "rec_low": (
            "Пониженная доля связующего (высокая концентрация армирующего волокна): "
            "достигается максимальный модуль упругости, но возрастает риск непропропитки "
            "и микропор. Рекомендуется вакуумная инфузия при повышенной температуре."
        ),
        "rec_balanced": (
            "Оптимальный баланс матрицы и наполнителя для сочетания прочности "
            "и технологичности формования композиционного материала."
        ),
    },
    "min_density": {
        "label": "Минимальная плотность",
        "values": {
            "angle": 90.0,
            "pitch": 8.5,
            "stitch_density": 32.0,
            "density": 1760.0,
            "modulus_in": 610.0,
            "hardener": 102.0,
            "epoxy": 23.5,
            "flash_temp": 270.0,
            "areal_density": 360.0,
            "resin_cons": 185.0,
        },
        "rec_low": (
            "Сниженная доля связующего при уменьшенной плотности помогает снизить "
            "массу изделия; требуется аккуратный контроль качества пропитки."
        ),
        "rec_balanced": (
            "Режим сниженной массы: уменьшенная плотность композита помогает "
            "снизить вес конструкции при сохранении приемлемой жёсткости."
        ),
    },
}


def inject_styles():
    st.markdown(
        """
        <style>
          [data-testid="stAppViewContainer"], .stApp {
            background-color: #f1f5f9 !important;
            color: #0f172a !important;
          }
          [data-testid="stHeader"] {
            background: transparent !important;
          }
          .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
          }

          /* Верхняя шапка */
          .hero-header {
            background: linear-gradient(135deg, #091526 0%, #102038 100%);
            color: #f8fafc;
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
            box-shadow: 0 8px 24px rgba(9, 21, 38, 0.16);
          }
          .hero-title {
            font-size: 23px;
            font-weight: 800;
            margin: 0;
            color: #ffffff;
          }
          .hero-badge {
            display: inline-block;
            background: rgba(45, 212, 191, 0.16);
            color: #5eead4;
            border: 1px solid rgba(45, 212, 191, 0.35);
            font-size: 11px;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            margin-left: 8px;
            vertical-align: middle;
          }
          .hero-sub {
            color: #94a3b8;
            font-size: 13px;
            margin-top: 4px;
          }
          .hero-pills {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
          }
          .hero-pill {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #f8fafc;
            font-size: 12px;
            padding: 7px 12px;
            border-radius: 10px;
          }

          /* Карточка заголовка секции */
          .section-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }

          /* Светлые читабельные кнопки пресетов */
          div.stButton > button {
            background-color: #ffffff !important;
            color: #1e293b !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            padding: 0.45rem 0.9rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
            transition: all 0.15s ease !important;
          }
          div.stButton > button:hover {
            background-color: #f0fdfa !important;
            color: #0f766e !important;
            border-color: #0d9488 !important;
          }
          div.stButton > button p {
            color: inherit !important;
            font-weight: 600 !important;
          }

          /* Карточки параметров: числовое поле + слайдер */
          [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 10px 14px 4px 14px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
          }
          .param-title {
            color: #0f172a;
            font-weight: 600;
            font-size: 12.5px;
            padding-top: 6px;
          }
          [data-testid="stNumberInput"] input {
            background-color: #f8fafc !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 7px !important;
            font-weight: 600 !important;
            font-size: 12.5px !important;
            text-align: right !important;
            padding: 4px 8px !important;
          }
          [data-testid="stSlider"] {
            padding-top: 0 !important;
          }
          [data-testid="stSlider"] [data-testid="stTickBarMin"],
          [data-testid="stSlider"] [data-testid="stTickBarMax"],
          [data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #64748b !important;
            font-size: 11px !important;
          }

          /* Тёмная панель нейросети */
          .nn-panel {
            background: linear-gradient(160deg, #091526 0%, #12223a 100%);
            color: #f8fafc;
            border-radius: 16px;
            padding: 20px;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.2);
            margin-bottom: 14px;
          }
          .nn-kicker {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #5eead4;
          }
          .nn-big {
            font-size: 38px;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.1;
          }
          .nn-sub {
            font-size: 12.5px;
            color: #cbd5e1;
          }
          .ratio-track {
            height: 10px;
            width: 100%;
            background: #38bdf8;
            border-radius: 999px;
            overflow: hidden;
            margin: 6px 0 14px 0;
          }
          .ratio-fill {
            height: 100%;
            background: linear-gradient(90deg, #14b8a6, #2dd4bf);
          }
          .rec-box {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            padding: 12px 14px;
            font-size: 12px;
            color: #cbd5e1;
            line-height: 1.48;
          }

          /* Нижние карточки прогноза */
          .metric-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }
          .metric-kicker {
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            color: #64748b;
            letter-spacing: 0.04em;
            margin-bottom: 8px;
          }
          .metric-num {
            font-size: 28px;
            font-weight: 800;
            color: #0f172a;
            margin-bottom: 6px;
          }
          .metric-ci {
            font-size: 11.5px;
            color: #64748b;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_and_prepare_index(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    if "Unnamed: 0" in df.columns:
        df = df.set_index("Unnamed: 0")
    df.index.name = "id"
    return df


def clip_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    for col in df_out.select_dtypes(include="number").columns:
        q1 = df_out[col].quantile(0.25)
        q3 = df_out[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df_out[col] = df_out[col].clip(lower=lower, upper=upper)
    return df_out


def match_dataset_column(df_columns, ui_label: str):
    target_norm = " ".join(ui_label.lower().replace(",", " ").split())
    for col in df_columns:
        col_norm = " ".join(str(col).lower().replace(",", " ").split())
        if col_norm == target_norm:
            return col
    for col in df_columns:
        col_norm = " ".join(str(col).lower().replace(",", " ").split())
        if target_norm[:14] in col_norm or col_norm[:14] in target_norm:
            return col
    return None


@st.cache_resource
def load_data_and_train():
    df_bp = load_and_prepare_index("X_bp.xlsx")
    df_nup = load_and_prepare_index("X_nup.xlsx")
    df = df_bp.join(df_nup, how="inner", lsuffix="_bp", rsuffix="_nup")
    df = clip_outliers_iqr(df)

    mech_features = [
        c
        for c in df.columns
        if c not in [TARGET_MODULUS, TARGET_STRENGTH, TARGET_RATIO]
    ]
    ratio_features = [c for c in df.columns if c != TARGET_RATIO]

    models = {}
    metrics = {}

    # 1. Модуль упругости при растяжении
    X_m = df[mech_features]
    y_m = df[TARGET_MODULUS]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_m, y_m, test_size=0.30, random_state=42
    )
    pipe_m = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.03,
                max_depth=3,
                random_state=42,
            ),
        ),
    ])
    pipe_m.fit(X_tr, y_tr)
    pred_te = pipe_m.predict(X_te)
    rmse_m = float(np.sqrt(mean_squared_error(y_te, pred_te)))
    models[TARGET_MODULUS] = pipe_m
    metrics[TARGET_MODULUS] = {
        "R2": float(r2_score(y_te, pred_te)),
        "RMSE": rmse_m,
        "MAE": float(mean_absolute_error(y_te, pred_te)),
    }

    # 2. Прочность при растяжении
    y_s = df[TARGET_STRENGTH]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_m, y_s, test_size=0.30, random_state=42
    )
    pipe_s = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.03,
                max_depth=3,
                random_state=42,
            ),
        ),
    ])
    pipe_s.fit(X_tr, y_tr)
    pred_te = pipe_s.predict(X_te)
    rmse_s = float(np.sqrt(mean_squared_error(y_te, pred_te)))
    models[TARGET_STRENGTH] = pipe_s
    metrics[TARGET_STRENGTH] = {
        "R2": float(r2_score(y_te, pred_te)),
        "RMSE": rmse_s,
        "MAE": float(mean_absolute_error(y_te, pred_te)),
    }

    # 3. Соотношение матрица-наполнитель (MLPRegressor)
    X_r = df[ratio_features]
    y_r = df[TARGET_RATIO]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_r, y_r, test_size=0.30, random_state=42
    )
    pipe_r = Pipeline([
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-2,
                learning_rate_init=0.001,
                max_iter=3000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=25,
                random_state=42,
            ),
        ),
    ])
    pipe_r.fit(X_tr, y_tr)
    pred_te = pipe_r.predict(X_te)
    rmse_r = float(np.sqrt(mean_squared_error(y_te, pred_te)))
    models[TARGET_RATIO] = pipe_r
    metrics[TARGET_RATIO] = {
        "R2": float(r2_score(y_te, pred_te)),
        "RMSE": rmse_r,
        "MAE": float(mean_absolute_error(y_te, pred_te)),
    }

    col_map = {
        key: match_dataset_column(mech_features, label)
        for key, label, *_ in UI_FEATURES
    }

    return df, mech_features, ratio_features, col_map, models, metrics


def set_param_value(key: str, val: float):
    v = float(val)
    st.session_state[f"val_{key}"] = v
    st.session_state[f"num_{key}"] = v
    st.session_state[f"slider_{key}"] = v


def on_num_change(key: str):
    st.session_state["active_preset"] = None
    set_param_value(key, st.session_state[f"num_{key}"])


def on_slider_change(key: str):
    st.session_state["active_preset"] = None
    set_param_value(key, st.session_state[f"slider_{key}"])


def apply_preset(preset_key: str):
    st.session_state["active_preset"] = preset_key
    for key, val in PRESETS[preset_key]["values"].items():
        set_param_value(key, float(val))


inject_styles()

try:
    df, mech_features, ratio_features, col_map, models, metrics = load_data_and_train()
except FileNotFoundError as exc:
    st.error(
        f"Не найден файл датасета ({exc}). Поместите X_bp.xlsx и X_nup.xlsx в одну папку с app.py."
    )
    st.stop()

if "active_preset" not in st.session_state:
    apply_preset("high_strength")

st.markdown(
    f"""
    <div class="hero-header">
      <div>
        <div class="hero-title">⚗ КомпозитAI <span class="hero-badge">MLP + ML Suite</span></div>
        <div class="hero-sub">Прогнозирование механических характеристик и нейросетевая рекомендация соотношения матрицы</div>
      </div>
      <div class="hero-pills">
        <div class="hero-pill">Выборка: <strong>{df.shape[0]} записей</strong></div>
        <div class="hero-pill">🟢 Нейросеть: <strong>Готова (MLP 10→64→32→1)</strong></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "1. Калькулятор и рекомендация (Нейросеть)",
    "2. Обучение нейросети и метрики",
    "3. Разведочный анализ и нормализация",
])

with tab1:
    st.markdown(
        """
        <div class="section-card">
          <div style="font-size:17px;font-weight:700;color:#0f172a;">Технологические и структурные параметры композита</div>
          <div style="font-size:12.5px;color:#64748b;margin-top:2px;">Задайте параметры вручную или выберите типовой технологический режим</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_col1, p_col2, p_col3, _ = st.columns([1.3, 1.3, 1.3, 2.5])
    with p_col1:
        st.button(
            "Типовой углепластик",
            on_click=apply_preset,
            args=("typical",),
            use_container_width=True,
        )
    with p_col2:
        st.button(
            "Высокопрочный режим",
            on_click=apply_preset,
            args=("high_strength",),
            use_container_width=True,
        )
    with p_col3:
        st.button(
            "Минимальная плотность",
            on_click=apply_preset,
            args=("min_density",),
            use_container_width=True,
        )

    left_col, right_col = st.columns([1.55, 1.0], gap="large")

    ui_values = {}
    with left_col:
        grid_l, grid_r = st.columns(2, gap="medium")
        for idx, (key, label, min_v, max_v, step_v, dec) in enumerate(UI_FEATURES):
            target_box = grid_l if idx % 2 == 0 else grid_r
            fmt = "%.0f" if dec == 0 else f"%.{dec}f"
            with target_box:
                with st.container(border=True):
                    top_l, top_r = st.columns([2.2, 1.0], vertical_alignment="center")
                    with top_l:
                        st.markdown(f'<div class="param-title">{label}</div>', unsafe_allow_html=True)
                    with top_r:
                        st.number_input(
                            label,
                            min_value=float(min_v),
                            max_value=float(max_v),
                            step=float(step_v),
                            format=fmt,
                            key=f"num_{key}",
                            label_visibility="collapsed",
                            on_change=on_num_change,
                            args=(key,),
                        )
                    st.slider(
                        label,
                        min_value=float(min_v),
                        max_value=float(max_v),
                        step=float(step_v),
                        format=fmt,
                        key=f"slider_{key}",
                        label_visibility="collapsed",
                        on_change=on_slider_change,
                        args=(key,),
                    )
                    ui_values[key] = float(st.session_state[f"val_{key}"])

    mech_row = {col: float(df[col].mean()) for col in mech_features}
    for key, val in ui_values.items():
        mapped_col = col_map.get(key)
        if mapped_col in mech_row:
            mech_row[mapped_col] = float(val)

    X_mech_input = pd.DataFrame([mech_row])[mech_features]
    pred_modulus = float(models[TARGET_MODULUS].predict(X_mech_input)[0])
    pred_strength = float(models[TARGET_STRENGTH].predict(X_mech_input)[0])

    ratio_row = dict(mech_row)
    ratio_row[TARGET_MODULUS] = pred_modulus
    ratio_row[TARGET_STRENGTH] = pred_strength
    X_ratio_input = pd.DataFrame([ratio_row])[ratio_features]
    pred_ratio = float(models[TARGET_RATIO].predict(X_ratio_input)[0])

    safe_ratio = max(0.05, pred_ratio)
    matrix_pct = (safe_ratio / (1.0 + safe_ratio)) * 100.0
    filler_pct = 100.0 - matrix_pct

    preset_cfg = PRESETS.get(st.session_state.get("active_preset"), PRESETS["high_strength"])
    rec_text = preset_cfg["rec_low"] if pred_ratio < 1.8 else preset_cfg["rec_balanced"]

    ci_m = 1.96 * metrics[TARGET_MODULUS]["RMSE"]
    ci_s = 1.96 * metrics[TARGET_STRENGTH]["RMSE"]

    with right_col:
        st.markdown(
            f"""
            <div class="nn-panel">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span class="nn-kicker">Нейросетевая рекомендация (MLP)</span>
                <span style="font-size:11px;background:rgba(255,255,255,0.08);padding:2px 8px;border-radius:6px;color:#cbd5e1;">ReLU / SiLU</span>
              </div>
              <div class="nn-sub" style="margin-bottom:6px;">Рекомендуемое соотношение матрицы (матрица / наполнитель)</div>
              <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
                <span class="nn-big">{pred_ratio:.2f}</span>
                <span class="nn-sub">({matrix_pct:.1f}% матрица / {filler_pct:.1f}% наполнитель)</span>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:11.5px;color:#e2e8f0;">
                <span>Матрица (связующее): {matrix_pct:.1f}%</span>
                <span>Наполнитель: {filler_pct:.1f}%</span>
              </div>
              <div class="ratio-track">
                <div class="ratio-fill" style="width:{matrix_pct:.1f}%;"></div>
              </div>
              <div class="rec-box">
                <div style="font-weight:700;color:#f8fafc;margin-bottom:4px;">ⓘ Технологическая рекомендация по режиму:</div>
                <div>{rec_text}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_left, m_right = st.columns(2, gap="medium")
        with m_left:
            st.markdown(
                f"""
                <div class="metric-box">
                  <div class="metric-kicker">Прогноз: модуль упругости при растяжении</div>
                  <div class="metric-num">{pred_modulus:.1f} <span style="font-size:14px;font-weight:600;color:#64748b;">ГПа</span></div>
                  <div class="metric-ci">Доверительный интервал: {pred_modulus - ci_m:.1f} – {pred_modulus + ci_m:.1f} ГПа</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m_right:
            st.markdown(
                f"""
                <div class="metric-box">
                  <div class="metric-kicker">Прогноз: прочность при растяжении</div>
                  <div class="metric-num">{pred_strength:.0f} <span style="font-size:14px;font-weight:600;color:#64748b;">МПа</span></div>
                  <div class="metric-ci">Доверительный интервал: {pred_strength - ci_s:.0f} – {pred_strength + ci_s:.0f} МПа</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    st.markdown("### Метрики моделей на тестовой выборке (30%)")
    metrics_df = (
        pd.DataFrame(metrics)
        .T.rename_axis("Целевая переменная")
        .reset_index()
    )
    st.dataframe(metrics_df, use_container_width=True)
    st.caption(
        "Разбиение выборки: 70% train / 30% test, random_state=42. "
        "Выбросы обработаны методом ограничения по границам 1.5 * IQR."
    )

with tab3:
    st.markdown(f"### Объединённый датасет ({df.shape[0]} строк, {df.shape[1]} столбцов)")
    st.dataframe(df.head(20), use_container_width=True)