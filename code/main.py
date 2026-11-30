import base64
import gzip
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

# ============================================================
# 앱 설정
# ============================================================
st.set_page_config(
    page_title="서울 기온·공공자전거 선형회귀",
    page_icon="📈",
    layout="wide",
)

st.title("📈 서울 기온과 공공자전거 선형회귀 분석")
st.caption("2026년 1월~6월 자료 | 월별 기온 6개와 일별 자전거 대여량 181개를 구분해 분석")

# ============================================================
# 원본 CSV 내장: 별도 업로드나 외부 인터넷 연결이 필요 없습니다.
# 기상청 ASOS 월자료 + 서울 공공자전거 일별 대여건수 자료
# ============================================================
WEATHER_CSV_GZ_B64 = """H4sIAGMiDWsC/32PwUoDMRCG74W+g8cKsyEzk+wm575Kr30Ab8uqB/GgxyIr7E3xVChiwULBx9lN8RWcrCkopm5g8mfyf/lnP9/34akO3T18b8PLNYTHXbht4XB30791/XYdVs+zj/X8PHXCa9tv8v3Q1T/7f53/e86GZnW4rIemHZpudiHfcrlY/KZOeKYT1A7CVRsetkCaykIjFKxKkK1SDlArggJZarzWiDYJogwsLlVBpTwUBOiUEZakjggRJqFdhmVwkiJRHlhJCsZkPsLMOoksbABHhMFHIhaWw0gY9EnoKoNaQC8/TFb8aEQxSrxTaViLaQKrTYYWMOXJKxY4DhJfi0R5DJY1nXwB830qmzQCAAA="""
BIKE_CSV_GZ_B64 = """H4sIAK8hDWsC/12XO46oNQyFe5YxNUh+J9kdJQUFHTSwAhokOpDYD1yJLeDYubrHSNPMmfyxj/3Fyfz7x18f/3z/7acff/3085+ffvnh4+v369+//f7pu58+vvoQkviGOH/yb7LEHEVJ0VZQoKhXZN1jpV1RlimKnmJs5vF5pLiU1xDXFYmYUdz3c0kVxVMrly0QmVJUDxEUy9HWRSiWI+KxJ19HviwOitfR8tgj0HW0ZK0R6Dly9M7XkbPOlbtKt2xEv45s08aCyHVkR/MLELna4YZ5SjmK4CGWI3Yan19H4rKH6FUlGj2S68jdBwxSjhbP6NeRh4aheEq08bleR7mjYTu0HBGtL6WTRlGDiFC8NnXTMRTL5jm0ULSizs4Qq3EkNvYsm7b32PPaVFUonTSKkikN8doMOgs/LxSdbGGgQjHijECF4pLjY+V1tPIgYUEKRTcZBSkULassKEaVbp9AsRzR2uPzQjF9Mop1uESAJWkUt7lg8oXidhX8vFB0kYOBpB3xxjwLxZWnC20Wikf3GeJ1dGTPQNfRWb6xHYXioe1f8tRmKfaGlLRZOvk9ajfNzX7G1zfN4w4zQN9UM9Eh1gwgI0Vx1QBjGYHqxOSgDRRv4feKhZ8XSsd4rCyUMqWF0fkZggGmjRKTxR6bXkv7fznxs+SMYtT3rD6+X6UuO2NtmeLDguKppRkLa1o4MXn4RrVs5aZoq3g6Or0WT3ml0GhKAcVCJphBEZVWt40MypjkFYRQFFOc6MvIa1c0DsfSSjvL+Yw5aDvLaTRUrh10w41lzSVr3gWCqpQaBtGs0WRLDBXVdiwb6mgNJ6c5ONfWdObJgivbms40zD4SK8NZm5nuNZx3mQeIxWcsPphW8Zl8HDhx1oAyn0VjbRtjJcyrCOW85tZY660eGylUKy1PjqG6WqVRXG5nxwhL05BKHMYcGtKsbqAL6aaRL2xPUco5DwQza0wv0OiiMU2gBTNrTO/gGztER6Mzor3RN8orr2nmWIam1O8IALUpzVcATAD/zGNOgINqt43zZYXqtaZ5AsdSaw8GFfOHo+ZcUFSjExN48vjjkUhlBCtredHAHe/NY0YjMlALyNzVD+7wiNwkuAO/ruVdiWp1zXc4uuDXtSQVVe+1+GT2R2RewaOQTWS+vc5Gtb3ly2/k222TmUMTKRqYQgOZD6WxQQPpsRYWp4FU/9/aniL5VsN039zcPKPVFDFyrGPzKELYyuYxD1WMXdtYqgxq86hHRtN6akoW58vaeJTawidCPErtIOfxpma+bOGBFA9TMpya8TD1/D/HUO1W5r8QB9VupR0bareStw+1HSfSuC+/E6iE+TambsFD7V76gmMVD1NNHIZar5UtB0v25mZswsT4nUBfY4P1BgaMhniU5itZxg6nXlu0sboFqZoutNCQcr6txtJumppjKxtSVx0ePk9Nn8He1NxwruNNzfssHjm8puHEic+Xe97YI9p5kztw3zc28w5McP4Do/B+KlcPAAA="""


def read_embedded_csv(encoded_text: str) -> pd.DataFrame:
    raw = gzip.decompress(base64.b64decode(encoded_text.strip()))
    return pd.read_csv(BytesIO(raw), encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_data():
    weather_df = read_embedded_csv(WEATHER_CSV_GZ_B64)
    bike_df = read_embedded_csv(BIKE_CSV_GZ_B64)

    weather_required = [
        "일시", "평균기온(°C)", "평균최고기온(°C)", "평균최저기온(°C)"
    ]
    bike_required = ["대여일자", "대여건수"]

    missing_weather = [c for c in weather_required if c not in weather_df.columns]
    missing_bike = [c for c in bike_required if c not in bike_df.columns]
    if missing_weather:
        raise ValueError(f"기온 자료에 필요한 열이 없습니다: {missing_weather}")
    if missing_bike:
        raise ValueError(f"자전거 자료에 필요한 열이 없습니다: {missing_bike}")

    # 월별 기온 자료: 2026-01 ~ 2026-06
    weather_df["일시"] = pd.to_datetime(
        weather_df["일시"].astype(str), format="%Y-%m", errors="coerce"
    )
    for col in weather_required[1:]:
        weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")
    weather_df = weather_df.dropna(
        subset=["일시", "평균기온(°C)", "평균최고기온(°C)", "평균최저기온(°C)"]
    ).copy()
    weather_df["월"] = weather_df["일시"].dt.month.astype(int)
    weather_df = weather_df.sort_values("일시").reset_index(drop=True)

    # 일별 자전거 자료: 2026-01-01 ~ 2026-06-30
    bike_df["대여일자"] = pd.to_datetime(bike_df["대여일자"], errors="coerce")
    bike_df["대여건수"] = pd.to_numeric(bike_df["대여건수"], errors="coerce")
    bike_df = bike_df.dropna(subset=["대여일자", "대여건수"]).copy()
    bike_df["대여건수"] = bike_df["대여건수"].astype(float)

    # 날짜가 중복되어 있으면 해당 날짜의 대여 건수를 합산
    bike_df = (
        bike_df.groupby("대여일자", as_index=False)["대여건수"]
        .sum()
        .sort_values("대여일자")
        .reset_index(drop=True)
    )
    bike_df["월"] = bike_df["대여일자"].dt.month.astype(int)
    bike_df["경과일"] = (
        bike_df["대여일자"] - bike_df["대여일자"].min()
    ).dt.days

    # 7일 이동평균: 일별 요동을 완화해 중기적인 흐름을 확인
    bike_df["7일 이동평균"] = bike_df["대여건수"].rolling(
        window=7, center=True, min_periods=4
    ).mean()

    # 자료의 범위와 행 수 검증
    expected_dates = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    if len(weather_df) != 6 or weather_df["월"].tolist() != [1, 2, 3, 4, 5, 6]:
        raise ValueError("기온 자료가 2026년 1~6월의 월별 6개 자료인지 확인해 주세요.")
    if len(bike_df) != 181 or not bike_df["대여일자"].reset_index(drop=True).equals(
        pd.Series(expected_dates, name="대여일자")
    ):
        raise ValueError("자전거 자료가 2026년 1월 1일~6월 30일의 일별 181개 자료인지 확인해 주세요.")

    return weather_df, bike_df


def fit_linear_regression(x, y):
    x_values = np.asarray(x, dtype=float).reshape(-1, 1)
    y_values = np.asarray(y, dtype=float)
    model = LinearRegression()
    model.fit(x_values, y_values)
    predicted = model.predict(x_values)
    return model, predicted, float(model.coef_[0]), float(model.intercept_), float(model.score(x_values, y_values))


def add_regression_metrics(slope, intercept, r_squared, slope_unit):
    col1, col2, col3 = st.columns(3)
    col1.metric("기울기", f"{slope:,.2f} {slope_unit}")
    col2.metric("절편", f"{intercept:,.2f}")
    col3.metric("결정계수 R²", f"{r_squared:.3f}")


try:
    weather, bike = load_data()
except Exception as exc:
    st.error("데이터를 불러오거나 검증하는 중 오류가 발생했습니다.")
    st.exception(exc)
    st.stop()

# 월별 자전거 통계: 월별 평균 '하루 대여 건수'와 월 총 대여 건수를 별도 계산
bike_monthly = (
    bike.groupby("월", as_index=False)
    .agg(
        월평균_일대여건수=("대여건수", "mean"),
        월총대여건수=("대여건수", "sum"),
        관측일수=("대여일자", "nunique"),
    )
)
monthly = (
    weather.merge(bike_monthly, on="월", how="inner")
    .sort_values("월")
    .reset_index(drop=True)
)

# ============================================================
# 데이터 개요
# ============================================================
st.subheader("데이터 구성")
c1, c2, c3, c4 = st.columns(4)
c1.metric("월별 기온", f"{len(weather)}개")
c2.metric("일별 자전거", f"{len(bike)}개")
c3.metric("분석 시작", bike["대여일자"].min().strftime("%Y-%m-%d"))
c4.metric("분석 종료", bike["대여일자"].max().strftime("%Y-%m-%d"))
st.info(
    "기온은 월별 자료 6개, 자전거 대여량은 일별 자료 181개입니다. "
    "두 자료를 함께 비교하는 마지막 그래프에서만 자전거 일별 자료를 월평균으로 집계합니다."
)
st.divider()

# ============================================================
# 그래프 1: 월별 평균기온
# ============================================================
st.header("1. 🌡️ 월별 서울 평균기온")
st.write(
    "월별 평균기온의 흐름을 꺾은선으로 나타냈습니다. "
    "세로 오차 막대는 평균최저기온~평균최고기온 범위이며, "
    "빨간 점선은 6개 월별 관측값에 맞춘 선형회귀 직선입니다."
)
wx = weather["월"].to_numpy(dtype=float)
wy = weather["평균기온(°C)"].to_numpy(dtype=float)
w_model, w_pred, w_slope, w_intercept, w_r2 = fit_linear_regression(wx, wy)
weather_fig = go.Figure()
weather_fig.add_trace(go.Scatter(
    x=weather["월"], y=weather["평균기온(°C)"],
    mode="lines+markers+text", name="월평균기온",
    text=[f"{v:.1f}℃" for v in wy], textposition="top center",
    line=dict(width=3), marker=dict(size=10),
    error_y=dict(
        type="data", symmetric=False,
        array=(weather["평균최고기온(°C)"] - weather["평균기온(°C)"]).clip(lower=0),
        arrayminus=(weather["평균기온(°C)"] - weather["평균최저기온(°C)"]).clip(lower=0),
        visible=True, thickness=1.5, width=5,
    ),
    hovertemplate="%{x}월<br>평균기온: %{y:.1f}℃<extra></extra>",
))
weather_fig.add_trace(go.Scatter(
    x=weather["월"], y=w_pred, mode="lines", name="선형회귀 직선",
    line=dict(color="#D62728", width=3, dash="dash"),
))
weather_fig.update_layout(
    template="plotly_white", height=470,
    xaxis=dict(title="월", tickmode="array", tickvals=[1, 2, 3, 4, 5, 6], ticktext=[f"{m}월" for m in range(1, 7)]),
    yaxis_title="기온 (℃)", hovermode="x unified",
    legend=dict(orientation="h", y=1.12), margin=dict(t=65),
)
st.plotly_chart(weather_fig, use_container_width=True)
add_regression_metrics(w_slope, w_intercept, w_r2, "℃/월")
st.caption(f"회귀식: 평균기온 = {w_slope:.2f} × 월 + ({w_intercept:.2f})")
st.caption("주의: 관측값이 6개뿐이므로 회귀 직선은 2026년 상반기 자료의 단순 추세를 나타냅니다.")
with st.expander("월별 기온 원자료 보기"):
    st.dataframe(weather, use_container_width=True, hide_index=True)

st.divider()

# ============================================================
# 그래프 2: 일별 자전거 대여량 + 7일 이동평균 + 주춤 구간
# ============================================================
st.header("2. 🚲 일별 공공자전거 대여 건수")
st.write(
    "얇은 선은 매일의 실제 대여 건수이고, 굵은 선은 7일 이동평균입니다. "
    "7일 이동평균의 국지적 저점을 주황색 마름모로 표시해 이용량이 주변 기간보다 낮아진 구간을 찾기 쉽게 했습니다."
)
bx = bike["경과일"].to_numpy(dtype=float)
by = bike["대여건수"].to_numpy(dtype=float)
b_model, b_pred, b_slope, b_intercept, b_r2 = fit_linear_regression(bx, by)

# 7일 이동평균의 국지적 저점 후보를 찾고, 서로 너무 가까운 후보는 제외
smooth = bike["7일 이동평균"].to_numpy(dtype=float)
trough_candidates = []
for idx in range(1, len(smooth) - 1):
    if np.isfinite(smooth[idx - 1:idx + 2]).all():
        if smooth[idx] <= smooth[idx - 1] and smooth[idx] < smooth[idx + 1]:
            trough_candidates.append(idx)
# 이동평균 저점 중 값이 낮은 순서로 고르되 14일 이내 중복 표시 방지
selected_troughs = []
for idx in sorted(trough_candidates, key=lambda j: smooth[j]):
    if all(abs(idx - chosen) >= 14 for chosen in selected_troughs):
        selected_troughs.append(idx)
selected_troughs = sorted(selected_troughs)

bike_fig = go.Figure()
bike_fig.add_trace(go.Scatter(
    x=bike["대여일자"], y=bike["대여건수"],
    mode="lines", name="실제 일별 대여 건수",
    line=dict(color="#9AA0A6", width=1), opacity=0.55,
    hovertemplate="날짜: %{x|%Y-%m-%d}<br>대여: %{y:,.0f}건<extra></extra>",
))
bike_fig.add_trace(go.Scatter(
    x=bike["대여일자"], y=bike["7일 이동평균"],
    mode="lines", name="7일 이동평균",
    line=dict(color="#1769AA", width=3),
    hovertemplate="날짜: %{x|%Y-%m-%d}<br>7일 평균: %{y:,.0f}건<extra></extra>",
))
bike_fig.add_trace(go.Scatter(
    x=bike["대여일자"], y=b_pred,
    mode="lines", name="선형회귀 추세선",
    line=dict(color="#D62728", width=2.5, dash="dash"),
    hovertemplate="회귀 예측: %{y:,.0f}건<extra></extra>",
))
if selected_troughs:
    trough_df = bike.iloc[selected_troughs]
    bike_fig.add_trace(go.Scatter(
        x=trough_df["대여일자"], y=trough_df["7일 이동평균"],
        mode="markers+text", name="이동평균 국지적 저점",
        text=trough_df["대여일자"].dt.strftime("%-m/%-d"),
        textposition="bottom center",
        marker=dict(symbol="diamond", size=12, color="#F28E2B", line=dict(width=1, color="#8C4A00")),
        hovertemplate="주변보다 낮은 구간<br>날짜: %{x|%Y-%m-%d}<br>7일 평균: %{y:,.0f}건<extra></extra>",
    ))
bike_fig.update_layout(
    template="plotly_white", height=520,
    xaxis_title="날짜", yaxis_title="하루 대여 건수 (건)",
    hovermode="x unified", legend=dict(orientation="h", y=1.12),
    margin=dict(t=65),
)
st.plotly_chart(bike_fig, use_container_width=True)
add_regression_metrics(b_slope, b_intercept, b_r2, "건/일")
st.caption(f"회귀식: 일별 대여 건수 = {b_slope:.2f} × 경과일 + ({b_intercept:.2f})")
if selected_troughs:
    dips = bike.iloc[selected_troughs][["대여일자", "대여건수", "7일 이동평균"]].copy()
    dips["대여일자"] = dips["대여일자"].dt.strftime("%Y-%m-%d")
    dips = dips.rename(columns={"대여일자": "저점 날짜", "대여건수": "해당 날짜 대여 건수", "7일 이동평균": "7일 이동평균"})
    st.markdown("**이동평균이 주변 날짜보다 낮아진 구간**")
    st.dataframe(dips.style.format({"해당 날짜 대여 건수": "{:,.0f}", "7일 이동평균": "{:,.0f}"}), use_container_width=True, hide_index=True)
else:
    st.caption("선택한 기준으로 뚜렷한 이동평균 국지적 저점이 발견되지 않았습니다.")
st.caption("‘주춤 구간’은 7일 이동평균이 바로 앞뒤 날짜보다 낮은 국지적 저점이라는 뜻입니다. 이용량 감소의 원인까지 설명하는 것은 아닙니다.")
with st.expander("일별 공공자전거 원자료 보기"):
    st.dataframe(bike[["대여일자", "대여건수", "7일 이동평균"]], use_container_width=True, hide_index=True)

st.divider()

# ============================================================
# 그래프 3: 월평균기온 vs 월평균 일일 대여량
# ============================================================
st.header("3. ☀️ 월평균기온과 월평균 자전거 대여량의 관계")
st.write(
    "2026년 1~6월의 월별 평균기온과 같은 달의 하루 평균 자전거 대여 건수를 비교합니다. "
    "각 점은 한 달을 뜻하며, 6개월의 관측값으로 최소제곱 선형회귀 직선을 계산합니다."
)

# 기온과 자전거 자료가 1~6월 모두 결합되었는지 먼저 확인
monthly = monthly.sort_values("월").reset_index(drop=True)
if len(monthly) < 2:
    st.error(
        f"회귀분석에 사용할 수 있는 겹치는 월이 {len(monthly)}개뿐입니다. "
        "기온 자료에 2026년 1~6월이 모두 포함되어 있는지 확인해 주세요."
    )
else:
    rx = monthly["평균기온(°C)"].to_numpy(dtype=float)
    ry = monthly["월평균_일대여건수"].to_numpy(dtype=float)

    # 6개월 각각의 관측값으로 회귀모형 학습
    r_model, r_pred, r_slope, r_intercept, r_r2 = fit_linear_regression(rx, ry)
    pearson_r = float(np.corrcoef(rx, ry)[0, 1])

    # 회귀선을 관측된 기온 범위 전체에 걸쳐 부드럽게 표시
    line_x = np.linspace(float(rx.min()), float(rx.max()), 100)
    line_y = r_model.predict(line_x.reshape(-1, 1))

    relation_fig = go.Figure()

    relation_fig.add_trace(go.Scatter(
        x=monthly["평균기온(°C)"],
        y=monthly["월평균_일대여건수"],
        mode="markers+text",
        name="월별 실제 관측값",
        text=monthly["월"].astype(str) + "월",
        textposition="top center",
        marker=dict(
            size=14,
            color=monthly["월"],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="월"),
            line=dict(color="white", width=1)
        ),
        customdata=np.column_stack([
            monthly["월"],
            monthly["월총대여건수"],
            monthly["관측일수"]
        ]),
        hovertemplate=(
            "%{customdata[0]:.0f}월"
            "<br>월평균기온: %{x:.1f}℃"
            "<br>하루 평균 대여: %{y:,.0f}건"
            "<br>월 총대여: %{customdata[1]:,.0f}건"
            "<br>자전거 관측일수: %{customdata[2]:.0f}일"
            "<extra></extra>"
        )
    ))

    relation_fig.add_trace(go.Scatter(
        x=line_x,
        y=line_y,
        mode="lines",
        name="선형회귀 직선",
        line=dict(color="#E53935", width=3, dash="dash"),
        hovertemplate="회귀 예측값: %{y:,.0f}건<extra></extra>"
    ))

    relation_fig.update_layout(
        template="plotly_white",
        height=520,
        title="월평균기온과 월평균 하루 자전거 대여 건수",
        xaxis_title="월평균기온 (℃)",
        yaxis_title="월평균 하루 대여 건수 (건)",
        hovermode="closest",
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=80),
        font=dict(size=13)
    )
    relation_fig.update_xaxes(showgrid=True, zeroline=False)
    relation_fig.update_yaxes(showgrid=True, zeroline=False)

    st.plotly_chart(relation_fig, use_container_width=True)

    # 회귀 결과를 한눈에 확인
    add_regression_metrics(r_slope, r_intercept, r_r2, "건/℃")

    st.caption(
        f"선형회귀식: 월평균 하루 대여 건수 = "
        f"{r_slope:,.2f} × 월평균기온 + ({r_intercept:,.2f})"
    )
    st.metric("피어슨 상관계수 r", f"{pearson_r:.3f}")

    if r_slope > 0:
        st.success(
            f"분석 결과, 기울기가 양수({r_slope:,.2f})입니다. "
            "이번 6개월 자료에서는 월평균기온이 높았던 달일수록 "
            "하루 평균 자전거 대여 건수도 많은 방향의 선형 관계가 나타났습니다."
        )
    elif r_slope < 0:
        st.info(
            f"분석 결과, 기울기가 음수({r_slope:,.2f})입니다. "
            "이번 6개월 자료에서는 월평균기온이 높았던 달일수록 "
            "하루 평균 자전거 대여 건수가 적은 방향의 선형 관계가 나타났습니다."
        )
    else:
        st.info("분석 결과, 회귀 직선의 기울기가 0에 가까워 뚜렷한 증가·감소 방향이 나타나지 않았습니다.")

    st.write(
        f"결정계수 R² = {r_r2:.3f} 이므로, 이 단순 선형회귀모형은 "
        f"6개월 자료에서 월평균 하루 대여 건수 변동의 약 {r_r2 * 100:.1f}%를 설명합니다."
    )

    st.warning(
        "해석할 때 주의하세요. 분석에 사용한 자료는 월별 관측값 6개입니다. "
        "따라서 결과는 2026년 1~6월의 경향을 보여주는 것이며, "
        "기온이 자전거 대여량 변화의 원인이라고 단정할 수 없습니다. "
        "강수량·요일·공휴일·계절 변화 등 다른 요인도 영향을 줄 수 있습니다."
    )

st.subheader("월별로 합친 데이터")
monthly_table = monthly[[
    "월", "평균기온(°C)", "평균최고기온(°C)", "평균최저기온(°C)",
    "월평균_일대여건수", "월총대여건수", "관측일수"
]].rename(columns={
    "월": "월", "평균기온(°C)": "평균기온(℃)",
    "평균최고기온(°C)": "평균최고기온(℃)",
    "평균최저기온(°C)": "평균최저기온(℃)",
    "월평균_일대여건수": "하루 평균 대여 건수",
    "월총대여건수": "월 총대여 건수", "관측일수": "관측일수"
})
st.dataframe(
    monthly_table.style.format({
        "평균기온(℃)": "{:.1f}", "평균최고기온(℃)": "{:.1f}",
        "평균최저기온(℃)": "{:.1f}", "하루 평균 대여 건수": "{:,.0f}",
        "월 총대여 건수": "{:,.0f}"
    }), use_container_width=True, hide_index=True
)


# ============================================================
# 그래프 4: 요일별 공공자전거 대여량 비교 (프로젝트 핵심 결과)
# ============================================================
st.header("4. 📅 일주일 중 공공자전거를 가장 많이 대여하는 요일")
st.write(
    "2026년 1월 1일부터 6월 30일까지의 일별 대여 건수 181개를 "
    "요일별로 묶어 비교합니다. 요일마다 관측된 날짜 수가 조금 다르므로, "
    "공정한 비교를 위해 총대여 건수보다 '하루 평균 대여 건수'를 기준으로 순위를 정합니다."
)

# 월요일=0 ... 일요일=6으로 요일 분류
weekday_names = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
weekday_bike = bike[["대여일자", "대여건수"]].copy()
weekday_bike["요일번호"] = weekday_bike["대여일자"].dt.dayofweek
weekday_bike["요일"] = weekday_bike["요일번호"].map(dict(enumerate(weekday_names)))

weekday_stats = (
    weekday_bike.groupby(["요일번호", "요일"], as_index=False)
    .agg(
        관측일수=("대여건수", "count"),
        총대여건수=("대여건수", "sum"),
        평균대여건수=("대여건수", "mean"),
        중앙값=("대여건수", "median"),
        표준편차=("대여건수", "std"),
    )
    .sort_values("요일번호")
    .reset_index(drop=True)
)

if len(weekday_stats) != 7 or weekday_stats["관측일수"].sum() != len(bike):
    st.error("요일별 집계에 문제가 있습니다. 일별 데이터의 날짜와 대여 건수를 확인해 주세요.")
else:
    # 하루 평균 대여 건수가 가장 높은 요일을 결과로 선정
    top_weekday = weekday_stats.loc[weekday_stats["평균대여건수"].idxmax()]
    top_name = str(top_weekday["요일"])
    top_average = float(top_weekday["평균대여건수"])
    top_days = int(top_weekday["관측일수"])

    result_col1, result_col2, result_col3 = st.columns(3)
    result_col1.metric("가장 많이 대여한 요일", top_name)
    result_col2.metric("해당 요일 하루 평균", f"{top_average:,.0f}건")
    result_col3.metric("관측된 날짜 수", f"{top_days}일")

    st.success(
        f"분석 결과, 2026년 1~6월에는 **{top_name}**의 하루 평균 대여 건수가 "
        f"가장 많았습니다. 평균 **{top_average:,.0f}건**으로, "
        "요일별 하루 평균 대여 건수를 기준으로 한 결과입니다."
    )

    # 막대그래프: 요일별 하루 평균 대여 건수
    # 최고 요일만 강조하고 나머지는 차분한 색으로 표현
    bar_colors = [
        "#F28E2B" if day == top_name else "#6C9BCF"
        for day in weekday_stats["요일"]
    ]

    weekday_fig = go.Figure()
    weekday_fig.add_trace(go.Bar(
        x=weekday_stats["요일"],
        y=weekday_stats["평균대여건수"],
        marker=dict(
            color=bar_colors,
            line=dict(color="rgba(30, 45, 60, 0.25)", width=1)
        ),
        text=weekday_stats["평균대여건수"].map(lambda value: f"{value:,.0f}건"),
        textposition="outside",
        cliponaxis=False,
        customdata=np.column_stack([
            weekday_stats["관측일수"],
            weekday_stats["총대여건수"],
            weekday_stats["중앙값"]
        ]),
        hovertemplate=(
            "%{x}<br>"
            "하루 평균 대여: %{y:,.0f}건<br>"
            "관측일수: %{customdata[0]:.0f}일<br>"
            "총 대여: %{customdata[1]:,.0f}건<br>"
            "중앙값: %{customdata[2]:,.0f}건"
            "<extra></extra>"
        ),
        name="하루 평균 대여 건수"
    ))
    weekday_fig.update_layout(
        template="plotly_white",
        title="요일별 하루 평균 공공자전거 대여 건수",
        xaxis_title="요일",
        yaxis_title="하루 평균 대여 건수 (건)",
        height=490,
        showlegend=False,
        margin=dict(t=85, b=55, l=55, r=35),
        font=dict(size=14),
    )
    weekday_fig.update_yaxes(
        rangemode="tozero",
        gridcolor="rgba(120, 130, 140, 0.20)",
        ticksuffix="건",
    )
    st.plotly_chart(weekday_fig, use_container_width=True)

    # 상자그림: 평균만으로는 보이지 않는 요일별 일일 변동 폭 확인
    st.subheader("요일별 대여 건수 분포")
    st.write(
        "막대그래프는 요일별 평균을 비교하고, 아래 상자그림은 같은 요일 안에서도 "
        "날짜에 따라 대여 건수가 얼마나 달라지는지 보여줍니다."
    )
    box_fig = go.Figure()
    for day_number, day_name in enumerate(weekday_names):
        day_values = weekday_bike.loc[
            weekday_bike["요일번호"] == day_number, "대여건수"
        ]
        box_fig.add_trace(go.Box(
            y=day_values,
            name=day_name,
            boxpoints="outliers",
            marker=dict(size=4),
            line=dict(width=1.5),
            boxmean=True,
            hovertemplate=f"{day_name}<br>대여 건수: " + "%{y:,.0f}건<extra></extra>",
        ))
    box_fig.update_layout(
        template="plotly_white",
        title="요일별 일일 대여 건수 분포 (상자그림)",
        xaxis_title="요일",
        yaxis_title="일일 대여 건수 (건)",
        height=470,
        showlegend=False,
        margin=dict(t=70, b=55, l=55, r=35),
    )
    box_fig.update_yaxes(
        gridcolor="rgba(120, 130, 140, 0.20)",
        tickformat=",",
    )
    st.plotly_chart(box_fig, use_container_width=True)

    # 결과표: 관측일수 차이를 함께 공개해 해석 가능하게 함
    weekday_table = weekday_stats[[
        "요일", "관측일수", "총대여건수", "평균대여건수", "중앙값", "표준편차"
    ]].copy()
    weekday_table = weekday_table.rename(columns={
        "요일": "요일",
        "관측일수": "관측일수",
        "총대여건수": "총 대여 건수",
        "평균대여건수": "하루 평균 대여 건수",
        "중앙값": "하루 대여 건수 중앙값",
        "표준편차": "대여 건수 표준편차",
    })
    weekday_table = weekday_table.sort_values(
        "하루 평균 대여 건수", ascending=False
    ).reset_index(drop=True)
    weekday_table.insert(0, "평균 기준 순위", range(1, len(weekday_table) + 1))

    st.subheader("요일별 대여 건수 순위")
    st.dataframe(
        weekday_table.style.format({
            "총 대여 건수": "{:,.0f}",
            "하루 평균 대여 건수": "{:,.0f}",
            "하루 대여 건수 중앙값": "{:,.0f}",
            "대여 건수 표준편차": "{:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "분석 기준: 요일별 하루 평균 대여 건수. 2026년 1월 1일~6월 30일의 "
        "181일 자료를 사용했으며, 요일별 관측일수 차이를 고려해 평균으로 비교했습니다. "
        "이 결과는 해당 6개월의 자료에 한정됩니다."
    )


st.divider()
st.subheader("분석할 때 기억할 점")
st.markdown(
    "- **월별 기온 그래프:** 기상청 서울 지점의 월별 기온 자료 6개를 사용합니다.\n"
    "- **일별 자전거 그래프:** 1월 1일부터 6월 30일까지 매일의 대여 건수 181개를 사용합니다.\n"
    "- **기온-대여량 관계 그래프:** 자전거 일별 자료를 월별 하루 평균으로 바꿔 기온 자료와 월 단위로 맞췄습니다.\n"
    "- **기울기:** X가 1 증가할 때 회귀 직선이 예측하는 Y의 변화량입니다.\n"
    "- **R²:** 회귀 직선이 관측값의 변동을 설명하는 정도를 나타냅니다. 값이 높다고 인과관계가 증명되는 것은 아닙니다."
)
st.success("2026년 1~6월 자료의 그래프와 선형회귀 분석을 모두 표시했습니다.")
