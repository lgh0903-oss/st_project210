import base64
import gzip
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="서울 기온과 공공자전거 일별 분석",
    page_icon="🚲",
    layout="wide",
)

st.title("🚲 서울 기온과 공공자전거 일별 이용량 분석")
st.caption("분석 기간: 공공자전거 자료의 시작일 ~ 종료일 | 같은 날짜의 일별 기온과 대여량 결합")

# 공공자전거 일별 대여건수 원자료(사용자가 제공한 2026년 1~6월 자료)
BIKE_CSV_GZ_B64 = """H4sIAAUoDWsC/1WWO66tNQyFe8YSJL+dzI6SgoIOGhgBDRIdSMwHjsQUWM7RjX2l3eylxF52vjj/f3/+/e8P33389NvHL399/Prj+vzzz+9/fHz/8zdCEt8S47ckxbwFWZZB0YIuY91jhS2TNG3BV2zmsSVWKucQciURcwt7hUBp4WBFWj6BaamHSAtwujWpBTglHjFYl6fFacFWeuwR1FdK5gh6nXrXwrmcda7YKD9tZDnLNu0uTmjZUd4tMFro1j4ETiN4CHDKTmOLLXHZQ3BUS6OnEsvdx0EJnCbPLHt5aFgLB4KNLUoLEaxbqHBKlF/Kl8JBg4hakKWbjrUA6+dQtmA4fTtDQJNJbMSAddt7xMilqq98KRwEaYdwVtDJ3gIcnCw7KHCIOCMocEg5PlboSoDaxQEHNxnFAQdDh6SFQPn7RAtwSrnHFuAA79wCwBV5ZyuFwzaXNgYctqv0FuDgIqeDSjnl3T6AQ4Lctg4cju4zhFhH9gya66TvbiFwOLT9iw+ts429X1qtsz3Y0/91bfYzdtg67u/+6L3pJjoE3B8y0hYSF5tlBAWVGDDRwlk7I3sLjvYYjxU4WqTNzsLX6LvYWkfLZLFHEFv7q7x8rTq3ENjD6mNPQkk7Yw3M8mFp4WAJ4nZPcLxMHr5bgV0Eabs436PTP84X45FGI3HALGTSmXDCsL9tZIJhwRjtA8MZM1CTkXsjMod3a6QcYx51Li3HuLFDYezS/aatFRusmHPSikAJe5Gt8GADDtpKVSH79cIKEIbpdz+sCAG57/mwIgRFsI/kKAJ1TjtnYQZ7PAGMRPLp1GAEZ3cezVaQMJ+ksaYMs1LnBiWM0ZxjjZdybKRC2w2EWitZCo3mcDk+Rl1mgSJxuHMVKOhOtEOpJpNntxSkMO6TdPZCpWBqh4UKYJLOXqjUMBi7oiLTGZHvOBjtkdtk8y6rSPG6Rk8pUvAKvVvkn1zgFp1Wqs2Ml7kVXQq6xxIrf/Yq94uF4l5pK1HJ5T2jfrkgUhmBYRmD8701XlwgMpE9BWAgip/edcnYJL2Lb5cx11tBl32Ht0O+XQYtrXit6U8jv2TgeRjNKDLwbp/dSnnG18HwU22WmavIEI1OVWDg0R2bCgyPzC60wFD/ak3dPrzvbefOkM0zMm6fkXcvigsR6rYXFwA3RpQyDIWfUlzokdHkmiCCQr+siUuKZT9RcUmx03zFnSD4qnkPblxUyHqCxEXF8f1prVTb8el3Wqm227GhVNt5+1CqCuDUcfjSrdR+ChW34KFU3z0funFRURzXUPAqbjld+p0hsamT86Xbc2zKe9ne1YpLCr6KZOw6eLFpd3cAippm2ytQGG/0WFJNVvNue4HiqsPf5wTxGfhOkP3uSNwJUp9CI9dtct/Q+Hxs8JKMyOdOq+g4d4Rgdu9v/gdNjXdqfwwAAA=="""


@st.cache_data
def load_bike_data():
    raw = gzip.decompress(base64.b64decode(BIKE_CSV_GZ_B64))
    df = pd.read_csv(BytesIO(raw), encoding="utf-8-sig")
    required = ["대여일자", "대여건수"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"자전거 자료에 필요한 열이 없습니다: {missing}")
    df["날짜"] = pd.to_datetime(df["대여일자"], errors="coerce")
    df["대여건수"] = pd.to_numeric(df["대여건수"], errors="coerce")
    df = df.dropna(subset=["날짜", "대여건수"])
    df = df.groupby("날짜", as_index=False)["대여건수"].sum()
    df = df.sort_values("날짜").reset_index(drop=True)
    return df


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_daily_weather(start_date, end_date):
    """Open-Meteo 과거 날씨 API에서 서울의 일별 기온을 가져옵니다."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 37.5665,
        "longitude": 126.9780,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
        "timezone": "Asia/Seoul",
        "temperature_unit": "celsius",
    }
    response = requests.get(url, params=params, timeout=40)
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload or "time" not in payload["daily"]:
        raise ValueError("날씨 API 응답에 일별 자료가 없습니다.")
    weather = pd.DataFrame({
        "날짜": pd.to_datetime(payload["daily"]["time"]),
        "일평균기온(℃)": payload["daily"].get("temperature_2m_mean"),
        "일최고기온(℃)": payload["daily"].get("temperature_2m_max"),
        "일최저기온(℃)": payload["daily"].get("temperature_2m_min"),
    })
    for col in ["일평균기온(℃)", "일최고기온(℃)", "일최저기온(℃)"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    return weather


try:
    bike = load_bike_data()
except Exception as e:
    st.error(f"공공자전거 자료를 읽는 중 오류가 발생했습니다: {e}")
    st.stop()

if bike.empty:
    st.error("공공자전거 자료가 비어 있습니다.")
    st.stop()

start = bike["날짜"].min().strftime("%Y-%m-%d")
end = bike["날짜"].max().strftime("%Y-%m-%d")

with st.spinner("같은 날짜의 서울 일별 기온 자료를 가져오고 있습니다..."):
    try:
        weather = load_daily_weather(start, end)
    except Exception as e:
        st.error("일별 기온 자료를 가져오지 못했습니다.")
        st.error(f"오류 내용: {e}")
        st.info("앱이 인터넷에 연결되어 있는지 확인한 뒤 다시 실행해 주세요. 월별 기온으로 대체하거나 날짜별 기온을 임의로 만들어 분석하지 않습니다.")
        st.stop()

# 날짜를 기준으로 두 자료를 결합: 같은 날짜의 기온과 대여량만 한 행에 놓습니다.
df = pd.merge(bike, weather, on="날짜", how="inner", validate="one_to_one")
df = df.sort_values("날짜").reset_index(drop=True)
df["요일번호"] = df["날짜"].dt.dayofweek
df["요일"] = df["요일번호"].map({0:"월", 1:"화", 2:"수", 3:"목", 4:"금", 5:"토", 6:"일"})
df["요일"] = pd.Categorical(df["요일"], categories=["월", "화", "수", "목", "금", "토", "일"], ordered=True)
df["7일 이동평균 대여량"] = df["대여건수"].rolling(7, min_periods=1).mean()

# 결측 기온을 임의로 채우지 않고 실제로 양쪽 자료가 있는 날짜만 분석합니다.
analysis = df.dropna(subset=["일평균기온(℃)", "대여건수"]).copy()
expected_days = pd.date_range(start, end, freq="D")
missing_weather_days = sorted(set(expected_days) - set(weather["날짜"]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("결합된 분석 일수", f"{len(analysis)}일")
c2.metric("공공자전거 자료", f"{len(bike)}일")
c3.metric("일별 기온 자료", f"{len(weather)}일")
c4.metric("분석 기간", f"{start} ~ {end}")

if len(analysis) != len(bike) or missing_weather_days:
    st.warning(f"기온과 대여량이 모두 있는 날짜는 {len(analysis)}일입니다. 기온 자료가 없는 날짜는 분석에서 제외했습니다.")
else:
    st.success("공공자전거 대여량과 일별 기온을 날짜별로 결합했습니다.")

st.info("기온 자료는 Open-Meteo 과거 날씨 API의 서울 좌표(위도 37.5665, 경도 126.9780) 일별 자료입니다. 재분석 기반 추정 자료이므로 기상청 관측소의 실측값과 완전히 같지는 않습니다.")

if len(analysis) < 3:
    st.error("기온과 대여량이 모두 있는 날짜가 3일 미만이라 관계 분석을 할 수 없습니다.")
    st.stop()

# 요약 통계 및 상관관계
pearson_r = analysis["일평균기온(℃)"].corr(analysis["대여건수"], method="pearson")
spearman_r = analysis["일평균기온(℃)"].corr(analysis["대여건수"], method="spearman")
x = analysis["일평균기온(℃)"].to_numpy(dtype=float)
y = analysis["대여건수"].to_numpy(dtype=float)
slope, intercept = np.polyfit(x, y, 1)
y_hat = slope * x + intercept
ss_res = np.sum((y - y_hat) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot if ss_tot else np.nan

st.subheader("📌 일별 기온과 대여량의 전체 관계")
m1, m2, m3, m4 = st.columns(4)
m1.metric("피어슨 상관계수", f"{pearson_r:.3f}")
m2.metric("스피어만 상관계수", f"{spearman_r:.3f}")
m3.metric("회귀선 기울기", f"{slope:,.0f}건/℃")
m4.metric("회귀 R²", f"{r2:.3f}")

if pearson_r > 0.1:
    interpretation = "기온이 높은 날에 대여량도 많아지는 양의 상관 경향이 관찰됩니다."
elif pearson_r < -0.1:
    interpretation = "기온이 높은 날에 대여량이 적어지는 음의 상관 경향이 관찰됩니다."
else:
    interpretation = "기온과 대여량 사이의 뚜렷한 선형 상관관계는 크지 않습니다."
st.write(interpretation)
st.caption("상관관계는 두 변수의 함께 변하는 경향을 나타내며, 기온이 대여량 변화의 원인이라고 단정할 수는 없습니다. 강수량, 미세먼지, 휴일, 행사 등 다른 요인은 이 분석에 포함되지 않았습니다.")



# 일별과 월별 결과를 서로 다른 탭으로 분리합니다.
daily_tab, monthly_tab = st.tabs(["📅 일별 분석", "🗓️ 월별 분석"])

with daily_tab:
    # 그래프 1: 매일의 기온과 대여량을 같은 날짜 축에 표시
    st.header("1. 📅 날짜별 기온과 공공자전거 대여량")
    st.write("같은 날짜의 일평균기온과 실제 대여 건수를 날짜 축에 함께 표시했습니다. 월별로 합치지 않고 181일의 흐름을 그대로 확인합니다.")
    fig_time = go.Figure()
    fig_time.add_trace(go.Scatter(
        x=analysis["날짜"], y=analysis["대여건수"], name="일별 대여 건수",
        mode="lines", line=dict(width=1.2), yaxis="y",
        hovertemplate="날짜: %{x|%Y년 %m월 %d일}<br>대여량: %{y:,.0f}건<extra></extra>"
    ))
    fig_time.add_trace(go.Scatter(
        x=analysis["날짜"], y=analysis["7일 이동평균 대여량"], name="대여량 7일 이동평균",
        mode="lines", line=dict(width=3), yaxis="y",
        hovertemplate="날짜: %{x|%Y년 %m월 %d일}<br>7일 평균 대여량: %{y:,.0f}건<extra></extra>"
    ))
    fig_time.add_trace(go.Scatter(
        x=analysis["날짜"], y=analysis["일평균기온(℃)"], name="일평균기온",
        mode="lines", line=dict(width=2), yaxis="y2",
        hovertemplate="날짜: %{x|%Y년 %m월 %d일}<br>일평균기온: %{y:.1f}℃<extra></extra>"
    ))
    fig_time.update_layout(
        height=520, hovermode="x unified",
        xaxis=dict(title="날짜", tickmode="array", tickvals=pd.date_range(analysis["날짜"].min().replace(day=1), analysis["날짜"].max(), freq="MS"), ticktext=[f"{d.month}월" for d in pd.date_range(analysis["날짜"].min().replace(day=1), analysis["날짜"].max(), freq="MS")]),
        yaxis=dict(title="일별 대여 건수 (건)", side="left"),
        yaxis2=dict(title="일평균기온 (℃)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12), margin=dict(t=55, b=30)
    )
    st.plotly_chart(fig_time, use_container_width=True)

    # 그래프 2: 날짜별 평균기온과 대여량 산점도 및 회귀선
    st.header("2. 🌡️ 일평균기온에 따라 대여량은 어떻게 달라질까?")
    st.write("점 하나가 하루를 뜻합니다. 점에 마우스를 올리면 날짜, 기온, 대여량, 요일을 확인할 수 있습니다.")
    line_x = np.linspace(float(x.min()), float(x.max()), 100)
    fig_scatter = px.scatter(
        analysis, x="일평균기온(℃)", y="대여건수", color="요일",
        hover_data={"날짜": True, "일최고기온(℃)": ":.1f", "일최저기온(℃)": ":.1f", "대여건수": ":,", "요일": True},
        labels={"일평균기온(℃)":"일평균기온 (℃)", "대여건수":"일별 대여 건수 (건)", "요일":"요일"},
        opacity=0.75
    )
    fig_scatter.add_trace(go.Scatter(
        x=line_x, y=slope * line_x + intercept, mode="lines",
        name="선형회귀 직선", line=dict(color="#222222", width=3, dash="dash")
    ))
    fig_scatter.update_layout(height=560, legend_title_text="요일")
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption(f"회귀식: 일별 대여 건수 = {slope:,.1f} × 일평균기온 + ({intercept:,.1f})")

    # 그래프 3: 기온을 5개 구간으로 나눠 일평균 대여량 비교
    st.header("3. 🧊 기온 구간별 하루 평균 대여량")
    st.write("분석 대상 날짜의 일평균기온을 비슷한 일수의 5개 구간으로 나누고, 각 구간에 속한 날들의 평균 대여량을 비교합니다.")
    try:
        analysis["기온 구간"] = pd.qcut(analysis["일평균기온(℃)"], q=5, duplicates="drop")
        temp_group = (analysis.groupby("기온 구간", observed=True)
                      .agg(평균대여량=("대여건수", "mean"), 날짜수=("날짜", "count"), 평균기온=("일평균기온(℃)", "mean"))
                      .reset_index())
        temp_group["기온 구간"] = temp_group["기온 구간"].astype(str)
        fig_bins = px.bar(
            temp_group, x="기온 구간", y="평균대여량", text="평균대여량",
            hover_data={"날짜수": True, "평균기온": ":.1f"},
            labels={"기온 구간":"일평균기온 구간 (℃)", "평균대여량":"하루 평균 대여 건수 (건)"}
        )
        fig_bins.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_bins.update_layout(height=450, yaxis_title="하루 평균 대여 건수 (건)")
        st.plotly_chart(fig_bins, use_container_width=True)
        st.dataframe(temp_group.rename(columns={"평균대여량":"하루 평균 대여량", "날짜수":"해당 날짜 수", "평균기온":"구간 평균기온"}).style.format({"하루 평균 대여량":"{:,.0f}", "해당 날짜 수":"{:,.0f}", "구간 평균기온":"{:.1f}℃"}), use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"기온 구간별 집계를 만들지 못했습니다: {e}")

    # 그래프 4: 요일별 일별 대여량과 해당 요일의 평균기온
    st.header("4. 🗓️ 요일별 대여량과 기온")
    st.write("요일별로 여러 날의 일별 자료를 묶어 평균을 계산합니다. 월별 분석이 아니라 각 날짜에 기록된 값으로 요일 특성을 비교합니다.")
    weekday = (analysis.groupby("요일", observed=False)
               .agg(평균대여량=("대여건수", "mean"), 평균기온=("일평균기온(℃)", "mean"), 날짜수=("날짜", "count"))
               .reset_index())
    fig_weekday = go.Figure()
    fig_weekday.add_trace(go.Bar(
        x=weekday["요일"].astype(str), y=weekday["평균대여량"], name="요일별 하루 평균 대여량", yaxis="y",
        hovertemplate="요일: %{x}요일<br>평균 대여량: %{y:,.0f}건<extra></extra>"
    ))
    fig_weekday.add_trace(go.Scatter(
        x=weekday["요일"].astype(str), y=weekday["평균기온"], name="요일별 평균기온", mode="lines+markers",
        line=dict(width=3), yaxis="y2", hovertemplate="요일: %{x}요일<br>평균기온: %{y:.1f}℃<extra></extra>"
    ))
    fig_weekday.update_layout(
        height=470, xaxis_title="요일",
        yaxis=dict(title="하루 평균 대여량 (건)"),
        yaxis2=dict(title="평균기온 (℃)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig_weekday, use_container_width=True)
    st.dataframe(weekday.rename(columns={"평균대여량":"하루 평균 대여량", "평균기온":"평균기온", "날짜수":"관측일수"}).style.format({"하루 평균 대여량":"{:,.0f}", "평균기온":"{:.1f}℃", "관측일수":"{:,.0f}"}), use_container_width=True, hide_index=True)

    # 그래프 5: 기온·대여량이 함께 표시된 일별 결합 데이터
    st.header("5. 📋 기온과 대여량을 합친 일별 데이터")
    show = analysis[["날짜", "요일", "일평균기온(℃)", "일최고기온(℃)", "일최저기온(℃)", "대여건수"]].copy()
    show["날짜"] = show["날짜"].dt.strftime("%Y년 %m월 %d일")
    show["요일"] = show["요일"].astype(str)
    st.dataframe(show.rename(columns={"날짜":"날짜", "요일":"요일", "대여건수":"대여 건수"}), use_container_width=True, hide_index=True, height=420)
    csv = analysis[["날짜", "요일", "일평균기온(℃)", "일최고기온(℃)", "일최저기온(℃)", "대여건수"]].copy()
    csv["날짜"] = csv["날짜"].dt.strftime("%Y년 %m월 %d일")
    csv["요일"] = csv["요일"].astype(str)
    st.download_button(
        "📥 기온·대여량 결합 CSV 다운로드",
        data=csv.to_csv(index=False, encoding="utf-8-sig"),
        file_name="서울_일별_기온_공공자전거_결합_2026_상반기.csv",
        mime="text/csv",
    )

    # 대여량이 많았던 날과 적었던 날에 기온을 함께 제시
    st.subheader("대여량이 많았던 날 10일")
    top_days = analysis.nlargest(10, "대여건수")[["날짜", "요일", "일평균기온(℃)", "대여건수"]].copy()
    top_days["날짜"] = top_days["날짜"].dt.strftime("%Y년 %m월 %d일")
    top_days["요일"] = top_days["요일"].astype(str)
    st.dataframe(top_days.style.format({"일평균기온(℃)":"{:.1f}℃", "대여건수":"{:,.0f}"}), use_container_width=True, hide_index=True)

    st.caption("기온 자료 출처: Open-Meteo Historical Weather API (서울 좌표, 일별 평균·최고·최저기온). 공공자전거 자료: 사용자가 제공한 서울특별시 공공자전거 일별 대여건수 CSV. 두 자료는 날짜를 기준으로 결합했습니다.")


with monthly_tab:

    st.header("🗓️ 월별 분석")
    st.write("일별 자료를 월 단위로 따로 요약한 결과입니다. 일별 분석과 섞지 않고, 각 월의 하루 평균 대여량과 평균기온을 비교합니다.")

    monthly = (
        analysis.assign(월=analysis["날짜"].dt.to_period("M").dt.to_timestamp())
        .groupby("월", as_index=False)
        .agg(
            월_총대여량=("대여건수", "sum"),
            하루_평균대여량=("대여건수", "mean"),
            월_평균기온=("일평균기온(℃)", "mean"),
            월_평균최고기온=("일최고기온(℃)", "mean"),
            월_평균최저기온=("일최저기온(℃)", "mean"),
            분석일수=("날짜", "count"),
        )
        .sort_values("월")
    )
    monthly["월_표시"] = monthly["월"].dt.strftime("%Y년 %m월")

    st.subheader("1. 월별 하루 평균 대여량과 평균기온")
    fig_month_avg = go.Figure()
    fig_month_avg.add_trace(go.Bar(
        x=monthly["월_표시"], y=monthly["하루_평균대여량"],
        name="하루 평균 대여량", yaxis="y",
        hovertemplate="월: %{x}<br>하루 평균 대여량: %{y:,.0f}건<extra></extra>"
    ))
    fig_month_avg.add_trace(go.Scatter(
        x=monthly["월_표시"], y=monthly["월_평균기온"],
        name="월평균기온", mode="lines+markers", yaxis="y2",
        line=dict(width=3),
        hovertemplate="월: %{x}<br>월평균기온: %{y:.1f}℃<extra></extra>"
    ))
    fig_month_avg.update_layout(
        height=470, hovermode="x unified", xaxis_title="월",
        yaxis=dict(title="하루 평균 대여량 (건)"),
        yaxis2=dict(title="월평균기온 (℃)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig_month_avg, use_container_width=True)

    st.subheader("2. 월별 총 대여량")
    fig_month_total = px.bar(
        monthly, x="월_표시", y="월_총대여량", text="월_총대여량",
        labels={"월_표시": "월", "월_총대여량": "월별 총 대여량 (건)"}
    )
    fig_month_total.update_traces(
        texttemplate="%{text:,.0f}건", textposition="outside",
        hovertemplate="월: %{x}<br>월별 총 대여량: %{y:,.0f}건<extra></extra>"
    )
    fig_month_total.update_layout(height=430, xaxis_title="월", yaxis_title="월별 총 대여량 (건)")
    st.plotly_chart(fig_month_total, use_container_width=True)

    st.subheader("3. 월별 기온 요약표")
    monthly_show = monthly[["월_표시", "월_총대여량", "하루_평균대여량", "월_평균기온",
                            "월_평균최고기온", "월_평균최저기온", "분석일수"]].rename(columns={
        "월_표시": "월", "월_총대여량": "월별 총 대여량",
        "하루_평균대여량": "하루 평균 대여량", "월_평균기온": "평균기온",
        "월_평균최고기온": "평균 최고기온", "월_평균최저기온": "평균 최저기온",
        "분석일수": "분석 날짜 수"
    })
    st.dataframe(
        monthly_show.style.format({
            "월별 총 대여량": "{:,.0f}건", "하루 평균 대여량": "{:,.0f}건",
            "평균기온": "{:.1f}℃", "평균 최고기온": "{:.1f}℃",
            "평균 최저기온": "{:.1f}℃", "분석 날짜 수": "{:,.0f}일"
        }),
        use_container_width=True, hide_index=True
    )
    monthly_csv = monthly_show.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        "📥 월별 요약 CSV 다운로드",
        data=monthly_csv,
        file_name="서울_월별_기온_공공자전거_요약_2026_상반기.csv",
        mime="text/csv"
    )

