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
    "각 점은 1~6월 중 한 달을 나타냅니다. X축은 그달의 평균기온, "
    "Y축은 그달의 하루 평균 자전거 대여 건수입니다. "
    "따라서 6개 월별 점을 이용한 산점도와 회귀 직선입니다."
)
rx = monthly["평균기온(°C)"].to_numpy(dtype=float)
ry = monthly["월평균_일대여건수"].to_numpy(dtype=float)
r_model, r_pred, r_slope, r_intercept, r_r2 = fit_linear_regression(rx, ry)
order = np.argsort(rx)
relation_fig = go.Figure()
relation_fig.add_trace(go.Scatter(
    x=monthly["평균기온(°C)"], y=monthly["월평균_일대여건수"],
    mode="markers+text", name="월별 관측값",
    text=monthly["월"].astype(str) + "월", textposition="top center",
    marker=dict(size=13, color=monthly["월"], colorscale="Viridis", showscale=True, colorbar=dict(title="월")),
    customdata=np.column_stack([monthly["월"], monthly["월총대여건수"], monthly["관측일수"]]),
    hovertemplate="%{customdata[0]:.0f}월<br>평균기온: %{x:.1f}℃<br>하루 평균 대여: %{y:,.0f}건<br>월 총대여: %{customdata[1]:,.0f}건<extra></extra>",
))
relation_fig.add_trace(go.Scatter(
    x=rx[order], y=r_pred[order], mode="lines", name="선형회귀 직선",
    line=dict(color="#D62728", width=3, dash="dash"),
))
relation_fig.update_layout(
    template="plotly_white", height=480,
    xaxis_title="월평균기온 (℃)", yaxis_title="월평균 하루 대여 건수 (건)",
    hovermode="closest", legend=dict(orientation="h", y=1.12), margin=dict(t=65),
)
st.plotly_chart(relation_fig, use_container_width=True)
add_regression_metrics(r_slope, r_intercept, r_r2, "건/℃")
st.caption(f"회귀식: 월평균 하루 대여 건수 = {r_slope:.2f} × 월평균기온 + ({r_intercept:.2f})")
st.warning(
    "이 그래프는 월별 관측값 6개만 사용합니다. 기온과 대여량이 함께 변하는 경향을 살펴보는 탐색적 분석이며, "
    "기온이 대여량 변화의 원인이라고 단정할 수 없습니다. 강수량·요일·휴일 등 다른 요인도 영향을 줄 수 있습니다."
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
