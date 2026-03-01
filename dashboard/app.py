"""
app.py — Air Quality & Health Risk Dashboard
============================================
Interactive dashboard with Houston ZIP code map.

USAGE:
  python dashboard/app.py
  Open: http://127.0.0.1:8051
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, Input, Output, dcc, html
import dash_bootstrap_components as dbc
from analysis import (load_clean_data, get_kpis, get_aqi_trend,
                      get_annual_trend, get_seasonal_aqi,
                      get_zip_risk_summary, get_industrial_vs_residential,
                      get_health_correlation, get_top_risk_zips,
                      load_zip_predictions)

df_master  = load_clean_data()
zip_preds  = load_zip_predictions()
print(f"  Loaded {len(df_master):,} records")

C = {
    "bg":"#0A0E1A","panel":"#111827","panel2":"#1A2035","border":"#1F2D45",
    "primary":"#3B82F6","danger":"#EF4444","warning":"#F59E0B",
    "success":"#10B981","purple":"#8B5CF6","cyan":"#06B6D4",
    "text":"#F1F5F9","muted":"#64748B","subtle":"#94A3B8","high":"#F97316",
}
RISK_COLORS = {
    "Critical":"#EF4444","High":"#F97316","Moderate":"#EAB308","Low":"#10B981"
}
PLOT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color=C["text"], font_family="monospace",
    margin=dict(l=10,r=10,t=35,b=10),
)

MAPBOX_TOKEN = "YOU_MAPBOX_TOKEN"

years_list   = sorted(df_master["year"].dropna().unique().tolist())
seasons_list = ["Winter","Spring","Summer","Fall"]

def kpi_card(icon, label, value, color, card_id):
    return html.Div([
        html.Div(f"{icon}  {label}", style={
            "fontSize":"9px","color":C["muted"],"letterSpacing":"2px",
            "textTransform":"uppercase","marginBottom":"5px"}),
        html.Div(str(value), id=card_id, style={
            "fontSize":"26px","fontWeight":"700","color":color,"letterSpacing":"1px"}),
    ], style={
        "background":C["panel"],"border":f"1px solid {C['border']}",
        "borderLeft":f"3px solid {color}","borderRadius":"8px",
        "padding":"14px 16px","flex":"1","minWidth":"130px",
    })

def chart_card(title, graph_id, height="280px", flex="1", subtitle=""):
    return html.Div([
        html.Div([
            html.Span(title, style={"fontSize":"9px","color":C["muted"],
                                    "letterSpacing":"2px","textTransform":"uppercase"}),
            html.Span(f" — {subtitle}", style={"fontSize":"8px","color":C["primary"]})
            if subtitle else html.Span(),
        ], style={"marginBottom":"8px"}),
        dcc.Graph(id=graph_id, config={"displayModeBar":False},
                  style={"height":height}),
    ], style={
        "flex":flex,"background":C["panel"],"border":f"1px solid {C['border']}",
        "borderRadius":"8px","padding":"16px",
    })

def filter_df(years, seasons, risks):
    df = df_master.copy()
    if years:
        df = df[df["year"].between(years[0], years[1])]
    if seasons:
        df = df[df["season"].isin(seasons)]
    if risks:
        df = df[df["risk_category"].isin(risks)]
    return df

app = Dash(__name__,
    external_stylesheets=[dbc.themes.DARKLY,
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&display=swap"],
    title="Air Quality Dashboard | Houston MSA",
    suppress_callback_exceptions=True)

INPUTS = [
    Input("year-slider","value"),
    Input("season-dd","value"),
    Input("risk-dd","value"),
]

app.layout = html.Div([

    html.Div([
        html.Div([
            html.Span("AIR QUALITY", style={"color":C["cyan"],"fontSize":"32px","fontWeight":"900"}),
            html.Span(" & HEALTH RISK", style={"color":C["text"],"fontSize":"32px","fontWeight":"900"}),
        ]),
        html.Div("EPA Air Quality + ML Risk Prediction — Houston Metropolitan Area",
                 style={"color":C["muted"],"fontSize":"10px","letterSpacing":"3px","textTransform":"uppercase"}),
    ], style={"background":C["panel"],"borderBottom":f"1px solid {C['border']}",
              "padding":"18px 28px 12px"}),

    html.Div([
        html.Span("FILTERS:", style={"color":C["muted"],"fontSize":"10px",
                                     "letterSpacing":"2px","alignSelf":"center"}),
        html.Div([
            dcc.RangeSlider(id="year-slider",
                min=int(min(years_list)), max=int(max(years_list)),
                value=[int(min(years_list)), int(max(years_list))],
                marks={int(y):{"label":str(int(y)),
                               "style":{"color":C["muted"],"fontSize":"10px"}}
                       for y in years_list},
                step=1, tooltip={"placement":"bottom","always_visible":False}),
        ], style={"flex":"1","minWidth":"280px"}),
        dcc.Dropdown(id="season-dd",
                     options=[{"label":s,"value":s} for s in seasons_list],
                     placeholder="All Seasons", multi=True,
                     style={"minWidth":"200px","fontSize":"12px","color":"#111827"}),
        dcc.Dropdown(id="risk-dd",
                     options=[{"label":r,"value":r} for r in ["Critical","High","Moderate","Low"]],
                     placeholder="All Risk Levels", multi=True,
                     style={"minWidth":"180px","fontSize":"12px","color":"#111827"}),
        html.Div(id="record-count",
                 style={"color":C["muted"],"fontSize":"9px",
                        "alignSelf":"center","marginLeft":"auto","whiteSpace":"nowrap"}),
    ], style={"display":"flex","gap":"16px","alignItems":"center","flexWrap":"wrap",
              "background":C["panel2"],"borderBottom":f"1px solid {C['border']}",
              "padding":"10px 28px"}),

    html.Div([
        kpi_card("🌫️","Avg AQI",          "—", C["warning"],  "kpi-aqi"),
        kpi_card("☁️","Avg PM2.5",         "—", C["danger"],   "kpi-pm25"),
        kpi_card("🚨","Critical Records",  "—", C["danger"],   "kpi-critical"),
        kpi_card("📅","High Risk Days",    "—", C["high"],     "kpi-days"),
        kpi_card("🏭","Industrial Zones",  "—", C["purple"],   "kpi-industrial"),
        kpi_card("🏥","Respiratory Cases", "—", C["cyan"],     "kpi-resp"),
        kpi_card("📍","Worst ZIP",         "—", C["warning"],  "kpi-zip"),
        kpi_card("⚠️","PM2.5 Exceedances","—", C["danger"],   "kpi-exceed"),
    ], style={"display":"flex","gap":"10px","flexWrap":"wrap","padding":"14px 28px"}),

    html.Div([

        html.Div([
            html.Div([
                html.Div("HOUSTON ZIP CODE RISK MAP — WHERE ARE THE HIGHEST RISKS?",
                         style={"fontSize":"9px","color":C["muted"],"letterSpacing":"2px",
                                "marginBottom":"8px","textTransform":"uppercase"}),
                dcc.Graph(id="g-map", config={"displayModeBar":True},
                          style={"height":"380px"}),
            ], style={"flex":"1.3","background":C["panel"],"border":f"1px solid {C['border']}",
                      "borderRadius":"8px","padding":"16px"}),
            html.Div([
                chart_card("AQI TREND — MONTHLY","g-trend","380px","1","ANSWERS: Trend over time?"),
            ], style={"flex":"1","display":"flex","flexDirection":"column"}),
        ], style={"display":"flex","gap":"12px"}),

        html.Div([
            chart_card("POLLUTANT BREAKDOWN","g-pollutants","260px","1"),
            chart_card("AQI BY SEASON","g-seasonal","260px","0.8","ANSWERS: When is air quality worst?"),
            chart_card("INDUSTRIAL vs RESIDENTIAL","g-industrial","260px","0.8","ANSWERS: Which zones drive risk?"),
        ], style={"display":"flex","gap":"12px","marginTop":"12px"}),

        html.Div([
            chart_card("HEALTH OUTCOMES — RESPIRATORY CASES BY YEAR","g-health","260px","1.3","ANSWERS: Health impact?"),
            chart_card("ML RISK PREDICTIONS BY ZIP","g-ml","260px","1","ANSWERS: Predicted risk?"),
            chart_card("RISK DISTRIBUTION","g-risk","260px","0.7"),
        ], style={"display":"flex","gap":"12px","marginTop":"12px"}),

    ], style={"padding":"0 28px 28px"}),

    html.Div(
        "HSE Data Science Portfolio — Project 2/3  |  EPA Air Quality + ML Risk Prediction  |  Houston MSA",
        style={"textAlign":"center","padding":"12px",
               "borderTop":f"1px solid {C['border']}",
               "background":C["panel"],"color":C["muted"],
               "fontSize":"9px","letterSpacing":"1px"}),

], style={"background":C["bg"],"minHeight":"100vh","color":C["text"]})


@app.callback(
    Output("kpi-aqi","children"), Output("kpi-pm25","children"),
    Output("kpi-critical","children"), Output("kpi-days","children"),
    Output("kpi-industrial","children"), Output("kpi-resp","children"),
    Output("kpi-zip","children"), Output("kpi-exceed","children"),
    Output("record-count","children"), *INPUTS)
def cb_kpis(years, seasons, risks):
    df  = filter_df(years, seasons, risks)
    kpi = get_kpis(df)
    return (
        str(kpi["avg_aqi"]), f"{kpi['avg_pm25']} ug/m3",
        f"{kpi['critical_records']:,}", f"{kpi['high_risk_days']:,}",
        kpi["industrial_pct"], f"{kpi['total_resp_cases']:,}",
        kpi["worst_zip"], f"{kpi['pm25_exceedances']:,}",
        f"Showing {len(df):,} records",
    )


@app.callback(Output("g-map","figure"), *INPUTS)
def cb_map(years, seasons, risks):
    df = filter_df(years, seasons, risks)

    if zip_preds is not None:
        zip_data  = zip_preds.copy()
        color_col = "predicted_risk"
    else:
        zip_data  = get_zip_risk_summary(df)
        color_col = "risk_category"

    coord_df = df.groupby("zip_code")[["latitude","longitude"]].mean().reset_index()
    if "latitude" not in zip_data.columns:
        zip_data = zip_data.merge(coord_df, on="zip_code", how="left")

    zip_data = zip_data.dropna(subset=["latitude","longitude"])

    color_map = {
        "Critical":C["danger"],"High":C["high"],
        "Moderate":C["warning"],"Low":C["success"]
    }

    fig = go.Figure()
    for risk_level, color in color_map.items():
        subset = zip_data[zip_data[color_col] == risk_level] if color_col in zip_data.columns else zip_data
        if len(subset) == 0:
            continue
        hover_text = []
        for _, row in subset.iterrows():
            aqi_val  = f"{row['aqi']:.1f}"  if "aqi"  in row.index else "N/A"
            pm25_val = f"{row['pm25']:.2f}" if "pm25" in row.index else "N/A"
            hover_text.append(
                f"ZIP: {row['zip_code']}<br>"
                f"Risk: {row.get(color_col,'N/A')}<br>"
                f"AQI: {aqi_val}<br>"
                f"PM2.5: {pm25_val} ug/m3"
            )
        fig.add_trace(go.Scattermapbox(
            lat=subset["latitude"], lon=subset["longitude"],
            mode="markers",
            marker=dict(size=14, color=color, opacity=0.8),
            text=hover_text, hoverinfo="text",
            name=risk_level,
        ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        mapbox=dict(
            accesstoken=MAPBOX_TOKEN,
            style="dark",
            center=dict(lat=29.76, lon=-95.37),
            zoom=9,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)",font_color=C["muted"],font_size=10,x=0,y=1),
        margin=dict(l=0,r=0,t=0,b=0),
    )
    return fig


@app.callback(Output("g-trend","figure"), *INPUTS)
def cb_trend(years, seasons, risks):
    df      = filter_df(years, seasons, risks)
    monthly = get_aqi_trend(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["period"], y=monthly["avg_aqi"], name="Avg AQI",
        mode="lines+markers", line=dict(color=C["warning"],width=2.5),
        marker=dict(size=4), fill="tozeroy",
        fillcolor="rgba(245,158,11,0.07)"))
    fig.add_trace(go.Scatter(
        x=monthly["period"], y=monthly["aqi_3mo"], name="3-Mo Avg",
        mode="lines", line=dict(color=C["cyan"],width=1.5,dash="dash")))
    fig.add_hline(y=100, line_dash="dot", line_color=C["danger"],
                  annotation_text="EPA Moderate Threshold",
                  annotation_font_color=C["danger"],
                  annotation_font_size=9)
    fig.update_layout(
        **PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["muted"],tickangle=45,tickfont=dict(size=8)),
        yaxis=dict(showgrid=True,gridcolor=C["border"],color=C["muted"],title="AQI"),
        legend=dict(bgcolor="rgba(0,0,0,0)",font_color=C["muted"],font_size=9))
    return fig


@app.callback(Output("g-pollutants","figure"), *INPUTS)
def cb_pollutants(years, seasons, risks):
    df   = filter_df(years, seasons, risks)
    cols = [c for c in ["pm25","pm10","ozone","no2","so2","co"] if c in df.columns]
    means = df[cols].mean().reset_index()
    means.columns = ["pollutant","value"]
    fig = go.Figure(go.Bar(
        x=means["pollutant"].str.upper(), y=means["value"],
        marker=dict(color=means["value"],
                    colorscale=[[0,C["success"]],[0.5,C["warning"]],[1,C["danger"]]]),
        text=means["value"].round(2), textposition="outside",
        textfont=dict(color=C["muted"],size=10)))
    fig.update_layout(**PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["text"]),
        yaxis=dict(showgrid=False,visible=False),bargap=0.3)
    return fig


@app.callback(Output("g-seasonal","figure"), *INPUTS)
def cb_seasonal(years, seasons, risks):
    df   = filter_df(years, seasons, risks)
    data = get_seasonal_aqi(df)
    order = ["Summer","Fall","Spring","Winter"]
    data["season"] = pd.Categorical(data["season"],categories=order,ordered=True)
    data = data.sort_values("season")
    fig  = go.Figure(go.Bar(
        x=data["season"], y=data["avg_aqi"],
        marker_color=[C["danger"],C["warning"],C["success"],C["primary"]],
        text=data["avg_aqi"].round(1), textposition="outside",
        textfont=dict(color=C["muted"],size=11)))
    fig.add_hline(y=100, line_dash="dot", line_color=C["danger"])
    fig.update_layout(**PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["text"]),
        yaxis=dict(showgrid=False,visible=False),bargap=0.3)
    return fig


@app.callback(Output("g-industrial","figure"), *INPUTS)
def cb_industrial(years, seasons, risks):
    df   = filter_df(years, seasons, risks)
    data = get_industrial_vs_residential(df)
    data["zone"] = data["industrial_zone"].map({True:"Industrial",False:"Residential",1:"Industrial",0:"Residential"})
    fig  = go.Figure()
    for col, name, color in [("avg_aqi","Avg AQI",C["warning"]),
                              ("avg_pm25","Avg PM2.5",C["danger"]),
                              ("avg_risk","Avg Risk Score",C["purple"])]:
        if col in data.columns:
            fig.add_trace(go.Bar(name=name, x=data["zone"], y=data[col].round(1),
                                 marker_color=color, text=data[col].round(1),
                                 textposition="outside", textfont=dict(size=9)))
    fig.update_layout(**PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["text"]),
        yaxis=dict(showgrid=False,visible=False),
        barmode="group", bargap=0.2,
        legend=dict(bgcolor="rgba(0,0,0,0)",font_color=C["muted"],font_size=9))
    return fig


@app.callback(Output("g-health","figure"), *INPUTS)
def cb_health(years, seasons, risks):
    df     = filter_df(years, seasons, risks)
    annual = get_annual_trend(df)
    fig    = go.Figure()
    fig.add_trace(go.Bar(
        x=annual["year"].astype(int).astype(str), y=annual["resp_cases"],
        name="Respiratory Cases", marker_color=C["danger"],
        text=annual["resp_cases"].astype(int), textposition="outside",
        textfont=dict(color=C["muted"],size=10)))
    fig.add_trace(go.Scatter(
        x=annual["year"].astype(int).astype(str), y=annual["avg_aqi"],
        name="Avg AQI", yaxis="y2", mode="lines+markers",
        line=dict(color=C["warning"],width=2,dash="dash"), marker=dict(size=6)))
    fig.update_layout(
        **PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["text"]),
        yaxis=dict(showgrid=True,gridcolor=C["border"],color=C["muted"],title="Cases"),
        yaxis2=dict(overlaying="y",side="right",showgrid=False,
                    color=C["warning"],title="AQI"),
        legend=dict(bgcolor="rgba(0,0,0,0)",font_color=C["muted"],font_size=9),
        barmode="group")
    return fig


@app.callback(Output("g-ml","figure"), *INPUTS)
def cb_ml(years, seasons, risks):
    df = filter_df(years, seasons, risks)
    if zip_preds is not None:
        data = zip_preds["predicted_risk"].value_counts().reset_index()
        data.columns = ["risk","count"]
    else:
        data = df["risk_category"].value_counts().reset_index()
        data.columns = ["risk","count"]
    order = ["Critical","High","Moderate","Low"]
    data["risk"] = pd.Categorical(data["risk"],categories=order,ordered=True)
    data = data.sort_values("risk")
    fig = go.Figure(go.Pie(
        labels=data["risk"], values=data["count"], hole=0.55,
        marker=dict(colors=[RISK_COLORS.get(r,C["muted"]) for r in data["risk"]]),
        textfont=dict(size=10,color=C["text"]), textinfo="label+percent"))
    fig.update_layout(**PLOT_BASE, showlegend=False,
        annotations=[dict(text="ML<br>Risk",x=0.5,y=0.5,
                          font_size=11,font_color=C["muted"],showarrow=False)])
    return fig


@app.callback(Output("g-risk","figure"), *INPUTS)
def cb_risk(years, seasons, risks):
    df   = filter_df(years, seasons, risks)
    data = df["risk_category"].value_counts().reset_index()
    data.columns = ["cat","count"]
    order = ["Critical","High","Moderate","Low"]
    data["cat"] = pd.Categorical(data["cat"],categories=order,ordered=True)
    data = data.sort_values("cat")
    fig  = go.Figure(go.Bar(
        x=data["cat"], y=data["count"],
        marker_color=[RISK_COLORS.get(c,C["muted"]) for c in data["cat"]],
        text=data["count"], textposition="outside",
        textfont=dict(color=C["muted"],size=11)))
    fig.update_layout(**PLOT_BASE,
        xaxis=dict(showgrid=False,color=C["text"]),
        yaxis=dict(showgrid=False,visible=False),bargap=0.25)
    return fig


if __name__ == "__main__":
    print(f"\n{'='*52}")
    print(f"  Air Quality Dashboard — Houston MSA")
    print(f"  {len(df_master):,} records loaded")
    print(f"  Open: http://127.0.0.1:8051")
    print(f"{'='*52}\n")
    app.run(debug=True, host="127.0.0.1", port=8051)
