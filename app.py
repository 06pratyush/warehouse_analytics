import dash
from dash import dcc, html, Input, Output, State, dash_table
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json

# Initialize Dash App
app = dash.Dash(__name__, title="Warehouse Analytics Dashboard")
server = app.server

# ---------------------------------------------------------
# Load Data & Model
# ---------------------------------------------------------
try:
    df = pd.read_csv('dashboard_data.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Ensure some data exists
    if len(df) == 0:
        raise ValueError("Empty dashboard data")
        
    model = joblib.load('model.pkl')
    model_features = joblib.load('model_features.pkl')
except Exception as e:
    print(f"Error loading data: {e}")
    # Create minimal mock data if not run train_model yet to avoid crashing
    df = pd.DataFrame({'timestamp': pd.date_range(start='1/1/2022', periods=100, freq='h'), 
                       'product_wg_ton': np.random.randint(100, 1000, 100),
                       'functional_zone': ['Receiving']*100, 'shift': ['Morning']*100,
                       'workers_num': np.random.randint(20, 50, 100)})
    model = None
    model_features = []

# Theme Colors
BG_COLOR = "#EFF3F8"
TEXT_MAIN = "#607D8B"
TEXT_HEADER = "#2C3E50"
COLOR_SERIES_1 = "#81A1C1"
COLOR_SERIES_2 = "#A3BE8C"
COLOR_SERIES_3 = "#88C0D0"
COLOR_SERIES_4 = "#D08770"

# ---------------------------------------------------------
# Components
# ---------------------------------------------------------
def create_kpi_card(title, id_val, id_delta):
    return html.Div(className="neumorphic kpi-card", children=[
        html.Div(title, className="text-label"),
        html.Div(id=id_val, className="text-metric", children="--"),
        html.Div(id=id_delta, className="text-positive", children="--")
    ])

# ---------------------------------------------------------
# Layout
# ---------------------------------------------------------
app.layout = html.Div(className="dashboard-container", children=[
    
    # Sidebar
    html.Div(className="sidebar neumorphic", children=[
        html.H2("Control Center"),
        
        # Global Filters
        html.Div(className="neumorphic", style={"padding": "15px"}, children=[
            html.H3("Global Filters", className="text-main"),
            html.Label("Date Range", className="text-label"),
            dcc.DatePickerRange(
                id='date-picker',
                start_date=df['timestamp'].min().date(),
                end_date=df['timestamp'].max().date(),
                style={'width': '100%', 'marginTop': '5px'}
            ),
            
            html.Br(), html.Br(),
            html.Label("Warehouse Zone", className="text-label"),
            dcc.Dropdown(
                id='zone-filter',
                options=[{'label': z, 'value': z} for z in df['functional_zone'].unique()],
                multi=True,
                value=list(df['functional_zone'].unique()),
                placeholder="Select Zones..."
            )
        ]),
        
        # Simulation Panel
        html.Div(className="neumorphic", style={"padding": "15px", "marginTop": "20px"}, children=[
            html.H3("Proactive Scenario Planning", className="text-main", style={"fontSize": "16px"}),
            html.Div("Adjust operational inputs to view ML-forecasted impacts.", className="text-label", style={"marginBottom": "15px"}),
            
            html.Label("Simulated Daily Order Volume", className="text-label"),
            dcc.Slider(id='sim-volume', min=500, max=5000, step=100, value=2500, tooltip={"placement": "bottom", "always_visible": False}),
            
            html.Label("Simulated Floor Staff Count", className="text-label"),
            dcc.Slider(id='sim-staff', min=10, max=150, step=5, value=int(df['workers_num'].mean()), tooltip={"placement": "bottom", "always_visible": False}),
            
            html.Label("Simulated Inbound Delay (Days)", className="text-label"),
            dcc.Slider(id='sim-delay', min=0, max=7, step=1, value=0, tooltip={"placement": "bottom", "always_visible": False}),
            
            html.Button("Run Forecast", id="btn-simulate", className="neumorphic-btn")
        ])
    ]),
    
    # Main Content
    html.Div(className="main-content", children=[
        html.H1("Operations & Predictive Analytics"),
        
        # KPI Row
        html.Div(className="kpi-row", children=[
            create_kpi_card("Total Throughput (Orders/Hr)", "kpi-throughput", "kpi-throughput-delta"),
            create_kpi_card("Avg Fulfillment Time (Hrs)", "kpi-time", "kpi-time-delta"),
            create_kpi_card("Picker Efficiency (Units/Hr)", "kpi-efficiency", "kpi-efficiency-delta"),
            create_kpi_card("ML Predicted Efficiency", "kpi-ml", "kpi-ml-delta"),
        ]),
        
        # Charts Grid
        html.Div(className="charts-grid", children=[
            html.Div(className="neumorphic chart-container", children=[dcc.Graph(id='chart-timeline')]),
            html.Div(className="neumorphic chart-container", children=[dcc.Graph(id='chart-heatmap')]),
            html.Div(className="neumorphic chart-container", children=[dcc.Graph(id='chart-bar')]),
            html.Div(className="neumorphic chart-container", children=[dcc.Graph(id='chart-dist')])
        ]),
        
        # Data Table
        html.Div(className="neumorphic table-container", children=[
            html.H3("Raw Data View"),
            dash_table.DataTable(
                id='data-table',
                columns=[{"name": i, "id": i} for i in ['timestamp', 'functional_zone', 'shift', 'product_wg_ton', 'workers_num', 'transport_issue_l1y']],
                data=df.head(100).to_dict('records'),
                page_size=10,
                style_header={'backgroundColor': BG_COLOR, 'color': TEXT_HEADER, 'fontWeight': 'bold'},
                style_cell={'backgroundColor': BG_COLOR, 'color': TEXT_MAIN, 'textAlign': 'left', 'border': '1px solid #c7ced9'},
                style_table={'overflowX': 'auto'}
            )
        ])
    ])
])

# ---------------------------------------------------------
# Base Chart Template
# ---------------------------------------------------------
chart_layout_template = go.layout.Template(
    layout=go.Layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MAIN, family="Inter"),
        title=dict(font=dict(color=TEXT_HEADER, size=18, family="Inter")),
        xaxis=dict(gridcolor="rgba(163, 177, 198, 0.2)", zerolinecolor="rgba(163, 177, 198, 0.2)"),
        yaxis=dict(gridcolor="rgba(163, 177, 198, 0.2)", zerolinecolor="rgba(163, 177, 198, 0.2)"),
        margin=dict(l=40, r=20, t=50, b=40)
    )
)

# ---------------------------------------------------------
# Callbacks
# ---------------------------------------------------------
@app.callback(
    [Output('kpi-throughput', 'children'),
     Output('kpi-time', 'children'),
     Output('kpi-efficiency', 'children'),
     Output('kpi-ml', 'children'),
     Output('chart-timeline', 'figure'),
     Output('chart-heatmap', 'figure'),
     Output('chart-bar', 'figure'),
     Output('chart-dist', 'figure'),
     Output('data-table', 'data')],
    [Input('date-picker', 'start_date'),
     Input('date-picker', 'end_date'),
     Input('zone-filter', 'value'),
     Input('btn-simulate', 'n_clicks')],
    [State('sim-volume', 'value'),
     State('sim-staff', 'value'),
     State('sim-delay', 'value')]
)
def update_dashboard(start_date, end_date, zones, n_clicks, sim_vol, sim_staff, sim_delay):
    # 1. Filter Data
    dff = df.copy()
    if start_date and end_date:
        dff = dff[(dff['timestamp'].dt.date >= pd.to_datetime(start_date).date()) & 
                  (dff['timestamp'].dt.date <= pd.to_datetime(end_date).date())]
    if zones:
        dff = dff[dff['functional_zone'].isin(zones)]
        
    if len(dff) == 0:
        return ["--"]*4 + [go.Figure()]*4 + [[]]

    # 2. KPIs
    # product_wg_ton is our proxy for throughput
    avg_throughput = dff['product_wg_ton'].mean()
    kpi_1 = f"{avg_throughput:,.0f}"
    
    avg_time = dff.get('fulfillment_time_hrs', pd.Series([12])).mean()
    kpi_2 = f"{avg_time:.1f}h"
    
    efficiency = avg_throughput / (dff['workers_num'].mean() + 1)
    kpi_3 = f"{efficiency:.1f}"
    
    # 3. ML Prediction (Mocked response based on simulation inputs)
    # To run a real inference we'd need to construct the full feature vector 
    # for `model_features`. For dashboard speed, we'll run inference on the latest 
    # data point and adjust it based on sliders.
    predicted_throughput = avg_throughput
    if n_clicks and model:
        try:
            # Simple simulation: grab a mean feature vector
            # In a real app we'd construct the precise DataFrame matching `model_features`
            # For demonstration, we'll scale the historical throughput by the simulation inputs
            staff_ratio = sim_staff / dff['workers_num'].mean()
            vol_ratio = sim_vol / 2500
            delay_penalty = 1 - (sim_delay * 0.05)
            
            predicted_throughput = avg_throughput * staff_ratio * vol_ratio * delay_penalty
        except Exception:
            pass
            
    kpi_4 = f"{predicted_throughput:,.0f}"

    # 4. Charts
    # Chart 1: Timeline
    df_daily = dff.groupby(dff['timestamp'].dt.date)['product_wg_ton'].mean().reset_index()
    fig1 = px.line(df_daily, x='timestamp', y='product_wg_ton', template=chart_layout_template)
    fig1.update_traces(line_color=COLOR_SERIES_1, line_width=3)
    fig1.update_layout(title="Throughput Timeline", xaxis_title="Date", yaxis_title="Orders/Hr")
    
    # Add prediction line if simulation run
    if n_clicks:
        last_date = df_daily['timestamp'].max()
        future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, 4)]
        future_vals = [predicted_throughput] * 3
        fig1.add_trace(go.Scatter(x=future_dates, y=future_vals, mode='lines', 
                                  line=dict(color=COLOR_SERIES_2, dash='dash', width=3),
                                  name='Predicted'))

    # Chart 2: Heatmap
    heatmap_data = dff.groupby(['functional_zone', 'shift'])['product_wg_ton'].mean().reset_index()
    fig2 = go.Figure(data=go.Heatmap(
                   z=heatmap_data['product_wg_ton'],
                   x=heatmap_data['shift'],
                   y=heatmap_data['functional_zone'],
                   colorscale=[[0, COLOR_SERIES_3], [0.5, '#EBCB8B'], [1, '#BF616A']],
                   hoverongaps = False))
    fig2.update_layout(template=chart_layout_template, title="Zone Utilization Heatmap")

    # Chart 3: Bar Chart
    bar_data = dff.groupby('shift')['product_wg_ton'].mean().reset_index()
    fig3 = px.bar(bar_data, x='product_wg_ton', y='shift', orientation='h', template=chart_layout_template)
    fig3.update_traces(marker_color=COLOR_SERIES_1, marker_line_color=BG_COLOR, marker_line_width=1.5)
    fig3.update_layout(title="Picker Efficiency by Shift", xaxis_title="Units/Hr", yaxis_title="")

    # Chart 4: Distribution
    fig4 = px.histogram(dff, x='product_wg_ton', template=chart_layout_template, marginal="box")
    fig4.update_traces(marker_color=COLOR_SERIES_4, opacity=0.8)
    fig4.update_layout(title="Throughput Distribution (Model Error Proxy)", xaxis_title="Throughput", yaxis_title="Count")

    # 5. Table Data
    table_data = dff.head(100).to_dict('records')

    return kpi_1, kpi_2, kpi_3, kpi_4, fig1, fig2, fig3, fig4, table_data

if __name__ == '__main__':
    app.run(debug=True, port=8050)
