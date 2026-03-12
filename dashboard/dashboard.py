"""
Forex Trading Bot - Web Dashboard
"""

import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import sqlite3
import pandas as pd
import os

app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server

API_URL = 'http://localhost:5000/api'

# ── CSS ───────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=DM+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:       #1c1917;
  --s1:       #292524;
  --s2:       #3c3735;
  --s3:       #44403c;
  --border:   #57534e;
  --text:     #e7e5e4;
  --muted:    #a8a29e;
  --dim:      #78716c;

  --teal:     #2dd4bf;
  --teal-dim: rgba(45,212,191,0.12);
  --amber:    #fbbf24;
  --amber-dim:rgba(251,191,36,0.12);
  --rose:     #fb7185;
  --rose-dim: rgba(251,113,133,0.12);
  --sky:      #38bdf8;

  --font:     'DM Sans', sans-serif;
  --mono:     'IBM Plex Mono', monospace;
}

body { background: var(--bg); color: var(--text); font-family: var(--font); }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--s3); border-radius: 4px; }

/* ── Header ── */
.hdr {
  display: flex; align-items: center; gap: 14px;
  padding: 16px 36px;
  background: var(--s1);
  border-bottom: 1px solid var(--s2);
  position: sticky; top: 0; z-index: 50;
}
.hdr-mark {
  font-family: var(--mono); font-size: 1rem; font-weight: 600;
  color: var(--teal); letter-spacing: -0.02em;
}
.hdr-mark em { color: var(--text); font-style: normal; }
.hdr-sep { flex: 1; }
.hdr-pill {
  font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.12em;
  color: var(--teal); border: 1px solid var(--s3);
  background: var(--teal-dim);
  padding: 3px 10px; border-radius: 3px;
}

/* ── Layout ── */
.wrap {
  max-width: 1480px; margin: 0 auto;
  padding: 28px 36px;
  display: grid; grid-template-columns: 300px 1fr; gap: 20px;
}

/* ── Sidebar ── */
.sidebar { display: flex; flex-direction: column; gap: 14px; }

/* ── Card ── */
.card {
  background: var(--s1);
  border: 1px solid var(--s2);
  border-radius: 10px;
  padding: 20px;
}
.card-tag {
  font-family: var(--mono); font-size: 0.6rem; letter-spacing: 0.16em;
  color: var(--dim); text-transform: uppercase; margin-bottom: 10px;
}
.card h3 { font-size: 0.95rem; font-weight: 600; color: var(--text); margin-bottom: 14px; }

/* ── Upload ── */
.drop-zone {
  border: 1px dashed var(--s3); border-radius: 8px;
  padding: 24px 16px; text-align: center; cursor: pointer;
  background: var(--bg); transition: border-color 0.18s, background 0.18s;
}
.drop-zone:hover { border-color: var(--teal); background: var(--teal-dim); }
.drop-icon { font-size: 22px; margin-bottom: 6px; display: block; }
.drop-hint {
  font-family: var(--mono); font-size: 0.68rem; color: var(--dim); line-height: 1.7;
}
.drop-hint a { color: var(--teal); text-decoration: none; }

/* ── API Error box ── */
.api-error-box {
  margin-top: 10px; padding: 12px 14px;
  background: var(--rose-dim);
  border: 1px solid rgba(251,113,133,0.3);
  border-radius: 6px;
}
.err-title {
  font-family: var(--mono); font-size: 0.72rem; font-weight: 600;
  color: var(--rose); margin-bottom: 6px;
}
.err-body {
  font-family: var(--mono); font-size: 0.65rem; color: var(--muted); line-height: 1.6;
}
.err-cmd {
  margin-top: 6px; padding: 6px 10px;
  background: rgba(0,0,0,0.3); border-radius: 4px;
  font-family: var(--mono); font-size: 0.65rem; color: var(--amber);
}

/* ── Inputs ── */
.row-pair { display: flex; flex-direction: column; gap: 8px; margin-bottom: 12px; }
.inp-row { display: flex; align-items: center; justify-content: space-between; }
.lbl { font-family: var(--mono); font-size: 0.66rem; color: var(--muted); }
.inp {
  background: var(--bg) !important; border: 1px solid var(--s3) !important;
  border-radius: 6px !important; color: var(--text) !important;
  font-family: var(--mono) !important; font-size: 0.8rem !important;
  padding: 5px 9px !important; width: 88px !important;
  outline: none !important; transition: border-color 0.15s !important;
}
.inp:focus { border-color: var(--teal) !important; }

/* ── Buttons ── */
.btn {
  padding: 9px 18px; border: none; border-radius: 7px;
  font-family: var(--font); font-weight: 600; font-size: 0.8rem;
  cursor: pointer; transition: opacity 0.15s, transform 0.1s;
  display: inline-flex; align-items: center; gap: 6px;
}
.btn:hover { opacity: 0.82; transform: translateY(-1px); }
.btn-teal  { background: var(--teal);  color: #0f1a19; width: 100%; justify-content: center; }
.btn-amber { background: var(--amber); color: #1a1500; }
.btn-rose  { background: var(--rose);  color: white; }
.btn-ghost {
  background: transparent; color: var(--muted);
  border: 1px solid var(--s3);
}
.btn-ghost:hover { color: var(--teal); border-color: var(--teal); }

/* ── Status chips ── */
.chip-ok {
  display: inline-flex; align-items: center; gap: 5px;
  font-family: var(--mono); font-size: 0.68rem;
  color: var(--teal); background: var(--teal-dim);
  border: 1px solid rgba(45,212,191,0.25);
  padding: 3px 10px; border-radius: 3px;
}
.chip-err {
  display: inline-flex; align-items: center; gap: 5px;
  font-family: var(--mono); font-size: 0.68rem;
  color: var(--rose); background: var(--rose-dim);
  border: 1px solid rgba(251,113,133,0.25);
  padding: 3px 10px; border-radius: 3px;
}

/* ── Upload detail ── */
.upload-detail {
  margin-top: 10px; padding: 10px 12px;
  background: var(--teal-dim);
  border: 1px solid rgba(45,212,191,0.18);
  border-radius: 6px;
}
.upload-detail p {
  font-family: var(--mono); font-size: 0.66rem;
  color: var(--muted); margin: 2px 0; line-height: 1.6;
}
.upload-detail p.hi { color: var(--teal); }

/* ── System stats ── */
.sys-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 11px 0; border-bottom: 1px solid var(--s2);
}
.sys-row:last-child { border-bottom: none; }
.sys-lbl { font-family: var(--mono); font-size: 0.62rem; color: var(--dim); letter-spacing: 0.1em; }
.sys-val { font-family: var(--mono); font-size: 0.85rem; color: var(--text); font-weight: 600; }

/* ── Tab content ── */
.tab-body { padding: 24px; }

/* ── Metric grid ── */
.metric-grid { display: grid; gap: 10px; margin-bottom: 16px; }
.metric-cell {
  background: var(--s2); border: 1px solid var(--s3);
  border-radius: 8px; padding: 14px; text-align: center;
}
.mc-lbl {
  font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--dim); margin-bottom: 5px;
}
.mc-val { font-family: var(--mono); font-size: 1.1rem; font-weight: 600; color: var(--text); }
.mc-val.teal  { color: var(--teal); }
.mc-val.rose  { color: var(--rose); }
.mc-val.amber { color: var(--amber); }

/* ── Prediction cards ── */
.pred-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 14px; margin-bottom: 20px; }
.pred-cell {
  background: var(--s2); border: 1px solid var(--s3);
  border-radius: 8px; padding: 18px; text-align: center;
}
.pc-lbl {
  font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--dim); margin-bottom: 7px;
}
.pc-val { font-family: var(--mono); font-size: 1.5rem; font-weight: 600; }

/* ── Capital bar ── */
.cap-bar {
  display: flex; align-items: center; justify-content: center; gap: 10px;
  padding: 12px; background: var(--s2); border-radius: 7px; margin-bottom: 14px;
}
.cap-lbl { font-family: var(--mono); font-size: 0.62rem; color: var(--dim); letter-spacing: 0.1em; }
.cap-val { font-family: var(--mono); font-size: 1rem; font-weight: 600; color: var(--teal); }

/* ── Train detail ── */
.train-detail {
  margin-top: 10px; padding: 10px 12px;
  background: var(--s2); border: 1px solid var(--s3); border-radius: 6px;
}
.train-detail p {
  font-family: var(--mono); font-size: 0.66rem; color: var(--muted); margin: 2px 0; line-height: 1.6;
}
"""

# ── Plotly base layout ────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor='#292524',
    plot_bgcolor='#1c1917',
    font=dict(family='IBM Plex Mono, monospace', color='#a8a29e', size=11),
    xaxis=dict(gridcolor='#3c3735', linecolor='#3c3735', zerolinecolor='#3c3735'),
    yaxis=dict(gridcolor='#3c3735', linecolor='#3c3735', zerolinecolor='#3c3735'),
    legend=dict(bgcolor='rgba(0,0,0,0)'),
    margin=dict(l=14, r=14, t=44, b=14),
)

app.index_string = (
    '<!DOCTYPE html><html><head>{%metas%}<title>FXBot</title>{%favicon%}{%css%}'
    '<style>' + CUSTOM_CSS + '</style></head>'
    '<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>'
)

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div([

    html.Div([
        html.Div([html.Span('FX', style={'color': '#2dd4bf'}), html.Em('bot')], className='hdr-mark'),
        html.Div('FOREX TRADING DASHBOARD', style={
            'fontFamily': 'IBM Plex Mono', 'fontSize': '0.62rem',
            'color': '#57534e', 'letterSpacing': '0.14em',
        }),
        html.Div(className='hdr-sep'),
        html.Div('● SYSTEM ACTIVE', className='hdr-pill'),
    ], className='hdr'),

    html.Div([

        # ── Sidebar ──────────────────────────────────────────────────────────
        html.Div([

            html.Div([
                html.Div('01 / DATA', className='card-tag'),
                html.H3('Upload CSV'),
                dcc.Upload(
                    id='upload-data',
                    children=html.Div([
                        html.Span('↑', className='drop-icon'),
                        html.Div(['Drag & drop or ', html.A('select file'),
                                  html.Br(), 'OHLCV .csv format'], className='drop-hint'),
                    ], className='drop-zone'),
                    multiple=False,
                ),
                html.Div(id='upload-status', style={'marginTop': '10px'}),
            ], className='card'),

            html.Div([
                html.Div('02 / MODEL', className='card-tag'),
                html.H3('Train ML Model'),
                html.Div([
                    html.Div([html.Div('Stop Loss (pips)', className='lbl'),
                              dcc.Input(id='sl-input', type='number', value=50, className='inp')],
                             className='inp-row'),
                    html.Div([html.Div('Take Profit (pips)', className='lbl'),
                              dcc.Input(id='tp-input', type='number', value=100, className='inp')],
                             className='inp-row'),
                ], className='row-pair'),
                html.Button('Train Model', id='train-btn', n_clicks=0, className='btn btn-teal'),
                html.Div(id='training-status', style={'marginTop': '10px'}),
            ], className='card'),

            html.Div([
                html.Div('03 / STATUS', className='card-tag'),
                html.H3('System'),
                html.Div([
                    html.Div([html.Div('MODEL', className='sys-lbl'),
                              html.Div(id='model-status-card', children='—', className='sys-val')],
                             className='sys-row'),
                    html.Div([html.Div('DATA', className='sys-lbl'),
                              html.Div(id='data-status-card', children='—', className='sys-val')],
                             className='sys-row'),
                ]),
            ], className='card'),

        ], className='sidebar'),

        # ── Content ──────────────────────────────────────────────────────────
        html.Div([
            dcc.Tabs(id='tabs', value='tab-chart', children=[

                dcc.Tab(label='Price Chart', value='tab-chart', children=[
                    html.Div([
                        dcc.Graph(id='price-chart', config={'displayModeBar': False}),
                        html.Button('↺  Refresh', id='update-chart-btn', n_clicks=0,
                                    className='btn btn-ghost',
                                    style={'marginTop': '12px', 'padding': '7px 16px'}),
                    ], className='tab-body'),
                ]),

                dcc.Tab(label='ML Performance', value='tab-ml', children=[
                    html.Div([
                        html.Div([
                            dcc.Graph(id='feature-importance-chart', config={'displayModeBar': False},
                                      style={'display': 'inline-block', 'width': '50%'}),
                            dcc.Graph(id='confusion-matrix-heatmap', config={'displayModeBar': False},
                                      style={'display': 'inline-block', 'width': '50%'}),
                        ]),
                        html.Div(id='metrics-cards'),
                    ], className='tab-body'),
                ]),

                dcc.Tab(label='Backtest', value='tab-backtest', children=[
                    html.Div([
                        html.Div([
                            html.Div('Initial Capital', className='lbl', style={'marginBottom': '5px'}),
                            html.Div([
                                dcc.Input(id='initial-capital', type='number', value=10000, className='inp'),
                                html.Button('▶  Run Backtest', id='backtest-btn', n_clicks=0,
                                            className='btn btn-amber', style={'marginLeft': '14px'}),
                            ], style={'display': 'flex', 'alignItems': 'center'}),
                        ], style={'marginBottom': '22px'}),
                        html.Div(id='backtest-results'),
                        dcc.Graph(id='equity-curve-chart', config={'displayModeBar': False}),
                    ], className='tab-body'),
                ]),

                dcc.Tab(label='Predictions', value='tab-predict', children=[
                    html.Div([
                        html.Button('⚡  Get Prediction', id='predict-btn', n_clicks=0,
                                    className='btn btn-rose', style={'marginBottom': '22px'}),
                        html.Div(id='prediction-display'),
                        dcc.Graph(id='regime-chart', config={'displayModeBar': False}),
                    ], className='tab-body'),
                ]),

                dcc.Tab(label='RL Database', value='tab-rl', children=[
                    html.Div([
                        html.Button('↺  Refresh Database', id='refresh-rl-btn', n_clicks=0,
                                    className='btn btn-ghost', style={'marginBottom': '16px'}),
                        dash_table.DataTable(
                            id='rl-table', page_size=15,
                            style_table={'overflowX': 'auto'},
                            style_cell={
                                'textAlign': 'center', 'padding': '10px 14px',
                                'fontFamily': 'IBM Plex Mono, monospace',
                                'fontSize': '11px', 'backgroundColor': '#1c1917',
                                'color': '#d6d3d1', 'border': '1px solid #3c3735',
                            },
                            style_header={
                                'backgroundColor': '#292524', 'color': '#2dd4bf',
                                'fontWeight': '600', 'letterSpacing': '0.08em',
                                'border': '1px solid #3c3735',
                            },
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#242120'},
                                # Minimalist color coding for trade outcomes
                                {'if': {'filter_query': '{reward} > 0', 'column_id': 'reward'}, 
                                 'color': '#2dd4bf', 'fontWeight': '600'},
                                {'if': {'filter_query': '{reward} < 0', 'column_id': 'reward'}, 
                                 'color': '#fb7185', 'fontWeight': '600'},
                                {'if': {'filter_query': '{reward} contains "PENDING"', 'column_id': 'reward'}, 
                                 'color': '#fbbf24', 'fontStyle': 'italic'},
                            ],
                        ),
                    ], className='tab-body'),
                ]),

            ], colors={'border': '#3c3735', 'primary': '#2dd4bf', 'background': '#292524'}),

        ], style={
            'background': '#292524', 'border': '1px solid #3c3735',
            'borderRadius': '10px', 'overflow': 'hidden', 'flex': '1',
        }),

    ], className='wrap'),

    dcc.Interval(id='interval-component', interval=60000, n_intervals=0),
    dcc.Store(id='upload-reset-store', data=0),
])


# ── Helpers ───────────────────────────────────────────────────────────────────
def _api_error_html(exc):
    """Friendly diagnostic when Flask API can't be reached."""
    msg = str(exc)
    is_conn = any(k in msg for k in ('Connection', 'timed out', 'refused', 'aborted'))
    if is_conn:
        return html.Div([
            html.Div('✗  Cannot reach Flask API', className='err-title'),
            html.Div('Make sure your backend is running on port 5000.', className='err-body'),
            html.Div('python app.py', className='err-cmd'),
            html.Div(f'Detail: {msg}', className='err-body', style={'marginTop': '6px', 'wordBreak': 'break-all'}),
        ], className='api-error-box')
    return html.Div(f'✗ {msg}', className='chip-err')


# ── Callbacks ─────────────────────────────────────────────────────────────────
# NOTE: No reset callback here — that caused a dependency cycle.
# Instead we store a hash of the last processed content in upload-reset-store.
# If the same content fires again (Dash re-render), we skip it.
# Different files always have different hashes, so they always process.

@app.callback(
    [Output('upload-status', 'children'),
     Output('data-status-card', 'children'),
     Output('upload-reset-store', 'data')],
    Input('upload-data', 'contents'),
    [State('upload-data', 'filename'),
     State('upload-reset-store', 'data')],
    prevent_initial_call=True,
)
def upload_file(contents, filename, last_hash):
    if contents is None:
        return dash.no_update, dash.no_update, dash.no_update

    import hashlib
    content_hash = hashlib.md5(contents[:200].encode()).hexdigest()
    if content_hash == last_hash:
        return dash.no_update, dash.no_update, dash.no_update

    try:
        import base64
        from io import BytesIO

        raw = contents[0] if isinstance(contents, list) else contents
        _, b64 = raw.split(',', 1) if ',' in raw else ('', raw)
        decoded = base64.b64decode(b64)

        response = requests.post(
            f'{API_URL}/upload',
            files={'file': (filename, BytesIO(decoded), 'text/csv')},
            data={'timeframe': '1h'},
            timeout=30,
        )

        if response.status_code == 200:
            stats = response.json()['statistics']
            status = html.Div([
                html.Div('✓  Uploaded successfully', className='chip-ok', style={'marginBottom': '8px'}),
                html.Div([
                    html.P(f"{stats['start_date']}  →  {stats['end_date']}", className='hi'),
                    html.P(f"Range   {stats['price_range']}"),
                    html.P(f"Candles {stats['total_candles']:,}"),
                ], className='upload-detail'),
            ])
            data_status = html.Div([
                html.Div(f"{stats['total_candles']:,}", style={
                    'color': '#2dd4bf', 'fontFamily': 'IBM Plex Mono', 'fontWeight': '600',
                }),
                html.Div('candles', style={
                    'fontSize': '0.62rem', 'color': '#78716c',
                    'fontFamily': 'IBM Plex Mono', 'letterSpacing': '0.1em',
                }),
            ])
            return status, data_status, content_hash

        err = response.json().get('error', 'Upload failed') if response.content else 'Upload failed'
        return html.Div(f'✗ {err}', className='chip-err'), dash.no_update, content_hash

    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        return _api_error_html(e), dash.no_update, last_hash
    except Exception as e:
        import traceback; print(traceback.format_exc())
        return _api_error_html(e), dash.no_update, last_hash


@app.callback(
    [Output('training-status', 'children'),
     Output('model-status-card', 'children')],
    Input('train-btn', 'n_clicks'),
    [State('sl-input', 'value'), State('tp-input', 'value')],
)
def train_model(n_clicks, sl, tp):
    if n_clicks == 0:
        return dash.no_update, dash.no_update
    try:
        r = requests.post(f'{API_URL}/train',
                          data={'stop_loss_pips': sl, 'take_profit_pips': tp, 'test_size': 0.2},
                          timeout=60)
        if r.status_code == 200:
            m = r.json()['metrics']
            status = html.Div([
                html.Div('✓  Model trained', className='chip-ok', style={'marginBottom': '8px'}),
                html.Div([
                    html.P(f"Accuracy   {m['accuracy']:.2%}"),
                    html.P(f"Precision  {m['precision']:.2%}"),
                    html.P(f"Recall     {m['recall']:.2%}"),
                    html.P(f"Split      {m['train_size']} / {m['test_size']}"),
                ], className='train-detail'),
            ])
            model_status = html.Div([
                html.Div('✓ Ready', style={'color': '#2dd4bf', 'fontFamily': 'IBM Plex Mono', 'fontWeight': '600'}),
                html.Div(f"{m['accuracy']:.1%} acc", style={
                    'fontSize': '0.62rem', 'color': '#78716c', 'fontFamily': 'IBM Plex Mono',
                }),
            ])
            return status, model_status
        err = r.json().get('error', 'Unknown')
        return html.Div(f'✗ {err}', className='chip-err'), dash.no_update
    except Exception as e:
        return _api_error_html(e), dash.no_update


@app.callback(Output('price-chart', 'figure'), Input('update-chart-btn', 'n_clicks'))
def price_chart(n):
    fig = go.Figure()
    try:
        r = requests.get(f'{API_URL}/indicators/chart', timeout=15)
        if r.status_code != 200:
            fig.update_layout(**PL, title='No data — upload a CSV first')
            return fig
        d = r.json()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.02, row_heights=[0.72, 0.28])
        fig.add_trace(go.Candlestick(
            x=d['timestamp'], open=d['open'], high=d['high'], low=d['low'], close=d['close'],
            name='Price',
            increasing_line_color='#2dd4bf', decreasing_line_color='#fb7185',
            increasing_fillcolor='rgba(45,212,191,0.15)',
            decreasing_fillcolor='rgba(251,113,133,0.15)',
        ), row=1, col=1)
        if d.get('ema_20'):
            fig.add_trace(go.Scatter(x=d['timestamp'], y=d['ema_20'], name='EMA 20',
                                     line=dict(color='#fbbf24', width=1.5)), row=1, col=1)
        if d.get('bb_upper') and d.get('bb_lower'):
            fig.add_trace(go.Scatter(x=d['timestamp'], y=d['bb_upper'], name='BB Upper',
                                     line=dict(color='#78716c', width=1, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=d['timestamp'], y=d['bb_lower'], name='BB Lower',
                                     line=dict(color='#78716c', width=1, dash='dot'),
                                     fill='tonexty', fillcolor='rgba(120,113,108,0.06)'), row=1, col=1)
        if d.get('rsi'):
            fig.add_trace(go.Scatter(x=d['timestamp'], y=d['rsi'], name='RSI',
                                     line=dict(color='#38bdf8', width=1.5)), row=2, col=1)
            fig.add_hline(y=70, line_dash='dot', line_color='#fb7185', row=2, col=1)
            fig.add_hline(y=30, line_dash='dot', line_color='#2dd4bf', row=2, col=1)
        fig.update_layout(**PL, height=620, xaxis_rangeslider_visible=False, hovermode='x unified')
        return fig
    except Exception as e:
        fig.update_layout(**PL, title=f'Error: {e}')
        return fig


@app.callback(Output('feature-importance-chart', 'figure'), Input('train-btn', 'n_clicks'))
def feature_chart(n):
    fig = go.Figure()
    try:
        r = requests.get(f'{API_URL}/features', timeout=10)
        if r.status_code != 200:
            fig.update_layout(**PL, title='Train model first')
            return fig
        top = dict(list(r.json()['features'].items())[:10])
        vals = list(top.values())
        norm = [v / max(vals) for v in vals] if vals else vals
        fig.add_trace(go.Bar(
            x=vals, y=list(top.keys()), orientation='h',
            marker=dict(color=norm, colorscale=[[0, '#3c3735'], [1, '#2dd4bf']]),
            text=[f'{v:.4f}' for v in vals], textposition='outside',
            textfont=dict(color='#a8a29e'),
        ))
        fig.update_layout(**PL, height=380, title='Feature Importances', xaxis_title='Score')
        return fig
    except Exception as e:
        fig.update_layout(**PL, title=f'Error: {e}')
        return fig


@app.callback(Output('confusion-matrix-heatmap', 'figure'), Input('train-btn', 'n_clicks'))
def confusion_matrix(n):
    fig = go.Figure()
    try:
        r = requests.get(f'{API_URL}/confusion_matrix', timeout=10)
        if r.status_code != 200:
            fig.update_layout(**PL, title='Train model first')
            return fig
        d = r.json()
        fig.add_trace(go.Heatmap(
            z=d['confusion_matrix'], x=d['labels'], y=d['labels'],
            colorscale=[[0, '#1c1917'], [1, '#2dd4bf']],
            text=d['confusion_matrix'], texttemplate='%{text}', textfont={'size': 18},
        ))
        fig.update_layout(**PL, height=380, title='Confusion Matrix',
                          xaxis_title='Predicted', yaxis_title='Actual')
        return fig
    except Exception as e:
        fig.update_layout(**PL, title=f'Error: {e}')
        return fig


@app.callback(
    [Output('backtest-results', 'children'), Output('equity-curve-chart', 'figure')],
    Input('backtest-btn', 'n_clicks'),
    State('initial-capital', 'value'),
)
def backtest(n, cap):
    fig = go.Figure()
    fig.update_layout(**PL, title="Click 'Run Backtest' to start")
    if n == 0:
        return dash.no_update, fig
    try:
        r = requests.post(f'{API_URL}/backtest', data={
            'initial_capital': cap, 'stop_loss_pips': 50,
            'take_profit_pips': 100, 'risk_percent': 1.0,
        }, timeout=45)
        if r.status_code != 200:
            err = r.json().get('error', 'Error') if r.content else 'API error'
            fig.update_layout(**PL, title=f'Error: {err}')
            return html.Div(f'✗ {err}', className='chip-err'), fig

        data = r.json()
        res = data['results']

        def col(v):
            return 'teal' if v > 0 else 'rose'

        results_html = html.Div([
            html.Div([
                html.Div([html.Div('TRADES', className='mc-lbl'),
                          html.Div(str(res['total_trades']), className='mc-val amber')], className='metric-cell'),
                html.Div([html.Div('WIN RATE', className='mc-lbl'),
                          html.Div(f"{res['win_rate']:.1f}%", className=f"mc-val {col(res['win_rate']-50)}")],
                         className='metric-cell'),
                html.Div([html.Div('TOTAL PNL', className='mc-lbl'),
                          html.Div(f"${res['total_pnl']:,.2f}", className=f"mc-val {col(res['total_pnl'])}")],
                         className='metric-cell'),
                html.Div([html.Div('PROFIT FACTOR', className='mc-lbl'),
                          html.Div(f"{res['profit_factor']:.2f}", className='mc-val')], className='metric-cell'),
                html.Div([html.Div('MAX DRAWDOWN', className='mc-lbl'),
                          html.Div(f"{res['max_drawdown']:.1f}%", className='mc-val rose')], className='metric-cell'),
                html.Div([html.Div('SHARPE', className='mc-lbl'),
                          html.Div(f"{res['sharpe_ratio']:.2f}", className=f"mc-val {col(res['sharpe_ratio']-1)}")],
                         className='metric-cell'),
            ], className='metric-grid', style={'gridTemplateColumns': 'repeat(6,1fr)'}),
            html.Div([
                html.Span('Final Capital', className='cap-lbl'),
                html.Span(f"${res['final_capital']:,.2f}", className='cap-val'),
            ], className='cap-bar'),
        ])

        equity = data.get('equity_curve', {}).get('equity', [])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=equity, mode='lines', name='Equity',
            line=dict(color='#2dd4bf', width=2),
            fill='tozeroy', fillcolor='rgba(45,212,191,0.06)',
        ))
        fig.add_hline(y=cap, line_dash='dot', line_color='#57534e',
                      annotation_text='Start', annotation_font_color='#78716c')
        fig.update_layout(**PL, height=360, title='Equity Curve',
                          xaxis_title='Trade #', yaxis_title='Capital ($)')
        return results_html, fig
    except Exception as e:
        fig.update_layout(**PL, title=f'Error: {e}')
        return _api_error_html(e), fig


@app.callback(
    [Output('prediction-display', 'children'), Output('regime-chart', 'figure')],
    Input('predict-btn', 'n_clicks'),
)
def predict(n):
    fig = go.Figure()
    fig.update_layout(**PL)
    if n == 0:
        return dash.no_update, fig
    try:
        pr = requests.get(f'{API_URL}/predict', timeout=15)
        rr = requests.get(f'{API_URL}/regime', timeout=15)
        if pr.status_code != 200:
            err = pr.json().get('error', 'Error') if pr.content else 'Error'
            return html.Div(f'✗ {err}', className='chip-err'), fig

        pred = pr.json()
        rec = pred['recommendation'].replace('_', ' ').upper()
        rc = '#2dd4bf' if 'BUY' in rec else '#fb7185' if 'SELL' in rec else '#a8a29e'

        pred_html = html.Div([
            html.Div([
                html.Div([html.Div('WIN PROBABILITY', className='pc-lbl'),
                          html.Div(f"{pred['win_probability']:.1%}", className='pc-val',
                                   style={'color': '#38bdf8'})], className='pred-cell'),
                html.Div([html.Div('SIGNAL', className='pc-lbl'),
                          html.Div(rec, className='pc-val',
                                   style={'color': rc, 'fontSize': '1.1rem'})], className='pred-cell'),
                html.Div([html.Div('CONFIDENCE', className='pc-lbl'),
                          html.Div(f"{pred['confidence']:.1%}", className='pc-val',
                                   style={'color': '#fbbf24'})], className='pred-cell'),
            ], className='pred-grid'),
        ])

        if rr.status_code == 200:
            regime = rr.json()
            fig.add_trace(go.Bar(
                x=['Confidence'], y=[regime['confidence'] * 100],
                marker_color='#2dd4bf',
                text=[f"{regime['confidence']:.1%}"], textposition='outside',
                textfont=dict(color='#e7e5e4'),
            ))
            fig.update_layout(**PL, height=260,
                              title=f"Market Regime — {regime['regime'].replace('_',' ').title()}",
                              yaxis=dict(range=[0, 110], gridcolor='#3c3735'),
                              showlegend=False)

        return pred_html, fig
    except Exception as e:
        return _api_error_html(e), fig


@app.callback(
    Output('rl-table', 'data'),
    [Input('interval-component', 'n_intervals'),
     Input('refresh-rl-btn', 'n_clicks')]
)
def update_rl_table(n_intervals, n_clicks):
    
    db_path = 'rl_experience.db'
    if not os.path.exists(db_path):
        return []
        
    try:
        conn = sqlite3.connect(db_path)
        # 🚨 NEW: Added open_price and close_price to the dashboard query
        query = "SELECT ticket, symbol, action, confidence, open_price, close_price, reward, timestamp FROM experiences ORDER BY timestamp DESC LIMIT 100"
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return []
            
        # Format the data for the UI
        df['action'] = df['action'].map({1: 'BUY', -1: 'SELL', 0: 'HOLD'})
        df['confidence'] = df['confidence'].apply(lambda x: f"{x:.1%}" if pd.notnull(x) else "")
        
        # 🚨 NEW: Format the prices
        df['open_price'] = df['open_price'].apply(lambda x: f"{x:.5f}" if pd.notnull(x) else "---")
        df['close_price'] = df['close_price'].apply(lambda x: f"{x:.5f}" if pd.notnull(x) else "---")
        
        # Format the reward column, keeping PENDING strings intact
        df['reward'] = df['reward'].fillna('PENDING...')
        
        # We need to be careful here: if reward is 'PENDING...', we don't format it as a float
        def format_reward(val):
            if isinstance(val, str):
                return val
            return f"${val:.2f}"
            
        df['reward'] = df['reward'].apply(format_reward)
        
        return df.to_dict('records')
        
    except Exception as e:
        print(f"Dashboard DB Error: {e}")
        return []


if __name__ == '__main__':
    print("FXBot Dashboard → http://localhost:5001")
    app.run(debug=True, host='0.0.0.0', port=5001)