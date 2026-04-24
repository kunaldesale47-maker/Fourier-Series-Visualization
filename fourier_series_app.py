import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Fourier Series Visualization",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS - DARK PROFESSIONAL THEME
# ============================================
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #1a1f2e 50%, #0d1117 100%);
        color: #e6edf3;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid #30363d;
    }

    /* Headers */
    h1 {
        background: linear-gradient(90deg, #58a6ff, #a371f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #e6edf3 !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #238636, #2ea043);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(46, 160, 67, 0.4);
    }

    /* Secondary buttons */
    .keyboard-btn {
        background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        padding: 8px 12px !important;
        margin: 2px !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
        min-width: 60px;
    }

    .keyboard-btn:hover {
        transform: scale(1.05);
        box-shadow: 0 2px 8px rgba(31, 111, 235, 0.5);
    }

    .keyboard-btn-trig {
        background: linear-gradient(135deg, #8957e5, #a371f7) !important;
    }

    .keyboard-btn-inv {
        background: linear-gradient(135deg, #da3633, #f85149) !important;
    }

    .keyboard-btn-util {
        background: linear-gradient(135deg, #6e7681, #8b949e) !important;
    }

    .keyboard-btn-special {
        background: linear-gradient(135deg, #d29922, #e3b341) !important;
        color: #0d1117 !important;
    }

    /* Input fields */
    .stTextInput>div>div>input {
        background: #0d1117;
        color: #e6edf3;
        border: 1px solid #30363d;
        border-radius: 8px;
    }

    .stTextInput>div>div>input:focus {
        border-color: #58a6ff;
        box-shadow: 0 0 0 2px rgba(88, 166, 255, 0.2);
    }

    /* Slider */
    .stSlider {
        padding: 10px 0;
    }

    /* Cards */
    .css-1r6slb0 {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
    }

    /* Keyboard container */
    .keyboard-container {
        background: linear-gradient(135deg, #161b22, #0d1117);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 15px;
        margin-top: 10px;
    }

    .keyboard-row {
        display: flex;
        flex-wrap: wrap;
        gap: 4px;
        margin-bottom: 6px;
        justify-content: center;
    }

    /* Plotly chart container */
    .js-plotly-plot {
        border-radius: 12px;
    }

    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, rgba(31, 111, 235, 0.1), rgba(137, 87, 229, 0.1));
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }

    /* Tooltip */
    .stTooltipIcon {
        color: #58a6ff;
    }

    /* Radio buttons */
    .stRadio>div {
        background: #0d1117;
        border-radius: 8px;
        padding: 10px;
    }

    /* Selectbox */
    .stSelectbox>div>div {
        background: #0d1117;
        border-radius: 8px;
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #0d1117;
    }

    ::-webkit-scrollbar-thumb {
        background: #30363d;
        border-radius: 4px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #484f58;
    }

    /* Math display */
    .math-display {
        font-family: 'Courier New', monospace;
        background: #0d1117;
        padding: 10px;
        border-radius: 8px;
        border: 1px solid #30363d;
        color: #58a6ff;
    }

    /* Section divider */
    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, #30363d, transparent);
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# SESSION STATE INITIALIZATION
# ============================================
if 'equation_input' not in st.session_state:
    st.session_state.equation_input = "np.sin(x)"
if 'show_inv_trig' not in st.session_state:
    st.session_state.show_inv_trig = False
if 'clipboard' not in st.session_state:
    st.session_state.clipboard = ""

# ============================================
# SIDEBAR - CONTROLS & CONFIGURATION
# ============================================
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Series Type Selection
    st.markdown("### 📐 Series Type")
    series_type = st.radio(
        "Select Fourier Series Type:",
        ["Full Range", "Half Range Sine", "Half Range Cosine"],
        index=0,
        help="Choose the type of Fourier series expansion"
    )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Harmonics Slider
    st.markdown("### 🔢 Number of Harmonics (N)")
    n_harmonics = st.slider(
        "N",
        min_value=1,
        max_value=50,
        value=10,
        step=1,
        help="Number of harmonics to include in the series"
    )

    st.markdown(f"<div style='text-align:center; color:#58a6ff; font-size:24px; font-weight:bold;'>N = {n_harmonics}</div>", 
                unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Period Configuration
    st.markdown("### 📏 Period Settings")
    col1, col2 = st.columns(2)
    with col1:
        period_start = st.number_input("Start", value=-np.pi, format="%.2f")
    with col2:
        period_end = st.number_input("End", value=np.pi, format="%.2f")

    period = period_end - period_start
    L = period / 2

    st.markdown(f"<div style='text-align:center; color:#a371f7; font-size:14px;'>Period: {period:.4f}, L = {L:.4f}</div>", 
                unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Display Options
    st.markdown("### 👁️ Display Options")
    show_original = st.checkbox("Show Original Function", value=True)
    show_approximation = st.checkbox("Show Fourier Approximation", value=True)
    show_individual = st.checkbox("Show Individual Harmonics", value=False)
    show_error = st.checkbox("Show Error Curve", value=False)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Preset Functions
    st.markdown("### 🎯 Quick Presets")
    presets = {
        "Square Wave": "np.sign(np.sin(x))",
        "Sawtooth Wave": "x",
        "Triangle Wave": "np.abs(x)",
        "Pulse Wave": "np.where(np.abs(x) < np.pi/2, 1, 0)",
        "Parabola": "x**2",
        "Cubic": "x**3",
        "Exponential": "np.exp(x)",
        "Absolute Sine": "np.abs(np.sin(x))",
        "Cosine Squared": "np.cos(x)**2",
        "Step Function": "np.heaviside(x, 0.5)"
    }

    selected_preset = st.selectbox("Load Preset:", ["Custom"] + list(presets.keys()))
    if selected_preset != "Custom":
        st.session_state.equation_input = presets[selected_preset]
        st.rerun()

# ============================================
# MAIN CONTENT AREA
# ============================================
st.markdown("# 📊 Fourier Series Visualization")
st.markdown("<p style='color:#8b949e; margin-top:-10px;'>Interactive exploration of Fourier series convergence with professional dark theme</p>", 
            unsafe_allow_html=True)

# ============================================
# MATHEMATICAL KEYBOARD SECTION
# ============================================
st.markdown("### ⌨️ Mathematical Input Keyboard")

# Main input field
cols = st.columns([4, 1])
with cols[0]:
    equation = st.text_input(
        "Enter your function f(x):",
        value=st.session_state.equation_input,
        key="main_input",
        help="Enter a Python-compatible mathematical expression using 'x' as variable"
    )
    st.session_state.equation_input = equation

with cols[1]:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Update Graph", type="primary", use_container_width=True):
        st.rerun()

# Keyboard Container
st.markdown("<div class='keyboard-container'>", unsafe_allow_html=True)

# Row 1: Numbers and Basic Operators
st.markdown("<div style='text-align:center; margin-bottom:5px; color:#8b949e; font-size:12px;'>NUMBERS & OPERATORS</div>", unsafe_allow_html=True)
cols_num = st.columns(10)
num_ops = ['7', '8', '9', '/', '4', '5', '6', '*', '1', '2', '3', '-', '0', '.', '(', ')', 'x', '+', '**', 'np.pi']
for i, btn in enumerate(num_ops):
    with cols_num[i % 10]:
        if st.button(btn, key=f"num_{btn}", use_container_width=True):
            st.session_state.equation_input += btn
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# Row 2: Trigonometric Functions
st.markdown("<div style='text-align:center; margin-bottom:5px; color:#8b949e; font-size:12px;'>TRIGONOMETRY</div>", unsafe_allow_html=True)
cols_trig = st.columns(6)
trig_funcs = ['np.sin(', 'np.cos(', 'np.tan(', 'np.sinh(', 'np.cosh(', 'np.tanh(']
for i, btn in enumerate(trig_funcs):
    with cols_trig[i]:
        label = btn.replace('np.', '').replace('(', '')
        if st.button(f"📐 {label}", key=f"trig_{btn}", use_container_width=True):
            st.session_state.equation_input += btn
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# Row 3: Inverse Trigonometry (Toggle)
inv_toggle_col, *inv_cols = st.columns(4)
with inv_toggle_col:
    if st.button("🔀 Inverse Trig", key="toggle_inv", use_container_width=True):
        st.session_state.show_inv_trig = not st.session_state.show_inv_trig
        st.rerun()

if st.session_state.show_inv_trig:
    st.markdown("<div style='text-align:center; margin:5px 0; color:#f85149; font-size:12px;'>INVERSE TRIGONOMETRY (SHIFT MODE)</div>", unsafe_allow_html=True)
    cols_inv = st.columns(6)
    inv_funcs = ['np.arcsin(', 'np.arccos(', 'np.arctan(', 'np.arcsinh(', 'np.arccosh(', 'np.arctanh(']
    for i, btn in enumerate(inv_funcs):
        with cols_inv[i]:
            label = btn.replace('np.arc', 'a').replace('(', '')
            if st.button(f"🔻 {label}", key=f"inv_{btn}", use_container_width=True):
                st.session_state.equation_input += btn
                st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# Row 4: Special Functions & Constants
st.markdown("<div style='text-align:center; margin-bottom:5px; color:#8b949e; font-size:12px;'>SPECIAL FUNCTIONS & CONSTANTS</div>", unsafe_allow_html=True)
cols_special = st.columns(8)
special_btns = ['np.exp(', 'np.log(', 'np.log10(', 'np.sqrt(', 'np.abs(', 'np.sign(', 'np.heaviside(x, 0.5)', 'np.where(']
for i, btn in enumerate(special_btns):
    with cols_special[i]:
        label = btn.replace('np.', '').replace('(', '').replace('x, 0.5)', '')
        if st.button(f"✨ {label}", key=f"spec_{btn}", use_container_width=True):
            st.session_state.equation_input += btn
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# Row 5: Utility Buttons (Copy, Paste, Clear)
st.markdown("<div style='text-align:center; margin-bottom:5px; color:#8b949e; font-size:12px;'>CLIPBOARD & UTILITIES</div>", unsafe_allow_html=True)
cols_util = st.columns(6)

with cols_util[0]:
    if st.button("📋 Copy", key="copy_btn", use_container_width=True):
        st.session_state.clipboard = st.session_state.equation_input
        st.toast("✅ Equation copied to clipboard!")

with cols_util[1]:
    if st.button("📥 Paste", key="paste_btn", use_container_width=True):
        st.session_state.equation_input += st.session_state.clipboard
        st.rerun()

with cols_util[2]:
    if st.button("🗑️ Clear", key="clear_btn", use_container_width=True):
        st.session_state.equation_input = ""
        st.rerun()

with cols_util[3]:
    if st.button("↩️ Undo", key="undo_btn", use_container_width=True):
        st.session_state.equation_input = st.session_state.equation_input[:-1]
        st.rerun()

with cols_util[4]:
    if st.button("📊 Sample", key="sample_btn", use_container_width=True):
        st.session_state.equation_input = "np.sin(x) + 0.5*np.sin(3*x) + 0.25*np.sin(5*x)"
        st.rerun()

with cols_util[5]:
    if st.button("ℹ️ Help", key="help_btn", use_container_width=True):
        st.info("""
        **How to use:**
        - Enter any Python math expression with 'x' as variable
        - Use `np.` prefix for NumPy functions
        - Click keyboard buttons to append functions
        - Use Copy/Paste for complex equations
        - Adjust N (harmonics) to see convergence
        """)

st.markdown("</div>", unsafe_allow_html=True)

# Display current equation
st.markdown(f"""
<div class='math-display'>
    <strong>Current Function:</strong> f(x) = {st.session_state.equation_input}
</div>
""", unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ============================================
# FOURIER SERIES COMPUTATION ENGINE
# ============================================

def safe_eval(expr, x_val):
    """Safely evaluate mathematical expression."""
    try:
        x = x_val
        result = eval(expr, {"np": np, "math": math, "x": x, "pi": np.pi, "e": np.e})
        return float(result)
    except Exception as e:
        return np.nan

def compute_fourier_coefficients(expr, series_type, n, L, period_start, period_end):
    """Compute Fourier coefficients for the given function."""
    N = 1000
    x = np.linspace(period_start, period_end, N)
    y = np.array([safe_eval(expr, xi) for xi in x])

    # Remove NaN values
    valid = ~np.isnan(y)
    x_valid = x[valid]
    y_valid = y[valid]

    if len(y_valid) == 0:
        return None, None, None

    dx = (period_end - period_start) / len(x_valid)

    if series_type == "Full Range":
        # a0
        a0 = (1 / L) * np.trapezoid(y_valid, x_valid)

        an = []
        bn = []
        for k in range(1, n + 1):
            an_k = (1 / L) * np.trapezoid(y_valid * np.cos(k * np.pi * x_valid / L), x_valid)
            bn_k = (1 / L) * np.trapezoid(y_valid * np.sin(k * np.pi * x_valid / L), x_valid)
            an.append(an_k)
            bn.append(bn_k)

        return a0, an, bn

    elif series_type == "Half Range Sine":
        # Only bn coefficients (odd extension)
        bn = []
        for k in range(1, n + 1):
            bn_k = (2 / L) * np.trapezoid(y_valid * np.sin(k * np.pi * x_valid / L), x_valid)
            bn.append(bn_k)

        return 0, None, bn

    elif series_type == "Half Range Cosine":
        # Only an coefficients (even extension)
        a0 = (2 / L) * np.trapezoid(y_valid, x_valid)

        an = []
        for k in range(1, n + 1):
            an_k = (2 / L) * np.trapezoid(y_valid * np.cos(k * np.pi * x_valid / L), x_valid)
            an.append(an_k)

        return a0, an, None

    return None, None, None

def compute_fourier_series(x, a0, an, bn, series_type, n, L):
    """Compute the Fourier series approximation."""
    if series_type == "Full Range":
        result = a0 / 2
        for k in range(1, min(n + 1, len(an) + 1)):
            result += an[k-1] * np.cos(k * np.pi * x / L)
            result += bn[k-1] * np.sin(k * np.pi * x / L)
        return result

    elif series_type == "Half Range Sine":
        result = np.zeros_like(x)
        for k in range(1, min(n + 1, len(bn) + 1)):
            result += bn[k-1] * np.sin(k * np.pi * x / L)
        return result

    elif series_type == "Half Range Cosine":
        result = a0 / 2
        for k in range(1, min(n + 1, len(an) + 1)):
            result += an[k-1] * np.cos(k * np.pi * x / L)
        return result

    return np.zeros_like(x)

def get_individual_harmonics(x, a0, an, bn, series_type, n, L):
    """Get individual harmonic components for visualization."""
    harmonics = []

    if series_type == "Full Range":
        for k in range(1, min(n + 1, len(an) + 1)):
            harmonic = an[k-1] * np.cos(k * np.pi * x / L) + bn[k-1] * np.sin(k * np.pi * x / L)
            harmonics.append((f"Harmonic {k}", harmonic, k))

    elif series_type == "Half Range Sine":
        for k in range(1, min(n + 1, len(bn) + 1)):
            harmonic = bn[k-1] * np.sin(k * np.pi * x / L)
            harmonics.append((f"Sine Harmonic {k}", harmonic, k))

    elif series_type == "Half Range Cosine":
        for k in range(1, min(n + 1, len(an) + 1)):
            harmonic = an[k-1] * np.cos(k * np.pi * x / L)
            harmonics.append((f"Cosine Harmonic {k}", harmonic, k))

    return harmonics

# ============================================
# COMPUTATION & VISUALIZATION
# ============================================

# Generate x values for plotting
x_plot = np.linspace(period_start, period_end, 2000)
x_extended = np.linspace(period_start - period, period_end + period, 2000)

# Compute original function
y_original = np.array([safe_eval(equation, xi) for xi in x_plot])
y_extended = np.array([safe_eval(equation, xi) for xi in x_extended])

# Compute Fourier coefficients
coeffs = compute_fourier_coefficients(equation, series_type, n_harmonics, L, period_start, period_end)

if coeffs[0] is not None:
    a0, an, bn = coeffs

    # Compute Fourier approximation
    y_fourier = compute_fourier_series(x_plot, a0, an, bn, series_type, n_harmonics, L)
    y_fourier_extended = compute_fourier_series(x_extended, a0, an, bn, series_type, n_harmonics, L)

    # Create Plotly figure
    fig = go.Figure()

    # Color palette
    colors = {
        'original': '#ff7b72',
        'fourier': '#58a6ff',
        'harmonics': ['#a371f7', '#3fb950', '#d29922', '#f778ba', '#79c0ff', '#56d364'],
        'error': '#f85149',
        'grid': '#30363d',
        'text': '#e6edf3'
    }

    # Plot original function
    if show_original:
        fig.add_trace(go.Scatter(
            x=x_plot,
            y=y_original,
            mode='lines',
            name='Original f(x)',
            line=dict(color=colors['original'], width=2.5, dash='dot'),
            opacity=0.9,
            hovertemplate='x: %{x:.4f}<br>f(x): %{y:.4f}<extra>Original</extra>'
        ))

    # Plot Fourier approximation
    if show_approximation:
        fig.add_trace(go.Scatter(
            x=x_extended,
            y=y_fourier_extended,
            mode='lines',
            name=f'Fourier Series (N={n_harmonics})',
            line=dict(color=colors['fourier'], width=2.5),
            opacity=0.95,
            hovertemplate='x: %{x:.4f}<br>Fourier(x): %{y:.4f}<extra>Fourier Approx</extra>'
        ))

    # Plot individual harmonics
    if show_individual:
        harmonics = get_individual_harmonics(x_plot, a0, an, bn, series_type, min(n_harmonics, 6), L)
        for i, (name, harmonic, k) in enumerate(harmonics):
            color = colors['harmonics'][i % len(colors['harmonics'])]
            fig.add_trace(go.Scatter(
                x=x_plot,
                y=harmonic,
                mode='lines',
                name=name,
                line=dict(color=color, width=1.5),
                opacity=0.7,
                visible='legendonly',
                hovertemplate='x: %{x:.4f}<br>' + name + ': %{y:.4f}<extra>' + name + '</extra>'
            ))

    # Plot error curve
    if show_error:
        # Interpolate original to extended domain for error calculation
        y_orig_interp = np.interp(x_extended, x_plot, y_original)
        error = np.abs(y_fourier_extended - y_orig_interp)
        fig.add_trace(go.Scatter(
            x=x_extended,
            y=error,
            mode='lines',
            name='Absolute Error',
            line=dict(color=colors['error'], width=1.5, dash='dash'),
            opacity=0.7,
            yaxis='y2',
            hovertemplate='x: %{x:.4f}<br>Error: %{y:.6f}<extra>Error</extra>'
        ))

    # Layout configuration
    layout_dict = dict(
        title=dict(
            text=f"<b>Fourier Series Visualization</b><br><sup>{series_type} | N = {n_harmonics} harmonics | Period = [{period_start:.2f}, {period_end:.2f}]</sup>",
            font=dict(size=20, color=colors['text']),
            x=0.5
        ),
        xaxis=dict(
            title="x",
            titlefont=dict(color=colors['text'], size=14),
            tickfont=dict(color=colors['text']),
            gridcolor=colors['grid'],
            zerolinecolor=colors['grid'],
            showgrid=True,
            zeroline=True
        ),
        yaxis=dict(
            title="f(x)",
            titlefont=dict(color=colors['text'], size=14),
            tickfont=dict(color=colors['text']),
            gridcolor=colors['grid'],
            zerolinecolor=colors['grid'],
            showgrid=True,
            zeroline=True,
            side='left'
        ),
        legend=dict(
            bgcolor='rgba(13, 17, 23, 0.8)',
            bordercolor=colors['grid'],
            borderwidth=1,
            font=dict(color=colors['text']),
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        ),
        plot_bgcolor='#0d1117',
        paper_bgcolor='#0d1117',
        font=dict(color=colors['text']),
        hovermode='x unified',
        dragmode='pan',
        margin=dict(l=60, r=40, t=100, b=60),
    )

    if show_error:
        layout_dict['yaxis2'] = dict(
            title="Error",
            titlefont=dict(color=colors['error'], size=12),
            tickfont=dict(color=colors['error']),
            overlaying='y',
            side='right',
            showgrid=False
        )

    fig.update_layout(**layout_dict)

    # Add configuration for interactivity
    fig.update_layout(
        modebar=dict(
            bgcolor='rgba(13, 17, 23, 0.8)',
            color=colors['text'],
            activecolor='#58a6ff'
        )
    )

    # Display the plot
    st.plotly_chart(fig, use_container_width=True, config={
        'scrollZoom': True,
        'displayModeBar': True,
        'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
        'toImageButtonOptions': {'format': 'png', 'filename': 'fourier_series', 'height': 800, 'width': 1200, 'scale': 2}
    })

    # ============================================
    # COEFFICIENTS DISPLAY
    # ============================================
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 📋 Fourier Coefficients")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<div class='info-box'>", unsafe_allow_html=True)
        st.markdown(f"**a₀/2 (DC Component)**")
        st.markdown(f"<span style='font-size:24px; color:#58a6ff;'>{a0/2:.6f}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        if an is not None:
            st.markdown("<div class='info-box'>", unsafe_allow_html=True)
            st.markdown(f"**aₙ Coefficients** (First 5)")
            for i, a in enumerate(an[:5]):
                st.markdown(f"a<sub>{i+1}</sub> = {a:.6f}", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No aₙ coefficients for Half Range Sine series")

    with col3:
        if bn is not None:
            st.markdown("<div class='info-box'>", unsafe_allow_html=True)
            st.markdown(f"**bₙ Coefficients** (First 5)")
            for i, b in enumerate(bn[:5]):
                st.markdown(f"b<sub>{i+1}</sub> = {b:.6f}", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No bₙ coefficients for Half Range Cosine series")

    # ============================================
    # CONVERGENCE ANALYSIS
    # ============================================
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 📈 Convergence Analysis")

    # Compute error for different N values
    N_values = [1, 2, 3, 5, 10, 15, 20, 30, 50]
    errors = []

    for N_test in N_values:
        coeffs_test = compute_fourier_coefficients(equation, series_type, N_test, L, period_start, period_end)
        if coeffs_test[0] is not None:
            a0_t, an_t, bn_t = coeffs_test
            y_fourier_t = compute_fourier_series(x_plot, a0_t, an_t, bn_t, series_type, N_test, L)
            valid_mask = ~np.isnan(y_original) & ~np.isnan(y_fourier_t)
            if np.sum(valid_mask) > 0:
                mse = np.mean((y_original[valid_mask] - y_fourier_t[valid_mask])**2)
                errors.append(mse)
            else:
                errors.append(np.nan)
        else:
            errors.append(np.nan)

    # Plot convergence
    fig_conv = go.Figure()
    fig_conv.add_trace(go.Scatter(
        x=N_values,
        y=errors,
        mode='lines+markers',
        name='MSE vs N',
        line=dict(color='#58a6ff', width=2),
        marker=dict(size=8, color='#a371f7'),
        hovertemplate='N: %{x}<br>MSE: %{y:.8f}<extra></extra>'
    ))

    fig_conv.update_layout(
        title=dict(
            text="<b>Mean Squared Error vs Number of Harmonics</b>",
            font=dict(size=16, color=colors['text'])
        ),
        xaxis=dict(title="N (Harmonics)", titlefont=dict(color=colors['text']), tickfont=dict(color=colors['text']), gridcolor=colors['grid'], type='log'),
        yaxis=dict(title="MSE", titlefont=dict(color=colors['text']), tickfont=dict(color=colors['text']), gridcolor=colors['grid'], type='log'),
        plot_bgcolor='#0d1117',
        paper_bgcolor='#0d1117',
        font=dict(color=colors['text']),
        hovermode='x unified'
    )

    st.plotly_chart(fig_conv, use_container_width=True)

else:
    st.error("❌ Error computing Fourier coefficients. Please check your function syntax.")
    st.info("💡 Try using standard NumPy functions like `np.sin(x)`, `np.cos(x)`, `np.exp(x)`, etc.")

# ============================================
# FOOTER
# ============================================
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; color:#6e7681; font-size:12px; padding:20px;'>
    <p>🔬 <b>Fourier Series Visualization</b> | Built with Streamlit & Plotly</p>
    <p>Professional Dark Theme | Interactive | Deploy-Ready</p>
</div>
""", unsafe_allow_html=True)
