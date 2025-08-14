# app.py
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# MUST be first Streamlit command
import streamlit as st

st.set_page_config(page_title="Rabies SEIR+V (Human–Dog): R₀, Rₑ & Vaccination", layout="wide")

# Centered header with local logo + green department name
# Logo (left) + Department name (right) at the top
logo_col, text_col = st.columns([1, 13])  # adjust ratios as needed
with logo_col:
    st.image("ualberta_logo.png", width=70)  # Ensure file is next to main.py
with text_col:
    st.markdown(
         "<h3 style='color: green; margin: 0; font-size: 24px;'>"
        "Department of Mathematical and Statistical<br> Sciences, University of Alberta, Canada"
        "</h3>",
        unsafe_allow_html=True)

st.markdown(
    "<h2 style='font-size: 22px; margin-top: 0;'>"
    "Transmission Dynamics of Rabies in Sierra Leone with Vaccination Coverage (Dog to Human)"
    "</h2>",
    unsafe_allow_html=True
)
st.caption("Interactive inputs, R₀/Rₑ, time-series plots, ML helper, scaling to national totals, and CSV export.")

# -------------------------------
# Sidebar: Parameters & initial conditions
# -------------------------------
st.sidebar.header("Core Parameters")
# Transmission scaling
freq_dep = st.sidebar.checkbox("Use frequency-dependent transmission (recommended)", value=True)

# Birth/death (treat as per-capita rates/day if using freq_dep)
lam_h = st.sidebar.number_input("Human birth rate (λh)", value=3.10, step=0.01)
lam_d = st.sidebar.number_input("Dog birth rate (λd)", value=8.5, step=0.1)
mu_h  = st.sidebar.number_input("Human natural death rate (μh)", value=1.05, step=0.01)
mu_d  = st.sidebar.number_input("Dog natural death rate (μd)", value=0.083, step=0.001)

# Transmission & progression
beta_h = st.sidebar.number_input("Dog→Human transmission rate (βh)", value=2e-4, format="%.7f")
beta_d = st.sidebar.number_input("Dog→Dog transmission rate (βd)", value=5.3e-5, format="%.7f")
sigma_h = st.sidebar.number_input("Human exposed→infectious rate (σh)", value=0.05, step=0.01)
sigma_d = st.sidebar.number_input("Dog exposed→infectious rate (σd)", value=0.05, step=0.01)

# Disease mortality / removal
dh = st.sidebar.number_input("Human rabies death rate (dh)", value=1.2, step=0.1)
dd = st.sidebar.number_input("Dog rabies death rate (δd)", value=0.47, step=0.01)

# Vaccination & prophylaxis
nu_h = st.sidebar.number_input("Human PrEP rate (νh)", value=0.6, step=0.05, min_value=0.0, max_value=5.0)
nu_d = st.sidebar.number_input("Dog vaccination rate (νd)", value=0.14, step=0.01, min_value=0.0, max_value=5.0)
tau_h = st.sidebar.number_input("Human PEP proportion (τh)", value=0.063, step=0.001, min_value=0.0, max_value=1.0)
phi_h = st.sidebar.number_input("PrEP→Recovery (ϕh)", value=1.72, step=0.01)
psi_h = st.sidebar.number_input("PEP→Recovery (ψh)", value=0.095, step=0.001, min_value=0.0, max_value=5.0)

st.sidebar.header("Simulation Controls")
T  = st.sidebar.number_input("Days to simulate", value=365, min_value=30, max_value=5000, step=5)
dt = st.sidebar.number_input("Step (days)", value=0.25, min_value=0.01, max_value=5.0, step=0.01)

st.sidebar.header("Initial Conditions (defaults)")
Sh0 = st.sidebar.number_input("Sh(0)", value=9000.0, step=100.0)
Vh0 = st.sidebar.number_input("Vh(0)", value=0.0, step=100.0)
Eh0 = st.sidebar.number_input("Eh(0)", value=10.0, step=1.0)
Ph0 = st.sidebar.number_input("Ph(0)", value=0.0, step=1.0)
Ih0 = st.sidebar.number_input("Ih(0)", value=2.0, step=1.0)
Rh0 = st.sidebar.number_input("Rh(0)", value=0.0, step=100.0)

Sd0 = st.sidebar.number_input("Sd(0)", value=5e5, step=1000.0, format="%.0f")
Vd0 = st.sidebar.number_input("Vd(0)", value=0.0, step=1000.0, format="%.0f")
Ed0 = st.sidebar.number_input("Ed(0)", value=100.0, step=10.0)
Id0 = st.sidebar.number_input("Id(0)", value=50.0, step=1.0)

# --- Scale to national totals expander ---
with st.sidebar.expander("Scale to national totals (optional)"):
    total_h = st.number_input("Total humans (Nh)", 8_700_000.0, step=10_000.0, format="%.0f")
    total_d = st.number_input("Total dogs (Nd)", 1_000_000.0, step=10_000.0, format="%.0f")
    # Simple allocation knobs
    ih_frac = st.slider("Initial human infectious fraction", 0.0, 0.001, 0.00002, 0.00001)
    id_frac = st.slider("Initial dog infectious fraction",   0.0, 0.01,  0.00010, 0.00010)
    vh0_cov = st.slider("Initial human vaccination coverage (Vh0/Nh)", 0.0, 0.9, 0.00, 0.01)
    vd0_cov = st.slider("Initial dog vaccination coverage (Vd0/Nd)",   0.0, 0.9, 0.00, 0.01)
    if st.button("Apply totals"):
        # Minimal, consistent allocation (E,P,R set to 0 for simplicity)
        Ih0_ = total_h * ih_frac
        Id0_ = total_d * id_frac
        Vh0_ = total_h * vh0_cov
        Vd0_ = total_d * vd0_cov
        Eh0_, Ph0_, Rh0_ = 0.0, 0.0, 0.0
        Sh0_ = max(0.0, total_h - (Ih0_ + Vh0_ + Eh0_ + Ph0_ + Rh0_))
        Sd0_ = max(0.0, total_d - (Id0_ + Vd0_ + 0.0))
        st.session_state.ic_override = dict(
            Sh0=Sh0_, Vh0=Vh0_, Eh0=Eh0_, Ph0=Ph0_, Ih0=Ih0_, Rh0=Rh0_,
            Sd0=Sd0_, Vd0=Vd0_, Ed0=0.0, Id0=Id0_
        )
        st.success("Initial conditions set from national totals.")

# Use overrides if provided
if "ic_override" in st.session_state:
    Sh0 = st.session_state.ic_override["Sh0"]
    Vh0 = st.session_state.ic_override["Vh0"]
    Eh0 = st.session_state.ic_override["Eh0"]
    Ph0 = st.session_state.ic_override["Ph0"]
    Ih0 = st.session_state.ic_override["Ih0"]
    Rh0 = st.session_state.ic_override["Rh0"]
    Sd0 = st.session_state.ic_override["Sd0"]
    Vd0 = st.session_state.ic_override["Vd0"]
    Ed0 = st.session_state.ic_override["Ed0"]
    Id0 = st.session_state.ic_override["Id0"]

# -------------------------------
# Model helpers
# -------------------------------
def S_h_star(lam_h, nu_h, mu_h):
    return lam_h / (nu_h + mu_h) if (nu_h + mu_h) > 0 else 0.0

def S_d_star(lam_d, nu_d, mu_d):
    return lam_d / (nu_d + mu_d) if (nu_d + mu_d) > 0 else 0.0

def Rd(beta_d, S_d_eq, sigma_d, mu_d, dd):
    denom = (sigma_d + mu_d) * (dd + mu_d)
    return beta_d * S_d_eq * sigma_d / denom if denom > 0 else 0.0

def Rh(beta_h, S_h_eq, sigma_h, tau_h, psi_h, mu_h, dh):
    # Rh = [βh * S*h * (σh + τh * ψh/(ψh+μh))] / [(σh + τh + μh)(dh + μh)]
    top = (sigma_h + tau_h * (psi_h / (psi_h + mu_h))) if (psi_h + mu_h) > 0 else 0.0
    denom = (sigma_h + tau_h + mu_h) * (dh + mu_h)
    return (beta_h * S_h_eq * top / denom) if denom > 0 else 0.0

def R0_total(Rd_val, Rh_val):
    return Rd_val + Rh_val

def Re_effective(Rd_val, Rh_val, vd, vh, tau_h, psi_h):
    # Re = Rd*(1 - vd) + Rh*(1 - vh)*(1 - τh*ψh)
    return Rd_val * (1.0 - vd) + Rh_val * (1.0 - vh) * (1.0 - tau_h * psi_h)

def simulate(T, dt, params, init, freq_dep=True):
    steps = int(T/dt) + 1
    t = np.linspace(0, steps*dt, steps)
    Sh, Vh, Eh, Ph, Ih, Rh, Sd, Vd, Ed, Id = init
    out = np.zeros((steps, 10))
    for i in range(steps):
        out[i] = [Sh, Vh, Eh, Ph, Ih, Rh, Sd, Vd, Ed, Id]
        (lam_h, lam_d, beta_h, beta_d, nu_h, nu_d, tau_h, phi_h, psi_h, sigma_h, sigma_d, dh, dd, mu_h, mu_d) = params

        # Totals
        Nh = Sh + Vh + Eh + Ph + Ih + Rh
        Nd = Sd + Vd + Ed + Id
        Nd_safe = max(Nd, 1e-12)

        if freq_dep:
            # Frequency-dependent
            lambda_h = beta_h * Id / Nd_safe  # dog→human
            lambda_d = beta_d * Id / Nd_safe  # dog→dog
        else:
            # Density-dependent (original form)
            lambda_h = beta_h * Id
            lambda_d = beta_d * Id

        # Births: if using per-capita rates, multiply by population sizes (consistent with freq_dep)
        births_h = lam_h * Nh if freq_dep else lam_h
        births_d = lam_d * Nd if freq_dep else lam_d

        # ODEs
        dSh = births_h - lambda_h*Sh - nu_h*Sh - mu_h*Sh
        dVh = nu_h*Sh - phi_h*Vh - mu_h*Vh
        dEh = lambda_h*Sh - (sigma_h + mu_h)*Eh - tau_h*Eh
        dPh = tau_h*Eh - psi_h*Ph - mu_h*Ph
        dIh = (1 - tau_h)*sigma_h*Eh - (dh + mu_h)*Ih
        dRh = phi_h*Vh + psi_h*Ph - mu_h*Rh

        dSd = births_d - lambda_d*Sd - nu_d*Sd - mu_d*Sd
        dVd = nu_d*Sd - mu_d*Vd
        dEd = lambda_d*Sd - (sigma_d + mu_d)*Ed
        dId = sigma_d*Ed - (dd + mu_d)*Id

        # Euler step
        Sh += dt*dSh; Vh += dt*dVh; Eh += dt*dEh; Ph += dt*dPh
        Ih += dt*dIh; Rh += dt*dRh; Sd += dt*dSd; Vd += dt*dVd
        Ed += dt*dEd; Id += dt*dId

        # Floors at zero
        Sh = max(0.0, Sh); Vh = max(0.0, Vh); Eh = max(0.0, Eh)
        Ph = max(0.0, Ph); Ih = max(0.0, Ih); Rh = max(0.0, Rh)
        Sd = max(0.0, Sd); Vd = max(0.0, Vd); Ed = max(0.0, Ed); Id = max(0.0, Id)
    return t, out

# -------------------------------
# R0 / Re UI
# -------------------------------
S_h_eq = S_h_star(lam_h, nu_h, mu_h)
S_d_eq = S_d_star(lam_d, nu_d, mu_d)
Rd_val = Rd(beta_d, S_d_eq, sigma_d, mu_d, dd)
Rh_val = Rh(beta_h, S_h_eq, sigma_h, tau_h, psi_h, mu_h, dh)
R0_val = R0_total(Rd_val, Rh_val)

st.markdown(
    "<h3 style='font-size: 18px; margin-top: 0;'>Basic Reproduction Number (Ro)</h3>",
    unsafe_allow_html=True
)
c1, c2, c3 = st.columns(3)
c1.metric("R₀ (basic)", f"{R0_val:.3f}")
c2.metric("Rᵈ (dog)", f"{Rd_val:.3f}")
c3.metric("Rʰ (human)", f"{Rh_val:.3f}")

st.markdown(
    "<h3 style='font-size: 18px; margin-top: 0;'>Effective Reproduction Number (Rₑ)</h3>",
    unsafe_allow_html=True
)
vh_cov = st.slider("Human vaccination coverage (vh)", 0.0, 1.0, 0.60, 0.01)
vd_cov = st.slider("Dog vaccination coverage (vd)", 0.0, 1.0, 0.14, 0.01)
Re_val = Re_effective(Rd_val, Rh_val, vd_cov, vh_cov, tau_h, psi_h)
st.metric("Rₑ (effective)", f"{Re_val:.3f}")
st.divider()

# -------------------------------
# Intervention feedback (Baseline / Previous) + sticky top-right panel
# -------------------------------
current = {
    "vd_cov": vd_cov, "vh_cov": vh_cov,
    "tau_h": tau_h, "psi_h": psi_h,
    "nu_d": nu_d, "nu_h": nu_h,
    "beta_d": beta_d, "beta_h": beta_h,
    "dd": dd, "lam_d": lam_d, "lam_h": lam_h
}

if "intervention_baseline" not in st.session_state:
    st.session_state.intervention_baseline = current.copy()
if "intervention_previous" not in st.session_state:
    st.session_state.intervention_previous = current.copy()

colA, colB = st.columns([1,1])
with colA:
    if st.button("Set current values as new baseline"):
        st.session_state.intervention_baseline = current.copy()
        st.success("Baseline updated.")
with colB:
    compare_mode = st.radio("Compare against:", ["Baseline", "Previous"], horizontal=True)

ref = st.session_state.intervention_baseline if compare_mode == "Baseline" else st.session_state.intervention_previous

def fmt_pct(x): return f"{100*x:.1f}%"
def fmt_sci(x): return f"{x:.3e}"
def fmt_def(x): return f"{x:.3f}"
def arrow(v): return "⬆️" if v > 0 else ("⬇️" if v < 0 else "⏸️")

effects = {
    "vd_cov": ("Higher dog vaccination coverage reduces Rᵈ and pushes Rₑ down.",
               "Lower dog vaccination coverage increases Rᵈ and pushes Rₑ up.", fmt_pct),
    "vh_cov": ("Higher human coverage reduces human spillover (Rʰ) and hospital burden.",
               "Lower human coverage increases spillover risk.", fmt_pct),
    "tau_h": ("More PEP uptake lowers effective infections in humans.",
              "Less PEP uptake raises spillover risk.", fmt_def),
    "psi_h": ("Faster PEP→recovery shortens infectious window; lowers spillover.",
              "Slower PEP→recovery increases risk.", fmt_def),
    "nu_d": ("Higher dog vaccination rate lifts coverage faster; lowers Rᵈ and Rₑ.",
             "Lower dog vaccination rate slows coverage gains.", fmt_def),
    "nu_h": ("Higher human PrEP rate protects high-risk groups.",
             "Lower human PrEP rate leaves high-risk groups exposed.", fmt_def),
    "beta_d": ("Higher dog→dog transmission raises Rᵈ and Rₑ.",
               "Lower dog→dog transmission lowers Rᵈ and Rₑ.", fmt_sci),
    "beta_h": ("Higher dog→human transmission raises human spillover (Rʰ).",
               "Lower dog→human transmission reduces spillover.", fmt_sci),
    "dd": ("Faster removal of infectious dogs shortens infectious period → lowers Rᵈ.",
           "Slower removal lengthens infectious period → raises Rᵈ.", fmt_def),
    "lam_d": ("More dog births expand Nd → higher force of infection if unvaccinated.",
              "Fewer dog births shrink Nd → lower force of infection.", fmt_def),
    "lam_h": ("Higher human births grow Nh (minor effect on spillover if β’s constant).",
              "Lower human births shrink Nh (minor effect on spillover).", fmt_def),
}

messages = []
for k, (why_up, why_down, formatter) in effects.items():
    cur = current[k]; prev = ref[k]
    delta = cur - prev
    if abs(delta) > 0:
        sym = arrow(delta)
        direction = "increased" if delta > 0 else "decreased"
        messages.append(
            f"- {sym} **{k} {direction}** ({formatter(prev)} → {formatter(cur)}): "
            f"{why_up if delta > 0 else why_down}"
        )

# Sticky top-right panel
st.markdown("""
<style>
.fixed-top-right {
  position: fixed;
  top: 12px;
  right: 12px;
  width: min(420px, 32vw);
  z-index: 9999;
  background: #ffffff;
  color: inherit;
  border: 1px solid rgba(0,0,0,.08);
  border-radius: 10px;
  padding: 10px 12px;
  box-shadow: 0 6px 20px rgba(0,0,0,.12);
  font-size: 0.92rem;
}
.fixed-top-right h4 { margin: 0 0 6px 0; font-size: 1rem; }
.fixed-top-right .status-ok   { color: #2e7d32; }
.fixed-top-right .status-warn { color: #b26a00; }
.fixed-top-right .status-bad  { color: #c62828; }
</style>
""", unsafe_allow_html=True)

status_class = "status-ok" if Re_val < 1 else ("status-warn" if abs(Re_val-1) < 0.02 else "status-bad")
msg_html = "<br>".join(messages) if messages else "No parameter changes relative to the selected reference."

panel_html = f"""
<div class="fixed-top-right">
  <h4>Intervention feedback</h4>
  <div><strong>Rₑ = <span class="{status_class}">{Re_val:.3f}</span></strong></div>
  <div style="margin-top:6px">{msg_html}</div>
</div>
"""
st.markdown(panel_html, unsafe_allow_html=True)

# Update "previous" snapshot so next UI interaction compares correctly
st.session_state.intervention_previous = current.copy()

# -------------------------------
# Optional ML helper
# -------------------------------
st.markdown(
    "<h2 style='font-size: 18px; margin-top: 0;'>"
    "Upload Update file here(Optional)"
    "</h2>",
    unsafe_allow_html=True)
model_file = st.file_uploader("Upload a vd_predictor.pkl (sklearn regressor)", type=["pkl"])
model = None
if model_file is not None:
    try:
        model = pickle.loads(model_file.read())
        st.success("Model loaded.")
    except Exception as e:
        st.warning(f"Failed to load model: {e}")

train_now = st.checkbox("Train a small toy model now (needs scikit-learn)")
if train_now and model is None:
    try:
        from sklearn.ensemble import RandomForestRegressor
        rng = np.random.default_rng(42)
        N = 1500
        lam_h_s = rng.uniform(2.0, 4.0, N); lam_d_s = rng.uniform(5.0, 12.0, N)
        mu_h_s  = rng.uniform(0.8, 1.3, N); mu_d_s  = rng.uniform(0.05, 0.12, N)
        beta_h_s = rng.uniform(1e-4, 4e-4, N); beta_d_s = rng.uniform(2e-5, 9e-5, N)
        sigma_h_s = rng.uniform(0.03, 0.08, N); sigma_d_s = rng.uniform(0.03, 0.08, N)
        dh_s = rng.uniform(0.8, 1.6, N); dd_s = rng.uniform(0.35, 0.6, N)
        nu_h_s = rng.uniform(0.2, 1.0, N); nu_d_s = rng.uniform(0.05, 0.5, N)
        tau_h_s = rng.uniform(0.0, 0.2, N); psi_h_s = rng.uniform(0.05, 0.3, N)
        X_list, y_list = [], []
        target = 0.99; vh_assume = 0.60
        for i in range(N):
            Sh_eq = S_h_star(lam_h_s[i], nu_h_s[i], mu_h_s[i])
            Sd_eq = S_d_star(lam_d_s[i], nu_d_s[i], mu_d_s[i])
            Rd_v = Rd(beta_d_s[i], Sd_eq, sigma_d_s[i], mu_d_s[i], dd_s[i])
            Rh_v = Rh(beta_h_s[i], Sh_eq, sigma_h_s[i], tau_h_s[i], psi_h_s[i], mu_h_s[i], dh_s[i])
            num = target - Rh_v * (1.0 - vh_assume) * (1.0 - tau_h_s[i] * psi_h_s[i])
            vd_req = 1.0 - (num / Rd_v) if Rd_v > 1e-12 else 0.0
            vd_req = float(np.clip(vd_req, 0.0, 1.0))
            X_list.append([beta_d_s[i], lam_d_s[i], nu_d_s[i], mu_d_s[i], sigma_d_s[i], dd_s[i],
                           beta_h_s[i], lam_h_s[i], nu_h_s[i], mu_h_s[i], sigma_h_s[i], tau_h_s[i], psi_h_s[i]])
            y_list.append(vd_req)
        X = np.array(X_list); y = np.array(y_list)
        model = RandomForestRegressor(n_estimators=150, random_state=0).fit(X, y)
        st.success("Toy model trained.")
    except Exception as e:
        st.info(f"Could not train model (scikit-learn missing?): {e}")

if model is not None:
    X_cur = np.array([[beta_d, lam_d, nu_d, mu_d, sigma_d, dd,
                       beta_h, lam_h, nu_h, mu_h, sigma_h, tau_h, psi_h]])
    vd_pred = float(model.predict(X_cur)[0])
    vd_pred = max(0.0, min(1.0, vd_pred))
    st.write(f"**ML-predicted vd to reach Rₑ≈0.99:** `{vd_pred:.3f}`")

# Analytic recommendation (given current vh slider)
target = 0.99
num = target - Rh_val * (1.0 - vh_cov) * (1.0 - tau_h * psi_h)
vd_required_analytic = 1.0 - (num / Rd_val) if Rd_val > 1e-12 else 0.0
vd_required_analytic = float(np.clip(vd_required_analytic, 0.0, 1.0))
st.write(f"**Analytic vd to reach Rₑ≤{target}:** `{vd_required_analytic:.3f}`")
st.progress(min(1.0, vd_required_analytic))
st.caption("`vd` is coverage (0–1), not a rate. Mapping rate ↔ coverage needs campaign duration & uptake assumptions.")

st.divider()

# -------------------------------
# Simulation & interactive plots (Plotly)
# -------------------------------
import time
import plotly.graph_objects as go
import numpy as np

st.subheader("Simulate the Modified SEIR Model")
params = (lam_h, lam_d, beta_h, beta_d, nu_h, nu_d, tau_h, phi_h, psi_h, sigma_h, sigma_d, dh, dd, mu_h, mu_d)
init   = (Sh0, Vh0, Eh0, Ph0, Ih0, Rh0, Sd0, Vd0, Ed0, Id0)

t, Y = simulate(T, dt, params, init, freq_dep=freq_dep)
Sh, Vh, Eh, Ph, Ih, Rh, Sd, Vd, Ed, Id = [Y[:, i] for i in range(10)]

# ---- Controls
st.caption("Tip: use your mouse to pan/zoom the charts; hover to see exact values.")
col_ctl1, col_ctl2 = st.columns([3, 1])
with col_ctl1:
    # Time scrubber (in days)
    snap_day = st.slider(
        "Days",
        min_value=float(np.round(t[0], 2)),
        max_value=float(np.round(t[-1], 2)),
        value=float(np.round(t[-1], 2)),
        step=float(max(dt, 0.01)),
        help="Choose a day to update the bar charts and (optionally) truncate the line plots."
    )
with col_ctl2:
    live_mode = st.checkbox("Live mode", value=False, help="Animate from day 0 → selected day")

# Map day to index
idx = int(np.clip(round(snap_day / dt), 0, len(t) - 1))

# Common look
HEIGHT = 280
LINE_WIDTH = 2.4

def human_line_fig(end_idx: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Sh[:end_idx+1], name="Sh", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Vh[:end_idx+1], name="Vh", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Eh[:end_idx+1], name="Eh", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Ph[:end_idx+1], name="Ph", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Ih[:end_idx+1], name="Ih", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Rh[:end_idx+1], name="Rh", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.update_layout(
        title="Human compartments over time",
        xaxis_title="Time (days)", yaxis_title="Population",
        height=HEIGHT, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig

def dog_line_fig(end_idx: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Sd[:end_idx+1], name="Sd", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Vd[:end_idx+1], name="Vd", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Ed[:end_idx+1], name="Ed", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.add_trace(go.Scatter(x=t[:end_idx+1], y=Id[:end_idx+1], name="Id", mode="lines", line=dict(width=LINE_WIDTH)))
    fig.update_layout(
        title="Dog compartments over time",
        xaxis_title="Time (days)", yaxis_title="Population",
        height=HEIGHT, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig

def human_bar_fig(at_idx: int):
    h_labels = ["Sh","Vh","Eh","Ph","Ih","Rh"]
    h_vals   = [Sh[at_idx], Vh[at_idx], Eh[at_idx], Ph[at_idx], Ih[at_idx], Rh[at_idx]]
    fig = go.Figure(go.Bar(x=h_labels, y=h_vals))
    fig.update_layout(
        title=f"Humans at day {int(t[at_idx])}",
        yaxis_title="Population", height=HEIGHT, margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig

def dog_bar_fig(at_idx: int):
    d_labels = ["Sd","Vd","Ed","Id"]
    d_vals   = [Sd[at_idx], Vd[at_idx], Ed[at_idx], Id[at_idx]]
    fig = go.Figure(go.Bar(x=d_labels, y=d_vals))
    fig.update_layout(
        title=f"Dogs at day {int(t[at_idx])}",
        yaxis_title="Population", height=HEIGHT, margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig

tab1, tab2, tab3 = st.tabs(["Human", "Dog", "Bar charts"])

# Placeholders so we can update in "live mode"
with tab1:
    ph_line_h = st.empty()
with tab2:
    ph_line_d = st.empty()
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        ph_bar_h = st.empty()
    with c2:
        ph_bar_d = st.empty()

def render_all(end_idx: int):
    ph_line_h.plotly_chart(human_line_fig(end_idx), use_container_width=True)
    ph_line_d.plotly_chart(dog_line_fig(end_idx), use_container_width=True)
    ph_bar_h.plotly_chart(human_bar_fig(end_idx), use_container_width=True)
    ph_bar_d.plotly_chart(dog_bar_fig(end_idx), use_container_width=True)

if live_mode:
    # Animate 0 -> idx (kept lightweight). Increase stride for faster playback on long simulations.
    stride = max(1, int(1.0 / max(dt, 0.01)))  # roughly ~1 day steps
    for j in range(0, idx + 1, stride):
        render_all(j)
        time.sleep(0.05)  # adjust playback speed
else:
    render_all(idx)

# -------------------------------
# Export: embedded table + downloads
# -------------------------------
import io, zipfile
import matplotlib.pyplot as plt

st.divider()
st.subheader("Results & Downloads")

# Build the output table
df_out = pd.DataFrame({
    "time_days": t,
    "Sh": Sh, "Vh": Vh, "Eh": Eh, "Ph": Ph, "Ih": Ih, "Rh": Rh,
    "Sd": Sd, "Vd": Vd, "Ed": Ed, "Id": Id
})

# Where to snapshot bar charts:
# If you used the Plotly block with a 'snap_day' slider, an 'idx' likely exists.
# Otherwise fall back to the last timestep.
export_idx = int(len(t) - 1)
try:
    export_idx = int(np.clip(round(snap_day / dt), 0, len(t) - 1))
except Exception:
    pass

tab_table, tab_dl = st.tabs(["Table", "Download"])

with tab_table:
    st.caption("Preview of results (scroll for more):")
    st.dataframe(df_out, use_container_width=True, height=360)

with tab_dl:
    # --- CSV bytes ---
    csv_bytes = df_out.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV only", data=csv_bytes, file_name="data.csv", mime="text/csv")

    # --- Build charts for the ZIP (PNG via Matplotlib, optional Plotly HTML) ---
    def _png_bytes_from_fig(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()

    # Humans line plot (Matplotlib for export)
    fig_hl, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    ax.plot(t, Sh, label="Sh", lw=2.2); ax.plot(t, Vh, label="Vh", lw=2.2)
    ax.plot(t, Eh, label="Eh", lw=2.2); ax.plot(t, Ph, label="Ph", lw=2.2)
    ax.plot(t, Ih, label="Ih", lw=2.2); ax.plot(t, Rh, label="Rh", lw=2.2)
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Population"); ax.set_title("Human compartments over time")
    ax.grid(True, alpha=0.25); ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
    png_humans_lines = _png_bytes_from_fig(fig_hl)

    # Dogs line plot
    fig_dl, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    ax.plot(t, Sd, label="Sd", lw=2.2); ax.plot(t, Vd, label="Vd", lw=2.2)
    ax.plot(t, Ed, label="Ed", lw=2.2); ax.plot(t, Id, label="Id", lw=2.2)
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Population"); ax.set_title("Dog compartments over time")
    ax.grid(True, alpha=0.25); ax.legend(ncol=2, fontsize=8, frameon=False, loc="upper right")
    png_dogs_lines = _png_bytes_from_fig(fig_dl)

    # Humans bar chart (snapshot)
    fig_hb, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    h_labels = ["Sh","Vh","Eh","Ph","Ih","Rh"]
    h_vals   = [Sh[export_idx], Vh[export_idx], Eh[export_idx], Ph[export_idx], Ih[export_idx], Rh[export_idx]]
    ax.bar(h_labels, h_vals)
    ax.set_title(f"Humans at day {int(t[export_idx])}"); ax.set_ylabel("Population")
    png_humans_bars = _png_bytes_from_fig(fig_hb)

    # Dogs bar chart (snapshot)
    fig_db, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    d_labels = ["Sd","Vd","Ed","Id"]
    d_vals   = [Sd[export_idx], Vd[export_idx], Ed[export_idx], Id[export_idx]]
    ax.bar(d_labels, d_vals)
    ax.set_title(f"Dogs at day {int(t[export_idx])}"); ax.set_ylabel("Population")
    png_dogs_bars = _png_bytes_from_fig(fig_db)

    # Optional: include interactive Plotly HTML charts if available
    plotly_hum_html = plotly_dog_html = None
    try:
        import plotly.graph_objects as go

        def _plotly_lines(x, series, names, title):
            fig = go.Figure()
            for y, name in zip(series, names):
                fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines"))
            fig.update_layout(title=title, xaxis_title="Time (days)", yaxis_title="Population",
                              height=400, margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=1.02, x=0))
            return fig

        fig_p_h = _plotly_lines(t, [Sh, Vh, Eh, Ph, Ih, Rh], h_labels, "Human compartments over time")
        fig_p_d = _plotly_lines(t, [Sd, Vd, Ed, Id], d_labels, "Dog compartments over time")

        # Save as standalone HTML (no dependencies)
        buf_h, buf_d = io.StringIO(), io.StringIO()
        fig_p_h.write_html(buf_h, include_plotlyjs="cdn", full_html=True)
        fig_p_d.write_html(buf_d, include_plotlyjs="cdn", full_html=True)
        plotly_hum_html = buf_h.getvalue().encode("utf-8")
        plotly_dog_html = buf_d.getvalue().encode("utf-8")
    except Exception:
        pass  # Plotly not available or failed; skip HTMLs

    # --- Build ZIP in-memory ---
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.csv", csv_bytes)
        zf.writestr("humans_lines.png", png_humans_lines)
        zf.writestr("dogs_lines.png", png_dogs_lines)
        zf.writestr("humans_bars.png", png_humans_bars)
        zf.writestr("dogs_bars.png", png_dogs_bars)
        if plotly_hum_html is not None:
            zf.writestr("humans_lines_interactive.html", plotly_hum_html)
        if plotly_dog_html is not None:
            zf.writestr("dogs_lines_interactive.html", plotly_dog_html)
    zip_buf.seek(0)

    st.download_button(
        "Download results bundle (CSV + charts)",
        data=zip_buf.getvalue(),
        file_name="rabies_results.zip",
        mime="application/zip"
    )


st.divider()
st.markdown("**Notes**")
st.markdown("- R₀ = Rᵈ + Rʰ via a simple next-generation-style decomposition.")
st.markdown("- Rₑ accounts for vaccination coverage and PEP.")
st.markdown("- Toggle frequency-dependent transmission to make scaling to national totals more robust.")

# --- Moving banner + global theming ---
st.markdown("""
<style>
:root{
  --sky: #87CEEB;      /* sky blue background */
  --ualberta-green: #008000; /* banner text color: green */
}

/* Sky-blue background for the whole app */
[data-testid="stAppViewContainer"]{ background: var(--sky) !important; }

/* Optional: soften the sidebar panel so it sits on sky-blue */
[data-testid="stSidebar"]{
  background: rgba(255,255,255,0.65) !important;
  backdrop-filter: blur(2px);
}

/* Add top padding so content doesn't hide behind the banner */
.block-container{ padding-top: 64px !important; }

/* Top moving banner */
.moving-banner{
  position: fixed;
  top: 0; left: 0; right: 0;
  z-index: 10000;
  background: transparent;
  padding: 10px 0;
}

/* Marquee effect: text slides from right to left */
.marquee{
  overflow: hidden;
  white-space: nowrap;
  font-weight: 700;
  font-size: 16px;
}
.marquee span{
  display: inline-block;
  padding-left: 100%;
  color: var(--ualberta-green);
  animation: marquee 25s linear infinite;
  will-change: transform;
}

/* Pause on hover */
.marquee span:hover{
  animation-play-state: paused;
}

@keyframes marquee{
  0%   { transform: translateX(100%); }
  100% { transform: translateX(-100%); }
}
</style>

<div class="moving-banner">
  <div class="marquee">
    <span>Department of Mathematical and Statistical Sciences, University of Alberta, Edmonton, Canada • Department of Mathematical and Statistical Sciences, University of Alberta, Edmonton, Canada • </span>
  </div>
</div>
""", unsafe_allow_html=True)
