import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from plotly.subplots import make_subplots

st.set_page_config(page_title="Lois Continues", layout="wide")
st.title("Lois de Probabilité Continues")
st.markdown("### Normale • Student • χ² • F • Exponentielle • Log-normale")

law = st.sidebar.selectbox("Choisissez la loi", [
    "Normale", "Student (t)", "Chi²", "Fisher (F)", "Exponentielle", "Log-normale"
])

# =================================================================
# 1. NORMALE
# =================================================================
if law == "Normale":
    st.subheader("Loi Normale – N(μ, σ²)")
    st.latex(r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)")

    col1, col2 = st.columns(2)
    with col1: mu = st.slider("Moyenne μ", -5.0, 5.0, 0.0, 0.1)
    with col2: sigma = st.slider("Écart-type σ", 0.1, 5.0, 1.0, 0.1)

    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
    pdf = stats.norm.pdf(x, mu, sigma)
    cdf = stats.norm.cdf(x, mu, sigma)

    # Calculs
    st.markdown("### Probabilités & Quantiles")
    c1, c2 = st.columns(2)
    with c1:
        a = st.number_input("P(X ≤ a)", value=mu - sigma)
        st.metric("P(X ≤ a)", f"{stats.norm.cdf(a, mu, sigma):.4f}")
    with c2:
        p = st.slider("Quantile pour p", 0.0, 1.0, 0.95, 0.01)
        st.metric(f"Q(p={p})", f"{stats.norm.ppf(p, mu, sigma):.4f}")

# =================================================================
# 2. STUDENT
# =================================================================
elif law == "Student (t)":
    st.subheader("Loi de Student – t(ν)")
    st.latex(r"f(x) = \frac{\Gamma(\frac{\nu+1}{2})}{\sqrt{\nu\pi}\Gamma(\frac{\nu}{2})} \left(1 + \frac{x^2}{\nu}\right)^{-\frac{\nu+1}{2}}")
    nu = st.slider("Degrés de liberté ν", 1, 50, 5)

    x = np.linspace(-5, 5, 1000)
    pdf = stats.t.pdf(x, nu)
    cdf = stats.t.cdf(x, nu)

# =================================================================
# 3. CHI²
# =================================================================
elif law == "Chi²":
    st.subheader("Loi du Chi-deux – χ²(k)")
    st.latex(r"f(x) = \frac{x^{k/2-1} e^{-x/2}}{2^{k/2} \Gamma(k/2)} \quad x > 0")
    k = st.slider("Degrés de liberté k", 1, 30, 6)

    x = np.linspace(0, k + 4*np.sqrt(2*k), 1000)
    pdf = stats.chi2.pdf(x, k)
    cdf = stats.chi2.cdf(x, k)

# =================================================================
# 4. FISHER (F)
# =================================================================
elif law == "Fisher (F)":
    st.subheader("Loi de Fisher-Snedecor – F(d₁, d₂)")
    st.latex(r"f(x) = \cdots \quad \text{(formule complexe, mais on l'aime quand même)}")
    col1, col2 = st.columns(2)
    with col1: d1 = st.slider("d₁ (numérateur)", 1, 50, 5)
    with col2: d2 = st.slider("d₂ (dénominateur)", 1, 50, 10)

    x = np.linspace(0, 5, 1000)
    pdf = stats.f.pdf(x, d1, d2)
    cdf = stats.f.cdf(x, d1, d2)

# =================================================================
# 5. EXPONENTIELLE
# =================================================================
elif law == "Exponentielle":
    st.subheader("Loi Exponentielle – Exp(λ)")
    st.latex(r"f(x) = \lambda e^{-\lambda x} \quad x \geq 0")
    lam = st.slider("Taux λ", 0.1, 5.0, 1.0, 0.1)
    esperance = 1/lam

    x = np.linspace(0, 5/lam, 1000)
    pdf = stats.expon.pdf(x, scale=1/lam)
    cdf = stats.expon.cdf(x, scale=1/lam)

    st.info(f"Espérance = {esperance:.3f} | Médiane = {np.log(2)/lam:.3f}")

# =================================================================
# 6. LOG-NORMALE
# =================================================================
else:  # Log-normale
    st.subheader("Loi Log-Normale – LogN(μ, σ²)")
    st.latex(r"\text{Si } Y \sim N(\mu, \sigma^2) \text{ alors } X = e^Y \sim \text{LogN}(\mu, \sigma^2)")

    col1, col2 = st.columns(2)
    with col1: mu = st.slider("μ (moyenne du log)", -2.0, 2.0, 0.0, 0.1)
    with col2: sigma = st.slider("σ (écart-type du log)", 0.1, 2.0, 0.5, 0.1)

    x = np.linspace(0, np.exp(mu + 4*sigma), 1000)
    pdf = stats.lognorm.pdf(x, s=sigma, scale=np.exp(mu))
    cdf = stats.lognorm.cdf(x, s=sigma, scale=np.exp(mu))

# =================================================================
# GRAPHIQUE COMMUN (super beau)
# =================================================================
if law != "Normale":  # pour éviter doublon du bloc calcul
    st.markdown("### Probabilités & Quantiles")
    c1, c2 = st.columns(2)
    with c1:
        a = st.number_input("P(X ≤ a)", value=x.mean())
        prob = eval(f"stats.{law.lower().replace('(', '').replace(')', '').replace(' ', '')}.cdf(a, **locals())")
        st.metric("P(X ≤ a)", f"{prob:.4f}")
    with c2:
        p = st.slider("Quantile pour p", 0.0, 1.0, 0.95, 0.01)
        try:
            q = eval(f"stats.{law.lower().replace('(', '').replace(')', '').replace(' ', '')}.ppf(p, **locals())")
            st.metric(f"Q(p={p})", f"{q:.4f}")
        except:
            st.metric(f"Q(p={p})", "Non défini")

fig = go.Figure()

fig.add_trace(go.Scatter(x=x, y=pdf, mode="lines", name="Densité (PDF)", line=dict(width=4)))
fig.add_trace(go.Scatter(x=x, y=cdf, mode="lines", name="Fonction de répartition (CDF)", 
                         yaxis="y2", line=dict(color="red", dash="dot")))

fig.update_layout(
    title=f"<b>{law}</b> – Courbe de densité et CDF",
    xaxis_title="x",
    yaxis_title="Densité",
    yaxis2=dict(title="CDF", overlaying="y", side="right", range=[0,1]),
    hovermode="x unified",
    height=600,
    legend=dict(x=0.75, y=1)
)

# Lignes verticales utiles
if law == "Normale":
    fig.add_vline(x=mu, line_dash="dash", line_color="red", annotation_text="μ")
    fig.add_vline(x=mu+sigma, line_dash="dot", line_color="orange", annotation_text="+1σ")
    fig.add_vline(x=mu-sigma, line_dash="dot", line_color="orange")

st.plotly_chart(fig, use_container_width=True)

# =================================================================
# Pied de page
# =================================================================
st.markdown("---")
st.caption("Application pédagogique ultime – Lois continues • Streamlit + SciPy + Plotly")