import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from plotly.subplots import make_subplots

st.set_page_config(page_title="Lois Discrètes", layout="wide")
st.title("Lois de Probabilité Discrètes")
st.markdown("### Bernoulli • Binomiale • Poisson – Visualisation interactive & calculs")

st.sidebar.header("Choisissez la loi à explorer")
law = st.sidebar.selectbox("Loi", ["Bernoulli", "Binomiale", "Poisson"])

# ============================================================
# 1. BERNOULLI
# ============================================================
if law == "Bernoulli":
    st.subheader("Loi de Bernoulli – B(1, p)")
    st.latex(r"P(X=k) = p^k (1-p)^{1-k} \quad k \in \{0,1\}")

    p = st.slider("Probabilité de succès p", 0.0, 1.0, 0.5, 0.01)

    # Tableau
    df = pd.DataFrame({
        "k": [0, 1],
        "P(X=k)": [(1-p), p],
        "Description": ["Échec", "Succès"]
    })

    # Graphique
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[0,1], y=[1-p, p], marker_color=["crimson","limegreen"],
                         text=[f"{1-p:.4f}", f"{p:.4f}"], textposition="outside"))
    fig.update_layout(title=f"Bernoulli(p = {p})", xaxis_title="k", yaxis_title="Probabilité",
                      yaxis_range=[0,1], showlegend=False, height=500)

    col1, col2 = st.columns([1,2])
    with col1:
        st.dataframe(df.style.format({"P(X=k)": "{:.4f}"}), use_container_width=True)
    with col2:
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 2. BINOMIALE
# ============================================================
elif law == "Binomiale":
    st.subheader("Loi Binomiale – B(n, p)")
    st.latex(r"P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}")

    col1, col2 = st.columns(2)
    with col1:
        n = st.slider("Nombre d'essais n", 1, 50, 20)
    with col2:
        p = st.slider("Probabilité de succès p", 0.01, 0.99, 0.5, 0.01)

    k_max = st.slider("Valeur maximale à afficher", n//2, n, n)

    k_values = np.arange(0, k_max+1)
    pmf = stats.binom.pmf(k_values, n, p)
    cdf = stats.binom.cdf(k_values, n, p)

    # Calcul demandé
    st.markdown("### Calculs personnalisés")
    k_calc = st.number_input("Calculer pour k =", min_value=0, max_value=n, value=n//2)
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("P(X = k)", f"{stats.binom.pmf(k_calc, n, p):.4f}")
    with col_b:
        st.metric("P(X ≤ k)", f"{stats.binom.cdf(k_calc, n, p):.4f}")
    with col_c:
        st.metric("P(X ≥ k)", f"{1 - stats.binom.cdf(k_calc-1, n, p):.4f}")

    # Graphique
    fig = go.Figure()
    fig.add_trace(go.Bar(x=k_values, y=pmf, name="PMF", marker_color="royalblue"))
    fig.add_trace(go.Scatter(x=k_values, y=cdf, mode="lines+markers", name="CDF", line=dict(color="red")))
    fig.update_layout(title=f"Binomiale(n={n}, p={p})", xaxis_title="k", yaxis_title="Probabilité",
                      hovermode="x unified", height=550)

    st.plotly_chart(fig, use_container_width=True)

    # Tableau téléchargeable
    df_binom = pd.DataFrame({"k": k_values, "P(X=k)": pmf, "F(k)": cdf})
    st.download_button("Télécharger le tableau", df_binom.to_csv(index=False), "binomiale.csv")

# ============================================================
# 3. POISSON
# ============================================================
else:  # Poisson
    st.subheader("Loi de Poisson – P(λ)")
    st.latex(r"P(X=k) = \frac{e^{-\lambda} \lambda^k}{k!} \quad k = 0,1,2,\dots")

    lambda_ = st.slider("Paramètre λ (espérance)", 0.5, 30.0, 5.0, 0.5)

    k_max = st.slider("k maximum à afficher", 5, 50, int(lambda_ + 4*np.sqrt(lambda_)))

    k_values = np.arange(0, k_max+1)
    pmf = stats.poisson.pmf(k_values, lambda_)
    cdf = stats.poisson.cdf(k_values, lambda_)

    # Calculs personnalisés
    st.markdown("### Calculs personnalisés")
    k_calc = st.number_input("Calculer pour k =", min_value=0, max_value=k_max, value=int(lambda_), step=1)
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("P(X = k)", f"{stats.poisson.pmf(k_calc, lambda_):.5f}")
    with col_b:
        st.metric("P(X ≤ k)", f"{stats.poisson.cdf(k_calc, lambda_):.5f}")
    with col_c:
        st.metric("P(X ≥ k)", f"{1 - stats.poisson.cdf(k_calc-1, lambda_):.5f}")

    # Graphique
    fig = go.Figure()
    fig.add_vline(x=lambda_, line_dash="dash", line_color="red", annotation_text=f"λ = {lambda_}")
    fig.add_trace(go.Bar(x=k_values, y=pmf, name="PMF", marker_color="orange"))
    fig.add_trace(go.Scatter(x=k_values, y=cdf, mode="lines+markers", name="CDF", yaxis="y2", line=dict(color="green")))
    fig.update_layout(
        title=f"Poisson(λ = {lambda_})",
        xaxis_title="k",
        yaxis_title="Probabilité",
        yaxis2=dict(title="F(k)", overlaying="y", side="right"),
        hovermode="x unified",
        height=550
    )
    st.plotly_chart(fig, use_container_width=True)

    # Tableau
    df_poisson = pd.DataFrame({"k": k_values, "P(X=k)": pmf.round(6), "F(k)": cdf.round(6)})
    st.download_button("Télécharger le tableau", df_poisson.to_csv(index=False), "poisson.csv")

# ============================================================
# Pied de page
# ============================================================
st.markdown("---")
st.caption("Application pédagogique • Lois discrètes – Bernoulli, Binomiale, Poisson | Streamlit + SciPy + Plotly")