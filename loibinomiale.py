# app.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.stats import binom

# Configuration de la page
st.set_page_config(page_title="Loi Binomiale - Simulation", layout="centered")
st.title("🎲 Simulation de la Loi Binomiale avec Pandas & Streamlit")

st.sidebar.header("Paramètres de la loi binomiale")
n = st.sidebar.slider("Nombre d'essais (n)", min_value=1, max_value=100, value=20, step=1)
p = st.sidebar.slider("Probabilité de succès (p)", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

n_simulations = st.sidebar.number_input("Nombre de simulations", min_value=100, max_value=100000, value=10000, step=1000)

# Simulation
np.random.seed(42)  # pour la reproductibilité
simulations = np.random.binomial(n=n, p=p, size=n_simulations)

# Création du DataFrame Pandas
df = pd.DataFrame({
    "Nombre de succès": simulations
})

# Statistiques théoriques
esperance = n * p
variance = n * p * (1 - p)
ecart_type = np.sqrt(variance)

# Affichage des statistiques
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Espérance (théorique)", f"{esperance:.2f}")
    st.metric("Espérance (simulée)", f"{df['Nombre de succès'].mean():.2f}")
with col2:
    st.metric("Variance (théorique)", f"{variance:.2f}")
    st.metric("Variance (simulée)", f"{df['Nombre de succès'].var():.2f}")
with col3:
    st.metric("Écart-type (théorique)", f"{ecart_type:.2f}")

st.markdown("---")

# Histogramme avec Plotly (plus interactif)
# Probabilités théoriques
x = np.arange(0, n+1)
pmf_theorique = binom.pmf(x, n, p)

fig = px.histogram(df, x="Nombre de succès", nbins=n+1, histnorm='probability',
                   title=f"Distribution simulée vs théorique (n={n}, p={p})")

# Ajout de la courbe théorique
fig.add_scatter(x=x, y=pmf_theorique, mode='markers+lines', name='Théorique (Binomiale)',
                line=dict(color='red', width=3))

fig.update_layout(bargap=0.1)
st.plotly_chart(fig, use_container_width=True)

# Option : affichage du tableau brut (les 20 premières lignes)
if st.checkbox("Afficher les données brutes (extrait)"):
    st.dataframe(df.head(20))

# Téléchargement des données simulées
csv = df.to_csv(index=False).encode()
st.download_button(
    label="📥 Télécharger les simulations (CSV)",
    data=csv,
    file_name=f"binomiale_n{n}_p{p}_{n_simulations}sim.csv",
    mime="text/csv"
)

st.markdown("---")
st.caption("Réalisé avec Streamlit, Pandas, NumPy et SciPy 📊")