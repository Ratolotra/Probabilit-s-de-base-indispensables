import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats

st.set_page_config(page_title="Théorème Central Limite", layout="wide")
st.title("Théorème Central Limite – Démonstration interactive")
st.markdown("### Regarde n’importe quelle loi devenir Normale quand n augmente !")

# ========================= SIDEBAR =========================
st.sidebar.header("1. Loi initiale (population)")
dist = st.sidebar.selectbox("Choisis la loi de départ", [
    "Uniforme [0,1]", "Exponentielle", "Chi² (k=2)", "Binomiale (très asymétrique)",
    "Bernoulli (p=0.1)", "Log-Normale (très skew)", "Mélange de 2 normales", "Loi perso tordue"
])

st.sidebar.header("2. Taille d’échantillon")
n = st.sidebar.slider("Taille de chaque échantillon (n)", 1, 50, 10)

st.sidebar.header("3. Nombre de moyennes simulées")
n_simul = st.sidebar.slider("Nombre de moyennes à calculer", 500, 20000, 5000, step=500)

# ========================= GÉNÉRATION DES DONNÉES =========================
np.random.seed(42)  # reproductibilité

if dist == "Uniforme [0,1]":
    pop = np.random.uniform(0, 1, 1_000_000)
elif dist == "Exponentielle":
    pop = np.random.exponential(scale=1, size=1_000_000)
elif dist == "Chi² (k=2)":
    pop = np.random.chisquare(df=2, size=1_000_000)
elif dist == "Binomiale (très asymétrique)":
    pop = np.random.binomial(n=20, p=0.05, size=1_000_000)
elif dist == "Bernoulli (p=0.1)":
    pop = np.random.binomial(n=1, p=0.1, size=1_000_000)
elif dist == "Log-Normale (très skew)":
    pop = np.random.lognormal(mean=0, sigma=1.5, size=1_000_000)
elif dist == "Mélange de 2 normales":
    pop = np.random.choice([
        np.random.normal(-3, 1, 500_000),
        np.random.normal(4, 1.5, 500_000)
    ]).flatten()
else:  # Loi perso tordue (triangulaire très asymétrique + pics)
    a = np.random.triangular(0, 0, 10, 700_000)
    b = np.random.choice([0, 15], size=300_000, p=[0.95, 0.05])
    pop = np.concatenate([a, b])

mu_pop = pop.mean()
sigma_pop = pop.std()

# Simulation des moyennes d’échantillon
means = []
for _ in range(n_simul):
    sample = np.random.choice(pop, size=n, replace=True)
    means.append(sample.mean())
means = np.array(means)

# ========================= GRAPHIQUES =========================
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        f"Distribution de la population (n = 1 000 000)",
        f"Distribution des moyennes (n = {n}, N = {n_simul:,} simulations)",
        "Histogramme des moyennes + courbe normale théorique",
        "Évolution de la convergence quand n augmente"
    ),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# 1. Population
fig.add_trace(go.Histogram(x=pop, nbinsx=100, name="Population", marker_color="gray", opacity=0.7), row=1, col=1)
fig.add_vline(x=mu_pop, line=dict(color="red", dash="dash"), annotation_text=f"μ = {mu_pop:.3f}", row=1, col=1)

# 2. Moyennes simulées
fig.add_trace(go.Histogram(x=means, nbinsx=80, name="Moyennes", marker_color="#636EFA"), row=1, col=2)

# 3. Comparaison avec la normale théorique
x_theo = np.linspace(means.min(), means.max(), 500)
y_theo = stats.norm.pdf(x_theo, loc=mu_pop, scale=sigma_pop/np.sqrt(n))

fig.add_trace(go.Histogram(x=means, nbinsx=80, name="Moyennes simulées", marker_color="#636EFA", opacity=0.8), row=2, col=1)
fig.add_trace(go.Scatter(x=x_theo, y=y_theo*n_simul*(means.max()-means.min())/80,
                         mode="lines", name="Normale théorique", line=dict(color="red", width=4)), row=2, col=1)

# 4. QQ-plot
qq = stats.probplot(means, dist="norm", sparams=(mu_pop, sigma_pop/np.sqrt(n)))
fig.add_trace(go.Scatter(x=qq[0][0], y=qq[0][1], mode="markers", name="QQ-plot", marker_color="#19D3F3"), row=2, col=2)
fig.add_trace(go.Scatter(x=qq[0][0], y=qq[1][0] + qq[1][1]*qq[0][0], mode="lines",
                         name="Droite y=x", line=dict(color="red", dash="dash")), row=2, col=2)

fig.update_layout(height=900, showlegend=False, title_text="Théorème Central Limite – Démonstration visuelle")
st.plotly_chart(fig, use_container_width=True)

# ========================= RÉSUMÉ THÉORIQUE =========================
st.markdown(f"""
### Résumé du TCL (Théorème Central Limite)

- **Population** : μ = {mu_pop:.4f}, σ = {sigma_pop:.4f}  
- **Moyenne des échantillons** : μ_X̄ ≈ {means.mean():.4f}  
- **Écart-type des moyennes** : σ_X̄ ≈ {means.std():.4f}  
- **TCL prédit** : X̄ ~ N(μ, σ²/n) → σ_X̄ = σ/√n = {sigma_pop/np.sqrt(n):.4f}

**Conclusion** : Même si la population est très asymétrique, bimodale ou discrète → dès que **n ≥ 30**, la distribution des moyennes devient **presque normale** !
""")

# ========================= ANIMATION BONUS =========================
st.markdown("### Animation : convergence quand n augmente")
n_values = [1, 2, 3, 5, 10, 20, 30, 50]
fig_anim = go.Figure()

for i, ni in enumerate(n_values):
    means_i = [np.random.choice(pop, ni).mean() for _ in range(5000)]
    fig_anim.add_trace(go.Histogram(x=means_i, name=f"n={ni}", visible=(i==0),
                                    marker_color=go.colors.qualitative.Plotly[i]))

# Boutons d'animation
steps = []
for i in range(len(n_values)):
    step = dict(method="update", args=[{"visible": [False]*len(n_values)}, {"title": f"Distribution des moyennes pour n = {n_values[i]}"}])
    step["args"][0]["visible"][i] = True
    steps.append(step)

sliders = [dict(active=0, steps=steps)]
fig_anim.update_layout(sliders=sliders, title="n = 1", height=500, xaxis_title="Moyenne", yaxis_title="Fréquence")
st.plotly_chart(fig_anim, use_container_width=True)

st.success("Le TCL est le fondement de toute l’inférence statistique (IC, tests, régression…)")
st.caption("Application réalisée avec Streamlit + Plotly – Parfaite pour les cours !")