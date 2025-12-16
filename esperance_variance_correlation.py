import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats

st.set_page_config(page_title="Espérance • Variance • Corrélation", layout="wide")
st.title("Espérance, Variance, Covariance & Corrélation")
st.markdown("### L’application la plus complète et visuelle pour comprendre ces notions fondamentales")

# ========================= UPLOAD =========================
uploaded_file = st.file_uploader("Charge ton fichier CSV ou Excel (au moins 2 colonnes numériques)", 
                                type=["csv", "xlsx", "xls"])

if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
    st.success(f"Fichier chargé : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")

    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) < 2:
        st.error("Il faut au moins 2 colonnes numériques pour calculer covariance/corrélation")
        st.stop()

    # ========================= SÉLECTION =========================
    st.sidebar.header("Colonnes à analyser")
    col_x = st.sidebar.selectbox("Variable X", num_cols, index=0)
    col_y = st.sidebar.selectbox("Variable Y", num_cols, index=min(1, len(num_cols)-1))

    x = df[col_x].dropna()
    y = df[col_y].dropna()

    # Alignement des indices
    data = pd.concat([x, y], axis=1).dropna()
    x, y = data.iloc[:,0], data.iloc[:,1]

    # ========================= CALCULS =========================
    EX  = x.mean()
    EY  = y.mean()
    VarX = x.var(ddof=1)
    VarY = y.var(ddof=1)
    StdX = x.std(ddof=1)
    StdY = y.std(ddof=1)

    # Covariance
    CovXY = np.cov(x, y, ddof=1)[0,1]

    # Corrélations
    pearson = x.corr(y)
    spearman = x.corr(y, method='spearman')
    kendall = x.corr(y, method='kendall')

    # ========================= AFFICHAGE =========================
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Espérance")
        st.metric(f"E[X] – {col_x}", f"{EX:,.4f}")
        st.metric(f"E[Y] – {col_y}", f"{EY:,.4f}")

    with col2:
        st.subheader("Variance & Écart-type")
        st.metric(f"Var(X)", f"{VarX:,.4f}")
        st.metric(f"Var(Y)", f"{VarY:,.4f}")
        st.metric(f"σ(X)", f"{StdX:,.4f}")
        st.metric(f"σ(Y)", f"{StdY:,.4f}")

    with col3:
        st.subheader("Covariance & Corrélations")
        st.metric("Cov(X,Y)", f"{CovXY:,.4f}")
        st.metric("Corrélation Pearson", f"{pearson:+.4f}")
        st.metric("Spearman", f"{spearman:+.4f}")
        st.metric("Kendall", f"{kendall:+.4f}")

        # Interprétation
        if abs(pearson) > 0.7:
            force = "forte"
        elif abs(pearson) > 0.3:
            force = "modérée"
        else:
            force = "faible"
        sens = "positive" if pearson > 0 else "négative"
        st.write(f"→ Corrélation **{force} {sens}**")

    # ========================= FORMULES =========================
    with st.expander("Formules mathématiques"):
        st.latex(r"E[X] = \frac{1}{n}\sum x_i")
        st.latex(r"Var(X) = \frac{1}{n-1}\sum (x_i - \bar{x})^2")
        st.latex(r"Cov(X,Y) = \frac{1}{n-1}\sum (x_i - \bar{x})(y_i - \bar{y})")
        st.latex(r"r_{Pearson} = \frac{Cov(X,Y)}{\sigma_X \sigma_Y}")

    # ========================= GRAPHIQUES =========================
    st.markdown("### Visualisation interactive")

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Nuage de points + droite de régression",
                        "Distribution marginale de X",
                        "Distribution marginale de Y",
                        "Matrice de corrélation (toutes les variables numériques)"),
        specs=[[{"type": "xy"}, {"type": "histogram"}],
               [{"type": "histogram"}, {"type": "heatmap"}]]
    )

    # 1. Nuage de points
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Données",
                             marker=dict(color=pearson, colorscale="RdBu", size=8, colorbar=dict(title="Pearson"))), row=1, col=1)
    # Droite de régression
    slope, intercept = np.polyfit(x, y, 1)
    line_x = np.array([x.min(), x.max()])
    line_y = slope * line_x + intercept
    fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", name=f"y = {slope:+.3f}x + {intercept:.3f}",
                             line=dict(color="red", width=3)), row=1, col=1)

    # 2 & 3. Histogrammes marginaux
    fig.add_trace(go.Histogram(y=x, name=col_x, marker_color="#636EFA"), row=1, col=2)
    fig.add_trace(go.Histogram(x=y, name=col_y, marker_color="#EF553B"), row=2, col=1)

    # 4. Matrice de corrélation complète
    corr_matrix = df[num_cols].corr()
    fig.add_trace(go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.columns,
                             colorscale="RdBu", zmid=0, text=corr_matrix.values, texttemplate="%{text:.2f}"), row=2, col=2)

    fig.update_layout(height=800, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # ========================= MATRICE COMPLÈTE =========================
    with st.expander("Matrice de corrélation complète (toutes les variables)"):
        st.dataframe(corr_matrix.style.background_gradient(cmap="RdBu", vmin=-1, vmax=1).format("{:.3f}"))

else:
    st.info("Upload un fichier CSV/Excel avec au moins 2 colonnes numériques pour commencer !")
    st.markdown("""
    Exemple de données : notes de maths/physique, taille/poids, ventes/publicité, etc.
    """)

st.markdown("---")
st.caption("Application ultime Espérance • Variance • Covariance • Corrélation | Streamlit + Plotly + Pandas")