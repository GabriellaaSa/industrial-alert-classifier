import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# ── Carrega dados ─────────────────────────────────────────────
df         = pd.read_csv("data/alerts_clean.csv")
embeddings = np.load("data/embeddings.npy")

X = embeddings
y_cat = df["categoria"]
y_sev = df["severidade"]

# ── Split ─────────────────────────────────────────────────────
X_tr, X_te, yc_tr, yc_te, ys_tr, ys_te = train_test_split(
    X, y_cat, y_sev, test_size=0.2, random_state=42, stratify=y_cat
)

# ── Treina classificador de CATEGORIA ─────────────────────────
clf_cat = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf_cat.fit(X_tr, yc_tr)
yc_pred = clf_cat.predict(X_te)

print("══ CATEGORIA ════════════════════════════════════════")
print(classification_report(yc_te, yc_pred))

# ── Treina classificador de SEVERIDADE ────────────────────────
clf_sev = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf_sev.fit(X_tr, ys_tr)
ys_pred = clf_sev.predict(X_te)

print("══ SEVERIDADE ═══════════════════════════════════════")
print(classification_report(ys_te, ys_pred))

# ── Matrizes de Confusão ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ConfusionMatrixDisplay.from_predictions(
    yc_te, yc_pred, ax=axes[0], cmap="Blues",
    display_labels=clf_cat.classes_
)
axes[0].set_title("Matriz de Confusão — Categoria")

ConfusionMatrixDisplay.from_predictions(
    ys_te, ys_pred, ax=axes[1], cmap="Oranges",
    display_labels=clf_sev.classes_
)
axes[1].set_title("Matriz de Confusão — Severidade")

plt.tight_layout()
plt.savefig("outputs/plots/confusion_matrices.png", dpi=150)
plt.show()

# ── Word Clouds por categoria ─────────────────────────────────
categorias = df["categoria"].unique()
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

for ax, cat in zip(axes.flatten(), categorias):
    texto = " ".join(df[df["categoria"] == cat]["texto_limpo"])
    wc = WordCloud(width=400, height=250, background_color="white",
                   colormap="viridis").generate(texto)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Categoria: {cat.upper()}", fontsize=12)

plt.suptitle("Word Cloud por Categoria de Alerta", fontsize=14)
plt.tight_layout()
plt.savefig("outputs/plots/wordclouds.png", dpi=150)
plt.show()

# ── Salva modelos ─────────────────────────────────────────────
joblib.dump(clf_cat, "outputs/clf_categoria.pkl")
joblib.dump(clf_sev, "outputs/clf_severidade.pkl")
print("✅ Modelos salvos em outputs/")