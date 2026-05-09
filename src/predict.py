import joblib
import numpy as np
import re
from sentence_transformers import SentenceTransformer

# ── Cores no terminal ─────────────────────────────────────────
CORES = {
    "critico":  "\033[91m",  # vermelho
    "alto":     "\033[93m",  # amarelo
    "medio":    "\033[94m",  # azul
    "baixo":    "\033[92m",  # verde
    "reset":    "\033[0m",
}

ICONES = {
    "mecanico":  "⚙️ ",
    "eletrico":  "⚡",
    "seguranca": "🦺",
    "ambiental": "🌿",
}

def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

def classify(text: str, embed_model, clf_cat, clf_sev):
    cleaned  = clean_text(text)
    embedding = embed_model.encode([cleaned])
    categoria  = clf_cat.predict(embedding)[0]
    severidade = clf_sev.predict(embedding)[0]
    prob_cat   = clf_cat.predict_proba(embedding).max()
    prob_sev   = clf_sev.predict_proba(embedding).max()
    return categoria, severidade, prob_cat, prob_sev

# ── Carrega modelos ───────────────────────────────────────────
print("Carregando modelos...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
clf_cat     = joblib.load("outputs/clf_categoria.pkl")
clf_sev     = joblib.load("outputs/clf_severidade.pkl")
print("✅ Pronto!\n")

print("=" * 55)
print("  🏭 CLASSIFICADOR DE ALERTAS INDUSTRIAIS")
print("=" * 55)
print("Digite um alerta industrial para classificar.")
print("Digite 'sair' para encerrar.\n")

while True:
    texto = input("Alerta: ").strip()
    if texto.lower() in ["sair", "exit", "quit"]:
        print("Encerrando. Até mais!")
        break
    if not texto:
        continue

    cat, sev, p_cat, p_sev = classify(texto, embed_model, clf_cat, clf_sev)
    cor = CORES.get(sev, "")
    icone = ICONES.get(cat, "🔧")

    print("\n┌─────────────────────────────────────┐")
    print(f"│ {icone}  Categoria : {cat.upper():<24}│")
    print(f"│ {cor}  Severidade: {sev.upper():<24}{CORES['reset']}│")
    print(f"│    Confiança cat : {p_cat*100:.1f}%{' '*17}│")
    print(f"│    Confiança sev : {p_sev*100:.1f}%{' '*17}│")
    print("└─────────────────────────────────────┘\n")