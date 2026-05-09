import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
import joblib

def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

if __name__ == "__main__":
    df = pd.read_csv("data/alerts.csv")
    df["texto_limpo"] = df["texto"].apply(clean_text)

    print("Gerando embeddings com Sentence-Transformers...")
    print("(Primeira execução faz download do modelo ~90MB)")

    # Modelo multilíngue — funciona bem em português
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = model.encode(df["texto_limpo"].tolist(), show_progress_bar=True)

    np.save("data/embeddings.npy", embeddings)
    df.to_csv("data/alerts_clean.csv", index=False)
    joblib.dump(model, "outputs/sentence_model.pkl")

    print(f"✅ Embeddings gerados: {embeddings.shape}")