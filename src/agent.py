import time
import random
import smtplib
import csv
import os
import re
import joblib
import numpy as np
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from sentence_transformers import SentenceTransformer

# ── Configurações de e-mail ───────────────────────────────────
EMAIL_REMETENTE  = ""       # seu Gmail
SENHA_APP        = ""          # senha de 16 caracteres
EMAIL_DESTINATARIO = "" # quem recebe o alerta crítico

# ── Configurações do agente ───────────────────────────────────
INTERVALO_SEGUNDOS = 5   # tempo entre cada alerta simulado
LOG_PATH = "outputs/log_alertas.csv"

# ── Alertas simulados ─────────────────────────────────────────
ALERTAS_SIMULADOS = [
    "Falha crítica no rolamento do motor principal da britagem",
    "Vibração excessiva no ventilador de exaustão",
    "Curto-circuito detectado no painel elétrico da subestação",
    "Detector de gás tóxico ativado na área de beneficiamento",
    "Rompimento de dique de rejeitos detectado na barragem",
    "Desgaste moderado nas sapatas do freio",
    "Leve variação de tensão no circuito auxiliar",
    "Sinalização temporária ausente em área de manutenção",
    "Pequena variação no pH do sistema de tratamento",
    "Sobrecarga crítica no motor de 2000kW da planta",
    "EPI inadequado detectado em operador de empilhadeira",
    "Temperatura crítica no redutor da escavadeira",
    "Ruído anormal identificado no redutor secundário",
    "Emissão de gases acima do limite no forno de pelotização",
    "Acidente com vítima na operação de carregamento",
]

# ── Ações recomendadas por severidade ─────────────────────────
ACOES = {
    "critico": "🚨 AÇÃO IMEDIATA: Parar equipamento e acionar equipe de emergência",
    "alto":    "⚠️  AÇÃO URGENTE: Agendar manutenção nas próximas 4 horas",
    "medio":   "🔔 AÇÃO PROGRAMADA: Incluir na ordem de serviço do próximo turno",
    "baixo":   "📋 MONITORAR: Registrar e acompanhar na próxima inspeção",
}

# ── Cores terminal ────────────────────────────────────────────
COR = {
    "critico": "\033[91m", "alto": "\033[93m",
    "medio":   "\033[94m", "baixo": "\033[92m",
    "reset":   "\033[0m",  "bold":  "\033[1m",
}

def clean_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text)

def enviar_email(alerta, categoria, severidade, acao, timestamp):
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"🚨 ALERTA CRÍTICO — {categoria.upper()} | {timestamp}"
        msg["From"]    = EMAIL_REMETENTE
        msg["To"]      = EMAIL_DESTINATARIO

        corpo = f"""
        <html><body>
        <h2 style="color:red;">⚠️ ALERTA CRÍTICO DETECTADO</h2>
        <table border="1" cellpadding="8" style="border-collapse:collapse;">
            <tr><td><b>Timestamp</b></td><td>{timestamp}</td></tr>
            <tr><td><b>Alerta</b></td><td>{alerta}</td></tr>
            <tr><td><b>Categoria</b></td><td>{categoria.upper()}</td></tr>
            <tr><td><b>Severidade</b></td><td style="color:red;"><b>CRÍTICO</b></td></tr>
            <tr><td><b>Ação recomendada</b></td><td>{acao}</td></tr>
        </table>
        <p style="color:gray;font-size:12px;">Gerado automaticamente pelo Agente de Monitoramento Industrial</p>
        </body></html>
        """

        msg.attach(MIMEText(corpo, "html"))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_REMETENTE, SENHA_APP)
            server.sendmail(EMAIL_REMETENTE, EMAIL_DESTINATARIO, msg.as_string())
        return True
    except Exception as e:
        print(f"  ❌ Erro ao enviar e-mail: {e}")
        return False

def salvar_log(timestamp, alerta, categoria, severidade, acao, email_enviado):
    novo = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if novo:
            writer.writerow(["timestamp", "alerta", "categoria", "severidade", "acao", "email_enviado"])
        writer.writerow([timestamp, alerta, categoria, severidade, acao, email_enviado])

def classificar(texto, embed_model, clf_cat, clf_sev):
    emb = embed_model.encode([clean_text(texto)])
    cat = clf_cat.predict(emb)[0]
    sev = clf_sev.predict(emb)[0]
    return cat, sev

# ── Carrega modelos ───────────────────────────────────────────
print(f"{COR['bold']}Carregando modelos...{COR['reset']}")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
clf_cat     = joblib.load("outputs/clf_categoria.pkl")
clf_sev     = joblib.load("outputs/clf_severidade.pkl")

print(f"{COR['bold']}✅ Agente iniciado! Monitorando alertas a cada {INTERVALO_SEGUNDOS}s...{COR['reset']}")
print("=" * 60)

contador = {"critico": 0, "alto": 0, "medio": 0, "baixo": 0}

try:
    while True:
        alerta    = random.choice(ALERTAS_SIMULADOS)
        cat, sev  = classificar(alerta, embed_model, clf_cat, clf_sev)
        acao      = ACOES[sev]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cor       = COR.get(sev, "")
        contador[sev] += 1

        print(f"\n{cor}[{timestamp}]{COR['reset']}")
        print(f"  📋 Alerta    : {alerta}")
        print(f"  🏷️  Categoria : {cat.upper()}")
        print(f"  {cor}🚨 Severidade: {sev.upper()}{COR['reset']}")
        print(f"  {acao}")

        email_enviado = False
        if sev == "critico":
            print(f"  📧 Enviando e-mail para {EMAIL_DESTINATARIO}...", end=" ")
            email_enviado = enviar_email(alerta, cat, sev, acao, timestamp)
            print("✅ Enviado!" if email_enviado else "❌ Falhou")

        salvar_log(timestamp, alerta, cat, sev, acao, email_enviado)

        print(f"\n  📊 Resumo — Crítico: {contador['critico']} | Alto: {contador['alto']} | Médio: {contador['medio']} | Baixo: {contador['baixo']}")
        print("-" * 60)
        time.sleep(INTERVALO_SEGUNDOS)

except KeyboardInterrupt:
    print(f"\n\n{COR['bold']}Agente encerrado. Log salvo em {LOG_PATH}{COR['reset']}")