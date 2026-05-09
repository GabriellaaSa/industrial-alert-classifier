import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ── Templates de alertas por categoria e severidade ───────────
alerts = {
    "mecanico": {
        "critico":  [
            "Falha crítica no rolamento do motor principal da britagem",
            "Quebra iminente do eixo da correia transportadora",
            "Vibração extrema detectada na bomba de polpa",
            "Temperatura crítica no redutor da escavadeira",
            "Colapso estrutural detectado na grelha do britador",
        ],
        "alto": [
            "Vibração excessiva no rolamento do ventilador",
            "Desgaste acelerado na correia transportadora 03",
            "Temperatura elevada no mancal da bomba hidráulica",
            "Folga detectada no acoplamento do motor elétrico",
            "Pressão acima do limite na linha de ar comprimido",
        ],
        "medio": [
            "Ruído anormal identificado no redutor secundário",
            "Desgaste moderado nas sapatas do freio",
            "Vibração fora do padrão no ventilador de exaustão",
            "Temperatura moderadamente elevada no compressor",
            "Folga leve detectada no conjunto de rolamentos",
        ],
        "baixo": [
            "Leve variação de vibração no motor auxiliar",
            "Pequeno ruído identificado na correia B12",
            "Temperatura ligeiramente acima do normal no painel",
            "Desgaste mínimo detectado nos dentes da engrenagem",
            "Vibração dentro do limite mas com tendência crescente",
        ],
    },
    "eletrico": {
        "critico": [
            "Curto-circuito detectado no painel elétrico da subestação",
            "Falha total no sistema de proteção do transformador",
            "Sobrecarga crítica no motor de 2000kW da planta",
            "Arco elétrico detectado no quadro de distribuição",
            "Falha no sistema de aterramento da área de britagem",
        ],
        "alto": [
            "Sobrecarga no inversor de frequência do motor 04",
            "Temperatura elevada no transformador TR-02",
            "Falha na proteção de sobrecorrente do painel P07",
            "Tensão instável detectada no barramento principal",
            "Corrente assimétrica nas fases do motor da bomba",
        ],
        "medio": [
            "Variação de tensão acima do permitido no setor C",
            "Temperatura moderada no quadro de comandos elétricos",
            "Falha intermitente no relé de proteção R-14",
            "Corrente levemente desbalanceada no motor M-08",
            "Aquecimento moderado no cabo de alimentação",
        ],
        "baixo": [
            "Leve variação de tensão no circuito auxiliar",
            "Temperatura dentro do limite no quadro elétrico",
            "Pequena oscilação de corrente no motor secundário",
            "Ruído elétrico identificado no circuito de controle",
            "Variação mínima de frequência detectada",
        ],
    },
    "seguranca": {
        "critico": [
            "Detector de gás tóxico ativado na área de beneficiamento",
            "Acidente com vítima na operação de carregamento",
            "Risco de desabamento identificado na cava norte",
            "Vazamento de produto químico corrosivo no setor 4",
            "Trabalhador em área de risco sem equipamento de proteção",
        ],
        "alto": [
            "EPI inadequado detectado em operador de empilhadeira",
            "Sinalização de área de risco danificada na mina",
            "Acesso não autorizado à área restrita de explosivos",
            "Falha no sistema de bloqueio e etiquetagem LOTO",
            "Operador sem habilitação em equipamento pesado",
        ],
        "medio": [
            "EPI com prazo de validade vencido identificado",
            "Sinalização temporária ausente em área de manutenção",
            "Procedimento de segurança não seguido no turno noturno",
            "Registro de quase acidente na operação de içamento",
            "Equipamento de combate a incêndio vencido no setor B",
        ],
        "baixo": [
            "Leve desvio no procedimento de segurança documentado",
            "EPI com pequeno dano identificado em inspeção",
            "Sinalização temporária mal posicionada na área C",
            "Registro de comportamento inseguro em observação de campo",
            "Pequena irregularidade em checklist de segurança",
        ],
    },
    "ambiental": {
        "critico": [
            "Rompimento de dique de rejeitos detectado na barragem",
            "Vazamento crítico de efluente no córrego adjacente",
            "Emissão de poeira acima do limite legal na área urbana",
            "Contaminação do lençol freático confirmada no setor sul",
            "Derramamento de óleo diesel no rio próximo à mina",
        ],
        "alto": [
            "Nível de poeira acima do permitido na área de britagem",
            "Efluente fora dos parâmetros de pH no tanque de descarte",
            "Emissão de gases acima do limite no forno de pelotização",
            "Ruído acima do permitido pela legislação na área externa",
            "Turbidez elevada detectada no sistema de drenagem",
        ],
        "medio": [
            "Poeira moderadamente elevada detectada no setor leste",
            "pH do efluente ligeiramente fora do padrão permitido",
            "Emissão de ruído moderada registrada no turno noturno",
            "Nível de material particulado acima da média no pátio",
            "Pequeno acúmulo de resíduos sólidos em área inadequada",
        ],
        "baixo": [
            "Leve aumento no nível de poeira no pátio de estocagem",
            "Pequena variação no pH do sistema de tratamento",
            "Ruído levemente acima do padrão interno registrado",
            "Resíduo sólido em quantidade mínima fora do local correto",
            "Variação mínima na turbidez da água de processo",
        ],
    },
}

# ── Gera dataset ──────────────────────────────────────────────
rows = []
for categoria, severidades in alerts.items():
    for severidade, templates in severidades.items():
        for text in templates:
            # Gera variações leves de cada template
            for _ in range(10):
                variations = [
                    text,
                    text.lower(),
                    text + " — verificar imediatamente.",
                    text + " Acionado em inspeção de rotina.",
                    "ALERTA: " + text,
                ]
                rows.append({
                    "texto": random.choice(variations),
                    "categoria": categoria,
                    "severidade": severidade,
                })

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/alerts.csv", index=False)
print(f"✅ Dataset gerado: {df.shape[0]} alertas")
print(df["categoria"].value_counts())
print(df["severidade"].value_counts())