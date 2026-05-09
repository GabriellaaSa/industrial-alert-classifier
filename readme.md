# Industrial Alert Classifier — NLP + Agente de Monitoramento

Projeto de classificação inteligente de alertas industriais com NLP e agente autônomo de monitoramento em tempo real, aplicado ao contexto de mineração e energia.

## Como funciona
Textos de alertas industriais em linguagem natural são classificados automaticamente em **categoria** e **severidade** usando embeddings multilíngues (Sentence-Transformers). Um agente autônomo simula a chegada de alertas em tempo real, salva logs automáticos e dispara e-mails para alertas críticos.

## Resultados
- **99,4% de acurácia** na classificação de categoria
- **100% de acurácia** na classificação de severidade
- Zero erros na classe crítica — a mais importante operacionalmente

## Categorias e Severidades
**Categorias:** Mecânico · Elétrico · Segurança · Ambiental

**Severidades:** Crítico · Alto · Médio · Baixo

## Agente Autônomo
- Simula chegada de alertas a cada 5 segundos
- Classifica automaticamente categoria e severidade
- Salva log CSV com timestamp e ação recomendada
- Envia e-mail automático para alertas críticos

## Dataset
- 800 alertas sintéticos realistas em português
- Inspirados em operações reais de mineração (Vale) e energia (Petrobras)
- Gerados com templates variados por categoria e severidade

## Estrutura
```
industrial-alert-classifier/
├── data/
│   ├── alerts.csv              # Dataset gerado
│   ├── alerts_clean.csv        # Dataset pré-processado
│   └── embeddings.npy          # Embeddings gerados
├── src/
│   ├── generate_data.py        # Geração dos alertas sintéticos
│   ├── preprocessing.py        # Limpeza + embeddings
│   ├── model.py                # Treinamento dos classificadores
│   ├── predict.py              # Interface interativa no terminal
│   └── agent.py                # Agente autônomo de monitoramento
├── outputs/
│   ├── plots/                  # Matrizes de confusão e word clouds
│   ├── clf_categoria.pkl       # Modelo de categoria salvo
│   ├── clf_severidade.pkl      # Modelo de severidade salvo
│   ├── sentence_model.pkl      # Sentence Transformer salvo
│   └── log_alertas.csv         # Log gerado pelo agente
├── requirements.txt
└── README.md
```

##  Como rodar
```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py      # Gera os alertas
python src/preprocessing.py      # Gera embeddings
python src/model.py              # Treina os modelos
python src/predict.py            # Interface interativa
python src/agent.py              # Agente de monitoramento
```

##  Configuração do agente (agent.py)
```python
EMAIL_REMETENTE    = "seuemail@gmail.com"
SENHA_APP          = "senha de app do Gmail (16 caracteres)"
EMAIL_DESTINATARIO = "destinatario@gmail.com"
```

##  Tecnologias
Python · Sentence-Transformers · Scikit-learn · Pandas · Matplotlib · WordCloud · SMTPLIB