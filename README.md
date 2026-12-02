# Projeto-probabilidade-EA-FC-24



# Classificação de Posição de Jogadores — EA FC 24

Projeto da disciplina **Probabilidade Estatística Experimental**. A partir de seis atributos de jogadores de linha (`pace`, `shooting`, `passing`, `dribbling`, `defending` e `physic`), o sistema estima o grupo de posição (**Defensor**, **Meio-campista** ou **Atacante**) utilizando o **Teorema de Bayes** (implementado manualmente), **Árvore de Decisão** e **KNN**, com visualização interativa em Streamlit.

## Integrantes

- Edgar Vinícius Teixeira Teófilo
- Matheus Lima de Sá


## Dataset

- **Fonte:** [EA Sports FC 24 Complete Player Dataset (Kaggle)](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset)
- **Recorte:** jogadores de linha da edição EA FC 24 (16.305 registros extraídos de `male_players.csv`).
- A base tratada (`dados/jogadores_fc24_tratado.csv`) já está no repositório. Caso queira refazer o tratamento do zero, baixe o `male_players.csv` original e salve na pasta `dados/`.

## Estrutura

```text
├── app.py                         # Dashboard interativo (Streamlit)
├── requirements.txt               # Dependências do projeto
├── src/
│   ├── tratamento.py              # Limpeza e engenharia de atributos
│   ├── bayes.py                   # Implementação manual do Teorema de Bayes
│   ├── modelos.py                 # Treinamento e avaliação (Bayes, Árvore e KNN)
│   └── gerar_resultados.py        # Geração das figuras e métricas do relatório
├── dados/                         # Base tratada e logs em JSON
├── figuras/                       # Gráficos gerados para o relatório
└── relatorio/                     # Relatório técnico e declaração de uso de IA
