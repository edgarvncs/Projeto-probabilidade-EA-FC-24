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
└── relatorio/                     # Relatório técnico e declaração de uso de IA.

```
## Como executar

```bash
pip install -r requirements.txt
streamlit run app.py
```

O dashboard abre em http://localhost:8501. Para refazer o tratamento e as figuras (opcional, precisa do `male_players.csv` em `dados/`):

```bash
python src/tratamento.py
python src/gerar_resultados.py
```

## Metodologia

1. **Tratamento:** apenas a edição FC 24, remoção de goleiros (notas ausentes por construção), preenchimento de valor e salário pela mediana da mesma nota geral, análise de outliers pelo IQR (mantidos por serem jogadores reais) e criação do alvo, do IMC e do log10 do valor.
2. **Teorema de Bayes (manual):** priori por contagem, verossimilhança por contagem em 5 faixas com suavização de Laplace e posteriori normalizada.
3. **Algoritmos:** Árvore de Decisão e KNN, com hiperparâmetros escolhidos por validação cruzada no treino. Divisão treino/teste de 80/20, estratificada.

## Resultados (conjunto de teste, 3.261 jogadores)

| Método | Acurácia | Precisão (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Bayes (manual) | 73,4% | 73,8% | 74,0% | 73,8% |
| Árvore de Decisão (profundidade 7) | 81,2% | 82,3% | 79,9% | 80,8% |
| KNN (K = 29) | 82,9% | 83,7% | 81,9% | 82,6% |

## Limitações

- Os atributos são notas do jogo, não estatísticas oficiais.
- O alvo usa só a primeira posição listada de cada jogador.
- Goleiros foram excluídos e apenas a edição FC 24 foi usada.
- A avaliação usa uma única divisão treino/teste.

## Uso de IA generativa

A declaração está em `relatorio/Declaracao_Uso_IA.docx`.
