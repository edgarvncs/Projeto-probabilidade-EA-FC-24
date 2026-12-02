import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from bayes import BayesIngenuo

SEMENTE = 42
CLASSES = ["Atacante", "Defensor", "Meio-campista"]


def dividir_treino_teste(dados, atributos, alvo="grupo_posicao"):
    X = dados[atributos]
    y = dados[alvo]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMENTE)


def escolher_profundidade(X_treino, y_treino, profundidades=range(2, 16)):
    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    resultados = {}
    for profundidade in profundidades:
        arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=SEMENTE)
        notas = cross_val_score(arvore, X_treino, y_treino, cv=validacao, scoring="accuracy")
        resultados[profundidade] = notas.mean()
    melhor = max(resultados, key=resultados.get)
    return melhor, resultados


def escolher_k(X_treino_padronizado, y_treino, valores_k=range(1, 32, 2)):
    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    resultados = {}
    for k in valores_k:
        knn = KNeighborsClassifier(n_neighbors=k)
        notas = cross_val_score(knn, X_treino_padronizado, y_treino, cv=validacao, scoring="accuracy")
        resultados[k] = notas.mean()
    melhor = max(resultados, key=resultados.get)
    return melhor, resultados


def metricas(y_real, y_previsto, classes=CLASSES):
    return {
        "acuracia": accuracy_score(y_real, y_previsto),
        "precisao_macro": precision_score(y_real, y_previsto, average="macro"),
        "recall_macro": recall_score(y_real, y_previsto, average="macro"),
        "f1_macro": f1_score(y_real, y_previsto, average="macro"),
        "matriz_confusao": confusion_matrix(y_real, y_previsto, labels=classes),
        "relatorio": classification_report(y_real, y_previsto, labels=classes, output_dict=True),
    }


def treinar_tudo(dados, atributos, numero_faixas=5):
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(dados, atributos)

    bayes = BayesIngenuo(atributos, numero_faixas=numero_faixas).treinar(X_treino, y_treino)

    padronizador = StandardScaler().fit(X_treino)
    X_treino_pad = padronizador.transform(X_treino)
    X_teste_pad = padronizador.transform(X_teste)

    profundidade, curva_arvore = escolher_profundidade(X_treino, y_treino)
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=SEMENTE)
    arvore.fit(X_treino, y_treino)

    k, curva_knn = escolher_k(X_treino_pad, y_treino)
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_treino_pad, y_treino)

    previsoes = {
        "Bayes (manual)": bayes.prever(X_teste),
        "Árvore de Decisão": arvore.predict(X_teste),
        "KNN": knn.predict(X_teste_pad),
    }
    resultados = {nome: metricas(y_teste, prev) for nome, prev in previsoes.items()}

    return {
        "bayes": bayes,
        "arvore": arvore,
        "knn": knn,
        "padronizador": padronizador,
        "profundidade": profundidade,
        "k": k,
        "curva_arvore": curva_arvore,
        "curva_knn": curva_knn,
        "X_treino": X_treino,
        "X_teste": X_teste,
        "y_treino": y_treino,
        "y_teste": y_teste,
        "previsoes": previsoes,
        "resultados": resultados,
    }


def probabilidades_dos_tres_metodos(modelos, entrada, atributos):
    linha = pd.DataFrame([entrada], columns=atributos)
    bayes = modelos["bayes"].probabilidades(linha.iloc[0])
    p_arvore = modelos["arvore"].predict_proba(linha)[0]
    p_knn = modelos["knn"].predict_proba(modelos["padronizador"].transform(linha))[0]
    classes_arvore = list(modelos["arvore"].classes_)
    classes_knn = list(modelos["knn"].classes_)
    return {
        "Bayes (manual)": {c: float(bayes[c]) for c in CLASSES},
        "Árvore de Decisão": {c: float(p_arvore[classes_arvore.index(c)]) for c in CLASSES},
        "KNN": {c: float(p_knn[classes_knn.index(c)]) for c in CLASSES},
    }
