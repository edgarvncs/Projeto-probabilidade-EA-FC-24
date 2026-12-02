import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from tratamento import ATRIBUTOS, CAMINHO_TRATADO
from modelos import treinar_tudo, CLASSES
from sklearn.naive_bayes import CategoricalNB
from bayes import discretizar, BayesIngenuo
from sklearn.metrics import accuracy_score

NOMES = {
    "pace": "Ritmo", "shooting": "Finalização", "passing": "Passe",
    "dribbling": "Drible", "defending": "Defesa", "physic": "Físico",
}
CORES = {"Atacante": "#d1495b", "Defensor": "#2e6f95", "Meio-campista": "#edae49"}
PASTA = "figuras/"

sns.set_theme(style="whitegrid")
dados = pd.read_csv(CAMINHO_TRATADO)
resumo = {}

contagem = dados["grupo_posicao"].value_counts()
fig, eixo = plt.subplots(figsize=(6, 3.6))
eixo.bar(contagem.index, contagem.values, color=[CORES[c] for c in contagem.index])
for i, v in enumerate(contagem.values):
    eixo.text(i, v + 80, f"{v} ({v / len(dados):.1%})", ha="center")
eixo.set_title("Jogadores por grupo de posição")
eixo.set_ylabel("Quantidade de jogadores")
fig.tight_layout(); fig.savefig(PASTA + "fig1_classes.png", dpi=160); plt.close(fig)
resumo["proporcao_classes"] = {c: float(v / len(dados)) for c, v in contagem.items()}

longo = dados.melt(id_vars="grupo_posicao", value_vars=ATRIBUTOS, var_name="atributo", value_name="valor")
longo["atributo"] = longo["atributo"].map(NOMES)
fig, eixo = plt.subplots(figsize=(9, 4.6))
sns.boxplot(data=longo, x="atributo", y="valor", hue="grupo_posicao", palette=CORES, hue_order=CLASSES, ax=eixo, fliersize=1.5)
eixo.set_title("Distribuição dos atributos por grupo de posição")
eixo.set_xlabel(""); eixo.set_ylabel("Nota do atributo"); eixo.legend(title="", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(); fig.savefig(PASTA + "fig2_boxplot.png", dpi=160); plt.close(fig)

medias = dados.groupby("grupo_posicao")[ATRIBUTOS].mean().round(1)
resumo["medias_por_grupo"] = medias.to_dict(orient="index")
fig, eixo = plt.subplots(figsize=(7, 2.8))
sns.heatmap(medias.rename(columns=NOMES), annot=True, fmt=".1f", cmap="YlGnBu", ax=eixo, cbar=False)
eixo.set_title("Média de cada atributo por grupo de posição"); eixo.set_ylabel("")
fig.tight_layout(); fig.savefig(PASTA + "fig3_medias.png", dpi=160); plt.close(fig)

colunas_corr = ATRIBUTOS + ["overall", "age", "height_cm", "weight_kg"]
corr = dados[colunas_corr].corr()
fig, eixo = plt.subplots(figsize=(7.2, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=eixo, annot_kws={"size": 8})
eixo.set_title("Correlação de Pearson entre variáveis numéricas")
fig.tight_layout(); fig.savefig(PASTA + "fig4_correlacao.png", dpi=160); plt.close(fig)
resumo["correlacoes"] = {
    "shooting_defending": float(corr.loc["shooting", "defending"]),
    "pace_physic": float(corr.loc["pace", "physic"]),
    "passing_dribbling": float(corr.loc["passing", "dribbling"]),
    "defending_physic": float(corr.loc["defending", "physic"]),
    "dribbling_defending": float(corr.loc["dribbling", "defending"]),
    "height_pace": float(corr.loc["height_cm", "pace"]),
    "height_physic": float(corr.loc["height_cm", "physic"]),
    "weight_physic": float(corr.loc["weight_kg", "physic"]),
    "overall_passing": float(corr.loc["overall", "passing"]),
    "overall_age": float(corr.loc["overall", "age"]),
}

amostra = dados.sample(4000, random_state=42)
fig, eixo = plt.subplots(figsize=(6.5, 5))
for classe in CLASSES:
    parte = amostra[amostra["grupo_posicao"] == classe]
    eixo.scatter(parte["defending"], parte["shooting"], s=9, alpha=0.5, color=CORES[classe], label=classe)
eixo.set_title("Finalização x Defesa por grupo de posição (amostra de 4.000)")
eixo.set_xlabel("Defesa"); eixo.set_ylabel("Finalização"); eixo.legend()
fig.tight_layout(); fig.savefig(PASTA + "fig5_dispersao.png", dpi=160); plt.close(fig)

fig, eixo = plt.subplots(figsize=(7, 3.8))
for classe in CLASSES:
    sns.kdeplot(dados.loc[dados["grupo_posicao"] == classe, "age"], ax=eixo, color=CORES[classe], label=classe, fill=True, alpha=0.2)
eixo.set_title("Distribuição de idade por grupo de posição"); eixo.set_xlabel("Idade"); eixo.legend()
fig.tight_layout(); fig.savefig(PASTA + "fig6_idade.png", dpi=160); plt.close(fig)
resumo["idade_media_por_grupo"] = dados.groupby("grupo_posicao")["age"].mean().round(2).to_dict()
resumo["altura_media_por_grupo"] = dados.groupby("grupo_posicao")["height_cm"].mean().round(1).to_dict()
resumo["peso_medio_por_grupo"] = dados.groupby("grupo_posicao")["weight_kg"].mean().round(1).to_dict()
resumo["overall_medio_por_grupo"] = dados.groupby("grupo_posicao")["overall"].mean().round(2).to_dict()
resumo["valor_mediano_por_grupo"] = dados.groupby("grupo_posicao")["value_eur"].median().to_dict()

fig, eixos = plt.subplots(1, 2, figsize=(10, 3.8))
sns.histplot(dados["value_eur"], bins=60, ax=eixos[0], color="#555")
eixos[0].set_title("Valor de mercado (escala original)"); eixos[0].set_xlabel("Euros")
sns.histplot(dados["log_valor"], bins=40, ax=eixos[1], color="#2e6f95")
eixos[1].set_title("Valor de mercado (log10)"); eixos[1].set_xlabel("log10(euros)")
fig.tight_layout(); fig.savefig(PASTA + "fig7_valor_log.png", dpi=160); plt.close(fig)
resumo["assimetria_valor"] = float(dados["value_eur"].skew())
resumo["assimetria_log_valor"] = float(dados["log_valor"].skew())

modelos = treinar_tudo(dados, ATRIBUTOS)
bayes = modelos["bayes"]

nomes_metodos = list(modelos["resultados"].keys())
fig, eixo = plt.subplots(figsize=(7, 3.8))
largura = 0.25
nomes_metricas = [("acuracia", "Acurácia"), ("precisao_macro", "Precisão"), ("recall_macro", "Recall"), ("f1_macro", "F1")]
for i, (chave, rotulo) in enumerate(nomes_metricas):
    valores = [modelos["resultados"][n][chave] for n in nomes_metodos]
    posicoes = np.arange(len(nomes_metodos)) + (i - 1.5) * 0.2
    eixo.bar(posicoes, valores, width=0.2, label=rotulo)
eixo.set_xticks(range(len(nomes_metodos))); eixo.set_xticklabels(nomes_metodos)
eixo.set_ylim(0.6, 0.9); eixo.set_title("Métricas no conjunto de teste (macro)"); eixo.legend(ncol=4, loc="upper left")
fig.tight_layout(); fig.savefig(PASTA + "fig8_metricas.png", dpi=160); plt.close(fig)

fig, eixos = plt.subplots(1, 3, figsize=(12, 3.6))
for eixo, nome in zip(eixos, nomes_metodos):
    sns.heatmap(modelos["resultados"][nome]["matriz_confusao"], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Ata", "Def", "Mei"], yticklabels=["Ata", "Def", "Mei"], ax=eixo)
    eixo.set_title(nome); eixo.set_xlabel("Previsto"); eixo.set_ylabel("Real")
fig.tight_layout(); fig.savefig(PASTA + "fig9_matrizes.png", dpi=160); plt.close(fig)

fig, eixos = plt.subplots(1, 2, figsize=(10, 3.4))
eixos[0].plot(list(modelos["curva_arvore"].keys()), list(modelos["curva_arvore"].values()), marker="o")
eixos[0].set_title("Árvore: acurácia (validação cruzada) x profundidade"); eixos[0].set_xlabel("max_depth")
eixos[1].plot(list(modelos["curva_knn"].keys()), list(modelos["curva_knn"].values()), marker="o", color="#d1495b")
eixos[1].set_title("KNN: acurácia (validação cruzada) x k"); eixos[1].set_xlabel("k")
fig.tight_layout(); fig.savefig(PASTA + "fig10_hiperparametros.png", dpi=160); plt.close(fig)

resumo["metricas"] = {
    nome: {
        "acuracia": float(r["acuracia"]), "precisao_macro": float(r["precisao_macro"]),
        "recall_macro": float(r["recall_macro"]), "f1_macro": float(r["f1_macro"]),
        "matriz": r["matriz_confusao"].tolist(),
        "por_classe": {c: {k: float(r["relatorio"][c][k]) for k in ["precision", "recall", "f1-score", "support"]} for c in CLASSES},
    }
    for nome, r in modelos["resultados"].items()
}
resumo["profundidade_escolhida"] = int(modelos["profundidade"])
resumo["k_escolhido"] = int(modelos["k"])
resumo["tamanho_treino"] = int(len(modelos["X_treino"]))
resumo["tamanho_teste"] = int(len(modelos["X_teste"]))
resumo["priori"] = {c: float(v) for c, v in bayes.priori.items()}
resumo["limites_faixas"] = {a: [None if np.isinf(x) else float(x) for x in l] for a, l in bayes.limites.items()}
resumo["verossimilhanca"] = {c: {a: [float(p) for p in v] for a, v in d.items()} for c, d in bayes.verossimilhanca.items()}

faixas_treino = discretizar(modelos["X_treino"], ATRIBUTOS, bayes.limites)
faixas_teste = discretizar(modelos["X_teste"], ATRIBUTOS, bayes.limites)
nb_sklearn = CategoricalNB(alpha=1.0).fit(faixas_treino, modelos["y_treino"])
prev_sk = nb_sklearn.predict(faixas_teste)
resumo["validacao_sklearn"] = {
    "concordancia_previsoes": float((prev_sk == modelos["previsoes"]["Bayes (manual)"]).mean()),
    "acuracia_sklearn": float(accuracy_score(modelos["y_teste"], prev_sk)),
}

sensibilidade = {}
for n in [3, 4, 5, 6, 8, 10]:
    b = BayesIngenuo(ATRIBUTOS, numero_faixas=n).treinar(modelos["X_treino"], modelos["y_treino"])
    sensibilidade[n] = float(accuracy_score(modelos["y_teste"], b.prever(modelos["X_teste"])))
resumo["sensibilidade_faixas"] = sensibilidade

exemplos = {
    "Atacante típico": {"pace": 88, "shooting": 82, "passing": 70, "dribbling": 84, "defending": 30, "physic": 70},
    "Defensor típico": {"pace": 62, "shooting": 35, "passing": 55, "dribbling": 52, "defending": 74, "physic": 76},
    "Meio-campista típico": {"pace": 68, "shooting": 60, "passing": 74, "dribbling": 72, "defending": 62, "physic": 68},
}
from modelos import probabilidades_dos_tres_metodos
resumo["exemplos"] = {}
for nome, entrada in exemplos.items():
    resumo["exemplos"][nome] = {"entrada": entrada, "probabilidades": probabilidades_dos_tres_metodos(modelos, entrada, ATRIBUTOS)}

entrada_calc = {"pace": 90, "shooting": 85, "passing": 70, "dribbling": 85, "defending": 30, "physic": 70}
posteriori, faixas = bayes.posteriori_detalhada(entrada_calc)
resumo["calculo_manual"] = {
    "entrada": entrada_calc,
    "faixas": {a: [int(f), bayes.descrever_faixa(a, f)] for a, f in faixas.items()},
    "posteriori": {c: float(v) for c, v in posteriori.items()},
    "verossimilhancas": {c: {a: float(bayes.verossimilhanca[c][a][faixas[a]]) for a in ATRIBUTOS} for c in CLASSES},
}

erros_arvore = modelos["X_teste"].copy()
erros_arvore["real"] = modelos["y_teste"]
erros_arvore["previsto"] = modelos["previsoes"]["Árvore de Decisão"]
resumo["acertos_por_classe_arvore"] = {c: float((erros_arvore[erros_arvore.real == c].real == erros_arvore[erros_arvore.real == c].previsto).mean()) for c in CLASSES}

resumo["linhas_finais"] = int(len(dados))
with open("dados/resumo_resultados.json", "w", encoding="utf-8") as arquivo:
    json.dump(resumo, arquivo, ensure_ascii=False, indent=2)
print(json.dumps({k: resumo[k] for k in ["metricas", "validacao_sklearn", "sensibilidade_faixas", "correlacoes", "medias_por_grupo", "idade_media_por_grupo", "calculo_manual", "exemplos", "priori"]}, ensure_ascii=False, indent=1)[:6500])
