import json
import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, "src")

from tratamento import ATRIBUTOS, CAMINHO_TRATADO, CAMINHO_LOG
from modelos import CLASSES, treinar_tudo, probabilidades_dos_tres_metodos

st.set_page_config(page_title="EA FC 24 - Posição do jogador", layout="wide")

NOMES = {
    "pace": "Ritmo", "shooting": "Finalização", "passing": "Passe",
    "dribbling": "Drible", "defending": "Defesa", "physic": "Físico",
}
VARIAVEIS_EDA = {
    "Ritmo": "pace", "Finalização": "shooting", "Passe": "passing",
    "Drible": "dribbling", "Defesa": "defending", "Físico": "physic",
    "Nota geral": "overall", "Idade": "age", "Altura (cm)": "height_cm",
    "Peso (kg)": "weight_kg", "Valor de mercado (log10 €)": "log_valor",
}
CORES = {"Atacante": "#d1495b", "Defensor": "#2e6f95", "Meio-campista": "#edae49"}


@st.cache_data
def carregar_dados():
    return pd.read_csv(CAMINHO_TRATADO)


@st.cache_data
def carregar_log():
    with open(CAMINHO_LOG, encoding="utf-8") as arquivo:
        return json.load(arquivo)


@st.cache_resource
def treinar_modelos(dados):
    return treinar_tudo(dados, ATRIBUTOS)


def mostrar_grafico(figura, objetivo):
    st.plotly_chart(figura, use_container_width=True)
    st.caption("Objetivo analítico: " + objetivo)


if not os.path.exists(CAMINHO_TRATADO):
    st.error("Arquivo tratado não encontrado. Rode antes: python src/tratamento.py")
    st.stop()

dados = carregar_dados()
registro = carregar_log()

st.title("EA FC 24: qual é a posição de um jogador de linha?")
st.write(
    "Projeto de Análise de Dados e Probabilidade. A variável alvo é o grupo de posição "
    "(Defensor, Meio-campista ou Atacante), criada a partir da posição principal do jogador. "
    "Os dados são notas do jogo EA FC 24, e não estatísticas oficiais de partidas."
)

aba_dados, aba_classificacao = st.tabs(
    ["Seção 1 - Análise dos Dados", "Seção 2 - Classificação Probabilística"]
)

with aba_dados:
    st.sidebar.header("Filtros da Seção 1")
    grupos_escolhidos = st.sidebar.multiselect("Grupos de posição", CLASSES, default=CLASSES)
    faixa_overall = st.sidebar.slider("Nota geral (overall)", 40, 95, (40, 95))
    filtrados = dados[
        dados["grupo_posicao"].isin(grupos_escolhidos)
        & dados["overall"].between(faixa_overall[0], faixa_overall[1])
    ]
    st.sidebar.write(f"Jogadores no filtro: {len(filtrados)} de {len(dados)}")

    if len(filtrados) == 0:
        st.warning("Nenhum jogador com esses filtros.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jogadores (após tratamento)", len(dados))
    c2.metric("Linhas do arquivo original", f"{registro['linhas_arquivo_completo']:,}".replace(",", "."))
    c3.metric("Jogadores da edição FC 24", f"{registro['linhas_fc24']:,}".replace(",", "."))
    c4.metric("Goleiros removidos", registro["goleiros_removidos"])

    st.subheader("1. Qualidade dos dados e tratamento")
    nulos = pd.DataFrame(
        {"Coluna": list(registro["nulos_antes"].keys()), "Valores ausentes": list(registro["nulos_antes"].values())}
    )
    figura = px.bar(
        nulos.sort_values("Valores ausentes"), x="Valores ausentes", y="Coluna", orientation="h",
        title="Valores ausentes por coluna antes do tratamento (edição FC 24)",
    )
    mostrar_grafico(
        figura,
        "identificar onde há dados faltando para decidir o tratamento. Os seis atributos com 2.045 ausentes "
        "pertencem aos goleiros, por isso eles foram retirados.",
    )

    st.subheader("2. Distribuição da variável alvo")
    contagem = filtrados["grupo_posicao"].value_counts().reset_index()
    contagem.columns = ["Grupo de posição", "Jogadores"]
    figura = px.bar(
        contagem, x="Grupo de posição", y="Jogadores", color="Grupo de posição",
        color_discrete_map=CORES, text="Jogadores",
        title="Quantidade de jogadores por grupo de posição",
    )
    mostrar_grafico(
        figura,
        "verificar o equilíbrio entre as classes. Essas proporções são as probabilidades a priori P(C) do Teorema de Bayes.",
    )

    st.subheader("3. Distribuição dos atributos por grupo")
    escolhidos = st.multiselect("Atributos do boxplot", list(NOMES.values()), default=list(NOMES.values()))
    inverso = {v: k for k, v in NOMES.items()}
    if len(escolhidos) > 0:
        colunas = [inverso[n] for n in escolhidos]
        longo = filtrados.melt(id_vars="grupo_posicao", value_vars=colunas, var_name="atributo", value_name="valor")
        longo["atributo"] = longo["atributo"].map(NOMES)
        figura = px.box(
            longo, x="atributo", y="valor", color="grupo_posicao", color_discrete_map=CORES,
            title="Distribuição de cada atributo, separada por grupo de posição",
            labels={"atributo": "Atributo", "valor": "Nota", "grupo_posicao": "Grupo"},
        )
        mostrar_grafico(
            figura,
            "comparar mediana, dispersão e outliers entre as classes. Atributos com caixas bem separadas "
            "ajudam a distinguir as posições.",
        )

    st.subheader("4. Médias dos atributos por grupo")
    medias = filtrados.groupby("grupo_posicao")[ATRIBUTOS].mean().round(1).rename(columns=NOMES)
    figura = px.imshow(
        medias, text_auto=True, aspect="auto", color_continuous_scale="YlGnBu",
        title="Média de cada atributo por grupo de posição",
    )
    mostrar_grafico(
        figura,
        "resumir o perfil médio de cada grupo em uma única tabela colorida e comparar as classes de forma direta.",
    )

    st.subheader("5. Correlações entre variáveis")
    colunas_corr = ATRIBUTOS + ["overall", "age", "height_cm", "weight_kg"]
    correlacao = filtrados[colunas_corr].corr().round(2)
    correlacao.columns = [NOMES.get(c, c) for c in correlacao.columns]
    correlacao.index = [NOMES.get(c, c) for c in correlacao.index]
    figura = px.imshow(
        correlacao, text_auto=True, aspect="auto", zmin=-1, zmax=1,
        color_continuous_scale="RdBu_r", title="Correlação de Pearson entre as variáveis numéricas",
    )
    mostrar_grafico(
        figura,
        "encontrar relações lineares entre variáveis e detectar atributos redundantes, o que importa para "
        "a suposição de independência do Bayes ingênuo.",
    )

    st.subheader("6. Relação entre duas variáveis")
    col_x, col_y = st.columns(2)
    nome_x = col_x.selectbox("Eixo X", list(VARIAVEIS_EDA.keys()), index=4)
    nome_y = col_y.selectbox("Eixo Y", list(VARIAVEIS_EDA.keys()), index=1)
    amostra = filtrados.sample(min(len(filtrados), 4000), random_state=42)
    figura = px.scatter(
        amostra, x=VARIAVEIS_EDA[nome_x], y=VARIAVEIS_EDA[nome_y], color="grupo_posicao",
        color_discrete_map=CORES, opacity=0.5,
        title=f"{nome_y} x {nome_x} por grupo de posição (amostra de até 4.000 jogadores)",
        labels={VARIAVEIS_EDA[nome_x]: nome_x, VARIAVEIS_EDA[nome_y]: nome_y, "grupo_posicao": "Grupo"},
    )
    mostrar_grafico(
        figura,
        "ver se a combinação de duas variáveis separa as classes e como elas se sobrepõem. "
        "A sobreposição explica os erros de classificação.",
    )

    st.subheader("7. Distribuição de uma variável")
    nome_hist = st.selectbox("Variável do histograma", list(VARIAVEIS_EDA.keys()), index=7)
    figura = px.histogram(
        filtrados, x=VARIAVEIS_EDA[nome_hist], color="grupo_posicao", color_discrete_map=CORES,
        barmode="overlay", opacity=0.6, nbins=40,
        title=f"Histograma de {nome_hist} por grupo de posição",
        labels={VARIAVEIS_EDA[nome_hist]: nome_hist, "grupo_posicao": "Grupo"},
    )
    mostrar_grafico(
        figura,
        "observar a forma da distribuição (simetria, assimetria, picos) e se ela difere entre as classes.",
    )

    with st.expander("Resumo dos tratamentos aplicados"):
        tabela = pd.DataFrame(
            [
                ["Seleção da edição", f"Mantida só a FC 24 ({registro['linhas_fc24']} de {registro['linhas_arquivo_completo']} linhas)"],
                ["Conversão de tipos", "Versão para inteiro, data de nascimento para data"],
                ["Duplicatas", f"{registro['duplicatas_player_id']} por player_id"],
                ["Valores ausentes estruturais", f"{registro['goleiros_removidos']} goleiros removidos (6 atributos sem valor)"],
                ["Valores ausentes de mercado", "Valor e salário preenchidos com a mediana da mesma nota geral"],
                ["Sem clube", f"{registro['sem_clube']} jogadores rotulados como 'Sem clube'"],
                ["Outliers (IQR)", "Detectados e mantidos, pois são jogadores reais"],
                ["Engenharia de atributos", "Grupo de posição, IMC e log10 do valor de mercado"],
                ["Padronização", "Z-score para o KNN"],
                ["Discretização", "Faixas por quantis para o Bayes"],
            ],
            columns=["Tratamento", "Detalhe"],
        )
        st.table(tabela)

with aba_classificacao:
    with st.spinner("Treinando os modelos..."):
        modelos = treinar_modelos(dados)

    st.subheader("Informe os atributos de um jogador")
    jogadores_ref = dados.sort_values("overall", ascending=False).head(300).copy()
    jogadores_ref["rotulo"] = jogadores_ref["short_name"] + " (" + jogadores_ref["club_name"] + ")"
    opcoes = ["Inserir manualmente"] + jogadores_ref["rotulo"].tolist()
    escolha = st.selectbox("Carregar um jogador real (opcional)", opcoes)

    if escolha == "Inserir manualmente":
        padrao = {a: 60 for a in ATRIBUTOS}
        posicao_real = None
    else:
        linha_ref = jogadores_ref[jogadores_ref["rotulo"] == escolha].iloc[0]
        padrao = {a: int(linha_ref[a]) for a in ATRIBUTOS}
        posicao_real = linha_ref["grupo_posicao"]

    colunas_form = st.columns(3)
    entrada = {}
    for i, atributo in enumerate(ATRIBUTOS):
        entrada[atributo] = colunas_form[i % 3].slider(
            NOMES[atributo], 1, 99, padrao[atributo], key=f"{atributo}_{escolha}"
        )

    probabilidades = probabilidades_dos_tres_metodos(modelos, entrada, ATRIBUTOS)

    st.subheader("Resultado dos três métodos")
    colunas_res = st.columns(3)
    for coluna, (metodo, probs) in zip(colunas_res, probabilidades.items()):
        classe_prevista = max(probs, key=probs.get)
        coluna.metric(metodo, classe_prevista, f"{probs[classe_prevista]:.1%} de probabilidade")
    if posicao_real is not None:
        st.write(f"Grupo de posição real do jogador no jogo: {posicao_real}")

    tabela_prob = pd.DataFrame(
        [{"Método": m, "Classe": c, "Probabilidade": p} for m, probs in probabilidades.items() for c, p in probs.items()]
    )
    figura = px.bar(
        tabela_prob, x="Classe", y="Probabilidade", color="Método", barmode="group", text_auto=".1%",
        title="Probabilidade de cada classe segundo cada método para o jogador informado",
    )
    figura.update_yaxes(tickformat=".0%", range=[0, 1])
    mostrar_grafico(
        figura,
        "comparar visualmente se os três métodos concordam e o quão confiantes estão. "
        "A probabilidade da árvore e do KNN vem da proporção de vizinhos ou da folha, não de um cálculo bayesiano.",
    )

    with st.expander("Como o Teorema de Bayes chegou a esse resultado"):
        bayes = modelos["bayes"]
        posteriori, faixas = bayes.posteriori_detalhada(entrada)
        st.write("Fórmula: P(C | X) = P(C) x P(x1|C) x ... x P(x6|C) / P(X), com suavização de Laplace.")
        linhas = []
        for classe in CLASSES:
            linha = {"Classe": classe, "Priori P(C)": round(bayes.priori[classe], 4)}
            produto = bayes.priori[classe]
            for atributo in ATRIBUTOS:
                p = bayes.verossimilhanca[classe][atributo][faixas[atributo]]
                linha[f"P({NOMES[atributo]}|C)"] = round(p, 4)
                produto = produto * p
            linha["Numerador"] = produto
            linha["Posteriori P(C|X)"] = round(posteriori[classe], 4)
            linhas.append(linha)
        st.dataframe(pd.DataFrame(linhas), use_container_width=True)
        faixas_texto = pd.DataFrame(
            [
                {"Atributo": NOMES[a], "Valor": entrada[a], "Faixa": bayes.descrever_faixa(a, faixas[a])}
                for a in ATRIBUTOS
            ]
        )
        st.table(faixas_texto)
        st.write(
            "O numerador é o produto da priori pelas verossimilhanças. A evidência P(X) é a soma dos três "
            "numeradores, e dividir por ela faz as posterioris somarem 1."
        )

    st.subheader("Desempenho dos métodos no conjunto de teste")
    linhas_metricas = []
    for nome, r in modelos["resultados"].items():
        linhas_metricas.append(
            {
                "Método": nome, "Acurácia": r["acuracia"], "Precisão (macro)": r["precisao_macro"],
                "Recall (macro)": r["recall_macro"], "F1 (macro)": r["f1_macro"],
            }
        )
    tabela_metricas = pd.DataFrame(linhas_metricas)
    longo_metricas = tabela_metricas.melt(id_vars="Método", var_name="Métrica", value_name="Valor")
    figura = px.bar(
        longo_metricas, x="Métrica", y="Valor", color="Método", barmode="group", text_auto=".3f",
        title="Métricas de desempenho dos três métodos (20% dos jogadores reservados para teste)",
    )
    figura.update_yaxes(range=[0.6, 0.9])
    mostrar_grafico(
        figura,
        "comparar a qualidade global dos métodos em dados que eles não viram durante o treino. "
        "O eixo Y começa em 0,6 para destacar as diferenças.",
    )
    st.write(
        f"Treino: {len(modelos['X_treino'])} jogadores. Teste: {len(modelos['X_teste'])} jogadores. "
        f"Profundidade da árvore: {modelos['profundidade']}. Valor de k do KNN: {modelos['k']}."
    )

    metodo_matriz = st.selectbox("Matriz de confusão do método", list(modelos["resultados"].keys()))
    matriz = pd.DataFrame(
        modelos["resultados"][metodo_matriz]["matriz_confusao"],
        index=[f"Real: {c}" for c in CLASSES], columns=[f"Previsto: {c}" for c in CLASSES],
    )
    figura = px.imshow(
        matriz, text_auto=True, aspect="auto", color_continuous_scale="Blues",
        title=f"Matriz de confusão - {metodo_matriz}",
    )
    mostrar_grafico(
        figura,
        "identificar quais classes o método confunde. A diagonal são os acertos e o restante são os erros.",
    )

    st.info(
        "Limitações: os atributos são notas do jogo, calculadas pelos criadores do EA FC, e não medições "
        "oficiais. O modelo reconhece o perfil de atributos típico de cada grupo e não prevê o desempenho real."
    )
