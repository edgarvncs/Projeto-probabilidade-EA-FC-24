import numpy as np
import pandas as pd


def calcular_limites_faixas(treino, atributos, numero_faixas):
    limites = {}
    for atributo in atributos:
        quantis = np.linspace(0, 1, numero_faixas + 1)[1:-1]
        cortes = treino[atributo].quantile(quantis).unique()
        limites[atributo] = [-np.inf] + sorted(cortes.tolist()) + [np.inf]
    return limites


def rotular_faixa(valor, limites_do_atributo):
    for indice in range(len(limites_do_atributo) - 1):
        if limites_do_atributo[indice] < valor <= limites_do_atributo[indice + 1]:
            return indice
    return 0


def discretizar(tabela, atributos, limites):
    saida = pd.DataFrame(index=tabela.index)
    for atributo in atributos:
        saida[atributo] = pd.cut(
            tabela[atributo],
            bins=limites[atributo],
            labels=False,
        ).astype(int)
    return saida


class BayesIngenuo:
    def __init__(self, atributos, numero_faixas=5, laplace=1.0):
        self.atributos = atributos
        self.numero_faixas = numero_faixas
        self.laplace = laplace

    def treinar(self, treino, alvo):
        self.limites = calcular_limites_faixas(treino, self.atributos, self.numero_faixas)
        faixas = discretizar(treino, self.atributos, self.limites)
        self.classes = sorted(alvo.unique())
        total = len(alvo)

        self.priori = {}
        for classe in self.classes:
            self.priori[classe] = (alvo == classe).sum() / total

        self.verossimilhanca = {}
        for classe in self.classes:
            self.verossimilhanca[classe] = {}
            faixas_da_classe = faixas[alvo == classe]
            n_classe = len(faixas_da_classe)
            for atributo in self.atributos:
                k = len(self.limites[atributo]) - 1
                contagem = faixas_da_classe[atributo].value_counts()
                probabilidades = []
                for faixa in range(k):
                    ocorrencias = contagem.get(faixa, 0)
                    p = (ocorrencias + self.laplace) / (n_classe + self.laplace * k)
                    probabilidades.append(p)
                self.verossimilhanca[classe][atributo] = probabilidades
        return self

    def faixa_do_valor(self, atributo, valor):
        return rotular_faixa(valor, self.limites[atributo])

    def posteriori_detalhada(self, entrada):
        faixas = {a: self.faixa_do_valor(a, entrada[a]) for a in self.atributos}
        pontuacao = {}
        for classe in self.classes:
            log_pontuacao = np.log(self.priori[classe])
            for atributo in self.atributos:
                log_pontuacao += np.log(self.verossimilhanca[classe][atributo][faixas[atributo]])
            pontuacao[classe] = log_pontuacao
        maior = max(pontuacao.values())
        numeradores = {c: np.exp(pontuacao[c] - maior) for c in self.classes}
        evidencia = sum(numeradores.values())
        posteriori = {c: numeradores[c] / evidencia for c in self.classes}
        return posteriori, faixas

    def probabilidades(self, entrada):
        posteriori, _ = self.posteriori_detalhada(entrada)
        return posteriori

    def prever(self, tabela):
        previsoes = []
        for _, linha in tabela.iterrows():
            posteriori = self.probabilidades(linha)
            previsoes.append(max(posteriori, key=posteriori.get))
        return np.array(previsoes)

    def prever_probabilidades(self, tabela):
        linhas = []
        for _, linha in tabela.iterrows():
            posteriori = self.probabilidades(linha)
            linhas.append([posteriori[c] for c in self.classes])
        return np.array(linhas)

    def descrever_faixa(self, atributo, faixa):
        limites = self.limites[atributo]
        inferior, superior = limites[faixa], limites[faixa + 1]
        if np.isinf(inferior):
            return f"até {superior:.0f}"
        if np.isinf(superior):
            return f"acima de {inferior:.0f}"
        return f"{inferior + 1:.0f} a {superior:.0f}"
