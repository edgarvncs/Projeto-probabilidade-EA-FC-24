import json
import numpy as np
import pandas as pd

CAMINHO_BRUTO = "dados/male_players.csv"
CAMINHO_TRATADO = "dados/jogadores_fc24_tratado.csv"
CAMINHO_LOG = "dados/log_tratamento.json"

COLUNAS_USADAS = [
    "player_id", "fifa_version", "short_name", "long_name", "dob",
    "player_positions", "overall", "potential", "value_eur", "wage_eur",
    "age", "height_cm", "weight_kg", "club_name", "league_name",
    "nationality_name", "preferred_foot", "weak_foot", "skill_moves",
    "pace", "shooting", "passing", "dribbling", "defending", "physic",
]

ATRIBUTOS = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]

GRUPOS = {
    "CB": "Defensor", "RB": "Defensor", "LB": "Defensor",
    "RWB": "Defensor", "LWB": "Defensor",
    "CDM": "Meio-campista", "CM": "Meio-campista", "CAM": "Meio-campista",
    "LM": "Meio-campista", "RM": "Meio-campista",
    "ST": "Atacante", "CF": "Atacante", "LW": "Atacante", "RW": "Atacante",
}


def contar_outliers_iqr(serie):
    q1 = serie.quantile(0.25)
    q3 = serie.quantile(0.75)
    iqr = q3 - q1
    limite_inf = q1 - 1.5 * iqr
    limite_sup = q3 + 1.5 * iqr
    return int(((serie < limite_inf) | (serie > limite_sup)).sum())


def tratar_dados(caminho_bruto=CAMINHO_BRUTO):
    log = {}

    dados = pd.read_csv(caminho_bruto, usecols=COLUNAS_USADAS, low_memory=False)
    log["linhas_arquivo_completo"] = int(len(dados))
    log["versoes_no_arquivo"] = int(dados["fifa_version"].nunique())

    dados["fifa_version"] = dados["fifa_version"].astype(int)
    dados = dados[dados["fifa_version"] == 24].copy()
    log["linhas_fc24"] = int(len(dados))

    dados["dob"] = pd.to_datetime(dados["dob"])
    dados["value_eur"] = dados["value_eur"].astype(float)
    dados["wage_eur"] = dados["wage_eur"].astype(float)

    log["nulos_antes"] = {c: int(v) for c, v in dados.isna().sum().items() if v > 0}

    log["duplicatas_player_id"] = int(dados.duplicated("player_id").sum())
    dados = dados.drop_duplicates("player_id")
    log["duplicatas_nome_nascimento_clube"] = int(
        dados.duplicated(["long_name", "dob", "club_name"]).sum()
    )

    dados["posicao_principal"] = (
        dados["player_positions"].str.split(",").str[0].str.strip()
    )
    log["distribuicao_posicao_principal"] = {
        k: int(v) for k, v in dados["posicao_principal"].value_counts().items()
    }

    goleiros = dados["posicao_principal"] == "GK"
    log["goleiros_removidos"] = int(goleiros.sum())
    log["nulos_atributos_goleiros"] = int(dados.loc[goleiros, ATRIBUTOS].isna().sum().sum())
    dados = dados[~goleiros].copy()
    log["nulos_atributos_apos_remover_goleiros"] = int(dados[ATRIBUTOS].isna().sum().sum())

    dados["grupo_posicao"] = dados["posicao_principal"].map(GRUPOS)
    log["posicoes_sem_grupo"] = int(dados["grupo_posicao"].isna().sum())
    dados = dados.dropna(subset=["grupo_posicao"])

    log["sem_clube"] = int(dados["club_name"].isna().sum())
    dados["club_name"] = dados["club_name"].fillna("Sem clube")
    dados["league_name"] = dados["league_name"].fillna("Sem liga")

    log["value_eur_nulos"] = int(dados["value_eur"].isna().sum())
    log["wage_eur_nulos"] = int(dados["wage_eur"].isna().sum())
    mediana_valor_por_overall = dados.groupby("overall")["value_eur"].transform("median")
    mediana_salario_por_overall = dados.groupby("overall")["wage_eur"].transform("median")
    dados["value_eur"] = dados["value_eur"].fillna(mediana_valor_por_overall)
    dados["wage_eur"] = dados["wage_eur"].fillna(mediana_salario_por_overall)
    dados["value_eur"] = dados["value_eur"].fillna(dados["value_eur"].median())
    dados["wage_eur"] = dados["wage_eur"].fillna(dados["wage_eur"].median())

    colunas_checagem = ATRIBUTOS + ["overall", "potential"]
    fora_faixa = ((dados[colunas_checagem] < 0) | (dados[colunas_checagem] > 99)).sum().sum()
    log["valores_fora_da_faixa_0_99"] = int(fora_faixa)
    log["potential_menor_que_overall"] = int((dados["potential"] < dados["overall"]).sum())

    colunas_outlier = ["age", "height_cm", "weight_kg", "value_eur", "wage_eur"] + ATRIBUTOS
    log["outliers_iqr"] = {c: contar_outliers_iqr(dados[c]) for c in colunas_outlier}

    dados["imc"] = (dados["weight_kg"] / (dados["height_cm"] / 100) ** 2).round(2)
    dados["log_valor"] = np.log10(dados["value_eur"])

    dados = dados.drop(columns=["fifa_version", "player_positions"])
    dados = dados.reset_index(drop=True)

    log["linhas_finais"] = int(len(dados))
    log["distribuicao_classes"] = {
        k: int(v) for k, v in dados["grupo_posicao"].value_counts().items()
    }
    return dados, log


if __name__ == "__main__":
    tratados, registro = tratar_dados()
    tratados.to_csv(CAMINHO_TRATADO, index=False)
    with open(CAMINHO_LOG, "w", encoding="utf-8") as arquivo:
        json.dump(registro, arquivo, ensure_ascii=False, indent=2)
    print(json.dumps(registro, ensure_ascii=False, indent=2))
    print("Arquivo salvo:", CAMINHO_TRATADO, tratados.shape)
