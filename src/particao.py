"""Prova numérica da partição por lote: nenhum id de leitura nem número de medidor em dois conjuntos.
Confere os rótulos de cada rede e a base inteira. Saída: rotulos/particao.csv. Uso: python src/particao.py"""
import re

import pandas as pd

from config import DADOS, LOTES, PARTICAO, ROTULOS
from dados import pseudo_rotulos


def base():
    """Uma linha por (foto, medidor) do CSV do cliente; 'A/B' = dois medidores na mesma foto."""
    linhas = []
    for pasta, lote in LOTES.items():
        d = pd.read_csv(next((DADOS / pasta).glob("BaseExtracao_*.csv")), sep=";", encoding="latin1", dtype=str)
        d = d[d["Foto do medidor"].notna() & (d["Foto do medidor"] != "NA")]
        for f, n, l in zip(d["Foto do medidor"], d["Numero do medidor"], d["Posicao do medidor lida"]):
            linhas += [(f, re.sub(r"_\d{3}\.jpg$", "", f), m.strip(), l, PARTICAO[lote]) for m in n.split("/")]
    return pd.DataFrame(linhas, columns=["foto", "id_leitura", "medidor", "leitura", "conjunto"])


def conferir(b):
    def ler(f):
        return set(pd.read_csv(ROTULOS / f).nome_arquivo)
    universos = {"triagem": ler("rotulos.csv"), "detector": ler("caixas.csv"),
                 "leitor (transcritos + pseudo)": ler("visor_situacao.csv") | set(pseudo_rotulos().nome_arquivo),
                 "base inteira": set(b.foto)}
    res = []
    for nome, fotos in universos.items():
        d = b[b.foto.isin(fotos)]
        for chave in ("id_leitura", "medidor"):
            res.append((nome, len(fotos), d.foto.nunique(), chave, d[chave].nunique(),
                        int((d.groupby(chave).conjunto.nunique() > 1).sum())))
    return pd.DataFrame(res, columns=["universo", "fotos", "fotos_no_csv", "chave", "valores_distintos", "em_2_ou_mais_conjuntos"])


if __name__ == "__main__":
    tab = conferir(base())
    print(tab.to_string(index=False))
    tab.to_csv(ROTULOS / "particao.csv", index=False)
