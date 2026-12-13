"""Caixas do detector e transcrições do visor, lidas de GRIDVISION_DADOS (fora do Git).

exportar_rotulos() grava em rotulos/ só o que pode ser versionado: nome da foto, caixas e situação do visor.
A leitura transcrita é dado do cliente e não sai de GRIDVISION_DADOS."""
import csv
import json
import re
import shutil

import cv2
import pandas as pd

from config import DADOS, DADOS_GV, ROTULOS, SAIDA, conjunto_da_foto, pasta_da_foto

CLASSES = ["medidor", "placa", "visor"]
FUNCOES = ("03", "01", "02", "24", "88")  # códigos de função mostrados à esquerda da leitura


def caixas():
    """Uma linha por caixa, em fração da foto (cx, cy, w, h); foto sem medidor tem classe vazia.
    300 fotos do piloto (caixas à mão) + 200 da avaliação (caixas do detector v0 corrigidas à mão)."""
    linhas = []
    for txt in sorted((DADOS_GV / "detector_v0" / "labels").glob("*/*.txt")):
        conteudo = txt.read_text().split("\n")
        validas = [l.split() for l in conteudo if l.strip()]
        for c, *b in validas:
            linhas.append((txt.stem + ".jpg", "piloto", CLASSES[int(c)], *map(float, b)))
        if not validas:
            linhas.append((txt.stem + ".jpg", "piloto", "", None, None, None, None))
    for t in json.load(open(DADOS_GV / "avaliacao" / "avaliacao.json", encoding="utf-8")):
        foto = re.search(r"(PSP_\w+\.jpg)", t["data"]["image"]).group(1)
        a = [x for x in t["annotations"] if not x.get("was_cancelled")][-1]
        bs = [r["value"] for r in a["result"] if r["type"] == "rectanglelabels"]
        for v in bs:
            w, h = v["width"] / 100, v["height"] / 100
            linhas.append((foto, "avaliacao", v["rectanglelabels"][0], v["x"] / 100 + w / 2, v["y"] / 100 + h / 2, w, h))
        if not bs:
            linhas.append((foto, "avaliacao", "", None, None, None, None))
    d = pd.DataFrame(linhas, columns=["nome_arquivo", "origem", "classe", "cx", "cy", "w", "h"])
    d["conjunto"] = d.nome_arquivo.map(conjunto_da_foto)
    return d


def montar_yolo(d):
    """Copia as fotos e grava os .txt no formato YOLO. Devolve o caminho do dataset.yaml."""
    raiz = SAIDA / "detector"
    shutil.rmtree(raiz / "images", ignore_errors=True)
    shutil.rmtree(raiz / "labels", ignore_errors=True)
    for (foto, conj), g in d.groupby(["nome_arquivo", "conjunto"]):
        for sub in ("images", "labels"):
            (raiz / sub / conj).mkdir(parents=True, exist_ok=True)
        shutil.copy(DADOS / pasta_da_foto(foto) / foto, raiz / "images" / conj / foto)
        linhas = [f"{CLASSES.index(r.classe)} {r.cx:.6f} {r.cy:.6f} {r.w:.6f} {r.h:.6f}" for r in g.itertuples() if r.classe]
        (raiz / "labels" / conj / foto.replace(".jpg", ".txt")).write_text("\n".join(linhas))
    nomes = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (raiz / "dataset.yaml").write_text(
        f"path: {raiz.as_posix()}\ntrain: images/treino\nval: images/validacao\nnames:\n{nomes}\n")
    return raiz / "dataset.yaml"


def transcricoes():
    """Transcrição manual do visor: nome, conjunto, situação, texto ('03 007237') e o texto do OCR pronto."""
    pred = json.load(open(DADOS_GV / "transcricao" / "predicoes.json", encoding="utf-8"))
    linhas = []
    for o in json.load(open(DADOS_GV / "transcricao" / "export_20261120.json", encoding="utf-8")):
        val = {x["from_name"]: x["value"] for x in o["result"] if x["from_name"] in ("situacao", "texto")}
        sit = val.get("situacao", {}).get("choices", [""])[0]
        grupos = val.get("texto", {}).get("text", [""])[0].split()
        valido = sit.startswith("leg") and 1 <= len(grupos) <= 2 and all(g.isdigit() for g in grupos)
        p = pred.get(o["nome"] + ".png", "")
        linhas.append((o["nome"] + ".jpg", o["conjunto"], sit, " ".join(grupos) if valido else None,
                       p["texto"] if isinstance(p, dict) else p))
    d = pd.DataFrame(linhas, columns=["nome_arquivo", "conjunto_antigo", "situacao", "texto", "ocr"])
    d["conjunto"] = d.nome_arquivo.map(conjunto_da_foto)
    return d


def recorte_v0(nome, conjunto_antigo):
    """Recorte do visor salvo em 18/10 (detector v0), em cinza e na resolução original."""
    p = DADOS_GV / "leitor_digitos" / "recortes" / conjunto_antigo / nome.replace(".jpg", ".png")
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def separar_funcao(visivel, leitura):
    """'03007237' com leitura 7237 -> '03 007237': os pseudo-rótulos não separam a função."""
    resto, alvo = visivel[2:], leitura.lstrip("0")
    return f"{visivel[:2]} {resto}" if visivel[:2] in FUNCOES and len(resto) >= 4 and resto.endswith(alvo) else visivel


def pseudo_rotulos():
    """Recortes em que o OCR pronto leu exatamente a leitura do CSV (pseudo_rotulos.py do GridVision)."""
    base = DADOS_GV / "leitor_digitos"
    lei = {r["arquivo"].replace(".jpg", ""): r["leitura"]
           for r in csv.DictReader(open(base / "recortes.csv", encoding="utf-8"))}
    linhas = [(r["arquivo"].replace(".png", ".jpg"), separar_funcao(r["rotulo"], lei[r["arquivo"].replace(".png", "")]))
              for r in csv.DictReader(open(base / "pseudo_treino.csv", encoding="utf-8"))]
    d = pd.DataFrame(linhas, columns=["nome_arquivo", "texto"])
    d["conjunto"] = d.nome_arquivo.map(conjunto_da_foto)
    return d


def exportar_rotulos():
    c = caixas()
    c.round(5).to_csv(ROTULOS / "caixas.csv", index=False)
    t = transcricoes()
    t[["nome_arquivo", "conjunto", "situacao"]].to_csv(ROTULOS / "visor_situacao.csv", index=False)
    return c, t


assert separar_funcao("03007237", "7237") == "03 007237"
assert separar_funcao("0372", "372") == "0372" and separar_funcao("017413", "17413") == "017413"
