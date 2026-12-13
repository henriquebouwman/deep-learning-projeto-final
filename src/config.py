"""Caminhos (fora do Git) e partição por lote, igual para as três redes."""
import os
from pathlib import Path

DADOS = Path(os.environ.get(
    "DADOS_NEOENERGIA",
    r"C:\Users\joaop\Downloads\Base de Dados Neoenergia PE\Base de Dados Neoenergia PE",
))
# Anotações do Label Studio, recortes do visor e yolo11n.pt; os pesos treinados também saem aqui.
DADOS_GV = Path(os.environ.get("GRIDVISION_DADOS", Path.home() / "gridvision_dados"))
SAIDA = DADOS_GV / "projeto_final_dl"
LOTES = {  # pasta -> rótulo do lote
    "PSP_EXTRATLEITIMPL_200526_0352": "2026-05-20",
    "PSP_EXTRATLEITIMPL_210526_0335": "2026-05-21",
    "PSP_EXTRATLEITIMPL_220526_0408": "2026-05-22",
    "PSP_EXTRATLEITIMPL_030726_0121": "2026-07-03",
}
PARTICAO = {"2026-05-20": "treino", "2026-05-21": "treino",
            "2026-05-22": "validacao", "2026-07-03": "teste"}
RAIZ_LAB = Path(__file__).resolve().parents[1]
ROTULOS = RAIZ_LAB / "rotulos"


def pasta_da_foto(nome):
    """PSP_EXTRATLEITIMPL_200526_0352_<id>_000.jpg -> pasta do lote."""
    return "_".join(nome.split("_")[:4])


def conjunto_da_foto(nome):
    return PARTICAO[LOTES[pasta_da_foto(nome)]]
