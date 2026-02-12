# save_instance.py
import json
import os
from datetime import datetime

from src.model.data_gen import generate_instance

def instance_to_dict(inst):
    """
    Converte uma Instance (data_gen.py) para dicionário serializável em JSON.
    Esta função NÃO grava arquivo, apenas transforma os dados.
    """
    return {
        "dias": inst.D,
        "horarios": inst.H,
        "professores": inst.teachers,
        "tipos_sala": inst.room_types,
        "capacidade_sala": inst.room_capacity,

        "disciplinas": [
            {
                "m": d.m,
                "curso": d.course,
                "periodo": d.period,
                "professor": d.teacher,
                "tipo_sala": d.room_type,
                "creditos": d.credits,
                "Hm": list(d.Hm)
            }
            for d in inst.disciplines.values()
        ]
    }


def save_instance_json(inst, *, folder: str, filename: str, meta: dict | None = None) -> str:
    """
    Salva uma instância em JSON de forma padronizada.

    Parâmetros:
    - inst: Instance
    - folder: pasta destino
    - filename: nome do arquivo
    - meta: dicionário opcional com metadados (seed, origem, parâmetros)

    Retorna:
    - caminho completo do arquivo salvo
    """
    os.makedirs(folder, exist_ok=True)

    data = {
        **(meta or {}),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **instance_to_dict(inst)
    }

    path = os.path.join(folder, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return path
