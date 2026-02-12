# main.py
from copy import deepcopy
import os
import json
from datetime import datetime

from src.model.data_gen import generate_instance
from src.model.csp_solver import CSPSolverModel1, validate_solution, pretty_print_solution
from src.model.ac3 import apply_ac3_to_instance
from src.core.metrics import avg_domain_size
from src.core.diagnostics import attach_best_partial_capture, print_no_solution_diagnosis
from src.core.save_instance import save_instance_json
from src.core.pipelines import run_without_ac3, run_with_ac3


# ----------------------------------------------------
# Entrada principal (experimento demonstrativo)
# ----------------------------------------------------
def main():
    """
    Script de execução local para comparar:
    (1) backtracking puro
    (2) AC-3 + backtracking

    Saídas principais:
    - stats do solver (nós, backtracks, tempo)
    - impacto do AC-3 no tamanho médio do domínio
    - diagnóstico detalhado quando não há solução
    """
    print("Gerando instância...")

    # Parâmetros do gerador (data_gen.generate_instance)
    seed = 42
    domain_size_factor = 0.35
    teacher_days_available = 4

    inst = generate_instance(
        seed=seed,
        domain_size_factor=domain_size_factor,
        teacher_days_available=teacher_days_available
    )

    # Snapshot da instância para reprodutibilidade
    inst_path = save_instance_json(
                    inst,
                    folder="instancias_main",
                    filename=f"main_seed_{seed}_ds{domain_size_factor}_td{teacher_days_available}.json",
                    meta={
                        "origin": "main.py",
                        "seed": seed,
                        "domain_size_factor": domain_size_factor,
                        "teacher_days_available": teacher_days_available
                    }
                )

    print(f"Instância do main salva em: {inst_path}")

    # =================================================
    # (1) Backtracking sem AC-3
    # =================================================
    print("\n=== (1) Backtracking sem AC-3 ===")

    sol1, ok1, solver1, best1 = run_without_ac3(inst, time_limit=10.0)

    print("Solução encontrada?", sol1 is not None)
    print("Solução válida?", ok1)
    print("Nós expandidos:", solver1.stats.nodes)
    print("Backtracks:", solver1.stats.backtracks)
    print("Tempo (s):", round(solver1.stats.elapsed, 6))

    if sol1 is None:
        # Sem AC-3, então ok_ac3=True para cair no diagnóstico de "falha do BT"
        print_no_solution_diagnosis("SEM AC-3 (BT)", ok_ac3=True, best_partial=best1, domains=solver1.domains)

    # =================================================
    # (2) AC-3 + Backtracking
    # =================================================
    print("\n=== (2) AC-3 + Backtracking ===")

    # Domínios iniciais: usados apenas para medir redução média após AC-3
    solver_tmp = CSPSolverModel1(inst, enable_symmetry_break=True)
    initial_domains = deepcopy(solver_tmp.domains)
    avg_before = avg_domain_size(initial_domains)

    sol2, ok2, solver2, ok_ac3, vars_, doms, best2 = run_with_ac3(
        inst,
        time_limit=10.0,
        enable_symmetry_break=True
    )

    print("AC-3 retornou ok?", ok_ac3)

    if ok_ac3 and doms is not None:
        avg_after = avg_domain_size(doms)
        print("Tamanho médio do domínio:")
        print("  antes do AC-3:", round(avg_before, 2))
        print("  depois do AC-3:", round(avg_after, 2))

    print("Solução encontrada?", sol2 is not None)
    print("Solução válida?", ok2)

    if solver2 is not None:
        print("Nós expandidos:", solver2.stats.nodes)
        print("Backtracks:", solver2.stats.backtracks)
        print("Tempo (s):", round(solver2.stats.elapsed, 6))

    # Diagnóstico quando NÃO há solução (AC-3 ou BT)
    if sol2 is None:
        domains_for_diag = doms if doms is not None else (solver2.domains if solver2 is not None else None)
        print_no_solution_diagnosis("COM AC-3 (AC3+BT)", ok_ac3=ok_ac3, best_partial=best2, domains=domains_for_diag)

    # =================================================
    # Exibir solução encontrada
    # =================================================
    if sol2 is not None:
        print("\n=== Exibindo solução (com AC-3) ===")
        pretty_print_solution(inst, sol2)


if __name__ == "__main__":
    main()

