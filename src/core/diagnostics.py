# diagnostics.py
from typing import Callable, Dict, Any

def attach_best_partial_capture(solver) -> Callable[[], Dict[Any, Any]]:
    """
    Instrumentação: envelopa solver._backtrack para registrar a maior atribuição parcial
    (maior número de variáveis atribuídas) observada durante a busca.

    Contrato:
    - Não altera a lógica do solver (apenas observa o estado e chama o método original).
    - Retorna um getter que devolve o melhor dicionário (cópia) encontrado.
    """
    best_partial = {}

    orig_bt = solver._backtrack

    def wrapped_backtrack(deadline: float):
        nonlocal best_partial
        if len(solver.assign) > len(best_partial):
            best_partial = dict(solver.assign)
        return orig_bt(deadline)

    solver._backtrack = wrapped_backtrack
    return lambda: best_partial


def print_no_solution_diagnosis(
    title: str,
    ok_ac3: bool,
    best_partial: dict,
    domains: dict,
    inst=None,
    top_k: int = 15
):
    """
    Impressão padronizada de diagnóstico quando não há solução.

    Casos:
    - ok_ac3=False: AC-3 detectou inviabilidade (algum domínio ficou vazio)
    - ok_ac3=True: backtracking não completou (sem solução OU estourou time_limit)

    Parâmetros:
    - title: rótulo do cenário (ex.: "COM AC-3 (AC3+BT)")
    - ok_ac3: flag do AC-3
    - best_partial: melhor atribuição parcial (dict Var->Slot)
    - domains: domínios finais (para apontar domínios vazios/menores)
    - inst: Instance opcional para pretty_print_solution (se não passar, cai no fallback)
    - top_k: quantas variáveis com menor domínio mostrar
    """
    print(f"\n===== ❌ {title} =====")

    if not ok_ac3:
        print("Motivo: AC-3 detectou inviabilidade (algum domínio ficou vazio).")
        if domains is not None:
            vazios = [v for v, dom in domains.items() if len(dom) == 0]
            if vazios:
                print("Variáveis com domínio vazio (primeiras 20):", vazios[:20])
            else:
                print("Obs.: ok_ac3=False mas não encontrei domínios vazios (verifique AC-3/domains).")
    else:
        print("Motivo: Backtracking não encontrou solução completa dentro do limite (ou não existe).")

    if best_partial:
        total = len(domains) if domains else "?"
        print(f"\n--- Melhor atribuição parcial: {len(best_partial)}/{total} variáveis ---")
        # Usa pretty_print se existir inst; senão, imprime fallback simples.
        try:
            from csp_solver import pretty_print_solution
            if inst is not None:
                pretty_print_solution(inst, best_partial)
            else:
                pretty_print_solution(None, best_partial)
        except Exception:
            for var, val in list(best_partial.items())[:50]:
                print(f"{var} -> {val}")
            if len(best_partial) > 50:
                print(f"... ({len(best_partial)-50} linhas a mais)")
    else:
        print("\nNenhuma atribuição parcial registrada (falhou antes de atribuir variáveis).")

    if domains:
        smallest = sorted(((v, len(dom)) for v, dom in domains.items()), key=lambda x: x[1])[:top_k]
        print(f"\n--- Menores domínios (top {top_k}) ---")
        for v, sz in smallest:
            print(f"{v}: {sz}")

    print("====================================\n")
