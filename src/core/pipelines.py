# pipelines.py
from copy import deepcopy
from typing import Optional, Dict, Tuple, List

from src.model.csp_solver import CSPSolverModel1, validate_solution
from src.model.ac3 import apply_ac3_to_instance

from src.core.diagnostics import attach_best_partial_capture
from src.core.metrics import avg_domain_size
from src.model.data_gen import Instance



# ----------------------------
# Pipelines "com solver" (usados pelo main)
# ----------------------------
def run_without_ac3(inst: Instance, time_limit: float = 10.0):
    """
    Backtracking puro (Modelo 1), com simetria ligada.
    Retorna: sol, ok, solver, best_partial
    """
    solver = CSPSolverModel1(inst, enable_symmetry_break=True)
    get_best = attach_best_partial_capture(solver)

    sol = solver.solve(time_limit_sec=time_limit)
    ok = sol is not None and validate_solution(inst, sol)

    return sol, ok, solver, get_best()


def run_with_ac3(inst: Instance, time_limit: float = 10.0, enable_symmetry_break: bool = True):
    """
    AC-3 (restrições binárias) + Backtracking (Modelo 1).
    Retorna no mesmo formato que seu main usava:
      sol, ok, solver, ok_ac3, vars_, doms, best_partial
    """
    ok_ac3, vars_, doms = apply_ac3_to_instance(inst, enable_symmetry_break=enable_symmetry_break)

    if not ok_ac3:
        return None, False, None, ok_ac3, vars_, doms, {}

    solver = CSPSolverModel1(inst, enable_symmetry_break=True)
    solver.domains = doms

    get_best = attach_best_partial_capture(solver)

    sol = solver.solve(time_limit_sec=time_limit)
    ok = sol is not None and validate_solution(inst, sol)

    return sol, ok, solver, ok_ac3, vars_, doms, get_best()


# ----------------------------
# Pipelines "métricas" (usados pelo compare_ac3)
# ----------------------------
def solve_bt(inst: Instance, time_limit: float):
    """
    Wrapper de métricas para BT:
    Retorna: ok, elapsed, nodes, backtracks
    """
    sol, ok, solver, _best = run_without_ac3(inst, time_limit=time_limit)
    return ok, solver.stats.elapsed, solver.stats.nodes, solver.stats.backtracks


def solve_ac3_bt(inst: Instance, time_limit: float, ac3_symmetry: bool = True):
    """
    Wrapper de métricas para AC3+BT (mantém exatamente a assinatura/retorno do compare_ac3).

    Retorna:
      ok, sol, best_partial, elapsed, nodes, backtracks,
      avg_before, avg_after, ac3_detected_no_solution, doms_after
    """
    # Domínios "antes": para comparar tamanhos
    tmp = CSPSolverModel1(inst, enable_symmetry_break=True)
    dom_before = deepcopy(tmp.domains)
    avg_before = avg_domain_size(dom_before)

    ok_ac3, vars_, doms_after = apply_ac3_to_instance(inst, enable_symmetry_break=ac3_symmetry)
    avg_after = avg_domain_size(doms_after)

    if not ok_ac3:
        # compatível com seu compare_ac3 atual:
        return False, None, {}, 0.0, 0, 0, avg_before, avg_after, True, doms_after

    solver = CSPSolverModel1(inst, enable_symmetry_break=True)
    solver.domains = doms_after

    get_best = attach_best_partial_capture(solver)

    sol = solver.solve(time_limit_sec=time_limit)
    ok = sol is not None and validate_solution(inst, sol)

    return (
        ok,
        sol,
        get_best(),
        solver.stats.elapsed,
        solver.stats.nodes,
        solver.stats.backtracks,
        avg_before,
        avg_after,
        False,
        doms_after,
    )
