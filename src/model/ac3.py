# ac3.py
from collections import deque, defaultdict
from typing import Dict, Set, Tuple, Callable, List

from src.model.data_gen import Instance, Slot


Var = Tuple[int, int]  # Variável CSP: (m, k) = k-ésima aula (0..credits-1) da disciplina m


def build_vars_and_domains(inst: Instance) -> Tuple[List[Var], Dict[Var, Set[Slot]]]:
    """
    Constrói a representação (variáveis, domínios) usada pelo AC-3.

    Contrato:
    - Variáveis: uma por "aula" de cada disciplina (m,k).
    - Domínio inicial: Dom(m,k) = Hm (slots permitidos pela disciplina em data_gen.py).

    Observação:
    - Este módulo NÃO cria/impõe restrições globais (ex.: capacidade de sala).
      Ele apenas prepara estrutura para consistência de arcos com restrições binárias.
    """
    vars_: List[Var] = []
    doms: Dict[Var, Set[Slot]] = {}

    for m, disc in inst.disciplines.items():
        for k in range(disc.credits):
            v = (m, k)
            vars_.append(v)
            doms[v] = set(disc.Hm)

    return vars_, doms


def build_neighbors_and_constraint(
    inst: Instance,
    enable_symmetry_break: bool = True
) -> Tuple[Dict[Var, Set[Var]], Callable[[Var, Slot, Var, Slot], bool]]:
    """
    Define a rede binária para AC-3 (grafos de vizinhança + predicado de restrição).

    Retorna:
    - neighbors[X]: conjunto de variáveis Y tais que existe restrição binária entre X e Y
    - constraint(X,x,Y,y): True se (x,y) satisfaz TODAS as restrições binárias aplicáveis

    Cobertura (alinhado ao Modelo 1 do csp_solver.py):
    - (R2) professor: se mesmo professor => x != y
    - (R3) turma (curso, período): se mesma turma => x != y
    - (R6 opcional) simetria intra-disciplina: entre aulas consecutivas (k e k+1) impõe ordem lex
      para reduzir soluções equivalentes por permutação.

    Importante:
    - Capacidade de sala (R4) é n-ária (contagem por tipo e slot) e NÃO entra aqui.
    - Limite diário (R5) também não é codificado como restrição binária direta neste AC-3.
      (Ele é tratado no solver via checagem incremental + forward checking leve.)
    """
    neighbors: Dict[Var, Set[Var]] = defaultdict(set)

    # Buckets para construir arestas rapidamente
    by_teacher = defaultdict(list)
    by_group = defaultdict(list)
    by_disc = defaultdict(list)

    vars_, _ = build_vars_and_domains(inst)

    for (m, k) in vars_:
        disc = inst.disciplines[m]
        by_teacher[disc.teacher].append((m, k))
        by_group[(disc.course, disc.period)].append((m, k))
        by_disc[m].append((m, k))

    # Conecta todos com todos dentro de um bucket (restrição "x != y" no mesmo slot)
    def connect_all(vs: List[Var]):
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                a, b = vs[i], vs[j]
                neighbors[a].add(b)
                neighbors[b].add(a)

    for vs in by_teacher.values():
        connect_all(vs)
    for vs in by_group.values():
        connect_all(vs)

    # Simetria: liga apenas pares consecutivos (k, k+1) para impor ordem e manter o grafo leve.
    if enable_symmetry_break:
        for m, vs in by_disc.items():
            vs_sorted = sorted(vs, key=lambda t: t[1])
            for i in range(len(vs_sorted) - 1):
                a = vs_sorted[i]
                b = vs_sorted[i + 1]
                neighbors[a].add(b)
                neighbors[b].add(a)

    # Predicado de restrição binária (usado pelo revise)
    def constraint(X: Var, x: Slot, Y: Var, y: Slot) -> bool:
        (m1, k1), (m2, k2) = X, Y
        d1 = inst.disciplines[m1]
        d2 = inst.disciplines[m2]

        # (R2) Mesmo professor => não pode ser o mesmo slot
        if d1.teacher == d2.teacher:
            if x == y:
                return False

        # (R3) Mesma turma (curso, período) => não pode ser o mesmo slot
        if (d1.course, d1.period) == (d2.course, d2.period):
            if x == y:
                return False

        # (R6) (Opcional) Simetria: para consecutivas, força ordem lexicográfica
        if enable_symmetry_break and m1 == m2 and abs(k1 - k2) == 1:
            if k1 < k2:
                if not (x < y):
                    return False
            else:
                if not (y < x):
                    return False

        return True

    return neighbors, constraint


def revise(
    X: Var,
    Y: Var,
    domains: Dict[Var, Set[Slot]],
    constraint: Callable[[Var, Slot, Var, Slot], bool]
) -> bool:
    """
    Operador REVISE(X,Y) do AC-3.

    Remove valores x ∈ Dom(X) que NÃO possuem suporte em Dom(Y),
    isto é, não existe y ∈ Dom(Y) tal que constraint(X,x,Y,y) seja satisfeita.

    Retorna:
    - True se Dom(X) foi reduzido
    - False caso contrário

    Observação:
    - Esta função altera 'domains' in-place (padrão do AC-3).
    """
    to_remove = set()
    for x in domains[X]:
        supported = any(constraint(X, x, Y, y) for y in domains[Y])
        if not supported:
            to_remove.add(x)

    if to_remove:
        domains[X] -= to_remove
        return True
    return False


def ac3(
    variables: List[Var],
    domains: Dict[Var, Set[Slot]],
    neighbors: Dict[Var, Set[Var]],
    constraint: Callable[[Var, Slot, Var, Slot], bool]
) -> bool:
    """
    AC-3 clássico (Arc Consistency 3).

    Fluxo:
    - inicializa fila com todos os arcos (X,Y) definidos por neighbors
    - aplica revise(X,Y)
    - se Dom(X) reduzir, re-enfileira (Z,X) para todo Z vizinho de X (exceto Y)

    Retorna:
    - False se algum domínio ficar vazio (inconsistência detectada => sem solução sob estas restrições)
    - True caso contrário (domínios podados, mas não garante solução completa)

    Integração típica com o solver:
    - usar AC-3 como pré-processamento para reduzir domínios antes do backtracking,
      principalmente quando disponibilidade (Hm) é restrita e conflitos binários são fortes.
    """
    queue = deque()
    for X in variables:
        for Y in neighbors.get(X, set()):
            queue.append((X, Y))

    while queue:
        X, Y = queue.popleft()
        if revise(X, Y, domains, constraint):
            if not domains[X]:
                return False  # Domínio vazio => inconsistente
            for Z in neighbors.get(X, set()):
                if Z != Y:
                    queue.append((Z, X))
    return True


def apply_ac3_to_instance(
    inst: Instance,
    enable_symmetry_break: bool = True
) -> Tuple[bool, List[Var], Dict[Var, Set[Slot]]]:
    """
    Facade/utilitário para aplicar AC-3 diretamente em uma Instance.

    Passos:
    1) cria vars e domínios iniciais (Dom = Hm)
    2) constrói vizinhança + constraint() (somente restrições binárias)
    3) roda AC-3

    Retorna:
    - ok: False se inconsistência foi encontrada (algum domínio ficou vazio)
    - vars_: lista de variáveis criadas
    - doms: domínios possivelmente podados (in-place) após AC-3

    Observação:
    - Os domínios retornados podem ser plugados no solver (se ele aceitar domínios externos),
      ou usados apenas para análise/diagnóstico.
    """
    vars_, doms = build_vars_and_domains(inst)
    neigh, cons = build_neighbors_and_constraint(inst, enable_symmetry_break=enable_symmetry_break)
    ok = ac3(vars_, doms, neigh, cons)
    return ok, vars_, doms
