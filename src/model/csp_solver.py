# csp_solver.py
from dataclasses import dataclass
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict
import time

from src.model.data_gen import Instance, Slot, max_per_day_for_credits


Var = Tuple[int, int]  # Identificador de variável CSP: (m, k) = k-ésima aula (0..credits-1) da disciplina m.


@dataclass
class SolveStats:
    """
    Métricas da busca (instrumentação).
    - nodes: nós expandidos (chamadas relevantes do backtracking)
    - backtracks: quantas vezes esgotamos alternativas e retornamos
    - start_time/end_time: para calcular tempo decorrido
    """
    nodes: int = 0
    backtracks: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def elapsed(self) -> float:
        """Tempo total de execução do solve(), em segundos."""
        return self.end_time - self.start_time


class CSPSolverModel1:
    """
    Solver CSP (Modelo 1) para alocação de aulas em slots.

    Este módulo resolve um problema de grade horária como CSP via:
    - Backtracking + Forward Checking
    - Heurísticas MRV/degree (seleção) e LCV (ordenação de valores)
    - (Opcional) quebra de simetria entre aulas da mesma disciplina

    Interface/contrato:
    - Entrada: Instance (ver data_gen.py) com disciplinas, domínios Hm, capacidades etc.
    - Saída: dict {Var -> Slot} se encontrar solução dentro do limite de tempo;
             None se não encontrar (ou se estourar time_limit).

    Modelagem:
    - Variáveis: X_(m,k) para k=0..credits-1, valor = Slot (d,h)
    - Restrições checadas incrementalmente:
        (R1) slot ∈ Hm (domínio permitido por disciplina)
        (R2) professor não pode colidir no mesmo slot
        (R3) turma (curso, período) não pode colidir no mesmo slot
        (R4) capacidade por tipo de sala no mesmo slot ≤ γ_s
        (R5) limite diário de aulas por disciplina (função dos créditos)
        (R6) (opcional) simetria: impõe ordenação lexicográfica entre (m,0)<(m,1)<...

    Observação importante:
    - Capacidade de sala é uma restrição n-ária; aqui ela é tratada como checagem
      incremental em _consistent(). O forward checking evita ser “forte” nessa parte
      para não ficar caro.
    """

    def __init__(self, inst: Instance, enable_symmetry_break: bool = True):
        """
        Inicializa estruturas do CSP (variáveis, domínios e caches incrementais).

        Parâmetros:
        - inst: instância do problema (dados + parâmetros)
        - enable_symmetry_break: ativa poda por ordenação das aulas da mesma disciplina
        """
        self.I = inst
        self.enable_symmetry_break = enable_symmetry_break

        # Variáveis do CSP: uma variável por "aula" de cada disciplina (m,k).
        self.vars: List[Var] = []
        for m, dsc in self.I.disciplines.items():
            for k in range(dsc.credits):
                self.vars.append((m, k))

        # Domínios: conjunto inicial de slots permitidos por disciplina (Hm).
        self.domains: Dict[Var, Set[Slot]] = {}
        for (m, k) in self.vars:
            self.domains[(m, k)] = set(self.I.disciplines[m].Hm)

        # Atribuição parcial/atual: somente variáveis já decididas aparecem aqui.
        self.assign: Dict[Var, Slot] = {}

        # Caches incrementais para checagem O(1)/O(log n) durante a busca.
        # (1) Ocupação por professor: slots já usados por cada docente.
        self.used_by_teacher: Dict[int, Set[Slot]] = {p: set() for p in self.I.teachers}
        # (2) Ocupação por turma (curso, período): slots já usados por cada grupo.
        self.used_by_group: Dict[Tuple[int, int], Set[Slot]] = {
            key: set() for key in self.I.disc_by_course_period.keys()
        }
        # (3) Contagem por tipo de sala e slot: controla capacidade (restrição n-ária).
        self.room_use_count: Dict[Tuple[int, Slot], int] = defaultdict(int)  # (room_type, slot)->count

        # Contagem por (disciplina, dia): usado para limite diário por disciplina.
        self.disc_day_count: Dict[Tuple[int, int], int] = defaultdict(int)  # (m, d)->count

        # Grafo de conflitos aproximado (para degree/LCV): vizinhos são variáveis com potencial de conflito.
        self.neighbors: Dict[Var, Set[Var]] = {v: set() for v in self.vars}
        self._build_neighbors()

        # Instrumentação: nós/backtracks/tempo.
        self.stats = SolveStats()

    def _build_neighbors(self):
        """
        Constrói uma vizinhança estática (aproximação) para heurísticas.
        Duas variáveis são conectadas se:
        - compartilham professor, ou
        - pertencem à mesma turma (curso, período), ou
        - usam o mesmo tipo de sala (proxy de competição por capacidade), ou
        - são aulas da mesma disciplina (para limite diário e simetria).
        """
        vars_by_teacher = defaultdict(list)
        vars_by_group = defaultdict(list)
        vars_by_room = defaultdict(list)

        for v in self.vars:
            m, _ = v
            dsc = self.I.disciplines[m]
            vars_by_teacher[dsc.teacher].append(v)
            vars_by_group[(dsc.course, dsc.period)].append(v)
            vars_by_room[dsc.room_type].append(v)

        for bucket in (vars_by_teacher, vars_by_group, vars_by_room):
            for _, vs in bucket.items():
                for i in range(len(vs)):
                    for j in range(i + 1, len(vs)):
                        a, b = vs[i], vs[j]
                        self.neighbors[a].add(b)
                        self.neighbors[b].add(a)

        # Aulas da mesma disciplina também são conectadas (limite diário + quebra de simetria).
        vars_by_disc = defaultdict(list)
        for v in self.vars:
            vars_by_disc[v[0]].append(v)
        for m, vs in vars_by_disc.items():
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    a, b = vs[i], vs[j]
                    self.neighbors[a].add(b)
                    self.neighbors[b].add(a)

    # ---------- Checagens de consistência (contratos locais) ----------
    def _consistent(self, var: Var, slot: Slot) -> bool:
        """
        Valida se atribuir (var -> slot) respeita todas as restrições do Modelo 1
        *dadas as atribuições já colocadas* (self.assign) e os caches incrementais.

        Importante:
        - Esta função NÃO altera estado.
        - Restrições globais (ex.: capacidade por tipo de sala) são checadas via contadores.
        """
        m, k = var
        d, h = slot
        dsc = self.I.disciplines[m]

        # (R1) Domínio permitido por disciplina.
        if slot not in dsc.Hm:
            return False

        # (R2) Conflito de professor no mesmo slot.
        if slot in self.used_by_teacher[dsc.teacher]:
            return False

        # (R3) Conflito de turma (curso, período) no mesmo slot.
        grp = (dsc.course, dsc.period)
        if slot in self.used_by_group[grp]:
            return False

        # (R4) Capacidade por tipo de sala no mesmo slot.
        cap = self.I.room_capacity[dsc.room_type]
        if self.room_use_count[(dsc.room_type, slot)] >= cap:
            return False

        # (R5) Limite diário de aulas por disciplina.
        limit = max_per_day_for_credits(dsc.credits)
        if self.disc_day_count[(m, d)] >= limit:
            return False

        # (R6) Quebra de simetria: ordena slots entre aulas consecutivas da mesma disciplina.
        # Regra local: se (m,k-1) já foi alocada, então X(m,k) deve ser estritamente maior (lex) que X(m,k-1).
        if self.enable_symmetry_break and k > 0:
            prev = (m, k - 1)
            if prev in self.assign:
                if not (self.assign[prev] < slot):
                    return False

        return True

    def _place(self, var: Var, slot: Slot):
        """
        Aplica a decisão (var -> slot) e atualiza caches incrementais.
        Pré-condição: _consistent(var, slot) já foi checado.
        """
        m, k = var
        d, _ = slot
        dsc = self.I.disciplines[m]
        grp = (dsc.course, dsc.period)

        self.assign[var] = slot
        self.used_by_teacher[dsc.teacher].add(slot)
        self.used_by_group[grp].add(slot)
        self.room_use_count[(dsc.room_type, slot)] += 1
        self.disc_day_count[(m, d)] += 1

    def _unplace(self, var: Var, slot: Slot):
        """
        Desfaz a decisão (var -> slot) e reverte caches incrementais.
        Deve ser chamado no backtrack, espelhando _place().
        """
        m, k = var
        d, _ = slot
        dsc = self.I.disciplines[m]
        grp = (dsc.course, dsc.period)

        del self.assign[var]
        self.used_by_teacher[dsc.teacher].remove(slot)
        self.used_by_group[grp].remove(slot)
        self.room_use_count[(dsc.room_type, slot)] -= 1
        self.disc_day_count[(m, d)] -= 1

    # ---------- Heurísticas (seleção e ordenação) ----------
    def _select_unassigned_var(self) -> Var:
        """
        Seleção de variável:
        - MRV (menor domínio primeiro)
        - desempate por degree (mais vizinhos ainda não atribuídos)
        """
        unassigned = [v for v in self.vars if v not in self.assign]

        def key(v: Var):
            dom = self.domains[v]
            mrv = len(dom)
            deg = -sum(1 for nb in self.neighbors[v] if nb not in self.assign)
            return (mrv, deg)

        return min(unassigned, key=key)

    def _order_domain_values(self, var: Var) -> List[Slot]:
        """
        Ordenação de valores (slots) via LCV (Least Constraining Value).
        Ideia: escolher primeiro o slot que “remove” menos opções dos vizinhos.
        Observação: capacidade de sala é tratada como proxy (mesmo tipo de sala no mesmo slot).
        """
        m, _ = var
        dsc = self.I.disciplines[m]
        grp = (dsc.course, dsc.period)
        teacher = dsc.teacher
        room_type = dsc.room_type

        def elimination_cost(slot: Slot) -> int:
            cost = 0
            for nb in self.neighbors[var]:
                if nb in self.assign:
                    continue
                nb_m, _ = nb
                nb_dsc = self.I.disciplines[nb_m]
                # Conflitos “duros” removem exatamente o mesmo slot.
                if nb_dsc.teacher == teacher or (nb_dsc.course, nb_dsc.period) == grp:
                    if slot in self.domains[nb]:
                        cost += 1
                # Proxy para capacidade (mesmo room_type competindo no mesmo slot).
                if nb_dsc.room_type == room_type and slot in self.domains[nb]:
                    cost += 1
            return cost

        return sorted(list(self.domains[var]), key=elimination_cost)

    # ---------- Forward checking (poda por domínio) ----------
    def _forward_check(self, var: Var, slot: Slot) -> Optional[List[Tuple[Var, Slot]]]:
        """
        Poda domínios de vizinhos não atribuídos após decidir (var -> slot).

        Retorno:
        - lista [(vizinho, valor_removido), ...] para permitir undo no backtrack
        - None se alguma variável ficar sem domínio (falha imediata)

        Nota de design:
        - Aplicamos FC forte apenas para conflitos binários (professor/turma)
          e podas leves para simetria/limite diário.
        - Capacidade de sala (n-ária) permanece em _consistent() para evitar custo alto.
        """
        removals: List[Tuple[Var, Slot]] = []
        m, _ = var
        d, _ = slot
        dsc = self.I.disciplines[m]
        grp = (dsc.course, dsc.period)
        teacher = dsc.teacher
        room_type = dsc.room_type

        for nb in self.neighbors[var]:
            if nb in self.assign:
                continue

            nb_m, nb_k = nb
            nb_dsc = self.I.disciplines[nb_m]

            # (FC-R2/R3) Professor/turma não podem usar exatamente o mesmo slot.
            if nb_dsc.teacher == teacher or (nb_dsc.course, nb_dsc.period) == grp:
                if slot in self.domains[nb]:
                    self.domains[nb].remove(slot)
                    removals.append((nb, slot))
                    if not self.domains[nb]:
                        self._undo_removals(removals)
                        return None

            # (FC-R6) Simetria: poda apenas vizinhos imediatos (k-1, k+1) para manter leve.
            if self.enable_symmetry_break and nb_m == m:
                # Se nb é a próxima aula (k+1), ela precisa ser > slot.
                if nb_k == (var[1] + 1):
                    to_remove = [v for v in self.domains[nb] if not (slot < v)]
                    for v in to_remove:
                        self.domains[nb].remove(v)
                        removals.append((nb, v))
                    if not self.domains[nb]:
                        self._undo_removals(removals)
                        return None
                # Se nb é a aula anterior (k-1), ela precisa ser < slot.
                if nb_k == (var[1] - 1):
                    to_remove = [v for v in self.domains[nb] if not (v < slot)]
                    for v in to_remove:
                        self.domains[nb].remove(v)
                        removals.append((nb, v))
                    if not self.domains[nb]:
                        self._undo_removals(removals)
                        return None

            # (FC-R5) Limite diário: se ao colocar esta aula o dia atingiria o limite,
            # então os demais (mesma disciplina) não podem mais usar slots desse dia.
            if nb_m == m:
                limit = max_per_day_for_credits(dsc.credits)
                # disc_day_count ainda não foi incrementado aqui; simulamos o efeito do place.
                current = self.disc_day_count[(m, d)] + 1
                if current >= limit:
                    to_remove = [v for v in self.domains[nb] if v[0] == d]
                    for v in to_remove:
                        self.domains[nb].remove(v)
                        removals.append((nb, v))
                    if not self.domains[nb]:
                        self._undo_removals(removals)
                        return None

            # Capacidade de sala é checada no momento do _consistent().

        return removals

    def _undo_removals(self, removals: List[Tuple[Var, Slot]]):
        """Reverte remoções de domínio feitas pelo forward checking."""
        for v, val in removals:
            self.domains[v].add(val)

    # ---------- Busca (API pública e recursão interna) ----------
    def solve(self, time_limit_sec: float = 10.0) -> Optional[Dict[Var, Slot]]:
        """
        Resolve o CSP com limite de tempo.

        Retorna:
        - solução completa (dict Var->Slot), ou
        - None se não encontrar solução antes do deadline
        """
        self.stats.start_time = time.time()
        deadline = self.stats.start_time + time_limit_sec

        result = self._backtrack(deadline)
        self.stats.end_time = time.time()

        return result

    def _backtrack(self, deadline: float) -> Optional[Dict[Var, Slot]]:
        """
        Backtracking recursivo com:
        - corte por tempo (deadline)
        - seleção MRV/degree
        - ordenação LCV
        - forward checking + undo
        """
        if time.time() > deadline:
            return None

        if len(self.assign) == len(self.vars):
            return dict(self.assign)

        self.stats.nodes += 1
        var = self._select_unassigned_var()

        for slot in self._order_domain_values(var):
            if not self._consistent(var, slot):
                continue

            # Simula poda antes de efetivar a atribuição (reduz trabalho quando falha cedo).
            removals = self._forward_check(var, slot)
            if removals is None:
                continue

            self._place(var, slot)
            res = self._backtrack(deadline)
            if res is not None:
                return res

            # Backtrack: desfaz atribuição e restaura domínios.
            self._unplace(var, slot)
            self._undo_removals(removals)

        self.stats.backtracks += 1
        return None


# ---------- Utilitários (I/O e verificação; não participam da busca) ----------
def pretty_print_solution(inst: Instance, sol: Dict[Var, Slot]):
    """
    Impressão humana da solução:
    - agrupa por turma (curso, período)
    - ordena por dia e horário
    """
    by_group = defaultdict(list)
    for (m, k), (d, h) in sol.items():
        disc = inst.disciplines[m]
        by_group[(disc.course, disc.period)].append((d, h, m, k, disc.teacher, disc.room_type))

    for (c, q), items in sorted(by_group.items()):
        print(f"\n=== Curso {c} | Período {q} ===")
        items.sort()
        for d in inst.D:
            day_items = [it for it in items if it[0] == d]
            day_items.sort(key=lambda x: x[1])
            if not day_items:
                continue
            print(f" Dia {d}: ", end="")
            for (_, h, m, k, p, s) in day_items:
                print(f"[h{h}: m{m}(a{k}) p{p} s{s}] ", end="")
            print()


def validate_solution(inst: Instance, sol: Dict[Var, Slot]) -> bool:
    """
    Validador completo do Modelo 1 (checagem pós-solução).

    Uso típico:
    - testes automatizados
    - comparar diferentes heurísticas/modelos
    - garantir que uma solução externa respeita as restrições

    Retorna True se todas as restrições forem satisfeitas; caso contrário False.
    """
    used_teacher = {p: set() for p in inst.teachers}
    used_group = {g: set() for g in inst.disc_by_course_period.keys()}
    room_use = defaultdict(int)
    disc_day = defaultdict(int)
    disc_count = defaultdict(int)

    for (m, k), slot in sol.items():
        d, h = slot
        disc = inst.disciplines[m]

        # (R1) domínio
        if slot not in disc.Hm:
            return False

        # (R2) professor
        if slot in used_teacher[disc.teacher]:
            return False
        used_teacher[disc.teacher].add(slot)

        # (R3) turma
        grp = (disc.course, disc.period)
        if slot in used_group[grp]:
            return False
        used_group[grp].add(slot)

        # (R4) capacidade de sala
        room_use[(disc.room_type, slot)] += 1
        if room_use[(disc.room_type, slot)] > inst.room_capacity[disc.room_type]:
            return False

        # contagens auxiliares (R5 + créditos)
        disc_day[(m, d)] += 1
        disc_count[m] += 1

    # (créditos) cada disciplina deve ter exatamente 'credits' aulas
    for m, disc in inst.disciplines.items():
        if disc_count[m] != disc.credits:
            return False
        # (R5) limite diário
        limit = max_per_day_for_credits(disc.credits)
        for d in inst.D:
            if disc_day[(m, d)] > limit:
                return False

    return True

