# data_gen.py
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import random

Slot = Tuple[int, int]  # Slot de tempo: (d, h) = (dia, índice do horário no dia)


@dataclass(frozen=True)
class Discipline:
    """
    Entidade imutável que descreve uma disciplina "m" (parâmetros do CSP).

    Campos principais:
    - m: id da disciplina
    - course/period: identificam a turma (curso, período) que consome esta aula
    - teacher: docente responsável (usado para restrição de colisão por professor)
    - room_type: tipo de sala requerido (usado para capacidade por tipo)
    - credits: número total de aulas na semana (ρ_m)
    - Hm: domínio permitido (slots possíveis) para esta disciplina

    Contrato esperado por outros módulos (ex.: csp_solver.py):
    - Hm contém apenas slots válidos dentro do grid (D x H) desta instância.
    - credits define quantas variáveis (m,k) existem para esta disciplina.
    """
    m: int
    course: int
    period: int
    teacher: int
    room_type: int
    credits: int               # ρ_m (aulas/semana)
    Hm: Set[Slot]              # Domínio permitido (slots) para alocar aulas desta disciplina


@dataclass
class Instance:
    """
    Container de dados do problema (entrada do solver).

    Este módulo NÃO resolve nada; apenas:
    - define a estrutura de dados
    - gera instâncias sintéticas coerentes
    - fornece helpers determinísticos (ex.: limite diário por créditos)

    Contrato esperado por outros módulos (ex.: csp_solver.py):
    - D e H definem o grid; Slot sempre é (d,h) com d∈D, h∈H.
    - disciplines[m] existe para todo id m gerado.
    - room_capacity[room_type] define γ_s (capacidade por tipo de sala).
    - disc_by_* são índices consistentes com 'disciplines' e aceleram checagens/heurísticas.
    """
    # Conjuntos base (grid e categorias)
    D: List[int]
    H: List[int]
    courses: List[int]
    periods_by_course: Dict[int, List[int]]
    teachers: List[int]
    room_types: List[int]

    # Capacidade por tipo de sala: γ_s
    room_capacity: Dict[int, int]

    # Disciplinas (parâmetros do CSP)
    disciplines: Dict[int, Discipline]

    # Índices derivados (aceleradores de consulta)
    disc_by_teacher: Dict[int, Set[int]]                  # Mp: disciplinas por professor
    disc_by_course_period: Dict[Tuple[int, int], Set[int]]# Mcq: disciplinas por turma (curso, período)
    disc_by_room_type: Dict[int, Set[int]]                # Ms: disciplinas por tipo de sala


def generate_instance(
    seed: int = 42,
    days: int = 5,
    slots_per_day: int = 8,            # Ex.: 8 slots/dia => 40 slots/semana
    num_courses: int = 1,
    periods_per_course: int = 3,
    disciplines_per_period: int = 4,   # Total disciplinas = num_courses * periods_per_course * disciplines_per_period
    num_teachers: int = 7,
    num_room_types: int = 2,
    room_capacity_base: int = 2,       # γ_s (capacidade por tipo de sala)
    credits_choices=(4, 4, 4, 5, 6),
    domain_size_factor: float = 0.55,  # Tamanho de Hm como % da base disponível
    teacher_days_available: int = 2,   # Quantos dias/semana cada professor pode lecionar
) -> Instance:
    """
    Gera uma instância sintética do problema de grade horária.

    Objetivo de design:
    - controlar a "dificuldade" variando restrições de disponibilidade e tamanho do domínio.
    - produzir instâncias que forçam colisões suficientes para a busca (backtracking) aparecer.

    Principais escolhas de modelagem:
    - Disponibilidade por professor:
        Cada professor escolhe `teacher_days_available` dias da semana e só pode nesses dias.
    - Domínio por disciplina (Hm):
        Hm é amostrado SOMENTE dentro da disponibilidade do professor da disciplina.
        Isso reduz o espaço de busca e aumenta competição por poucos slots.

    Parâmetros relevantes para experimentos:
    - seed: reprodutibilidade
    - domain_size_factor: controla o tamanho médio de Hm (menor => mais difícil)
    - teacher_days_available: controla quão "apertada" é a disponibilidade docente

    Garantias (para uso pelo solver):
    - Todos os slots em Hm pertencem ao grid (D x H).
    - dom_size é sempre >= 1 e >= credits (quando possível), evitando travar trivialmente.
    """
    rng = random.Random(seed)

    # Grid de tempo (dias x horários)
    D = list(range(days))
    H = list(range(slots_per_day))
    all_slots = [(d, h) for d in D for h in H]

    # Dimensões do problema
    courses = list(range(num_courses))
    periods_by_course = {c: list(range(1, periods_per_course + 1)) for c in courses}
    teachers = list(range(num_teachers))
    room_types = list(range(num_room_types))

    # Capacidade por tipo de sala (γ_s)
    room_capacity = {s: room_capacity_base for s in room_types}

    # Índices derivados (preenchidos durante a geração)
    disc_by_teacher = {p: set() for p in teachers}
    disc_by_course_period: Dict[Tuple[int, int], Set[int]] = {}
    disc_by_room_type = {s: set() for s in room_types}

    disciplines: Dict[int, Discipline] = {}
    m_id = 0

    # Balanceamento simples de carga docente:
    # sempre escolhe o professor com menos disciplinas atribuídas até agora.
    teacher_load = {p: 0 for p in teachers}
    def pick_teacher():
        return min(teachers, key=lambda p: teacher_load[p])

    # Disponibilidade por professor:
    # cada professor só pode lecionar em um subconjunto de dias (teacher_days_available).
    # Se teacher_days_available >= days, a base vira todos os slots (instância mais fácil).
    teacher_days_available = max(1, min(teacher_days_available, days))
    teacher_base_slots: Dict[int, List[Slot]] = {}

    for p in teachers:
        allowed_days = rng.sample(D, k=teacher_days_available)
        base = [(d, h) for (d, h) in all_slots if d in allowed_days]
        teacher_base_slots[p] = base

    # Geração das disciplinas:
    # para cada turma (curso, período), cria um conjunto de disciplinas e seus domínios Hm.
    for c in courses:
        for q in periods_by_course[c]:
            disc_by_course_period[(c, q)] = set()

            for _ in range(disciplines_per_period):
                credits = rng.choice(credits_choices)
                p = pick_teacher()
                teacher_load[p] += 1
                s = rng.choice(room_types)

                # Domínio Hm baseado na disponibilidade do professor.
                base = teacher_base_slots[p]

                # Tamanho do domínio:
                # - proporcional ao conjunto disponível do professor
                # - com mínimo relacionado aos créditos (para não inviabilizar fácil demais)
                dom_size = max(credits, int(len(base) * domain_size_factor))
                dom_size = min(dom_size, len(base))

                # Proteção: garante pelo menos 1 valor no domínio.
                dom_size = max(1, dom_size)

                Hm = set(rng.sample(base, k=dom_size))

                disciplines[m_id] = Discipline(
                    m=m_id,
                    course=c,
                    period=q,
                    teacher=p,
                    room_type=s,
                    credits=credits,
                    Hm=Hm
                )

                # Atualiza índices consistentes com disciplines[]
                disc_by_teacher[p].add(m_id)
                disc_by_course_period[(c, q)].add(m_id)
                disc_by_room_type[s].add(m_id)

                m_id += 1

    return Instance(
        D=D, H=H,
        courses=courses,
        periods_by_course=periods_by_course,
        teachers=teachers,
        room_types=room_types,
        room_capacity=room_capacity,
        disciplines=disciplines,
        disc_by_teacher=disc_by_teacher,
        disc_by_course_period=disc_by_course_period,
        disc_by_room_type=disc_by_room_type
    )


def max_per_day_for_credits(credits: int) -> int:
    """
    Regra de limite diário por disciplina em função dos créditos.

    Contrato para o solver:
    - usada como (R5) "limite diário por disciplina" no csp_solver.py
    - mantém a lógica centralizada aqui para evitar duplicação e divergência

    Mapeamento (como no paper):
    - 4 créditos -> 2 aulas/dia
    - 5 créditos -> 3 aulas/dia
    - 6 créditos -> 4 aulas/dia
    - fallback: max(1, credits//2)
    """
    if credits == 4:
        return 2
    if credits == 5:
        return 3
    if credits == 6:
        return 4
    # fallback
    return max(1, credits // 2)
