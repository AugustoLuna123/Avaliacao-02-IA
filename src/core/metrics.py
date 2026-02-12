# metrics.py
from statistics import mean

def avg_domain_size(domains) -> float:
    """Tamanho médio de domínio por variável (utilitário para comparar poda do AC-3)."""
    return mean(len(v) for v in domains.values()) if domains else 0.0

def safe_mean(xs) -> float:
    """Média robusta: retorna 0.0 se a lista estiver vazia."""
    return float(mean(xs)) if xs else 0.0
