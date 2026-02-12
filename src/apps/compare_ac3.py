# compare_ac3.py
import random
import csv
import os
from datetime import datetime

import matplotlib.pyplot as plt

from src.model.data_gen import generate_instance

from src.core.metrics import safe_mean
from src.core.diagnostics import print_no_solution_diagnosis
from src.core.save_instance import save_instance_json
from src.core.pipelines import solve_bt, solve_ac3_bt



def save_csv(rows, filename="ac3_results.csv"):
    """
    Exporta resultados por instância em CSV.
    """
    with open(filename, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "seed",
            "domain_size_factor",
            "instance_json_path",
            "method",
            "solved",
            "time_sec",
            "nodes",
            "backtracks",
            "avg_domain_before",
            "avg_domain_after",
            "ac3_detected_no_solution"
        ])
        for r in rows:
            w.writerow(r)
    print(f"CSV salvo: {filename}")


def plot_bars(summary, ykey, title, ylabel, outpng_path):
    """
    Gráfico de barras simples a partir do 'summary'.

    - outpng_path pode ser caminho completo (ex.: "graphics/ac3_nodes.png")
    - cria a pasta destino automaticamente
    """
    folder = os.path.dirname(outpng_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    labels = [s["method"] for s in summary]
    values = [s[ykey] for s in summary]

    plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(outpng_path)
    plt.close()

    print(f"Gráfico salvo: {outpng_path}")


def main():
    """
    Benchmark (multi-instância) para comparar:
    - BT (Modelo 1)
    - AC3 + BT (AC-3 como pré-processamento binário)
    """
    domain_size_factor = 0.35
    trials = 30
    time_limit = 3.0

    # Sementes aleatórias a cada execução:
    base_seed = random.randint(0, 10_000_000)
    random.seed(base_seed)
    seeds = [random.randint(0, 10_000_000) for _ in range(trials)]

    # Pasta única por execução (instâncias)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    inst_folder = os.path.join("instancias_runs", f"run_{run_id}_base_{base_seed}")
    os.makedirs(inst_folder, exist_ok=True)

    # Pasta de gráficos (global)
    graphics_folder = "graphics"
    os.makedirs(graphics_folder, exist_ok=True)

    print(f"Base seed desta execução: {base_seed}")
    print(f"Instâncias serão salvas em: {inst_folder}")

    rows = []

    # Coleta para estatísticas agregadas
    bt_times, bt_nodes, bt_backs, bt_ok = [], [], [], []
    ac_times, ac_nodes, ac_backs, ac_ok = [], [], [], []
    dom_before_list, dom_after_list, ac3_nosol_flags = [], [], []

    for seed in seeds:
        inst = generate_instance(
            seed=seed,
            domain_size_factor=domain_size_factor,
            teacher_days_available=3
        )

        # --- snapshot da instância ---
        inst_path = save_instance_json(
            inst,
            folder=inst_folder,
            filename=f"instancia_seed_{seed}.json",
            meta={"seed": seed, "domain_size_factor": domain_size_factor}
        )

        # --- Pipeline 1: BT ---
        ok_bt, t_bt, n_bt, b_bt = solve_bt(inst, time_limit=time_limit)
        bt_ok.append(ok_bt)
        bt_times.append(t_bt)
        bt_nodes.append(n_bt)
        bt_backs.append(b_bt)

        rows.append([seed, domain_size_factor, inst_path, "BT", int(ok_bt), round(t_bt, 6), n_bt, b_bt, "", "", ""])

        # --- Pipeline 2: AC-3 + BT ---
        ok_ac, sol_ac, best_partial, t_ac, n_ac, b_ac, avg_before, avg_after, ac3_nosol, doms_after = solve_ac3_bt(
            inst, time_limit=time_limit, ac3_symmetry=True
        )
        ac_ok.append(ok_ac)
        ac_times.append(t_ac)
        ac_nodes.append(n_ac)
        ac_backs.append(b_ac)
        dom_before_list.append(avg_before)
        dom_after_list.append(avg_after)
        ac3_nosol_flags.append(ac3_nosol)

        rows.append([
            seed, domain_size_factor, inst_path, "AC3+BT",
            int(ok_ac),
            round(t_ac, 6),
            n_ac,
            b_ac,
            round(avg_before, 3),
            round(avg_after, 3),
            int(ac3_nosol)
        ])

        print(
            f"seed={seed} | BT ok={ok_bt} n={n_bt} bt={b_bt} t={t_bt:.4f} "
            f"|| AC3 ok={ok_ac} n={n_ac} bt={b_ac} t={t_ac:.4f} dom {avg_before:.2f}->{avg_after:.2f}"
            + (" [AC3 sem sol]" if ac3_nosol else "")
        )

        # Diagnóstico quando NÃO há solução no pipeline AC3+BT
        if not ok_ac:
            print_no_solution_diagnosis(
                "INSTÂNCIA SEM SOLUÇÃO (AC3+BT)",
                ok_ac3=not ac3_nosol,
                best_partial=best_partial,
                domains=doms_after,
                inst=inst
            )

    # Exporta resultados linha-a-linha
    save_csv(rows, filename="ac3_results.csv")

    # Resumo agregado
    summary = [
        {
            "method": "BT",
            "success_rate": safe_mean([1 if x else 0 for x in bt_ok]),
            "avg_time": safe_mean(bt_times),
            "avg_nodes": safe_mean(bt_nodes),
            "avg_backtracks": safe_mean(bt_backs),
        },
        {
            "method": "AC3+BT",
            "success_rate": safe_mean([1 if x else 0 for x in ac_ok]),
            "avg_time": safe_mean(ac_times),
            "avg_nodes": safe_mean(ac_nodes),
            "avg_backtracks": safe_mean(ac_backs),
        },
    ]

    print("\n=== RESUMO ===")
    for s in summary:
        print(
            f"{s['method']}: sucesso={s['success_rate']*100:.1f}% | "
            f"tempo={s['avg_time']:.4f}s | nós={s['avg_nodes']:.1f} | backtracks={s['avg_backtracks']:.1f}"
        )

    print("\n=== DOMÍNIOS (média sobre as instâncias) ===")
    print("antes do AC-3:", round(safe_mean(dom_before_list), 2))
    print("depois do AC-3:", round(safe_mean(dom_after_list), 2))
    print("casos em que AC-3 detectou 'sem solução':", sum(1 for x in ac3_nosol_flags if x), "/", trials)

    # Gráficos (médias por método) -> graphics/
    plot_bars(summary, "avg_nodes", "Nós médios expandidos", "Nós", os.path.join(graphics_folder, "ac3_nodes.png"))
    plot_bars(summary, "avg_backtracks", "Backtracks médios", "Backtracks", os.path.join(graphics_folder, "ac3_backtracks.png"))
    plot_bars(summary, "avg_time", "Tempo médio (s)", "Segundos", os.path.join(graphics_folder, "ac3_time.png"))

    # Gráfico extra: domínio antes vs depois -> graphics/
    plt.figure()
    plt.bar(["Antes AC-3", "Depois AC-3"], [safe_mean(dom_before_list), safe_mean(dom_after_list)])
    plt.title("Tamanho médio do domínio (AC-3)")
    plt.ylabel("Valores por variável")
    plt.tight_layout()

    domains_path = os.path.join(graphics_folder, "ac3_domains.png")
    plt.savefig(domains_path)
    plt.close()
    print(f"Gráfico salvo: {domains_path}")

    print(f"\nInstâncias salvas em: {inst_folder}")
    print(f"Para reproduzir este mesmo conjunto, use base_seed={base_seed}")


if __name__ == "__main__":
    main()



