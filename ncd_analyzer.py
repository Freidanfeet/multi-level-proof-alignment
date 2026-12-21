import json
import lzma
import zlib
from typing import Dict, List, Set, Tuple, Any

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False


def get_compressed_size(data: bytes, algorithm: str = "lzma") -> int:
    """Возвращает длину сжатого представления байтовой строки."""
    if algorithm == "zstd" and HAS_ZSTD:
        cctx = zstd.ZstdCompressor(level=19)
        return len(cctx.compress(data))
    elif algorithm == "zlib":
        return len(zlib.compress(data, level=9))
    else:
        return len(lzma.compress(data, preset=9))


def canonicalize_dag(dag: Dict[str, List[str]]) -> bytes:
    """
    Каноническая сериализация DAG зависимостей лемм (Macro-DAG).
    Очищает пользовательские имена узлов (alpha-переименование по топологии),
    чтобы устранить синтаксический шум при сравнении структур.
    """
    in_degree = {node: 0 for node in dag}
    for u, deps in dag.items():
        for v in deps:
            if v in in_degree:
                in_degree[v] += 1

    # Топологическая сортировка с детерминированным разрешением связей
    queue = sorted([u for u, d in in_degree.items() if d == 0])
    topo_order = []
    while queue:
        u = queue.pop(0)
        topo_order.append(u)
        for v in sorted(dag.get(u, [])):
            if v in in_degree:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)
                    queue.sort()

    # Если в графе есть циклы (некорректный DAG), дополняем оставшимися узлами
    remaining = sorted(set(dag.keys()) - set(topo_order))
    topo_order.extend(remaining)

    # Присвоение канонических идентификаторов N0, N1, ...
    canon_map = {node: f"N{idx}" for idx, node in enumerate(topo_order)}

    canon_edges = []
    for node in topo_order:
        src = canon_map[node]
        dsts = sorted([canon_map.get(d, f"EXT:{d}") for d in dag.get(node, [])])
        canon_edges.append(f"{src}->[{','.join(dsts)}]")

    serialized = ";".join(canon_edges)
    return serialized.encode("utf-8")


def compute_ncd(bytes_h: bytes, bytes_m: bytes, algorithm: str = "lzma") -> float:
    """
    Вычисляет нормализованное расстояние сжатия (Delta_struct):
    NCD(H, M) = (C(H + M) - min(C(H), C(M))) / max(C(H), C(M))
    """
    if not bytes_h and not bytes_m:
        return 0.0

    c_h = get_compressed_size(bytes_h, algorithm)
    c_m = get_compressed_size(bytes_m, algorithm)
    c_hm = get_compressed_size(bytes_h + b"|" + bytes_m, algorithm)

    denom = max(c_h, c_m)
    if denom == 0:
        return 0.0

    ncd = (c_hm - min(c_h, c_m)) / denom
    return round(max(0.0, min(1.0, ncd)), 4)


def compute_bloat_ratio(dag_h: Dict[str, List[str]], dag_m: Dict[str, List[str]]) -> float:
    """
    Вычисляет коэффициент комбинаторного раздувания (Beta):
    Beta = |V(D_M)| / |V(D_H)|
    """
    v_h = len(dag_h)
    v_m = len(dag_m)
    if v_h == 0:
        return float("inf") if v_m > 0 else 1.0
    return round(v_m / v_h, 4)


def evaluate_mlpa(
    boundary_valid: bool,
    kernel_verified: bool,
    dag_h: Dict[str, List[str]],
    dag_m: Dict[str, List[str]],
    kernel_terms_m: Dict[str, str],
    kernel_terms_h: Dict[str, str],
    algorithm: str = "lzma",
    local_ncd_threshold: float = 0.65
) -> Dict[str, Any]:
    """
    Полный расчёт метрик Multi-Level Proof Alignment (MLPA):
    1. Boundary Layer (предусловие 1_sem == 1 и верификация ядром).
    2. Macro-DAG (Delta_struct и Beta).
    3. Micro-Kernel (локализация узлов с высоким NCD_local для точечного рефакторинга).
    """
    if not boundary_valid:
        return {
            "status": "REJECTED_BOUNDARY",
            "reason": "Нарушена семантическая эквивалентность спецификации (1_sem = 0)."
        }

    if not kernel_verified:
        return {
            "status": "REJECTED_KERNEL",
            "reason": "Доказательство не прошло проверку ядра Lean 4 или содержит заглушки."
        }

    # Уровень 2: Macro-DAG
    canon_h = canonicalize_dag(dag_h)
    canon_m = canonicalize_dag(dag_m)
    delta_struct = compute_ncd(canon_h, canon_m, algorithm)
    beta = compute_bloat_ratio(dag_h, dag_m)

    # Уровень 3: Micro-Kernel (поиск аномальных узлов для аудита)
    flagged_nodes = []
    local_scores = {}

    for node, term_m in kernel_terms_m.items():
        # Сравниваем терм узла машины с эталонным узлом (если есть) или базовым шаблоном
        term_h = kernel_terms_h.get(node, "")
        if term_h:
            score = compute_ncd(term_h.encode("utf-8"), term_m.encode("utf-8"), algorithm)
        else:
            # Оценка внутренней энтропии/повторяемости тактического перебора
            raw_len = len(term_m.encode("utf-8"))
            comp_len = get_compressed_size(term_m.encode("utf-8"), algorithm)
            score = round(comp_len / raw_len, 4) if raw_len > 0 else 0.0

        local_scores[node] = score
        if score >= local_ncd_threshold or len(term_m) > 500:
            flagged_nodes.append({
                "node": node,
                "ncd_local": score,
                "term_length_chars": len(term_m),
                "action": "REQUIRED_HUMAN_REFACTORING"
            })

    return {
        "status": "VERIFIED_AND_ANALYZED",
        "metrics": {
            "delta_struct": delta_struct,
            "beta_bloat_ratio": beta,
            "total_nodes_human": len(dag_h),
            "total_nodes_ai": len(dag_m),
            "flagged_nodes_count": len(flagged_nodes)
        },
        "audit_localization": flagged_nodes,
        "local_node_scores": local_scores
    }


if __name__ == "__main__":
    # Демонстрационный прогон на примере двух графов доказательств (Эталон vs ИИ-солвер)

    # Эталонный граф человека (3 концептуальные леммы)
    human_dag = {
        "main_theorem": ["lemma_invariant", "lemma_bound"],
        "lemma_invariant": ["Nat.add_comm"],
        "lemma_bound": ["Nat.le_of_lt"]
    }

    # Граф машины (раздутый граф с вспомогательными леммами-прокладками)
    ai_dag = {
        "main_theorem": ["aux_1", "aux_2", "lemma_bound"],
        "aux_1": ["aux_3", "aux_4"],
        "aux_2": ["aux_4", "Nat.add_comm"],
        "aux_3": ["Nat.zero_add"],
        "aux_4": ["Nat.succ_add"],
        "lemma_bound": ["Nat.le_of_lt"]
    }

    human_terms = {
        "main_theorem": "fun h1 h2 => Nat.le_trans (lemma_invariant h1) (lemma_bound h2)",
        "lemma_invariant": "fun x => Nat.add_comm x 0",
        "lemma_bound": "fun y => Nat.le_of_lt y"
    }

    # Имитация тактического перебора (proof indigestion) в узле aux_3
    ai_terms = {
        "main_theorem": "fun h1 h2 => exact aux_1 h1 (aux_2 h2)",
        "aux_1": "fun a b => Eq.trans (aux_3 a) (aux_4 b)",
        "aux_2": "fun c => Nat.add_comm c 0",
        "aux_3": "Eq.mpr (id (congrArg (fun _a => _a = 0) (Nat.zero_add 0))) (Eq.refl 0) " * 15,
        "aux_4": "fun d => Nat.succ_add d 0",
        "lemma_bound": "fun y => Nat.le_of_lt y"
    }

    report = evaluate_mlpa(
        boundary_valid=True,
        kernel_verified=True,
        dag_h=human_dag,
        dag_m=ai_dag,
        kernel_terms_m=ai_terms,
        kernel_terms_h=human_terms
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))
