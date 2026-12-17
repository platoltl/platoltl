import functools
import itertools
import os
from dataclasses import dataclass

from sympy import SOPform, Symbol
from sympy.logic.boolalg import And, BooleanFalse, BooleanTrue, Not, Or

from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import (
    BooleanNode,
    FalseNode,
    MultiAndNode,
    MultiOrNode,
    NotNode,
    VarNode,
)

# Selects the Boolean-synthesis backend used by synthesize_formula. Read once at import
# (like PLATOLTL_DETERMINISTIC); changing it mid-process won't re-dispatch cached results.
_SYNTHESIS_BACKEND = (
    os.environ.get("PLATOLTL_SYNTHESIS_BACKEND", "espresso").strip().lower()
)
if _SYNTHESIS_BACKEND not in ("espresso", "sopform"):
    raise ValueError(
        "PLATOLTL_SYNTHESIS_BACKEND must be 'espresso' or 'sopform', "
        f"got {_SYNTHESIS_BACKEND!r}"
    )


@functools.cache
def compute_sat(
    graph: BooleanNode, all_assignments: tuple[Assignment, ...]
) -> frozenset[Assignment]:
    """Computes the set of assignments that satisfy a given Boolean formula. Cached."""
    return frozenset(a for a in all_assignments if graph.eval(a))


@functools.cache
def synthesize_formula(
    target_assignments: frozenset[Assignment],
    possible_assignments: frozenset[Assignment],
    props: tuple[str, ...],
) -> BooleanNode:
    """
    Generates a minimal Boolean formula that is true for 'target_assignments'
    and false for the rest of 'possible_assignments'. Cached.

    Any assignment NOT in 'possible_assignments' is treated as a 'don't care',
    allowing the solver to simplify the logic further.

    The backend is selected by the PLATOLTL_SYNTHESIS_BACKEND env var:
      - 'espresso' (default): minimum-cardinality DNF over the ON/OFF sets only;
        never materializes the 2^N truth table, so it stays tractable for large N.
      - 'sopform': SymPy Quine-McCluskey over the full 2^N truth table; exact but
        intractable once the number of propositions is large (~N>=12).
    Both guarantee minimum clause count; they can differ only in tie-break
    representative when a function has several equal-cardinality minimum covers.
    """
    if _SYNTHESIS_BACKEND == "sopform":
        return _synthesize_sopform(target_assignments, possible_assignments, props)
    return _synthesize_espresso(target_assignments, possible_assignments, props)


def _synthesize_sopform(
    target_assignments: frozenset[Assignment],
    possible_assignments: frozenset[Assignment],
    props: tuple[str, ...],
) -> BooleanNode:
    """Quine-McCluskey synthesis via SymPy's SOPform over the full 2^N truth table."""
    targets = set(target_assignments)
    possible = set(possible_assignments)

    # 1. Identify all variables (propositions) involved in the universe
    all_props: set[str] = set(props)

    assert all_props, "No propositions provided for formula synthesis."

    # Sort variables to ensure deterministic ordering for SymPy
    sorted_vars = sorted(all_props)
    sympy_vars = [Symbol(v) for v in sorted_vars]

    # 2. Helper to convert an Assignment to a binary tuple based on sorted_vars
    def to_bit_pattern(assignment: "Assignment") -> tuple[int, ...]:
        return tuple(1 if v in assignment else 0 for v in sorted_vars)

    # 3. Categorize truth table inputs
    # We map every possible combination of variables to ON (minterms) or DC (don't cares).
    target_patterns = {to_bit_pattern(a) for a in targets}
    universe_patterns = {to_bit_pattern(a) for a in possible}

    minterms = []
    dontcares = []

    # Iterate through all theoretically possible binary combinations (2^N)
    for pattern in itertools.product([0, 1], repeat=len(sorted_vars)):
        if pattern in target_patterns:
            minterms.append(pattern)
        elif pattern not in universe_patterns:
            # If it's not in the universe of valid assignments, we don't care.
            dontcares.append(pattern)

    # 4. Use SymPy to generate the minimized Sum of Products (SOP)
    # SOPform uses Quine-McCluskey algorithm
    expr = SOPform(sympy_vars, minterms, dontcares=dontcares)

    # 5. Convert SymPy expression to graph
    return sympy_to_graph(expr, sorted_vars)


def _synthesize_espresso(
    target_assignments: frozenset[Assignment],
    possible_assignments: frozenset[Assignment],
    props: tuple[str, ...],
) -> BooleanNode:
    """Minimum-cardinality DNF synthesis over the ON/OFF sets only (Espresso-style).

    Enumerates the complete set of prime implicants (each PI through an ON minterm m
    is a minimal hitting set of the distinguishing-literal families
    { {i : m[i] != o[i]} : o in OFF }, fixing m on the hit vars) and selects a
    provably minimum-cardinality cover by exact unate covering. Cost scales with
    |ON|/|OFF|/#prime-implicants instead of 2^N, so it stays tractable for large N.
    """
    all_props: set[str] = set(props)
    assert all_props, "No propositions provided for formula synthesis."
    sorted_vars = sorted(all_props)
    n = len(sorted_vars)

    def bits(assignment: "Assignment") -> tuple[int, ...]:
        return tuple(1 if v in assignment else 0 for v in sorted_vars)

    targets = set(target_assignments)
    on = {bits(a) for a in targets}
    off = {bits(a) for a in possible_assignments if a not in targets}

    if not on:
        return FalseNode()
    if not off:
        # target covers the whole universe; everything else is don't-care -> tautology
        first_var = VarNode(sorted_vars[0])
        return MultiOrNode([first_var, NotNode(first_var)])

    off = list(off)

    # A cube through minterm m is OFF-disjoint iff, for every OFF point o, it keeps a
    # literal on some var where m and o differ. So each prime implicant through m
    # corresponds to a MINIMAL HITTING SET of { {i : m[i] != o[i]} : o in OFF }.
    def minimal_hitting_sets(
        family: list[frozenset[int]],
    ) -> list[frozenset[int]]:
        found: set[frozenset[int]] = set()

        def rec(partial: frozenset[int], remaining: list[frozenset[int]]) -> None:
            if not remaining:
                found.add(partial)
                return
            s = min(remaining, key=len)
            for e in s:
                rec(partial | {e}, [r for r in remaining if e not in r])

        rec(frozenset(), family)
        return [h for h in found if not any(o < h for o in found)]

    all_pis: set[tuple[int | None, ...]] = set()
    for m in on:
        family = [frozenset(i for i in range(n) if m[i] != o[i]) for o in off]
        for hs in minimal_hitting_sets(family):
            all_pis.add(tuple(m[i] if i in hs else None for i in range(n)))

    def covers(cube: tuple[int | None, ...], m: tuple[int, ...]) -> bool:
        return all(cube[i] is None or cube[i] == m[i] for i in range(n))

    cov = {pi: frozenset(m for m in on if covers(pi, m)) for pi in all_pis}

    # exact minimum set cover over the prime implicants (branch and bound)
    best: dict = {"sel": None, "size": float("inf")}

    def search(remaining: frozenset, chosen: list) -> None:
        if len(chosen) >= best["size"]:
            return
        if not remaining:
            best["sel"] = list(chosen)
            best["size"] = len(chosen)
            return
        # branch on the hardest-to-cover minterm, trying larger PIs first
        m = min(remaining, key=lambda mm: sum(1 for pi in all_pis if mm in cov[pi]))
        cands = sorted(
            (pi for pi in all_pis if m in cov[pi]), key=lambda pi: -len(cov[pi])
        )
        for pi in cands:
            if pi in chosen:
                continue
            search(remaining - cov[pi], chosen + [pi])

    search(frozenset(on), [])

    # canonical ordering for determinism
    selected = sorted(
        best["sel"], key=lambda c: tuple(-1 if x is None else x for x in c)
    )

    def cube_to_node(cube: tuple[int | None, ...]) -> BooleanNode:
        lits: list[BooleanNode] = []
        for i in range(n):
            if cube[i] is None:
                continue
            var = VarNode(sorted_vars[i])
            lits.append(var if cube[i] == 1 else NotNode(var))
        return lits[0] if len(lits) == 1 else MultiAndNode(lits)

    if len(selected) == 1:
        return cube_to_node(selected[0])
    return MultiOrNode([cube_to_node(c) for c in selected])


def sympy_to_graph(expr, sorted_vars_names: list[str]) -> BooleanNode:
    """Recursively converts a SymPy boolean expression to a custom graph object."""
    if expr == True or isinstance(expr, BooleanTrue):  # noqa: E712
        first_var = VarNode(sorted_vars_names[0])
        return MultiOrNode([first_var, NotNode(first_var)])  # Tautology
    if expr == False or isinstance(expr, BooleanFalse):  # noqa: E712
        return FalseNode()

    if isinstance(expr, Symbol):
        return VarNode(str(expr))

    if isinstance(expr, Not):
        return NotNode(sympy_to_graph(expr.args[0], sorted_vars_names))

    if isinstance(expr, And):
        operands = [sympy_to_graph(arg, sorted_vars_names) for arg in expr.args]
        return MultiAndNode(operands)

    if isinstance(expr, Or):
        operands = [sympy_to_graph(arg, sorted_vars_names) for arg in expr.args]
        return MultiOrNode(operands)

    raise ValueError(f"Unknown SymPy expression type: {type(expr)}")


@dataclass(frozen=True)
class Clause:
    pos: frozenset[str]
    neg: frozenset[str]

    def __repr__(self) -> str:
        pos_str = " ∧ ".join(sorted(self.pos)) if self.pos else "True"
        neg_str = " ∧ ".join(f"¬{v}" for v in sorted(self.neg)) if self.neg else "True"
        if self.pos and self.neg:
            return f"({pos_str} ∧ {neg_str})"
        elif self.pos:
            return f"({pos_str})"
        else:
            return f"({neg_str})"


@functools.cache
def formula_to_clauses(formula: BooleanNode | None) -> list[Clause]:
    """Converts a given Boolean formula in DNF into a list of clauses.

    Args:
        formula: The Boolean formula (in DNF) as a Node.

    Returns:
        A list of Clause objects representing the DNF clauses.
    """
    if formula is None:
        return []

    if isinstance(formula, FalseNode):
        return []

    if isinstance(formula, VarNode):
        return [Clause(pos=frozenset({formula.name}), neg=frozenset())]

    if isinstance(formula, NotNode) and isinstance(formula.operand, VarNode):
        return [Clause(pos=frozenset(), neg=frozenset({formula.operand.name}))]

    if isinstance(formula, MultiOrNode):
        clauses = []
        for operand in formula.operands:
            operand_clauses = formula_to_clauses(operand)
            if len(operand_clauses) != 1:
                raise ValueError(
                    "Each operand in OR node must correspond to a single clause."
                )
            clauses.extend(operand_clauses)
        return clauses

    if isinstance(formula, MultiAndNode):
        pos = set()
        neg = set()
        for operand in formula.operands:
            if isinstance(operand, VarNode):
                pos.add(operand.name)
            elif isinstance(operand, NotNode) and isinstance(operand.operand, VarNode):
                neg.add(operand.operand.name)
            else:
                raise ValueError("Invalid operand in AND node for DNF conversion.")
        return [Clause(pos=frozenset(pos), neg=frozenset(neg))]

    raise ValueError("Formula must be in Disjunctive Normal Form (DNF).")


def push_down_nots(node: BooleanNode) -> BooleanNode:
    """Pushes NOT operators down to the variable level using De Morgan's laws."""
    if isinstance(node, NotNode):
        operand = node.operand
        if isinstance(operand, NotNode):
            return push_down_nots(operand.operand)
        elif isinstance(operand, MultiAndNode):
            return MultiOrNode([push_down_nots(NotNode(op)) for op in operand.operands])
        elif isinstance(operand, MultiOrNode):
            return MultiAndNode(
                [push_down_nots(NotNode(op)) for op in operand.operands]
            )
        elif isinstance(operand, VarNode):
            return node  # Already at variable level
        else:
            raise ValueError("Unsupported node type for NOT push down.")
    elif isinstance(node, MultiAndNode):
        return MultiAndNode([push_down_nots(op) for op in node.operands])
    elif isinstance(node, MultiOrNode):
        return MultiOrNode([push_down_nots(op) for op in node.operands])
    else:
        return node  # VarNode or other nodes remain unchanged
