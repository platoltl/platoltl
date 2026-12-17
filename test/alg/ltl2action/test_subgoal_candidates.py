import itertools

import numpy as np
import pytest

from platoltl.alg.ltl2action.closure.formula_closure import FormulaClosureGraph
from platoltl.alg.ltl2action.closure.subgoals import (
    Candidate,
    _split_disjuncts,
    candidate_arrays,
    candidate_subgoals,
    constant_fold,
)
from platoltl.alg.ltl2action.samplers.formula_samplers import (
    BooleanReachAvoidFormulaSampler,
    SimpleReachAvoidFormulaSampler,
)
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import parse as bool_parse
from platoltl.ltl.progression.ltl_parser import parse

PROPS = ("a", "b", "c")
ASSIGNMENTS = tuple(Assignment.zero_or_one_propositions(set(PROPS)))

# Universe where two propositions can hold at once, so conjunctive subgoals are satisfiable.
PAIR_PROPS = ("a", "b", "c", "d")
PAIR_ASSIGNMENTS = tuple(
    Assignment(frozenset(combo))
    for k in range(3)
    for combo in itertools.combinations(PAIR_PROPS, k)
)


class TestConstantFold:
    def test_and_identity(self) -> None:
        assert constant_fold(parse("(a & true)")) == parse("a")
        assert constant_fold(parse("(true & a)")) == parse("a")

    def test_and_annihilator(self) -> None:
        assert constant_fold(parse("(a & false)")) == parse("false")

    def test_or_identity(self) -> None:
        assert constant_fold(parse("(a | false)")) == parse("a")
        assert constant_fold(parse("(false | a)")) == parse("a")

    def test_or_annihilator(self) -> None:
        assert constant_fold(parse("(a | true)")) == parse("true")

    def test_not_constants(self) -> None:
        assert constant_fold(parse("!(true)")) == parse("false")
        assert constant_fold(parse("!(false)")) == parse("true")

    def test_eventually_constants(self) -> None:
        assert constant_fold(parse("F(true)")) == parse("true")
        assert constant_fold(parse("F((a & false))")) == parse("false")

    def test_until_constants(self) -> None:
        assert constant_fold(parse("(!(a) U true)")) == parse("true")
        assert constant_fold(parse("(!(a) U (b & false))")) == parse("false")

    def test_nested_fold(self) -> None:
        # The unsimplified progression shape: Or with a dead left branch.
        assert constant_fold(parse("((false & F(a)) | F(b))")) == parse("F(b)")
        assert constant_fold(parse("((true & F(a)) | F(b))")) == parse("(F(a) | F(b))")


class TestCandidateSubgoals:
    def test_terminal_states(self) -> None:
        assert candidate_subgoals(parse("true")) == ()
        assert candidate_subgoals(parse("false")) == ()

    def test_pure_reach(self) -> None:
        assert candidate_subgoals(parse("F((a) & true)")) == (Candidate(("a",), ()),)

    def test_reach_disjunction(self) -> None:
        assert candidate_subgoals(parse("F((a | b) & F((c) & true))")) == (
            Candidate(("a",), ()),
            Candidate(("b",), ()),
        )

    def test_reach_conjunction(self) -> None:
        assert candidate_subgoals(parse("F((a & b))")) == (Candidate(("a", "b"), ()),)

    def test_reach_conjunction_with_tail(self) -> None:
        assert candidate_subgoals(parse("F((a & b) & F((c) & true))")) == (
            Candidate(("a", "b"), ()),
        )

    def test_reach_conjunction_reassociated(self) -> None:
        # The parser is left-associative, so Spot's n-ary `a & b & F(c)` can arrive with the
        # tail grouped under either And; both must partition into head (a, b) and tail F(c).
        assert candidate_subgoals(parse("F((a & (b & F((c) & true))))")) == (
            Candidate(("a", "b"), ()),
        )
        assert candidate_subgoals(parse("F(((a & b) & F((c) & true)))")) == (
            Candidate(("a", "b"), ()),
        )

    def test_reach_dnf_head(self) -> None:
        # A head mixing a bare proposition and a conjunction: one candidate per clause.
        assert candidate_subgoals(parse("F((a | (b & c)))")) == (
            Candidate(("a",), ()),
            Candidate(("b", "c"), ()),
        )

    def test_reach_avoid(self) -> None:
        assert candidate_subgoals(parse("(!(c) U ((a) & true))")) == (
            Candidate(("a",), (("c",),)),
        )

    def test_reach_avoid_disjunctions(self) -> None:
        assert candidate_subgoals(parse("(!(b | c) U ((a) & F((b) & true)))")) == (
            Candidate(("a",), (("b",), ("c",))),
        )

    def test_spot_rewritten_avoid(self) -> None:
        # Spot may rewrite !(b | c) into !b & !c.
        assert candidate_subgoals(parse("((!(b) & !(c)) U ((a) & true))")) == (
            Candidate(("a",), (("b",), ("c",))),
        )

    def test_conjunctive_avoid(self) -> None:
        # A joint hazard !(b & c): one avoid clause of two literals, violated only when
        # both hold at once.
        assert candidate_subgoals(parse("(!(b & c) U ((a) & true))")) == (
            Candidate(("a",), (("b", "c"),)),
        )

    def test_conjunctive_avoid_demorganed(self) -> None:
        # Spot rewrites !(b & c) into (!b | !c) on the until's left side.
        assert candidate_subgoals(parse("((!(b) | !(c)) U ((a) & true))")) == (
            Candidate(("a",), (("b", "c"),)),
        )

    def test_conjunctive_head_and_avoid(self) -> None:
        assert candidate_subgoals(parse("((!(a) | !(d)) U ((b & c) & true))")) == (
            Candidate(("b", "c"), (("a", "d"),)),
        )

    def test_top_level_or(self) -> None:
        assert candidate_subgoals(parse("(F((a) & true) | (!(c) U ((b) & true)))")) == (
            Candidate(("a",), ()),
            Candidate(("b",), (("c",),)),
        )

    def test_top_level_or_dedup(self) -> None:
        assert candidate_subgoals(
            parse("(F((a) & true) | F((a) & F((b) & true)))")
        ) == (Candidate(("a",), ()),)

    def test_distributed_eventually(self) -> None:
        # Spot distributes F over |: F(b) | F(c & F(a)) arrives as F(b | (c & F(a))).
        assert candidate_subgoals(parse("F((b | (c & F(a))))")) == (
            Candidate(("b",), ()),
            Candidate(("c",), ()),
        )

    def test_embedded_constants(self) -> None:
        # Raw progression output when simplify falls back to the original.
        assert candidate_subgoals(
            parse("((false & F(a)) | F((b) & F((a) & true)))")
        ) == (Candidate(("b",), ()),)

    def test_fallback_disjunct_excluded_f_rooted(self) -> None:
        # Mid-chain state of F(a & (!c U b)) after entering a: the F disjunct is the
        # progression fallback (its tail equals the other disjunct) and must not compete.
        assert candidate_subgoals(
            parse("((!(c) U ((b) & true)) | F((a) & (!(c) U ((b) & true))))")
        ) == (Candidate(("b",), (("c",),)),)

    def test_fallback_disjunct_excluded_u_rooted(self) -> None:
        # Mid-chain state of !c U (a & F(b)) after entering a.
        assert candidate_subgoals(
            parse("(F((b) & true) | (!(c) U ((a) & F((b) & true))))")
        ) == (Candidate(("b",), ()),)

    def test_fallback_disjunct_excluded_conjunctive_head(self) -> None:
        # Mid-chain state of F((a & b) & F(c & d)) after the a-and-b split: the fallback
        # keeps the whole chain, whose head is the split just completed.
        assert candidate_subgoals(parse("(F((c & d)) | F((a & b) & F((c & d))))")) == (
            Candidate(("c", "d"), ()),
        )

    def test_fallback_branch_excluded_inside_distributed_body(self) -> None:
        # Progressing F(b | (c & F(a))) under {c}: the distributed body keeps the genuine
        # finisher b while its c-branch (tail = F(a) = the other disjunct) is a fallback.
        assert candidate_subgoals(
            parse("(F((a) & true) | F((b | (c & F((a) & true)))))")
        ) == (
            Candidate(("a",), ()),
            Candidate(("b",), ()),
        )

    def test_fallback_chain_of_fallbacks(self) -> None:
        # Depth-3 chain two steps in: both fallback disjuncts drop, only the front survives.
        assert candidate_subgoals(
            parse(
                "((F((c) & true) | F((b) & F((c) & true)))"
                " | F((a) & F((b) & F((c) & true))))"
            )
        ) == (Candidate(("c",), ()),)

    def test_fallback_branch_excluded_in_merged_until_body(self) -> None:
        # Spot merges same-guard disjuncts into one body: progressing !a U (c & (!a U b))
        # under {c} arrives as !a U (b | (c & (!a U b))); the c-branch's tail equals the
        # root rebuilt over the sibling branch b.
        assert candidate_subgoals(
            parse("(!(a) U (b | (c & (!(a) U ((b) & true)))))")
        ) == (Candidate(("b",), (("a",),)),)

    def test_fallback_branch_excluded_in_merged_eventually_body(self) -> None:
        assert candidate_subgoals(parse("F((a | (c & F((a) & true))))")) == (
            Candidate(("a",), ()),
        )

    def test_distinct_chains_both_kept(self) -> None:
        # Tails differ, so neither disjunct is a fallback of the other.
        assert candidate_subgoals(
            parse("(F((a) & true) | F((b) & F((c) & true)))")
        ) == (
            Candidate(("a",), ()),
            Candidate(("b",), ()),
        )

    def test_out_of_grammar_raises(self) -> None:
        with pytest.raises(ValueError, match="outside the reach-avoid grammar"):
            candidate_subgoals(parse("G(a)"))
        with pytest.raises(ValueError, match="grammar"):
            candidate_subgoals(parse("(a U b)"))
        # Negation inside a head is not a reach.
        with pytest.raises(ValueError, match="grammar"):
            candidate_subgoals(parse("F((!(a) & b))"))


class TestRealClosures:
    """Every state of a real (Spot-simplified) closure must be extractable."""

    def _closure(self, formula: str, assignments=ASSIGNMENTS) -> FormulaClosureGraph:
        closure = FormulaClosureGraph(formula)
        closure.build(assignments)
        return closure

    @pytest.mark.parametrize(
        "formula",
        [
            "F((a) & true)",
            "F((a | b) & true)",
            "F((a) & F((b) & true))",
            "(!(c) U ((a) & true))",
            "(!(b) U ((a) & F((c) & true)))",
            "F((a | b) & (!(a) U ((c) & true)))",
        ],
    )
    def test_all_states_extractable(self, formula: str) -> None:
        closure = self._closure(formula)
        extracted = [candidate_subgoals(state) for state in closure.formula_graphs]
        # Non-terminal states carry at least one candidate.
        for state, candidates in zip(closure.formula_graphs, extracted, strict=True):
            if constant_fold(state) not in (parse("true"), parse("false")):
                assert candidates, f"no candidates for state {state!r}"

    @pytest.mark.parametrize(
        "formula",
        [
            "F(((a & b)) & true)",
            "F(((a & b)) & F(((c & d)) & true))",
            "(!(c) U ((a & b) & true))",
            "(!((c & d)) U ((a & b) & F((c) & true)))",
            "F(((a & b)) & (!((a & c)) U ((b & d) & true)))",
        ],
    )
    def test_all_states_extractable_conjunctive(self, formula: str) -> None:
        closure = self._closure(formula, PAIR_ASSIGNMENTS)
        for state, candidates in zip(
            closure.formula_graphs,
            [candidate_subgoals(state) for state in closure.formula_graphs],
            strict=True,
        ):
            if constant_fold(state) not in (parse("true"), parse("false")):
                assert candidates, f"no candidates for state {state!r}"

    def test_sampled_formulas_extractable(self) -> None:
        import random

        random.seed(0)
        sampler = SimpleReachAvoidFormulaSampler(
            depth=(1, 2), reach=(1, 2), avoid=(0, 1), propositions=PROPS
        )
        for _ in range(50):
            closure = self._closure(sampler.sample())
            for state in closure.formula_graphs:
                candidate_subgoals(state)

    def test_sampled_conjunctive_formulas_extractable(self) -> None:
        # The X2-style grammar: single-prop and conj2 heads and avoids over a cap-2 universe.
        import random

        random.seed(0)
        single = [bool_parse(p) for p in PAIR_PROPS]
        conj2 = [
            bool_parse(f"{p} & {q}") for p, q in itertools.combinations(PAIR_PROPS, 2)
        ]
        sampler = BooleanReachAvoidFormulaSampler(
            depth=(1, 2),
            reach_formulas=single + conj2,
            avoid_formulas=single + conj2,
            assignments=PAIR_ASSIGNMENTS,
            avoid_prob=0.7,
        )
        for _ in range(50):
            closure = self._closure(sampler.sample(), PAIR_ASSIGNMENTS)
            for state in closure.formula_graphs:
                if constant_fold(state) not in (parse("true"), parse("false")):
                    assert candidate_subgoals(state)

    def test_mid_chain_state_selects_true_subgoal_only(self) -> None:
        # The Or states of a depth-2 chain closure are the post-progression states; each
        # must expose only the true next subgoal, never the restart of the finished leg.
        closure = self._closure("F((a) & (!(c) U ((b) & true)))")
        or_states = [
            state
            for state in closure.formula_graphs
            if _split_disjuncts(constant_fold(state)) != [constant_fold(state)]
        ]
        assert or_states, "closure has no post-progression Or state"
        for state in or_states:
            assert candidate_subgoals(state) == (Candidate(("b",), (("c",),)),)

    def test_mid_chain_conjunctive_state_selects_true_subgoal_only(self) -> None:
        # The second leg's avoid must be disjoint from the first head: the until's left is
        # evaluated at the same step as the head, so an overlap annihilates the progression.
        closure = self._closure(
            "F((a & b) & (!(c) U ((b & d) & true)))", PAIR_ASSIGNMENTS
        )
        or_states = [
            state
            for state in closure.formula_graphs
            if _split_disjuncts(constant_fold(state)) != [constant_fold(state)]
        ]
        assert or_states, "closure has no post-progression Or state"
        for state in or_states:
            assert candidate_subgoals(state) == (Candidate(("b", "d"), (("c",),)),)

    def test_stage2_grammar_states_single_candidate(self) -> None:
        # Stage-2 grammar (depth 1-2, reach 1): with fallbacks excluded every
        # non-terminal state has exactly one candidate.
        import random

        random.seed(0)
        sampler = SimpleReachAvoidFormulaSampler(
            depth=(1, 2), reach=1, avoid=(0, 1), propositions=PROPS
        )
        for _ in range(50):
            closure = self._closure(sampler.sample())
            for state in closure.formula_graphs:
                if constant_fold(state) not in (parse("true"), parse("false")):
                    assert len(candidate_subgoals(state)) == 1

    def test_initial_state_candidates(self) -> None:
        closure = self._closure("(!(c) U ((a | b) & true))")
        initial = closure.formula_graphs[
            list(closure.nodes).index(closure.formula_node)
        ]
        assert set(candidate_subgoals(initial)) == {
            Candidate(("a",), (("c",),)),
            Candidate(("b",), (("c",),)),
        }


class TestCandidateArrays:
    def _closure(self, formula: str, assignments=ASSIGNMENTS) -> FormulaClosureGraph:
        closure = FormulaClosureGraph(formula)
        closure.build(assignments)
        return closure

    def test_shapes_padding_and_alignment(self) -> None:
        closure = self._closure("(!(c) U ((a | b) & true))")
        cand_reach, cand_avoid = candidate_arrays(
            closure,
            PROPS,
            max_closure_states=5,
            max_candidates=4,
            max_reach_literals=2,
            max_avoid_clauses=2,
            max_avoid_literals=2,
        )
        assert cand_reach.shape == (5, 4, 2)
        assert cand_avoid.shape == (5, 4, 2, 2)
        assert cand_reach.dtype == np.int32

        for s, state in enumerate(closure.formula_graphs):
            candidates = candidate_subgoals(state)
            for c, cand in enumerate(candidates):
                for r, lit in enumerate(cand.reach):
                    assert cand_reach[s, c, r] == PROPS.index(lit)
                assert (cand_reach[s, c, len(cand.reach) :] == -1).all()
                for k, clause in enumerate(cand.avoid):
                    for a, atom in enumerate(clause):
                        assert cand_avoid[s, c, k, a] == PROPS.index(atom)
                    assert (cand_avoid[s, c, k, len(clause) :] == -1).all()
                assert (cand_avoid[s, c, len(cand.avoid) :] == -1).all()
            assert (cand_reach[s, len(candidates) :] == -1).all()
        # Rows past the closure's states are all padding.
        assert (cand_reach[closure.num_nodes :] == -1).all()
        assert (cand_avoid[closure.num_nodes :] == -1).all()

    def test_conjunctive_alignment(self) -> None:
        closure = self._closure("(!((c & d)) U ((a & b) & true))", PAIR_ASSIGNMENTS)
        cand_reach, cand_avoid = candidate_arrays(
            closure,
            PAIR_PROPS,
            max_closure_states=5,
            max_candidates=4,
            max_reach_literals=2,
            max_avoid_clauses=2,
            max_avoid_literals=2,
        )
        initial = list(closure.nodes).index(closure.formula_node)
        assert set(cand_reach[initial, 0].tolist()) == {
            PAIR_PROPS.index("a"),
            PAIR_PROPS.index("b"),
        }
        assert set(cand_avoid[initial, 0, 0].tolist()) == {
            PAIR_PROPS.index("c"),
            PAIR_PROPS.index("d"),
        }
        assert (cand_avoid[initial, 0, 1] == -1).all()

    def test_cap_violations_raise(self) -> None:
        closure = self._closure("F((a | b) & true)")
        with pytest.raises(ValueError, match="max_candidates"):
            candidate_arrays(
                closure,
                PROPS,
                max_closure_states=5,
                max_candidates=1,
                max_reach_literals=2,
                max_avoid_clauses=2,
                max_avoid_literals=2,
            )
        with pytest.raises(ValueError, match="max_closure_states"):
            candidate_arrays(
                closure,
                PROPS,
                max_closure_states=1,
                max_candidates=4,
                max_reach_literals=2,
                max_avoid_clauses=2,
                max_avoid_literals=2,
            )
        avoid_closure = self._closure("(!(b | c) U ((a) & true))")
        with pytest.raises(ValueError, match="max_avoid_clauses"):
            candidate_arrays(
                avoid_closure,
                PROPS,
                max_closure_states=5,
                max_candidates=4,
                max_reach_literals=2,
                max_avoid_clauses=1,
                max_avoid_literals=2,
            )
        conj_closure = self._closure("F(((a & b)) & true)", PAIR_ASSIGNMENTS)
        with pytest.raises(ValueError, match="max_reach_literals"):
            candidate_arrays(
                conj_closure,
                PAIR_PROPS,
                max_closure_states=5,
                max_candidates=4,
                max_reach_literals=1,
                max_avoid_clauses=2,
                max_avoid_literals=2,
            )
        joint_avoid_closure = self._closure(
            "(!((b & c)) U ((a) & true))", PAIR_ASSIGNMENTS
        )
        with pytest.raises(ValueError, match="max_avoid_literals"):
            candidate_arrays(
                joint_avoid_closure,
                PAIR_PROPS,
                max_closure_states=5,
                max_candidates=4,
                max_reach_literals=2,
                max_avoid_clauses=2,
                max_avoid_literals=1,
            )

    def test_unknown_proposition_raises(self) -> None:
        closure = self._closure("F((a) & true)")
        with pytest.raises(ValueError, match="not in the alphabet"):
            candidate_arrays(
                closure,
                ("b", "c"),
                max_closure_states=5,
                max_candidates=4,
                max_reach_literals=2,
                max_avoid_clauses=2,
                max_avoid_literals=2,
            )
