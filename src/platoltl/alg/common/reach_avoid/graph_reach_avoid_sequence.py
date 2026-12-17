from typing import TYPE_CHECKING

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import (
    EPSILON,
    AssignmentSet,
    EpsilonType,
    ReachAvoidSequence,
)
from platoltl.ltl.logic.boolean_parser import Node
from platoltl.ltl.logic.utils import synthesize_formula

if TYPE_CHECKING:
    from platoltl.environments.environment import Environment
    from platoltl.environments.wrappers.wrapper import EnvWrapper


class GraphReachAvoidSequence(ReachAvoidSequence):
    """A reach-avoid sequence with both assignment sets and boolean formula graphs."""

    def __init__(
        self,
        reach_avoid: list[tuple[AssignmentSet | EpsilonType, AssignmentSet]],
        reach_avoid_graphs: list[tuple[Node | EpsilonType | None, Node | None]],
        repeat_last: int = 0,
    ):
        """
        Params:
            reach_avoid: A list of pairs of reach and avoid assignments or epsilon.
            reach_avoid_graphs: A list of pairs of reach and avoid boolean formula graphs or epsilon.
            repeat_last: Number of times the last pair should be repeated.
        """
        super().__init__(reach_avoid, repeat_last)
        if len(reach_avoid) != len(reach_avoid_graphs):
            raise ValueError("Assignments and graphs lists must have the same length.")
        self.reach_avoid_graphs = tuple(reach_avoid_graphs)

    @classmethod
    def from_reach_avoid_sequence(
        cls,
        sequence: ReachAvoidSequence,
        env: "Environment | EnvWrapper",
    ) -> "GraphReachAvoidSequence":
        """Creates a GraphReachAvoidSequence from a ReachAvoidSequence.

        Reach/avoid assignment sets are turned into boolean-formula graphs with the
        Espresso minimum-cardinality DNF synthesizer (``synthesize_formula``, the same
        converter StructLTL's ``BooleanReachAvoidSequence`` uses), treating assignments
        outside the environment as don't-cares. This yields a minimal DNF that matches
        the compact-clause shapes a Boolean curriculum trains on. An empty assignment set
        (no reach / no avoid) maps to a ``None`` graph.

        This replaced a per-environment hand-rolled ``assignments_to_graph``. Those were
        verified equivalent (0 semantic mismatches over the 319 distinct reach/avoid
        assignment sets emitted by every eval formula set of all 7 environments) but far
        less compact: their heuristics only covered a few shapes and otherwise fell back
        to canonical DNF over *all* propositions, e.g. an 8-prop warehouse reach
        ``_has_0_ ∧ _has_1_ ∧ ¬_has_2_ ∧ ¬_has_3_ ∧ _xy_0_ ∧ ¬_xy_1_ ∧ ¬_xy_2_ ∧ ¬_xy_3_``
        (14 nodes) where the synthesizer emits ``_has_0_ ∧ _has_1_ ∧ _xy_0_`` (4 nodes).
        """
        all_assignments = frozenset(env.assignments)
        props = env.propositions
        reach_avoid_graphs = []
        for reach_set, avoid_set in sequence.reach_avoid:
            if isinstance(reach_set, EpsilonType):
                reach_graph = EPSILON
            elif reach_set:
                reach_graph = synthesize_formula(reach_set, all_assignments, props)
            else:
                reach_graph = None

            avoid_graph = (
                synthesize_formula(avoid_set, all_assignments, props)
                if avoid_set
                else None
            )
            reach_avoid_graphs.append((reach_graph, avoid_graph))

        return cls(
            list(sequence.reach_avoid),
            reach_avoid_graphs,
            repeat_last=sequence.repeat_last,
        )

    def __hash__(self):
        return hash((self.reach_avoid, self.reach_avoid_graphs, self.repeat_last))

    def __eq__(self, other):
        if not isinstance(other, GraphReachAvoidSequence):
            return False
        return (
            self.reach_avoid == other.reach_avoid
            and self.reach_avoid_graphs == other.reach_avoid_graphs
            and self.repeat_last == other.repeat_last
        )

    def __iter__(self):
        return iter(zip(self.reach_avoid, self.reach_avoid_graphs, strict=False))

    def __getitem__(self, item):
        if isinstance(item, slice):
            if item.start >= len(self.reach_avoid):
                if self.repeat_last <= 0:
                    return []
                return [(self.reach_avoid[-1], self.reach_avoid_graphs[-1])]
            return list(
                zip(self.reach_avoid[item], self.reach_avoid_graphs[item], strict=False)
            )
        if item >= len(self.reach_avoid):
            if self.repeat_last <= 0:
                raise IndexError
            return self.reach_avoid[-1], self.reach_avoid_graphs[-1]
        return self.reach_avoid[item], self.reach_avoid_graphs[item]
