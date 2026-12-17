"""
Implements search for paths in an LDBA that lead to accepting loops. Follows Algorithm 1
from DeepLTL (https://arxiv.org/abs/2410.04631).
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, overload

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import (
    EPSILON,
    EpsilonType,
    ReachAvoidSequence,
)
from platoltl.ltl.automata import LDBA, LDBATransition
from platoltl.ltl.logic.assignment import Assignment

AvoidSets = Literal["all", "regressions", "sinks"]


def compute_sequences(  # noqa: PLR0915
    ldba: LDBA, num_loops: int = 1, avoid_sets: AvoidSets = "regressions"
) -> dict[int, list[ReachAvoidSequence]]:
    """Computes the set of reach-avoid sequences for each LDBA state.

    ``avoid_sets`` selects the extraction heuristic, in decreasing strictness:

    - ``"all"``: paths as for ``"regressions"``, but each leg avoids every non-epsilon,
      non-self transition from its source that does not land on the leg's target state.
    - ``"regressions"``: banks are closed under progression — a non-initial state's
      sequences are the tails of the initial state's, avoid sets carried, so an avoid
      attached under the initial state's context (a transition regressing back along the
      flown path) survives into the state where it binds. States on no initial path
      (reachable only by violating a flown avoid) fall back to a search rooted at
      themselves.
    - ``"sinks"``: every state is compiled as its own DFS root with empty context — a leg
      avoids only what is fatal or regressive from that root's perspective, and a
      regression along the flown path re-emits as an alternative reach path.
    """
    if avoid_sets not in ("all", "regressions", "sinks"):
        raise ValueError(
            f"Unknown avoid_sets mode {avoid_sets!r}; expected 'all', 'regressions', or 'sinks'."
        )

    num_loops = 0 if ldba.is_finite_specification() else num_loops

    ### Helper functions ###
    def check_path_contained(path1: Path, path2: Path) -> bool:
        assert len(path2) < len(path1)
        p1 = [t[0].valid_assignments for t in path1]
        p2 = [t[0].valid_assignments for t in path2]
        acc_pos = 0
        found = False
        for p in p1:
            if p.issubset(p2[acc_pos]):
                acc_pos += 1
                if acc_pos == len(path2):
                    found = True
                    break
        return found

    def prune_paths(paths: list[Path]) -> list[Path]:
        to_remove = set()
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                if i in to_remove or j in to_remove:
                    continue
                if len(paths[i]) < len(paths[j]) and check_path_contained(
                    paths[j], paths[i]
                ):
                    to_remove.add(j)
                elif len(paths[i]) > len(paths[j]) and check_path_contained(
                    paths[i], paths[j]
                ):
                    to_remove.add(i)
                if i in to_remove:
                    break
        paths = [paths[i] for i in range(len(paths)) if i not in to_remove]
        return paths

    ### Main DFS function ###
    def dfs(
        state: int,
        current_path: list[LDBATransition],
        state_to_path_index: dict[int, int],
        accepting_transition: LDBATransition | None,
    ) -> list[Path]:
        """
        Performs a depth-first search on the LDBA to find all simple paths leading to an accepting loop.
        """
        state_to_path_index[state] = len(current_path)
        neg_transitions = set()
        paths = []
        for transition in ldba.state_to_transitions[state]:
            scc = ldba.state_to_scc[transition.target]
            if scc.bottom and not scc.accepting:
                neg_transitions.add(transition)
            else:
                current_path.append(transition)
                stays_in_scc = scc == ldba.state_to_scc[transition.source]
                updated_accepting_transition = accepting_transition
                if transition.accepting and stays_in_scc:
                    updated_accepting_transition = transition
                if transition.target in state_to_path_index:  # found cycle
                    if (
                        updated_accepting_transition
                        in current_path[state_to_path_index[transition.target] :]
                    ):
                        # found accepting cycle
                        path = Path(
                            reach_avoid=[],
                            loop_index=state_to_path_index[transition.target],
                        )
                        future_paths = [path]
                    else:
                        # found non-accepting cycle
                        current_path.pop()
                        if transition.source != transition.target:
                            neg_transitions.add(transition)
                        continue
                else:
                    future_paths = dfs(
                        transition.target,
                        current_path,
                        state_to_path_index,
                        updated_accepting_transition,
                    )
                    if len(future_paths) == 0:
                        neg_transitions.add(transition)
                for fp in future_paths:
                    # avoid transitions can only be added once the recursion is finished, so only set() for now
                    paths.append(fp.prepend(transition, set()))
                current_path.pop()

        del state_to_path_index[state]
        paths = prune_paths(paths)
        for path in paths:
            path[0][1].update(neg_transitions)  # now we update the negative transitions
            # Note: our implementation differs from DeepLTL here, since we do not evaluate
            # the value function to decide which negative transitions to include. Instead,
            # we only include negative transitions that lead to sink states, or back along
            # the current path.
        return paths

    ### Suffix closure ###
    def suffix_banks(root_paths: list[Path]) -> dict[int, list[Path]]:
        """bank[s] = the tails-at-s of the root paths; positions inside the accepting loop
        get the loop's rotation."""
        bank: dict[int, list[Path]] = defaultdict(list)
        for path in root_paths:
            for i in range(len(path)):
                source = path[i][0].source
                if i < path.loop_index:
                    bank[source].append(Path(path[i:], path.loop_index - i))
                else:
                    bank[source].append(Path(path[i:] + path[path.loop_index : i], 0))
        return bank

    def merge_suffixes(paths: list[Path]) -> list[Path]:
        """Merges structurally identical suffixes, unioning per-leg avoids into fresh sets
        (the originals are shared with the root paths and must not be mutated)."""
        merged: dict[tuple, Path] = {}
        for path in paths:
            key = (
                tuple((t.source, t.target, t.label) for t, _ in path.reach_avoid),
                path.loop_index,
            )
            if key not in merged:
                merged[key] = Path(
                    [(t, set(a)) for t, a in path.reach_avoid], path.loop_index
                )
            else:
                for (_, avoid), (_, extra) in zip(
                    merged[key].reach_avoid, path.reach_avoid, strict=True
                ):
                    avoid.update(extra)
        return list(merged.values())

    def all_avoids(path: Path) -> Path:
        """Rewrites each leg's avoid set to every non-epsilon, non-self sibling whose target
        is not the leg's target state."""
        return Path(
            [
                (
                    reach,
                    {
                        t
                        for t in ldba.state_to_transitions[reach.source]
                        if not t.is_epsilon()
                        and t.target not in (t.source, reach.target)
                    },
                )
                for reach, _ in path.reach_avoid
            ],
            path.loop_index,
        )

    ### Compute sequences for each state ###
    if ldba.initial_state is None:
        raise ValueError("LDBA not initialized.")
    state_to_sequences = {}
    if avoid_sets == "sinks":
        for state in ldba.states:
            if state not in ldba.state_to_scc:
                state_to_sequences[state] = []
                continue
            paths = dfs(state, [], {}, None)
            state_to_sequences[state] = [path.to_sequence(num_loops) for path in paths]
        return state_to_sequences

    bank = suffix_banks(dfs(ldba.initial_state, [], {}, None))
    for state in ldba.states:
        if state not in ldba.state_to_scc:
            state_to_sequences[state] = []
            continue
        paths = prune_paths(merge_suffixes(bank[state]))
        if not paths:
            paths = dfs(state, [], {}, None)
        if avoid_sets == "all":
            paths = [all_avoids(path) for path in paths]
        state_to_sequences[state] = [path.to_sequence(num_loops) for path in paths]
    return state_to_sequences


@dataclass
class Path:
    reach_avoid: list[tuple[LDBATransition, set[LDBATransition]]]
    loop_index: int

    def __len__(self):
        return len(self.reach_avoid)

    @overload
    def __getitem__(self, item: int) -> tuple[LDBATransition, set[LDBATransition]]: ...

    @overload
    def __getitem__(
        self, item: slice
    ) -> list[tuple[LDBATransition, set[LDBATransition]]]: ...

    def __getitem__(
        self, item: int | slice
    ) -> (
        tuple[LDBATransition, set[LDBATransition]]
        | list[tuple[LDBATransition, set[LDBATransition]]]
    ):
        return self.reach_avoid[item]

    def prepend(self, reach: LDBATransition, avoid: set[LDBATransition]) -> "Path":
        return Path([(reach, avoid)] + self.reach_avoid, self.loop_index)

    def to_sequence(self, num_loops: int) -> ReachAvoidSequence:
        seq = [
            self.reach_avoid_to_assignments(r, a)
            for r, a in self.reach_avoid[: self.loop_index]
        ]
        loop = [
            self.reach_avoid_to_assignments(r, a)
            for r, a in self.reach_avoid[self.loop_index :]
        ]
        seq = seq + loop * num_loops
        return ReachAvoidSequence(seq)

    @staticmethod
    def reach_avoid_to_assignments(
        reach: LDBATransition, avoid: set[LDBATransition]
    ) -> tuple[frozenset[Assignment] | EpsilonType, frozenset[Assignment]]:
        all_avoid = [a.valid_assignments for a in avoid]
        all_avoid = set() if not all_avoid else set.union(*all_avoid)
        updated_reach = (
            EPSILON if reach.is_epsilon() else frozenset(reach.valid_assignments)
        )
        return updated_reach, frozenset(all_avoid)
