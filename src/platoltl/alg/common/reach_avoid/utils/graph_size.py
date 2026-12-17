"""Node/edge counting for Boolean-formula graphs.

Shared by the two places that must agree on how big a ``JaxGraphReachAvoidSequence``
node/edge buffer has to be: eval-time formula preprocessing
(:mod:`platoltl.alg.common.reach_avoid.utils.preprocessing`) and train-time curriculum
construction (:mod:`platoltl.alg.common.samplers.utils.graph_sizing`).
"""

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EpsilonType
from platoltl.ltl.logic.boolean_parser import (
    AndNode,
    MultiAndNode,
    MultiOrNode,
    Node,
    NotNode,
    OrNode,
)


def compute_graph_size(node: Node | EpsilonType | None) -> tuple[int, int]:
    """Counts the nodes and edges in a Boolean formula graph.

    ``None`` (no reach / no avoid, i.e. the padding graph) and ``EPSILON`` are both
    single-node graphs with no edges, matching how ``_convert_to_arrays`` materialises
    them.

    Mirrors ``_convert_to_arrays`` exactly, including its asymmetry: ``Node`` has no
    ``__eq__``/``__hash__``, so a subformula is shared only when it is the *same object*
    — two structurally identical but separately constructed subtrees count twice — and
    an edge is counted per parent-child occurrence even when the child is shared.
    """
    if node is None or isinstance(node, EpsilonType):
        return 1, 0

    nodes = set()
    edges = 0

    def traverse(n):
        nonlocal edges
        if n in nodes:
            return
        nodes.add(n)

        children = []
        if isinstance(n, MultiAndNode | MultiOrNode):
            children = n.operands
        elif isinstance(n, AndNode | OrNode):
            children = [n.left, n.right]
        elif isinstance(n, NotNode):
            children = [n.operand]

        for child in children:
            edges += 1
            traverse(child)

    traverse(node)
    return len(nodes), edges
