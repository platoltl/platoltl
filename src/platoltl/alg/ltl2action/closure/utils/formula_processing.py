"""Utility functions for pre-processing formulas into a normal form suitable for LTL2Action."""

from platoltl.ltl.progression.ltl_parser import ImplicationNode, LTLNode, NotNode, OrNode


def replace_implication(formula: LTLNode) -> LTLNode:
    """Replaces all implications in the formula with their equivalent disjunction form."""

    if isinstance(formula, ImplicationNode):
        left = replace_implication(formula.left)
        right = replace_implication(formula.right)
        return OrNode(NotNode(left), right)
    else:
        # Recursively process child nodes
        for attr in dir(formula):
            child = getattr(formula, attr)
            if isinstance(child, LTLNode):
                replaced_child = replace_implication(child)
                setattr(formula, attr, replaced_child)
        return formula
