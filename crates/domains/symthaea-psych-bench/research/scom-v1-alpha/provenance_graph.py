#!/usr/bin/env python3
"""Synthetic provenance DAG: derived HDC/text objects inherit all source roots."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class ProvenanceNode:
    ref: str
    parents: tuple[str, ...]
    transform_id: str | None
    receipt_ref: str | None = None

class ProvenanceGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, ProvenanceNode] = {}

    @staticmethod
    def _required(value: object, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value

    def add_source(self, ref: str) -> None:
        self._required(ref, "ref")
        if ref in self._nodes:
            raise ValueError("duplicate provenance ref")
        self._nodes[ref] = ProvenanceNode(ref, (), None)

    def derive(self, output_ref: str, parent_refs: Iterable[str], *, transform_id: str,
               receipt_ref: str | None = None) -> None:
        self._required(output_ref, "output_ref")
        self._required(transform_id, "transform_id")
        parents = tuple(parent_refs)
        if not parents:
            raise ValueError("derived object must declare at least one parent")
        if any(not isinstance(x, str) or not x.strip() for x in parents):
            raise ValueError("parent refs must be non-empty strings")
        if len(set(parents)) != len(parents):
            raise ValueError("duplicate parent ref")
        if output_ref in self._nodes:
            raise ValueError("provenance ref already exists")
        missing = sorted(set(parents) - self._nodes.keys())
        if missing:
            raise ValueError(f"unknown parent refs: {missing}")
        if receipt_ref is not None:
            self._required(receipt_ref, "receipt_ref")
        self._nodes[output_ref] = ProvenanceNode(output_ref, parents, transform_id, receipt_ref)

    def node(self, ref: str) -> ProvenanceNode:
        try:
            return self._nodes[ref]
        except KeyError as exc:
            raise ValueError(f"unknown provenance ref: {ref}") from exc

    def roots(self, ref: str) -> tuple[str, ...]:
        node = self.node(ref)
        if not node.parents:
            return (node.ref,)
        roots: set[str] = set()
        for parent in node.parents:
            roots.update(self.roots(parent))
        return tuple(sorted(roots))

    def transformations(self, ref: str) -> tuple[str, ...]:
        self.node(ref)
        seen: set[str] = set()
        ordered: list[str] = []
        def visit(current: str) -> None:
            node = self.node(current)
            for parent in node.parents:
                visit(parent)
            if node.transform_id is not None and node.transform_id not in seen:
                seen.add(node.transform_id)
                ordered.append(node.transform_id)
        visit(ref)
        return tuple(ordered)

    def verify_declared_roots(self, ref: str, declared_roots: Iterable[str]) -> bool:
        declared = tuple(declared_roots)
        if any(not isinstance(x, str) or not x.strip() for x in declared):
            return False
        return tuple(sorted(set(declared))) == self.roots(ref)

    def contains(self, ref: str) -> bool:
        return ref in self._nodes
