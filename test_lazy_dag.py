#!/usr/bin/env python3

import dataclasses
from enum import Enum
import unittest
from typing import List, Set

from lazy_dag import (
    LazyBuilder,
    LazyDict,
    LazyIf,
    LazyList,
    LazyNode,
    LazyRef,
    LazyRegistry,
    TypedLazyBuilder,
    extract_nodes,
    lazy_func,
    lazy_if,
    resolve_structure,
)


class SampleMode(Enum):
    FAST = 1
    SAFE = 2


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenPoint:
    x: float | LazyNode
    y: float | LazyNode
    mode: SampleMode = SampleMode.FAST


@dataclasses.dataclass
class NestedSpec:
    name: str
    point: FrozenPoint
    tags: Set[str] = dataclasses.field(default_factory=set)
    values: List[int] = dataclasses.field(default_factory=list)


class NestedSpecBuilder(TypedLazyBuilder[NestedSpec], model=NestedSpec):
    pass


class TestLazyDAG(unittest.TestCase):
    def test_lazy_evaluation_and_memoization(self):
        call_count = 0

        @lazy_func
        def expensive_add(x: int, y: int) -> int:
            nonlocal call_count
            call_count += 1
            return x + y

        a = LazyNode(2, name="a")
        b = LazyNode(3, name="b")
        shared = expensive_add(a, b)
        top = (shared * 10) + (shared * 100)
        unused = expensive_add(a, 999)

        self.assertEqual(call_count, 0)
        self.assertEqual(top.compute(), 550)
        self.assertEqual(call_count, 1)
        self.assertFalse(unused._evaluated)

    def test_cycle_detection(self):
        ref_a = LazyRef("a")
        ref_b = LazyRef("b")
        node_a = ref_b + 1
        node_b = ref_a + 1
        ref_a.bind(node_a)
        ref_b.bind(node_b)

        with self.assertRaises(ValueError):
            node_a.compute()

    def test_operators_including_custom_dsl(self):
        x = LazyNode(10, name="x")
        y = LazyNode(-4, name="y")

        self.assertEqual((-x + abs(y)).compute(), -6)
        self.assertEqual((+x * 2 - 5).compute(), 15)
        self.assertEqual((x // 3 + x % 3).compute(), 4)
        self.assertEqual((LazyNode(2) ** 3).compute(), 8)
        self.assertEqual(round(LazyNode(3.14159), 2).compute(), 3.14)
        self.assertEqual((~LazyNode(0)).compute(), -1)

        cond = ((x > 5) & (y < 0)) | (x == 999)
        self.assertTrue(cond.compute())
        self.assertTrue((x != y).compute())
        self.assertFalse(((x <= 5) ^ (y >= 0)).compute())

        class DSLBox:
            def __init__(self, val):
                self.val = val

            def __rshift__(self, other):
                return DSLBox(self.val + other)

            def __matmul__(self, other):
                return DSLBox(self.val * other)

        box_node = LazyNode(DSLBox(3), name="box")
        chained = (box_node >> 7) @ 5
        self.assertEqual(chained.compute().val, 50)

    def test_getitem_and_getattr(self):
        data = LazyNode({"items": [FrozenPoint(x=12.5, y=34.0)]}, name="data")
        idx = LazyNode(0, name="idx")

        x_node = data["items"][idx].x
        self.assertEqual(x_node.compute(), 12.5)

        with self.assertRaises(AttributeError):
            _ = data._private_field

    def test_lazy_if_short_circuit(self):
        executed = []

        @lazy_func
        def branch_true() -> str:
            executed.append("true")
            return "T"

        @lazy_func
        def branch_false() -> str:
            executed.append("false")
            return "F"

        node_t = lazy_if(LazyNode(True), branch_true(), branch_false())
        self.assertEqual(node_t.compute(), "T")
        self.assertEqual(executed, ["true"])

        executed.clear()
        node_f = lazy_if(LazyNode(False), branch_true(), branch_false())
        self.assertEqual(node_f.compute(), "F")
        self.assertEqual(executed, ["false"])

    def test_dynamic_containers_and_invalidation(self):
        a = LazyNode(10, name="a")
        b = LazyNode(20, name="b")
        c = LazyNode(30, name="c")

        dyn_list = LazyList([a])
        dyn_dict = LazyDict({"list": dyn_list})

        @lazy_func
        def process(payload: dict) -> int:
            return sum(payload["list"]) + payload.get("extra", 0)

        res = process(dyn_dict)
        dyn_list.append(b)
        dyn_dict["extra"] = c
        self.assertEqual(res.compute(), 60)

        dyn_list[0] = 100
        del dyn_dict["extra"]
        res.invalidate()
        self.assertEqual(res.compute(), 120)

    def test_frozen_dataclass_enum_and_set_resolution(self):
        """frozen=True, slots=True な dataclass、Enum、set の再帰解決と無限再帰防止を検証"""
        reg = LazyRegistry()
        pt = FrozenPoint(x=reg.ref("px") * 2, y=10.0, mode=SampleMode.SAFE)
        spec = NestedSpec(name="test", point=pt, tags={"base", reg.ref("dyn_tag")}, values=[1, 2])

        reg.register("spec", spec)
        reg.register("px", 5.0)
        reg.register("dyn_tag", "extra")

        reg.validate()
        resolved: NestedSpec = reg.compute("spec")

        self.assertEqual(resolved.point, FrozenPoint(x=10.0, y=10.0, mode=SampleMode.SAFE))
        self.assertEqual(resolved.tags, {"base", "extra"})

    def test_registry_out_of_order_and_validation(self):
        reg = LazyRegistry()

        @reg.define("total", deps=["sub", "tax"])
        def calc_total(sub: int, tax: int) -> int:
            return sub + tax

        reg.register("tax", reg.ref("sub") // 10)

        with self.assertRaises(RuntimeError):
            reg.validate()

        reg.register("sub", 200)
        reg.validate()
        self.assertEqual(reg.compute("total"), 220)

        with self.assertRaises(ValueError):
            reg.register("sub", 300)

    def test_typed_builder_and_prototype_clone(self):
        reg = LazyRegistry()

        base = (
            NestedSpecBuilder("Base")
            .name("base")
            .point(FrozenPoint(x=reg.ref("x0"), y=0.0))
            .add_values(10)
        )

        derived = (
            base.clone("Derived")
            .name("derived")
            .add_values(20)
        )

        reg.register("base", base.build())
        reg.register("derived", derived.build())
        reg.register("x0", 42.0)

        reg.validate()
        b_res: NestedSpec = reg.compute("base")
        d_res: NestedSpec = reg.compute("derived")

        self.assertEqual(b_res.name, "base")
        self.assertEqual(b_res.values, [10])
        self.assertEqual(b_res.point.x, 42.0)

        self.assertEqual(d_res.name, "derived")
        self.assertEqual(d_res.values, [10, 20])
        self.assertEqual(d_res.point.x, 42.0)


if __name__ == "__main__":
    unittest.main()
