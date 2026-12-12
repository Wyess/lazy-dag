import copy
import dataclasses
from enum import Enum
import operator
from typing import (
    Any, Callable, Dict, Generator, Generic, List,
    Optional, Set, Type, TypeVar, get_origin
)

T = TypeVar("T")


class LazyNode:
    """遅延評価と依存関係（DAG）の自動記録を行う基本ノード"""

    def __init__(
        self,
        value: Any = None,
        op: Optional[Callable[..., Any]] = None,
        parents: Optional[List['LazyNode']] = None,
        name: str = ""
    ):
        self._value = value
        self._op = op
        self._parents: List['LazyNode'] = parents or []
        self.name = name or f"Node({id(self)})"
        self._evaluated: bool = (op is None)

    def _get_parents(self) -> List['LazyNode']:
        return self._parents

    def _evaluate_self(self) -> None:
        raise NotImplementedError

    def walk(
        self,
        visited: Optional[Set['LazyNode']] = None,
        visiting: Optional[Set['LazyNode']] = None
    ) -> Generator['LazyNode', None, None]:
        if visited is None:
            visited = set()
        if visiting is None:
            visiting = set()

        if self in visited:
            return
        if self in visiting:
            raise ValueError(f"循環参照（サイクル）を検出しました: {self.name}")

        visiting.add(self)
        for parent in self._get_parents():
            yield from parent.walk(visited, visiting)
        visiting.remove(self)

        visited.add(self)
        yield self

    def compute(self) -> Any:
        for node in self.walk():
            if not node._evaluated:
                if isinstance(node, (LazyList, LazyDict, LazyRef, LazyIf)):
                    node._evaluate_self()
                else:
                    parent_values = [p._value for p in node._get_parents()]
                    node._value = node._op(*parent_values)
                    node._evaluated = True
        return self._value

    def invalidate(self) -> None:
        if self._op is not None or isinstance(self, (LazyList, LazyDict, LazyRef, LazyIf)):
            self._evaluated = False

    def _wrap(self, other: Any) -> 'LazyNode':
        return other if isinstance(other, LazyNode) else LazyNode(value=other, name=str(other))

    def _bin_op(self, other: Any, op: Callable[[Any, Any], Any], symbol: str) -> 'LazyNode':
        other_node = self._wrap(other)
        return LazyNode(
            op=op,
            parents=[self, other_node],
            name=f"({self.name} {symbol} {other_node.name})"
        )

    def _rbin_op(self, other: Any, op: Callable[[Any, Any], Any], symbol: str) -> 'LazyNode':
        other_node = self._wrap(other)
        return LazyNode(
            op=op,
            parents=[other_node, self],
            name=f"({other_node.name} {symbol} {self.name})"
        )

    def _unary_op(self, op: Callable[[Any], Any], symbol: str) -> 'LazyNode':
        return LazyNode(
            op=op,
            parents=[self],
            name=f"({symbol}{self.name})"
        )

    def __add__(self, other: Any) -> 'LazyNode':       return self._bin_op(other, operator.add, "+")
    def __radd__(self, other: Any) -> 'LazyNode':      return self._rbin_op(other, operator.add, "+")
    def __sub__(self, other: Any) -> 'LazyNode':       return self._bin_op(other, operator.sub, "-")
    def __rsub__(self, other: Any) -> 'LazyNode':      return self._rbin_op(other, operator.sub, "-")
    def __mul__(self, other: Any) -> 'LazyNode':       return self._bin_op(other, operator.mul, "*")
    def __rmul__(self, other: Any) -> 'LazyNode':      return self._rbin_op(other, operator.mul, "*")
    def __truediv__(self, other: Any) -> 'LazyNode':   return self._bin_op(other, operator.truediv, "/")
    def __rtruediv__(self, other: Any) -> 'LazyNode':  return self._rbin_op(other, operator.truediv, "/")
    def __floordiv__(self, other: Any) -> 'LazyNode':  return self._bin_op(other, operator.floordiv, "//")
    def __rfloordiv__(self, other: Any) -> 'LazyNode': return self._rbin_op(other, operator.floordiv, "//")
    def __mod__(self, other: Any) -> 'LazyNode':       return self._bin_op(other, operator.mod, "%")
    def __rmod__(self, other: Any) -> 'LazyNode':      return self._rbin_op(other, operator.mod, "%")
    def __pow__(self, other: Any) -> 'LazyNode':       return self._bin_op(other, operator.pow, "**")
    def __rpow__(self, other: Any) -> 'LazyNode':      return self._rbin_op(other, operator.pow, "**")

    def __rshift__(self, other: Any) -> 'LazyNode':  return self._bin_op(other, operator.rshift, ">>")
    def __rrshift__(self, other: Any) -> 'LazyNode': return self._rbin_op(other, operator.rshift, ">>")
    def __matmul__(self, other: Any) -> 'LazyNode':  return self._bin_op(other, operator.matmul, "@")
    def __rmatmul__(self, other: Any) -> 'LazyNode': return self._rbin_op(other, operator.matmul, "@")

    def __neg__(self) -> 'LazyNode':   return self._unary_op(operator.neg, "-")
    def __pos__(self) -> 'LazyNode':   return self._unary_op(operator.pos, "+")
    def __invert__(self) -> 'LazyNode': return self._unary_op(operator.invert, "~")
    def __abs__(self) -> 'LazyNode':   return self._unary_op(abs, "abs")
    def __round__(self, n: Optional[int] = None) -> 'LazyNode':
        if n is None:
            return self._unary_op(round, "round")
        return LazyNode(op=lambda a: round(a, n), parents=[self], name=f"round({self.name}, {n})")

    def __lt__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.lt, "<")
    def __le__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.le, "<=")
    def __gt__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.gt, ">")
    def __ge__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.ge, ">=")
    def __eq__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.eq, "==")  # type: ignore
    def __ne__(self, other: Any) -> 'LazyNode': return self._bin_op(other, operator.ne, "!=")  # type: ignore

    def __hash__(self) -> int:
        return object.__hash__(self)

    def __and__(self, other: Any) -> 'LazyNode':  return self._bin_op(other, operator.and_, "&")
    def __rand__(self, other: Any) -> 'LazyNode': return self._rbin_op(other, operator.and_, "&")
    def __or__(self, other: Any) -> 'LazyNode':   return self._bin_op(other, operator.or_, "|")
    def __ror__(self, other: Any) -> 'LazyNode':  return self._rbin_op(other, operator.or_, "|")
    def __xor__(self, other: Any) -> 'LazyNode':  return self._bin_op(other, operator.xor, "^")
    def __rxor__(self, other: Any) -> 'LazyNode': return self._rbin_op(other, operator.xor, "^")

    def __getitem__(self, key: Any) -> 'LazyNode':
        key_node = self._wrap(key)
        return LazyNode(
            op=lambda target, k: target[k],
            parents=[self, key_node],
            name=f"{self.name}[{key_node.name}]"
        )

    def __getattr__(self, attr: str) -> 'LazyNode':
        if attr.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")
        return LazyNode(
            op=lambda target: getattr(target, attr),
            parents=[self],
            name=f"{self.name}.{attr}"
        )

    def __repr__(self) -> str:
        status = f"val={self._value}" if self._evaluated else "unevaluated"
        return f"<{self.__class__.__name__} '{self.name}' ({status})>"


class LazyRef(LazyNode):
    """あとから実体ノードをバインドできるプレースホルダー"""

    def __init__(self, name: str):
        super().__init__(name=f"Ref({name})")
        self._raw_name = name
        self._target: Optional[LazyNode] = None
        self._evaluated = False

    def bind(self, target: Any) -> None:
        self._target = target if isinstance(target, LazyNode) else LazyNode(value=target, name=str(target))
        self._evaluated = False

    def _get_parents(self) -> List[LazyNode]:
        if self._target is None:
            raise RuntimeError(f"未バインドの参照 '{self._raw_name}' が評価されようとしました。")
        return [self._target]

    def _evaluate_self(self) -> None:
        self._value = self._target._value
        self._evaluated = True


class LazyIf(LazyNode):
    """条件ノードの結果に応じて片方のブランチだけを評価する遅延分岐ノード"""

    def __init__(self, cond: Any, true_val: Any, false_val: Any, name: str = ""):
        self._cond = self._wrap(cond)
        self._true_node = self._wrap(true_val)
        self._false_node = self._wrap(false_val)
        super().__init__(
            name=name or f"if({self._cond.name} ? {self._true_node.name} : {self._false_node.name})"
        )
        self._evaluated = False

    def _get_parents(self) -> List[LazyNode]:
        return [self._cond]

    def _evaluate_self(self) -> None:
        branch = self._true_node if bool(self._cond._value) else self._false_node
        self._value = branch.compute()
        self._evaluated = True


def lazy_if(cond: Any, true_val: Any, false_val: Any, name: str = "") -> LazyIf:
    """条件分岐を遅延DAGノードとして構築するヘルパー"""
    return LazyIf(cond, true_val, false_val, name=name)


def extract_nodes(container: Any) -> Generator[LazyNode, None, None]:
    """リスト・辞書・dataclass・任意オブジェクトを再帰的に走査し、すべてのLazyNodeを抽出する"""
    if isinstance(container, LazyNode):
        yield container
    elif isinstance(container, (Enum, int, float, complex, str, bytes, bool, type(None), type)) or callable(container):
        return
    elif isinstance(container, (list, tuple, set)):
        for item in container:
            yield from extract_nodes(item)
    elif isinstance(container, dict):
        for k, v in container.items():
            yield from extract_nodes(k)
            yield from extract_nodes(v)
    elif dataclasses.is_dataclass(container) and not isinstance(container, type):
        for field in dataclasses.fields(container):
            yield from extract_nodes(getattr(container, field.name))
    elif hasattr(container, "__dict__"):
        yield from extract_nodes(container.__dict__)


def resolve_structure(container: Any) -> Any:
    """評価済みのLazyNodeを実値に置き換えて、元のデータ構造（dataclass含む）を再構築する"""
    if isinstance(container, LazyNode):
        # ★修正点：ノードの評価結果（_value）の内部にさらに未解決のLazyNodeや
        # LazyNodeを含む構造体（Path, Point等）が含まれている場合も再帰的に解決する
        return resolve_structure(container._value)
    elif isinstance(container, (Enum, int, float, complex, str, bytes, bool, type(None), type)) or callable(container):
        return container
    elif isinstance(container, list):
        return [resolve_structure(item) for item in container]
    elif isinstance(container, tuple):
        return tuple(resolve_structure(item) for item in container)
    elif isinstance(container, set):
        return {resolve_structure(item) for item in container}
    elif isinstance(container, dict):
        return {resolve_structure(k): resolve_structure(v) for k, v in container.items()}
    elif dataclasses.is_dataclass(container) and not isinstance(container, type):
        resolved_fields = {
            field.name: resolve_structure(getattr(container, field.name))
            for field in dataclasses.fields(container)
        }
        return type(container)(**resolved_fields)
    elif hasattr(container, "__dict__"):
        cloned = copy.copy(container)
        for k, v in container.__dict__.items():
            setattr(cloned, k, resolve_structure(v))
        return cloned
    return container


class LazyList(LazyNode):
    """要素の追加・変更を動的に追跡するリストコンテナ"""

    def __init__(self, initial: Optional[List[Any]] = None, name: str = "LazyList"):
        super().__init__(name=name)
        self._items: List[Any] = list(initial) if initial else []
        self._evaluated = False

    def append(self, item: Any) -> None:
        self._items.append(item)
        self._evaluated = False

    def extend(self, items: List[Any]) -> None:
        self._items.extend(items)
        self._evaluated = False

    def __setitem__(self, index: int, value: Any) -> None:
        self._items[index] = value
        self._evaluated = False

    def __delitem__(self, index: int) -> None:
        del self._items[index]
        self._evaluated = False

    def _get_parents(self) -> List[LazyNode]:
        return list(extract_nodes(self._items))

    def _evaluate_self(self) -> None:
        self._value = resolve_structure(self._items)
        self._evaluated = True


class LazyDict(LazyNode):
    """キーや値の追加・更新を動的に追跡する辞書コンテナ"""

    def __init__(self, initial: Optional[Dict[Any, Any]] = None, name: str = "LazyDict"):
        super().__init__(name=name)
        self._data: Dict[Any, Any] = dict(initial) if initial else {}
        self._evaluated = False

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = value
        self._evaluated = False

    def __delitem__(self, key: Any) -> None:
        del self._data[key]
        self._evaluated = False

    def update(self, other: Dict[Any, Any]) -> None:
        self._data.update(other)
        self._evaluated = False

    def _get_parents(self) -> List[LazyNode]:
        return list(extract_nodes(self._data))

    def _evaluate_self(self) -> None:
        self._value = resolve_structure(self._data)
        self._evaluated = True


def lazy_func(func: Callable[..., Any]) -> Callable[..., LazyNode]:
    """任意の関数（ネストした辞書・リスト・dataclassを引数に取る関数も含む）をLazy対応にするデコレータ"""
    def wrapper(*args: Any, **kwargs: Any) -> LazyNode:
        parents = list(extract_nodes((args, kwargs)))

        def op(*_: Any) -> Any:
            real_args = resolve_structure(args)
            real_kwargs = resolve_structure(kwargs)
            return func(*real_args, **real_kwargs)

        return LazyNode(op=op, parents=parents, name=f"{func.__name__}()")
    return wrapper


class LazyRegistry:
    """文字列IDによるノード登録・前方参照解決・一括検証を行うコンテキスト"""

    def __init__(self):
        self._nodes: Dict[str, LazyNode] = {}
        self._refs: Dict[str, LazyRef] = {}

    def ref(self, name: str) -> LazyNode:
        """名前でノードを参照する。未登録の場合は前方参照(LazyRef)を自動発行する"""
        if name in self._nodes:
            return self._nodes[name]
        if name not in self._refs:
            self._refs[name] = LazyRef(name=name)
        return self._refs[name]

    def register(self, name: str, node_or_val: Any) -> LazyNode:
        """ノード（または定数・動的コンテナ・ビルダー結果）を名前付きで登録する"""
        if name in self._nodes:
            raise ValueError(f"ノード '{name}' はすでに登録されています。")

        # ★修正点：定数やコンテナ（Path等のデータ構造にLazyNodeが埋め込まれたものも含む）を
        # 登録した際、内部のLazyNodeも評価時に解決されるようLazyNodeでラップする
        if isinstance(node_or_val, LazyNode):
            node = node_or_val
        else:
            inner_parents = list(extract_nodes(node_or_val))
            if inner_parents:
                node = LazyNode(
                    op=lambda *_: resolve_structure(node_or_val),
                    parents=inner_parents,
                    name=name
                )
            else:
                node = LazyNode(value=node_or_val, name=name)

        node.name = name
        self._nodes[name] = node

        if name in self._refs:
            self._refs[name].bind(node)

        return node

    def define(self, name: str, deps: Optional[List[str]] = None) -> Callable[[Callable[..., Any]], LazyNode]:
        """関数を名前付きノードとして定義・登録するデコレータ"""
        def decorator(func: Callable[..., Any]) -> LazyNode:
            parent_nodes = [self.ref(dep) for dep in (deps or [])]
            node = LazyNode(op=func, parents=parent_nodes, name=name)
            return self.register(name, node)
        return decorator

    def validate(self) -> None:
        """未バインドの参照が残っていないか検証する"""
        unbound = [name for name, r in self._refs.items() if r._target is None]
        if unbound:
            raise RuntimeError(f"未定義のノード参照が残っています: {unbound}")

    def walk(self, name: str) -> Generator[LazyNode, None, None]:
        """指定した名前のノードの依存順序をLazyに走査する"""
        return self.ref(name).walk()

    def compute(self, name: str) -> Any:
        """指定した名前のノードを起点にDAGを評価する"""
        return self.ref(name).compute()


class LazyBuilder:
    """プロトタイプ複製（clone）と遅延構築（build）を備えたビルダー基底クラス"""

    def __init__(self, target_cls: Callable[..., T], name: str = ""):
        self._target_cls = target_cls
        self._name = name or f"Build({target_cls.__name__})"
        self._kwargs = LazyDict(name=f"{self._name}_kwargs")

    def set(self, key: str, value: Any) -> 'LazyBuilder':
        self._kwargs[key] = value
        return self

    def append_to(self, key: str, item: Any) -> 'LazyBuilder':
        if key not in self._kwargs._data:
            self._kwargs[key] = LazyList(name=f"{self._name}.{key}")
        target_list = self._kwargs._data[key]
        if not isinstance(target_list, LazyList):
            raise TypeError(f"フィールド '{key}' は LazyList ではありません。")
        target_list.append(item)
        return self

    def clone(self, new_name: str = "") -> 'LazyBuilder':
        """計算グラフの共有を保ったまま、コンテナ外枠だけを複製した新しいビルダーを返す"""
        clone_name = new_name or f"{self._name}_clone"
        if self.__class__ is LazyBuilder:
            cloned = LazyBuilder(target_cls=self._target_cls, name=clone_name)
        else:
            cloned = self.__class__(name=clone_name)  # type: ignore

        for key, val in self._kwargs._data.items():
            if isinstance(val, LazyList):
                cloned._kwargs[key] = LazyList(initial=list(val._items), name=f"{clone_name}.{key}")
            elif isinstance(val, LazyDict):
                cloned._kwargs[key] = LazyDict(initial=dict(val._data), name=f"{clone_name}.{key}")
            else:
                cloned._kwargs[key] = val
        return cloned

    def build(self) -> LazyNode:
        """依存解決後に target_cls(**kwargs) を実行する LazyNode を返す"""
        return LazyNode(
            op=lambda resolved_kwargs: self._target_cls(**resolved_kwargs),
            parents=[self._kwargs],
            name=self._name
        )


class TypedLazyBuilder(LazyBuilder, Generic[T]):
    """指定された dataclass のフィールドから自動的にセッター・アダーメソッドを生成するビルダー"""
    _model_cls: Type[T]

    def __init_subclass__(cls, model: Optional[Type[T]] = None, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        if model is None:
            return
        cls._model_cls = model

        for field_info in dataclasses.fields(model):
            fname = field_info.name
            origin = get_origin(field_info.type)

            def make_setter(field_name: str) -> Callable:
                def setter(self, value: Any):
                    return self.set(field_name, value)
                setter.__name__ = field_name
                return setter

            if not hasattr(cls, fname):
                setattr(cls, fname, make_setter(fname))

            if origin is list:
                adder_name = f"add_{fname}"
                def make_adder(field_name: str) -> Callable:
                    def adder(self, item: Any):
                        return self.append_to(field_name, item)
                    adder.__name__ = adder_name
                    return adder

                if not hasattr(cls, adder_name):
                    setattr(cls, adder_name, make_adder(fname))

    def __init__(self, name: str = ""):
        super().__init__(self._model_cls, name=name or f"{self._model_cls.__name__}Builder")
