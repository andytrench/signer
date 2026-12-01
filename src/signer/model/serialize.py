"""Canonical JSON for the native model (D-003, AC-H5).

Sorted keys, no whitespace, floats rounded to 1e-6 and NaN written as null, so
the same model always produces the same bytes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import types
import typing
from enum import Enum
from typing import Any

from signer.model import schema
from signer.model.frame import Frame
from signer.model.provenance import Provenance, Source

FLOAT_DIGITS = 6

ID_KINDS = ("st", "sp", "sn", "pn", "at", "ft", "wf", "cl", "rd", "ex")


def stable_id(kind: str, *parts: object) -> str:
    """`sg<kind>_` plus 12 hex digits of a content hash, never input order (FR-DM-5)."""
    if kind not in ID_KINDS:
        raise ValueError(f"unknown id kind {kind}")
    text = "|".join(_id_part(p) for p in parts)
    return f"sg{kind}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"


def _id_part(part: object) -> str:
    if isinstance(part, float):
        return repr(round(part, 3))
    if isinstance(part, (list, tuple)):
        return "[" + ",".join(_id_part(p) for p in part) + "]"
    if hasattr(part, "item") and callable(part.item):
        return _id_part(part.item())
    return str(part)


def to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        value = round(obj, FLOAT_DIGITS)
        return 0.0 if value == 0.0 else value
    if isinstance(obj, (list, tuple)):
        return [to_plain(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return to_plain(obj.item())
    if hasattr(obj, "tolist"):  # numpy array
        return to_plain(obj.tolist())
    raise TypeError(f"cannot serialize {type(obj)}")


def dumps(model: schema.SignerModel) -> bytes:
    text = json.dumps(to_plain(model), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("utf-8")


def model_hash(model: schema.SignerModel) -> str:
    return hashlib.sha256(dumps(model)).hexdigest()


def loads(data: bytes | str) -> schema.SignerModel:
    return _build(schema.SignerModel, json.loads(data))


_NAMES = {**{n: getattr(schema, n) for n in dir(schema)}, "Frame": Frame, "Provenance": Provenance, "Source": Source}


def _build(tp: Any, value: Any) -> Any:
    if isinstance(tp, str):
        tp = eval(tp, _NAMES)  # noqa: S307 - annotation strings from our own schema
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(tp) if a is not type(None)]
        for opt in options:
            try:
                return _build(opt, value)
            except (TypeError, ValueError, KeyError):
                continue
        raise TypeError(f"no option of {tp} fits {value!r}")
    if origin in (list, tuple):
        args = typing.get_args(tp)
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(_build(args[0], v) for v in value)
            if args:
                return tuple(_build(a, v) for a, v in zip(args, value))
            return tuple(value)
        return [_build(args[0] if args else Any, v) for v in value]
    if origin is dict:
        _, vt = typing.get_args(tp) or (Any, Any)
        return {k: _build(vt, v) for k, v in value.items()}
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{tp.__name__} expects an object")
        hints = typing.get_type_hints(tp, _NAMES)
        kwargs = {f.name: _build(hints[f.name], value[f.name]) for f in dataclasses.fields(tp) if f.name in value}
        return tp(**kwargs)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("float expected")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("int expected")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise TypeError("str expected")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError("bool expected")
        return value
    return value
