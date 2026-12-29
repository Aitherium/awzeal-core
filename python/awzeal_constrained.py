#!/usr/bin/env python3
"""awzeal_constrained.py — Zero-dependency schema-guided constrained decoding for awzeal.

Enforces OpenAI-compatible:
  1. Binding `tool_choice`:
       - `"required"` (must emit a valid `<tool_call>` targeting an offered tool)
       - `{"type": "function", "function": {"name": "..."}}` (must call that exact offered tool)
     Enforces offered tool name, declared parameter keys, all `required` fields, JSON types,
     `enum` / `const` allowed values, nested objects/arrays, `anyOf` / `oneOf` unions, `$ref`,
     and ISO `date` / `time` formats directly at the logit level.
  2. Binding `response_format`:
       - `{"type": "json_object"}`
       - `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}`
  3. Optional `<think>...</think>` prefix when `enable_thinking=True`, bounded by
     `reasoning_budget` so thinking always closes cleanly into the constrained payload.

Pure Python + optional NumPy (zero extra native deps — works identically on Windows, Linux, macOS).
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


# ---------------------------------------------------------------------------
# 1. JSON Schema Reference Resolution & Validation
# ---------------------------------------------------------------------------

def _lookup_json_pointer(root: dict[str, Any], pointer: str) -> Any:
    if not pointer.startswith("#"):
        return None
    parts = pointer[1:].lstrip("/").split("/") if pointer != "#" else []
    cur: Any = root
    for raw_part in parts:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def resolve_schema(
    schema: Any,
    root: Optional[dict[str, Any]] = None,
    _seen_refs: Optional[frozenset[str]] = None,
) -> dict[str, Any]:
    """Resolve local `#/$defs/...` and `#/definitions/...` `$ref` links safely."""
    if not isinstance(schema, dict):
        return {}
    if root is None:
        root = schema
    if "$ref" not in schema:
        return schema
    ref = str(schema.get("$ref") or "")
    seen = _seen_refs or frozenset()
    if not ref or ref in seen:
        return {k: v for k, v in schema.items() if k != "$ref"}
    target = _lookup_json_pointer(root, ref)
    if not isinstance(target, dict):
        return {k: v for k, v in schema.items() if k != "$ref"}
    resolved_target = resolve_schema(target, root, seen | {ref})
    merged = dict(resolved_target)
    for k, v in schema.items():
        if k != "$ref":
            merged[k] = v
    return merged


def _json_canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _is_int_value(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number_value(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_json_against_schema(
    value: Any,
    schema: Any,
    *,
    root: Optional[dict[str, Any]] = None,
    strict_object_keys: bool = False,
) -> Tuple[bool, str]:
    """Validate a parsed Python JSON value against a JSON Schema subset."""
    if not isinstance(schema, dict) or not schema:
        return True, ""
    if root is None:
        root = schema
    sc = resolve_schema(schema, root)

    if "const" in sc:
        if type(value) is not type(sc["const"]) or value != sc["const"]:
            # Allow int/float numeric equality when neither is bool
            if not (_is_number_value(value) and _is_number_value(sc["const"]) and float(value) == float(sc["const"])):
                return False, f"expected const {sc['const']!r}, got {value!r}"
        return True, ""

    if "enum" in sc and isinstance(sc["enum"], list):
        matched = False
        for ev in sc["enum"]:
            if type(value) is type(ev) and value == ev:
                matched = True
                break
            if _is_number_value(value) and _is_number_value(ev) and float(value) == float(ev):
                matched = True
                break
        if not matched:
            return False, f"value {value!r} not in enum {sc['enum']!r}"
        return True, ""

    for branch_key in ("anyOf", "oneOf"):
        branches = sc.get(branch_key)
        if isinstance(branches, list) and branches:
            errs = []
            for br in branches:
                ok, err = validate_json_against_schema(
                    value, br, root=root, strict_object_keys=strict_object_keys
                )
                if ok:
                    return True, ""
                errs.append(err)
            return False, f"value did not match {branch_key}: {'; '.join(errs[:3])}"

    expected_type = sc.get("type")
    if isinstance(expected_type, list):
        for t in expected_type:
            sub = dict(sc)
            sub["type"] = t
            ok, _ = validate_json_against_schema(
                value, sub, root=root, strict_object_keys=strict_object_keys
            )
            if ok:
                return True, ""
        return False, f"value {value!r} did not match any type in {expected_type!r}"

    if expected_type is None:
        if "properties" in sc or "required" in sc:
            expected_type = "object"
        elif "items" in sc:
            expected_type = "array"

    if expected_type == "null":
        return (value is None, "" if value is None else f"expected null, got {type(value).__name__}")
    if expected_type == "boolean":
        return (isinstance(value, bool), "" if isinstance(value, bool) else f"expected boolean, got {type(value).__name__}")
    if expected_type == "integer":
        if not _is_int_value(value):
            return False, f"expected integer, got {value!r}"
        if "minimum" in sc and value < sc["minimum"]:
            return False, f"integer {value} < minimum {sc['minimum']}"
        if "maximum" in sc and value > sc["maximum"]:
            return False, f"integer {value} > maximum {sc['maximum']}"
        return True, ""
    if expected_type == "number":
        if not _is_number_value(value):
            return False, f"expected number, got {value!r}"
        if "minimum" in sc and float(value) < float(sc["minimum"]):
            return False, f"number {value} < minimum {sc['minimum']}"
        if "maximum" in sc and float(value) > float(sc["maximum"]):
            return False, f"number {value} > maximum {sc['maximum']}"
        return True, ""
    if expected_type == "string":
        if not isinstance(value, str):
            return False, f"expected string, got {type(value).__name__}"
        if "minLength" in sc and len(value) < int(sc["minLength"]):
            return False, f"string length {len(value)} < minLength {sc['minLength']}"
        if "maxLength" in sc and len(value) > int(sc["maxLength"]):
            return False, f"string length {len(value)} > maxLength {sc['maxLength']}"
        fmt = sc.get("format")
        if fmt == "date" and not re.match(r"^\d{4}-\d{2}-\d{2}$", value):
            return False, f"string {value!r} does not match format 'date' (YYYY-MM-DD)"
        if fmt == "time" and not re.match(r"^\d{2}:\d{2}(:\d{2})?$", value):
            return False, f"string {value!r} does not match format 'time'"
        pat = sc.get("pattern")
        if isinstance(pat, str):
            try:
                if re.search(pat, value) is None:
                    return False, f"string {value!r} does not match pattern {pat!r}"
            except re.error:
                pass
        return True, ""
    if expected_type == "array":
        if not isinstance(value, list):
            return False, f"expected array, got {type(value).__name__}"
        if "minItems" in sc and len(value) < int(sc["minItems"]):
            return False, f"array length {len(value)} < minItems {sc['minItems']}"
        if "maxItems" in sc and len(value) > int(sc["maxItems"]):
            return False, f"array length {len(value)} > maxItems {sc['maxItems']}"
        item_sc = sc.get("items")
        if isinstance(item_sc, dict):
            for idx, item in enumerate(value):
                ok, err = validate_json_against_schema(
                    item, item_sc, root=root, strict_object_keys=strict_object_keys
                )
                if not ok:
                    return False, f"array[{idx}]: {err}"
        return True, ""
    if expected_type == "object":
        if not isinstance(value, dict):
            return False, f"expected object, got {type(value).__name__}"
        props = sc.get("properties") if isinstance(sc.get("properties"), dict) else {}
        req_keys = sc.get("required") if isinstance(sc.get("required"), list) else []
        for rk in req_keys:
            if rk not in value:
                return False, f"missing required property {rk!r}"
        add_props = sc.get("additionalProperties", None)
        disallow_extra = (
            add_props is False
            or (strict_object_keys and bool(props) and add_props is None)
            or (strict_object_keys and "properties" in sc and add_props is None)
        )
        for k, v in value.items():
            if k in props:
                ok, err = validate_json_against_schema(
                    v, props[k], root=root, strict_object_keys=strict_object_keys
                )
                if not ok:
                    return False, f"property {k!r}: {err}"
            elif disallow_extra:
                return False, f"unexpected property {k!r}"
            elif isinstance(add_props, dict):
                ok, err = validate_json_against_schema(
                    v, add_props, root=root, strict_object_keys=strict_object_keys
                )
                if not ok:
                    return False, f"additional property {k!r}: {err}"
        return True, ""
    return True, ""


def parse_response_format(raw_rf: Any) -> Tuple[str, Optional[dict[str, Any]]]:
    """Validate OpenAI `response_format` and return `(mode, json_schema_or_none)`."""
    if raw_rf is None:
        return "text", None
    if not isinstance(raw_rf, dict):
        raise ValueError("response_format must be a JSON object")
    rf_type = str(raw_rf.get("type") or "").strip().lower()
    if rf_type in ("", "text"):
        return "text", None
    if rf_type == "json_object":
        return "json_object", {"type": "object"}
    if rf_type == "json_schema":
        js = raw_rf.get("json_schema")
        if not isinstance(js, dict):
            raise ValueError("response_format.json_schema must be an object containing 'schema'")
        schema = js.get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format.json_schema.schema must be a JSON Schema object")
        return "json_schema", schema
    raise ValueError(
        f"Unsupported response_format.type: {rf_type!r}. Expected 'text', 'json_object', or 'json_schema'."
    )


def normalize_offered_tools(tools: Optional[Sequence[dict[str, Any]]]) -> Dict[str, dict[str, Any]]:
    """Return ordered `{tool_name: parameters_schema}` mapping for offered OpenAI tool definitions."""
    out: Dict[str, dict[str, Any]] = {}
    if not tools:
        return out
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters")
        if isinstance(params, dict):
            out[name] = params
        else:
            out[name] = {"type": "object", "properties": {}}
    return out


# ---------------------------------------------------------------------------
# 2. Incremental Character-Level JSON + JSON Schema PDA
# ---------------------------------------------------------------------------

_JSON_WS = frozenset(" \t\r\n")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_DIGITS = frozenset("0123456789")
_DIGITS_1_9 = frozenset("123456789")
_SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
_DATE_TEMPLATE = "dddd-dd-dd"
_TIME_TEMPLATE = "dd:dd:dd"


class _Frame:
    __slots__ = ()

    def clone(self) -> "_Frame":
        raise NotImplementedError


@dataclass
class _LiteralFrame(_Frame):
    """Exact match against one of a finite set of allowed literal strings."""
    targets: Tuple[str, ...]
    pos: int = 0
    matched: str = ""
    skip_leading_ws: bool = False
    started: bool = False

    def clone(self) -> "_LiteralFrame":
        return _LiteralFrame(
            self.targets, self.pos, self.matched, self.skip_leading_ws, self.started
        )

    def remaining_targets(self) -> Tuple[str, ...]:
        if not self.started:
            return self.targets
        return tuple(t[self.pos:] for t in self.targets if len(t) >= self.pos and t.startswith(self.matched))


@dataclass
class _StringFrame(_Frame):
    """RFC 8259 JSON string with optional min/max length & date/time format."""
    substate: str = "EXPECT_QUOTE"  # EXPECT_QUOTE, IN_BODY, IN_ESC, IN_U1..IN_U4
    char_count: int = 0
    min_len: int = 0
    max_len: Optional[int] = None
    fmt: Optional[str] = None  # "date" | "time" | None
    buf: str = ""  # tracked only when fmt is set

    def clone(self) -> "_StringFrame":
        return _StringFrame(
            self.substate, self.char_count, self.min_len, self.max_len, self.fmt, self.buf
        )


@dataclass
class _NumberFrame(_Frame):
    """RFC 8259 integer or floating-point JSON number."""
    integer_only: bool = False
    # START, AFTER_MINUS, AFTER_ZERO, IN_INT, AFTER_DOT, IN_FRAC, AFTER_E, AFTER_E_SIGN, IN_EXP
    substate: str = "START"

    def clone(self) -> "_NumberFrame":
        return _NumberFrame(self.integer_only, self.substate)

    def is_accepting(self) -> bool:
        return self.substate in ("AFTER_ZERO", "IN_INT", "IN_FRAC", "IN_EXP")


@dataclass
class _ObjectFrame(_Frame):
    """JSON Schema object enforcing declared keys, required keys, and no duplicates."""
    root: dict[str, Any]
    properties: Dict[str, dict[str, Any]]
    required: FrozenSet[str]
    allowed_keys: Optional[Tuple[str, ...]]  # None = open object (additionalProperties allowed)
    additional_schema: Any  # False | True | dict
    strict_keys: bool
    # EXPECT_LBRACE, EXPECT_KEY_OR_RBRACE, IN_KEY_LIT, IN_KEY_FREE, EXPECT_COLON, AFTER_VALUE, EXPECT_KEY
    substate: str = "EXPECT_LBRACE"
    seen_keys: FrozenSet[str] = field(default_factory=frozenset)
    key_buf: str = ""
    key_esc: str = ""  # "", "ESC", "U1".."U4"
    active_key_lits: Tuple[str, ...] = ()
    active_key_pos: int = 0

    def clone(self) -> "_ObjectFrame":
        return _ObjectFrame(
            self.root,
            self.properties,
            self.required,
            self.allowed_keys,
            self.additional_schema,
            self.strict_keys,
            self.substate,
            self.seen_keys,
            self.key_buf,
            self.key_esc,
            self.active_key_lits,
            self.active_key_pos,
        )

    def can_close(self) -> bool:
        return self.required.issubset(self.seen_keys)

    def remaining_keys(self) -> Optional[Tuple[str, ...]]:
        if self.allowed_keys is None:
            return None
        return tuple(k for k in self.allowed_keys if k not in self.seen_keys)


@dataclass
class _ArrayFrame(_Frame):
    """JSON Schema array enforcing item schema and min/max items."""
    root: dict[str, Any]
    item_schema: dict[str, Any]
    strict_keys: bool
    min_items: int = 0
    max_items: Optional[int] = None
    # EXPECT_LBRACKET, EXPECT_ITEM_OR_RBRACKET, AFTER_ITEM, EXPECT_ITEM
    substate: str = "EXPECT_LBRACKET"
    count: int = 0

    def clone(self) -> "_ArrayFrame":
        return _ArrayFrame(
            self.root,
            self.item_schema,
            self.strict_keys,
            self.min_items,
            self.max_items,
            self.substate,
            self.count,
        )


@dataclass
class _AnyValueFrame(_Frame):
    """Dispatches on first non-WS character for untyped JSON value."""
    root: dict[str, Any]
    strict_keys: bool

    def clone(self) -> "_AnyValueFrame":
        return _AnyValueFrame(self.root, self.strict_keys)


@dataclass
class _UnionFrame(_Frame):
    """Branching union frame for `anyOf`, `oneOf`, or `type: [...]`."""
    branches: List[List[_Frame]]

    def clone(self) -> "_UnionFrame":
        return _UnionFrame([[f.clone() for f in br] for br in self.branches])


# Type alias helper for Python 3.9+ / 3.11+ compatibility
FrozenSet = frozenset


def _frames_for_schema(
    schema: Any,
    root: dict[str, Any],
    *,
    strict_keys: bool = False,
) -> List[_Frame]:
    """Compile a JSON Schema node into initial PDA frame(s)."""
    sc = resolve_schema(schema, root)
    if not sc:
        return [_AnyValueFrame(root, strict_keys)]

    if "const" in sc:
        return [_LiteralFrame((_json_canonical(sc["const"]),), skip_leading_ws=True)]

    if "enum" in sc and isinstance(sc["enum"], list) and sc["enum"]:
        lits = tuple(dict.fromkeys(_json_canonical(v) for v in sc["enum"]))
        return [_LiteralFrame(lits, skip_leading_ws=True)]

    for branch_key in ("anyOf", "oneOf"):
        branches = sc.get(branch_key)
        if isinstance(branches, list) and branches:
            compiled = [
                _frames_for_schema(br, root, strict_keys=strict_keys)
                for br in branches
                if isinstance(br, dict)
            ]
            if len(compiled) == 1:
                return compiled[0]
            if compiled:
                return [_UnionFrame(compiled)]

    t = sc.get("type")
    if isinstance(t, list) and t:
        compiled = []
        for sub_t in t:
            sub_sc = dict(sc)
            sub_sc["type"] = sub_t
            compiled.append(_frames_for_schema(sub_sc, root, strict_keys=strict_keys))
        if len(compiled) == 1:
            return compiled[0]
        return [_UnionFrame(compiled)]

    if t is None:
        if "properties" in sc or "required" in sc:
            t = "object"
        elif "items" in sc:
            t = "array"
        else:
            return [_AnyValueFrame(root, strict_keys)]

    if t == "null":
        return [_LiteralFrame(("null",), skip_leading_ws=True)]
    if t == "boolean":
        return [_LiteralFrame(("true", "false"), skip_leading_ws=True)]
    if t == "integer":
        return [_NumberFrame(integer_only=True)]
    if t == "number":
        return [_NumberFrame(integer_only=False)]
    if t == "string":
        fmt = sc.get("format")
        fmt_s = fmt if fmt in ("date", "time") else None
        min_l = int(sc["minLength"]) if isinstance(sc.get("minLength"), int) and sc["minLength"] > 0 else 0
        max_l = int(sc["maxLength"]) if isinstance(sc.get("maxLength"), int) and sc["maxLength"] >= 0 else None
        return [_StringFrame(min_len=min_l, max_len=max_l, fmt=fmt_s)]
    if t == "array":
        item_sc = sc.get("items") if isinstance(sc.get("items"), dict) else {}
        min_i = int(sc["minItems"]) if isinstance(sc.get("minItems"), int) and sc["minItems"] > 0 else 0
        max_i = int(sc["maxItems"]) if isinstance(sc.get("maxItems"), int) and sc["maxItems"] >= 0 else None
        return [_ArrayFrame(root=root, item_schema=item_sc, strict_keys=strict_keys, min_items=min_i, max_items=max_i)]
    if t == "object":
        raw_props = sc.get("properties")
        props: Dict[str, dict[str, Any]] = {
            str(k): (v if isinstance(v, dict) else {})
            for k, v in raw_props.items()
        } if isinstance(raw_props, dict) else {}
        req = frozenset(str(k) for k in (sc.get("required") or []) if isinstance(k, str))
        # Ensure any required key is also in properties dict
        for rk in req:
            if rk not in props:
                props[rk] = {}
        add_props = sc.get("additionalProperties", None)
        disallow_extra = (
            add_props is False
            or (strict_keys and ("properties" in sc or bool(props)) and add_props is None)
        )
        allowed_keys: Optional[Tuple[str, ...]] = tuple(props.keys()) if disallow_extra else None
        return [
            _ObjectFrame(
                root=root,
                properties=props,
                required=req,
                allowed_keys=allowed_keys,
                additional_schema=False if disallow_extra else (add_props if add_props is not None else True),
                strict_keys=strict_keys,
            )
        ]

    return [_AnyValueFrame(root, strict_keys)]


def _feed_json_char(stack: List[_Frame], ch: str) -> bool:
    """Advance JSON Schema PDA stack by one character `ch`. Returns True if valid."""
    # Loop allows a completed delimiter-terminated frame (e.g. number) to pop and re-dispatch `ch`.
    for _ in range(32):
        if not stack:
            return ch in _JSON_WS
        top = stack[-1]

        if isinstance(top, _UnionFrame):
            next_branches: List[List[_Frame]] = []
            completed = False
            for br in top.branches:
                br_copy = [f.clone() for f in br]
                if not br_copy:
                    continue
                if _feed_json_char(br_copy, ch):
                    if not br_copy:
                        completed = True
                    else:
                        next_branches.append(br_copy)
            if completed and not next_branches:
                stack.pop()
                return True
            if next_branches:
                if len(next_branches) == 1 and not completed:
                    stack.pop()
                    stack.extend(next_branches[0])
                    return True
                top.branches = next_branches
                # If one branch completed AND another branch can still continue (e.g. int vs float),
                # keep both by adding an empty sentinel? No: only keep continuing branches; if a
                # delimiter arrives later, handle via parent dispatch. For disjoint JSON types
                # (null/string/object/array/bool/number), branches never both complete & continue.
                return True
            if completed:
                stack.pop()
                return True
            return False

        if isinstance(top, _AnyValueFrame):
            if ch in _JSON_WS:
                return True
            stack.pop()
            if ch == "{":
                stack.append(
                    _ObjectFrame(
                        root=top.root,
                        properties={},
                        required=frozenset(),
                        allowed_keys=None,
                        additional_schema=True,
                        strict_keys=False,
                        substate="EXPECT_KEY_OR_RBRACE",
                    )
                )
                return True
            if ch == "[":
                stack.append(
                    _ArrayFrame(
                        root=top.root,
                        item_schema={},
                        strict_keys=False,
                        substate="EXPECT_ITEM_OR_RBRACKET",
                    )
                )
                return True
            if ch == '"':
                stack.append(_StringFrame(substate="IN_BODY"))
                return True
            if ch == "t":
                stack.append(_LiteralFrame(("true",), pos=1, matched="t", started=True))
                return True
            if ch == "f":
                stack.append(_LiteralFrame(("false",), pos=1, matched="f", started=True))
                return True
            if ch == "n":
                stack.append(_LiteralFrame(("null",), pos=1, matched="n", started=True))
                return True
            if ch == "-":
                stack.append(_NumberFrame(integer_only=False, substate="AFTER_MINUS"))
                return True
            if ch == "0":
                stack.append(_NumberFrame(integer_only=False, substate="AFTER_ZERO"))
                return True
            if ch in _DIGITS_1_9:
                stack.append(_NumberFrame(integer_only=False, substate="IN_INT"))
                return True
            return False

        if isinstance(top, _LiteralFrame):
            if not top.started and top.skip_leading_ws and ch in _JSON_WS:
                return True
            cand_prefix = top.matched + ch
            matching = tuple(t for t in top.targets if t.startswith(cand_prefix))
            if not matching:
                # If a shorter literal already matched completely (e.g. enum [1, 10] receiving ','),
                # pop this literal and re-dispatch `ch` to the parent frame.
                if top.started and top.matched in top.targets:
                    stack.pop()
                    continue
                return False
            top.started = True
            top.matched = cand_prefix
            top.pos += 1
            top.targets = matching
            # If exact complete match AND no longer target shares this prefix, pop!
            if cand_prefix in matching and len(matching) == 1:
                stack.pop()
            return True

        if isinstance(top, _StringFrame):
            st = top.substate
            if st == "EXPECT_QUOTE":
                if ch in _JSON_WS:
                    return True
                if ch == '"':
                    top.substate = "IN_BODY"
                    return True
                return False
            if st == "IN_BODY":
                if top.fmt == "date":
                    idx = top.char_count
                    if idx == len(_DATE_TEMPLATE):
                        if ch == '"':
                            stack.pop()
                            return True
                        return False
                    tmpl_ch = _DATE_TEMPLATE[idx]
                    if tmpl_ch == "d":
                        if ch not in _DIGITS:
                            return False
                        # Basic calendar bounds: month 01-12, day 01-31
                        if idx == 5 and ch not in "01":
                            return False
                        if idx == 6:
                            m = int(top.buf[5] + ch)
                            if m < 1 or m > 12:
                                return False
                        if idx == 8 and ch not in "0123":
                            return False
                        if idx == 9:
                            d = int(top.buf[8] + ch)
                            if d < 1 or d > 31:
                                return False
                    elif ch != tmpl_ch:
                        return False
                    top.buf += ch
                    top.char_count += 1
                    return True
                if top.fmt == "time":
                    idx = top.char_count
                    if idx in (5, 8) and ch == '"':
                        stack.pop()
                        return True
                    if idx >= len(_TIME_TEMPLATE):
                        return False
                    tmpl_ch = _TIME_TEMPLATE[idx]
                    if tmpl_ch == "d":
                        if ch not in _DIGITS:
                            return False
                    elif ch != tmpl_ch:
                        return False
                    top.buf += ch
                    top.char_count += 1
                    return True
                if ch == '"':
                    if top.char_count < top.min_len:
                        return False
                    stack.pop()
                    return True
                if top.max_len is not None and top.char_count >= top.max_len:
                    return False
                if ch == "\\":
                    top.substate = "IN_ESC"
                    return True
                if ord(ch) < 0x20:
                    return False
                top.char_count += 1
                return True
            if st == "IN_ESC":
                if ch in _SIMPLE_ESCAPES:
                    top.substate = "IN_BODY"
                    top.char_count += 1
                    return True
                if ch == "u":
                    top.substate = "IN_U1"
                    return True
                return False
            if st in ("IN_U1", "IN_U2", "IN_U3", "IN_U4"):
                if ch not in _HEX_CHARS:
                    return False
                nxt = {"IN_U1": "IN_U2", "IN_U2": "IN_U3", "IN_U3": "IN_U4", "IN_U4": "IN_BODY"}[st]
                top.substate = nxt
                if nxt == "IN_BODY":
                    top.char_count += 1
                return True
            return False

        if isinstance(top, _NumberFrame):
            st = top.substate
            if st == "START":
                if ch in _JSON_WS:
                    return True
                if ch == "-":
                    top.substate = "AFTER_MINUS"
                    return True
                if ch == "0":
                    top.substate = "AFTER_ZERO"
                    return True
                if ch in _DIGITS_1_9:
                    top.substate = "IN_INT"
                    return True
                return False
            if st == "AFTER_MINUS":
                if ch == "0":
                    top.substate = "AFTER_ZERO"
                    return True
                if ch in _DIGITS_1_9:
                    top.substate = "IN_INT"
                    return True
                return False
            if st == "AFTER_ZERO":
                if not top.integer_only and ch == ".":
                    top.substate = "AFTER_DOT"
                    return True
                if not top.integer_only and ch in ("e", "E"):
                    top.substate = "AFTER_E"
                    return True
                # Number finished — pop and re-dispatch `ch` to parent!
                stack.pop()
                continue
            if st == "IN_INT":
                if ch in _DIGITS:
                    return True
                if not top.integer_only and ch == ".":
                    top.substate = "AFTER_DOT"
                    return True
                if not top.integer_only and ch in ("e", "E"):
                    top.substate = "AFTER_E"
                    return True
                stack.pop()
                continue
            if st == "AFTER_DOT":
                if ch in _DIGITS:
                    top.substate = "IN_FRAC"
                    return True
                return False
            if st == "IN_FRAC":
                if ch in _DIGITS:
                    return True
                if ch in ("e", "E"):
                    top.substate = "AFTER_E"
                    return True
                stack.pop()
                continue
            if st == "AFTER_E":
                if ch in ("+", "-"):
                    top.substate = "AFTER_E_SIGN"
                    return True
                if ch in _DIGITS:
                    top.substate = "IN_EXP"
                    return True
                return False
            if st == "AFTER_E_SIGN":
                if ch in _DIGITS:
                    top.substate = "IN_EXP"
                    return True
                return False
            if st == "IN_EXP":
                if ch in _DIGITS:
                    return True
                stack.pop()
                continue
            return False

        if isinstance(top, _ObjectFrame):
            st = top.substate
            if st == "EXPECT_LBRACE":
                if ch in _JSON_WS:
                    return True
                if ch == "{":
                    top.substate = "EXPECT_KEY_OR_RBRACE"
                    return True
                return False
            if st == "EXPECT_KEY_OR_RBRACE":
                if ch in _JSON_WS:
                    return True
                if ch == "}":
                    if top.can_close():
                        stack.pop()
                        return True
                    return False
                if ch == '"':
                    rem = top.remaining_keys()
                    if rem is not None:
                        if not rem:
                            return False
                        lits = tuple(_json_canonical(k) for k in rem)
                        top.active_key_lits = lits
                        top.active_key_pos = 1
                        top.key_buf = '"'
                        top.substate = "IN_KEY_LIT"
                        return True
                    top.key_buf = ""
                    top.key_esc = ""
                    top.substate = "IN_KEY_FREE"
                    return True
                return False
            if st == "EXPECT_KEY":
                if ch in _JSON_WS:
                    return True
                if ch == '"':
                    rem = top.remaining_keys()
                    if rem is not None:
                        if not rem:
                            return False
                        lits = tuple(_json_canonical(k) for k in rem)
                        top.active_key_lits = lits
                        top.active_key_pos = 1
                        top.key_buf = '"'
                        top.substate = "IN_KEY_LIT"
                        return True
                    top.key_buf = ""
                    top.key_esc = ""
                    top.substate = "IN_KEY_FREE"
                    return True
                return False
            if st == "IN_KEY_LIT":
                cand = top.key_buf + ch
                matching = tuple(t for t in top.active_key_lits if t.startswith(cand))
                if not matching:
                    return False
                top.key_buf = cand
                top.active_key_lits = matching
                top.active_key_pos += 1
                if cand in matching and len(matching) == 1:
                    raw_key = json.loads(cand)
                    top.key_buf = raw_key
                    top.substate = "EXPECT_COLON"
                return True
            if st == "IN_KEY_FREE":
                if top.key_esc == "":
                    if ch == '"':
                        if top.key_buf in top.seen_keys:
                            return False
                        top.substate = "EXPECT_COLON"
                        return True
                    if ch == "\\":
                        top.key_esc = "ESC"
                        top.key_buf += ch
                        return True
                    if ord(ch) < 0x20:
                        return False
                    top.key_buf += ch
                    return True
                if top.key_esc == "ESC":
                    if ch in _SIMPLE_ESCAPES:
                        top.key_esc = ""
                        top.key_buf += ch
                        return True
                    if ch == "u":
                        top.key_esc = "U1"
                        top.key_buf += ch
                        return True
                    return False
                if top.key_esc in ("U1", "U2", "U3", "U4"):
                    if ch not in _HEX_CHARS:
                        return False
                    top.key_buf += ch
                    top.key_esc = {"U1": "U2", "U2": "U3", "U3": "U4", "U4": ""}[top.key_esc]
                    return True
                return False
            if st == "EXPECT_COLON":
                if ch in _JSON_WS:
                    return True
                if ch == ":":
                    key_name = top.key_buf
                    top.seen_keys = top.seen_keys | {key_name}
                    top.substate = "AFTER_VALUE"
                    val_schema = top.properties.get(key_name)
                    if val_schema is None:
                        val_schema = top.additional_schema if isinstance(top.additional_schema, dict) else {}
                    stack.extend(_frames_for_schema(val_schema, top.root, strict_keys=top.strict_keys))
                    return True
                return False
            if st == "AFTER_VALUE":
                if ch in _JSON_WS:
                    return True
                if ch == "}":
                    if top.can_close():
                        stack.pop()
                        return True
                    return False
                if ch == ",":
                    rem = top.remaining_keys()
                    if rem is not None and not rem:
                        return False
                    top.substate = "EXPECT_KEY"
                    return True
                return False
            return False

        if isinstance(top, _ArrayFrame):
            st = top.substate
            if st == "EXPECT_LBRACKET":
                if ch in _JSON_WS:
                    return True
                if ch == "[":
                    top.substate = "EXPECT_ITEM_OR_RBRACKET"
                    return True
                return False
            if st == "EXPECT_ITEM_OR_RBRACKET":
                if ch in _JSON_WS:
                    return True
                if ch == "]":
                    if top.count >= top.min_items:
                        stack.pop()
                        return True
                    return False
                if top.max_items is not None and top.count >= top.max_items:
                    return False
                top.count += 1
                top.substate = "AFTER_ITEM"
                stack.extend(_frames_for_schema(top.item_schema, top.root, strict_keys=top.strict_keys))
                continue  # re-dispatch `ch` to the newly pushed item frame!
            if st == "EXPECT_ITEM":
                if ch in _JSON_WS:
                    return True
                if top.max_items is not None and top.count >= top.max_items:
                    return False
                top.count += 1
                top.substate = "AFTER_ITEM"
                stack.extend(_frames_for_schema(top.item_schema, top.root, strict_keys=top.strict_keys))
                continue
            if st == "AFTER_ITEM":
                if ch in _JSON_WS:
                    return True
                if ch == "]":
                    if top.count >= top.min_items:
                        stack.pop()
                        return True
                    return False
                if ch == ",":
                    if top.max_items is not None and top.count >= top.max_items:
                        return False
                    top.substate = "EXPECT_ITEM"
                    return True
                return False
            return False

        return False
    return False


def _is_json_stack_complete(stack: List[_Frame]) -> bool:
    """Return True if the JSON value is complete (including delimiter-terminated numbers/unions)."""
    if not stack:
        return True
    if len(stack) == 1:
        top = stack[0]
        if isinstance(top, _NumberFrame) and top.is_accepting():
            return True
        if isinstance(top, _LiteralFrame) and top.started and top.matched in top.targets:
            return True
        if isinstance(top, _UnionFrame):
            return any(_is_json_stack_complete(br) for br in top.branches)
    return False


# ---------------------------------------------------------------------------
# 3. Outer Grammar State (Think -> ToolCall / JSON -> Done)
# ---------------------------------------------------------------------------

_TOOL_OPEN_LIT = '<tool_call>\n{"name": "'
_TOOL_MID_LIT = ', "arguments": '
_TOOL_CLOSE_LIT = "}\n</tool_call>"


class ConstrainedGrammarState:
    """Complete token/text-level state machine for binding `tool_choice` and `response_format`."""

    def __init__(
        self,
        *,
        mode: str,  # "tool_call" | "json"
        tools_by_name: Optional[Dict[str, dict[str, Any]]] = None,
        json_schema: Optional[dict[str, Any]] = None,
        enable_thinking: bool = False,
        reasoning_budget: int = 0,
        strict_keys: bool = True,
    ) -> None:
        self.mode = mode
        self.tools_by_name: Dict[str, dict[str, Any]] = dict(tools_by_name or {})
        self.json_schema: dict[str, Any] = dict(json_schema or {})
        self.enable_thinking = bool(enable_thinking)
        self.reasoning_budget = max(0, int(reasoning_budget))
        self.strict_keys = bool(strict_keys)

        # Phases: THINK -> POST_THINK_WS -> TOOL_OPEN -> TOOL_NAME -> TOOL_MID -> JSON -> TOOL_CLOSE -> DONE
        self.phase: str = "THINK" if self.enable_thinking else ("TOOL_OPEN" if mode == "tool_call" else "JSON")
        self.think_tokens: int = 0
        self.ws_run: int = 0
        self.lit_pos: int = 0
        self.name_buf: str = ""
        self.name_targets: Tuple[str, ...] = tuple(f'{n}"' for n in self.tools_by_name.keys())
        self.chosen_tool: str = ""
        self.json_stack: List[_Frame] = (
            _frames_for_schema(self.json_schema, self.json_schema, strict_keys=False)
            if (mode == "json" and not self.enable_thinking)
            else []
        )

    def clone(self) -> "ConstrainedGrammarState":
        c = ConstrainedGrammarState.__new__(ConstrainedGrammarState)
        c.mode = self.mode
        c.tools_by_name = self.tools_by_name
        c.json_schema = self.json_schema
        c.enable_thinking = self.enable_thinking
        c.reasoning_budget = self.reasoning_budget
        c.strict_keys = self.strict_keys
        c.phase = self.phase
        c.think_tokens = self.think_tokens
        c.ws_run = self.ws_run
        c.lit_pos = self.lit_pos
        c.name_buf = self.name_buf
        c.name_targets = self.name_targets
        c.chosen_tool = self.chosen_tool
        c.json_stack = [f.clone() for f in self.json_stack]
        return c

    def _enter_payload(self) -> None:
        if self.mode == "tool_call":
            self.phase = "TOOL_OPEN"
            self.lit_pos = 0
        else:
            self.phase = "JSON"
            self.json_stack = _frames_for_schema(self.json_schema, self.json_schema, strict_keys=False)

    def is_done(self) -> bool:
        if self.phase == "DONE":
            return True
        if self.phase == "JSON" and self.mode == "json" and _is_json_stack_complete(self.json_stack):
            return True
        return False

    def feed_text(self, text: str) -> bool:
        """Advance state by `text` (decoded token piece). Returns True if valid."""
        if not text:
            return False

        # Special fast handling for THINK phase
        if self.phase == "THINK":
            idx = text.find("</think>")
            if idx != -1:
                after = text[idx + len("</think>"):]
                self.phase = "POST_THINK_WS"
                if not after:
                    return True
                return self.feed_text(after)
            if self.reasoning_budget > 0 and self.think_tokens >= self.reasoning_budget:
                return False
            # Don't allow stray `<tool_call>` before `</think>` closes
            if "<tool_call>" in text:
                return False
            self.think_tokens += 1
            return True

        for ch in text:
            if not self._feed_char(ch):
                return False
        return True

    def _in_string_body(self) -> bool:
        if self.phase != "JSON" or not self.json_stack:
            return False
        top = self.json_stack[-1]
        if isinstance(top, _StringFrame) and top.substate == "IN_BODY":
            return True
        if isinstance(top, _ObjectFrame) and top.substate == "IN_KEY_FREE":
            return True
        return False

    def _feed_char(self, ch: str) -> bool:
        if not self._in_string_body():
            if ch in _JSON_WS:
                if self.ws_run >= 2:
                    return False
                self.ws_run += 1
            else:
                self.ws_run = 0
        for _ in range(8):
            ph = self.phase
            if ph == "POST_THINK_WS":
                if ch in _JSON_WS:
                    return True
                self._enter_payload()
                continue

            if ph == "TOOL_OPEN":
                if self.lit_pos < len(_TOOL_OPEN_LIT) and ch == _TOOL_OPEN_LIT[self.lit_pos]:
                    self.lit_pos += 1
                    if self.lit_pos == len(_TOOL_OPEN_LIT):
                        self.phase = "TOOL_NAME"
                        self.name_buf = ""
                    return True
                # Also tolerate optional whitespace before `<tool_call>`
                if self.lit_pos == 0 and ch in _JSON_WS:
                    return True
                return False

            if ph == "TOOL_NAME":
                cand = self.name_buf + ch
                matching = tuple(t for t in self.name_targets if t.startswith(cand))
                if not matching:
                    return False
                self.name_buf = cand
                self.name_targets = matching
                if cand in matching and len(matching) == 1:
                    self.chosen_tool = cand[:-1]  # strip trailing quote
                    self.phase = "TOOL_MID"
                    self.lit_pos = 0
                return True

            if ph == "TOOL_MID":
                if self.lit_pos < len(_TOOL_MID_LIT) and ch == _TOOL_MID_LIT[self.lit_pos]:
                    self.lit_pos += 1
                    if self.lit_pos == len(_TOOL_MID_LIT):
                        params_sc = self.tools_by_name.get(self.chosen_tool, {"type": "object", "properties": {}})
                        self.json_stack = _frames_for_schema(params_sc, params_sc, strict_keys=self.strict_keys)
                        self.phase = "JSON"
                    return True
                return False

            if ph == "JSON":
                if not _feed_json_char(self.json_stack, ch):
                    # Check if number/literal just completed and we should transition to TOOL_CLOSE
                    if self.mode == "tool_call" and _is_json_stack_complete(self.json_stack):
                        self.json_stack = []
                        self.phase = "TOOL_CLOSE"
                        self.lit_pos = 0
                        continue
                    return False
                if not self.json_stack:
                    if self.mode == "tool_call":
                        self.phase = "TOOL_CLOSE"
                        self.lit_pos = 0
                    else:
                        self.phase = "DONE"
                return True

            if ph == "TOOL_CLOSE":
                if self.lit_pos < len(_TOOL_CLOSE_LIT) and ch == _TOOL_CLOSE_LIT[self.lit_pos]:
                    self.lit_pos += 1
                    if self.lit_pos == len(_TOOL_CLOSE_LIT):
                        self.phase = "DONE"
                    return True
                # Allow omitting `\n` between `}` and `</tool_call>`
                if self.lit_pos == 1 and ch == "<":
                    self.lit_pos = 3  # matched "<" of "</tool_call>" (index 2 of "}\n</tool_call>")
                    return True
                return False

            if ph == "DONE":
                return ch in _JSON_WS

            return False
        return False

    def can_accept_text(self, text: str) -> bool:
        st = self.clone()
        return st.feed_text(text)


# ---------------------------------------------------------------------------
# 4. Fast Vocabulary Index & Token-Level Logit Masker
# ---------------------------------------------------------------------------

class VocabIndex:
    """Precomputed vocabulary index over a tokenizer for <0.5 ms per-step logit masking."""

    def __init__(self, tokenizer: Any, stop_ids: Optional[Iterable[int]] = None, vocab_size: int = 0) -> None:
        id_to_tok = getattr(tokenizer, "id_to_tok", None)
        n_tok = len(id_to_tok) if id_to_tok is not None else int(vocab_size or 0)
        self.vocab_size = max(n_tok, int(vocab_size or 0))
        specials = getattr(tokenizer, "specials", {}) or {}
        u2b = getattr(tokenizer, "u2b", None)

        self.tok_text: List[Optional[str]] = [None] * self.vocab_size
        self.tok_is_special: List[bool] = [False] * self.vocab_size
        self.exact_tok: Dict[str, int] = {}
        self.by_first_char: Dict[str, List[int]] = {}
        self.ws_ids: List[int] = []
        self.string_safe_ids: List[int] = []
        self.string_quote_ids: List[int] = []
        self.string_esc_ids: List[int] = []
        self.think_end_ids: List[int] = []
        self.stop_ids: Set[int] = set(int(i) for i in (stop_ids or ()) if 0 <= int(i) < self.vocab_size)

        for s_name in ("<|im_end|>", "<|endoftext|>", "</s>"):
            tid = specials.get(s_name)
            if tid is not None and 0 <= int(tid) < self.vocab_size:
                self.stop_ids.add(int(tid))

        if id_to_tok is not None:
            for tid in range(len(id_to_tok)):
                raw = id_to_tok[tid]
                is_sp = raw in specials
                self.tok_is_special[tid] = is_sp
                if is_sp:
                    text = raw
                    raw_bytes = raw.encode("utf-8", "ignore")
                elif u2b is not None:
                    b = bytearray()
                    for ch in raw:
                        bv = u2b.get(ch)
                        if bv is not None:
                            b.append(bv)
                        else:
                            b.extend(ch.encode("utf-8", "ignore"))
                    raw_bytes = bytes(b)
                    try:
                        text = raw_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        # Partial UTF-8 byte sequence: valid inside free JSON string body if no control/`"`/`\`
                        if raw_bytes and all(bb >= 0x20 and bb not in (0x22, 0x5C) for bb in raw_bytes):
                            self.string_safe_ids.append(tid)
                        continue
                else:
                    text = str(raw)
                    raw_bytes = text.encode("utf-8", "ignore")

                if not text:
                    continue
                self.tok_text[tid] = text
                if text not in self.exact_tok or is_sp:
                    self.exact_tok[text] = tid

                if "</think>" in text:
                    self.think_end_ids.append(tid)

                if is_sp and text not in ("<tool_call>", "</tool_call>", "</think>"):
                    continue

                fc = text[0]
                lst = self.by_first_char.get(fc)
                if lst is None:
                    self.by_first_char[fc] = [tid]
                else:
                    lst.append(tid)

                if all(c in _JSON_WS for c in text):
                    self.ws_ids.append(tid)

                if not is_sp:
                    has_ctrl = any(ord(c) < 0x20 for c in text)
                    has_q = '"' in text
                    has_bs = "\\" in text
                    if not has_ctrl and not has_q and not has_bs:
                        self.string_safe_ids.append(tid)
                    elif has_q and not has_ctrl:
                        self.string_quote_ids.append(tid)
                    elif has_bs and not has_ctrl:
                        self.string_esc_ids.append(tid)

        # Build fast NumPy boolean masks if NumPy is available
        self._np = None
        self.np_string_safe = None
        self.np_think_allowed = None
        try:
            import numpy as np
            self._np = np
            m_str = np.zeros(self.vocab_size, dtype=bool)
            if self.string_safe_ids:
                m_str[self.string_safe_ids] = True
            self.np_string_safe = m_str

            m_th = np.zeros(self.vocab_size, dtype=bool)
            m_th[:n_tok] = True
            for sid in self.stop_ids:
                m_th[sid] = False
            # Disallow `<tool_call>` before `</think>`
            tc_id = self.exact_tok.get("<tool_call>")
            if tc_id is not None:
                m_th[tc_id] = False
            self.np_think_allowed = m_th
        except ImportError:
            pass

    def _literal_candidate_ids(self, targets: Sequence[str], allow_ws: bool = False) -> List[int]:
        """Collect all candidate token IDs that can start or advance any string in `targets`."""
        seen: Set[int] = set()
        out: List[int] = []
        if allow_ws:
            for tid in self.ws_ids:
                if tid not in seen:
                    seen.add(tid)
                    out.append(tid)
        first_chars: Set[str] = set()
        for t in targets:
            if not t:
                continue
            first_chars.add(t[0])
            # Exact prefix lookups O(len(t))
            for k in range(1, len(t) + 1):
                tid = self.exact_tok.get(t[:k])
                if tid is not None and tid not in seen:
                    seen.add(tid)
                    out.append(tid)
        # Include cross-boundary tokens starting with `t[0]` (e.g. `", "` or `add_event",`)
        for fc in first_chars:
            for tid in self.by_first_char.get(fc, ()):
                if tid not in seen:
                    seen.add(tid)
                    out.append(tid)
        return out


def get_vocab_index(tokenizer: Any, stop_ids: Optional[Iterable[int]] = None, vocab_size: int = 0) -> VocabIndex:
    """Get or build a cached VocabIndex attached to `tokenizer`."""
    cached = getattr(tokenizer, "_awzeal_vocab_index", None)
    if isinstance(cached, VocabIndex) and (vocab_size == 0 or cached.vocab_size >= vocab_size):
        return cached
    idx = VocabIndex(tokenizer, stop_ids=stop_ids, vocab_size=vocab_size)
    try:
        setattr(tokenizer, "_awzeal_vocab_index", idx)
    except Exception:
        pass
    return idx


def _expected_first_chars_for_stack(stack: List[_Frame]) -> Tuple[Set[str], bool, bool]:
    """Return `(first_chars, allow_ws, is_free_string_body)` for candidate pruning."""
    if not stack:
        return set(), True, False
    top = stack[-1]

    if isinstance(top, _UnionFrame):
        chars: Set[str] = set()
        ws = False
        free_str = False
        for br in top.branches:
            c, w, fs = _expected_first_chars_for_stack(br)
            chars |= c
            ws = ws or w
            free_str = free_str or fs
        return chars, ws, free_str

    if isinstance(top, _AnyValueFrame):
        return set('{["tfn-0123456789'), True, False

    if isinstance(top, _LiteralFrame):
        rem = top.remaining_targets()
        chars = {t[0] for t in rem if t}
        allow_ws = not top.started and top.skip_leading_ws
        if top.started and top.matched in top.targets:
            p_chars, p_ws, _ = _expected_first_chars_for_stack(stack[:-1])
            chars |= p_chars
            allow_ws = allow_ws or p_ws
        return chars, allow_ws, False

    if isinstance(top, _StringFrame):
        if top.substate == "EXPECT_QUOTE":
            return {'"'}, True, False
        if top.substate == "IN_BODY":
            if top.fmt == "date":
                idx = top.char_count
                if idx == len(_DATE_TEMPLATE):
                    return {'"'}, False, False
                ch = _DATE_TEMPLATE[idx]
                return (set(_DIGITS) if ch == "d" else {ch}), False, False
            if top.fmt == "time":
                idx = top.char_count
                c: Set[str] = {'"'} if idx in (5, 8) else set()
                if idx < len(_TIME_TEMPLATE):
                    ch = _TIME_TEMPLATE[idx]
                    c |= set(_DIGITS) if ch == "d" else {ch}
                return c, False, False
            return set(), False, True
        if top.substate == "IN_ESC":
            return set(_SIMPLE_ESCAPES) | {"u"}, False, False
        return set(_HEX_CHARS), False, False

    if isinstance(top, _NumberFrame):
        st = top.substate
        if st == "START":
            return set("-0123456789"), True, False
        if st == "AFTER_MINUS":
            return set("0123456789"), False, False
        if st == "AFTER_DOT":
            return set("0123456789"), False, False
        if st == "AFTER_E":
            return set("+-0123456789"), False, False
        if st == "AFTER_E_SIGN":
            return set("0123456789"), False, False
        # Accepting number states: digits/dot/exp OR parent delimiters
        chars = set()
        if st in ("IN_INT", "IN_FRAC", "IN_EXP"):
            chars |= set(_DIGITS)
        if not top.integer_only:
            if st in ("AFTER_ZERO", "IN_INT"):
                chars |= {".", "e", "E"}
            elif st == "IN_FRAC":
                chars |= {"e", "E"}
        p_chars, p_ws, _ = _expected_first_chars_for_stack(stack[:-1])
        return chars | p_chars, p_ws, False

    if isinstance(top, _ObjectFrame):
        st = top.substate
        if st == "EXPECT_LBRACE":
            return {"{"}, True, False
        if st == "EXPECT_KEY_OR_RBRACE":
            c = set()
            if top.can_close():
                c.add("}")
            rem = top.remaining_keys()
            if rem is None or len(rem) > 0:
                c.add('"')
            return c, True, False
        if st == "EXPECT_KEY":
            return {'"'}, True, False
        if st == "IN_KEY_LIT":
            rem_lits = tuple(t[top.active_key_pos:] for t in top.active_key_lits if len(t) > top.active_key_pos)
            return {t[0] for t in rem_lits if t}, False, False
        if st == "IN_KEY_FREE":
            if top.key_esc == "":
                return set(), False, True
            if top.key_esc == "ESC":
                return set(_SIMPLE_ESCAPES) | {"u"}, False, False
            return set(_HEX_CHARS), False, False
        if st == "EXPECT_COLON":
            return {":"}, True, False
        if st == "AFTER_VALUE":
            c = set()
            if top.can_close():
                c.add("}")
            rem = top.remaining_keys()
            if rem is None or len(rem) > 0:
                c.add(",")
            return c, True, False

    if isinstance(top, _ArrayFrame):
        st = top.substate
        if st == "EXPECT_LBRACKET":
            return {"["}, True, False
        if st == "EXPECT_ITEM_OR_RBRACKET":
            c = {"]"} if top.count >= top.min_items else set()
            if top.max_items is None or top.count < top.max_items:
                item_frames = _frames_for_schema(top.item_schema, top.root, strict_keys=top.strict_keys)
                ic, _, _ = _expected_first_chars_for_stack(item_frames)
                c |= ic
            return c, True, False
        if st == "EXPECT_ITEM":
            item_frames = _frames_for_schema(top.item_schema, top.root, strict_keys=top.strict_keys)
            ic, _, _ = _expected_first_chars_for_stack(item_frames)
            return ic, True, False
        if st == "AFTER_ITEM":
            c = set()
            if top.count >= top.min_items:
                c.add("]")
            if top.max_items is None or top.count < top.max_items:
                c.add(",")
            return c, True, False

    return set(), True, False


class TokenConstraint:
    """Per-request constrained decoding controller wired into `_sample_from_logits`."""

    def __init__(
        self,
        state: ConstrainedGrammarState,
        vocab_index: VocabIndex,
        *,
        description: str = "",
    ) -> None:
        self.state = state
        self.vidx = vocab_index
        self.description = description

    def allowed_tokens(self) -> Tuple[Optional[Any], Optional[List[int]]]:
        """Return `(numpy_bool_mask_or_None, allowed_id_list_or_None)` for the current step.

        Exactly one of the two is non-None (fast NumPy mask for open string/think states,
        compact exact ID list for structural/literal/schema states).
        """
        st = self.state
        vidx = self.vidx
        ph = st.phase

        if ph == "THINK":
            if st.reasoning_budget > 0 and st.think_tokens >= st.reasoning_budget:
                # Force closing `</think>`
                return None, list(vidx.think_end_ids) if vidx.think_end_ids else list(vidx.stop_ids)
            if vidx.np_think_allowed is not None:
                return vidx.np_think_allowed, None
            return None, [
                tid for tid in range(vidx.vocab_size)
                if tid not in vidx.stop_ids and vidx.tok_text[tid] != "<tool_call>"
            ]

        if ph == "DONE":
            allowed = list(vidx.stop_ids)
            # Also allow trailing whitespace if no stop token exists in tiny mock vocabs
            return None, allowed if allowed else list(vidx.ws_ids)

        if ph == "POST_THINK_WS":
            first_target = _TOOL_OPEN_LIT if st.mode == "tool_call" else ""
            cands: Set[int] = set(vidx.ws_ids)
            if st.mode == "tool_call":
                cands.update(vidx._literal_candidate_ids((first_target,), allow_ws=True))
            else:
                tmp_frames = _frames_for_schema(st.json_schema, st.json_schema, strict_keys=False)
                fchars, _, _ = _expected_first_chars_for_stack(tmp_frames)
                for fc in fchars:
                    cands.update(vidx.by_first_char.get(fc, ()))
            return None, [tid for tid in cands if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)]

        if ph == "TOOL_OPEN":
            rem = _TOOL_OPEN_LIT[st.lit_pos:]
            cands = vidx._literal_candidate_ids((rem,), allow_ws=(st.lit_pos == 0))
            return None, [tid for tid in cands if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)]

        if ph == "TOOL_NAME":
            rem_lits = tuple(t[len(st.name_buf):] for t in st.name_targets if len(t) > len(st.name_buf))
            cands = vidx._literal_candidate_ids(rem_lits, allow_ws=False)
            return None, [tid for tid in cands if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)]

        if ph == "TOOL_MID":
            rem = _TOOL_MID_LIT[st.lit_pos:]
            cands = vidx._literal_candidate_ids((rem,), allow_ws=False)
            return None, [tid for tid in cands if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)]

        if ph == "TOOL_CLOSE":
            rem = _TOOL_CLOSE_LIT[st.lit_pos:]
            targets = (rem, "}</tool_call>") if st.lit_pos == 0 else ((rem, "</tool_call>") if st.lit_pos == 1 else (rem,))
            cands = vidx._literal_candidate_ids(targets, allow_ws=False)
            return None, [tid for tid in cands if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)]

        if ph == "JSON":
            # Check if we are in a free-form JSON string interior (fast NumPy mask path!)
            fchars, allow_ws, is_free_str = _expected_first_chars_for_stack(st.json_stack)
            if is_free_str:
                extra_valid: List[int] = []
                for tid in vidx.string_quote_ids:
                    t = vidx.tok_text[tid]
                    if t is not None and st.can_accept_text(t):
                        extra_valid.append(tid)
                for tid in vidx.string_esc_ids:
                    t = vidx.tok_text[tid]
                    if t is not None and st.can_accept_text(t):
                        extra_valid.append(tid)

                # Respect maxLength on string if set
                top = st.json_stack[-1] if st.json_stack else None
                at_max_len = (
                    isinstance(top, _StringFrame)
                    and top.max_len is not None
                    and top.char_count >= top.max_len
                )
                if at_max_len:
                    return None, extra_valid

                if vidx.np_string_safe is not None:
                    mask = vidx.np_string_safe.copy()
                    if isinstance(top, _StringFrame) and top.max_len is not None:
                        rem_chars = top.max_len - top.char_count
                        # Narrow safe tokens to those within rem_chars
                        narrow = [
                            tid for tid in vidx.string_safe_ids
                            if (t := vidx.tok_text[tid]) is not None and len(t) <= rem_chars
                        ]
                        return None, narrow + extra_valid
                    if extra_valid:
                        mask[extra_valid] = True
                    return mask, None
                return None, list(vidx.string_safe_ids) + extra_valid

            # Structural / finite-choice / number / date / object-key state
            cand_set: Set[int] = set()
            if allow_ws:
                cand_set.update(vidx.ws_ids)
            for fc in fchars:
                cand_set.update(vidx.by_first_char.get(fc, ()))
            # If JSON is complete in `tool_call` mode, also allow `}\n</tool_call>` / `}</tool_call>`
            if st.mode == "tool_call" and _is_json_stack_complete(st.json_stack):
                cand_set.update(vidx._literal_candidate_ids((_TOOL_CLOSE_LIT, "}</tool_call>"), allow_ws=True))
            valid_ids = [
                tid for tid in cand_set
                if (t := vidx.tok_text[tid]) is not None and st.can_accept_text(t)
            ]
            # In pure JSON mode, if root value is already complete (e.g. standalone number/bool), EOS is also valid
            if st.mode == "json" and _is_json_stack_complete(st.json_stack):
                for sid in vidx.stop_ids:
                    if sid not in valid_ids:
                        valid_ids.append(sid)
            return None, valid_ids

        return None, list(vidx.stop_ids)

    def advance(self, tok_id: int) -> None:
        """Advance grammar state after `tok_id` has been sampled."""
        if tok_id in self.vidx.stop_ids:
            return
        text = self.vidx.tok_text[tok_id] if 0 <= tok_id < self.vidx.vocab_size else None
        if text is not None:
            self.state.feed_text(text)
        else:
            # Partial UTF-8 byte token inside a free string body: advance char_count safely
            if self.state.phase == "THINK":
                self.state.think_tokens += 1


def build_request_constraint(
    *,
    tokenizer: Any,
    stop_ids: Optional[Iterable[int]] = None,
    vocab_size: int = 0,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    tool_choice: Any = None,
    response_format: Any = None,
    enable_thinking: bool = False,
    reasoning_budget: int = 0,
) -> Optional[TokenConstraint]:
    """Build a `TokenConstraint` for a `/v1/chat/completions` request, or `None` if unconstrained.

    Raises `ValueError` on invalid `tool_choice` (e.g. `required` with no tools, or named tool
    not present in `tools`) or invalid `response_format`.
    """
    rf_mode, rf_schema = parse_response_format(response_format)
    offered = normalize_offered_tools(tools)

    # Check binding tool_choice first
    binding_tools: Optional[Dict[str, dict[str, Any]]] = None
    desc = ""
    if isinstance(tool_choice, str):
        tc_low = tool_choice.strip().lower()
        if tc_low == "required":
            if not offered:
                raise ValueError("tool_choice='required' requires a non-empty 'tools' list.")
            binding_tools = offered
            desc = f"tool_choice=required({','.join(offered.keys())})"
    elif isinstance(tool_choice, dict):
        fn_obj = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else None
        target_name = str(fn_obj.get("name") or "").strip() if fn_obj else ""
        if target_name:
            if not offered:
                raise ValueError(
                    f"tool_choice targeted function {target_name!r}, but no 'tools' were provided."
                )
            if target_name not in offered:
                raise ValueError(
                    f"tool_choice targeted function {target_name!r}, which is not in offered tools {list(offered.keys())!r}."
                )
            binding_tools = {target_name: offered[target_name]}
            desc = f"tool_choice=function({target_name})"

    if binding_tools is not None:
        if tokenizer is None:
            return None
        vidx = get_vocab_index(tokenizer, stop_ids=stop_ids, vocab_size=vocab_size)
        state = ConstrainedGrammarState(
            mode="tool_call",
            tools_by_name=binding_tools,
            enable_thinking=enable_thinking,
            reasoning_budget=reasoning_budget,
            strict_keys=True,
        )
        return TokenConstraint(state, vidx, description=desc)

    if rf_mode in ("json_object", "json_schema") and rf_schema is not None:
        if tokenizer is None:
            return None
        vidx = get_vocab_index(tokenizer, stop_ids=stop_ids, vocab_size=vocab_size)
        state = ConstrainedGrammarState(
            mode="json",
            json_schema=rf_schema,
            enable_thinking=enable_thinking,
            reasoning_budget=reasoning_budget,
            strict_keys=False,
        )
        return TokenConstraint(state, vidx, description=f"response_format={rf_mode}")

    return None
