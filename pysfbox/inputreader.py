"""Namics input-file parser.

Namics input files consist of lines

    keyword : name : parameter : value

with `//` comments, blank lines, and the word `start` on its own line closing
a calculation. Settings accumulate across `start` blocks (later blocks add to
or override earlier ones), exactly as in Namics. `alias : X : value : v`
defines `#X#` substitutions (composition strings, n_layers values, and the
`sys` and `newton` values), and a `var` block
defines a parameter scan within one calculation.

Because output-specification lines may repeat a parameter with different
values (e.g. `kal : mon : G : 1st_M_phi_z` and `kal : mon : G : 2nd_M_phi_z`),
every parameter stores a LIST of values; use `last(...)` for normal settings
(override semantics) and the full list for output specs.
"""

import re
from collections import OrderedDict


def _parse_line(line):
    line = line.split("//")[0].strip()
    if not line:
        return None
    if line.lower() == "start":
        return "START"
    parts = [p.strip() for p in line.split(":")]
    if len(parts) < 4:
        raise ValueError(f"cannot parse input line: '{line}'")
    key, name, param = parts[0], parts[1], parts[2]
    value = ":".join(parts[3:]).strip()
    return key, name, param, value


def read_input(path):
    """Parse a Namics .in file -> list of calculations.

    Each calculation is settings[(key, name)][param] = [values...], with
    settings accumulated over consecutive `start` blocks.
    """
    # UTF-8 with an optional byte-order mark (a BOM used to glue itself to
    # the first key, so the first line was dropped as an unknown block --
    # review 6 Oct 2026, #71); a non-UTF-8 file (e.g. a cp1252 comment)
    # falls back to latin-1, which decodes every byte
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = text.splitlines()

    calculations = []
    settings = OrderedDict()
    block_has_content = False
    for ln in lines:
        parsed = _parse_line(ln)
        if parsed is None:
            continue
        if parsed == "START":
            calculations.append(_copy(settings))
            block_has_content = False
            continue
        key, name, param, value = parsed
        params = settings.setdefault((key, name), OrderedDict())
        params.setdefault(param, []).append(value)
        block_has_content = True
    if block_has_content or not calculations:
        calculations.append(_copy(settings))
    return calculations


def _copy(settings):
    return OrderedDict((k, OrderedDict((p, list(v)) for p, v in d.items()))
                       for k, d in settings.items())


def last(params, key, default=None):
    """Override semantics: the last value given for a parameter."""
    v = params.get(key)
    return v[-1] if v else default


_TRUE, _FALSE = ("true", "1", "yes", "on"), ("false", "0", "no", "off")


def parse_bool(value, where, default=False):
    """A boolean keyword value: true/1/yes/on or false/0/no/off (any case);
    None -> default. Anything else RAISES with the keyword named (an
    unrecognised value read silently as one of the two would run a
    different calculation than the one written)."""
    if value is None:
        return default
    v = str(value).strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"{where} : {value} is not a boolean (write true or "
                     "false)")


def get_blocks(settings, key):
    """All (name, params) blocks for a keyword, in input order."""
    return [(name, params) for (k, name), params in settings.items()
            if k == key]


def set_value(settings, key, name, param, value):
    settings.setdefault((key, name), OrderedDict())[param] = [str(value)]


def _alias_eval(expr, values, with_scale=False):
    """Evaluate an alias EXPRESSION safely: numbers, alias names, + - * /,
    ^ or ** (power), unary minus and parentheses -- nothing else (a
    function call or attribute raises). Returns a float; with
    `with_scale=True` also the largest |operand| met at any + or - node
    (0 when the expression has none), the scale of its cancellation
    round-off (0.3 - (0.1 + 0.2) = -5.6e-17 against a scale 0.3)."""
    import ast
    import operator as _op
    ops = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul,
           ast.Div: _op.truediv, ast.Pow: _op.pow}
    scale = [0.0]

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value,
                                                         (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError(f"alias expression '#{expr}#': unknown "
                                 f"alias '{node.id}'")
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                scale[0] = max(scale[0], abs(a), abs(b))
            return ops[type(node.op)](a, b)
        raise ValueError(f"alias expression '#{expr}#': only numbers, "
                         "alias names, + - * / ^ and parentheses are allowed")
    v = ev(ast.parse(expr.replace("^", "**"), mode="eval"))
    return (v, scale[0]) if with_scale else v


def substitute_aliases(text, settings):
    """Replace #X# by the value of `alias : X : value`. PySFBox extension
    (18 Sep 2026): `#X+k#`, `#X-k#`, `#X*k#`, `#X/k#` substitute the alias
    value combined with the literal k -- so ONE scanned alias can move a
    rigid box range (`#Z-1#,1,1;#Z+1#,20,3`), where a range needs two
    coordinates that move together, or set a theta from a grafting density
    (`#SIG*48#`). Since 30 Sep 2026 the hashes may hold any ARITHMETIC
    EXPRESSION of alias names and numbers (`#1.9/S^3#`, `#(A+B)/2#`; + - * /
    ^ parentheses, evaluated by `_alias_eval`), so a scanned alias can drive
    several keywords through different formulas -- the solvent-size
    continuation at fixed per-molecule chi' = v*chi is `mon : S : seg_size :
    #S#` with `mon : A : chi_S : #1.9/S^3#`. The result is written as an
    integer when it lies within 1e-9 relative of a NONZERO integer (a box
    corner), as 0 when it is zero up to the round-off of a + or -, else as a
    float -- a small value (`#10^-P#`, `#C*1e-10#`) is never rounded. A
    missing value (None, `last()` of an absent key) passes through, so the
    caller's own 'is required' message is reached (review 27 Oct 2026,
    #56)."""
    if text is None or "#" not in str(text):
        return text
    values = {}
    for (key, name), params in settings.items():
        if key == "alias" and "value" in params:
            values[name] = str(params["value"][-1])
    if not values:
        return text

    def fmt(v, scale):
        # snap round-off near-integers (#S*100# with S = 0.29 gives
        # 28.999999999999996, which an integer reader truncated to 28 --
        # review 6 Oct 2026, #69) -- but only toward a NONZERO integer and
        # with a relative tolerance: an absolute 1e-9 below 1 wrote every
        # 0 < |v| <= 1e-9 as '0', so `phibulk : #10^-P#` at P = 10 silently
        # removed the molecule (review 27 Oct 2026, #1). Zero itself is
        # snapped only within the cancellation round-off of a + or -
        # (#A-B# with A = 0.3, B = 0.1+0.2), whose scale `_alias_eval`
        # reports; * / ^ never cancel, so #C*1e-12# is never snapped.
        r = round(v)
        if r != 0 and abs(v - r) <= 1e-9 * abs(v):
            return str(int(r))
        if abs(v) <= 1e-12 * scale:
            return "0"
        return repr(float(v))

    def sub(m):
        inner = m.group(1)
        if inner in values:
            return values[inner]              # plain #X#: verbatim text
        if not re.search(r"[A-Za-z_]", inner):
            return m.group(0)                 # no alias inside: leave alone
        # convert only the aliases this expression names: a composition
        # alias elsewhere in the file must not disable the arithmetic
        nums = {}
        for k in set(re.findall(r"[A-Za-z_]\w*", inner)) & set(values):
            try:
                nums[k] = float(values[k])
            except ValueError:
                raise ValueError(
                    f"alias expression '#{inner}#': alias '{k}' is not "
                    f"numeric ('{values[k]}')") from None
        return fmt(*_alias_eval(inner, nums, with_scale=True))
    return re.sub(r"#([^#\s]+)#", sub, text)


def _suggest(word, candidates):
    """A ' (did you mean ...?)' hint for a misspelled keyword value, or ''."""
    import difflib
    m = difflib.get_close_matches(word, sorted(candidates), n=1, cutoff=0.6)
    return f" (did you mean '{m[0]}'?)" if m else ""
