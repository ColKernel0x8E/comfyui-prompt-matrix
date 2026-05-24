"""Axis parsing, expansion, and validation for PromptMatrix node."""

RESERVED_KEYS: frozenset[str] = frozenset({"<seed>", "<steps>", "<cfg>", "<denoise>"})

SEED_MIN:    int   = 0
SEED_MAX:    int   = 2**64 - 1
STEPS_MIN:   int   = 1
STEPS_MAX:   int   = 200
CFG_MIN:     float = 0.0
CFG_MAX:     float = 30.0
DENOISE_MIN: float = 0.0
DENOISE_MAX: float = 1.0

_RESERVED_META: dict[str, tuple] = {
    "<seed>":    (int,   SEED_MIN,    SEED_MAX,    "integers"),
    "<steps>":   (int,   STEPS_MIN,   STEPS_MAX,   "integers"),
    "<cfg>":     (float, CFG_MIN,     CFG_MAX,     "numbers"),
    "<denoise>": (float, DENOISE_MIN, DENOISE_MAX, "numbers"),
}


def _substitute_prompt(prompt: str, key: str, value: str) -> str:
    """Return prompt with all occurrences of key replaced by value.

    Returns prompt unchanged when key is empty (inactive axis guard).
    """
    if not key:
        return prompt
    return prompt.replace(key, value)


def _has_close_quote(s: str, start: int) -> bool:
    """Return True if s contains an unescaped `"` at or after index start."""
    i = start
    while i < len(s):
        if s[i] == '\\':
            i += 2
            continue
        if s[i] == '"':
            return True
        i += 1
    return False


def parse_axis(s: str) -> list[str] | None:
    """Parse an axis string into a list of entries.

    Returns None if the axis should be skipped, else a list of entries.

    Skip if:
    - Empty/whitespace-only after strip
    - Starts with a leading comma

    Otherwise: split on commas outside quoted strings, strip each entry,
    preserve order and duplicates.
    - Only `"` acts as a quoting character; `'` is always a literal character.
    - Quoted values may contain commas, e.g. `key, "a long, winding road"`.
    - An opening `"` with no matching closing `"` is kept as a literal character.
    - `\\` escapes the following character both inside and outside quotes,
      e.g. `\\,` includes a literal comma in an unquoted token.
    - Trailing comma → empty final entry.
    - Internal `,,` → empty middle entry.

    If the first entry (post-trim) is empty string, the axis is skipped (return None).
    Otherwise the first entry is the search key.
    """
    s = s.strip()

    if not s:
        return None

    if s.startswith(","):
        return None

    entries: list[str] = []
    current = ""
    in_quote = False
    escape = False

    for i, ch in enumerate(s):
        if escape:
            current += ch
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            if not in_quote:
                if _has_close_quote(s, i + 1):
                    in_quote = True
                else:
                    current += ch
            else:
                in_quote = False
            continue

        if ch == "," and not in_quote:
            entries.append(current.strip())
            current = ""
        else:
            current += ch

    entries.append(current.strip())

    if entries and entries[0] == "":
        return None

    return entries


def _expand_seed_axis(lst: list[str] | None, seed: int, seed_count: int) -> list[str] | None:
    """Expand ["<seed>"] (auto-generate mode) to key + seed_count seeds; pass everything else through."""
    if lst == ["<seed>"]:
        return ["<seed>"] + [str(seed + i) for i in range(seed_count)]
    return lst


def check_seed_auto_mode(x_seed_auto: bool, y_seed_auto: bool, batch_in_node: bool) -> None:
    """Raise ValueError if <seed> auto-generate mode is used without batch_in_node enabled."""
    if x_seed_auto and not batch_in_node:
        raise ValueError(
            "<seed> auto-generate requires 'batch in node' (set 'batch in node' to on)"
        )
    if y_seed_auto and not batch_in_node:
        raise ValueError(
            "<seed> auto-generate requires 'batch in node' (set 'batch in node' to on)"
        )


def parse_reserved_values(key: str, values: list[str]) -> list[int | float]:
    """Parse and range-check values for a reserved parameter key.

    Raises ValueError with a descriptive message on any invalid entry.
    """
    meta = _RESERVED_META.get(key)
    if meta is None:
        raise ValueError(f"Unknown reserved key: {key!r}")
    cast, lo, hi, type_name = meta
    result: list[int | float] = []
    for raw in values:
        v = raw.strip()
        try:
            parsed = cast(v)
        except ValueError:
            raise ValueError(f"{key} values must be {type_name}, got: {v!r}")
        if not (lo <= parsed <= hi):
            raise ValueError(f"{key} value out of range [{lo}, {hi}]: {parsed}")
        result.append(parsed)
    return result
