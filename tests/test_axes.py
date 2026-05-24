"""Tests for axes.py — axis parsing, expansion, and validation."""

import pytest
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from axes import (
    parse_axis, _substitute_prompt, RESERVED_KEYS, parse_reserved_values,
    _expand_seed_axis, check_seed_auto_mode,
)


class TestParseAxis:
    """Test suite for parse_axis function."""

    def test_empty_string(self):
        """Empty string should return None."""
        assert parse_axis("") is None

    def test_whitespace_only(self):
        """Whitespace-only string should return None."""
        assert parse_axis("   ") is None
        assert parse_axis("\t") is None
        assert parse_axis("\n") is None

    def test_leading_comma(self):
        """Leading comma should return None."""
        assert parse_axis(",foo") is None
        assert parse_axis(", foo") is None

    def test_single_entry(self):
        """Single entry should be returned."""
        assert parse_axis("key") == ["key"]

    def test_multiple_entries(self):
        """Multiple entries should be returned as list."""
        assert parse_axis("key, val1, val2") == ["key", "val1", "val2"]

    def test_trailing_comma(self):
        """Trailing comma should create empty final entry."""
        assert parse_axis("key,") == ["key", ""]
        assert parse_axis("key, val,") == ["key", "val", ""]

    def test_internal_commas(self):
        """Internal double commas should create empty entries."""
        assert parse_axis("key,,val") == ["key", "", "val"]
        assert parse_axis("key, , val") == ["key", "", "val"]

    def test_whitespace_trimming(self):
        """Whitespace around entries should be trimmed."""
        assert parse_axis("  key  , val1  , val2  ") == ["key", "val1", "val2"]
        assert parse_axis("key ,\tval1\t, \nval2\n") == ["key", "val1", "val2"]

    def test_empty_first_entry(self):
        """If first entry is empty string, return None."""
        assert parse_axis(" , val1, val2") is None
        assert parse_axis("  , val") is None

    def test_duplicates_preserved(self):
        """Duplicate entries should be preserved."""
        assert parse_axis("key, val, val") == ["key", "val", "val"]

    def test_order_preserved(self):
        """Entry order should be preserved."""
        assert parse_axis("a, b, c, d") == ["a", "b", "c", "d"]

    def test_complex_values(self):
        """Values can contain spaces and special characters."""
        assert parse_axis("key, hello world, test-value") == ["key", "hello world", "test-value"]

    def test_single_character_entries(self):
        """Single character entries should work."""
        assert parse_axis("a, b, c") == ["a", "b", "c"]

    def test_numeric_entries(self):
        """Numeric-looking entries should work as strings."""
        assert parse_axis("123, 456, 789") == ["123", "456", "789"]

    def test_quoted_values(self):
        """Only double-quotes act as quoting characters; single-quotes are literals."""
        assert parse_axis('key, "a long, winding road", cat') == ["key", "a long, winding road", "cat"]
        # Single-quotes are literal characters, so the comma still splits entries.
        assert parse_axis("key, 'a long, winding road'") == ["key", "'a long", "winding road'"]

    def test_quotes_stripped_from_comma_free_value(self):
        """Double-quotes around a value with no embedded comma are stripped."""
        assert parse_axis('key, "simple"') == ["key", "simple"]

    def test_unclosed_quote_kept_as_literal(self):
        """An opening double-quote with no matching close is kept as a literal character."""
        assert parse_axis('key, "unclosed') == ["key", '"unclosed']

    def test_escape_comma(self):
        r"""Backslash before a comma makes it a literal character in the token."""
        assert parse_axis(r"key, val\,ue") == ["key", "val,ue"]

    def test_escape_backslash(self):
        r"""Double backslash produces a single literal backslash in the result."""
        assert parse_axis(r"key, a\\b") == ["key", r"a\b"]


class TestSubstitution:
    """Tests for _substitute_prompt helper."""

    def test_key_present_in_prompt(self):
        """Key found in prompt is replaced with value."""
        assert _substitute_prompt("a {style} painting", "{style}", "watercolor") == "a watercolor painting"

    def test_key_absent_from_prompt(self):
        """Key not found in prompt leaves prompt unchanged."""
        assert _substitute_prompt("a painting", "{style}", "watercolor") == "a painting"

    def test_empty_key_is_no_op(self):
        """Empty key (inactive axis) returns prompt unchanged."""
        assert _substitute_prompt("a painting", "", "anything") == "a painting"

    def test_overlapping_xy_keys_applied_sequentially(self):
        """X and Y substitutions applied in sequence both take effect independently."""
        prompt = "{subject} in {style}"
        after_x = _substitute_prompt(prompt, "{subject}", "cat")
        after_y = _substitute_prompt(after_x, "{style}", "watercolor")
        assert after_y == "cat in watercolor"

    def test_substring_key_longer_first_correct(self):
        """Replacing the longer key first avoids clobbering the shorter key's occurrences."""
        prompt = "A THING standing next to a THING2"
        after_long = _substitute_prompt(prompt, "THING2", "lamp")
        after_short = _substitute_prompt(after_long, "THING", "man")
        assert after_short == "A man standing next to a lamp"

    def test_substring_key_shorter_first_breaks(self):
        """Replacing the shorter key first erroneously replaces inside the longer key."""
        prompt = "A THING standing next to a THING2"
        after_short = _substitute_prompt(prompt, "THING", "man")
        after_long = _substitute_prompt(after_short, "THING2", "lamp")
        # "THING2" is already gone — this is the broken ordering
        assert after_long != "A man standing next to a lamp"

    def test_empty_value_removes_key(self):
        """Value of empty string removes the key from the prompt."""
        assert _substitute_prompt("a {style} painting", "{style}", "") == "a  painting"

    def test_all_occurrences_replaced(self):
        """All occurrences of the key are replaced, not just the first."""
        assert _substitute_prompt("{a} and {a}", "{a}", "cat") == "cat and cat"


class TestReservedKeys:
    """Tests for RESERVED_KEYS constant and parse_reserved_values()."""

    def test_reserved_keys_contains_expected_members(self):
        assert RESERVED_KEYS == {"<seed>", "<steps>", "<cfg>", "<denoise>"}

    # parse_axis returns the reserved key token as the key — no special stripping
    def test_parse_axis_cfg_with_values(self):
        assert parse_axis("<cfg>, 5.0, 7.5") == ["<cfg>", "5.0", "7.5"]

    def test_parse_axis_seed_alone_returns_single_entry(self):
        # Single-entry reserved key is NOT None — auto-expand happens in execute()
        assert parse_axis("<seed>") == ["<seed>"]

    # parse_reserved_values — valid inputs
    def test_seed_valid_integers(self):
        assert parse_reserved_values("<seed>", ["100", "200"]) == [100, 200]

    def test_steps_valid_integers(self):
        assert parse_reserved_values("<steps>", ["20", "40"]) == [20, 40]

    def test_cfg_valid_floats(self):
        assert parse_reserved_values("<cfg>", ["5.0", "7.5"]) == [5.0, 7.5]

    def test_denoise_valid_floats(self):
        assert parse_reserved_values("<denoise>", ["0.5", "1.0"]) == [0.5, 1.0]

    def test_seed_zero_and_max(self):
        assert parse_reserved_values("<seed>", ["0", str(2**64 - 1)]) == [0, 2**64 - 1]

    def test_cfg_zero_allowed(self):
        assert parse_reserved_values("<cfg>", ["0.0"]) == [0.0]

    def test_denoise_zero_allowed(self):
        assert parse_reserved_values("<denoise>", ["0.0"]) == [0.0]

    # parse_reserved_values — invalid type
    def test_seed_non_integer_raises(self):
        with pytest.raises(ValueError, match="<seed>"):
            parse_reserved_values("<seed>", ["abc"])

    def test_steps_non_integer_raises(self):
        with pytest.raises(ValueError, match="<steps>"):
            parse_reserved_values("<steps>", ["2.5"])

    def test_cfg_non_numeric_raises(self):
        with pytest.raises(ValueError, match="<cfg>"):
            parse_reserved_values("<cfg>", ["lots"])

    def test_denoise_non_numeric_raises(self):
        with pytest.raises(ValueError, match="<denoise>"):
            parse_reserved_values("<denoise>", ["strong"])

    # parse_reserved_values — out of range
    def test_seed_negative_raises(self):
        with pytest.raises(ValueError, match="<seed>"):
            parse_reserved_values("<seed>", ["-1"])

    def test_seed_above_max_raises(self):
        with pytest.raises(ValueError, match="<seed>"):
            parse_reserved_values("<seed>", [str(2**64)])

    def test_steps_zero_raises(self):
        with pytest.raises(ValueError, match="<steps>"):
            parse_reserved_values("<steps>", ["0"])

    def test_steps_above_max_raises(self):
        with pytest.raises(ValueError, match="<steps>"):
            parse_reserved_values("<steps>", ["201"])

    def test_cfg_above_max_raises(self):
        with pytest.raises(ValueError, match="<cfg>"):
            parse_reserved_values("<cfg>", ["35.0"])

    def test_denoise_above_one_raises(self):
        with pytest.raises(ValueError, match="<denoise>"):
            parse_reserved_values("<denoise>", ["1.5"])

    def test_denoise_negative_raises(self):
        with pytest.raises(ValueError, match="<denoise>"):
            parse_reserved_values("<denoise>", ["-0.1"])

    def test_seed_axis_auto_expand(self):
        assert _expand_seed_axis(["<seed>"], seed=100, seed_count=3) == ["<seed>", "100", "101", "102"]

    def test_non_seed_single_entry_not_expanded(self):
        assert _expand_seed_axis(["mykey"], seed=0, seed_count=1) == ["mykey"]

    def test_unknown_reserved_key_raises(self):
        with pytest.raises(ValueError, match="Unknown reserved key"):
            parse_reserved_values("<unknown>", ["1.0"])


class TestExpandSeedAxis:
    def test_auto_expands_using_seed_and_count(self):
        assert _expand_seed_axis(["<seed>"], seed=5, seed_count=3) == ["<seed>", "5", "6", "7"]

    def test_seed_count_one(self):
        assert _expand_seed_axis(["<seed>"], seed=42, seed_count=1) == ["<seed>", "42"]

    def test_explicit_seeds_pass_through(self):
        lst = ["<seed>", "100", "200"]
        assert _expand_seed_axis(lst, seed=0, seed_count=5) == lst

    def test_non_seed_list_passes_through(self):
        lst = ["style", "realistic", "painterly"]
        assert _expand_seed_axis(lst, seed=0, seed_count=3) == lst

    def test_none_passes_through(self):
        assert _expand_seed_axis(None, seed=0, seed_count=3) is None


class TestCheckSeedAutoMode:
    def test_x_auto_without_batch_raises(self):
        with pytest.raises(ValueError, match="batch in node"):
            check_seed_auto_mode(x_seed_auto=True, y_seed_auto=False, batch_in_node=False)

    def test_y_auto_without_batch_raises(self):
        with pytest.raises(ValueError, match="batch in node"):
            check_seed_auto_mode(x_seed_auto=False, y_seed_auto=True, batch_in_node=False)

    def test_x_auto_with_batch_ok(self):
        check_seed_auto_mode(x_seed_auto=True, y_seed_auto=False, batch_in_node=True)

    def test_y_auto_with_batch_ok(self):
        check_seed_auto_mode(x_seed_auto=False, y_seed_auto=True, batch_in_node=True)

    def test_no_auto_no_batch_ok(self):
        check_seed_auto_mode(x_seed_auto=False, y_seed_auto=False, batch_in_node=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
