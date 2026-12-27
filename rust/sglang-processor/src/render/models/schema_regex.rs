//! Lightweight pure-Rust validation for JSON Schema `regex` format strings.
//!
//! Python's `jsonschema` checks `pattern` / `patternProperties` via `re.compile`.
//! Portable regexes are validated directly with Rust's `regex` crate; patterns
//! using Python-only constructs (lookarounds, backreferences, octal escapes,
//! possessive quantifiers, `\N{...}`, etc.) conservatively decline so hosts can
//! fall back cleanly while definite Python syntax errors (including Rust-only
//! syntax like `(?<name>...)`, `(?U)`, `(?R)`, `\p{L}`) are rejected immediately.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde_json::Value;

use crate::render::RenderError;

/// Cap per-pattern NFA/DFA build size (bytes) during syntax validation; larger
/// valid patterns decline cleanly to Python `re`.
const REGEX_SIZE_LIMIT: usize = 256 * 1024;

/// Cap group nesting depth below `regex-syntax`'s default limit (250) so deeply
/// nested valid Python patterns decline instead of failing with `NestLimitExceeded`.
const MAX_PORTABLE_GROUP_DEPTH: usize = 200;

/// Validate all regex patterns in actual JSON Schema keyword positions inside a
/// tool's `parameters` schema. Definite syntax errors (`RenderError::Failed`)
/// always take precedence over `RenderError::Declined` across subschemas.
pub(super) fn check_schema_regexes(index: usize, schema: &Value) -> Result<(), RenderError> {
    let mut declined = None;
    walk_schema(index, schema, &mut declined)?;
    if let Some(reason) = declined {
        return Err(RenderError::Declined(reason));
    }
    Ok(())
}

/// Walk only JSON Schema Draft 2020-12 keyword positions (ignoring property
/// names under `properties` / `$defs` / `definitions`, unknown keywords such as
/// Draft-07 `additionalItems`, and literal values under `default` / `enum` /
/// `const` / `examples`).
fn walk_schema(
    index: usize,
    root: &Value,
    declined: &mut Option<String>,
) -> Result<(), RenderError> {
    let mut stack = vec![root];
    while let Some(schema) = stack.pop() {
        let Some(map) = schema.as_object() else {
            continue;
        };
        if let Some(pattern) = map.get("pattern").and_then(Value::as_str) {
            record_pattern_check(index, pattern, declined)?;
        }
        if let Some(props) = map.get("patternProperties").and_then(Value::as_object) {
            for (pattern, subschema) in props {
                record_pattern_check(index, pattern, declined)?;
                stack.push(subschema);
            }
        }
        for key in ["properties", "$defs", "definitions", "dependentSchemas"] {
            if let Some(subschemas) = map.get(key).and_then(Value::as_object) {
                stack.extend(subschemas.values());
            }
        }
        if let Some(deps) = map.get("dependencies").and_then(Value::as_object) {
            stack.extend(deps.values().filter(|v| v.is_object() || v.is_boolean()));
        }
        for key in [
            "additionalProperties",
            "items",
            "contains",
            "not",
            "if",
            "then",
            "else",
            "propertyNames",
            "unevaluatedItems",
            "unevaluatedProperties",
            "contentSchema",
        ] {
            if let Some(sub) = map.get(key) {
                stack.push(sub);
            }
        }
        for key in ["allOf", "anyOf", "oneOf", "prefixItems"] {
            if let Some(list) = map.get(key).and_then(Value::as_array) {
                stack.extend(list.iter());
            }
        }
    }
    Ok(())
}

fn record_pattern_check(
    index: usize,
    pattern: &str,
    declined: &mut Option<String>,
) -> Result<(), RenderError> {
    match validate_pattern(index, pattern) {
        Ok(()) => Ok(()),
        Err(RenderError::Declined(reason)) => {
            if declined.is_none() {
                *declined = Some(reason);
            }
            Ok(())
        }
        Err(error) => Err(error),
    }
}

fn invalid(index: usize, pattern: &str) -> RenderError {
    RenderError::Failed(format!(
        "Tool {index} function has invalid 'parameters' schema: '{pattern}' is not a 'regex'"
    ))
}

fn decline(index: usize) -> RenderError {
    RenderError::Declined(format!(
        "Tool {index} tool schema regex requires Python validation"
    ))
}

/// Validate a Python `(?P<name>...)` / `(?P=name)` group identifier.
/// Returns `Ok(true)` if non-ASCII (needs Python `str.isidentifier()`),
/// `Ok(false)` if valid ASCII identifier, `Err(())` if definitely invalid.
fn check_python_group_name(name: &str) -> Result<bool, ()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(());
    };
    if name.is_ascii() {
        if !(first.is_ascii_alphabetic() || first == '_') {
            return Err(());
        }
        if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(());
        }
        return Ok(false);
    }
    if first.is_ascii() && !(first.is_ascii_alphabetic() || first == '_') {
        return Err(());
    }
    if chars.any(|c| c.is_ascii() && !(c.is_ascii_alphanumeric() || c == '_')) {
        return Err(());
    }
    Ok(true)
}

fn has_duplicate_byte(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes
        .iter()
        .enumerate()
        .any(|(i, b)| bytes[i + 1..].contains(b))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevAtom {
    None,
    Assertion,
    Repeatable,
    Quantifier,
    ModifiedQuantifier,
}

/// Single-pass O(N) check separating definite Python `re` rejections,
/// Python-only extensions (declined), and portable patterns validated by `regex`.
fn validate_pattern(index: usize, pattern: &str) -> Result<(), RenderError> {
    static FLAGS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\(\?([aiLmstux]*)(?:-([imsx]+))?([:)])").expect("valid flags regex")
    });
    static REPEAT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\{([0-9]+)(?:,([0-9]*))?\}").expect("valid repeat regex"));
    static REPEAT_OPEN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\{,([0-9]*)\}").expect("valid open repeat regex"));

    let mut rest = pattern;
    let mut groups: Vec<bool> = Vec::new();
    let mut group_names: HashSet<&str> = HashSet::new();
    let mut verbose = false;
    let mut at_start = true;
    let mut in_class = false;
    let mut global_charset: Option<char> = None;
    let mut needs_python = false;
    let mut prev = PrevAtom::None;

    while let Some(ch) = rest.chars().next() {
        if !in_class && verbose && ch == '#' {
            // Python `re` lexes `\` + next char as a single token even inside
            // verbose `#` comments, so `\\\n` continues the comment and a
            // trailing unescaped `\` at EOF is a bad-escape syntax error.
            let mut chars = rest[1..].chars();
            while let Some(c) = chars.next() {
                if c == '\n' {
                    break;
                }
                if c == '\\' && chars.next().is_none() {
                    return Err(invalid(index, pattern));
                }
            }
            if prev == PrevAtom::Quantifier {
                prev = PrevAtom::ModifiedQuantifier;
            }
            rest = chars.as_str();
            continue;
        }
        if !in_class && ch == '(' {
            if rest.starts_with("(?") {
                if rest.starts_with("(?#") {
                    // Python `re` inline comment: `\` escapes the next character.
                    let mut chars = rest[3..].chars();
                    let mut closed = false;
                    while let Some(c) = chars.next() {
                        if c == ')' {
                            closed = true;
                            break;
                        }
                        if c == '\\' && chars.next().is_none() {
                            return Err(invalid(index, pattern));
                        }
                    }
                    if !closed {
                        return Err(invalid(index, pattern));
                    }
                    needs_python = true;
                    if prev == PrevAtom::Quantifier {
                        prev = PrevAtom::ModifiedQuantifier;
                    }
                    rest = chars.as_str();
                    continue;
                }
                if let Some(flags) = FLAGS.captures(rest) {
                    let set = &flags[1];
                    let unset = flags.get(2).map_or("", |s| s.as_str());
                    let scoped = &flags[3] == ":";
                    if set.contains('L')
                        || (scoped && set.contains('t'))
                        || (set.contains('a') && set.contains('u'))
                        || unset.chars().any(|flag| set.contains(flag))
                        || (!scoped && (!at_start || set.is_empty() || !unset.is_empty()))
                    {
                        return Err(invalid(index, pattern));
                    }
                    // Python `re.VERBOSE` (`x`), `re.ASCII` (`a`), legacy `re.TEMPLATE`
                    // (`t`), and duplicate inline flags like `(?ii)` differ from Rust `regex`.
                    if set.contains('a')
                        || set.contains('t')
                        || set.contains('x')
                        || has_duplicate_byte(set)
                        || has_duplicate_byte(unset)
                    {
                        needs_python = true;
                    }
                    if scoped {
                        groups.push(verbose);
                        if groups.len() > MAX_PORTABLE_GROUP_DEPTH {
                            needs_python = true;
                        }
                        at_start = false;
                        prev = PrevAtom::None;
                    } else if let Some(charset) = set.chars().find(|c| matches!(c, 'a' | 'u'))
                        && global_charset
                            .replace(charset)
                            .is_some_and(|prev| prev != charset)
                    {
                        return Err(invalid(index, pattern));
                    }
                    verbose = (verbose || set.contains('x')) && !unset.contains('x');
                    rest = &rest[flags[0].len()..];
                    continue;
                }
                if let Some(tail) = rest.strip_prefix("(?P<") {
                    let Some((name, after)) = tail.split_once('>') else {
                        return Err(invalid(index, pattern));
                    };
                    let non_ascii =
                        check_python_group_name(name).map_err(|()| invalid(index, pattern))?;
                    if !group_names.insert(name) {
                        return Err(invalid(index, pattern));
                    }
                    if non_ascii {
                        needs_python = true;
                    }
                    groups.push(verbose);
                    if groups.len() > MAX_PORTABLE_GROUP_DEPTH {
                        needs_python = true;
                    }
                    at_start = false;
                    prev = PrevAtom::None;
                    rest = after;
                    continue;
                }
                if let Some(tail) = rest.strip_prefix("(?P=") {
                    let Some((name, after)) = tail.split_once(')') else {
                        return Err(invalid(index, pattern));
                    };
                    check_python_group_name(name).map_err(|()| invalid(index, pattern))?;
                    needs_python = true;
                    at_start = false;
                    prev = PrevAtom::Repeatable;
                    rest = after;
                    continue;
                }
                if let Some(tail) = rest.strip_prefix("(?(") {
                    // Python conditional group `(?(id/name)yes|no)` has two `)`:
                    // the first closes the condition id/name, the second closes the group.
                    let Some((cond, after)) = tail.split_once(')') else {
                        return Err(invalid(index, pattern));
                    };
                    if cond.bytes().all(|b| b.is_ascii_digit()) {
                        if !cond.bytes().any(|b| b != b'0') {
                            return Err(invalid(index, pattern));
                        }
                    } else {
                        check_python_group_name(cond).map_err(|()| invalid(index, pattern))?;
                    }
                    needs_python = true;
                    groups.push(verbose);
                    if groups.len() > MAX_PORTABLE_GROUP_DEPTH {
                        needs_python = true;
                    }
                    at_start = false;
                    prev = PrevAtom::None;
                    rest = after;
                    continue;
                }
                if let Some(prefix_len) =
                    [("(?<=", 4), ("(?<!", 4), ("(?=", 3), ("(?!", 3), ("(?>", 3)]
                        .into_iter()
                        .find_map(|(prefix, len)| rest.starts_with(prefix).then_some(len))
                {
                    needs_python = true;
                    groups.push(verbose);
                    if groups.len() > MAX_PORTABLE_GROUP_DEPTH {
                        needs_python = true;
                    }
                    at_start = false;
                    prev = PrevAtom::None;
                    rest = &rest[prefix_len..];
                    continue;
                }
                // Any remaining `(?...` (including Rust's `(?<name>...)`, `(?U)`, `(?R)`)
                // is rejected by Python `re`.
                return Err(invalid(index, pattern));
            }
            groups.push(verbose);
            if groups.len() > MAX_PORTABLE_GROUP_DEPTH {
                needs_python = true;
            }
            at_start = false;
            prev = PrevAtom::None;
            rest = &rest[1..];
            continue;
        }
        if !in_class && ch == ')' {
            let Some(outer_verbose) = groups.pop() else {
                return Err(invalid(index, pattern));
            };
            verbose = outer_verbose;
            at_start = false;
            prev = PrevAtom::Repeatable;
            rest = &rest[1..];
            continue;
        }
        if !in_class && ch == '|' {
            at_start = false;
            prev = PrevAtom::None;
            rest = &rest[1..];
            continue;
        }
        if !in_class && matches!(ch, '^' | '$') {
            at_start = false;
            prev = PrevAtom::Assertion;
            rest = &rest[1..];
            continue;
        }
        if !in_class && ch == '{' {
            if let Some(bounds) = REPEAT.captures(rest) {
                if prev != PrevAtom::Repeatable {
                    return Err(invalid(index, pattern));
                }
                let lo = bounds[1]
                    .parse::<u64>()
                    .map_err(|_| invalid(index, pattern))?;
                // Python `re._constants.MAXREPEAT` is `0xffffffff` (`u32::MAX`),
                // raising `OverflowError` for any bound >= `MAXREPEAT` even on
                // zero-width groups like `(?:){4294967295}`.
                if lo >= u32::MAX as u64 {
                    return Err(invalid(index, pattern));
                }
                if let Some(hi) = bounds.get(2).map(|m| m.as_str()).filter(|s| !s.is_empty()) {
                    let hi = hi.parse::<u64>().map_err(|_| invalid(index, pattern))?;
                    if hi >= u32::MAX as u64 || lo > hi {
                        return Err(invalid(index, pattern));
                    }
                }
                at_start = false;
                prev = PrevAtom::Quantifier;
                rest = &rest[bounds[0].len()..];
                continue;
            }
            if let Some(bounds) = REPEAT_OPEN.captures(rest) {
                if prev != PrevAtom::Repeatable {
                    return Err(invalid(index, pattern));
                }
                let hi = &bounds[1];
                if !hi.is_empty() {
                    let hi = hi.parse::<u64>().map_err(|_| invalid(index, pattern))?;
                    if hi >= u32::MAX as u64 {
                        return Err(invalid(index, pattern));
                    }
                }
                // Python `re` accepts `{,}` and `{,m}`; Rust `regex` rejects them.
                needs_python = true;
                at_start = false;
                prev = PrevAtom::Quantifier;
                rest = &rest[bounds[0].len()..];
                continue;
            }
            // Python `re` treats non-quantifier `{` as a literal character, while
            // Rust `regex` rejects bare `{`; defer to Python.
            needs_python = true;
            at_start = false;
            prev = PrevAtom::Repeatable;
            rest = &rest[1..];
            continue;
        }
        if !in_class && matches!(ch, '*' | '+' | '?') {
            match (prev, ch) {
                (PrevAtom::Repeatable, _) => prev = PrevAtom::Quantifier,
                (PrevAtom::Quantifier, '?') => prev = PrevAtom::ModifiedQuantifier,
                (PrevAtom::Quantifier, '+') => {
                    // Python 3.11+ possessive quantifiers `*+`, `++`, `?+`, `{n,m}+`.
                    needs_python = true;
                    prev = PrevAtom::ModifiedQuantifier;
                }
                _ => return Err(invalid(index, pattern)),
            }
            at_start = false;
            rest = &rest[1..];
            continue;
        }
        if !in_class && ch == '[' {
            in_class = true;
            rest = &rest[1..];
            if let Some(tail) = rest.strip_prefix('^') {
                rest = tail;
            }
            if let Some(tail) = rest.strip_prefix(']') {
                // In Python `re`, a leading `]` followed by `-<char>` begins a range
                // (e.g. `[]-!]` is a bad range), whereas Rust `regex` treats `-` literally.
                if tail.starts_with('-') && !tail.starts_with("-]") {
                    needs_python = true;
                }
                rest = tail;
            }
            at_start = false;
            continue;
        }
        if in_class && ch == ']' {
            in_class = false;
            at_start = false;
            prev = PrevAtom::Repeatable;
            rest = &rest[1..];
            continue;
        }
        if in_class
            && (ch == '['
                || rest.starts_with("--")
                || rest.starts_with("&&")
                || rest.starts_with("~~"))
        {
            // Rust `regex` parses `[` (nested/POSIX class) and `--`/`&&`/`~~` set ops
            // differently from Python `re`; defer to Python.
            needs_python = true;
            rest = &rest[1..];
            continue;
        }
        if ch == '\\' {
            let mut chars = rest[1..].chars();
            let Some(escape) = chars.next() else {
                return Err(invalid(index, pattern));
            };
            rest = chars.as_str();
            at_start = false;
            if !escape.is_ascii()
                || (!escape.is_ascii_alphanumeric() && !escape.is_ascii_punctuation())
            {
                // Python `re` treats escaped non-ASCII, space, and control chars
                // as literals; Rust `regex` rejects them.
                needs_python = true;
                if !in_class {
                    prev = PrevAtom::Repeatable;
                }
                continue;
            }
            if matches!(escape, '<' | '>') {
                // Rust `regex` treats `\<`/`\>` as word-boundary assertions
                // (rejecting them inside `[...]` and when quantified), while
                // Python `re` treats them as literal `<`/`>`.
                needs_python = true;
                if !in_class {
                    prev = PrevAtom::Repeatable;
                }
                continue;
            }
            if escape == 'N' {
                let Some((name, after)) = rest.strip_prefix('{').and_then(|s| s.split_once('}'))
                else {
                    return Err(invalid(index, pattern));
                };
                if name.is_empty() {
                    return Err(invalid(index, pattern));
                }
                needs_python = true;
                if !in_class {
                    prev = PrevAtom::Repeatable;
                }
                rest = after;
                continue;
            }
            if escape == 'v' || (!in_class && escape == 'Z') || (in_class && escape == 'b') {
                needs_python = true;
                if !in_class {
                    prev = if escape == 'Z' {
                        PrevAtom::Assertion
                    } else {
                        PrevAtom::Repeatable
                    };
                }
                continue;
            }
            if ('0'..='7').contains(&escape) {
                // Python `re` supports octal escapes `\0`..`\377` (both inside and outside
                // character classes) and backreferences `\1`..`\99` outside classes.
                needs_python = true;
                let max_extra = if in_class || escape == '0' { 2 } else { 1 };
                let mut taken = 0;
                while taken < max_extra
                    && rest.as_bytes().first().is_some_and(|b| {
                        if in_class || escape == '0' {
                            (b'0'..=b'7').contains(b)
                        } else {
                            b.is_ascii_digit()
                        }
                    })
                {
                    rest = &rest[1..];
                    taken += 1;
                }
                if !in_class {
                    prev = PrevAtom::Repeatable;
                }
                continue;
            }
            if matches!(escape, '8' | '9') {
                if in_class {
                    return Err(invalid(index, pattern));
                }
                needs_python = true;
                if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    rest = &rest[1..];
                }
                prev = PrevAtom::Repeatable;
                continue;
            }
            if escape.is_ascii_alphabetic()
                && !("abdfswnrtDSWuUx".contains(escape) || (!in_class && "AB".contains(escape)))
            {
                return Err(invalid(index, pattern));
            }
            let hex = match escape {
                'x' => 2,
                'u' => 4,
                'U' => 8,
                _ => 0,
            };
            if hex > 0 {
                let Some(digits) = rest.get(..hex) else {
                    return Err(invalid(index, pattern));
                };
                if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(invalid(index, pattern));
                }
                if hex >= 4
                    && let Ok(code) = u32::from_str_radix(digits, 16)
                {
                    if code > 0x10_FFFF {
                        return Err(invalid(index, pattern));
                    }
                    if (0xD800..=0xDFFF).contains(&code) {
                        needs_python = true;
                    }
                }
                rest = &rest[hex..];
            }
            if !in_class {
                prev = if matches!(escape, 'b' | 'B' | 'A') {
                    PrevAtom::Assertion
                } else {
                    PrevAtom::Repeatable
                };
            }
            continue;
        }
        if !in_class {
            if verbose && matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') {
                if prev == PrevAtom::Quantifier {
                    prev = PrevAtom::ModifiedQuantifier;
                }
            } else {
                at_start = false;
                prev = PrevAtom::Repeatable;
            }
        }
        rest = &rest[ch.len_utf8()..];
    }

    if in_class || !groups.is_empty() {
        return Err(invalid(index, pattern));
    }
    if needs_python {
        return Err(decline(index));
    }
    match RegexBuilder::new(pattern)
        .size_limit(REGEX_SIZE_LIMIT)
        .build()
    {
        Ok(_) => Ok(()),
        // Python `re` has no DFA size cap (`a{100000}`) or `regex-syntax` AST
        // nesting limit (250 across groups + repetitions + alternations + concats).
        Err(regex::Error::CompiledTooBig(_)) => Err(decline(index)),
        Err(regex::Error::Syntax(ref message))
            if message.contains("exceed the maximum number of nested parentheses/brackets") =>
        {
            Err(decline(index))
        }
        Err(_) => Err(invalid(index, pattern)),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::check_schema_regexes;
    use crate::render::RenderError;

    #[test]
    fn portable_regexes_pass_directly() {
        let schema = json!({
            "type": "object",
            "properties": {
                "slug": {"type": "string", "pattern": "^[a-z0-9_-]{1,32}$"},
                "named": {"type": "string", "pattern": "(?i)(?P<word>[a-z]+)"},
                "hex2": {"type": "string", "pattern": r"\x41"},
                "hex4": {"type": "string", "pattern": r"\u0041"},
                "hex8": {"type": "string", "pattern": r"\U00000041"},
            },
            "patternProperties": {
                "^x-[a-z]+$": {"type": "string"}
            }
        });
        assert!(check_schema_regexes(0, &schema).is_ok());
    }

    #[test]
    fn python_only_and_oversized_regexes_decline() {
        let deep_parens = format!("{}a{}", "(".repeat(260), ")".repeat(260));
        let deep_repeated_parens = format!("{}a{}", "(".repeat(130), ")+".repeat(130));
        let deep_alt_parens = format!("{}a{}", "(".repeat(90), "|b)+".repeat(90));
        for pattern in [
            "^(?=AB)AB",
            r"(?P<x>a)(?P=x)",
            r"a++",
            r"a{1,2}+",
            r"a{,3}",
            r"a{,3}+",
            r"a{,}",
            r"{+",
            r"\N{LATIN SMALL LETTER A}",
            r"a{10000000}",
            r"(a)(?(1)b|c)",
            r"(a)(?(1)b)",
            r"(?P<x>a)(?(x)b|c)",
            r"(?x)[ ]",
            r"(?x)[#]",
            r"(?x)a *",
            "(?x)( #c\n a )",
            "(?x)#foo\\\n)",
            "(?t)a",
            "(?it)a",
            r"(?ii)a",
            r"(?ii:a)",
            r"(?-ii:a)",
            r"\é",
            r"[\é]",
            r"\ ",
            r"[\ ]",
            "\\\t",
            "[\\\t]",
            r"\<+",
            r"\>+",
            r"[\<]",
            r"[\>]",
            r"[]-!]",
            r"[^]-!]",
            r"[a--]",
            r"[a&&]",
            r"[a~~]",
            r"[a[b]",
            r"[a-z&&[^c]]",
            r"[[:alpha:]]",
            r"\uD800",
            r"\uDFFF",
            r"\U0000D800",
            r"[\uD800]",
            r"(?a)a",
            r"(?a:a)",
            r"(?#comment\))",
            r"(?x)(?-x:a* ?)",
            r"(?#c)(?i)a",
            r"[\012]",
            r"(a)\1",
            r"\10",
            r"\8",
            &deep_parens,
            &deep_repeated_parens,
            &deep_alt_parens,
        ] {
            let schema = json!({"type": "string", "pattern": pattern});
            assert!(
                matches!(
                    check_schema_regexes(0, &schema),
                    Err(RenderError::Declined(ref msg))
                        if msg == "Tool 0 tool schema regex requires Python validation"
                ),
                "expected decline for {pattern}"
            );
        }
    }

    #[test]
    fn definite_invalid_and_rust_only_regexes_fail_before_declines() {
        for bad in [
            "[unclosed",
            "(?<name>a)",
            r"\p{L}",
            "(?-u:a)",
            "a{5,2}",
            "a**",
            "a+*",
            "a?*",
            "a*??",
            "a*+?",
            "a*?+",
            "a{1,2}{3,4}",
            "a{1,2}*",
            "a*{1,2}",
            "a{1,2}??",
            "^*",
            "$+",
            "^?",
            "${1,2}",
            r"\b+",
            r"\B*",
            r"\A+",
            "(?i)*",
            "{,}",
            "^{,3}",
            "a{,}*",
            "(a)(?(0)b|c)",
            "(?:){4294967295}",
            "(?:){0,4294967295}",
            "(?x)a* ?",
            "(?x)( ?: a )",
            "(?x)#foo\\",
            "(?x)#foo\\\\\n)",
            "(?t:a)",
            "(?-t:a)",
            r"\U00110000",
            r"\x4",
            r"\xZZ",
            r"\u004",
            r"\u{41}",
            r"\x{41}",
            r"\N{}",
            r"\N",
            r"\N{unclosed",
            "(?U)a",
            "(?R)a",
            "a(?i)",
            "((?i)a)",
            "(?-i)a",
            "(?L)a",
            "(?au)a",
            "(?a)(?u)a",
            "(?i-i:a)",
            "(?#unclosed",
            "(?#bad\\",
            "(?P<>a)",
            "(?P<1a>a)",
            "(?P<a-b>a)",
            "(?P<a>x)(?P<a>y)",
            "(?P<a)x",
            "(?P=1a)",
            "(?P=a",
            "(?P<1é>a)",
            "(?P<é-a>a)",
            "(?(0)a)",
            "(?(1a)a)",
        ] {
            let schema = json!({"type": "string", "pattern": bad});
            let expected = format!(
                "Tool 0 function has invalid 'parameters' schema: '{bad}' is not a 'regex'"
            );
            assert!(
                matches!(
                    check_schema_regexes(0, &schema),
                    Err(RenderError::Failed(ref msg)) if msg == &expected
                ),
                "expected failure for {bad}"
            );
        }
        // A later definite syntax error must not be shadowed by an earlier Python-only decline.
        let mixed = json!({
            "type": "object",
            "properties": {
                "a": {"type": "string", "pattern": "^(?=AB)AB"},
                "b": {"type": "string", "pattern": "[unclosed"}
            }
        });
        assert!(matches!(
            check_schema_regexes(0, &mixed),
            Err(RenderError::Failed(ref msg))
                if msg == "Tool 0 function has invalid 'parameters' schema: '[unclosed' is not a 'regex'"
        ));
    }

    #[test]
    fn ignores_non_schema_positions_and_extension_metadata() {
        let schema = json!({
            "type": "object",
            "x-meta": {"pattern": "[not-a-schema-keyword"},
            "additionalItems": {"type": "string", "pattern": "[not-a-draft-2020-12-keyword"},
            "default": {"pattern": "[literal-default"},
            "properties": {
                "pattern": {"type": "string"}
            }
        });
        assert!(check_schema_regexes(0, &schema).is_ok());
    }

    #[test]
    fn walk_schema_checks_invalid_pattern_properties_and_all_draft_2020_12_applicators() {
        let bad_prop_key = json!({
            "type": "object",
            "patternProperties": {"[bad": {"type": "string"}}
        });
        assert!(matches!(
            check_schema_regexes(0, &bad_prop_key),
            Err(RenderError::Failed(ref msg))
                if msg == "Tool 0 function has invalid 'parameters' schema: '[bad' is not a 'regex'"
        ));

        let bad_leaf = json!({"type": "string", "pattern": "[bad"});
        for schema in [
            json!({"anyOf": [bad_leaf]}),
            json!({"oneOf": [bad_leaf]}),
            json!({"allOf": [bad_leaf]}),
            json!({"prefixItems": [bad_leaf]}),
            json!({"items": bad_leaf}),
            json!({"additionalProperties": bad_leaf}),
            json!({"not": bad_leaf}),
            json!({"if": bad_leaf}),
            json!({"then": bad_leaf}),
            json!({"else": bad_leaf}),
            json!({"contains": bad_leaf}),
            json!({"propertyNames": bad_leaf}),
            json!({"unevaluatedItems": bad_leaf}),
            json!({"unevaluatedProperties": bad_leaf}),
            json!({"contentSchema": bad_leaf}),
            json!({"$defs": {"d": bad_leaf}}),
            json!({"definitions": {"d": bad_leaf}}),
            json!({"dependentSchemas": {"k": bad_leaf}}),
            json!({"dependencies": {"k": bad_leaf}}),
        ] {
            assert!(
                matches!(
                    check_schema_regexes(0, &schema),
                    Err(RenderError::Failed(ref msg))
                        if msg == "Tool 0 function has invalid 'parameters' schema: '[bad' is not a 'regex'"
                ),
                "expected invalid regex rejection for {schema}"
            );
        }

        // String-array `dependencies` is a property-list constraint, not a subschema.
        let string_deps = json!({"type": "object", "dependencies": {"k": ["[not-a-regex"]}});
        assert!(check_schema_regexes(0, &string_deps).is_ok());
    }

    #[test]
    fn ascii_single_escape_sweep_is_sound_against_python_312_re() {
        // Exact CPython 3.12 `re.compile` rejection sets over all 128 ASCII bytes.
        const OUTSIDE_ERR: &str = "123456789CEFGHIJKLMNOPQRTUVXYceghijklmopquxyz";
        const OUTSIDE_PLUS_ERR: &str = "123456789ABCEFGHIJKLMNOPQRTUVXYZbceghijklmopquxyz";
        const INSIDE_ERR: &str = "89ABCEFGHIJKLMNOPQRTUVXYZceghijklmopquxyz";
        const DECLINED_MSG: &str = "Tool 0 tool schema regex requires Python validation";

        for byte in 0u8..=127 {
            let ch = byte as char;
            for (pattern, python_rejects) in [
                (format!("\\{ch}"), OUTSIDE_ERR.contains(ch)),
                (format!("\\{ch}+"), OUTSIDE_PLUS_ERR.contains(ch)),
                (format!("[\\{ch}]"), INSIDE_ERR.contains(ch)),
            ] {
                let schema = json!({"type": "string", "pattern": pattern});
                let expected_failed = format!(
                    "Tool 0 function has invalid 'parameters' schema: '{pattern}' is not a 'regex'"
                );
                let result = check_schema_regexes(0, &schema);
                if python_rejects {
                    match result {
                        Err(RenderError::Failed(ref msg)) => assert_eq!(msg, &expected_failed),
                        Err(RenderError::Declined(ref msg)) => assert_eq!(msg, DECLINED_MSG),
                        Ok(()) => {
                            panic!("false accept for Python-invalid escape pattern {pattern:?}")
                        }
                    }
                } else {
                    match result {
                        Ok(()) => {}
                        Err(RenderError::Declined(ref msg)) => assert_eq!(msg, DECLINED_MSG),
                        Err(RenderError::Failed(msg)) => {
                            panic!(
                                "false reject for Python-valid escape pattern {pattern:?}: {msg}"
                            )
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn truncations_and_multibyte_utf8_boundaries_never_panic_or_false_reject() {
        const DECLINED_MSG: &str = "Tool 0 tool schema regex requires Python validation";
        let prefixes = [
            "(?P<name>a)",
            "(?P<é>a)",
            "(?P=name)",
            "(?#comment\\))",
            "(?(1)a|b)",
            "(?<=a)b",
            "(?i:a)",
            "\\N{LATIN SMALL LETTER A}",
            "\\u0041",
            "\\U00000041",
            "\\x41",
            "[a-z\\ ]",
            "[^]-!]",
            "a{1,2}+",
            "a{,3}",
            "(?x)a # comment\n b",
            "é[α-ω€]\\é(?P<λ>😀)+",
        ];
        for full in prefixes {
            for (end, _) in full.char_indices().skip(1) {
                let prefix = &full[..end];
                let schema = json!({"type": "string", "pattern": prefix});
                // Every UTF-8 prefix truncation must terminate cleanly without panic.
                let _ = check_schema_regexes(0, &schema);
            }
            // The complete valid pattern itself must pass or decline, never false-reject.
            let full_schema = json!({"type": "string", "pattern": full});
            match check_schema_regexes(0, &full_schema) {
                Ok(()) => {}
                Err(RenderError::Declined(ref msg)) => assert_eq!(msg, DECLINED_MSG),
                Err(RenderError::Failed(msg)) => {
                    panic!("false reject for full valid pattern {full:?}: {msg}")
                }
            }
        }
        // Valid 2-, 3-, and 4-byte UTF-8 literals and escapes must either pass or decline, never fail.
        for valid_utf8 in ["^[α-ω]+$", "^€+$", "^😀+$", "\\é+", "[\\€]", "(?P<λ>a)"] {
            let schema = json!({"type": "string", "pattern": valid_utf8});
            match check_schema_regexes(0, &schema) {
                Ok(()) => {}
                Err(RenderError::Declined(ref msg)) => assert_eq!(msg, DECLINED_MSG),
                Err(RenderError::Failed(msg)) => {
                    panic!("false reject for valid UTF-8 pattern {valid_utf8:?}: {msg}")
                }
            }
        }
    }
}
