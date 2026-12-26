//! Env-var parsing with the semantics of Python `sglang.srt.environ.EnvField`:
//! unset → default, invalid → warn + default (never an error). One shared
//! parser per type — call sites pass their variable name + default instead of
//! each hand-rolling a reader.

/// Python `EnvBool.parse`: true = `true/1/yes/y/on`, false = `false/0/no/n/off`
/// (case-insensitive); anything else is invalid.
pub fn env_bool(name: &str, default: bool) -> bool {
    read(name, default, |raw| match raw.to_lowercase().as_str() {
        "true" | "1" | "yes" | "y" | "on" => Some(true),
        "false" | "0" | "no" | "n" | "off" => Some(false),
        _ => None,
    })
}

/// Python `utils.get_bool_env_var`, the older reader some knobs still use:
/// only `true`/`1` (case-insensitive) are true, and any other set value —
/// `yes` included — is false rather than the default.
pub fn get_bool_env_var(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |raw| {
        matches!(raw.to_lowercase().as_str(), "true" | "1")
    })
}

/// Signed integer parser. Accepts the `i64::from_str` grammar, including
/// negative values, while invalid or out-of-range values warn and use the
/// default.
pub fn env_i64(name: &str, default: i64) -> i64 {
    read(name, default, |raw| raw.parse().ok())
}

/// Python `EnvFloat.parse`: `float(raw)`, surrounding whitespace allowed.
pub fn env_f64(name: &str, default: f64) -> f64 {
    read(name, default, parse_f64)
}

pub(crate) fn parse_f64(raw: &str) -> Option<f64> {
    raw.trim().parse().ok()
}

/// Shared read-or-default: unset → default; a set-but-unparsable value warns
/// and falls back to the default (mirrors `EnvField.get`'s `warnings.warn`).
fn read<T: Copy + std::fmt::Debug>(name: &str, default: T, parse: impl Fn(&str) -> Option<T>) -> T {
    let Ok(raw) = std::env::var(name) else {
        return default;
    };
    match parse(&raw) {
        Some(v) => v,
        None => {
            tracing::warn!(name, value = %raw, ?default, "invalid env value; using default");
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The accepted literal sets are copied from Python `EnvBool.parse`
    /// (`true/1/yes/y/on` / `false/0/no/n/off`, case-insensitive; invalid →
    /// default) — parity pins, not this crate's invention.
    #[test]
    fn env_bool_matches_python_envbool_parse() {
        // Unique var name per case: tests in this binary run concurrently and
        // share the process environment.
        // A valid value must beat the opposite default; an invalid one keeps it.
        for (raw, want, default) in [
            ("true", true, false),
            ("1", true, false),
            ("YES", true, false),
            ("y", true, false),
            ("on", true, false),
            ("ON", true, false),
            ("false", false, true),
            ("0", false, true),
            ("No", false, true),
            ("n", false, true),
            ("off", false, true),
            ("OFF", false, true),
            ("maybe", true, true),
            ("2", true, true),
        ] {
            let name = format!("SGLANG_TEST_ENV_BOOL_{raw}");
            unsafe { std::env::set_var(&name, raw) };
            assert_eq!(env_bool(&name, default), want, "value {raw:?}");
        }
        assert!(env_bool("SGLANG_TEST_ENV_BOOL_UNSET", true));
        assert!(!env_bool("SGLANG_TEST_ENV_BOOL_UNSET", false));
    }

    /// `get_bool_env_var` copies Python's `get_bool_env_var`, not `EnvBool`:
    /// `yes` and unrecognized values read false, not the default.
    #[test]
    fn get_bool_env_var_matches_python() {
        for (raw, want) in [("TRUE", true), ("1", true), ("yes", false), ("off", false)] {
            let name = format!("SGLANG_TEST_GET_BOOL_ENV_VAR_{raw}");
            unsafe { std::env::set_var(&name, raw) };
            assert_eq!(get_bool_env_var(&name, true), want, "value {raw:?}");
        }
        assert!(get_bool_env_var("SGLANG_TEST_GET_BOOL_ENV_VAR_UNSET", true));
    }

    /// `env_i64`: strict `i64::from_str` grammar, including negative values;
    /// everything else falls back to the default.
    #[test]
    fn env_i64_parses_or_defaults() {
        for (i, (raw, want)) in [
            ("45", 45),
            ("+45", 45),
            ("-1", -1),
            ("-9223372036854775808", i64::MIN),
            ("9223372036854775807", i64::MAX),
            // Invalid → default.
            ("20s", 20),
            ("", 20),
            (" 45 ", 20),
            ("4_5", 20),
            ("9223372036854775808", 20),
            ("-9223372036854775809", 20),
            ("١٢", 20), // non-ASCII digits
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("SGLANG_TEST_ENV_I64_{i}");
            unsafe { std::env::set_var(&name, raw) };
            assert_eq!(env_i64(&name, 20), want, "value {raw:?}");
        }
        assert_eq!(env_i64("SGLANG_TEST_ENV_I64_UNSET", 20), 20);
    }
}
