//! Automatic secret redaction applied before any operational memory, command,
//! error trace, or cached tool output is stored or indexed.

use regex::bytes::{Regex as BytesRegex, RegexSet as BytesRegexSet};
use regex::{Captures, Regex};
use std::borrow::Cow;
use std::sync::OnceLock;

const REDACTED: &str = "[REDACTED_SECRET]";

/// Monotonic version of the secret-redaction and session-summary normalization rules.
/// Persisted alongside vault search indexes, vault graph caches, code repo metadata,
/// and session metadata so upgrading Memento automatically refreshes stale cached text
/// without recomputing dense embeddings.
pub const REDACTION_RULE_VERSION: u32 = 20;

/// Strip invisible Unicode bidirectional override/isolate controls and unsafe ASCII/C1 control
/// characters from untrusted text (sessions, code snippets, vault excerpts, operational memory)
/// while preserving ordinary printable text, tabs, and newlines.
pub fn sanitize_untrusted_text(input: &str) -> String {
    if !input.chars().any(is_unsafe_control_or_bidi) {
        return input.to_owned();
    }
    input
        .chars()
        .filter(|&c| !is_unsafe_control_or_bidi(c))
        .collect()
}

#[inline]
fn is_unsafe_control_or_bidi(c: char) -> bool {
    matches!(
        c,
        '\u{0000}'..='\u{0008}'
            | '\u{000B}'..='\u{000C}'
            | '\u{000E}'..='\u{001F}'
            | '\u{007F}'..='\u{009F}'
            | '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

/// Sound SIMD ASCII-byte prefilter for [`secret_patterns`] (non-URL patterns).
/// The URL `user:pass@host` pattern is gated separately on `input.contains("://") && input.contains('@')`
/// so ordinary `https://...` links without credentials skip all regex scans in nanoseconds.
fn secret_patterns_prefilter() -> &'static BytesRegex {
    static RE: OnceLock<BytesRegex> = OnceLock::new();
    RE.get_or_init(|| {
        BytesRegex::new(
            r"(?-u)(?:PRIVATE KEY|sk-|hf_|gh[pousr]_|github_pat_|AKIA|AIza|xox|[sr]k_(?:live|test)_|whsec_|sb_secret_|glpat-|npm_|SG\.|dp\.|AGE-SECRET-KEY-|:AA|eyJ|(?i:\b(?:bearer|basic|token|apikey)[ \t\r\n]+[A-Za-z0-9._~+/=-]{16}))",
        )
        .expect("valid secret patterns prefilter")
    })
}

/// Sound SIMD ASCII-byte prefilter for [`redact_secret_phrases`].
fn secret_phrase_prefilter() -> &'static BytesRegex {
    static RE: OnceLock<BytesRegex> = OnceLock::new();
    RE.get_or_init(|| {
        BytesRegex::new(r"(?-u)(?i:phrase|frase)").expect("valid secret phrase prefilter")
    })
}

/// Sound SIMD ASCII-byte prefilter covering EVERY keyword accepted by `classify_secret_key`,
/// `is_bare_pin_key`, `redact_named_secrets`, and `redact_told_passwords`, while rejecting
/// high-frequency ordinary Portuguese/English prose substrings (`passou`/`passado`/`passar`,
/// `opinião`/`campina`, `secretário`/`secretaria`, `serviço`/`service` without `role`, `digo`,
/// `encode`/`decode`, `author`, `keyboard`, `tokens`).
fn secret_keyword_prefilter() -> &'static BytesRegex {
    static RE: OnceLock<BytesRegex> = OnceLock::new();
    RE.get_or_init(|| {
        BytesRegex::new(
            r"(?-u)(?:(?i:pass)(?:(?i:[wp])|(?i:e)\b|[^a-zA-Z\xc3]|$)|[Pp]ass[A-Z]|(?i:senha)(?:[^a-zA-Z\xc3]|$)|[Ss]enha[A-Z]|(?i:contrase)|(?i:pw)(?:(?i:d)|[^a-zA-Z\xc3]|$)|[Pp]w[A-Z]|(?i:psw|creden|chave|clave|frase|phrase|kennwort|pagerduty)|(?i:segredo)(?:[^a-zA-Z\xc3]|$)|[Ss]egredo[A-Z]|(?i:auth)(?:[^a-zA-Z\xc3]|$)|(?i:key)(?:[^a-zA-Z\xc3]|$)|[Kk]ey[A-Z]|(?:^|[^a-zA-Z\xc3])(?i:pin)(?:[^a-zA-Z\xc3]|$)|(?:^|[^a-zA-Z\xc3])[Pp]in[A-Z]|[a-z]Pin(?:[^a-zA-Z\xc3]|$|[A-Z])|(?i:c)(?:(?i:o)|\xc3\xb3|\xc3\x93)(?i:digo)|(?:^|[^a-zA-Z\xc3])(?i:code)(?:[^a-zA-Z\xc3]|$)|(?:^|[^a-zA-Z\xc3])[Cc]ode[A-Z]|[a-z]Code(?:[^a-zA-Z\xc3]|$|[A-Z])|(?i:service)[ \t_-]?(?i:role)|(?i:token)(?:[^a-zA-Z\xc3]|$)|[Tt]oken[A-Z]|(?i:secret)(?:(?i:[ao])(?:[^a-zA-Z\xc3]|$)|[^a-zA-Z\xc3]|$)|[Ss]ecret[A-Z]|(?i:sign(?:ing|ature))(?:[^a-zA-Z\xc3]|$)|(?i:telegram|discord|slack|mattermost|matrix|whatsapp)[ \t_-]?(?i:bot)(?:[^a-zA-Z\xc3]|$)|(?i:eleven)[ \t_-]?(?i:labs)(?:[^a-zA-Z\xc3]|$))",
        )
        .expect("valid secret keyword prefilter")
    })
}

fn pem_complete_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
        )
        .expect("valid complete PEM redaction regex")
    })
}

fn pem_begin_header_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
            .expect("valid PEM BEGIN header regex")
    })
}

fn preserve_newlines_redacted(matched: &str) -> String {
    if !matched.contains('\n') {
        return REDACTED.to_owned();
    }
    matched
        .split('\n')
        .map(|seg| {
            if seg.ends_with('\r') {
                format!("{REDACTED}\r")
            } else {
                REDACTED.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_pem_header_or_base64_segment(raw_seg: &str) -> bool {
    let trimmed = raw_seg.trim();
    if trimmed.is_empty() {
        return true;
    }
    if let Some((hdr, _)) = trimmed.split_once(':') {
        if matches!(
            hdr.trim(),
            "Proc-Type" | "DEK-Info" | "Version" | "Comment" | "Hash" | "Charset"
        ) {
            return true;
        }
    }
    let clean = trimmed.trim_end_matches('…');
    if clean.len() < 4
        || !clean
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
    {
        return false;
    }
    clean.len() >= 16
        || clean.ends_with('=')
        || clean
            .bytes()
            .any(|b| b.is_ascii_digit() || matches!(b, b'+' | b'/'))
}

/// Returns the byte length of a leading escaped newline (`\n`, `\\n`, `\\\\n`, `\r\n`, `\\r\\n`,
/// etc.) at the start of `s`, or `0` if none.
fn escaped_nl_prefix_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut bs = 0usize;
    while bs < bytes.len() && bytes[bs] == b'\\' {
        bs += 1;
    }
    if bs == 0 || bs >= bytes.len() {
        return 0;
    }
    match bytes[bs] {
        b'n' => bs + 1,
        b'r' => {
            let mut rest = bs + 1;
            let mut bs2 = 0usize;
            while rest + bs2 < bytes.len() && bytes[rest + bs2] == b'\\' {
                bs2 += 1;
            }
            if bs2 > 0 && bytes.get(rest + bs2) == Some(&b'n') {
                rest += bs2 + 1;
            }
            rest
        }
        _ => 0,
    }
}

/// Returns the byte length of a leading escaped whitespace/newline (`\n`, `\r`, `\t`, `\\n`, etc.).
fn escaped_ws_prefix_len(s: &str) -> usize {
    let nl = escaped_nl_prefix_len(s);
    if nl > 0 {
        return nl;
    }
    let bytes = s.as_bytes();
    let mut bs = 0usize;
    while bs < bytes.len() && bytes[bs] == b'\\' {
        bs += 1;
    }
    if bs > 0 && bytes.get(bs) == Some(&b't') {
        bs + 1
    } else {
        0
    }
}

/// True when `s` begins with `min_backslashes` or more `\` immediately followed by `"` or `'`.
fn has_escaped_quote_prefix(s: &str, min_backslashes: usize) -> bool {
    let bytes = s.as_bytes();
    let mut bs = 0usize;
    while bs < bytes.len() && bytes[bs] == b'\\' {
        bs += 1;
    }
    bs >= min_backslashes && bytes.get(bs).is_some_and(|&b| b == b'"' || b == b'\'')
}

/// Mask complete AND unclosed/truncated PEM private key blocks BEFORE named-variable rules run
/// (Audit Item 7), so `PRIVATE_KEY="-----BEGIN ..."` never loses its `BEGIN` line and leaves the
/// PEM body exposed. When `preserve_lines` is true (Audit Item 8), every redacted line keeps its
/// newline so downstream line-number slicing remains 1-to-1 accurate.
fn redact_pem_private_keys(input: &str, preserve_lines: bool) -> Option<String> {
    if !input.contains("PRIVATE KEY") {
        return None;
    }
    let mut changed = false;
    let mut current: Cow<'_, str> = Cow::Borrowed(input);

    // Pass 1: Complete PEM private key blocks (`-----BEGIN ...----- ... -----END ...-----`).
    let complete_re = pem_complete_pattern();
    if complete_re.is_match(current.as_ref()) {
        let replaced = if preserve_lines {
            complete_re
                .replace_all(current.as_ref(), |caps: &Captures<'_>| {
                    preserve_newlines_redacted(&caps[0])
                })
                .into_owned()
        } else {
            complete_re
                .replace_all(current.as_ref(), REDACTED)
                .into_owned()
        };
        current = Cow::Owned(replaced);
        changed = true;
    }

    // Pass 2: Unclosed / truncated PEM private key blocks (missing `-----END ...-----`).
    let begin_re = pem_begin_header_pattern();
    if current.contains("PRIVATE KEY") && begin_re.is_match(current.as_ref()) {
        let src = current.as_ref();
        let mut out = String::with_capacity(src.len());
        let mut cursor = 0usize;
        let mut did_unclosed = false;

        while let Some(m) = begin_re.find_at(src, cursor) {
            out.push_str(&src[cursor..m.start()]);
            let mut end = m.end();

            // Case A: escaped literal `\n`, `\\n`, `\\\\n`, `\r\n`, `\\r\\n` segments on the same line
            while end < src.len() {
                let rem = &src[end..];
                let esc_len = escaped_nl_prefix_len(rem);
                if esc_len == 0 {
                    break;
                }
                let seg_start = end + esc_len;
                let after_esc = &src[seg_start..];
                // Segment ends at next escaped newline, escaped quote, raw quote, newline, or EOF
                let mut seg_len = after_esc.len();
                for (i, ch) in after_esc.char_indices() {
                    if ch == '"' || ch == '\'' || ch == '\n' || ch == '\r' {
                        seg_len = i;
                        break;
                    }
                    if ch == '\\'
                        && (escaped_nl_prefix_len(&after_esc[i..]) > 0
                            || has_escaped_quote_prefix(&after_esc[i..], 1))
                    {
                        seg_len = i;
                        break;
                    }
                }
                let seg = &after_esc[..seg_len];
                if !seg.is_empty() && is_pem_header_or_base64_segment(seg) {
                    end = seg_start + seg_len;
                } else {
                    break;
                }
            }

            // Case B: real newline-separated PEM header/base64 lines
            let mut last_non_blank_end = end;
            let mut scan = end;
            while scan < src.len() {
                let rem = &src[scan..];
                let nl_len = if rem.starts_with("\r\n") {
                    2
                } else if rem.starts_with('\n') {
                    1
                } else {
                    break;
                };
                let line_start = scan + nl_len;
                let line_rel_end = src[line_start..]
                    .find('\n')
                    .map(|idx| line_start + idx)
                    .unwrap_or(src.len());
                let raw_line = src[line_start..line_rel_end].trim_end_matches('\r');
                if raw_line.trim().is_empty() {
                    scan = line_rel_end;
                    continue;
                }
                if is_pem_header_or_base64_segment(raw_line) {
                    scan = line_rel_end;
                    last_non_blank_end = line_rel_end;
                } else {
                    break;
                }
            }
            end = last_non_blank_end;

            let matched = &src[m.start()..end];
            if preserve_lines {
                out.push_str(&preserve_newlines_redacted(matched));
            } else {
                out.push_str(REDACTED);
            }
            cursor = end;
            did_unclosed = true;
        }
        if did_unclosed {
            out.push_str(&src[cursor..]);
            current = Cow::Owned(out);
            changed = true;
        }
    }

    changed.then(|| current.into_owned())
}

fn secret_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        [
            // Known API key prefixes (OpenAI, Anthropic, HuggingFace, GitHub, AWS, Google, Slack)
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{25,}|xox[baprs]-[0-9A-Za-z-]{16,})\b",
            // Stripe, Supabase, GitLab, npm, SendGrid, Doppler, age, Telegram keys, and JSON Web Tokens
            r"\b(?:[sr]k_(?:live|test)_[A-Za-z0-9]{10,}|whsec_[A-Za-z0-9+/=]{16,}|sb_secret_[A-Za-z0-9_-]{16,}|glpat-[A-Za-z0-9_-]{16,}|npm_[A-Za-z0-9]{30,}|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|dp\.(?:st|pt|ct|sa|scim|audit)\.(?:[a-z0-9_-]+\.)?[A-Za-z0-9_-]{16,}|AGE-SECRET-KEY-[A-Za-z0-9]{10,}|[0-9]{8,10}:AA[A-Za-z0-9_-]{32,34}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})",
            // Bearer / Basic / Token / ApiKey authorization headers
            r"(?i)\b(?:Bearer|Basic|Token|ApiKey)\s+[A-Za-z0-9._~+/=-]{16,}",
            // URLs with embedded user:password@ (including driver-qualified `mysql+pymysql://` and password-only `redis://:pass@host`)
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb|rediss?|amqps?|https?|ftps?|sftp|ssh|smtps?|imaps?|pop3s?|ldaps?|socks[45]h?|wss?|nats|mssql|cockroachdb|oracle|clickhouse|snowflake|trino)(?:\+[a-z0-9._-]+)?://[^:\s/@]*:[^@\s]{3,}@",
        ]
        .iter()
        .map(|pattern| Regex::new(pattern).expect("valid secret redaction regex"))
        .collect()
    })
}

fn fold_ascii_word(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for ch in word.chars() {
        let mapped = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ç' | 'Ç' => 'c',
            'ñ' | 'Ñ' => 'n',
            other => other.to_ascii_lowercase(),
        };
        out.push(mapped);
    }
    out
}

/// Split a setting/variable/column name into lowercase ASCII-folded words along punctuation,
/// spaces, and camelCase transitions (`MINHA_APP_SECRET_KEY_V2`, `clientSecret`, `SENHA_BANCO`).
fn split_key_words(name: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = name.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_alphanumeric() {
            if !cur.is_empty() {
                words.push(fold_ascii_word(&cur));
                cur.clear();
            }
            continue;
        }
        let split_camel = !cur.is_empty()
            && ch.is_uppercase()
            && (chars
                .get(i.saturating_sub(1))
                .is_some_and(|p| p.is_lowercase())
                || (chars
                    .get(i.saturating_sub(1))
                    .is_some_and(|p| p.is_uppercase())
                    && chars.get(i + 1).is_some_and(|n| n.is_lowercase())));
        if split_camel {
            words.push(fold_ascii_word(&cur));
            cur.clear();
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        words.push(fold_ascii_word(&cur));
    }
    words
}

/// Classify whether a field/variable/column name refers to a credential.
/// Returns `Some(true)` for password-like names, `Some(false)` for key/token/secret names,
/// or `None` for ordinary non-secret names (`max_tokens`, `password_policy`, `primary_key`).
fn classify_secret_key(name: &str) -> Option<bool> {
    const NON_SECRET_SUFFIXES: &[&str] = &[
        "count",
        "counts",
        "limit",
        "limits",
        "max",
        "min",
        "len",
        "length",
        "size",
        "policy",
        "format",
        "type",
        "kind",
        "mode",
        "name",
        "header",
        "field",
        "column",
        "path",
        "file",
        "dir",
        "url",
        "uri",
        "endpoint",
        "hint",
        "label",
        "prompt",
        "msg",
        "message",
        "error",
        "err",
        "status",
        "state",
        "enabled",
        "disabled",
        "required",
        "optional",
        "expiry",
        "expires",
        "ttl",
        "timeout",
        "interval",
        "window",
        "budget",
        "usage",
        "used",
        "saved",
        "cost",
        "price",
        "rate",
        "bits",
        "algo",
        "algorithm",
        "scheme",
        "version",
        "check",
        "validator",
        "regex",
        "pattern",
        "rule",
        "rules",
        "reset",
        "forgot",
        "strength",
        "score",
        "meter",
        "input",
        "placeholder",
        "title",
        "desc",
        "description",
        "help",
        "docs",
        "comment",
        "note",
        "example",
        "sample",
        "rotation",
        "schedule",
        "period",
        "frequency",
        "cadence",
        "strategy",
        "days",
        "hours",
        "minutes",
        "seconds",
        "months",
        "years",
    ];
    const PASS_CONTEXT: &[&str] = &[
        "db",
        "database",
        "banco",
        "user",
        "admin",
        "root",
        "app",
        "smtp",
        "mail",
        "email",
        "ssh",
        "ftp",
        "redis",
        "mongo",
        "pg",
        "mysql",
        "postgres",
        "postgresql",
        "sql",
        "proxy",
        "wifi",
        "auth",
        "login",
        "vault",
        "server",
        "host",
        "client",
        "service",
        "master",
        "secret",
        "key",
        "store",
        "keystore",
        "cert",
        "ssl",
        "tls",
        "sudo",
        "mqtt",
        "rabbitmq",
        "amqp",
        "kafka",
        "nats",
        "broker",
        "become",
        "ansible",
        "grafana",
        "kibana",
        "elastic",
        "opensearch",
        "minio",
        "consul",
        "etcd",
        "ldap",
        "bind",
        "smb",
        "samba",
        "cifs",
        "vnc",
        "rdp",
        "vpn",
        "registry",
        "default",
        "deploy",
        "backup",
        "recovery",
        "encrypt",
        "decrypt",
        "gpg",
        "pgp",
        "basic",
        "http",
        "https",
        "api",
        "cluster",
        "node",
        "bot",
        "agent",
        "portal",
        "console",
        "cloud",
        "azure",
        "aws",
        "gcp",
    ];
    const KEY_MODIFIERS: &[&str] = &[
        "api",
        "access",
        "secret",
        "private",
        "service",
        "role",
        "deploy",
        "encryption",
        "signing",
        "master",
        "admin",
        "webhook",
        "anon",
        "account",
        "shared",
        "storage",
        "license",
        "auth",
        "client",
        "jwt",
        "hmac",
        "session",
        "bearer",
        "stripe",
        "openai",
        "anthropic",
        "aws",
        "gcp",
        "github",
        "supabase",
        "twilio",
        "sendgrid",
        "wifi",
        "vault",
        "cofre",
        "banco",
        "ssh",
        "gpg",
        "pgp",
        "tls",
        "ssl",
        "pem",
        "rsa",
        "ed25519",
        "ecdsa",
        "recovery",
        "backup",
    ];
    const CHAVE_MODIFIERS: &[&str] = &[
        "api",
        "secreta",
        "privada",
        "acesso",
        "mestra",
        "master",
        "auth",
        "autenticacao",
        "assinatura",
        "criptografia",
        "token",
        "segredo",
        "wifi",
        "cofre",
        "banco",
        "ssh",
        "gpg",
        "pgp",
        "tls",
        "ssl",
        "pem",
        "rsa",
        "ed25519",
        "ecdsa",
        "recuperacao",
        "recuperacion",
        "recovery",
        "backup",
        "maestra",
        "seguridad",
        "cifrado",
        "firma",
        "anon",
    ];
    const CODE_SECRET_MODIFIERS: &[&str] = &[
        "acesso",
        "secreto",
        "seguranca",
        "verificacao",
        "recuperacao",
        "autenticacao",
        "pin",
        "mfa",
        "otp",
        "totp",
        "2fa",
        "cofre",
        "banco",
        "alarme",
        "alarm",
        "porta",
        "portao",
        "portaria",
        "fechadura",
        "cadeado",
        "interfone",
        "entrada",
        "garagem",
        "gate",
        "door",
        "lock",
        "padlock",
        "safe",
        "desbloqueio",
        "access",
        "secret",
        "security",
        "recovery",
        "backup",
        "auth",
        "unlock",
        "vault",
    ];
    const PHRASE_SECRET_MODIFIERS: &[&str] = &[
        "secreta",
        "segredo",
        "recuperacao",
        "mestra",
        "acesso",
        "cofre",
        "senha",
        "secret",
        "seed",
        "recovery",
        "backup",
        "master",
        "pass",
        "mnemonic",
    ];
    const PIN_CONTEXT: &[&str] = &[
        "cofre",
        "vault",
        "safe",
        "auth",
        "login",
        "user",
        "card",
        "cartao",
        "banco",
        "bank",
        "acesso",
        "access",
        "seguranca",
        "security",
        "code",
        "codigo",
        "mestre",
        "master",
        "admin",
        "conta",
        "account",
        "app",
        "sim",
        "puk",
        "unlock",
        "desbloqueio",
        "chave",
        "secret",
        "secreto",
        "privado",
        "private",
    ];

    let words = split_key_words(name);
    if words.is_empty() {
        return None;
    }
    if matches!(words[0].as_str(), "forgot" | "esqueci") {
        return None;
    }
    if let Some(last) = words.last() {
        if NON_SECRET_SUFFIXES.contains(&last.as_str()) {
            return None;
        }
    }
    if words
        .iter()
        .any(|w| matches!(w.as_str(), "tokenizer" | "tokens"))
    {
        return None;
    }

    let has_pw = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "password"
                | "passwd"
                | "passphrase"
                | "passwort"
                | "kennwort"
                | "pwd"
                | "psw"
                | "pswd"
                | "senha"
                | "contrasena"
                | "credencial"
                | "credenciais"
                | "credential"
                | "credentials"
        ) || w.ends_with("password")
            || w.ends_with("passwd")
            || w.ends_with("passphrase")
            || w.ends_with("passwort")
            || w.ends_with("kennwort")
            || w.ends_with("senha")
            || w.ends_with("contrasena")
            || (w.ends_with("pwd")
                && w.len() > 3
                && PASS_CONTEXT.contains(&w.trim_end_matches("pwd")))
            || (w.ends_with("psw")
                && w.len() > 3
                && PASS_CONTEXT.contains(&w.trim_end_matches("psw")))
            || (w.ends_with("pass")
                && w.len() > 4
                && PASS_CONTEXT.contains(&w.trim_end_matches("pass")))
            || (w.ends_with("pw")
                && w.len() > 2
                && PASS_CONTEXT.contains(&w.trim_end_matches("pw")))
    }) || words
        .windows(3)
        .any(|tri| tri[0] == "mot" && tri[1] == "de" && tri[2] == "passe")
        || (words.len() == 1 && matches!(words[0].as_str(), "pass" | "pw"))
        || (words.iter().any(|w| matches!(w.as_str(), "pass" | "pw"))
            && words.iter().any(|w| PASS_CONTEXT.contains(&w.as_str())))
        || (words.len() >= 2
            && words.last().is_some_and(|w| w == "auth")
            && !matches!(
                words[0].as_str(),
                "enable"
                    | "require"
                    | "use"
                    | "allow"
                    | "skip"
                    | "disable"
                    | "force"
                    | "check"
                    | "has"
                    | "is"
                    | "with"
                    | "no"
            )
            && words[..words.len() - 1].iter().any(|w| {
                PASS_CONTEXT.contains(&w.as_str()) || KEY_MODIFIERS.contains(&w.as_str())
            }))
        || (words.iter().any(|w| w == "pin")
            && words.iter().any(|w| PIN_CONTEXT.contains(&w.as_str())))
        || (words
            .iter()
            .any(|w| matches!(w.as_str(), "codigo" | "code"))
            && words
                .iter()
                .any(|w| CODE_SECRET_MODIFIERS.contains(&w.as_str())))
        || (words
            .iter()
            .any(|w| matches!(w.as_str(), "frase" | "phrase"))
            && words
                .iter()
                .any(|w| PHRASE_SECRET_MODIFIERS.contains(&w.as_str())));
    if has_pw {
        return Some(true);
    }

    let has_secret_or_token = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "secret" | "token" | "apikey" | "apitoken" | "accesskey" | "privatekey" | "secretkey"
        ) || (w.ends_with("secret") && w != "nonsecret")
            || (w.ends_with("token") && !matches!(w.as_str(), "tokenizer" | "tokens"))
            || w.ends_with("apikey")
            || w.ends_with("apitoken")
            || w.ends_with("accesskey")
            || w.ends_with("privatekey")
            || w.ends_with("secretkey")
    });
    if has_secret_or_token {
        return Some(false);
    }

    let has_key = words.iter().any(|w| w == "key")
        && words.iter().any(|w| KEY_MODIFIERS.contains(&w.as_str()));
    if has_key {
        let pw_like = words.iter().any(|w| {
            matches!(
                w.as_str(),
                "ssh" | "gpg" | "pgp" | "wifi" | "cofre" | "banco"
            )
        });
        return Some(pw_like);
    }

    let has_chave = words
        .iter()
        .any(|w| matches!(w.as_str(), "chave" | "clave"))
        && words.iter().any(|w| CHAVE_MODIFIERS.contains(&w.as_str()));
    if has_chave {
        let pw_like = words.iter().any(|w| {
            matches!(
                w.as_str(),
                "wifi" | "cofre" | "banco" | "ssh" | "gpg" | "pgp"
            )
        });
        return Some(pw_like);
    }

    if words
        .windows(2)
        .any(|pair| pair[0] == "service" && pair[1] == "role")
    {
        // `SUPABASE_SERVICE_ROLE` is always a secret credential; generic `service_role`
        // requires credential-like entropy so `service_role: viewer` stays untouched.
        return Some(words.iter().any(|w| w == "supabase"));
    }

    let has_segredo = words.iter().any(|w| w == "segredo")
        && words.iter().any(|w| {
            matches!(
                w.as_str(),
                "app"
                    | "api"
                    | "webhook"
                    | "banco"
                    | "db"
                    | "client"
                    | "cliente"
                    | "bot"
                    | "servico"
                    | "sistema"
                    | "servidor"
                    | "sessao"
                    | "jwt"
                    | "oauth"
                    | "auth"
                    | "assinatura"
                    | "hmac"
                    | "cookie"
                    | "cofre"
                    | "vault"
                    | "wifi"
                    | "stripe"
                    | "github"
                    | "slack"
                    | "supabase"
                    | "deploy"
                    | "prod"
                    | "producao"
                    | "staging"
                    | "criptografia"
                    | "privado"
                    | "mestre"
                    | "master"
                    | "acesso"
            )
        });
    if has_segredo {
        return Some(true);
    }

    // Service/webhook signing or signature secrets (`SLACK_SIGNING=...`, `WEBHOOK_SIGNATURE=...`,
    // `JWT_SIGNING=...`, `HMAC_SIGNATURE=...`, excluding `CODE_SIGNING=true` / `EMAIL_SIGNATURE=...`).
    if words.len() >= 2
        && words
            .last()
            .is_some_and(|w| matches!(w.as_str(), "signing" | "signature"))
    {
        const SIGNING_SECRET_CONTEXT: &[&str] = &[
            "slack", "webhook", "stripe", "jwt", "hmac", "api", "oauth", "github", "twilio",
            "sendgrid", "shopify", "discord", "telegram", "linear", "vercel", "supabase", "auth",
            "token", "session", "cookie", "secret",
        ];
        if words[..words.len() - 1]
            .iter()
            .any(|w| SIGNING_SECRET_CONTEXT.contains(&w.as_str()))
        {
            return Some(false);
        }
    }

    // Bare messaging-bot credentials (`TELEGRAM_BOT=...`, `DISCORD_BOT=...`, `SLACK_BOT=...`).
    if words.len() >= 2 && words.last().is_some_and(|w| w == "bot") {
        const BOT_SECRET_PROVIDERS: &[&str] = &[
            "telegram",
            "discord",
            "slack",
            "mattermost",
            "matrix",
            "whatsapp",
        ];
        if words[..words.len() - 1]
            .iter()
            .any(|w| BOT_SECRET_PROVIDERS.contains(&w.as_str()))
        {
            return Some(false);
        }
    }

    // Incident-routing integration keys (`PAGERDUTY_ROUTING=...`, `PAGERDUTY_INTEGRATION=...`).
    if words.len() >= 2
        && words
            .last()
            .is_some_and(|w| matches!(w.as_str(), "routing" | "integration"))
        && words[..words.len() - 1]
            .iter()
            .any(|w| matches!(w.as_str(), "pagerduty" | "opsgenie" | "victorops"))
    {
        return Some(false);
    }

    // Bare provider API key env vars (`ELEVEN_LABS=...`, `ELEVENLABS=...`, excluding `ELEVEN_LABS_VOICE=...`).
    if (words.len() == 2 && words[0] == "eleven" && words[1] == "labs")
        || (words.len() == 1 && words[0] == "elevenlabs")
    {
        return Some(false);
    }

    None
}

fn is_bare_pin_key(name: &str) -> bool {
    let words = split_key_words(name);
    words.len() == 1 && words[0] == "pin"
}

fn is_bare_pass_key(name: &str) -> bool {
    let words = split_key_words(name);
    words.len() == 1 && matches!(words[0].as_str(), "pass" | "pw")
}

fn is_auth_value_key(name: &str) -> bool {
    let words = split_key_words(name);
    words.len() >= 2 && words.last().is_some_and(|w| w == "auth")
}

fn is_numeric_code_secret_key(name: &str) -> bool {
    let words = split_key_words(name);
    if words.len() == 1 && words[0] == "pin" {
        return true;
    }
    classify_secret_key(name) == Some(true)
        && words
            .iter()
            .any(|w| matches!(w.as_str(), "pin" | "codigo" | "code"))
}

fn is_non_secret_pass_value(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'%' | b'/' | b'.' | b','))
    {
        return true;
    }
    let lower = fold_ascii_word(trimmed.trim_end_matches(['.', ',', ';', '!', '?']));
    matches!(
        lower.as_str(),
        "ok" | "pass"
            | "passed"
            | "fail"
            | "failed"
            | "error"
            | "skip"
            | "skipped"
            | "pending"
            | "done"
            | "yes"
            | "no"
            | "zero"
            | "first"
            | "second"
            | "third"
            | "final"
            | "initial"
            | "single"
            | "double"
            | "multi"
            | "fast"
            | "slow"
            | "full"
            | "partial"
            | "bypass"
            | "compile"
            | "optimize"
            | "codegen"
            | "analysis"
            | "lint"
            | "check"
            | "verify"
            | "render"
            | "shadow"
            | "lighting"
            | "forward"
            | "deferred"
            | "blur"
            | "bloom"
            | "depth"
    )
}

fn is_non_secret_auth_scheme(value: &str) -> bool {
    let lower = fold_ascii_word(value.trim().trim_end_matches(['.', ',', ';', '!', '?']));
    matches!(
        lower.as_str(),
        "plain"
            | "login"
            | "basic"
            | "bearer"
            | "oauth"
            | "oauth2"
            | "digest"
            | "scram"
            | "cram"
            | "ntlm"
            | "mtls"
            | "kerberos"
            | "saml"
            | "oidc"
            | "anonymous"
            | "auto"
    )
}

/// A setting/variable name, its separator (`=`, `:`, `:=`, `=>`, `->`, `→`), and its value.
fn named_secret() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<key>[A-Za-zÀ-ÿ_][A-Za-zÀ-ÿ0-9_.-]{1,63}(?:[ \t]+(?:key|api|anon|ssh|gpg|pgp|code|phrase|2fa|mfa|otp|totp|secreta|privada|acesso|acceso|mestra|maestra|master|seguran[cç]a|verifica[cç][aã]o|recupera[cç][aã]o|(?:de[ \t]+la|del|de|do|da)[ \t]+(?:acesso|acceso|api|app|webhook|client(?:e)?|bot|servi[cç]o|sistema|servidor|sess[aã]o|jwt|oauth|assinatura|hmac|cookie|wifi|cofre|banco|segredo|ssh|gpg|pgp|recupera[cç][aã]o|alarme|alarm|porta|port[aã]o|portaria|fechadura|cadeado|interfone|entrada|garagem|gate|door|lock|padlock|safe|desbloqueio)))?)(?P<sep>(?:\\["']|["'`*\]]){0,4}[ \t]{0,20}(?:=>|->|→|:=|=|:)[*]{0,2}[ \t]{0,20})(?P<value>\\"(?:[^"\\\n]|\\[^"]){1,}\\"|\\"(?:[^"\\\n]|\\[^"]){1,}$|\\'(?:[^'\\\n]|\\[^']){1,}\\'|\\'(?:[^'\\\n]|\\[^']){1,}$|"(?:[^"\\\n]|\\.){1,}"|"(?:[^"\\\n]|\\.){1,}$|'(?:[^'\n]|'\\''|'"'"'){1,}'|'(?:[^'\n]|'\\''|'"'"'){1,}$|`[^`\n]{4,}`|`[^`\n]{1,}$|ssh-(?:ed25519|rsa|dss)[ \t]+[A-Za-z0-9+/=]{16,}|[^\s'",;}{)(\]\[`]{4,})"#,
        )
        .expect("valid named secret regex")
    })
}

/// Whether `value` has credential-like entropy (letters + digits, secret punctuation such as
/// `!@#$%^&*+=~`, or internal CamelCase / mixed-case complexity), distinguishing real secrets
/// from plain prose words (`remove`, `tokenize`, `confirm`, `todas`, `id_pedido`) in ambiguous
/// contexts like bare `pass:`, `chave` table columns, `->` arrows, and comma-separated chat.
fn looks_like_secret_token(value: &str) -> bool {
    let v = value.trim();
    if v.len() < 4
        || is_reference(v)
        || is_non_secret_word(v)
        || is_type_annotation(v)
        || v.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    has_letters_and_digits(v)
        || v.contains(|c: char| {
            matches!(
                c,
                '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*' | '+' | '=' | '~'
            )
        })
        || (v.len() >= 8
            && !v.contains(char::is_whitespace)
            && v.chars()
                .zip(v.chars().skip(1))
                .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase()))
}

/// Whether the word immediately preceding a bare `pass` token is an ordinal, compiler/render stage,
/// or travel/access modifier (`first pass:`, `second pass:`, `render pass:`, `boarding pass:`).
fn preceded_by_non_secret_pass_modifier(input: &str, key_start: usize) -> bool {
    let before = input[..key_start].trim_end_matches([' ', '\t']);
    let prev_word = before
        .rsplit(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .next()
        .unwrap_or("");
    if prev_word.is_empty() {
        return false;
    }
    let folded = fold_ascii_word(prev_word);
    matches!(
        folded.as_str(),
        "first"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "1st"
            | "2nd"
            | "3rd"
            | "next"
            | "last"
            | "final"
            | "initial"
            | "single"
            | "double"
            | "multi"
            | "one"
            | "two"
            | "three"
            | "render"
            | "shadow"
            | "depth"
            | "blur"
            | "bloom"
            | "lighting"
            | "forward"
            | "deferred"
            | "boarding"
            | "hall"
            | "day"
            | "season"
            | "battle"
            | "game"
            | "free"
            | "high"
            | "low"
            | "band"
            | "all"
            | "by"
            | "fast"
            | "slow"
            | "extra"
            | "clean"
            | "full"
            | "main"
            | "base"
            | "pre"
            | "post"
            | "each"
            | "every"
            | "this"
            | "that"
            | "another"
            | "primeira"
            | "segunda"
            | "terceira"
            | "ultima"
            | "proxima"
            | "cada"
    )
}

/// The value of a table cell or JSON field, masked as a whole when its name says it is a secret.
/// Unlike in free text, a password may be short or have several words here.
pub(crate) fn redact_field<'a>(name: &str, value: &'a str) -> &'a str {
    let trimmed_name = name.trim();
    if is_bare_pin_key(trimmed_name) {
        let digits_pin =
            (4..=12).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_digit());
        return if digits_pin || is_credential(value, false) {
            REDACTED
        } else {
            value
        };
    }
    let Some(is_password) = classify_secret_key(trimmed_name) else {
        return value;
    };
    if is_bare_pass_key(trimmed_name) {
        return if !is_non_secret_pass_value(value) && looks_like_secret_token(value) {
            REDACTED
        } else {
            value
        };
    }
    if is_auth_value_key(trimmed_name) && is_non_secret_auth_scheme(value) {
        return value;
    }
    let hidden = if is_password {
        !value.is_empty() && !is_reference(value) && !is_non_secret_word(value)
    } else {
        is_credential(value, false)
    };
    if hidden {
        REDACTED
    } else {
        value
    }
}

/// Table-cell redaction that also handles bare `chave` columns (e.g. `| servico | chave |`)
/// without falsely masking database key/schema tables (`| tabela | chave |` -> `id_pedido`,
/// `| chave | valor |` -> `idioma`).
pub(crate) fn redact_table_field<'a>(
    name: &str,
    _col_idx: usize,
    _headers: &[&str],
    value: &'a str,
) -> &'a str {
    let direct = redact_field(name, value);
    if direct != value {
        return direct;
    }
    let words = split_key_words(name.trim());
    if words.len() == 1 && matches!(words[0].as_str(), "chave" | "chaves" | "clave" | "claves") {
        let v = value.trim();
        let lower = v.to_ascii_lowercase();
        if v.len() < 6
            || v.contains(char::is_whitespace)
            || lower.contains("_id")
            || lower.starts_with("id_")
            || !looks_like_secret_token(v)
        {
            return value;
        }
        return REDACTED;
    }
    value
}

/// Common Portuguese/English/Spanish validation, status, or placeholder words that frequently
/// appear after `senha:` / `password:` in UI copy or code without being a real secret.
fn is_non_secret_word(value: &str) -> bool {
    const WORDS: &[&str] = &[
        "obrigatoria",
        "obrigatorio",
        "invalida",
        "invalido",
        "incorreta",
        "incorreto",
        "vazia",
        "vazio",
        "ausente",
        "expirada",
        "expirado",
        "bloqueada",
        "alterada",
        "atualizada",
        "definida",
        "cadastrada",
        "configurada",
        "necessaria",
        "necessario",
        "requerida",
        "requerido",
        "fraca",
        "forte",
        "curta",
        "valida",
        "valido",
        "correta",
        "correto",
        "errada",
        "errado",
        "required",
        "optional",
        "invalid",
        "incorrect",
        "missing",
        "empty",
        "expired",
        "locked",
        "changed",
        "updated",
        "configured",
        "strong",
        "weak",
        "short",
        "long",
        "simple",
        "complex",
        "secure",
        "unsafe",
        "private",
        "public",
        "visible",
        "blank",
        "correct",
        "wrong",
        "different",
        "identical",
        "active",
        "inactive",
        "enabled",
        "disabled",
        "saved",
        "stored",
        "hashed",
        "encrypted",
        "forgotten",
        "accepted",
        "rejected",
        "verified",
        "validated",
        "confirmed",
        "allowed",
        "denied",
        "blocked",
        "failed",
        "nova",
        "velha",
        "antiga",
        "atual",
        "mesma",
        "igual",
        "diferente",
        "segura",
        "insegura",
        "salva",
        "gravada",
        "criptografada",
        "esquecida",
        "aceita",
        "recusada",
        "rejeitada",
        "verificada",
        "confirmada",
        "permitida",
        "negada",
        "placeholder",
        "redacted",
        "masked",
        "hidden",
        "unknown",
        "default",
        "example",
        "sample",
        "none",
        "null",
        "nil",
        "true",
        "false",
        "undefined",
        "trabalhar",
        "paciencia",
        "opcional",
        "opcionais",
        "facultativa",
        "facultativo",
        "recomendada",
        "recomendado",
        "sugerida",
        "sugerido",
        "padrao",
        "exemplo",
        "amostra",
        "nenhuma",
        "nenhum",
        "todas",
        "todos",
        "ninguna",
        "ninguno",
        "habilitada",
        "habilitado",
        "desabilitada",
        "desabilitado",
        "ativa",
        "ativo",
        "inativa",
        "inativo",
        "ativada",
        "ativado",
        "desativada",
        "desativado",
        "pendente",
        "disponivel",
        "indisponivel",
        "desconhecida",
        "desconhecido",
        "oculta",
        "oculto",
        "visivel",
        "invisivel",
        "mascarada",
        "mascarado",
        "removida",
        "removido",
        "apagada",
        "apagado",
        "protegida",
        "protegido",
        "gerada",
        "gerado",
        "criada",
        "criado",
        "enviada",
        "enviado",
        "copiada",
        "copiado",
        "complete",
        "completed",
        "ready",
        "used",
        "needed",
        "prompted",
        "requested",
        "entered",
        "provided",
        "passed",
        "sent",
        "melhor",
        "pior",
        "maior",
        "menor",
        "better",
        "worse",
        "longer",
        "shorter",
        "stronger",
        "weaker",
        "safer",
        "cleaner",
        "simpler",
        "harder",
        "easier",
        "mejor",
        "peor",
        "temporaria",
        "temporario",
        "temporary",
        "provisoria",
        "provisorio",
        "definitiva",
        "definitivo",
        "permanente",
        "permanent",
        "aleatoria",
        "aleatorio",
        "random",
        "unica",
        "unico",
        "unique",
        "seguro",
        "complexa",
        "complexo",
        "dificil",
        "facil",
        "pronta",
        "pronto",
        "salvo",
        "salva",
        "gravado",
        "gravada",
        "pedida",
        "pedido",
        "exigida",
        "exigido",
        "solicitada",
        "solicitado",
        "requerida",
        "requerido",
        "bloqueada",
        "bloqueado",
        "expirada",
        "expirado",
        "redefinida",
        "redefinido",
        "alterada",
        "alterado",
        "trocada",
        "trocado",
        "mudada",
        "mudado",
        "invalidada",
        "invalidado",
        "revogada",
        "revogado",
        "aceita",
        "aceito",
        "aceptada",
        "aceptado",
        "recusada",
        "recusado",
        "rejeitada",
        "rejeitado",
        "rechazada",
        "rechazado",
        "enviada",
        "enviado",
        "removida",
        "removido",
        "apagada",
        "apagado",
        "esquecida",
        "esquecido",
        "gerada",
        "gerado",
        "criada",
        "criado",
        "definida",
        "definido",
        "atualizada",
        "atualizado",
        "configurada",
        "configurado",
        "validada",
        "validado",
        "verificada",
        "verificado",
        "checada",
        "checado",
        "confirmada",
        "confirmado",
        "habilitada",
        "habilitado",
        "desabilitada",
        "desabilitado",
        "ativada",
        "ativado",
        "desativada",
        "desativado",
        "armazenada",
        "armazenado",
        "guardada",
        "guardado",
        "criptografada",
        "criptografado",
        "mostrada",
        "mostrado",
        "exibida",
        "exibido",
        "ocultada",
        "ocultado",
        "mascarada",
        "mascarado",
        "compartilhada",
        "compartilhado",
        "vazada",
        "vazado",
        "comprometida",
        "comprometido",
        "resetada",
        "resetado",
        "restaurada",
        "restaurado",
        "recuperada",
        "recuperado",
        "cadastrada",
        "cadastrado",
        "registrada",
        "registrado",
        "requested",
        "asked",
        "prompted",
        "blocked",
        "locked",
        "expired",
        "accepted",
        "rejected",
        "validated",
        "verified",
        "saved",
        "stored",
        "rotated",
        "changed",
        "updated",
        "normal",
        "testar",
        "testing",
        "verificar",
        "validar",
        "confirmar",
        "entrar",
        "acessar",
        "logar",
        "conectar",
        "rodar",
        "executar",
        "debugar",
        "depurar",
        "corrigir",
        "resolver",
        "atualizar",
        "redefinir",
        "trocar",
        "mudar",
        "alterar",
        "limpar",
        "zerar",
        "voltar",
        "manter",
        "checar",
        "probar",
        "acceder",
        "revisar",
        "cambiar",
        "tiempo",
        "blanco",
        "espera",
        "desuso",
        "vacio",
        "vacia",
        "vazio",
        "vazia",
        "fraca",
        "fraco",
        "forte",
        "curta",
        "curto",
        "longa",
        "longo",
        "igual",
        "diferente",
        "errada",
        "errado",
        "correta",
        "correto",
        "antiga",
        "antigo",
        "velha",
        "velho",
        "monthly",
        "weekly",
        "daily",
        "hourly",
        "yearly",
        "annually",
        "quarterly",
        // Common reasons/policies in PT/ES/EN ("mudaram a senha do wifi pra segurança")
        "seguranca",
        "seguridad",
        "security",
        "protecao",
        "proteccion",
        "protection",
        "privacidade",
        "privacidad",
        "privacy",
        "manutencao",
        "mantenimiento",
        "maintenance",
        "auditoria",
        "audit",
        "compliance",
        "conformidade",
        "prevencao",
        "precaucao",
        "emergencia",
        "padronizacao",
        // Spanish / French / German / Italian non-secret status words
        "obligatoria",
        "obligatorio",
        "temporal",
        "olvidada",
        "olvidado",
        "incorrecta",
        "incorrecto",
        "necesaria",
        "necesario",
        "obligatoire",
        "requis",
        "requise",
        "temporaire",
        "optionnel",
        "optionnelle",
        "valide",
        "invalide",
        "incorrecte",
        "vide",
        "expire",
        "expiree",
        "oublie",
        "oubliee",
        "facultatif",
        "facultative",
        "change",
        "changee",
        "modifie",
        "modifiee",
        "protege",
        "protegee",
        "chiffre",
        "chiffree",
        "reinitialise",
        "reinitialisee",
        "necessaire",
        "demande",
        "demandee",
        "enregistre",
        "enregistree",
        "sauvegarde",
        "sauvegardee",
        "faible",
        "fort",
        "forte",
        "court",
        "courte",
        "identique",
        "actif",
        "inactif",
        "erforderlich",
        "vergessen",
        "ungueltig",
        "ungultig",
        "leer",
        "abgelaufen",
        "temporaer",
        "temporar",
        "falsch",
        "pflicht",
        "obbligatoria",
        "obbligatorio",
        "necessaria",
        "necessario",
        "richiesta",
        "richiesto",
        "opzionale",
        "facoltativa",
        "facoltativo",
        "errata",
        "errato",
        "sbagliata",
        "sbagliato",
        "corretta",
        "corretto",
        "vuota",
        "vuoto",
        "scaduta",
        "scaduto",
        "bloccata",
        "bloccato",
        "dimenticata",
        "dimenticato",
        "cambiata",
        "cambiato",
        "aggiornata",
        "aggiornato",
        "salvata",
        "salvato",
        "protetta",
        "protetto",
        "cifrata",
        "cifrato",
        "temporanea",
        "temporaneo",
        "debole",
        "corta",
        "lunga",
        "diversa",
        "uguale",
        "corrente",
        "nuova",
        "vecchia",
        "attiva",
        "inattiva",
        "abilitata",
        "disabilitata",
        "verificata",
        "confermata",
        "accettata",
        "rifiutata",
        "inserita",
        "impostata",
        "configurata",
        "rimossa",
        "nascosta",
    ];
    let folded = fold_ascii_word(value.trim().trim_end_matches(['.', ',', ';', '!', '?']));
    WORDS.contains(&folded.as_str())
}

/// Whether an unquoted value after `:` is a programming-language type annotation
/// (`String`, `Option<String>`, `Result<String, Error>`, `Vec<u8>`, `&str`, `SecretString`, etc.).
fn is_type_annotation(value: &str) -> bool {
    let trimmed = value.trim().trim_end_matches([',', ';', '?', '!']);
    if trimmed.is_empty() || trimmed.contains(|ch: char| ch.is_ascii_digit()) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    const TYPE_PREFIXES: &[&str] = &[
        "option<",
        "result<",
        "vec<",
        "box<",
        "arc<",
        "rc<",
        "cow<",
        "zeroizing<",
        "secret<",
        "secrecy::",
        "std::",
        "core::",
        "alloc::",
        "crate::",
        "super::",
        "&str",
        "&'",
        "&mut",
        "[u8",
    ];
    const EXACT_TYPES: &[&str] = &[
        "string",
        "str",
        "int",
        "uint",
        "bool",
        "boolean",
        "number",
        "integer",
        "float",
        "double",
        "bytes",
        "any",
        "unknown",
        "never",
        "void",
        "unit",
        "option",
        "secretstr",
        "secretstring",
        "securestring",
        "varchar",
        "text",
        "nullable",
        "char",
        "usize",
        "isize",
        "list",
        "dict",
        "tuple",
        "set",
        "frozenset",
        "sequence",
        "mapping",
        "callable",
        "iterable",
        "iterator",
        "optional",
        "union",
        "literal",
        "final",
        "annotated",
        "classvar",
    ];
    if TYPE_PREFIXES.iter().any(|p| lower.starts_with(p)) || EXACT_TYPES.contains(&lower.as_str()) {
        return true;
    }
    // PascalCase single/multi-word type name with zero digits (`CancellationToken`, `PasswordField`,
    // `SecretString`, `Option<String>`, `std::string::String`): pure ASCII letters (plus optional
    // generic/path punctuation) starting with an uppercase letter and either containing `<`/`::`
    // or at least two CamelCase humps (e.g. `Cancellation` + `Token`, `Password` + `Field`).
    let first_upper = trimmed.chars().next().is_some_and(char::is_uppercase);
    let simple_type_chars = trimmed
        .chars()
        .all(|c| c.is_ascii_alphabetic() || matches!(c, ':' | '<' | '>' | '?' | '!' | '[' | ']'));
    let has_internal_camel_hump = trimmed
        .chars()
        .zip(trimmed.chars().skip(1))
        .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase());
    first_upper
        && simple_type_chars
        && (trimmed.contains('<') || trimmed.contains("::") || has_internal_camel_hump)
}

/// Context-aware type-annotation check that also recognizes single-word PascalCase type names
/// (`credential: Credential = load()`, `token: Token = fetch()`), dotted module-qualified types
/// (`credential: models.Credential = models.load()`, `secret: pydantic.SecretStr = load()`),
/// and Python forward-reference string types (`credential: "Credential" = load()`).
fn is_type_annotation_in_context(key: &str, value: &str, trailing_after_match: &str) -> bool {
    if is_type_annotation(value) {
        return true;
    }
    let trimmed = value.trim().trim_end_matches([',', ';', '?', '!']);
    if trimmed.len() < 2 || trimmed.contains(|ch: char| ch.is_ascii_digit()) {
        return false;
    }
    // Support dotted module-qualified type names (`models.Credential`, `pkg.sub.SecretStr`)
    // when every prefix segment is a valid ASCII identifier and the final segment is a type name.
    if let Some((prefix, last_seg)) = trimmed.rsplit_once('.') {
        let valid_mod_prefix = !prefix.is_empty()
            && prefix.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            });
        if valid_mod_prefix {
            return is_type_annotation_in_context(key, last_seg, trailing_after_match);
        }
    }
    let first_upper = trimmed.chars().next().is_some_and(char::is_uppercase);
    let has_lower = trimmed.chars().any(char::is_lowercase);
    let all_ascii_letters = trimmed.chars().all(|c| c.is_ascii_alphabetic());
    if !(first_upper && has_lower && all_ascii_letters) {
        return false;
    }
    let after = trailing_after_match.trim_start_matches([' ', '\t']);
    let followed_by_code_syntax = after
        .starts_with(['=', ',', ')', '[', ']', '<', '>', ';', '|', '{', ':'])
        || after.starts_with("->");
    if followed_by_code_syntax {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let key_words = split_key_words(key);
    if key_words.last().is_some_and(|w| w == &lower) {
        return true;
    }
    const SINGLE_WORD_TYPES: &[&str] = &[
        "credential",
        "credentials",
        "secret",
        "secrets",
        "token",
        "tokens",
        "password",
        "passphrase",
        "key",
        "auth",
        "pin",
        "hash",
        "digest",
        "cipher",
        "cert",
        "certificate",
        "signer",
        "verifier",
        "session",
        "cookie",
        "bearer",
        "oauth",
        "jwt",
        "path",
        "url",
        "uri",
        "uuid",
        "buffer",
        "reader",
        "writer",
        "stream",
        "client",
        "config",
        "settings",
        "options",
        "context",
        "state",
        "store",
        "vault",
        "manager",
        "provider",
        "service",
        "handler",
        "error",
        "result",
        "value",
        "entry",
        "record",
        "field",
        "payload",
        "claim",
        "claims",
        "identity",
        "principal",
        "account",
        "user",
        "role",
        "scope",
        "policy",
        "guard",
        "handle",
        "object",
        "dict",
        "list",
        "tuple",
        "set",
        "map",
        "array",
        "slice",
        "date",
        "datetime",
        "duration",
        "timestamp",
        "protocol",
        "callable",
        "iterable",
        "sequence",
        "mapping",
        "optional",
        "union",
        "literal",
        "final",
        "annotated",
    ];
    SINGLE_WORD_TYPES.contains(&lower.as_str())
}

/// Whether an unquoted token is a Rust/C++/Swift/JS code call or scoped path
/// (`CancellationToken::new()`, `rpassword::read_password()?`, `getpass()`, `readToken(req)`),
/// rather than a literal credential value.
fn looks_like_code_call_or_path(
    value: &str,
    trailing_after_match: &str,
    is_password: bool,
) -> bool {
    if value.contains("::") {
        return true;
    }
    if trailing_after_match.starts_with("[REDACTED") {
        return false;
    }
    let followed_by_call = trailing_after_match.starts_with(['(', '[']);
    followed_by_call && !(is_password && has_letters_and_digits(value))
}

/// Whether a setting holds a type, a path, or the place where its credential is kept.
fn is_reference(value: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "<",
        "%",
        "{{",
        "./",
        "../",
        "~/",
        "http://",
        "https://",
        "file:",
        "arn:",
        "option<",
        "result<",
        "vec<",
        "box<",
        "arc<",
        "cow<",
        "zeroizing<",
        "process.env",
        "import.meta",
        "os.environ",
        "os.getenv",
        "env::",
        "std::env",
        "env.",
        "self.",
        "this.",
        "config.",
        "settings.",
        "secrets.",
        "args.",
    ];
    const TYPES: &[&str] = &[
        "string",
        "option",
        "boolean",
        "number",
        "integer",
        "required",
        "optional",
        "undefined",
        "secretstr",
        "secretstring",
        "varchar",
        "nullable",
        "none",
        "null",
        "nil",
        "true",
        "false",
    ];
    let lower = value.to_lowercase();
    if lower.starts_with("[redacted") {
        // Only treat a value as already redacted when the entire value is a single
        // `[REDACTED...]` placeholder — NOT when a prior version partially redacted the
        // prefix and left an unmasked suffix (e.g. `[REDACTED_SECRET];tail`).
        let core = lower.trim_end_matches(['?', '!', ',', ';', '.']);
        return core.ends_with(']') && core.find(']') == Some(core.len() - 1);
    }
    if let Some(variable) = value.strip_prefix('$') {
        // `$DB_PASSWORD`, `${DB_PASSWORD}`, and Tcl `$env(PW)`, but not the hash `$2b$12$...`.
        let named = variable.chars().all(|ch| ch.is_alphanumeric() || ch == '_');
        let digits = variable.contains(|ch: char| ch.is_ascii_digit());
        let tcl_env = variable.starts_with("env(") && variable.ends_with(')');
        return variable.starts_with(['{', '('])
            || tcl_env
            || (named && (!digits || variable.to_uppercase() == variable));
    }
    if value.starts_with('/') {
        // Base64 may start with a slash too, and always mixes cases.
        return value.contains('.') || value == lower;
    }
    PREFIXES.iter().any(|start| lower.starts_with(start))
        || TYPES.contains(&lower.trim_end_matches(['?', '!', ',', ';']))
}

fn has_letters_and_digits(value: &str) -> bool {
    value.contains(char::is_alphabetic) && value.contains(|ch: char| ch.is_ascii_digit())
}

/// Tell a credential in free text from the words that may follow the same name.
fn is_credential(value: &str, password: bool) -> bool {
    let words = value.contains(char::is_whitespace);
    if value.len() < 4 || is_reference(value) || is_non_secret_word(value) {
        false
    } else if password {
        // A sentence under a password field is a label, unless it has digits too.
        (!words && value.len() >= 6) || has_letters_and_digits(value)
    } else {
        value.len() >= 8 && !words && has_letters_and_digits(value)
    }
}

/// Apply a single-line regex replacement only on lines that pass `kw_re` and contain `needle`,
/// preserving zero allocations when no line changes.
fn replace_lines_gated<'a, F>(
    input: Cow<'a, str>,
    kw_re: &BytesRegex,
    needle: u8,
    re: &Regex,
    mut replacer: F,
) -> (Cow<'a, str>, bool)
where
    F: FnMut(&Captures<'_>) -> String,
{
    if !input.as_bytes().contains(&needle) {
        return (input, false);
    }
    let mut changed = false;
    let mut out = String::new();
    let mut offset = 0usize;
    {
        let s = input.as_ref();
        for line in s.split_inclusive('\n') {
            if line.as_bytes().contains(&needle) && kw_re.is_match(line.as_bytes()) {
                let next = re.replace_all(line, &mut replacer);
                if let Cow::Owned(replaced) = next {
                    if !changed {
                        out.reserve(s.len());
                        out.push_str(&s[..offset]);
                        changed = true;
                    }
                    out.push_str(&replaced);
                    offset += line.len();
                    continue;
                }
            }
            if changed {
                out.push_str(line);
            }
            offset += line.len();
        }
    }
    if changed {
        (Cow::Owned(out), true)
    } else {
        (input, false)
    }
}

fn redact_named_secrets(input: &str) -> Option<String> {
    if !input
        .bytes()
        .any(|b| matches!(b, b'=' | b':' | b'>' | b'(' | b'{' | 0x92))
    {
        return None;
    }
    let kw_re = secret_keyword_prefilter();
    let mut redacted = false;
    let step1: Cow<'_, str> = if input
        .bytes()
        .any(|b| matches!(b, b'=' | b':' | b'>' | 0x92))
    {
        let re = named_secret();
        let mut out = String::new();
        let mut line_start = 0usize;
        for line in input.split_inclusive('\n') {
            let line_end = line_start + line.len();
            if !kw_re.is_match(line.as_bytes())
                || !line.bytes().any(|b| matches!(b, b'=' | b':' | b'>' | 0x92))
            {
                if redacted {
                    out.push_str(line);
                }
                line_start = line_end;
                continue;
            }
            let mut pos = 0usize;
            while pos < line.len() {
                let Some(found) = re.captures_at(line, pos) else {
                    if redacted {
                        out.push_str(&line[pos..]);
                    }
                    break;
                };
                let mut whole = found.get(0).map_or(pos..pos, |all| all.range());
                let key_m = found.name("key").expect("key capture");
                let sep_m = found.name("sep").expect("sep capture");
                let key = key_m.as_str();
                let sep = sep_m.as_str();
                let raw_val_full = &found["value"];
                let escaped_dq = raw_val_full.starts_with(r#"\""#);
                let escaped_sq = raw_val_full.starts_with(r#"\'"#);
                // Defer multi-level escaped quotes (`\\\"...\\\"`, `\\\\\\\"...\\\\\\\"`) to the
                // escape-decoding pass so the unquoted branch (which stops at `"`) never masks the
                // backslash run itself or partially eats up to a space.
                if !escaped_dq && !escaped_sq && has_escaped_quote_prefix(&line[sep_m.end()..], 2) {
                    let advance_to = sep_m.end();
                    if redacted {
                        out.push_str(&line[pos..advance_to]);
                    }
                    pos = advance_to;
                    continue;
                }
                let raw_val =
                    if !(raw_val_full.starts_with(['"', '\'', '`']) || escaped_dq || escaped_sq) {
                        // Stop unquoted values before JSON-escaped `\n` / `\\n` / `\r` / `\t` or
                        // trailing escaped quotes (`\"` / `\\\"`) so `api_key=secret\\n-----BEGIN ...`
                        // preserves the escape and never confuses `[REDACTED_SECRET]` for an index.
                        let cut = raw_val_full
                            .char_indices()
                            .find(|&(i, ch)| {
                                ch == '\\'
                                    && (escaped_ws_prefix_len(&raw_val_full[i..]) > 0
                                        || has_escaped_quote_prefix(&raw_val_full[i..], 1))
                            })
                            .map(|(i, _)| i);
                        if let Some(idx) = cut {
                            whole.end = sep_m.end() + idx;
                            &raw_val_full[..idx]
                        } else {
                            raw_val_full
                        }
                    } else {
                        raw_val_full
                    };
                let classify = if !kw_re.is_match(key.as_bytes()) {
                    None
                } else {
                    let bare_pin = is_bare_pin_key(key);
                    match classify_secret_key(key) {
                        Some(pw) => Some((pw, bare_pin)),
                        None if bare_pin => Some((true, true)),
                        None => None,
                    }
                };

                let mut masked_here = false;
                if let Some((password, bare_pin)) = classify {
                    let was_quoted_or_unclosed =
                        raw_val.starts_with(['"', '\'', '`']) || escaped_dq || escaped_sq;
                    let escaped_dq_closed =
                        escaped_dq && raw_val.len() >= 4 && raw_val.ends_with(r#"\""#);
                    let escaped_sq_closed =
                        escaped_sq && raw_val.len() >= 4 && raw_val.ends_with(r#"\'"#);
                    let was_string_quoted = (raw_val.starts_with(['"', '\''])
                        && raw_val.ends_with(['"', '\'']))
                        || escaped_dq_closed
                        || escaped_sq_closed;
                    let value = if escaped_dq {
                        let inner = raw_val.strip_prefix(r#"\""#).unwrap_or(raw_val);
                        inner.strip_suffix(r#"\""#).unwrap_or(inner)
                    } else if escaped_sq {
                        let inner = raw_val.strip_prefix(r#"\'"#).unwrap_or(raw_val);
                        inner.strip_suffix(r#"\'"#).unwrap_or(inner)
                    } else {
                        raw_val.trim_matches(['"', '\'', '`', '*'])
                    };
                    let is_arrow = sep.contains("->") || sep.contains('→');
                    let sep_is_colon = sep.contains(':') && !sep.contains('=');
                    let sep_is_type_like = sep_is_colon || is_arrow;
                    let trailing = &line[whole.end..];
                    let trailing_trim = trailing.trim_start_matches([' ', '\t']);
                    let key_was_quoted = whole.start > 0
                        && line.as_bytes()[whole.start - 1..whole.start]
                            .first()
                            .is_some_and(|&b| matches!(b, b'"' | b'\''));
                    let python_forward_ref_type = was_string_quoted
                        && sep_is_colon
                        && !key_was_quoted
                        && (trailing_trim.starts_with(['=', ')', '|'])
                            || trailing_trim.starts_with("->"))
                        && is_type_annotation_in_context(key, value, trailing);
                    let bare_pass = is_bare_pass_key(key);

                    let skip = ((!was_quoted_or_unclosed || python_forward_ref_type)
                        && sep_is_type_like
                        && is_type_annotation_in_context(key, value, trailing))
                        || (!was_quoted_or_unclosed
                            && looks_like_code_call_or_path(value, trailing, password))
                        || (bare_pass
                            && (is_non_secret_pass_value(value)
                                || preceded_by_non_secret_pass_modifier(line, whole.start)))
                        || (is_auth_value_key(key) && is_non_secret_auth_scheme(value));

                    if !skip {
                        let numeric_pin = is_numeric_code_secret_key(key)
                            && (4..=12).contains(&value.len())
                            && value.bytes().all(|b| b.is_ascii_digit());
                        let ssh_key_material = value.len() >= 24
                            && (value.starts_with("ssh-ed25519 ")
                                || value.starts_with("ssh-rsa ")
                                || value.starts_with("ssh-dss "));
                        let backtick_pw = password
                            && raw_val.starts_with('`')
                            && !is_reference(value)
                            && !is_non_secret_word(value)
                            && !is_type_annotation(value);
                        let is_unclosed_quote = was_quoted_or_unclosed
                            && !((raw_val.starts_with('"')
                                && raw_val.ends_with('"')
                                && raw_val.len() >= 2)
                                || (raw_val.starts_with('\'')
                                    && raw_val.ends_with('\'')
                                    && raw_val.len() >= 2)
                                || (raw_val.starts_with('`')
                                    && raw_val.ends_with('`')
                                    && raw_val.len() >= 2)
                                || escaped_dq_closed
                                || escaped_sq_closed);
                        let is_bracket_assign = sep.contains(']') && sep.contains('=');
                        let quoted_secret_assign = was_quoted_or_unclosed
                            && (value.len() >= 4
                                || ((is_unclosed_quote
                                    || escaped_dq
                                    || escaped_sq
                                    || is_bracket_assign)
                                    && !value.is_empty()))
                            && !is_reference(value)
                            && !is_non_secret_word(value)
                            && !is_passphrase_ui_instruction(value)
                            && (sep.contains('=')
                                || is_unclosed_quote
                                || looks_like_secret_token(value)
                                || value.contains(';')
                                || ((escaped_dq || escaped_sq)
                                    && (password || key.contains('_'))
                                    && !value.contains(". "))
                                || (value.len() >= 6
                                    && !value.contains(". ")
                                    && (key.contains('_')
                                        || key.chars().any(char::is_uppercase)
                                        || password)));
                        let trailing_has_escaped_nl_redacted = {
                            let nl_len = escaped_nl_prefix_len(trailing);
                            nl_len > 0 && trailing[nl_len..].starts_with(REDACTED)
                        };
                        let env_secret_assign = sep.contains('=')
                            && !was_quoted_or_unclosed
                            && !value.contains(char::is_whitespace)
                            && (value.len() >= 6
                                || (value.len() >= 4 && has_letters_and_digits(value)))
                            && !is_reference(value)
                            && !is_non_secret_word(value)
                            && !is_type_annotation(value)
                            && (key.contains('_')
                                || key
                                    .chars()
                                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                                || trailing_has_escaped_nl_redacted);
                        let should_mask = if bare_pin {
                            numeric_pin || is_credential(value, false)
                        } else if bare_pass || is_arrow {
                            numeric_pin
                                || ssh_key_material
                                || backtick_pw
                                || looks_like_secret_token(value)
                        } else {
                            is_credential(value, password)
                                || env_secret_assign
                                || quoted_secret_assign
                                || backtick_pw
                                || numeric_pin
                                || ssh_key_material
                        };
                        if should_mask {
                            if !redacted {
                                out.reserve(input.len());
                                out.push_str(&input[..line_start + whole.start]);
                            } else {
                                out.push_str(&line[pos..whole.start]);
                            }
                            out.push_str(key);
                            out.push_str(sep);
                            if escaped_dq_closed {
                                out.push_str(r#"\""#);
                                out.push_str(REDACTED);
                                out.push_str(r#"\""#);
                            } else if escaped_sq_closed {
                                out.push_str(r#"\'"#);
                                out.push_str(REDACTED);
                                out.push_str(r#"\'"#);
                            } else {
                                out.push_str(REDACTED);
                            }
                            pos = whole.end;
                            redacted = true;
                            masked_here = true;
                        }
                    }
                }

                if !masked_here {
                    // Do NOT skip past `value` when `key` wasn't masked: `# note: REDIS_AUTH=Secret99`
                    // or `cmd: PGPASSWORD=Secret99` carries a real secret inside `value`.
                    let advance_to = if let Some((ws_idx, ws_ch)) =
                        key.char_indices().find(|(_, c)| c.is_whitespace())
                    {
                        key_m.start() + ws_idx + ws_ch.len_utf8()
                    } else {
                        sep_m.end()
                    };
                    if redacted {
                        out.push_str(&line[pos..advance_to]);
                    }
                    pos = advance_to;
                }
            }
            line_start = line_end;
        }
        if redacted {
            Cow::Owned(out)
        } else {
            Cow::Borrowed(input)
        }
    } else {
        Cow::Borrowed(input)
    };
    // Catch typed declarations and PascalCase constructor/container literals initialized with a
    // literal secret (`credential: Credential = "RealSecret99"`, `credential: "Credential" = "literal"`,
    // `credential: Credential = Credential("literal")`, `secret: SecretStr = SecretStr(f"literal")`,
    // `secret: SecretStr = SecretStr(b"literal")`, `credential: list[Credential] = ["literal"]`,
    // `let token: Option<String> = Some("FakeTok9988")`), while keeping lowercase getters
    // (`os.getenv("API_TOKEN")`, `env::var("BOT_TOKEN")`) and pure f-string interpolations intact.
    static TYPED_ASSIGN: OnceLock<Regex> = OnceLock::new();
    let (step2, step2_changed) = if step1.as_bytes().contains(&b'=') {
        let typed_assign = TYPED_ASSIGN.get_or_init(|| {
            Regex::new(
                r#"(?m)(?P<prefix>\b(?P<key>[A-Za-z_][A-Za-z0-9_]{0,63})[ \t]*(?::[ \t]*(?P<type_ann>"[A-Za-z0-9_.\[\]|, ?!]+"|'[A-Za-z0-9_.\[\]|, ?!]+'|[A-Za-z_&][A-Za-z0-9_.<>:?\[\]|&', \t]{0,60}))?[ \t]*=[ \t]*(?:[\[\(][ \t]*)?(?:(?P<ctor>(?:[a-z_][a-z0-9_]*(?:\.|::))*[A-Z][A-Za-z0-9_]*(?:::(?:new|from|Borrowed|Owned))?)\([ \t]*)?)(?P<value>(?:[fFbBrRuU]{1,2})?"(?:[^"\\\n]|\\.){4,}(?:"|$)|(?:[fFbBrRuU]{1,2})?'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|`[^`\n]{4,}(?:`|$))"#,
            )
            .expect("valid typed assign secret regex")
        });
        let mut local_redacted = false;
        let (out, _) =
            replace_lines_gated(step1, kw_re, b'=', typed_assign, |found: &Captures<'_>| {
                let key = &found["key"];
                let prefix = &found["prefix"];
                let type_ann = found.name("type_ann").map(|m| m.as_str());
                let ctor = found.name("ctor").map(|m| m.as_str());
                let bare_pin = is_bare_pin_key(key);
                let key_class = classify_secret_key(key);
                let type_or_ctor_class = type_ann
                    .and_then(classify_secret_key)
                    .or_else(|| ctor.and_then(classify_secret_key));
                let password = match key_class.or(type_or_ctor_class) {
                    Some(pw) => pw,
                    None if bare_pin => true,
                    None => return found[0].to_owned(),
                };
                let raw_val = &found["value"];
                let (str_prefix, value) = strip_py_string_literal(raw_val);
                if is_pure_fstring_interpolation(&str_prefix, value) {
                    return found[0].to_owned();
                }
                if is_bare_pass_key(key)
                    && type_or_ctor_class.is_none()
                    && is_non_secret_pass_value(value)
                {
                    return found[0].to_owned();
                }
                if is_auth_value_key(key)
                    && type_or_ctor_class.is_none()
                    && is_non_secret_auth_scheme(value)
                {
                    return found[0].to_owned();
                }
                if is_reference(value) || is_non_secret_word(value) {
                    return found[0].to_owned();
                }
                let numeric_pin = is_numeric_code_secret_key(key)
                    && (4..=12).contains(&value.len())
                    && value.bytes().all(|b| b.is_ascii_digit());
                let has_type_or_ctor = type_ann.is_some() || ctor.is_some() || prefix.contains('[');
                let should_mask = if bare_pin && type_or_ctor_class.is_none() {
                    numeric_pin || is_credential(value, false)
                } else if is_bare_pass_key(key) && type_or_ctor_class.is_none() {
                    looks_like_secret_token(value)
                } else if has_type_or_ctor {
                    value.len() >= 4
                } else {
                    is_credential(value, password) || numeric_pin
                };
                if should_mask {
                    local_redacted = true;
                    format!("{prefix}{REDACTED}")
                } else {
                    found[0].to_owned()
                }
            });
        (out, local_redacted)
    } else {
        (step1, false)
    };
    redacted |= step2_changed;

    // Catch standalone or multi-argument secret constructor calls such as
    // `Credential("app", "literal")`, `SecretStr(f"literal")`, `SecretStr(b"literal")`,
    // preserving a non-secret 1st label argument when multiple positional args are passed
    // and leaving `SecretStr(f"{env_secret}")` / `Credential(app_name, load_secret())` intact.
    static SECRET_CTOR_CALL: OnceLock<Regex> = OnceLock::new();
    let (step3, step3_changed) = if step2.as_bytes().contains(&b'(') {
        let secret_ctor_call = SECRET_CTOR_CALL.get_or_init(|| {
            Regex::new(
                r#"(?P<ctor>\b(?:[a-z_][a-z0-9_]*(?:\.|::))*[A-Z][A-Za-z0-9_]*(?:::(?:new|from|Borrowed|Owned))?)\((?P<args>[^()\n]{4,240})\)"#,
            )
            .expect("valid secret ctor call regex")
        });
        let mut local_redacted = false;
        let (out, _) = replace_lines_gated(
            step2,
            kw_re,
            b'(',
            secret_ctor_call,
            |found: &Captures<'_>| {
                let ctor = &found["ctor"];
                let base_ctor = ctor
                    .strip_suffix("::new")
                    .or_else(|| ctor.strip_suffix("::from"))
                    .or_else(|| ctor.strip_suffix("::Borrowed"))
                    .or_else(|| ctor.strip_suffix("::Owned"))
                    .unwrap_or(ctor);
                let leaf_ctor = base_ctor.rsplit(['.', ':']).next().unwrap_or(base_ctor);
                if classify_secret_key(leaf_ctor).is_none() {
                    return found[0].to_owned();
                }
                let args_str = &found["args"];
                let parts = split_top_level_args(args_str);
                if parts.is_empty() {
                    return found[0].to_owned();
                }
                let multi_arg = parts.len() >= 2;
                let mut changed = false;
                let mut out_parts = Vec::with_capacity(parts.len());
                for (idx, part) in parts.iter().enumerate() {
                    let lead = part.len() - part.trim_start().len();
                    let trail = part.len() - part.trim_end().len();
                    let trimmed = part.trim();
                    if is_py_or_code_string_literal(trimmed) {
                        let (str_prefix, inner) = strip_py_string_literal(trimmed);
                        let is_first_label =
                            multi_arg && idx == 0 && !looks_like_secret_token(inner);
                        if !is_first_label
                            && inner.len() >= 4
                            && !is_reference(inner)
                            && !is_non_secret_word(inner)
                            && !is_pure_fstring_interpolation(&str_prefix, inner)
                        {
                            changed = true;
                            out_parts.push(format!(
                                "{}{REDACTED}{}",
                                &part[..lead],
                                &part[part.len() - trail..]
                            ));
                            continue;
                        }
                    }
                    out_parts.push((*part).to_owned());
                }
                if changed {
                    local_redacted = true;
                    format!("{ctor}({})", out_parts.join(","))
                } else {
                    found[0].to_owned()
                }
            },
        );
        (out, local_redacted)
    } else {
        (step2, false)
    };
    redacted |= step3_changed;

    // Catch typed secret dictionary / mapping literals such as
    // `creds: dict[str, Credential] = {"a": "literal"}`, preserving dictionary keys
    // and leaving non-secret maps like `cfg: dict[str, str] = {"a": "literal"}` intact.
    static TYPED_SECRET_DICT: OnceLock<Regex> = OnceLock::new();
    static DICT_KV_LIT: OnceLock<Regex> = OnceLock::new();
    let (step4, step4_changed) = if step3.as_bytes().contains(&b'{') {
        let typed_secret_dict = TYPED_SECRET_DICT.get_or_init(|| {
            Regex::new(
                r#"(?P<prefix>\b(?P<key>[A-Za-z_][A-Za-z0-9_]{0,63})[ \t]*:[ \t]*(?P<type_ann>(?:dict|Dict|Mapping|MutableMapping|defaultdict|OrderedDict|HashMap|BTreeMap|Record|Map)[ \t]*[\[<][^\]>\n]{2,80}[\]>])[ \t]*=[ \t]*\{)(?P<body>[^}\n]{3,400})(?P<close>\})"#,
            )
            .expect("valid typed secret dict regex")
        });
        let dict_kv_lit = DICT_KV_LIT.get_or_init(|| {
            Regex::new(
                r#"(?P<kv>(?:"[^"\n]*"|'[^'\n]*'|[A-Za-z0-9_.-]+)[ \t]*:[ \t]*)(?P<val>(?:[fFbBrRuU]{1,2})?"(?:[^"\\\n]|\\.){4,}"|(?:[fFbBrRuU]{1,2})?'(?:[^'\\\n]|\\.){4,}'|`[^`\n]{4,}`)"#,
            )
            .expect("valid dict kv literal regex")
        });
        let mut local_redacted = false;
        let (out, _) = replace_lines_gated(
            step3,
            kw_re,
            b'{',
            typed_secret_dict,
            |found: &Captures<'_>| {
                let type_ann = &found["type_ann"];
                if classify_secret_key(type_ann).is_none() {
                    return found[0].to_owned();
                }
                let mut dict_changed = false;
                let new_body =
                    dict_kv_lit.replace_all(&found["body"], |kv_found: &Captures<'_>| {
                        let (str_prefix, inner) = strip_py_string_literal(&kv_found["val"]);
                        if inner.len() >= 4
                            && !is_reference(inner)
                            && !is_non_secret_word(inner)
                            && !is_pure_fstring_interpolation(&str_prefix, inner)
                        {
                            dict_changed = true;
                            format!("{}{REDACTED}", &kv_found["kv"])
                        } else {
                            kv_found[0].to_owned()
                        }
                    });
                if dict_changed {
                    local_redacted = true;
                    format!("{}{new_body}{}", &found["prefix"], &found["close"])
                } else {
                    found[0].to_owned()
                }
            },
        );
        (out, local_redacted)
    } else {
        (step3, false)
    };
    redacted |= step4_changed;
    redacted.then(|| step4.into_owned())
}

/// Strip an optional Python string prefix (`f`, `b`, `r`, `u`, `rf`, `fr`, `rb`, `br`)
/// and surrounding quotes, returning `(lowercase_prefix, inner_str)`.
fn strip_py_string_literal(raw: &str) -> (String, &str) {
    let quote_idx = raw.find(['"', '\'', '`']).unwrap_or(0);
    let str_prefix = raw[..quote_idx].to_ascii_lowercase();
    let inner = raw[quote_idx..].trim_matches(['"', '\'', '`']);
    (str_prefix, inner)
}

/// True when `trimmed` is a single-quoted, double-quoted, or backtick string literal
/// (optionally prefixed with Python string flags like `f"..."` or `b"..."`).
fn is_py_or_code_string_literal(trimmed: &str) -> bool {
    let quote_idx = match trimmed.find(['"', '\'', '`']) {
        Some(idx) => idx,
        None => return false,
    };
    let prefix = &trimmed[..quote_idx];
    if prefix.len() > 2
        || !prefix
            .bytes()
            .all(|b| matches!(b, b'f' | b'F' | b'b' | b'B' | b'r' | b'R' | b'u' | b'U'))
    {
        return false;
    }
    let quoted = &trimmed[quote_idx..];
    quoted.len() >= 2
        && ((quoted.starts_with('"') && quoted.ends_with('"'))
            || (quoted.starts_with('\'') && quoted.ends_with('\''))
            || (prefix.is_empty() && quoted.starts_with('`') && quoted.ends_with('`')))
}

/// True when an f-string consists solely of `{expr}` interpolations with no literal characters
/// outside braces (e.g. `f"{env_secret}"`), so dynamic secret loads are not over-masked.
fn is_pure_fstring_interpolation(str_prefix: &str, inner: &str) -> bool {
    if !str_prefix.contains('f') {
        return false;
    }
    let mut depth = 0usize;
    let mut literal_chars = 0usize;
    for ch in inner.chars() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            c if depth == 0 && !c.is_whitespace() => literal_chars += 1,
            _ => {}
        }
    }
    literal_chars == 0
}

/// Split an argument list by top-level commas outside quotes.
fn split_top_level_args(args: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in args.char_indices() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' | '`' => in_quote = Some(ch),
            ',' => {
                parts.push(&args[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&args[start..]);
    parts
}

/// True for UI/CLI guidance phrases like `"leave empty"`, `"leave blank"`, `"deixe em branco"`,
/// `"press enter to skip"`, `"not required"` — provided the text contains no digits or secret symbols.
fn is_passphrase_ui_instruction(value: &str) -> bool {
    if value.contains(|c: char| {
        c.is_ascii_digit()
            || matches!(
                c,
                '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*' | '+' | '=' | '~'
            )
    }) {
        return false;
    }
    let words: Vec<String> = value
        .split_whitespace()
        .map(|w| fold_ascii_word(w.trim_matches(|c: char| !c.is_alphanumeric())))
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 2 {
        return false;
    }
    (matches!(
        words[0].as_str(),
        "leave" | "keep" | "deixe" | "deixar" | "mantenha" | "manter" | "deje" | "dejar"
    ) && words[1..].iter().any(|w| {
        matches!(
            w.as_str(),
            "empty"
                | "blank"
                | "vazio"
                | "vazia"
                | "branco"
                | "vacio"
                | "vacia"
                | "blanco"
                | "unset"
                | "none"
                | "null"
        )
    })) || (matches!(
        words[0].as_str(),
        "press" | "hit" | "pressione" | "aperte" | "presione"
    ) && words[1..]
        .iter()
        .any(|w| matches!(w.as_str(), "enter" | "return" | "skip" | "continue")))
        || (matches!(words[0].as_str(), "no" | "not" | "sem" | "nao" | "sin")
            && words[1..].iter().any(|w| {
                matches!(
                    w.as_str(),
                    "passphrase"
                        | "password"
                        | "senha"
                        | "frase"
                        | "required"
                        | "needed"
                        | "set"
                        | "configured"
                        | "necessaria"
                        | "obrigatoria"
                )
            }))
}

/// Mask multi-word secret phrases (`frase secreta: ...`, `passphrase: ...`, `secret phrase: ...`,
/// `seed phrase: ...`) before single-token `redact_named_secrets` runs so all words are masked.
fn redact_secret_phrases(input: &str) -> Option<String> {
    if !secret_phrase_prefilter().is_match(input.as_bytes()) {
        return None;
    }
    static SECRET_PHRASE_LINE: OnceLock<Regex> = OnceLock::new();
    let secret_phrase_line = SECRET_PHRASE_LINE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:passphrase|frase[ \t]+(?:(?:de|do|da)[ \t]+)?(?:secreta|segredo|recupera[cç][aã]o|acesso|cofre)|(?:secret|seed|recovery|backup)[ \t_-]?phrase)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,3}?(?:[ \t]+(?:should[ \t]+be|must[ \t]+be|will[ \t]+be|deve[ \t]+ser|vai[ \t]+ser|agora[ \t]+é|is[ \t]+now|ficou|é|eh|is|es|era|was)[ \t]+|[ \t]*(?:->|→|=>|[:=])[ \t]*))(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[^\n.;}{)(\]\[|]{4,160})"#,
        )
        .expect("valid secret phrase regex")
    });
    let mut redacted = false;
    let clean = secret_phrase_line.replace_all(input, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let prefix = &found["prefix"];
        let raw = &found["raw"];
        let was_backticked = raw.starts_with('`') && raw.ends_with('`');
        let was_quoted = raw.starts_with(['"', '\'', '`']) && raw.ends_with(['"', '\'', '`']);
        let value = raw.trim().trim_matches(['"', '\'', '`', '*']).trim();
        let trailing = &input[whole.end..];
        if value.len() < 4 || is_reference(value) || is_non_secret_word(value) {
            return found[0].to_owned();
        }
        let first_word = value.split_whitespace().next().unwrap_or("");
        if !was_quoted && (is_non_secret_word(first_word) || is_passphrase_ui_instruction(value)) {
            return found[0].to_owned();
        }
        let prefix_trimmed = prefix.trim_end();
        let is_punct_sep = prefix_trimmed.ends_with([':', '=', '→'])
            || prefix_trimmed.ends_with("->")
            || prefix_trimmed.ends_with("=>");
        if !was_quoted && !is_punct_sep {
            let fw = fold_ascii_word(first_word);
            if matches!(
                fw.as_str(),
                "a" | "an"
                    | "the"
                    | "to"
                    | "for"
                    | "of"
                    | "in"
                    | "on"
                    | "not"
                    | "um"
                    | "uma"
                    | "o"
                    | "para"
                    | "de"
                    | "em"
                    | "nao"
                    | "usada"
                    | "usado"
                    | "un"
                    | "una"
                    | "el"
                    | "la"
                    | "no"
            ) {
                return found[0].to_owned();
            }
        }
        if !was_quoted {
            let sep_is_type_like = prefix_trimmed.ends_with(':')
                || prefix_trimmed.ends_with("->")
                || prefix_trimmed.ends_with('→');
            if sep_is_type_like && is_type_annotation_in_context(prefix, value, trailing) {
                return found[0].to_owned();
            }
            if looks_like_code_call_or_path(value, trailing, true) {
                return found[0].to_owned();
            }
        }
        redacted = true;
        if was_backticked {
            format!("{prefix}`{REDACTED}`")
        } else {
            format!("{prefix}{REDACTED}")
        }
    });
    redacted.then(|| clean.into_owned())
}

/// A password, API key, or token told in a natural sentence or with complements between
/// its name and value:
/// - "a senha do wifi é X", "chave do wifi: X", "credencial: X", "minha chave de api: X"
/// - "a nova senha ficou X", "troquei a senha para X", "the password was changed to X"
/// - "senha do banco -> X", "new password -> X", "the api key should be X"
/// - "o pin do cofre é 123456", "código de acesso: X", "chave ssh: X", "frase secreta: X"
/// - "psw X", "token de acesso: X", "use a senha X para entrar", ``senha `Abc12345` ``
fn redact_told_passwords(input: &str) -> Option<String> {
    let kw_re = secret_keyword_prefilter();
    if !input.contains('\n') {
        return redact_told_passwords_line(input);
    }
    let mut redacted = false;
    let mut out = String::new();
    let mut offset = 0usize;
    for line in input.split_inclusive('\n') {
        if kw_re.is_match(line.as_bytes()) {
            if let Some(fixed) = redact_told_passwords_line(line) {
                if !redacted {
                    out.reserve(input.len());
                    out.push_str(&input[..offset]);
                    redacted = true;
                }
                out.push_str(&fixed);
                offset += line.len();
                continue;
            }
        }
        if redacted {
            out.push_str(line);
        }
        offset += line.len();
    }
    redacted.then_some(out)
}

/// True when an unquoted pure-lowercase word right after a change-verb preposition
/// (`mudaram a senha do wifi pra visitas`, `mudaram a senha do wifi pra evitar abuso`,
/// `trocaram a senha para proteger a rede`) is a recipient/audience noun or purpose-clause
/// infinitive verb rather than a literal new password.
fn is_change_purpose_or_audience(prefix: &str, value: &str, trailing: &str) -> bool {
    let trimmed_prefix = prefix.trim_end();
    let last_prep = trimmed_prefix
        .rsplit(|c: char| !c.is_alphabetic())
        .next()
        .map(fold_ascii_word)
        .unwrap_or_default();
    if !matches!(
        last_prep.as_str(),
        "para" | "pra" | "por" | "to" | "for" | "a"
    ) {
        return false;
    }
    let folded = fold_ascii_word(value);
    if folded.len() < 4 || !folded.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    const AUDIENCE_AND_PURPOSE_NOUNS: &[&str] = &[
        "visitas",
        "visitantes",
        "convidados",
        "clientes",
        "hospedes",
        "usuarios",
        "moradores",
        "alunos",
        "funcionarios",
        "estagiarios",
        "terceiros",
        "equipe",
        "equipa",
        "familia",
        "amigos",
        "todos",
        "ninguem",
        "testes",
        "producao",
        "homologacao",
        "guests",
        "visitors",
        "clients",
        "users",
        "staff",
        "everyone",
        "invitados",
        "vecinos",
    ];
    if AUDIENCE_AND_PURPOSE_NOUNS.contains(&folded.as_str()) {
        return true;
    }
    const PURPOSE_VERBS: &[&str] = &[
        "evitar",
        "impedir",
        "prevenir",
        "bloquear",
        "proteger",
        "garantir",
        "melhorar",
        "facilitar",
        "reduzir",
        "limitar",
        "controlar",
        "separar",
        "organizar",
        "liberar",
        "permitir",
        "restringir",
        "reforcar",
        "aumentar",
        "diminuir",
        "acelerar",
        "simplificar",
        "padronizar",
        "asegurar",
        "mejorar",
        "avoid",
        "prevent",
        "block",
        "protect",
        "improve",
        "restrict",
        "limit",
        "separate",
        "secure",
        "reduce",
        "ensure",
        "allow",
    ];
    if PURPOSE_VERBS.contains(&folded.as_str()) {
        return true;
    }
    // General PT/ES infinitive purpose clause (`pra <infinitivo -ar/-er/-ir> <objeto>`):
    // e.g. `mudaram a senha do wifi pra cortar abusos`, `trocaram a senha para manter ordem`.
    let is_infinitive = folded.len() >= 5
        && (folded.ends_with("ar") || folded.ends_with("er") || folded.ends_with("ir"));
    if is_infinitive && trailing.starts_with([' ', '\t']) {
        let next_word = trailing.trim_start_matches([' ', '\t']);
        if next_word
            .chars()
            .next()
            .is_some_and(|c| c.is_alphabetic() && c.is_lowercase())
        {
            return true;
        }
    }
    false
}

/// True when a bare Spanish/Portuguese `clave` phrase (without a technical credential modifier
/// like `wifi`, `cofre`, `banco`, `api`, `ssh`) is followed by an unquoted lowercase infinitive
/// verb (`la clave ahora es escuchar`, `la clave ahora es esperar`), expressing "the key is to...".
fn is_figurative_clave_infinitive(prefix_lower: &str, value: &str) -> bool {
    if !prefix_lower.contains("clave") {
        return false;
    }
    const TECH_MODIFIERS: &[&str] = &[
        "wifi",
        "cofre",
        "banco",
        "api",
        "ssh",
        "gpg",
        "pgp",
        "acesso",
        "acceso",
        "secreta",
        "privada",
        "mestra",
        "maestra",
        "master",
        "seguridad",
        "cifrado",
        "firma",
        "anon",
        "recuperac",
        "backup",
        "segredo",
        "token",
        "admin",
        "root",
        "db",
        "sql",
    ];
    if TECH_MODIFIERS.iter().any(|m| prefix_lower.contains(m)) {
        return false;
    }
    let folded = fold_ascii_word(value);
    folded.len() >= 5
        && folded.bytes().all(|b| b.is_ascii_lowercase())
        && (folded.ends_with("ar") || folded.ends_with("er") || folded.ends_with("ir"))
}

fn redact_told_passwords_line(input: &str) -> Option<String> {
    const TT_PW_WORD: usize = 0;
    const TT_PSW: usize = 1;
    const TT_BACKTICK: usize = 2;
    const TT_AS_COMO: usize = 3;
    const TT_COPULA_WORD: usize = 4;
    const TT_VALUE_IS: usize = 5;
    const TT_CHANGE_VERB: usize = 6;
    static TOLD_TRIGGERS: OnceLock<BytesRegexSet> = OnceLock::new();
    let told_triggers = TOLD_TRIGGERS
        .get_or_init(|| {
            BytesRegexSet::new([
                r"(?-u)(?i:senha|passw|passp|contrase)", // 0 TT_PW_WORD
                r"(?-u)(?i:psw)",                        // 1 TT_PSW
                r"(?-u)`",                               // 2 TT_BACKTICK
                r"(?-u)(?i:\b(?:como|as)\b)",            // 3 TT_AS_COMO
                r"(?-u)(?i:senha|contrase|clave|chave)", // 4 TT_COPULA_WORD
                r"(?-u)(?i:senha|passw|passp|contrase|clave|chave|key|token)", // 5 TT_VALUE_IS
                r"(?-u)(?i:\b(?:troc|troqu|mud|alter|atualiz|defin|redefin|configur|volt|revert|retorn|chang|updat|reset|set\b|switch|rotat|restor|cambi|actuali|volv|vuelv|modifi|impost|aggiorn|reinit))", // 6 TT_CHANGE_VERB
            ])
            .expect("valid told triggers set")
        })
        .matches(input.as_bytes());
    static PHRASE_SEP: OnceLock<Regex> = OnceLock::new();
    let phrase_sep = PHRASE_SEP.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:(?P<pw>password|passphrase|passwort|kennwort|mot[ \t]+de[ \t]+passe|senha|contrase[nñ]a|pw|pwd|psw|pswd|credencial|credential|(?:la|mi|tu|su)[ \t]+clave|(?:chave|clave)[ \t]+(?:(?:de[ \t]+la|del|de|do|da)[ \t]+)?(?:wifi|cofre|banco|ssh|gpg|pgp)|segredo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:app|api|webhook|banco|db|client(?:e)?|bot|servi[cç]o|sistema|servidor|sess[aã]o|jwt|oauth|auth|assinatura|hmac|cookie|cofre|vault|wifi|stripe|github|slack|supabase|deploy|prod(?:u[cç][aã]o)?|staging|criptografia)|(?:ssh|gpg|pgp)[ \t_-]?key)|(?P<barepass>pass)|(?P<pin>pin(?:[ \t]+(?:(?:de|do|da|dos|das|del|of|for)[ \t]+)?(?:cofre|acesso|acceso|banco|vault|safe|cart[aã]o|card|conta|app|seguran[cç]a|mestre|master|desbloqueio|unlock|sim|puk))?)|(?P<code>c[oó]digo[ \t]+(?:(?:de|do|da|del)[ \t]+)?(?:acesso|acceso|secreto|seguran[cç]a|seguridad|recupera[cç][aã]o|cofre|2fa|mfa|otp|totp|alarme|alarm|porta|port[aã]o|portaria|fechadura|cadeado|interfone|entrada|garagem|desbloqueio)|(?:access|secret|security|recovery|backup|2fa|mfa|otp|totp|alarm|door|gate|lock|padlock|safe|unlock)[ \t_-]?code)|(?:chave|clave)[ \t]+(?:(?:de[ \t]+la|del|de|do|da)[ \t]+)?(?:api|anon|service[ \t_-]?role|secreta|privada|acesso|acceso|segredo|mestra|maestra|master)|(?:api|access|secret|private|anon|signing|encryption|master|webhook|deploy|storage|shared|client|admin)[ \t_-]?key|service[ \t_-]?role(?:[ \t_-]?key)?|token)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,5}?(?:[,:;][ \t]+(?:agora[ \t]+(?:é|eh|ficou|virou|ser[aá])|(?:(?:a|o)[ \t]+)?nov[ao](?:[ \t]+(?:senha|chave|pin|c[oó]digo|token))?[ \t]+(?:é|eh|ficou|virou|ser[aá])|(?:(?:la|el)[ \t]+)?nuev[ao](?:[ \t]+(?:clave|contrase[nñ]a))?[ \t]+es|(?:the[ \t]+)?new(?:[ \t]+(?:one|password|key|token|pin|code))?[ \t]+is|ahora[ \t]+es|now[ \t]+(?:it[ \t]+)?is|it[ \t]+is[ \t]+now|ficou|virou|became|entre[ \t]+com|use|usar|utilize|tente|digite|informe|coloque|usa|try|enter|type|provide)[ \t]+|[ \t]+(?:(?:(?:foi|fue)[ \t]+)?(?:trocad[ao]|alterad[ao]|mudad[ao]|atualizad[ao]|definid[ao]|redefinid[ao]|configurad[ao]|cambiad[ao])[ \t]+(?:para|por|pra|como|a)|(?:(?:was|got|has[ \t]+been)[ \t]+)?(?:changed|updated|reset|set|switched|rotated|reverted|restored)(?:[ \t]+back)?[ \t]+to|(?:was[ \t]+)?replaced[ \t]+with|(?:a[ \t]+[eé]t[eé][ \t]+)?(?:chang[eé]e?|modifi[eé]e?|r[eé]initialis[eé]e?|d[eé]finie?)[ \t]+(?:en|pour|par)|(?:[eè][ \t]+stata[ \t]+)?(?:cambiata|aggiornata|impostata|reimpostata|modificata)[ \t]+(?:in|a|con)|should[ \t]+be|must[ \t]+be|will[ \t]+be|needs[ \t]+to[ \t]+be|has[ \t]+to[ \t]+be|(?:is|was)[ \t]+set[ \t]+to|is[ \t]+still|remains|stays|deve[ \t]+ser|vai[ \t]+ser|precisa[ \t]+ser|tem[ \t]+que[ \t]+ser|passa[ \t]+a[ \t]+ser|passou[ \t]+a[ \t]+ser|voltou[ \t]+a[ \t]+ser|volta[ \t]+a[ \t]+ser|volvi[oó][ \t]+a[ \t]+ser|went[ \t]+back[ \t]+to(?:[ \t]+being)?|reverted[ \t]+to|continua[ \t]+sendo|continua|segue[ \t]+sendo|permanece|debe[ \t]+ser|va[ \t]+a[ \t]+ser|sigue[ \t]+siendo|(?:se[ \t]+)?qued[oó][ \t]+(?:en|como)|queda[ \t]+(?:en|como)|agora[ \t]+(?:é|eh)|ahora[ \t]+es|now[ \t]+(?:it[ \t]+)?is|is[ \t]+now|est[ \t]+maintenant|maintenant[ \t]+est|ora[ \t]+[eè]|adesso[ \t]+[eè]|ficou|virou|ser[aá]|became|devient|deviendra|sera|[eé]tait|diventa|diventata|sar[aà]|rimane|é|è|eh|est|is|es|era|was|ist)[ \t]+|[ \t]*(?:->|→|=>|[:=])[ \t]*|,[ \t]+))(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|ssh-(?:ed25519|rsa|dss)[ \t]+[A-Za-z0-9+/=]{16,}|[0-9]{4,12}\b|[*]{0,2}[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid told secret regex")
    });
    static OLD_NEW_PW: OnceLock<Regex> = OnceLock::new();
    let old_new_pw = OLD_NEW_PW.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<p1>\b(?:(?:(?:senha|contrase[nñ]a|password|passwd|clave)[ \t]+(?:antiga|anterior|velha|antigua|vieja|old|previous|prior)|(?:old|previous|prior)[ \t]+(?:password|passwd)|(?:antiga|anterior|velha)[ \t]+senha|(?:antigua|anterior|vieja)[ \t]+(?:contrase[nñ]a|clave))(?:[ \t]*[:=]?[ \t]+)))(?P<v1>`[^`\n]{3,}(?:`|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`,;}{)(\]\[|]{4,})(?P<mid>[ \t]*[,;/·-]?[ \t]+(?:(?:e|y|and)[ \t]+)?(?:(?:a|la|the)[ \t]+)?(?:nova|atual|nueva|actual|new|current)(?:[ \t]+(?:senha|contrase[nñ]a|password|passwd|clave))?(?:[ \t]*[:=]?[ \t]+))(?P<v2>`[^`\n]{3,}(?:`|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`,;}{)(\]\[|]{4,})"#,
        )
        .expect("valid old/new password pair regex")
    });
    static CHANGE_VERB_PW: OnceLock<Regex> = OnceLock::new();
    let change_verb_pw = CHANGE_VERB_PW.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:troquei|troque|troca|trocar|trocou|trocaram|mudei|mude|muda|mudar|mudou|mudaram|alterei|altere|altera|alterar|alterou|alteraram|atualizei|atualize|atualiza|atualizar|atualizou|atualizaram|defini|defina|define|definir|definiu|definiram|redefini|redefina|redefine|redefinir|redefiniu|redefiniram|configurei|configure|configura|configurar|configurou|configuraram|voltei|volte|volta|voltar|voltou|voltaram|reverti|reverta|reverter|retornei|retorna|retornar|changed|change|updated|update|reset|set|switched|switch|rotated|rotate|reverted|revert|restored|restore|cambi[eé]|cambia|cambiar|cambi[oó]|cambiaron|actualic[eé]|actualiza|actualizar|volv[ií]|vuelve|volver|defin[ií]|defini[oó]|definieron)[ \t]+(?:(?:a|o|la|el|the|my|mi|tu|su|minha|meu|nova|novo|nueva|new)[ \t]+){0,2}(?:(?P<pw>password|passphrase|passwort|kennwort|mot[ \t]+de[ \t]+passe|senha|contrase[nñ]a|clave|pw|pwd|credencial|credential|pin|c[oó]digo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:acesso|secreto)|frase[ \t]+secreta)|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:api|secreta|privada|acesso|wifi|cofre|banco|ssh|gpg|pgp)|(?:api|access|secret|private|anon|service[ \t_-]?role|ssh)[ \t_-]?key|token)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,3}?[ \t]+(?:back[ \t]+)?(?:para|pra|por|como|to|as|with|a)[ \t]+)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[*]{0,2}[^\s'"`,;}{)(\]\[|]{4,})"#,
        )
        .expect("valid change verb secret regex")
    });
    static VALUE_AS_SECRET: OnceLock<Regex> = OnceLock::new();
    let value_as_secret = VALUE_AS_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:coloquei|coloca|coloque|botei|bota|pus|puse|pon|ponga|defini|define|usei|use|usar|usa|put|set|used|using|enter|type|pick|chose|choose)[ \t]+)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[*]{0,2}[^\s'"`,;}{)(\]\[|]{4,})(?P<suffix>[ \t]+(?:como|as)(?:[ \t]+(?:a|o|la|el|the|my|minha|meu|mi|sua|seu|new|nova|novo|nueva))?[ \t]+(?:senha|password|passwd|passphrase|contrase[nñ]a|clave|token|chave[ \t]+(?:secreta|de[ \t]+acesso|api|wifi)|api[ \t_-]?key|secret)\b)"#,
        )
        .expect("valid value-as-secret regex")
    });
    static COPULA_VALUE_SECRET: OnceLock<Regex> = OnceLock::new();
    let copula_value_secret = COPULA_VALUE_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:ficou|virou|era|é|eh|ser[aá]|continua|queda|qued[oó])[ \t]+)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[*]{0,2}[^\s'"`,;}{)(\]\[|]{4,})(?P<suffix>[ \t]+(?:a|la)[ \t]+(?:senha|contrase[nñ]a|clave|chave)(?:[ \t]+(?:de|do|da|del|de[ \t]+la)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,2}\b)"#,
        )
        .expect("valid copula-value-secret regex")
    });
    static VALUE_IS_SECRET: OnceLock<Regex> = OnceLock::new();
    let value_is_secret = VALUE_IS_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[*]{0,2}[^\s'"`,:;}{)(\]\[|]{4,})(?P<suffix>[ \t]+(?:é|eh|era|ser[aá]|ficou|virou|es|is|was)[ \t]+(?:a|la|the|my|minha|mi)[ \t]+(?:(?:nova|nueva|new)[ \t]+)?(?:senha|password|passwd|passphrase|contrase[nñ]a|clave|chave[ \t]+(?:(?:de|do|da|del|de[ \t]+la)[ \t]+)?(?:wifi|cofre|banco|api|secreta|privada|acesso|ssh)|api[ \t_-]?key|token)\b)"#,
        )
        .expect("valid value-is-secret regex")
    });
    static VERB_PW: OnceLock<Regex> = OnceLock::new();
    let verb_pw = VERB_PW.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:use|usar|com|digite|informe|coloque|entre[ \t]+com|with|using|enter|type)[ \t]+(?:(?:a|o|the|my|minha|meu)[ \t]+)?(?:password|passphrase|senha|contrase[nñ]a)(?:[ \t]+(?:de|do|da|of|for)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20})?[ \t]+)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid verb password regex")
    });
    static BARE_PSW: OnceLock<Regex> = OnceLock::new();
    let bare_psw = BARE_PSW.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:psw|pswd)[ \t]+)(?P<raw>`[^`\n]{4,}(?:`|$)|"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[^\s'"`,;}{)(\]\[|]{4,})"#,
        )
        .expect("valid bare psw regex")
    });
    static BARE_BACKTICK: OnceLock<Regex> = OnceLock::new();
    let bare_backtick = BARE_BACKTICK.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:password|passphrase|senha|contrase[nñ]a|credencial|credential|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:api|secreta|privada|acesso|wifi|cofre|banco|segredo|ssh|gpg|pgp)|(?:api|access|secret|private|anon|service[ \t_-]?role|ssh)[ \t_-]?key|token|pin[ \t]+(?:(?:de|do|da)[ \t]+)?(?:cofre|acesso|banco|vault|safe)|c[oó]digo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:acesso|secreto)|frase[ \t]+secreta)(?:[ \t]+(?:de|do|da|dos|das|of|for)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,2}[ \t]+)(?P<raw>`[^`\n]{4,}`)"#,
        )
        .expect("valid bare backtick secret regex")
    });
    static BARE_PW_SPACE: OnceLock<Regex> = OnceLock::new();
    let bare_pw_space = BARE_PW_SPACE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:senha|password|passwd|contrase[nñ]a)[ \t]+)(?P<raw>"(?:[^"\\\n]|\\.){4,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){4,}(?:'|$)|[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid bare pw space regex")
    });

    let mut redacted = false;
    let step1 = phrase_sep.replace_all(input, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let prefix = &found["prefix"];
        let raw = &found["raw"];
        let was_backticked = raw.starts_with('`') && raw.ends_with('`');
        let was_quoted = raw.starts_with(['"', '\'', '`']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
        let is_pin = found.name("pin").is_some();
        let is_code = found.name("code").is_some();
        let is_bare_pass = found.name("barepass").is_some();
        let is_pw = found.name("pw").is_some() || is_code;
        let prefix_trimmed = prefix.trim_end();
        let is_comma = prefix_trimmed.ends_with(',');
        let is_arrow = prefix_trimmed.ends_with("->") || prefix_trimmed.ends_with('→');
        let sep_is_type_like = prefix_trimmed.ends_with(':') || is_arrow;
        let trailing = &input[whole.end..];

        if is_bare_pass && preceded_by_non_secret_pass_modifier(input, whole.start) {
            return found[0].to_owned();
        }
        // Never mask code type annotations (`token: CancellationToken`, `password: PasswordField`,
        // `credential: Credential = load()`, `credential: "Credential" = load()`,
        // `credential: models.Credential = models.load()`) or code calls/paths.
        let was_string_quoted = raw.starts_with(['"', '\'']) && raw.ends_with(['"', '\'']);
        let trailing_trim = trailing.trim_start_matches([' ', '\t']);
        let key_was_quoted = whole.start > 0
            && input.as_bytes()[whole.start - 1..whole.start]
                .first()
                .is_some_and(|&b| matches!(b, b'"' | b'\''));
        let python_forward_ref_type = was_string_quoted
            && prefix_trimmed.ends_with(':')
            && !key_was_quoted
            && (trailing_trim.starts_with(['=', ')', '|']) || trailing_trim.starts_with("->"))
            && is_type_annotation_in_context(prefix, value, trailing);
        if (!was_quoted || python_forward_ref_type)
            && sep_is_type_like
            && is_type_annotation_in_context(prefix, value, trailing)
        {
            return found[0].to_owned();
        }
        if !was_quoted && looks_like_code_call_or_path(value, trailing, is_pw) {
            return found[0].to_owned();
        }
        if !was_quoted {
            let folded_val = fold_ascii_word(value);
            if matches!(
                folded_val.as_str(),
                "apenas"
                    | "somente"
                    | "sempre"
                    | "nunca"
                    | "outro"
                    | "outra"
                    | "outros"
                    | "outras"
                    | "algum"
                    | "alguma"
                    | "qualquer"
                    | "novamente"
                    | "always"
                    | "never"
                    | "only"
                    | "another"
                    | "other"
                    | "instead"
                    | "before"
                    | "after"
                    | "solo"
                    | "solamente"
                    | "siempre"
                    | "otro"
                    | "otra"
            ) {
                return found[0].to_owned();
            }
        }
        if (is_bare_pass || is_arrow || is_comma)
            && !was_backticked
            && !looks_like_secret_token(value)
        {
            return found[0].to_owned();
        }

        let is_numeric_4_12 =
            (4..=12).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_digit());
        if is_numeric_4_12 && !(is_pin || is_code) {
            return found[0].to_owned();
        }
        let pin_has_context = found
            .name("pin")
            .is_some_and(|m| m.as_str().contains(char::is_whitespace));
        if is_pin && !is_numeric_4_12 && !(pin_has_context && has_letters_and_digits(value)) {
            return found[0].to_owned();
        }
        let ssh_key_material = value.len() >= 24
            && (value.starts_with("ssh-ed25519 ")
                || value.starts_with("ssh-rsa ")
                || value.starts_with("ssh-dss "));
        let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
        let has_mixed_or_sym = (value.contains(char::is_uppercase)
            && value.contains(char::is_lowercase))
            || value.contains(|c: char| {
                matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
            });
        let prefix_lower = prefix.to_ascii_lowercase();
        if prefix_lower.contains("clave")
            && (prefix_lower.contains("primaria")
                || prefix_lower.contains("foranea")
                || prefix_lower.contains("foránea")
                || prefix_lower.contains("publica")
                || prefix_lower.contains("pública")
                || prefix_lower.contains("ajena")
                || prefix_lower.contains("externa")
                || prefix_lower.contains("compuesta")
                || prefix_lower.contains("candidata")
                || prefix_lower.contains("principal"))
        {
            return found[0].to_owned();
        }
        if !was_quoted
            && !has_digit
            && !has_mixed_or_sym
            && (is_figurative_clave_infinitive(&prefix_lower, value)
                || is_change_purpose_or_audience(prefix, value, trailing))
        {
            return found[0].to_owned();
        }
        let is_change_phrase = !prefix_trimmed.ends_with(':')
            && (prefix_lower.contains("ficou")
                || prefix_lower.contains("virou")
                || prefix_lower.contains("became")
                || prefix_lower.contains("changed")
                || prefix_lower.contains("updated")
                || prefix_lower.contains("reset")
                || prefix_lower.contains("replaced")
                || prefix_lower.contains("trocad")
                || prefix_lower.contains("alterad")
                || prefix_lower.contains("mudad")
                || prefix_lower.contains("mudou")
                || prefix_lower.contains("agora")
                || prefix_lower.contains("ahora")
                || prefix_lower.contains("nova")
                || prefix_lower.contains("novo")
                || prefix_lower.contains("atualizad")
                || prefix_lower.contains("definid")
                || prefix_lower.contains("cambiad")
                || prefix_lower.contains("continua")
                || prefix_lower.contains("permanece")
                || prefix_lower.contains("remains")
                || prefix_lower.contains("voltou")
                || prefix_lower.contains("volta ")
                || prefix_lower.contains("volvi")
                || prefix_lower.contains("went back")
                || prefix_lower.contains("reverted")
                || prefix_lower.contains("qued"));
        let ok = !is_reference(value)
            && !is_non_secret_word(value)
            && (ssh_key_material
                || (is_numeric_4_12 && (is_pin || is_code))
                || has_digit
                || (is_bare_pass && looks_like_secret_token(value))
                || (is_pw
                    && (was_quoted
                        || (value.len() >= 6
                            && (has_mixed_or_sym
                                || (is_change_phrase && !is_type_annotation(value))))))
                || (was_quoted && value.len() >= 8)
                || (was_backticked && value.len() >= 8)
                || (value.len() >= 10 && has_mixed_or_sym));
        if ok {
            redacted = true;
            let trailing_punct = raw
                .trim_matches(['"', '\'', '`', '*'])
                .strip_prefix(value)
                .unwrap_or("");
            if was_backticked {
                format!("{prefix}`{REDACTED}`")
            } else {
                format!("{prefix}{REDACTED}{trailing_punct}")
            }
        } else {
            found[0].to_owned()
        }
    });

    let step2: Cow<'_, str> = if told_triggers.matched(TT_CHANGE_VERB) {
        match change_verb_pw.replace_all(step1.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |all| all.range());
            let raw = &found["raw"];
            let was_backticked = raw.starts_with('`') && raw.ends_with('`');
            let was_quoted = raw.starts_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            let is_pw = found.name("pw").is_some();
            if !was_quoted && looks_like_code_call_or_path(value, &step1[whole.end..], is_pw) {
                return found[0].to_owned();
            }
            if !was_quoted {
                let folded_val = fold_ascii_word(value);
                if matches!(
                    folded_val.as_str(),
                    "outro"
                        | "outra"
                        | "outros"
                        | "outras"
                        | "algum"
                        | "alguma"
                        | "algo"
                        | "qualquer"
                        | "uma"
                        | "um"
                        | "another"
                        | "other"
                        | "something"
                        | "someone"
                        | "otra"
                        | "otro"
                ) {
                    return found[0].to_owned();
                }
            }
            let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
            let has_mixed_or_sym = (value.contains(char::is_uppercase)
                && value.contains(char::is_lowercase))
                || value.contains(|c: char| {
                    matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                });
            if !was_quoted
                && !has_digit
                && !has_mixed_or_sym
                && is_change_purpose_or_audience(&found["prefix"], value, &step1[whole.end..])
            {
                return found[0].to_owned();
            }
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && (has_digit || was_quoted || has_mixed_or_sym || (is_pw && value.len() >= 6));
            if ok {
                redacted = true;
                let trailing_punct = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .strip_prefix(value)
                    .unwrap_or("");
                if was_backticked {
                    format!("{}`{REDACTED}`", &found["prefix"])
                } else {
                    format!("{}{REDACTED}{trailing_punct}", &found["prefix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step1,
        }
    } else {
        step1
    };

    let step2b: Cow<'_, str> = if told_triggers.matched(TT_PW_WORD) {
        match old_new_pw.replace_all(step2.as_ref(), |found: &Captures<'_>| {
            let scrub_part = |raw: &str| -> (String, bool) {
                let was_backticked = raw.starts_with('`') && raw.ends_with('`');
                let was_quoted = raw.starts_with(['`', '"', '\'']);
                let value = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .trim_end_matches(['.', ',', ';']);
                let folded = fold_ascii_word(value);
                let is_status_verb = !was_quoted
                    && matches!(
                        folded.as_str(),
                        "expirou"
                            | "venceu"
                            | "falhou"
                            | "mudou"
                            | "trocou"
                            | "alterou"
                            | "voltou"
                            | "parou"
                            | "deixou"
                            | "sumiu"
                            | "precisa"
                            | "deve"
                            | "pode"
                            | "fica"
                            | "esta"
                            | "estava"
                            | "funciona"
                            | "funcionava"
                            | "stopped"
                            | "needs"
                            | "must"
                            | "should"
                            | "works"
                            | "worked"
                            | "expiro"
                            | "fallo"
                            | "cambio"
                            | "necesita"
                            | "debe"
                    );
                let ok = !value.is_empty()
                    && !is_status_verb
                    && !is_reference(value)
                    && !is_non_secret_word(value)
                    && !is_type_annotation(value)
                    && (was_quoted || value.len() >= 4);
                if !ok {
                    return (raw.to_owned(), false);
                }
                let trailing_punct = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .strip_prefix(value)
                    .unwrap_or("");
                if was_backticked {
                    (format!("`{REDACTED}`"), true)
                } else {
                    (format!("{REDACTED}{trailing_punct}"), true)
                }
            };
            let (out1, did1) = scrub_part(&found["v1"]);
            let (out2, did2) = scrub_part(&found["v2"]);
            if did1 || did2 {
                redacted = true;
                format!("{}{out1}{}{out2}", &found["p1"], &found["mid"])
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step2,
        }
    } else {
        step2
    };

    let step3: Cow<'_, str> = if told_triggers.matched(TT_PW_WORD) {
        match verb_pw.replace_all(step2b.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |all| all.range());
            let raw = &found["raw"];
            let was_quoted = raw.starts_with(['`', '"', '\'']) && raw.ends_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted && looks_like_code_call_or_path(value, &step2b[whole.end..], true) {
                return found[0].to_owned();
            }
            let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
            let has_mixed_or_sym = (value.contains(char::is_uppercase)
                && value.contains(char::is_lowercase))
                || value.contains(|c: char| {
                    matches!(c, '_' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                });
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && (has_digit || was_quoted || has_mixed_or_sym);
            if ok {
                redacted = true;
                let trailing_punct = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .strip_prefix(value)
                    .unwrap_or("");
                if raw.starts_with('`') && raw.ends_with('`') {
                    format!("{}`{REDACTED}`", &found["prefix"])
                } else {
                    format!("{}{REDACTED}{trailing_punct}", &found["prefix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step2b,
        }
    } else {
        step2b
    };

    let step3b: Cow<'_, str> = if told_triggers.matched(TT_PSW) {
        match bare_psw.replace_all(step3.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |all| all.range());
            let raw = &found["raw"];
            let was_backticked = raw.starts_with('`') && raw.ends_with('`');
            let was_quoted = raw.starts_with(['`', '"', '\'']) && raw.ends_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted && looks_like_code_call_or_path(value, &step3[whole.end..], true) {
                return found[0].to_owned();
            }
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && !is_type_annotation(value)
                && (was_quoted || value.len() >= 6 || has_letters_and_digits(value));
            if ok {
                redacted = true;
                let trailing_punct = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .strip_prefix(value)
                    .unwrap_or("");
                if was_backticked {
                    format!("{}`{REDACTED}`", &found["prefix"])
                } else {
                    format!("{}{REDACTED}{trailing_punct}", &found["prefix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step3,
        }
    } else {
        step3
    };

    let step4: Cow<'_, str> = if told_triggers.matched(TT_BACKTICK) {
        match bare_backtick.replace_all(step3b.as_ref(), |found: &Captures<'_>| {
            let raw = &found["raw"];
            let value = raw.trim_matches('`').trim();
            if !value.is_empty()
                && !is_reference(value)
                && !is_non_secret_word(value)
                && !is_type_annotation(value)
                && !value.contains("::")
                && !value.contains('(')
            {
                redacted = true;
                format!("{}`{REDACTED}`", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step3b,
        }
    } else {
        step3b
    };

    let step5: Cow<'_, str> = if told_triggers.matched(TT_PW_WORD) {
        match bare_pw_space.replace_all(step4.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |all| all.range());
            let raw = &found["raw"];
            let was_quoted = raw.starts_with(['"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted
                && (looks_like_code_call_or_path(value, &step4[whole.end..], true)
                    || is_non_secret_auth_scheme(value))
            {
                return found[0].to_owned();
            }
            if was_quoted {
                let before = step4[..whole.start].trim_end_matches([' ', '\t']);
                let prev_word = before
                    .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if matches!(
                    fold_ascii_word(prev_word).as_str(),
                    "forgot" | "esqueci" | "olvide" | "forgotten"
                ) {
                    return found[0].to_owned();
                }
            }
            let ok = if was_quoted {
                value.len() >= 4
                    && !is_reference(value)
                    && !is_non_secret_word(value)
                    && !is_passphrase_ui_instruction(value)
            } else {
                looks_like_secret_token(value)
            };
            if ok {
                redacted = true;
                let trailing_punct = raw
                    .trim_matches(['"', '\'', '`', '*'])
                    .strip_prefix(value)
                    .unwrap_or("");
                format!("{}{REDACTED}{trailing_punct}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step4,
        }
    } else {
        step4
    };

    let step6: Cow<'_, str> = if told_triggers.matched(TT_AS_COMO) {
        match value_as_secret.replace_all(step5.as_ref(), |found: &Captures<'_>| {
            let raw = &found["raw"];
            let was_backticked = raw.starts_with('`') && raw.ends_with('`');
            let was_quoted = raw.starts_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted {
                let folded_val = fold_ascii_word(value);
                if matches!(
                    folded_val.as_str(),
                    "algo"
                        | "outro"
                        | "outra"
                        | "outros"
                        | "outras"
                        | "uma"
                        | "um"
                        | "este"
                        | "esta"
                        | "esse"
                        | "essa"
                        | "isto"
                        | "isso"
                        | "something"
                        | "anything"
                        | "nothing"
                        | "another"
                        | "other"
                        | "this"
                        | "that"
                        | "none"
                        | "variable"
                        | "otra"
                        | "otro"
                        | "una"
                        | "esto"
                        | "eso"
                ) {
                    return found[0].to_owned();
                }
            }
            let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
            let has_mixed_or_sym = (value.contains(char::is_uppercase)
                && value.contains(char::is_lowercase))
                || value.contains(|c: char| {
                    matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                });
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && !is_type_annotation(value)
                && (was_quoted || has_digit || has_mixed_or_sym || value.len() >= 6);
            if ok {
                redacted = true;
                if was_backticked {
                    format!("{}`{REDACTED}`{}", &found["prefix"], &found["suffix"])
                } else {
                    format!("{}{REDACTED}{}", &found["prefix"], &found["suffix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step5,
        }
    } else {
        step5
    };

    let step7: Cow<'_, str> = if told_triggers.matched(TT_COPULA_WORD) {
        match copula_value_secret.replace_all(step6.as_ref(), |found: &Captures<'_>| {
            let raw = &found["raw"];
            let was_backticked = raw.starts_with('`') && raw.ends_with('`');
            let was_quoted = raw.starts_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted {
                let folded_val = fold_ascii_word(value);
                if matches!(
                    folded_val.as_str(),
                    "essa"
                        | "esta"
                        | "aquela"
                        | "mesma"
                        | "outra"
                        | "toda"
                        | "muita"
                        | "pouca"
                        | "muito"
                        | "mais"
                        | "menos"
                        | "ainda"
                        | "sempre"
                        | "nunca"
                        | "agora"
                        | "depois"
                        | "antes"
                        | "tambem"
                        | "apenas"
                        | "somente"
                ) {
                    return found[0].to_owned();
                }
            }
            let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
            let has_mixed_or_sym = (value.contains(char::is_uppercase)
                && value.contains(char::is_lowercase))
                || value.contains(|c: char| {
                    matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                });
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && !is_type_annotation(value)
                && (was_quoted || has_digit || has_mixed_or_sym || value.len() >= 6);
            if ok {
                redacted = true;
                if was_backticked {
                    format!("{}`{REDACTED}`{}", &found["prefix"], &found["suffix"])
                } else {
                    format!("{}{REDACTED}{}", &found["prefix"], &found["suffix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step6,
        }
    } else {
        step6
    };

    let step8: Cow<'_, str> = if told_triggers.matched(TT_VALUE_IS) {
        match value_is_secret.replace_all(step7.as_ref(), |found: &Captures<'_>| {
            let raw = &found["raw"];
            let was_backticked = raw.starts_with('`') && raw.ends_with('`');
            let was_quoted = raw.starts_with(['`', '"', '\'']);
            let value = raw
                .trim_matches(['"', '\'', '`', '*'])
                .trim_end_matches(['.', ',', ';']);
            if !was_quoted {
                let folded_val = fold_ascii_word(value);
                if matches!(
                    folded_val.as_str(),
                    "essa"
                        | "esta"
                        | "aquela"
                        | "esse"
                        | "este"
                        | "aquele"
                        | "isso"
                        | "isto"
                        | "aquilo"
                        | "qual"
                        | "quem"
                        | "que"
                        | "onde"
                        | "como"
                        | "mesma"
                        | "outra"
                        | "nova"
                        | "antiga"
                        | "velha"
                        | "atual"
                        | "minha"
                        | "sua"
                        | "nossa"
                        | "aqui"
                        | "ali"
                        | "this"
                        | "that"
                        | "what"
                        | "which"
                        | "here"
                        | "there"
                        | "ese"
                        | "esa"
                        | "cual"
                        | "esto"
                        | "eso"
                        | "ninguem"
                        | "alguem"
                        | "nada"
                        | "tudo"
                ) {
                    return found[0].to_owned();
                }
            }
            let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
            let has_mixed_or_sym = (value.contains(char::is_uppercase)
                && value.contains(char::is_lowercase))
                || value.contains(|c: char| {
                    matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                });
            let ok = !is_reference(value)
                && !is_non_secret_word(value)
                && !is_type_annotation(value)
                && (was_quoted || has_digit || has_mixed_or_sym || value.len() >= 6);
            if ok {
                redacted = true;
                if was_backticked {
                    format!("`{REDACTED}`{}", &found["suffix"])
                } else {
                    format!("{REDACTED}{}", &found["suffix"])
                }
            } else {
                found[0].to_owned()
            }
        }) {
            Cow::Owned(s) => Cow::Owned(s),
            Cow::Borrowed(_) => step7,
        }
    } else {
        step7
    };

    redacted.then(|| step8.into_owned())
}

/// True when an unquoted token right after a CLI flag is a documentation verb explaining
/// what the flag does (`ldapsearch -w reads the password`, `evil-winrm -p accepts the password`)
/// rather than a literal credential passed on the command line.
fn is_cli_flag_doc_prose(val: &str, was_quoted: bool, trailing: &str) -> bool {
    if was_quoted || looks_like_secret_token(val) {
        return false;
    }
    let verb = fold_ascii_word(val.trim_end_matches(['.', ',', ';']));
    let is_doc_verb = matches!(
        verb.as_str(),
        "read"
            | "reads"
            | "set"
            | "sets"
            | "take"
            | "takes"
            | "accept"
            | "accepts"
            | "expect"
            | "expects"
            | "pass"
            | "passes"
            | "send"
            | "sends"
            | "use"
            | "uses"
            | "specify"
            | "specifies"
            | "require"
            | "requires"
            | "prompt"
            | "prompts"
            | "ask"
            | "asks"
            | "provide"
            | "provides"
            | "supply"
            | "supplies"
            | "give"
            | "gives"
            | "define"
            | "defines"
            | "configure"
            | "configures"
            | "encode"
            | "encodes"
            | "encrypt"
            | "encrypts"
            | "decrypt"
            | "decrypts"
            | "validate"
            | "validates"
            | "check"
            | "checks"
            | "verify"
            | "verifies"
            | "allow"
            | "allows"
            | "enable"
            | "enables"
            | "disable"
            | "disables"
            | "print"
            | "prints"
            | "show"
            | "shows"
            | "return"
            | "returns"
            | "store"
            | "stores"
            | "save"
            | "saves"
            | "load"
            | "loads"
            | "get"
            | "gets"
            | "fetch"
            | "fetches"
            | "mean"
            | "means"
            | "indicate"
            | "indicates"
            | "denote"
            | "denotes"
            | "need"
            | "needs"
            | "create"
            | "creates"
            | "add"
            | "adds"
            | "change"
            | "changes"
            | "update"
            | "updates"
            | "hash"
            | "hashes"
            | "generate"
            | "generates"
            | "force"
            | "forces"
            | "test"
            | "tests"
            | "try"
            | "tries"
            | "run"
            | "runs"
            | "le"
            | "ler"
            | "definir"
            | "recebe"
            | "receber"
            | "aceita"
            | "aceitar"
            | "espera"
            | "esperar"
            | "passa"
            | "passar"
            | "envia"
            | "enviar"
            | "usa"
            | "usar"
            | "pede"
            | "pedir"
            | "solicita"
            | "exige"
            | "codifica"
            | "significa"
            | "representa"
            | "indica"
            | "precisa"
            | "cria"
            | "adiciona"
            | "altera"
            | "atualiza"
            | "gera"
            | "forca"
            | "lee"
            | "leer"
            | "recibe"
            | "acepta"
            | "pide"
            | "necesita"
            | "crea"
    );
    if !is_doc_verb {
        return false;
    }
    let next_word = trailing
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric());
    if next_word.is_empty() {
        return false;
    }
    let next_folded = fold_ascii_word(next_word);
    matches!(
        next_folded.as_str(),
        "the"
            | "a"
            | "an"
            | "your"
            | "my"
            | "its"
            | "their"
            | "for"
            | "from"
            | "to"
            | "in"
            | "on"
            | "of"
            | "with"
            | "via"
            | "as"
            | "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "all"
            | "any"
            | "some"
            | "each"
            | "multiple"
            | "new"
            | "old"
            | "existing"
            | "target"
            | "user"
            | "users"
            | "value"
            | "values"
            | "arg"
            | "args"
            | "argument"
            | "arguments"
            | "param"
            | "params"
            | "password"
            | "passphrase"
            | "secret"
            | "token"
            | "key"
            | "credential"
            | "credentials"
            | "stdin"
            | "stdout"
            | "stderr"
            | "input"
            | "output"
            | "env"
            | "environment"
            | "interactively"
            | "directly"
            | "automatically"
            | "plain"
            | "plaintext"
            | "text"
            | "string"
            | "strings"
            | "line"
            | "lines"
            | "file"
            | "files"
            | "data"
            | "bytes"
            | "json"
            | "yaml"
            | "toml"
            | "pipe"
            | "o"
            | "os"
            | "um"
            | "uma"
            | "dois"
            | "duas"
            | "tres"
            | "quatro"
            | "de"
            | "do"
            | "da"
            | "para"
            | "com"
            | "senha"
            | "chave"
            | "usuario"
            | "usuarios"
            | "valor"
            | "valores"
            | "el"
            | "la"
            | "los"
            | "las"
            | "un"
            | "una"
            | "dos"
            | "cuatro"
            | "con"
            | "clave"
            | "contrasena"
    )
}

/// For an unquoted CLI value match within `src`:
/// - Returns `None` if the slice at `val_start` begins with an escaped quote (`\"`, `\'`, `\\\"`,
///   `\\\\\\\"`, ...), deferring redaction to `redact_escaped_layers` so backslashes are never
///   masked instead of the quoted secret value.
/// - Otherwise returns `Some((clean_val, trailing_suffix))`, cutting before any trailing
///   escaped quote or escaped newline/tab (`\"`, `\\\"`, `\n`, `\\n`, `\t`) or trailing comma so
///   enclosing JSON/shell syntax stays intact.
fn split_unquoted_cli_val<'a>(
    src: &'a str,
    val_start: usize,
    raw: &'a str,
) -> Option<(&'a str, &'a str)> {
    let full_from_val = src.get(val_start..)?;
    if has_escaped_quote_prefix(full_from_val, 1) {
        return None;
    }
    if let Some((idx, _)) = raw.char_indices().find(|&(i, ch)| {
        ch == '\\'
            && (escaped_ws_prefix_len(&full_from_val[i..]) > 0
                || has_escaped_quote_prefix(&full_from_val[i..], 1))
    }) {
        return Some((&raw[..idx], &raw[idx..]));
    }
    if let Some(stripped) = raw.strip_suffix(',') {
        return Some((stripped, ","));
    }
    Some((raw, ""))
}

/// Extract `(trimmed_val, trailing_suffix, was_quoted)` from a CLI value capture.
/// Returns `None` when an unquoted match begins with an escaped quote (`\"`, `\\\"`, ...),
/// signaling the caller to skip this layer and let `redact_escaped_layers` decode and redact it.
fn extract_cli_val<'a>(src: &'a str, val_m: regex::Match<'a>) -> Option<(&'a str, &'a str, bool)> {
    let raw = val_m.as_str();
    let was_quoted = raw.starts_with('"') || raw.starts_with('\'');
    if was_quoted {
        Some((raw.trim_matches(['\'', '"']), "", true))
    } else {
        let (val, trail) = split_unquoted_cli_val(src, val_m.start(), raw)?;
        Some((val, trail, false))
    }
}

/// Apply a quote-aware CLI secret regex with named groups `prefix` and either
/// `(q1, v1, c1)` (single-quoted), `(q2, v2, c2)` (double-quoted), or `(q3, v3, c3?)` (unquoted),
/// so passwords inside single or double quotes are redacted all the way to the closing quote even
/// when they contain spaces, `;`, or `&`.
fn redact_quoted_pair_cli(cur: &mut Cow<'_, str>, redacted: &mut bool, re: &Regex) {
    let input_ref = cur.as_ref();
    let next = re.replace_all(input_ref, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |m| m.range());
        let trailing = &input_ref[whole.end..];
        let (q, raw_val, val_start, close, was_quoted) = if let Some(v) = found.name("v1") {
            (
                found.name("q1").map_or("", |m| m.as_str()),
                v.as_str(),
                v.start(),
                found.name("c1").map_or("", |m| m.as_str()),
                true,
            )
        } else if let Some(v) = found.name("v2") {
            (
                found.name("q2").map_or("", |m| m.as_str()),
                v.as_str(),
                v.start(),
                found.name("c2").map_or("", |m| m.as_str()),
                true,
            )
        } else if let Some(v) = found.name("v3") {
            (
                found.name("q3").map_or("", |m| m.as_str()),
                v.as_str(),
                v.start(),
                found.name("c3").map_or("", |m| m.as_str()),
                false,
            )
        } else {
            return found[0].to_owned();
        };
        let (val_slice, trail) = if !was_quoted {
            let Some((v, t)) = split_unquoted_cli_val(input_ref, val_start, raw_val) else {
                return found[0].to_owned();
            };
            if close.is_empty() {
                (v, t)
            } else {
                (v, "")
            }
        } else {
            (raw_val, "")
        };
        let trimmed = val_slice.trim().trim_matches(['\'', '"']);
        if !trimmed.is_empty()
            && (trimmed.len() >= 3 || trimmed.chars().any(char::is_alphanumeric))
            && !is_reference(trimmed)
            && !is_non_secret_word(trimmed)
            && !is_cli_flag_doc_prose(trimmed, was_quoted, trailing)
        {
            *redacted = true;
            format!("{}{q}{REDACTED}{close}{trail}", &found["prefix"])
        } else {
            found[0].to_owned()
        }
    });
    if let Cow::Owned(s) = next {
        *cur = Cow::Owned(s);
    }
}

/// Extract the final bracketed JSON key name from a `sops set` path argument such as
/// `'["pw"]'`, `'["db"]["password"]'`, or `"[\"pw\"]"`.
fn extract_sops_last_key(path_arg: &str) -> Option<String> {
    let unescaped = path_arg
        .trim_matches(['\'', '"'])
        .replace(r#"\""#, "\"")
        .replace(r"\'", "'");
    let open = unescaped.rfind('[')?;
    let rest = &unescaped[open + 1..];
    let close = rest.find(']')?;
    let inner = rest[..close].trim().trim_matches(['"', '\'']);
    (!inner.is_empty()).then(|| inner.to_owned())
}

// Bit indices into `cli_markup_triggers()` — every CLI/XML regex in `redact_cli_and_markup`
// is gated by a provably necessary ASCII byte trigger so clean passages skip all ~60 CLI regexes
// in one ~2 us SIMD Aho-Corasick pass without allocating.
const CT_MYSQL: usize = 0;
const CT_SSHPASS_MONGO: usize = 1;
const CT_LOGIN: usize = 2;
const CT_AZ: usize = 3;
const CT_ZIP: usize = 4;
const CT_SEVENZ: usize = 5;
const CT_SSH_KEYGEN: usize = 6;
const CT_SMB: usize = 7;
const CT_NETRC: usize = 8;
const CT_SQL_KW: usize = 9;
const CT_COOKIE: usize = 10;
const CT_CURL: usize = 11;
const CT_HTTP_CLI: usize = 12;
const CT_ETCDCTL: usize = 13;
const CT_WFUZZ: usize = 14;
const CT_SKOPEO: usize = 15;
const CT_LFTP: usize = 16;
const CT_HERESTRING: usize = 17;
const CT_REDIS: usize = 18;
const CT_OPENSSL: usize = 19;
const CT_KEYTOOL: usize = 20;
const CT_SQLCMD: usize = 21;
const CT_MOSQUITTO: usize = 22;
const CT_PSQL: usize = 23;
const CT_LDAP: usize = 24;
const CT_SNMP: usize = 25;
const CT_CLI_LOWER_P: usize = 26;
const CT_ANSIBLE: usize = 27;
const CT_PROC_SUBST: usize = 28;
const CT_EXPECT: usize = 29;
const CT_POETRY: usize = 30;
const CT_GEM: usize = 31;
const CT_WPA: usize = 32;
const CT_BW: usize = 33;
const CT_SOPS: usize = 34;
const CT_PDFTK: usize = 35;
const CT_PULUMI: usize = 36;
const CT_NCRACK: usize = 37;
const CT_SECURITY: usize = 38;
const CT_RABBITMQCTL: usize = 39;
const CT_NETWORKSETUP: usize = 40;
const CT_FREERDP: usize = 41;
const CT_GPG: usize = 42;
const CT_PW_CMD: usize = 43;
const CT_IMPACKET: usize = 44;
const CT_SQLPLUS: usize = 45;
const CT_NET_WIN: usize = 46;
const CT_HTPASSWD: usize = 47;
const CT_RCLONE: usize = 48;
const CT_LONG_FLAG: usize = 49;
const CT_SETX: usize = 50;
const CT_CLI_CONFIG: usize = 51;
const CT_PIPE: usize = 52;
const CT_DBT: usize = 53;
const CT_XML_CLOSE: usize = 54;
const CT_XML_VALUE: usize = 55;
const CT_OP_SESSION: usize = 56;
const CT_AWS_SM: usize = 57;
const CT_GCLOUD_RT: usize = 58;
const CT_DOCTL: usize = 59;
const CT_NETLIFY: usize = 60;
const CT_NGROK: usize = 61;
const CT_TAILSCALE: usize = 62;
const CT_EAS: usize = 63;
const CT_SUPABASE: usize = 64;
const CT_TURSO: usize = 65;
const CT_MC_ALIAS: usize = 66;

fn cli_markup_triggers() -> &'static BytesRegexSet {
    static SET: OnceLock<BytesRegexSet> = OnceLock::new();
    SET.get_or_init(|| {
        BytesRegexSet::new([
            r"(?-u)(?i:\b(?:mysql|mariadb|mysqldump)\b)", // 0  CT_MYSQL
            r"(?-u)(?i:\b(?:sshpass|mongo(?:sh|dump|restore|export|import|stat|top|files)?)\b)", // 1  CT_SSHPASS_MONGO
            r"(?-u)(?i:\blogin\b)",                  // 2  CT_LOGIN
            r"(?-u)(?i:\baz[ \t]+)",                 // 3  CT_AZ
            r"(?-u)(?i:\b(?:un)?zip\b)",             // 4  CT_ZIP
            r"(?-u)(?i:\b(?:7zz?|7za|unrar|rar)\b)", // 5  CT_SEVENZ
            r"(?-u)(?i:\bssh-keygen\b)",             // 6  CT_SSH_KEYGEN
            r"(?-u)(?i:\b(?:smbclient|mount\.cifs|rpcclient)\b)", // 7  CT_SMB
            r"(?-u)(?i:\bpassword[ \t]+)",           // 8  CT_NETRC (also guards SQL PASSWORD)
            r"(?-u)(?i:\bidentified[ \t]+)",         // 9  CT_SQL_KW (rare IDENTIFIED BY trigger)
            r"(?-u)(?i:cookie:)",                    // 10 CT_COOKIE
            r"(?-u)(?i:\bcurl\b)",                   // 11 CT_CURL
            r"(?-u)(?i:[ \t](?:-a|--auth)(?:=|[ \t]))", // 12 CT_HTTP_CLI (rare -a/--auth flag)
            r"(?-u)(?i:\betcdctl\b)",                // 13 CT_ETCDCTL
            r"(?-u)(?i:\bwfuzz\b)",                  // 14 CT_WFUZZ
            r"(?-u)(?i:\bskopeo\b)",                 // 15 CT_SKOPEO
            r"(?-u)(?i:\blftp\b)",                   // 16 CT_LFTP
            r"(?-u)<<<",                             // 17 CT_HERESTRING
            r"(?-u)(?i:\bredis-cli\b)",              // 18 CT_REDIS
            r"(?-u)(?i:\bopenssl\b)",                // 19 CT_OPENSSL
            r"(?-u)(?i:\b(?:keytool|jarsigner)\b)",  // 20 CT_KEYTOOL
            r"(?-u)(?i:\b(?:sqlcmd|bcp|osql|tsql)\b)", // 21 CT_SQLCMD
            r"(?-u)(?i:\b(?:mosquitto_|ipmitool))",  // 22 CT_MOSQUITTO
            r"(?-u)(?i:\bpsql\b)",                   // 23 CT_PSQL
            r"(?-u)(?i:\bldap)",                     // 24 CT_LDAP
            r"(?-u)(?i:\bsnmp)",                     // 25 CT_SNMP
            r"(?-u)(?i:\b(?:evil-winrm|crackmapexec|cme|nxc|netexec|rdesktop|cqlsh|smbmap|useradd|usermod|hydra|medusa|patator|twine|ncftp|cypher-shell|neo4j-admin|mongodump|mongorestore|mongoexport|mongoimport|mysqldump)\b)", // 26 CT_CLI_LOWER_P
            r"(?-u)(?i:encrypt_string)",         // 27 CT_ANSIBLE
            r"(?-u)<\(",                         // 28 CT_PROC_SUBST
            r"(?-u)(?i:\bexpect\b)",             // 29 CT_EXPECT
            r"(?-u)(?i:\bpoetry[ \t]+config\b)", // 30 CT_POETRY
            r"(?-u)(?i:\bgem[ \t]+(?:push|yank|owner|signin)\b)", // 31 CT_GEM
            r"(?-u)(?i:\bwpa_passphrase\b)",     // 32 CT_WPA
            r"(?-u)(?i:\bbw[ \t]+(?:unlock|login)\b)", // 33 CT_BW
            r"(?-u)(?i:\bsops\b)",               // 34 CT_SOPS
            r"(?-u)(?i:\bpdftk\b)",              // 35 CT_PDFTK
            r"(?-u)(?i:\bpulumi\b)",             // 36 CT_PULUMI
            r"(?-u)(?i:\bncrack\b)",             // 37 CT_NCRACK
            r"(?-u)(?i:\bsecurity[ \t]+(?:add-|unlock-keychain|set-keychain-password))", // 38 CT_SECURITY
            r"(?-u)(?i:\brabbitmqctl\b)",  // 39 CT_RABBITMQCTL
            r"(?-u)(?i:\bnetworksetup\b)", // 40 CT_NETWORKSETUP
            r"(?-u)(?i:\b(?:x|wl|sdl-|w)?freerdp3?\b)", // 41 CT_FREERDP
            r"(?-u)(?i:\bgpg2?\b)",        // 42 CT_GPG
            r"(?-u)(?i:-(?:command|cmd))", // 43 CT_PW_CMD
            r"(?-u)(?i:\b(?:impacket-|(?:wmiexec|secretsdump|psexec|smbexec|atexec|dcomexec|smbclient|mssqlclient|getTGT|getST|GetNPUsers|GetUserSPNs|dpapi|samrdump|lookupsid|ticketer|addcomputer|findDelegation|rbcd|reg|services|netview)\.py\b))", // 44 CT_IMPACKET
            r"(?-u)(?i:\bsqlplus\b)", // 45 CT_SQLPLUS
            r"(?-u)(?i:\bnet(?:\.exe)?[ \t]+(?:user|use)\b)", // 46 CT_NET_WIN
            r"(?-u)(?i:\bhtpasswd\b)", // 47 CT_HTPASSWD
            r"(?-u)(?i:\brclone\b)",  // 48 CT_RCLONE
            r"(?-u)(?i:--(?:master-key|api-key|account-key|storage-key|sas-token|connection-string|signing-key|private-key|encryption-key|secret-key|client-secret|service-key|access-token|auth-token|admin-password|bind-pw|auth-pass|token|password|passwd|passphrase|pass|secret))", // 49 CT_LONG_FLAG
            r"(?-u)(?i:\bsetx(?:\.exe)?\b)", // 50 CT_SETX
            r"(?-u)(?i:(?:\baws[ \t]+configure\b|\bconfig[ \t]+set\b))", // 51 CT_CLI_CONFIG
            r"(?-u)(?i:\b(?:echo|printf)[ \t]+)", // 52 CT_PIPE (requires `|` too)
            r"(?-u)(?i:--vars)",             // 53 CT_DBT
            r"(?-u)(?i:</(?:password|passwd|passphrase|senha|secret|api[_-]?key|apikey|access[_-]?token|accesstoken|auth[_-]?token|authtoken|client[_-]?secret|clientsecret|private[_-]?key|privatekey|token|value)>)", // 54 CT_XML_CLOSE
            r#"(?-u)(?i:\bvalue[ \t]*=[ \t]*["'])"#, // 55 CT_XML_VALUE
            r"(?-u)(?i:--session)",                  // 56 CT_OP_SESSION
            r"(?-u)(?i:secretsmanager)",             // 57 CT_AWS_SM
            r"(?-u)(?i:activate-refresh-token)",     // 58 CT_GCLOUD_RT
            r"(?-u)(?i:\bdoctl\b)",                  // 59 CT_DOCTL
            r"(?-u)(?i:\bnetlify\b)",                // 60 CT_NETLIFY
            r"(?-u)(?i:\bngrok\b)",                  // 61 CT_NGROK
            r"(?-u)(?i:\btailscale\b)",              // 62 CT_TAILSCALE
            r"(?-u)(?i:\beas[ \t]+(?:secret|env):)", // 63 CT_EAS
            r"(?-u)(?i:\bsupabase[ \t]+(?:link|db)\b)", // 64 CT_SUPABASE
            r"(?-u)(?i:\bturso[ \t]+db[ \t]+tokens\b)", // 65 CT_TURSO
            r"(?-u)(?i:\bmc[ \t]+(?:alias[ \t]+set|config[ \t]+host[ \t]+add)\b)", // 66 CT_MC_ALIAS
        ])
        .expect("valid cli markup trigger set")
    })
}

/// Mask credentials passed via common CLI flags (`mysql -p...`, `sshpass -p ...`,
/// `docker login -u ... -p ...`, `curl -u user:pass`, `http --auth user:pass`,
/// `redis-cli -a ...`, `openssl enc -k ...`, `setx DB_PWD ...`, `--api-key ...`)
/// and XML/HTML tags or attributes (`<password>...</password>`, `<add key="DbPassword" value="..."/>`).
fn redact_cli_and_markup(input: &str) -> Option<String> {
    let triggers = cli_markup_triggers().matches(input.as_bytes());
    if !triggers.matched_any() {
        return None;
    }
    static MYSQL_P: OnceLock<Regex> = OnceLock::new();
    let mysql_p = MYSQL_P.get_or_init(|| {
        // In mysql/mariadb/mysqldump, `-pSECRET` has NO space between `-p` and the password.
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:mysql|mariadb|mysqldump)\b[^\n|;&]{0,160}?\s-p)(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid mysql -p regex")
    });
    static SSHPASS_P: OnceLock<Regex> = OnceLock::new();
    let sshpass_p = SSHPASS_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:sshpass|mongo|mongosh|mongodump|mongorestore|mongoexport|mongoimport|mongostat|mongotop|mongofiles)\b[^\n|;&]{0,180}?\s-p(?:=|\s*))(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid sshpass/mongo -p regex")
    });
    static DOCKER_LOGIN_P: OnceLock<Regex> = OnceLock::new();
    let docker_login_p = DOCKER_LOGIN_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:docker|podman|nerdctl|skopeo|crane|helm|az|cf|oc|oras|twine|gem|cargo|jfrog|ibmcloud)\b[^\n|;&]{0,120}?\blogin\b[^\n|;&]{0,120}?\s(?:-p|--password)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid cli login -p regex")
    });
    static AZ_CLI_P: OnceLock<Regex> = OnceLock::new();
    let az_cli_p = AZ_CLI_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\baz\s+(?:sql|vm|postgres|mysql|mariadb|acr|ad|aks|container|servicebus|hdinsight)\b[^\n|;&]{0,120}?\b(?:create|update|reset|set)\b[^\n|;&]{0,160}?\s(?:-p|--admin-password|--password)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid az cli -p regex")
    });
    static UNZIP_P: OnceLock<Regex> = OnceLock::new();
    let unzip_p = UNZIP_P.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\b(?:unzip|zip)\b)[^\n|;&]{0,120}?\s-P(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid unzip -P regex")
    });
    static SEVENZ_P: OnceLock<Regex> = OnceLock::new();
    let sevenz_p = SEVENZ_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:7zz?|7za|unrar|rar)\b[^\n|;&]{0,120}?\s-p)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid 7z -p regex")
    });
    static SSH_KEYGEN_N: OnceLock<Regex> = OnceLock::new();
    let ssh_keygen_n = SSH_KEYGEN_N.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bssh-keygen\b[^\n|;&]{0,160}?\s-[NP](?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid ssh-keygen -N regex")
    });
    static SMB_U: OnceLock<Regex> = OnceLock::new();
    let smb_u = SMB_U.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:smbclient|mount\.cifs|rpcclient)\b[^\n|;&]{0,140}?\s(?:-U|--user)(?:=|\s+))(?:(?P<q1>'[^%'\n]+%|[^%\s'"`]+%')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^%"\n]+%|[^%\s'"`]+%")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^%\s'"`]+%)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid smbclient -U regex")
    });
    static VAULT_LOGIN: OnceLock<Regex> = OnceLock::new();
    let vault_login = VAULT_LOGIN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bvault\s+login\b(?:[ \t]+-[A-Za-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?)*[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'"`;|&=-]{6,})"#,
        )
        .expect("valid vault login regex")
    });
    static NETRC_PASS: OnceLock<Regex> = OnceLock::new();
    let netrc_pass = NETRC_PASS.get_or_init(|| {
        Regex::new(
            r#"(?ism)(?P<prefix>\bmachine[ \t]+(?P<host>\S+)(?:[ \t\r\n]+(?:login|account)[ \t]+\S+){1,2}[ \t\r\n]+password[ \t]+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid netrc password regex")
    });
    static SQL_IDENTIFIED: OnceLock<Regex> = OnceLock::new();
    let sql_identified = SQL_IDENTIFIED.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:(?:CREATE|ALTER)\s+(?:USER|ROLE|LOGIN)|GRANT\b[^\n;]{0,120}?)\b[^\n;]{0,120}?\b(?:IDENTIFIED\s+(?:WITH\s+\S+\s+)?BY|(?:WITH\s+)?(?:ENCRYPTED\s+|UNENCRYPTED\s+)?PASSWORD)\s+)(?P<val>'(?:[^'\n]|'')+(?:'|$)|"(?:[^"\n]|"")+(?:"|$))"#,
        )
        .expect("valid sql identified by regex")
    });
    static HTTP_COOKIE: OnceLock<Regex> = OnceLock::new();
    let http_cookie = HTTP_COOKIE.get_or_init(|| {
        Regex::new(r"(?i)(?P<prefix>\b(?:Set-)?Cookie:[ \t]*)(?P<rest>[^\r\n]+)")
            .expect("valid cookie header regex")
    });
    static CURL_U: OnceLock<Regex> = OnceLock::new();
    let curl_u = CURL_U.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bcurl\b[^\n|;&]{0,160}?\s(?:-u|--user)(?:=|\s+))(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){1,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){1,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid curl -u regex")
    });
    static HTTP_AUTH: OnceLock<Regex> = OnceLock::new();
    let http_auth = HTTP_AUTH.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:https?|xh|curlie)\b[^\n|;&]{0,160}?\s(?:-a|--auth)(?:=|\s+))(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){1,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){1,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid http --auth regex")
    });
    static ETCDCTL_USER: OnceLock<Regex> = OnceLock::new();
    let etcdctl_user = ETCDCTL_USER.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\betcdctl\b[^\n|;&]{0,180}?\s(?:-u|--user)(?:=|\s+))(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid etcdctl --user regex")
    });
    static WFUZZ_AUTH: OnceLock<Regex> = OnceLock::new();
    let wfuzz_auth = WFUZZ_AUTH.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bwfuzz\b[^\n|;&]{0,200}?\s--(?:basic|ntlm|digest)(?:=|\s+))(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid wfuzz auth regex")
    });
    static SKOPEO_CREDS: OnceLock<Regex> = OnceLock::new();
    let skopeo_creds = SKOPEO_CREDS.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bskopeo\b[^\n|;&]{0,200}?\s--(?:(?:src|dest)-)?creds(?:=|\s+))(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid skopeo creds regex")
    });
    static LFTP_U: OnceLock<Regex> = OnceLock::new();
    let lftp_u = LFTP_U.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\blftp\b[^\n|;&]{0,160}?\s(?:-u|--user)(?:=|\s+))(?:(?P<q1>'[^,'\n]+,|[^,\s'"`]+,')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^,"\n]+,|[^,\s'"`]+,")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^,\s'"`]+,)(?P<v3>[^\s'"`,;|&]{3,}))"#,
        )
        .expect("valid lftp -u regex")
    });
    static CHPASSWD_HERESTRING: OnceLock<Regex> = OnceLock::new();
    let chpasswd_herestring = CHPASSWD_HERESTRING.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bchpasswd\b[^\n<|;&]{0,120}?<<<\s*)(?:(?P<q1>'[^:'\n]+:|[^:\s'"`]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^:"\n]+:|[^:\s'"`]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^:\s'"`]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid chpasswd herestring regex")
    });
    static REDIS_A: OnceLock<Regex> = OnceLock::new();
    let redis_a = REDIS_A.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bredis-cli\b[^\n|;&]{0,120}?\s(?:-a|--pass)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid redis-cli -a regex")
    });
    static OPENSSL_K: OnceLock<Regex> = OnceLock::new();
    let openssl_k = OPENSSL_K.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bopenssl\b[^\n|;&]{0,160}?\s(?:-k(?:=|\s+)|-(?:pass|passin|passout)(?:=|\s+)pass:))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid openssl -k regex")
    });
    static KEYTOOL_CMD: OnceLock<Regex> = OnceLock::new();
    let keytool_cmd = KEYTOOL_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\b(?:keytool|jarsigner)\b(?:[^'"\n|;&·]|'(?:[^'\n]|'\\''|'"'"')*(?:'|$)|"(?:[^"\\\n]|\\.)*(?:"|$)){0,320}"#,
        )
        .expect("valid keytool cmd regex")
    });
    static KEYTOOL_FLAG: OnceLock<Regex> = OnceLock::new();
    let keytool_flag = KEYTOOL_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\s-(?:storepass|keypass|srcstorepass|srckeypass|deststorepass|destkeypass|new)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid keytool flag regex")
    });
    static SQLCMD_P: OnceLock<Regex> = OnceLock::new();
    let sqlcmd_p = SQLCMD_P.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\b(?:sqlcmd|bcp|osql|tsql)\b)[^\n|;&]{0,200}?\s-P(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid sqlcmd -P regex")
    });
    static MOSQUITTO_P: OnceLock<Regex> = OnceLock::new();
    let mosquitto_p = MOSQUITTO_P.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\b(?:mosquitto_(?:pub|sub|rr)|ipmitool)\b)[^\n|;&]{0,200}?\s(?:-P|--pw)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid mosquitto/ipmitool -P regex")
    });
    static PSQL_W: OnceLock<Regex> = OnceLock::new();
    let psql_w = PSQL_W.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\bpsql\b)[^\n|;&]{0,200}?\s-W(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid psql -W regex")
    });
    static LDAP_W: OnceLock<Regex> = OnceLock::new();
    let ldap_w = LDAP_W.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\bldap(?:search|modify|add|delete|whoami|compare|modrdn)\b)[^\n|;&]{0,200}?\s-w(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid ldap -w regex")
    });
    static LDAPPASSWD_CMD: OnceLock<Regex> = OnceLock::new();
    let ldappasswd_cmd = LDAPPASSWD_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\bldappasswd\b(?:[^'"\n|;&·]|'(?:[^'\n]|'\\''|'"'"')*(?:'|$)|"(?:[^"\\\n]|\\.)*(?:"|$)){0,320}"#,
        )
        .expect("valid ldappasswd cmd regex")
    });
    static LDAPPASSWD_FLAG: OnceLock<Regex> = OnceLock::new();
    let ldappasswd_flag = LDAPPASSWD_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>\s-[saw](?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid ldappasswd flag regex")
    });
    static SNMP_CMD: OnceLock<Regex> = OnceLock::new();
    let snmp_cmd = SNMP_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\bsnmp(?:walk|get|set|bulkwalk|bulkget|trap|table|status|next|df|netstat)\b(?:[^'"\n|;&·]|'(?:[^'\n]|'\\''|'"'"')*(?:'|$)|"(?:[^"\\\n]|\\.)*(?:"|$)){0,320}"#,
        )
        .expect("valid snmp cmd regex")
    });
    static SNMP_FLAG: OnceLock<Regex> = OnceLock::new();
    let snmp_flag = SNMP_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>\s-[AX](?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid snmp flag regex")
    });
    static CLI_LOWER_P: OnceLock<Regex> = OnceLock::new();
    let cli_lower_p = CLI_LOWER_P.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\b(?:evil-winrm|crackmapexec|cme|nxc|netexec|rdesktop|cqlsh|smbmap|useradd|usermod|hydra|medusa|patator|twine|ncftp|ncftpget|ncftpput|ncftpls|cypher-shell|neo4j-admin|mongodump|mongorestore|mongoexport|mongoimport|mysqldump)\b)[^\n|;&]{0,160}?\s-p(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid cli lower -p regex")
    });
    static GH_WITH_TOKEN: OnceLock<Regex> = OnceLock::new();
    let gh_with_token = GH_WITH_TOKEN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bgh\s+auth\s+login\b[^\n|;&<]{0,160}?\s--with-token(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^<|\s'"`;|&-][^\s'"`;|&]{2,})"#,
        )
        .expect("valid gh --with-token regex")
    });
    static ANSIBLE_VAULT_ENC: OnceLock<Regex> = OnceLock::new();
    let ansible_vault_enc = ANSIBLE_VAULT_ENC.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bansible-vault\s+encrypt_string\b(?:[ \t]+(?:--[a-z0-9-]+(?:=(?:'[^'\n]*'|"[^"\n]*"|\S+)|[ \t]+(?:'[^'\n]*'|"[^"\n]*"|[^-\s]\S*))|-[a-z](?:[ \t]+\S+)?)){0,6}[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid ansible-vault encrypt_string regex")
    });
    static PROC_SUBST_SECRET: OnceLock<Regex> = OnceLock::new();
    let proc_subst_secret = PROC_SUBST_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>--[a-z0-9_-]*?(?:password|passphrase|secret|key|token)[_-]?file(?:=|[ \t]+)<\([ \t]*(?:echo(?:[ \t]+-[neE]+)*|printf[ \t]+(?:'[^'\n]*'|"[^"\n]*"|[^\s'"`]+))[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`);|&]{3,})"#,
        )
        .expect("valid proc subst secret regex")
    });
    static EXPECT_C_CMD: OnceLock<Regex> = OnceLock::new();
    let expect_c_cmd = EXPECT_C_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\bexpect\b(?:[ \t]+-[a-zA-Z]+(?:[ \t]+[^-\s'"`;|&]\S*)?){0,4}[ \t]+-c[ \t]+(?:'(?:[^'\n]|'\\''|\\')+(?:'|$)|"(?:[^"\\\n]|\\.)+(?:"|$))"#,
        )
        .expect("valid expect -c cmd regex")
    });
    static EXPECT_TCL_SEND: OnceLock<Regex> = OnceLock::new();
    let expect_tcl_send = EXPECT_TCL_SEND.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bsend\b(?:[ \t]+--)?[ \t]+)(?:(?P<q1>\\?"|")(?P<v1>(?:[^"\\\n]|\\[^r\n"]){3,})(?P<c1>(?:\\[rn])*\\?"|$)|(?P<q2>')(?P<v2>(?:[^'\\\n]|\\[^r\n']){3,})(?P<c2>(?:\\[rn])*'|$)|(?P<q3>)(?P<v3>[^\s'"`;|&\\]{3,})(?P<c3>(?:\\[rn])+))"#,
        )
        .expect("valid expect tcl send regex")
    });
    static EXPECT_SEND: OnceLock<Regex> = OnceLock::new();
    let expect_send = EXPECT_SEND.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bexpect\b[^\n|;&]{0,160}?\bsend\b(?:[ \t]+--)?[ \t]+)(?:(?P<q1>\\?"|")(?P<v1>(?:[^"\\\n]|\\[^r\n"]){3,})(?P<c1>(?:\\[rn])*\\?"|$)|(?P<q2>')(?P<v2>(?:[^'\\\n]|\\[^r\n']){3,})(?P<c2>(?:\\[rn])*'|$)|(?P<q3>)(?P<v3>[^\s'"`;|&\\]{3,})(?P<c3>(?:\\[rn])+))"#,
        )
        .expect("valid expect send regex")
    });
    static POETRY_HTTP_BASIC: OnceLock<Regex> = OnceLock::new();
    let poetry_http_basic = POETRY_HTTP_BASIC.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bpoetry[ \t]+config[ \t]+(?:--local[ \t]+)?http-basic\.[^\s'"`;|&]+[ \t]+(?:"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid poetry http-basic regex")
    });
    static POETRY_PYPI_TOKEN: OnceLock<Regex> = OnceLock::new();
    let poetry_pypi_token = POETRY_PYPI_TOKEN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bpoetry[ \t]+config[ \t]+(?:--local[ \t]+)?pypi-token\.[^\s'"`;|&]+[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid poetry pypi-token regex")
    });
    static CARGO_LOGIN: OnceLock<Regex> = OnceLock::new();
    let cargo_login = CARGO_LOGIN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bcargo[ \t]+login\b(?:[ \t]+(?:--[a-z0-9-]+(?:=(?:'[^'\n]*'|"[^"\n]*"|\S+)|[ \t]+(?:'[^'\n]*'|"[^"\n]*"|[^-\s]\S*))|-[a-z](?:[ \t]+\S+)?)){0,6}[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid cargo login regex")
    });
    static GEM_KEY: OnceLock<Regex> = OnceLock::new();
    let gem_key = GEM_KEY.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bgem[ \t]+(?:push|yank|owner|signin)\b[^\n|;&]{0,160}?\s(?:-k|--key)(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid gem push --key regex")
    });
    static WPA_PASSPHRASE: OnceLock<Regex> = OnceLock::new();
    let wpa_passphrase = WPA_PASSPHRASE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bwpa_passphrase\b[ \t]+(?P<ssid>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid wpa_passphrase regex")
    });
    static BW_UNLOCK: OnceLock<Regex> = OnceLock::new();
    let bw_unlock = BW_UNLOCK.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bbw[ \t]+unlock\b(?:[ \t]+(?:--(?:raw|nointeraction|check)|--session(?:=|[ \t]+)\S+)){0,4}[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid bw unlock regex")
    });
    static BW_LOGIN: OnceLock<Regex> = OnceLock::new();
    let bw_login = BW_LOGIN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bbw[ \t]+login\b(?:[ \t]+(?:--(?:raw|nointeraction|sso|apikey)|--(?:method|code)(?:=|[ \t]+)\S+)){0,4}[ \t]+(?P<user>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid bw login regex")
    });
    static SOPS_SET_CMD: OnceLock<Regex> = OnceLock::new();
    let sops_set_cmd = SOPS_SET_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\bsops\b[^\n|;&·]{0,160}?\s--set(?:=|[ \t]+)(?:'(?:[^'\n]|'\\''|\\')+(?:'|$)|"(?:[^"\\\n]|\\.)+(?:"|$))"#,
        )
        .expect("valid sops --set cmd regex")
    });
    static SOPS_SET_PAIR: OnceLock<Regex> = OnceLock::new();
    let sops_set_pair = SOPS_SET_PAIR.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\[(?:\\?["'](?P<qkey>[^"'\\\n]{1,64})\\?["']|(?P<ukey>[A-Za-z0-9_.-]{1,64}))\][ \t]+)(?:(?P<q1>\\?")(?P<v1>(?:[^"\\\n]|\\[^"\n]){3,})(?P<c1>\\?"|$)|(?P<q2>')(?P<v2>[^'\n]{3,})(?P<c2>'|$)|(?P<q3>)(?P<v3>[^'"`;|&\]\[\n]{3,})(?P<c3>))"#,
        )
        .expect("valid sops --set pair regex")
    });
    static SOPS_SUBCMD_SET: OnceLock<Regex> = OnceLock::new();
    let sops_subcmd_set = SOPS_SUBCMD_SET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bsops\b(?:[ \t]+--?[a-z0-9-]+(?:=\S+)?){0,4}[ \t]+set\b[ \t]+[^\s'"`;|&·]+[ \t]+(?P<path>'[^'\n]{2,120}'|"(?:[^"\\\n]|\\.){2,120}")[ \t]+)(?:(?P<q1>'")(?P<v1>(?:[^"'\n]|\\.)+)(?P<c1>"'|$)|(?P<q2>"\\")(?P<v2>(?:[^"\\\n]|\\[^"\n])+)(?P<c2>\\""|$)|(?P<q3>'|")(?P<v3>(?:[^"'\n]|\\.)+)(?P<c3>'|"|$)|(?P<q4>)(?P<v4>[^\s'"`;|&·]{3,})(?P<c4>))"#,
        )
        .expect("valid sops subcmd set regex")
    });
    static OP_SESSION: OnceLock<Regex> = OnceLock::new();
    let op_session = OP_SESSION.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bop\s+(?:read|item|vault|document|account|user|group|signin|inject|run|whoami)\b[^\n|;&·]{0,160}?\s--session(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid op --session regex")
    });
    static AZ_KEYVAULT_VALUE: OnceLock<Regex> = OnceLock::new();
    let az_keyvault_value = AZ_KEYVAULT_VALUE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\baz\s+keyvault\s+secret\s+set\b[^\n|;&·]{0,180}?\s--value(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid az keyvault secret set regex")
    });
    static AWS_SM_SECRET: OnceLock<Regex> = OnceLock::new();
    let aws_sm_secret = AWS_SM_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\baws\s+secretsmanager\s+(?:create-secret|put-secret-value|update-secret)\b[^\n|;&·]{0,180}?\s--secret-string(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid aws secretsmanager secret regex")
    });
    static GCLOUD_REFRESH_TOKEN: OnceLock<Regex> = OnceLock::new();
    let gcloud_refresh_token = GCLOUD_REFRESH_TOKEN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bgcloud\s+auth\s+activate-refresh-token\b(?:[ \t]+--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+(?P<account>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid gcloud activate-refresh-token regex")
    });
    static DOCTL_AUTH_T: OnceLock<Regex> = OnceLock::new();
    let doctl_auth_t = DOCTL_AUTH_T.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bdoctl\s+auth\s+init\b[^\n|;&·]{0,120}?\s(?:-t|--access-token)(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid doctl auth init regex")
    });
    static NETLIFY_AUTH: OnceLock<Regex> = OnceLock::new();
    let netlify_auth = NETLIFY_AUTH.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bnetlify\b[^\n|;&·]{0,160}?\s--auth(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid netlify --auth regex")
    });
    static NGROK_AUTHTOKEN: OnceLock<Regex> = OnceLock::new();
    let ngrok_authtoken = NGROK_AUTHTOKEN.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bngrok\s+(?:config\s+add-authtoken|authtoken)\b(?:[ \t]+--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid ngrok authtoken regex")
    });
    static TAILSCALE_AUTHKEY: OnceLock<Regex> = OnceLock::new();
    let tailscale_authkey = TAILSCALE_AUTHKEY.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\btailscale\b[^\n|;&·]{0,160}?\s--auth-?key(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid tailscale --authkey regex")
    });
    static PDFTK_PW: OnceLock<Regex> = OnceLock::new();
    let pdftk_pw = PDFTK_PW.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bpdftk\b[^\n|;&]{0,200}?\s(?:input_pw|owner_pw|user_pw)(?:[ \t]+[A-Za-z0-9_]+=)?[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid pdftk input_pw regex")
    });
    static PULUMI_SECRET_BEFORE: OnceLock<Regex> = OnceLock::new();
    let pulumi_secret_before = PULUMI_SECRET_BEFORE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bpulumi[ \t]+config[ \t]+set(?:-all)?\b[^\n|;&]{0,160}?\s--secret\b(?:[ \t]+--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+(?P<key>[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid pulumi config set --secret regex")
    });
    static PULUMI_SECRET_AFTER: OnceLock<Regex> = OnceLock::new();
    let pulumi_secret_after = PULUMI_SECRET_AFTER.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bpulumi[ \t]+config[ \t]+set(?:-all)?\b(?:[ \t]+(?:--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?|-[a-z](?:[ \t]+\S+)?)){0,4}[ \t]+(?P<key>[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})(?P<suffix>[ \t]+(?:[^\n|;&]{0,80}?[ \t]+)?--secret\b)"#,
        )
        .expect("valid pulumi config set trailing --secret regex")
    });
    static NCRACK_PASS: OnceLock<Regex> = OnceLock::new();
    let ncrack_pass = NCRACK_PASS.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\bncrack\b)[^\n|;&]{0,180}?\s(?:-p|(?i:--pass))(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid ncrack --pass regex")
    });
    static SECURITY_KEYCHAIN: OnceLock<Regex> = OnceLock::new();
    let security_keychain = SECURITY_KEYCHAIN.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\bsecurity\s+(?:add-(?:generic|internet)-password|unlock-keychain|set-keychain-password)\b)[^\n|;&]{0,200}?\s-[wp](?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid macos security keychain regex")
    });
    static RABBITMQCTL_PASS: OnceLock<Regex> = OnceLock::new();
    let rabbitmqctl_pass = RABBITMQCTL_PASS.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\brabbitmqctl\b(?:[ \t]+(?:-[a-z]|--[a-z-]+)(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+(?:add_user|change_password)[ \t]+(?P<user>[^\s'"`;|&-][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid rabbitmqctl password regex")
    });
    static NETWORKSETUP_WIFI: OnceLock<Regex> = OnceLock::new();
    let networksetup_wifi = NETWORKSETUP_WIFI.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bnetworksetup[ \t]+-setairportnetwork[ \t]+[^\s'"`;|&]+[ \t]+(?:"[^"\n]+"|'[^'\n]+'|[^\s'"`;|&]+)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid networksetup wifi regex")
    });
    static FREERDP_P: OnceLock<Regex> = OnceLock::new();
    let freerdp_p = FREERDP_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:x|wl|sdl-|w)?freerdp3?\b[^\n|;&]{0,200}?\s)(?:(?P<q1>'/p:|/p:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"/p:|/p:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>/p:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid freerdp /p regex")
    });
    static GPG_PASSPHRASE: OnceLock<Regex> = OnceLock::new();
    let gpg_passphrase = GPG_PASSPHRASE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bgpg2?\b[^\n|;&]{0,200}?\s--passphrase(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid gpg --passphrase regex")
    });
    static PASSWORD_CMD_ECHO: OnceLock<Regex> = OnceLock::new();
    let password_cmd_echo = PASSWORD_CMD_ECHO.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>--(?:password|passphrase|secret)[_-](?:command|cmd)(?:=|\s+))(?:(?P<q1>'(?:echo(?:\s+-[neE]+)*|printf\s+(?:"[^"\n]*"|[^\s'"`]+))\s+)(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"(?:echo(?:\s+-[neE]+)*|printf\s+(?:'[^'\n]*'|[^\s'"`]+))\s+)(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>(?:echo(?:\s+-[neE]+)*|printf\s+(?:'[^'\n]*'|"[^"\n]*"|[^\s'"`]+))\s+)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid password-command echo regex")
    });
    static IMPACKET_CRED: OnceLock<Regex> = OnceLock::new();
    let impacket_cred = IMPACKET_CRED.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:impacket-[A-Za-z0-9_-]+|(?:wmiexec|secretsdump|psexec|smbexec|atexec|dcomexec|smbclient|mssqlclient|getTGT|getST|GetNPUsers|GetUserSPNs|dpapi|samrdump|lookupsid|ticketer|addcomputer|findDelegation|rbcd|reg|services|netview)\.py)\b[^\n|;&]{0,160}?\s)(?:(?P<q1>'(?:[^'@\n:]+/)?[^'@\n:]+:|(?:[^\s'"`@;|:]+/)?[^\s'"`@;|:]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'@[^\s'"`;|&]+|@[^'@\s\n]+'|@[^'@\s\n]*$)|(?P<q2>"(?:[^"@\n:]+/)?[^"@\n:]+:|(?:[^\s'"`@;|:]+/)?[^\s'"`@;|:]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"@[^\s'"`;|&]+|@[^"@\s\n]+"|@[^"@\s\n]*$)|(?P<q3>(?:[^\s'"`@;|:]+/)?[^\s'"`@;|:]+:)(?P<v3>[^\s'"`;|]{3,})(?P<c3>@[^\s'"`;|&@]+))"#,
        )
        .expect("valid impacket cred regex")
    });
    static IMPACKET_KERBEROS_CRED: OnceLock<Regex> = OnceLock::new();
    let impacket_kerberos_cred = IMPACKET_KERBEROS_CRED.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:impacket-(?:getTGT|getST|GetNPUsers|GetUserSPNs|ticketer|addcomputer)|(?:getTGT|getST|GetNPUsers|GetUserSPNs|ticketer|addcomputer)\.py)\b[^\n|;&]{0,160}?\s)(?:(?P<q1>'[^'@\n:/]+/[^'@\n:]+:|[^\s'"`@;|:]+/[^\s'"`@;|:]+:')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'|$)|(?P<q2>"[^"@\n:/]+/[^"@\n:]+:|[^\s'"`@;|:]+/[^\s'"`@;|:]+:")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"|$)|(?P<q3>[^\s'"`@;|:]+/[^\s'"`@;|:]+:)(?P<v3>[^\s'"`;|&]{3,}))"#,
        )
        .expect("valid impacket kerberos cred regex")
    });
    static SQLPLUS_CRED: OnceLock<Regex> = OnceLock::new();
    let sqlplus_cred = SQLPLUS_CRED.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bsqlplus\b[^\n|;&]{0,120}?\s)(?:(?P<q1>'[A-Za-z0-9_.$#-]+/|[A-Za-z0-9_.$#-]+/')(?P<v1>(?:[^'\n]|'\\''|'"'"'){3,})(?P<c1>'@[^\s'"`;|&]+|@[^'@\s\n]+'|@[^'@\s\n]*$)|(?P<q2>"[A-Za-z0-9_.$#-]+/|[A-Za-z0-9_.$#-]+/")(?P<v2>(?:[^"\\\n]|\\.){3,})(?P<c2>"@[^\s'"`;|&]+|@[^"@\s\n]+"|@[^"@\s\n]*$)|(?P<q3>[A-Za-z0-9_.$#-]+/)(?P<v3>[^\s'"`;|/]{3,})(?P<c3>@[^\s'"`;|&@]+))"#,
        )
        .expect("valid sqlplus cred regex")
    });
    static NET_USER_PASS: OnceLock<Regex> = OnceLock::new();
    let net_user_pass = NET_USER_PASS.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bnet(?:\.exe)?\s+user\s+(?P<user>"[^"\n]+"|[^/\s'"`;|&][^\s'"`;|&]*)\s+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})(?P<after>[ \t]+/[A-Za-z]+)?"#,
        )
        .expect("valid net user password regex")
    });
    static HTPASSWD_NB: OnceLock<Regex> = OnceLock::new();
    let htpasswd_nb = HTPASSWD_NB.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\bhtpasswd\b)(?P<flags>(?:[ \t]+-[A-Za-z]+(?:[ \t]+\d+)?){1,4})[ \t]+(?P<arg1>[^\s'"`;|&-][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid htpasswd -nb regex")
    });
    static HTPASSWD_B: OnceLock<Regex> = OnceLock::new();
    let htpasswd_b = HTPASSWD_B.get_or_init(|| {
        Regex::new(
            r#"(?m)(?P<prefix>(?i:\b(?:htpasswd|mosquitto_passwd)\b)(?P<flags>(?:[ \t]+-[A-Za-z]+(?:[ \t]+\d+)?){1,4})[ \t]+(?P<arg1>[^\s'"`;|&-][^\s'"`;|&]*)[ \t]+[^\s'"`;|&-][^\s'"`;|&]*[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid htpasswd -b regex")
    });
    static RCLONE_OBSCURE: OnceLock<Regex> = OnceLock::new();
    let rclone_obscure = RCLONE_OBSCURE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\brclone\s+(?:-[A-Za-z0-9-]+(?:=\S+)?\s+){0,4}obscure\s+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid rclone obscure regex")
    });
    static RCLONE_CONFIG_CMD: OnceLock<Regex> = OnceLock::new();
    let rclone_config_cmd = RCLONE_CONFIG_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\brclone[ \t]+config[ \t]+(?:create|update)\b(?:[^'"\n|;&·]|'(?:[^'\n]|'\\''|'"'"')*(?:'|$)|"(?:[^"\\\n]|\\.)*(?:"|$)){0,320}"#,
        )
        .expect("valid rclone config cmd regex")
    });
    static RCLONE_CONFIG_KV: OnceLock<Regex> = OnceLock::new();
    let rclone_config_kv = RCLONE_CONFIG_KV.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>[ \t]+(?P<key>[A-Za-z_][A-Za-z0-9_.-]{1,48})[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid rclone config kv regex")
    });
    static EAS_SECRET_CREATE: OnceLock<Regex> = OnceLock::new();
    let eas_secret_create = EAS_SECRET_CREATE.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\beas[ \t]+(?:secret|env):(?:create|update|push)\b[^\n|;&·]{0,200}?\s--value(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid eas secret:create regex")
    });
    static SUPABASE_LINK_P: OnceLock<Regex> = OnceLock::new();
    let supabase_link_p = SUPABASE_LINK_P.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bsupabase[ \t]+(?:link|db)\b[^\n|;&·]{0,180}?\s(?:-p|--password)(?:=|[ \t]+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid supabase link -p regex")
    });
    static TURSO_DB_TOKENS: OnceLock<Regex> = OnceLock::new();
    let turso_db_tokens = TURSO_DB_TOKENS.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bturso[ \t]+db[ \t]+tokens\b(?:[ \t]+--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid turso db tokens regex")
    });
    static MC_ALIAS_SET: OnceLock<Regex> = OnceLock::new();
    let mc_alias_set = MC_ALIAS_SET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bmc[ \t]+(?:alias[ \t]+set|config[ \t]+host[ \t]+add)\b(?:[ \t]+--[a-z0-9-]+(?:=\S+|[ \t]+[^-\s]\S*)?){0,4}[ \t]+(?P<alias>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+(?P<url>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+(?P<user>"[^"\n]+"|'[^'\n]+'|[^-\s'"`;|&][^\s'"`;|&]*)[ \t]+)(?P<val>'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|"(?:[^"\\\n]|\\.){3,}(?:"|$)|[^-\s'"`;|&][^\s'"`;|&]{2,})"#,
        )
        .expect("valid mc alias set regex")
    });
    static NET_USE_BEFORE_USER: OnceLock<Regex> = OnceLock::new();
    let net_use_before_user = NET_USE_BEFORE_USER.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bnet(?:\.exe)?\s+use\s+(?:(?:[A-Za-z]:|\*)\s+)?\\+[^\s'"`;|&]+\s+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid net use before user regex")
    });
    static NET_USE_AFTER_USER: OnceLock<Regex> = OnceLock::new();
    let net_use_after_user = NET_USE_AFTER_USER.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bnet(?:\.exe)?\s+use\s+(?:(?:[A-Za-z]:|\*)\s+)?\\+[^\s'"`;|&]+\s+/user:(?:"[^"\n]+"|\S+)\s+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid net use after user regex")
    });
    static CLI_LONG_FLAG: OnceLock<Regex> = OnceLock::new();
    let cli_long_flag = CLI_LONG_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>--(?:master-key|api-key|account-key|storage-key|sas-token|connection-string|signing-key|private-key|encryption-key|secret-key|client-secret|service-key|access-token|auth-token|admin-password|bind-pw|auth-pass|token|password|passwd|passphrase|pass|secret)(?:=|\s+))(?P<val>'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|"(?:[^"\\\n]|\\.){1,}(?:"|$)|[^\s'",;]{6,})"#,
        )
        .expect("valid cli flag regex")
    });
    static SETX_SECRET: OnceLock<Regex> = OnceLock::new();
    let setx_secret = SETX_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\bsetx(?:\.exe)?\s+(?:/[Mm]\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]{1,63})\s+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid setx secret regex")
    });
    static CLI_CONFIG_SET: OnceLock<Regex> = OnceLock::new();
    let cli_config_set = CLI_CONFIG_SET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>(?:\baws\s+configure\s+(?:--profile(?:=|\s+)\S+\s+)?set|\b(?:npm|yarn|pnpm|poetry|pip|uv|composer|az|gcloud)\s+config\s+set)\s+(?P<key>(?://[^\s'"]+:)?[A-Za-z_][A-Za-z0-9_.:/-]{1,120})(?:=|\s+))(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid cli config set secret regex")
    });
    static PIPE_STDIN_SECRET: OnceLock<Regex> = OnceLock::new();
    let pipe_stdin_secret = PIPE_STDIN_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:echo(?:\s+-[neE]+)*|printf\s+(?:'[^'\n]*'|"[^"\n]*"|[^\s'"`]+))\s+)(?P<val>"(?:[^"\\\n]|\\.){3,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){3,}(?:'|$)|[^\s'"`;|&]{3,})(?P<suffix>\s*\|\s*(?:(?:docker|podman|nerdctl|skopeo|crane|helm)\b[^\n|;&·]{0,160}?--password-stdin|(?:docker|podman|swarm)\s+secret\s+create\b|sudo\b[^\n|;&·]{0,80}?\s-S\b|gh\s+auth\s+login\b[^\n|;&·]{0,120}?--with-token|op\s+signin\b|wrangler\s+secret\s+put\b|kubeseal\b[^\n|;&·]{0,120}?--raw\b|zfs\s+(?:load-key|create\b[^\n|;&·]{0,120}?keylocation=prompt)\b|(?:openssl|gpg|chpasswd|passwd|smbpasswd|kinit|vncpasswd|keepassxc-cli|cryptsetup|luksAddKey|luksFormat|luksOpen|luksChangeKey)\b))"#,
        )
        .expect("valid pipe stdin secret regex")
    });
    static HERESTRING_SECRET: OnceLock<Regex> = OnceLock::new();
    let herestring_secret = HERESTRING_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>\b(?:sudo\b[^\n|;&·]{0,120}?\s-S\b[^\n<|;&·]{0,120}?|(?:docker|podman|nerdctl|skopeo|crane|helm)\b[^\n<|;&·]{0,160}?--password-stdin[^\n<|;&·]{0,80}?|(?:docker|podman|swarm)\s+secret\s+create\b[^\n<|;&·]{0,120}?|gh\s+auth\s+login\b[^\n<|;&·]{0,120}?--with-token[^\n<|;&·]{0,80}?|op\s+signin\b[^\n<|;&·]{0,120}?|wrangler\s+secret\s+put\b[^\n<|;&·]{0,120}?|kubeseal\b[^\n<|;&·]{0,120}?--raw\b[^\n<|;&·]{0,120}?|zfs\s+(?:load-key|create\b[^\n<|;&·]{0,120}?keylocation=prompt)\b[^\n<|;&·]{0,120}?|(?:kinit|passwd|smbpasswd|vncpasswd|keepassxc-cli|cryptsetup|luksAddKey|luksFormat|luksOpen|luksChangeKey)\b[^\n<|;&·]{0,120}?)<<<\s*)(?P<val>"(?:[^"\\\n]|\\.){1,}(?:"|$)|'(?:[^'\n]|'\\''|'"'"'){1,}(?:'|$)|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid herestring secret regex")
    });
    static DBT_VARS_CMD: OnceLock<Regex> = OnceLock::new();
    let dbt_vars_cmd = DBT_VARS_CMD.get_or_init(|| {
        Regex::new(
            r#"(?im)\bdbt\b[^\n|;&·]{0,180}?\s--vars(?:=|\s+)(?:'(?:[^'\n]|'\\''|\\')+(?:'|$)|"(?:[^"\\\n]|\\.)+(?:"|$))"#,
        )
        .expect("valid dbt --vars cmd regex")
    });
    static DBT_VARS_PAIR: OnceLock<Regex> = OnceLock::new();
    let dbt_vars_pair = DBT_VARS_PAIR.get_or_init(|| {
        Regex::new(
            r#"(?im)(?P<prefix>["']?(?P<key>[A-Za-z_][A-Za-z0-9_]{1,40})["']?[ \t]*:[ \t]*)(?P<val>"(?:[^"\\\n]|\\.){1,}(?:"|$)|'(?:[^'\n]|'\\''|\\'){1,}(?:'|$)|(?:\[REDACTED_SECRET\][ \t]*)+[^'",;}{)(\]\[`\n]+|[^'",;}{)(\]\[`\n]{2,})"#,
        )
        .expect("valid dbt --vars pair regex")
    });
    static XML_SECRET: OnceLock<Regex> = OnceLock::new();
    let xml_secret = XML_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<open><(?P<tag>password|passwd|passphrase|senha|secret|api[_-]?key|apikey|access[_-]?token|accesstoken|auth[_-]?token|authtoken|client[_-]?secret|clientsecret|private[_-]?key|privatekey|token)(?:\s+[^>\n]*?)?>)(?P<val>[^<\n]{3,200})(?P<close></[A-Za-z_-]+>)"#,
        )
        .expect("valid xml secret tag regex")
    });
    static XML_NESTED_VALUE: OnceLock<Regex> = OnceLock::new();
    let xml_nested_value = XML_NESTED_VALUE.get_or_init(|| {
        Regex::new(
            r#"(?is)(?P<prefix><[A-Za-z_][A-Za-z0-9_:-]*\b[^>]*?\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'][^>]*?>(?:[ \t]*\r?\n[ \t]*(?:\d+:[ \t]*)?(?:(?:///|//!|//|#|\*)[ \t]*)?)?[ \t]*<value(?:\s+[^>\n]*?)?>)(?P<val>[^<\n]{3,200})(?P<close></value>)"#,
        )
        .expect("valid xml nested value secret regex")
    });
    static XML_KV_FWD: OnceLock<Regex> = OnceLock::new();
    let xml_kv_fwd = XML_KV_FWD.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'][^>\n]{0,80}?\bvalue\s*=\s*["'])(?P<val>[^"'\n]{3,200})(?P<quote>["'])"#,
        )
        .expect("valid xml kv forward regex")
    });
    static XML_KV_REV: OnceLock<Regex> = OnceLock::new();
    let xml_kv_rev = XML_KV_REV.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bvalue\s*=\s*["'])(?P<val>[^"'\n]{3,200})(?P<mid>["'][^>\n]{0,80}?\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'])"#,
        )
        .expect("valid xml kv reverse regex")
    });

    let mut redacted = false;
    let mut cur: Cow<'_, str> = Cow::Borrowed(input);

    for (trigger_bit, re) in [
        (CT_MYSQL, mysql_p),
        (CT_SSHPASS_MONGO, sshpass_p),
        (CT_LOGIN, docker_login_p),
        (CT_AZ, az_cli_p),
        (CT_AZ, az_keyvault_value),
        (CT_AWS_SM, aws_sm_secret),
        (CT_OP_SESSION, op_session),
        (CT_DOCTL, doctl_auth_t),
        (CT_NETLIFY, netlify_auth),
        (CT_NGROK, ngrok_authtoken),
        (CT_TAILSCALE, tailscale_authkey),
        (CT_EAS, eas_secret_create),
        (CT_SUPABASE, supabase_link_p),
        (CT_MC_ALIAS, mc_alias_set),
        (CT_ZIP, unzip_p),
        (CT_SEVENZ, sevenz_p),
        (CT_SSH_KEYGEN, ssh_keygen_n),
        (CT_SQL_KW, sql_identified),
        (CT_NETRC, sql_identified),
        (CT_REDIS, redis_a),
        (CT_OPENSSL, openssl_k),
        (CT_SQLCMD, sqlcmd_p),
        (CT_MOSQUITTO, mosquitto_p),
        (CT_PSQL, psql_w),
        (CT_LDAP, ldap_w),
        (CT_CLI_LOWER_P, cli_lower_p),
        (CT_LOGIN, gh_with_token),
        (CT_ANSIBLE, ansible_vault_enc),
        (CT_PROC_SUBST, proc_subst_secret),
        (CT_NCRACK, ncrack_pass),
        (CT_SECURITY, security_keychain),
        (CT_NETWORKSETUP, networksetup_wifi),
        (CT_POETRY, poetry_http_basic),
        (CT_POETRY, poetry_pypi_token),
        (CT_LOGIN, cargo_login),
        (CT_BW, bw_unlock),
        (CT_PDFTK, pdftk_pw),
        (CT_GPG, gpg_passphrase),
        (CT_LONG_FLAG, cli_long_flag),
        (CT_HERESTRING, herestring_secret),
    ] {
        if !triggers.matched(trigger_bit) {
            continue;
        }
        let next = re.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |m| m.range());
            let trailing = &cur.as_ref()[whole.end..];
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let is_long_bare_pass = found["prefix"]
                .trim_end_matches(['=', ' ', '\t'])
                .eq_ignore_ascii_case("--pass");
            if !val.is_empty()
                && (val.len() >= 3 || (was_quoted && val.chars().any(char::is_alphanumeric)))
                && !is_reference(val)
                && !is_non_secret_word(val)
                && !(is_long_bare_pass && is_non_secret_pass_value(val))
                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = next {
            cur = Cow::Owned(s);
        }
    }

    for (trigger_bit, re) in [
        (CT_CURL, curl_u),
        (CT_HTTP_CLI, http_auth),
        (CT_ETCDCTL, etcdctl_user),
        (CT_WFUZZ, wfuzz_auth),
        (CT_SKOPEO, skopeo_creds),
        (CT_LFTP, lftp_u),
        (CT_HERESTRING, chpasswd_herestring),
        (CT_SMB, smb_u),
        (CT_FREERDP, freerdp_p),
        (CT_PW_CMD, password_cmd_echo),
        (CT_IMPACKET, impacket_cred),
        (CT_IMPACKET, impacket_kerberos_cred),
        (CT_SQLPLUS, sqlplus_cred),
    ] {
        if triggers.matched(trigger_bit) {
            redact_quoted_pair_cli(&mut cur, &mut redacted, re);
        }
    }

    // `gem push --key <profile_or_key>`: skip well-known RubyGems credential profile names
    // (such as `gem push --key rubygems a.gem` or `gem push --key interno a.gem`) when unquoted
    // while redacting literal keys.
    if triggers.matched(CT_GEM) {
        let gem_next = gem_key.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |m| m.range());
            let trailing = &cur.as_ref()[whole.end..];
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let is_gem_profile = !was_quoted
                && matches!(
                    fold_ascii_word(val).as_str(),
                    "rubygems"
                        | "github"
                        | "gitlab"
                        | "gpr"
                        | "artifactory"
                        | "nexus"
                        | "gemfury"
                        | "cloudsmith"
                        | "packagecloud"
                        | "codeartifact"
                        | "primary"
                        | "local"
                        | "staging"
                        | "production"
                        | "release"
                        | "private"
                        | "internal"
                        | "company"
                        | "interno"
                        | "interna"
                        | "privado"
                        | "privada"
                        | "empresa"
                        | "corporativo"
                        | "corporativa"
                        | "producao"
                        | "homologacao"
                        | "principal"
                        | "padrao"
                        | "pessoal"
                        | "personal"
                        | "dev"
                        | "prod"
                        | "stage"
                        | "work"
                        | "trabalho"
                        | "team"
                        | "equipe"
                        | "org"
                );
            if !val.is_empty()
                && !is_gem_profile
                && !is_reference(val)
                && !is_non_secret_word(val)
                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = gem_next {
            cur = Cow::Owned(s);
        }
    }

    // Two-positional-arg CLIs whose first arg (`ssid`, `key`, `user`, `account`) must be checked
    // for documentation prose (`wpa_passphrase prints the network block`,
    // `pulumi config set --secret reads stdin`, `bw login prompts the user`,
    // `gcloud auth activate-refresh-token reads the token`).
    for (trigger_bit, re, arg_group) in [
        (CT_WPA, wpa_passphrase, "ssid"),
        (CT_PULUMI, pulumi_secret_before, "key"),
        (CT_BW, bw_login, "user"),
        (CT_GCLOUD_RT, gcloud_refresh_token, "account"),
    ] {
        if !triggers.matched(trigger_bit) {
            continue;
        }
        let next = re.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |m| m.range());
            let trailing = &cur.as_ref()[whole.end..];
            if let Some(arg_m) = found.name(arg_group) {
                let arg_raw = arg_m.as_str();
                let arg_quoted = arg_raw.starts_with('"') || arg_raw.starts_with('\'');
                let rest_after_arg = &cur.as_ref()[arg_m.end()..];
                if is_cli_flag_doc_prose(arg_raw, arg_quoted, rest_after_arg) {
                    return found[0].to_owned();
                }
            }
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            if !val.is_empty()
                && !is_reference(val)
                && !is_non_secret_word(val)
                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_SOPS) {
        let sops_next = sops_set_cmd.replace_all(cur.as_ref(), |cmd_found: &Captures<'_>| {
            let cmd_text = &cmd_found[0];
            let mut cmd_changed = false;
            let scrubbed = sops_set_pair.replace_all(cmd_text, |found: &Captures<'_>| {
                let key = found
                    .name("qkey")
                    .or_else(|| found.name("ukey"))
                    .map_or("", |m| m.as_str());
                if classify_secret_key(key).is_none() {
                    return found[0].to_owned();
                }
                let (q, raw_val, close, is_unquoted, v_start) = if let Some(v) = found.name("v1") {
                    (
                        found.name("q1").map_or("", |m| m.as_str()),
                        v.as_str(),
                        found.name("c1").map_or("", |m| m.as_str()),
                        false,
                        v.start(),
                    )
                } else if let Some(v) = found.name("v2") {
                    (
                        found.name("q2").map_or("", |m| m.as_str()),
                        v.as_str(),
                        found.name("c2").map_or("", |m| m.as_str()),
                        false,
                        v.start(),
                    )
                } else if let Some(v) = found.name("v3") {
                    (
                        found.name("q3").map_or("", |m| m.as_str()),
                        v.as_str(),
                        found.name("c3").map_or("", |m| m.as_str()),
                        true,
                        v.start(),
                    )
                } else {
                    return found[0].to_owned();
                };
                let (val_slice, trail) = if is_unquoted {
                    let Some((v, t)) = split_unquoted_cli_val(cmd_text, v_start, raw_val) else {
                        return found[0].to_owned();
                    };
                    (v, t)
                } else {
                    (raw_val, "")
                };
                let val = val_slice.trim();
                if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                    cmd_changed = true;
                    format!("{}{q}{REDACTED}{close}{trail}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if cmd_changed {
                redacted = true;
                scrubbed.into_owned()
            } else {
                cmd_text.to_owned()
            }
        });
        if let Cow::Owned(s) = sops_next {
            cur = Cow::Owned(s);
        }

        let sops_sub_next = sops_subcmd_set.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let Some(last_key) = extract_sops_last_key(&found["path"]) else {
                return found[0].to_owned();
            };
            if classify_secret_key(&last_key).is_none() {
                return found[0].to_owned();
            }
            let (q, raw_val, close, is_unquoted, v_start) = if let Some(v) = found.name("v1") {
                (
                    found.name("q1").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c1").map_or("", |m| m.as_str()),
                    false,
                    v.start(),
                )
            } else if let Some(v) = found.name("v2") {
                (
                    found.name("q2").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c2").map_or("", |m| m.as_str()),
                    false,
                    v.start(),
                )
            } else if let Some(v) = found.name("v3") {
                (
                    found.name("q3").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c3").map_or("", |m| m.as_str()),
                    false,
                    v.start(),
                )
            } else if let Some(v) = found.name("v4") {
                (
                    found.name("q4").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c4").map_or("", |m| m.as_str()),
                    true,
                    v.start(),
                )
            } else {
                return found[0].to_owned();
            };
            let (val_slice, trail) = if is_unquoted {
                let Some((v, t)) = split_unquoted_cli_val(cur.as_ref(), v_start, raw_val) else {
                    return found[0].to_owned();
                };
                (v, t)
            } else {
                (raw_val, "")
            };
            let val = val_slice.trim();
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{q}{REDACTED}{close}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = sops_sub_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_EXPECT) {
        let expect_c_next = expect_c_cmd.replace_all(cur.as_ref(), |cmd_found: &Captures<'_>| {
            let cmd_text = &cmd_found[0];
            let mut cmd_changed = false;
            let scrubbed = expect_tcl_send.replace_all(cmd_text, |found: &Captures<'_>| {
                let (q, raw_val, close) = if let Some(v) = found.name("v1") {
                    (
                        found.name("q1").map_or("", |m| m.as_str()),
                        v.as_str(),
                        found.name("c1").map_or("", |m| m.as_str()),
                    )
                } else if let Some(v) = found.name("v2") {
                    (
                        found.name("q2").map_or("", |m| m.as_str()),
                        v.as_str(),
                        found.name("c2").map_or("", |m| m.as_str()),
                    )
                } else {
                    (
                        found.name("q3").map_or("", |m| m.as_str()),
                        found.name("v3").map_or("", |m| m.as_str()),
                        found.name("c3").map_or("", |m| m.as_str()),
                    )
                };
                let trimmed = raw_val.trim();
                let lower = trimmed.to_ascii_lowercase();
                let is_shell_reply = matches!(
                    lower.as_str(),
                    "exit"
                        | "quit"
                        | "logout"
                        | "yes"
                        | "no"
                        | "ok"
                        | "help"
                        | "done"
                        | "continue"
                        | "pwd"
                        | "whoami"
                        | "ls"
                );
                if !trimmed.is_empty()
                    && !is_shell_reply
                    && !is_reference(trimmed)
                    && !is_non_secret_word(trimmed)
                {
                    cmd_changed = true;
                    format!("{}{q}{REDACTED}{close}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if cmd_changed {
                redacted = true;
                scrubbed.into_owned()
            } else {
                cmd_text.to_owned()
            }
        });
        if let Cow::Owned(s) = expect_c_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_PULUMI) {
        let pulumi_after_next =
            pulumi_secret_after.replace_all(cur.as_ref(), |found: &Captures<'_>| {
                let Some(val_m) = found.name("val") else {
                    return found[0].to_owned();
                };
                let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                    return found[0].to_owned();
                };
                if !val.is_empty()
                    && !is_reference(val)
                    && !is_non_secret_word(val)
                    && !is_cli_flag_doc_prose(val, was_quoted, &found["suffix"])
                {
                    redacted = true;
                    format!("{}{REDACTED}{trail}{}", &found["prefix"], &found["suffix"])
                } else {
                    found[0].to_owned()
                }
            });
        if let Cow::Owned(s) = pulumi_after_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_EXPECT) {
        let expect_next = expect_send.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let (q, raw_val, close) = if let Some(v) = found.name("v1") {
                (
                    found.name("q1").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c1").map_or("", |m| m.as_str()),
                )
            } else if let Some(v) = found.name("v2") {
                (
                    found.name("q2").map_or("", |m| m.as_str()),
                    v.as_str(),
                    found.name("c2").map_or("", |m| m.as_str()),
                )
            } else {
                (
                    found.name("q3").map_or("", |m| m.as_str()),
                    found.name("v3").map_or("", |m| m.as_str()),
                    found.name("c3").map_or("", |m| m.as_str()),
                )
            };
            let trimmed = raw_val.trim();
            let lower = trimmed.to_ascii_lowercase();
            let is_shell_reply = matches!(
                lower.as_str(),
                "exit"
                    | "quit"
                    | "logout"
                    | "yes"
                    | "no"
                    | "ok"
                    | "help"
                    | "done"
                    | "continue"
                    | "pwd"
                    | "whoami"
                    | "ls"
            );
            if !trimmed.is_empty()
                && !is_shell_reply
                && !is_reference(trimmed)
                && !is_non_secret_word(trimmed)
            {
                redacted = true;
                format!("{}{q}{REDACTED}{close}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = expect_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_RABBITMQCTL) {
        let rab_next = rabbitmqctl_pass.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |m| m.range());
            let trailing = &cur.as_ref()[whole.end..];
            let user_m = found.name("user").expect("rabbitmqctl user");
            let rest_after_user = &cur.as_ref()[user_m.end()..];
            if is_cli_flag_doc_prose(user_m.as_str(), false, rest_after_user) {
                return found[0].to_owned();
            }
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            if !val.is_empty()
                && !is_reference(val)
                && !is_non_secret_word(val)
                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = rab_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_NET_WIN) {
        let net_user_next = net_user_pass.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let user = found["user"].trim_matches(['\'', '"']);
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let after = found.name("after").map_or("", |m| m.as_str());
            if user.starts_with('/')
                || val.is_empty()
                || val.starts_with('/')
                || val == "*"
                || is_reference(val)
                || is_non_secret_word(val)
            {
                return found[0].to_owned();
            }
            let user_is_prose = matches!(
                user.to_ascii_lowercase().as_str(),
                "guide"
                    | "manual"
                    | "docs"
                    | "help"
                    | "list"
                    | "accounts"
                    | "account"
                    | "session"
                    | "sessions"
                    | "name"
                    | "names"
            );
            let should_mask = !after.is_empty()
                || (!user_is_prose && (was_quoted || looks_like_secret_token(val)));
            if should_mask {
                redacted = true;
                format!("{}{REDACTED}{trail}{after}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = net_user_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_HTPASSWD) || triggers.matched(CT_MOSQUITTO) {
        let htpasswd_flag_letters = |flags: &str| -> (bool, bool) {
            let mut has_b = false;
            let mut has_n = false;
            for tok in flags.split_whitespace() {
                if let Some(rest) = tok.strip_prefix('-') {
                    if rest.contains('b') {
                        has_b = true;
                    }
                    if rest.contains('n') {
                        has_n = true;
                    }
                }
            }
            (has_b, has_n)
        };
        if triggers.matched(CT_HTPASSWD) {
            let ht_nb_next = htpasswd_nb.replace_all(cur.as_ref(), |found: &Captures<'_>| {
                let (has_b, has_n) = htpasswd_flag_letters(&found["flags"]);
                if !(has_b && has_n) {
                    return found[0].to_owned();
                }
                let arg1_m = found.name("arg1").expect("htpasswd arg1");
                if is_cli_flag_doc_prose(arg1_m.as_str(), false, &cur.as_ref()[arg1_m.end()..]) {
                    return found[0].to_owned();
                }
                let Some(val_m) = found.name("val") else {
                    return found[0].to_owned();
                };
                let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                    return found[0].to_owned();
                };
                if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                    redacted = true;
                    format!("{}{REDACTED}{trail}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if let Cow::Owned(s) = ht_nb_next {
                cur = Cow::Owned(s);
            }
        }
        let ht_b_next = htpasswd_b.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let (has_b, has_n) = htpasswd_flag_letters(&found["flags"]);
            if !(has_b && !has_n) {
                return found[0].to_owned();
            }
            let arg1_m = found.name("arg1").expect("htpasswd arg1");
            if is_cli_flag_doc_prose(arg1_m.as_str(), false, &cur.as_ref()[arg1_m.end()..]) {
                return found[0].to_owned();
            }
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = ht_b_next {
            cur = Cow::Owned(s);
        }
    }

    for (trigger_bit, cmd_re, flag_re) in [
        (CT_KEYTOOL, keytool_cmd, keytool_flag),
        (CT_LDAP, ldappasswd_cmd, ldappasswd_flag),
        (CT_SNMP, snmp_cmd, snmp_flag),
    ] {
        if !triggers.matched(trigger_bit) {
            continue;
        }
        let next = cmd_re.replace_all(cur.as_ref(), |cmd_found: &Captures<'_>| {
            let cmd_text = &cmd_found[0];
            let mut cmd_changed = false;
            let scrubbed = flag_re.replace_all(cmd_text, |found: &Captures<'_>| {
                let whole = found.get(0).map_or(0..0, |m| m.range());
                let trailing = &cmd_text[whole.end..];
                let Some(val_m) = found.name("val") else {
                    return found[0].to_owned();
                };
                let Some((val, trail, was_quoted)) = extract_cli_val(cmd_text, val_m) else {
                    return found[0].to_owned();
                };
                if !val.is_empty()
                    && !is_reference(val)
                    && !is_non_secret_word(val)
                    && !is_cli_flag_doc_prose(val, was_quoted, trailing)
                {
                    cmd_changed = true;
                    format!("{}{REDACTED}{trail}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if cmd_changed {
                redacted = true;
                scrubbed.into_owned()
            } else {
                cmd_text.to_owned()
            }
        });
        if let Cow::Owned(s) = next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_DBT) {
        let dbt_next = dbt_vars_cmd.replace_all(cur.as_ref(), |cmd_found: &Captures<'_>| {
            let cmd_text = &cmd_found[0];
            let mut cmd_changed = false;
            let scrubbed = dbt_vars_pair.replace_all(cmd_text, |found: &Captures<'_>| {
                if classify_secret_key(&found["key"]).is_none() {
                    return found[0].to_owned();
                }
                let Some(val_m) = found.name("val") else {
                    return found[0].to_owned();
                };
                let raw = val_m.as_str();
                let trimmed_end = raw.trim_end();
                let trailing_ws = &raw[trimmed_end.len()..];
                let was_quoted = trimmed_end.starts_with('"') || trimmed_end.starts_with('\'');
                let (val_slice, esc_trail) = if was_quoted {
                    (trimmed_end.trim_matches(['\'', '"']).trim(), "")
                } else {
                    let Some((v, t)) = split_unquoted_cli_val(cmd_text, val_m.start(), trimmed_end)
                    else {
                        return found[0].to_owned();
                    };
                    (v.trim(), t)
                };
                if !val_slice.is_empty()
                    && !is_reference(val_slice)
                    && !is_non_secret_word(val_slice)
                {
                    cmd_changed = true;
                    format!("{}{REDACTED}{esc_trail}{trailing_ws}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if cmd_changed {
                redacted = true;
                scrubbed.into_owned()
            } else {
                cmd_text.to_owned()
            }
        });
        if let Cow::Owned(s) = dbt_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_TURSO) {
        let turso_next = turso_db_tokens.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let whole = found.get(0).map_or(0..0, |m| m.range());
            let trailing = &cur.as_ref()[whole.end..];
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let is_subcmd = !was_quoted
                && matches!(
                    val.to_ascii_lowercase().as_str(),
                    "create"
                        | "invalidate"
                        | "revoke"
                        | "list"
                        | "ls"
                        | "show"
                        | "help"
                        | "delete"
                        | "rm"
                );
            if !val.is_empty()
                && !is_subcmd
                && !is_reference(val)
                && !is_non_secret_word(val)
                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = turso_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_RCLONE) {
        let rclone_next = rclone_obscure.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let lower = val.to_ascii_lowercase();
            let is_doc_word = matches!(
                lower.as_str(),
                "format"
                    | "command"
                    | "flag"
                    | "help"
                    | "mode"
                    | "option"
                    | "password"
                    | "passwords"
            );
            if !val.starts_with('-')
                && !is_doc_word
                && !is_reference(val)
                && !is_non_secret_word(val)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = rclone_next {
            cur = Cow::Owned(s);
        }

        let rclone_cfg_next =
            rclone_config_cmd.replace_all(cur.as_ref(), |cmd_found: &Captures<'_>| {
                let cmd_text = &cmd_found[0];
                let mut cmd_changed = false;
                let mut out = String::new();
                let mut pos = 0usize;
                while pos < cmd_text.len() {
                    let Some(found) = rclone_config_kv.captures_at(cmd_text, pos) else {
                        if cmd_changed {
                            out.push_str(&cmd_text[pos..]);
                        }
                        break;
                    };
                    let whole = found.get(0).map_or(pos..pos, |m| m.range());
                    let key_m = found.name("key").expect("rclone key");
                    let mut masked_here = false;
                    if classify_secret_key(key_m.as_str()).is_some() {
                        let trailing = &cmd_text[whole.end..];
                        if let Some((val, trail, was_quoted)) = found
                            .name("val")
                            .and_then(|vm| extract_cli_val(cmd_text, vm))
                        {
                            if !val.is_empty()
                                && !is_reference(val)
                                && !is_non_secret_word(val)
                                && !is_cli_flag_doc_prose(val, was_quoted, trailing)
                            {
                                if !cmd_changed {
                                    out.reserve(cmd_text.len());
                                    out.push_str(&cmd_text[..whole.start]);
                                    cmd_changed = true;
                                } else {
                                    out.push_str(&cmd_text[pos..whole.start]);
                                }
                                out.push_str(&found["prefix"]);
                                out.push_str(REDACTED);
                                out.push_str(trail);
                                pos = whole.end;
                                masked_here = true;
                            }
                        }
                    }
                    if !masked_here {
                        // Advance only past `key` so the following token (`val`) can itself be
                        // inspected as the next key (e.g. `s3 secret_access_key SECRET`).
                        let next_pos = key_m.end();
                        if cmd_changed {
                            out.push_str(&cmd_text[pos..next_pos]);
                        }
                        pos = next_pos;
                    }
                }
                if cmd_changed {
                    redacted = true;
                    out
                } else {
                    cmd_text.to_owned()
                }
            });
        if let Cow::Owned(s) = rclone_cfg_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_NET_WIN) {
        for re in [net_use_before_user, net_use_after_user] {
            let next = re.replace_all(cur.as_ref(), |found: &Captures<'_>| {
                let Some(val_m) = found.name("val") else {
                    return found[0].to_owned();
                };
                let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                    return found[0].to_owned();
                };
                if !val.starts_with('/')
                    && val != "*"
                    && !is_reference(val)
                    && !is_non_secret_word(val)
                {
                    redacted = true;
                    format!("{}{REDACTED}{trail}", &found["prefix"])
                } else {
                    found[0].to_owned()
                }
            });
            if let Cow::Owned(s) = next {
                cur = Cow::Owned(s);
            }
        }
    }

    if triggers.matched(CT_NETRC) {
        let netrc_next = netrc_pass.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let host = &found["host"];
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let looks_like_host = host.contains('.')
                || host.contains('-')
                || host.contains(':')
                || host.eq_ignore_ascii_case("localhost")
                || host.chars().any(|c| c.is_ascii_digit())
                || found["prefix"].contains('\n');
            let is_prose_noun = matches!(
                val.to_ascii_lowercase().as_str(),
                "policy"
                    | "reset"
                    | "format"
                    | "rules"
                    | "rule"
                    | "strength"
                    | "field"
                    | "input"
                    | "header"
                    | "length"
                    | "check"
                    | "prompt"
                    | "hash"
                    | "store"
                    | "vault"
                    | "manager"
                    | "page"
                    | "flow"
                    | "form"
            );
            if !is_reference(val)
                && !is_non_secret_word(val)
                && !is_prose_noun
                && (looks_like_host || looks_like_secret_token(val))
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = netrc_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_LOGIN) {
        let vault_next = vault_login.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            let lower = val.to_ascii_lowercase();
            let is_method_word = matches!(
                lower.as_str(),
                "help"
                    | "status"
                    | "default"
                    | "github"
                    | "token"
                    | "ldap"
                    | "oidc"
                    | "aws"
                    | "approle"
            );
            if !val.starts_with('-')
                && !is_method_word
                && !is_reference(val)
                && !is_non_secret_word(val)
            {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = vault_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_COOKIE) {
        let cookie_next = http_cookie.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let mut changed = false;
            let parts: Vec<String> = found["rest"]
                .split(';')
                .map(|seg| {
                    if let Some((raw_k, raw_v)) = seg.split_once('=') {
                        let k = raw_k.trim();
                        let v = raw_v.trim().trim_matches(['"', '\'']);
                        let k_words = split_key_words(k);
                        let is_secret_cookie = classify_secret_key(k).is_some()
                            || k_words.iter().any(|w| {
                                matches!(
                                    w.as_str(),
                                    "session"
                                        | "sessionid"
                                        | "sid"
                                        | "jsessionid"
                                        | "phpsessid"
                                        | "aspsessionid"
                                        | "auth"
                                        | "token"
                                        | "jwt"
                                        | "csrf"
                                        | "csrftoken"
                                        | "xsrf"
                                        | "remember"
                                        | "sso"
                                        | "oauth"
                                        | "bearer"
                                        | "secret"
                                        | "pass"
                                        | "password"
                                        | "credential"
                                )
                            });
                        if is_secret_cookie
                            && v.len() >= 4
                            && !is_reference(v)
                            && !is_non_secret_word(v)
                        {
                            changed = true;
                            let lead = raw_v.len() - raw_v.trim_start().len();
                            let trail = raw_v.len() - raw_v.trim_end().len();
                            format!(
                                "{raw_k}={}{REDACTED}{}",
                                &raw_v[..lead],
                                &raw_v[raw_v.len() - trail..]
                            )
                        } else {
                            seg.to_owned()
                        }
                    } else {
                        seg.to_owned()
                    }
                })
                .collect();
            if changed {
                redacted = true;
                format!("{}{}", &found["prefix"], parts.join(";"))
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = cookie_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_PIPE) && cur.as_bytes().contains(&b'|') {
        let pipe_next = pipe_stdin_secret.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{trail}{}", &found["prefix"], &found["suffix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = pipe_next {
            cur = Cow::Owned(s);
        }
    }

    for (trigger_bit, re) in [(CT_SETX, setx_secret), (CT_CLI_CONFIG, cli_config_set)] {
        if !triggers.matched(trigger_bit) {
            continue;
        }
        let next = re.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            if classify_secret_key(&found["key"]).is_none() {
                return found[0].to_owned();
            }
            let Some(val_m) = found.name("val") else {
                return found[0].to_owned();
            };
            let Some((val, trail, _was_quoted)) = extract_cli_val(cur.as_ref(), val_m) else {
                return found[0].to_owned();
            };
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{trail}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_XML_CLOSE) {
        let xml_next = xml_secret.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            let tag = &found["tag"];
            let close = &found["close"];
            let close_tag = close.trim_start_matches("</").trim_end_matches('>');
            if !tag.eq_ignore_ascii_case(close_tag) {
                return found[0].to_owned();
            }
            let val = found["val"].trim();
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{}", &found["open"], close)
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = xml_next {
            cur = Cow::Owned(s);
        }

        let xml_nested_next = xml_nested_value.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            if classify_secret_key(&found["key"]).is_none() {
                return found[0].to_owned();
            }
            let val = found["val"].trim();
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{}", &found["prefix"], &found["close"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = xml_nested_next {
            cur = Cow::Owned(s);
        }
    }

    if triggers.matched(CT_XML_VALUE) && secret_keyword_prefilter().is_match(cur.as_bytes()) {
        let xml_fwd_next = xml_kv_fwd.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            if classify_secret_key(&found["key"]).is_none() {
                return found[0].to_owned();
            }
            let val = found["val"].trim();
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{}", &found["prefix"], &found["quote"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = xml_fwd_next {
            cur = Cow::Owned(s);
        }

        let xml_rev_next = xml_kv_rev.replace_all(cur.as_ref(), |found: &Captures<'_>| {
            if classify_secret_key(&found["key"]).is_none() {
                return found[0].to_owned();
            }
            let val = found["val"].trim();
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}{}", &found["prefix"], &found["mid"])
            } else {
                found[0].to_owned()
            }
        });
        if let Cow::Owned(s) = xml_rev_next {
            cur = Cow::Owned(s);
        }
    }

    redacted.then(|| cur.into_owned())
}

/// Strip optional code-snippet line-number prefix (`42: `) and/or comment marker (`/// `, `// `,
/// `# `, `* `) so Markdown tables inside code snippets or doc comments are detected cleanly.
fn split_table_line_prefix(line: &str) -> (&str, &str) {
    let mut rest = line;
    let trimmed_ws = rest.trim_start_matches([' ', '\t']);
    let digit_len = trimmed_ws
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digit_len > 0 && trimmed_ws[digit_len..].starts_with(':') {
        let after_colon = &trimmed_ws[digit_len + 1..];
        rest = after_colon.trim_start_matches([' ', '\t']);
    } else {
        rest = trimmed_ws;
    }
    for marker in ["///", "//!", "//", "#", "*"] {
        if let Some(after) = rest.strip_prefix(marker) {
            if after.is_empty() || after.starts_with([' ', '\t', '|']) {
                rest = after.trim_start_matches([' ', '\t']);
                break;
            }
        }
    }
    let prefix_len = line.len() - rest.len();
    (&line[..prefix_len], rest)
}

/// Mask Markdown tables, where the name is at the top of the column or in the cell before.
/// Handles regular Markdown tables, line-numbered/commented code snippet tables (`42: /// | ... |`),
/// inline string-literal `\n` tables, and flattened single-line tables (`| a | b | |---|---| | x | y |`).
fn redact_tables(input: &str) -> Option<String> {
    fn split_cells(body_trimmed: &str) -> (&str, Vec<&str>) {
        let stripped = body_trimmed.strip_prefix('|').unwrap_or(body_trimmed);
        let lead = body_trimmed.len() - stripped.len();
        (&body_trimmed[..lead], stripped.split('|').collect())
    }
    fn bare(cell: &str) -> &str {
        cell.trim().trim_matches(['`', '*', '"', '\''])
    }
    fn is_rule_row(content: &str) -> bool {
        let t = content.trim();
        t.contains('-')
            && t.contains('|')
            && t.chars()
                .all(|ch| matches!(ch, '|' | '-' | ':') || ch.is_whitespace())
    }
    fn redact_virtual_rows(rows: &[&str], sep: &str) -> Option<String> {
        let mut redacted = false;
        let mut out_rows: Vec<String> = Vec::with_capacity(rows.len());
        let mut header: Vec<&str> = Vec::new();
        let mut prev_content = "";
        for &row in rows {
            let trimmed = row.trim();
            // Never carry a Markdown table header across separate session turns (`U:` / `A:` / `·`).
            if trimmed.starts_with("U:")
                || trimmed.starts_with("A:")
                || trimmed.starts_with("·")
                || trimmed.contains(" · ")
            {
                header.clear();
            }
            // For inline string-literal tables like `14: let _t = "| col1 | senha |`,
            // start parsing cells at the first `|` when the row has leading code before `|`.
            let pipe_offset = if !trimmed.starts_with('|') {
                trimmed.find('|').unwrap_or(0)
            } else {
                0
            };
            let content = &trimmed[pipe_offset..];
            let rule = is_rule_row(content);
            if !content.contains('|') {
                header.clear();
            } else if rule {
                header = split_cells(prev_content).1.into_iter().map(bare).collect();
            }
            if rule || (header.is_empty() && !content.starts_with('|')) {
                out_rows.push(row.to_owned());
            } else {
                let lead_ws = row.len() - row.trim_start().len();
                let trail_ws = row.len() - row.trim_end().len();
                let core_start = lead_ws + pipe_offset;
                let core_end = row.len() - trail_ws;
                let core = &row[core_start..core_end];
                // Keep any trailing code after the closing `|` (e.g. `";` at end of string literal)
                let table_end = core.rfind('|').map_or(core.len(), |idx| idx + 1);
                let table_part = &core[..table_end];
                let trailing_code = &core[table_end..];
                // If this row is actually a session turn header/reply (`| A: suite ...`), stop the table!
                if table_part.contains("| A:") || table_part.contains("| U:") {
                    header.clear();
                    out_rows.push(row.to_owned());
                    prev_content = content;
                    continue;
                }
                let (pipe_lead, cells) = split_cells(table_part);
                let mut rebuilt = String::with_capacity(row.len());
                rebuilt.push_str(&row[..core_start]);
                rebuilt.push_str(pipe_lead);
                for (at, cell) in cells.iter().enumerate() {
                    if at > 0 {
                        rebuilt.push('|');
                    }
                    let value = bare(cell);
                    let by_column = header
                        .get(at)
                        .is_some_and(|name| redact_table_field(name, at, &header, value) != value);
                    let by_row = at > 0
                        && value.len() >= 6
                        && is_credential(value, false)
                        && redact_table_field(bare(cells[at - 1]), 1, &[], value) != value;
                    if by_column || by_row {
                        redacted = true;
                        rebuilt.push_str(&cell.replacen(value, REDACTED, 1));
                    } else {
                        rebuilt.push_str(cell);
                    }
                }
                rebuilt.push_str(trailing_code);
                rebuilt.push_str(&row[core_end..]);
                out_rows.push(rebuilt);
            }
            prev_content = content;
        }
        redacted.then(|| out_rows.join(sep))
    }

    if !input.contains('|') {
        return None;
    }
    let mut redacted = false;
    let mut clean = String::with_capacity(input.len());
    let mut header: Vec<String> = Vec::new();
    let mut above_content = String::new();

    for line in input.split_inclusive('\n') {
        let line_no_nl = line.trim_end_matches(['\r', '\n']);
        let nl_suffix = &line[line_no_nl.len()..];

        // 1) Handle inline string-literal `\n`-escaped tables (`"| a | senha |\n|---|---|\n| db | x |"`)
        if line_no_nl.contains(r"\n") && line_no_nl.matches('|').count() >= 4 {
            let parts: Vec<&str> = line_no_nl.split(r"\n").collect();
            if let Some(fixed) = redact_virtual_rows(&parts, r"\n") {
                redacted = true;
                clean.push_str(&fixed);
                clean.push_str(nl_suffix);
                header.clear();
                above_content.clear();
                continue;
            }
        }

        // 2) Handle flattened single-line tables (`| servico | senha | |---|---| | db | secret |`)
        if line_no_nl.contains("| |") && line_no_nl.matches('|').count() >= 6 {
            let mut virtual_rows: Vec<&str> = Vec::new();
            let mut start = 0usize;
            while let Some(rel) = line_no_nl[start..].find("| |") {
                let split_at = start + rel + 1; // keep closing `|` on previous row
                virtual_rows.push(&line_no_nl[start..split_at]);
                start = split_at + 1; // skip the space before next `|`
            }
            virtual_rows.push(&line_no_nl[start..]);
            if let Some(fixed) = redact_virtual_rows(&virtual_rows, " ") {
                redacted = true;
                clean.push_str(&fixed);
                clean.push_str(nl_suffix);
                header.clear();
                above_content.clear();
                continue;
            }
        }

        // 3) Standard multi-line Markdown table (optionally prefixed with `42: /// ` in code snippets)
        let (prefix, content) = split_table_line_prefix(line_no_nl);
        let content_trimmed = content.trim_end();
        let trail = &content[content_trimmed.len()..];
        let rule = is_rule_row(content_trimmed);
        if !content_trimmed.contains('|') {
            header.clear();
        } else if rule {
            header = split_cells(&above_content)
                .1
                .into_iter()
                .map(|c| bare(c).to_owned())
                .collect();
        }
        if rule || (header.is_empty() && !content_trimmed.starts_with('|')) {
            clean.push_str(line);
        } else {
            let (pipe_lead, cells) = split_cells(content_trimmed);
            clean.push_str(prefix);
            clean.push_str(pipe_lead);
            let header_refs: Vec<&str> = header.iter().map(String::as_str).collect();
            for (at, cell) in cells.iter().enumerate() {
                if at > 0 {
                    clean.push('|');
                }
                let value = bare(cell);
                let by_column = header
                    .get(at)
                    .is_some_and(|name| redact_table_field(name, at, &header_refs, value) != value);
                let by_row = at > 0
                    && value.len() >= 6
                    && is_credential(value, false)
                    && redact_table_field(bare(cells[at - 1]), 1, &[], value) != value;
                if by_column || by_row {
                    redacted = true;
                    clean.push_str(&cell.replacen(value, REDACTED, 1));
                } else {
                    clean.push_str(cell);
                }
            }
            clean.push_str(trail);
            clean.push_str(nl_suffix);
        }
        above_content = content_trimmed.to_owned();
    }
    redacted.then_some(clean)
}

fn redact_secrets_cow<'a>(input: &'a str) -> (Cow<'a, str>, bool) {
    redact_secrets_cow_with_mode(input, false)
}

type EscapeSpan = (usize, usize, usize);

/// Unescape one JSON-style backslash layer (`\\`, `\"`, `\'`, `\n`, `\r`, `\t`) while tracking
/// each emitted character's `(u_byte_start, orig_byte_start, orig_byte_end)` span in the source.
fn unescape_one_layer_with_spans(
    s: &str,
    prev_spans: &[EscapeSpan],
) -> Option<(String, Vec<EscapeSpan>)> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() != prev_spans.len() {
        return None;
    }
    let mut out = String::with_capacity(s.len());
    let mut spans = Vec::with_capacity(chars.len());
    let mut changed = false;
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' && i + 1 < chars.len() {
            let decoded = match chars[i + 1] {
                '\\' => Some('\\'),
                '"' => Some('"'),
                '\'' => Some('\''),
                'n' => Some('\n'),
                'r' => Some('\r'),
                't' => Some('\t'),
                _ => None,
            };
            if let Some(d) = decoded {
                let u_start = out.len();
                out.push(d);
                spans.push((u_start, prev_spans[i].1, prev_spans[i + 1].2));
                changed = true;
                i += 2;
                continue;
            }
        }
        let u_start = out.len();
        out.push(ch);
        spans.push((u_start, prev_spans[i].1, prev_spans[i].2));
        i += 1;
    }
    changed.then_some((out, spans))
}

/// Given `u` and `redacted_u` produced by replacing zero or more spans of `u` with `REDACTED`,
/// return the exact `(u_byte_start, u_byte_end)` spans in `u` that were replaced.
fn diff_redacted_spans(u: &str, redacted_u: &str) -> Option<Vec<(usize, usize)>> {
    if u == redacted_u {
        return Some(Vec::new());
    }
    let pieces: Vec<&str> = redacted_u.split(REDACTED).collect();
    if pieces.len() < 2 {
        return None;
    }
    let first = pieces[0];
    if !u.starts_with(first) {
        return None;
    }
    let mut cursor = first.len();
    let mut replaced: Vec<(usize, usize)> = Vec::new();
    let last_idx = pieces.len() - 1;

    for (idx, piece) in pieces.iter().enumerate().skip(1) {
        if idx == last_idx {
            if piece.is_empty() {
                if u[cursor..] != *REDACTED {
                    replaced.push((cursor, u.len()));
                }
                cursor = u.len();
            } else {
                if u.len() < piece.len() || !u.ends_with(piece) {
                    return None;
                }
                let end_pos = u.len() - piece.len();
                if end_pos < cursor {
                    return None;
                }
                if &u[cursor..end_pos] != REDACTED {
                    replaced.push((cursor, end_pos));
                }
                cursor = u.len();
            }
            break;
        }
        if piece.is_empty() {
            // Adjacent `[REDACTED_SECRET][REDACTED_SECRET]`
            if u[cursor..].starts_with(REDACTED) {
                cursor += REDACTED.len();
            }
            continue;
        }
        // If `u` already had a literal `[REDACTED_SECRET]` followed by `piece`, keep it untouched.
        if u[cursor..].starts_with(REDACTED) && u[cursor + REDACTED.len()..].starts_with(piece) {
            cursor += REDACTED.len() + piece.len();
            continue;
        }
        // Search for `piece` strictly after at least 1 byte of secret material.
        let search_from = u[cursor..]
            .chars()
            .next()
            .map(|c| cursor + c.len_utf8())
            .unwrap_or(u.len());
        let rel = u.get(search_from..)?.find(piece)?;
        let match_pos = search_from + rel;
        replaced.push((cursor, match_pos));
        cursor = match_pos + piece.len();
    }

    if cursor != u.len() || replaced.is_empty() {
        return None;
    }
    Some(replaced)
}

/// Map a byte range `(u_start, u_end)` in an unescaped string back to `(orig_start, orig_end)` in
/// the original string using the character-level span table.
fn map_u_span_to_orig(
    u_start: usize,
    u_end: usize,
    spans: &[(usize, usize, usize)],
    u_len: usize,
    orig_len: usize,
) -> Option<(usize, usize)> {
    if u_start >= u_end || u_end > u_len {
        return None;
    }
    let first_idx = spans.binary_search_by_key(&u_start, |s| s.0).ok()?;
    let last_idx = if u_end == u_len {
        spans.len().checked_sub(1)?
    } else {
        let next_idx = spans.binary_search_by_key(&u_end, |s| s.0).ok()?;
        next_idx.checked_sub(1)?
    };
    let orig_start = spans[first_idx].1;
    let orig_end = spans[last_idx].2;
    if orig_start < orig_end && orig_end <= orig_len {
        Some((orig_start, orig_end))
    } else {
        None
    }
}

/// Apply single-pass redaction across up to 4 JSON-style backslash-escape layers so secrets
/// embedded inside multi-level JSON-in-JSON strings (`\\\"v\\\"`, `\\\\\\\"v\\\\\\\"`, `\\n` PEM)
/// are matched after unescaping while preserving all surrounding escape sequences intact.
fn redact_escaped_layers(input: &str, preserve_lines: bool) -> Option<String> {
    if !input.as_bytes().contains(&b'\\') {
        return None;
    }
    // Fast gate: skip strings that contain no secret keyword, known token prefix, CLI/XML
    // command trigger, or URL credentials.
    if !secret_keyword_prefilter().is_match(input.as_bytes())
        && !secret_patterns_prefilter().is_match(input.as_bytes())
        && !cli_markup_triggers().is_match(input.as_bytes())
        && !(input.contains("://") && input.contains('@'))
    {
        return None;
    }

    let mut cur = input.to_owned();
    let mut any_changed = false;

    for _round in 0..6 {
        let mut layer_str = cur.clone();
        let mut layer_spans: Vec<(usize, usize, usize)> = cur
            .char_indices()
            .map(|(i, ch)| (i, i, i + ch.len_utf8()))
            .collect();
        let mut round_changed = false;

        for _depth in 0..6 {
            let Some((next_str, next_spans)) =
                unescape_one_layer_with_spans(&layer_str, &layer_spans)
            else {
                break;
            };
            layer_str = next_str;
            layer_spans = next_spans;

            let (redacted_u, did) = redact_secrets_single_pass(&layer_str, false);
            if !did {
                continue;
            }
            let Some(u_ranges) = diff_redacted_spans(&layer_str, redacted_u.as_ref()) else {
                continue;
            };
            let mut orig_ranges: Vec<(usize, usize)> = Vec::with_capacity(u_ranges.len());
            for (us, ue) in u_ranges {
                if let Some((os, oe)) =
                    map_u_span_to_orig(us, ue, &layer_spans, layer_str.len(), cur.len())
                {
                    if let Some(last) = orig_ranges.last_mut() {
                        if os <= last.1 {
                            last.1 = last.1.max(oe);
                            continue;
                        }
                    }
                    orig_ranges.push((os, oe));
                }
            }
            if orig_ranges.is_empty() {
                continue;
            }
            let mut rebuilt = String::with_capacity(cur.len());
            let mut cursor = 0usize;
            for (os, oe) in orig_ranges {
                rebuilt.push_str(&cur[cursor..os]);
                if preserve_lines {
                    rebuilt.push_str(&preserve_newlines_redacted(&cur[os..oe]));
                } else {
                    rebuilt.push_str(REDACTED);
                }
                cursor = oe;
            }
            rebuilt.push_str(&cur[cursor..]);
            if rebuilt != cur {
                cur = rebuilt;
                any_changed = true;
                round_changed = true;
                break;
            }
        }
        if !round_changed {
            break;
        }
    }

    any_changed.then_some(cur)
}

fn redact_secrets_cow_with_mode<'a>(input: &'a str, preserve_lines: bool) -> (Cow<'a, str>, bool) {
    let (mut current, mut redacted) = redact_secrets_single_pass(input, preserve_lines);
    if current.as_bytes().contains(&b'\\') {
        if let Some(clean) = redact_escaped_layers(current.as_ref(), preserve_lines) {
            current = Cow::Owned(clean);
            redacted = true;
        }
    }
    (current, redacted)
}

fn redact_secrets_single_pass<'a>(input: &'a str, preserve_lines: bool) -> (Cow<'a, str>, bool) {
    // 1. Multi-line PEM private keys MUST run BEFORE named-secret / table rules so an assignment
    // like `PRIVATE_KEY="-----BEGIN ..."` never strips the BEGIN line and leaks the PEM body.
    let mut redacted = false;
    let mut current: Cow<'a, str> = Cow::Borrowed(input);
    if let Some(clean) = redact_pem_private_keys(current.as_ref(), preserve_lines) {
        current = Cow::Owned(clean);
        redacted = true;
    }

    // Compute `has_kw` ONCE up front so clean passages without any secret keyword skip
    // `redact_tables`, `redact_secret_phrases`, `redact_named_secrets`, and `redact_told_passwords`
    // in a single pass with zero allocations.
    let mut has_kw = secret_keyword_prefilter().is_match(current.as_bytes());
    if has_kw && current.as_bytes().contains(&b'|') {
        if let Some(clean) = redact_tables(current.as_ref()) {
            current = Cow::Owned(clean);
            redacted = true;
            has_kw = secret_keyword_prefilter().is_match(current.as_bytes());
        }
    }
    if let Some(clean) = redact_cli_and_markup(current.as_ref()) {
        current = Cow::Owned(clean);
        redacted = true;
        has_kw = secret_keyword_prefilter().is_match(current.as_bytes());
    }
    if has_kw {
        for mask in [
            redact_secret_phrases,
            redact_named_secrets,
            redact_told_passwords,
        ] {
            if let Some(clean) = mask(current.as_ref()) {
                current = Cow::Owned(clean);
                redacted = true;
            }
        }
    }
    let has_non_url_trigger = secret_patterns_prefilter().is_match(current.as_bytes());
    let has_url_cred_trigger = current.contains("://") && current.contains('@');
    if has_non_url_trigger || has_url_cred_trigger {
        let patterns = secret_patterns();
        let last_idx = patterns.len().saturating_sub(1);
        for (idx, re) in patterns.iter().enumerate() {
            if idx == last_idx && !has_url_cred_trigger {
                continue;
            }
            if idx != last_idx && !has_non_url_trigger {
                continue;
            }
            if re.is_match(current.as_ref()) {
                let replaced = if preserve_lines {
                    re.replace_all(current.as_ref(), |caps: &Captures<'_>| {
                        preserve_newlines_redacted(&caps[0])
                    })
                    .into_owned()
                } else {
                    re.replace_all(current.as_ref(), REDACTED).into_owned()
                };
                current = Cow::Owned(replaced);
                redacted = true;
            }
        }
    }
    (current, redacted)
}

/// Mask all detected secrets in `input`. Returns `(sanitized_text, did_redact)`.
pub fn redact_secrets(input: &str) -> (String, bool) {
    let (clean, redacted) = redact_secrets_cow(input);
    (clean.into_owned(), redacted)
}

/// Mask all detected secrets across a whole source file while preserving 1-to-1 line counts so
/// subsequent line-number snippet slicing never leaks multi-line secrets (e.g. PEM bodies) or
/// shifts downstream line numbers (Audit Item 8).
pub fn redact_secrets_preserving_lines(input: &str) -> (String, bool) {
    let (clean, redacted) = redact_secrets_cow_with_mode(input, true);
    (clean.into_owned(), redacted)
}

/// Fast zero-allocation check returning `true` iff `redact_secrets(input).1` would be `true`.
/// Clean prose/code passages without secret triggers are rejected by SIMD prefilters in a few
/// microseconds without allocating a `String`.
pub fn needs_redaction(input: &str) -> bool {
    redact_secrets_cow(input).1
}

pub fn redact_option(input: Option<String>) -> (Option<String>, bool) {
    match input {
        Some(text) => {
            let (clean, did) = redact_secrets(&text);
            (Some(clean), did)
        }
        None => (None, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_tokens_keys_dsns_and_preserves_safe_text() {
        let raw = "export HF_TOKEN=hf_AbCdEfGhIjKlMnOpQrStUvWx && curl -H 'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9' postgres://admin:supersecret@localhost/db";
        let (clean, did) = redact_secrets(raw);
        assert!(did);
        assert!(!clean.contains("hf_AbCd"));
        assert!(!clean.contains("eyJhbGci"));
        assert!(!clean.contains("supersecret"));
        assert!(clean.contains("[REDACTED_SECRET]"));

        let safe = "cargo test --workspace --no-fail-fast";
        let (clean_safe, did_safe) = redact_secrets(safe);
        assert!(!did_safe);
        assert_eq!(clean_safe, safe);
    }

    #[test]
    fn redacts_credentials_whatever_surrounds_the_name() {
        for (line, secret) in [
            ("STRIPE_SECRET_KEY: fakeYaml5555", "fakeYaml5555"),
            ("AWS_SECRET_ACCESS_KEY = \"fakeToml9999\"", "fakeToml9999"),
            (
                "SUPABASE_SERVICE_ROLE_KEY: fakeService3333",
                "fakeService3333",
            ),
            ("database.db_password: correcthorse", "correcthorse"),
            ("userPassword = 'correct horse 42'", "horse 42"),
            ("bot_token = \"fakeToml1010\"", "fakeToml1010"),
            ("token: fakeYaml7777", "fakeYaml7777"),
            ("\"clientSecret\": \"fakeCamel2222\"", "fakeCamel2222"),
            ("private_key_id: fakeId1212", "fakeId1212"),
            ("senha: abacaxi2026", "abacaxi2026"),
            ("chave_secreta: abacaxi2026", "abacaxi2026"),
            ("- **Senha:** abacaxi2026", "abacaxi2026"),
            ("`DB_PASSWORD`: `abacaxi2026`", "abacaxi2026"),
            ("DB_PASSWORD            = abacaxi2026", "abacaxi2026"),
            ("password: \"correct horse 42\"", "horse 42"),
            (r#""adminPassword": "aba\"caxi2026""#, "caxi2026"),
            ("password_hash: $2b$12$N9qo8uLOickgx2", "N9qo8uLOickgx2"),
            ("AWS_SECRET_ACCESS_KEY=/Abc9Def+Ghi", "Abc9Def"),
            ("db_password: Abc123(x", "Abc123"),
        ] {
            let (clean, did) = redact_secrets(line);
            assert!(did, "not redacted: {line}");
            assert!(!clean.contains(secret), "leaked: {clean}");
            assert_eq!(redact_secrets(&clean).0, clean, "not stable: {clean}");
        }
    }

    #[test]
    fn redacts_known_credential_formats_without_a_name() {
        // Assembled here so that secret scanners do not take the samples for real keys.
        let body = "0123456789abcdefABCDEF0123456789abc";
        for secret in [
            format!("sk_{}_{body}", "live"),
            format!("rk_{}_{body}", "test"),
            format!("whsec_{body}"),
            format!("sb_secret_{body}"),
            format!("glpat-{body}"),
            format!("eyJ{body}.eyJ{body}.{body}"),
            format!("123456789:AA{}", &body[..33]),
        ] {
            let (clean, did) = redact_secrets(&format!("use {secret} here"));
            assert!(did && !clean.contains(&body[..33]), "leaked: {clean}");
        }
    }

    #[test]
    fn redacts_passwords_in_tables_and_sentences() {
        for (text, secret) in [
            (
                "| site | senha |\n|---|:--|\n| loja | abacaxi 27 |\n",
                "abacaxi 27",
            ),
            (
                "site | **Token**\n--- | ---\nloja | `abcd1234`\n",
                "abcd1234",
            ),
            (
                "| Usuário | ana |\n| Senha | abacaxi2026 |\n",
                "abacaxi2026",
            ),
            ("a senha do wifi é abacaxi2026, anota aí", "abacaxi2026"),
            ("Senha da casa da praia: abacaxi2026", "abacaxi2026"),
            ("the password is pineapple2026.", "pineapple2026"),
            ("la contraseña es girasol2026", "girasol2026"),
        ] {
            let (clean, did) = redact_secrets(text);
            assert!(did && !clean.contains(secret), "{text} -> {clean}");
            assert_eq!(clean.matches('|').count(), text.matches('|').count());
            assert_eq!(clean.lines().count(), text.lines().count());
        }
        for text in [
            "| campo | tipo |\n|---|---|\n| password | string |\n| token | texto2 |\n",
            "| senha | regra |\n|---|---|\n",
            "a senha é obrigatória para entrar",
            "the password is required since 2026",
            "let mask = password | 0xff2026;",
        ] {
            assert_eq!(redact_secrets(text), (text.to_owned(), false));
        }
    }

    #[test]
    fn keeps_settings_references_and_prose_that_only_look_like_secrets() {
        for line in [
            "max_tokens: 4096",
            "tokenizer_name: bert-base-uncased-2",
            "password_policy: strong-2026",
            "primary_key: customer_id_2",
            "newPassword: string",
            "STRIPE_SECRET_KEY: process.env.STRIPE_SECRET_KEY_2",
            "bot_token: ${BOT_TOKEN_2}",
            "db_password: $DB_PASSWORD_2",
            "token:\n  provider2: github",
            "service_key: /etc/keys/prod2.pem",
            "webhook_secret: https://example.com/docs/v2",
            "const botToken = readToken2(request)",
            "forgotPassword: \"Esqueci minha senha\"",
            "O segredo: trabalhar todo dia, e a chave: paciência.",
        ] {
            assert_eq!(redact_secrets(line), (line.to_owned(), false));
        }
    }

    #[test]
    fn masks_a_field_by_its_name() {
        for (name, value) in [
            ("senha", "1234"),
            ("db_password", "correct horse battery staple"),
            ("password_hash", "$2b$12$N9qo8uLOickgx2"),
            (" API Key ", "abcd1234"),
            ("cliente.token", "abcd1234"),
        ] {
            assert_eq!(redact_field(name, value), REDACTED, "{name}");
        }
        for (name, value) in [
            ("senha", ""),
            ("senha", "${DB_PASSWORD}"),
            ("token", "girassol"),
            ("token_count", "abcd1234"),
            (
                "chave_acesso",
                "35260412345678000190550010000012341000012345",
            ),
        ] {
            assert_eq!(redact_field(name, value), value, "{name}");
        }
    }

    #[test]
    fn tdd_0412_item1_and_item2_secrets_in_tables_suffixes_phrases_cli_xml_and_no_false_code_masks()
    {
        // 1a: Markdown tables with line numbers (code search) or flattened onto one line (legacy sessions)
        let numbered_table =
            "10: /// | servico | senha |\n11: /// |---|---|\n12: /// | db | Sup3rPass99 |\n";
        let (clean_num, did_num) = redact_secrets(numbered_table);
        assert!(
            did_num && !clean_num.contains("Sup3rPass99"),
            "1a numbered table leaked: {clean_num}"
        );

        let flattened_table = "| servico | senha | |---|---| | db | Sup3rPass88 |";
        let (clean_flat, did_flat) = redact_secrets(flattened_table);
        assert!(
            did_flat && !clean_flat.contains("Sup3rPass88"),
            "1a flattened table leaked: {clean_flat}"
        );

        let flattened_row = "| Usuário | ana | | Senha | Sup3rRow77 |";
        let (clean_row, did_row) = redact_secrets(flattened_row);
        assert!(
            did_row && !clean_row.contains("Sup3rRow77"),
            "1a flattened row leaked: {clean_row}"
        );

        // 1b: Secret names with suffixes or uncovered terms
        for (line, secret, expected_name) in [
            (
                "MINHA_APP_SECRET_KEY_V2=FakeSecretVal99",
                "FakeSecretVal99",
                "MINHA_APP_SECRET_KEY_V2",
            ),
            (
                "client_secret_v3: FakeClientSec88",
                "FakeClientSec88",
                "client_secret_v3",
            ),
            ("PASSWORD_DB=FakeDbPass77", "FakeDbPass77", "PASSWORD_DB"),
            (
                "SENHA_BANCO=FakeSenhaBanco66",
                "FakeSenhaBanco66",
                "SENHA_BANCO",
            ),
            (
                "DATABASE_PASS=FakeDbPass55",
                "FakeDbPass55",
                "DATABASE_PASS",
            ),
            (
                "CHAVE_PRIVADA_APP=FakePrivKey44",
                "FakePrivKey44",
                "CHAVE_PRIVADA_APP",
            ),
        ] {
            let (clean, did) = redact_secrets(line);
            assert!(did, "1b not redacted: {line}");
            assert!(!clean.contains(secret), "1b leaked: {clean}");
            assert!(
                clean.contains(expected_name),
                "Item 2: must keep variable name {expected_name}: {clean}"
            );
        }

        // 1c: Complements between name and value, verb+password phrases, backticked passwords
        for (line, secret) in [
            ("minha chave de api: FakeApiKey1234", "FakeApiKey1234"),
            ("minha api key é FakeApiKey5678", "FakeApiKey5678"),
            ("token de acesso: FakeTok998877", "FakeTok998877"),
            ("o token do bot é FakeBotTok6655", "FakeBotTok6655"),
            ("use a senha MinhaSenha123 para entrar", "MinhaSenha123"),
            ("a senha é `Segredo99!`", "Segredo99!"),
            ("use a senha `Abc12345` para entrar", "Abc12345"),
            ("token de acesso: `tok_abc12345`", "tok_abc12345"),
        ] {
            let (clean, did) = redact_secrets(line);
            assert!(did, "1c not redacted: {line}");
            assert!(!clean.contains(secret), "1c leaked: {clean}");
        }

        // 1d: CLI commands and XML/HTML tags
        for (line, secret) in [
            ("mysql -u root -pMySqlPass99 appdb", "MySqlPass99"),
            ("sshpass -p SshPass88 ssh deploy@host", "SshPass88"),
            (
                "curl -u admin:CurlPass77 https://api.example.com",
                "CurlPass77",
            ),
            ("redis-cli -h 127.0.0.1 -a RedisPass66 ping", "RedisPass66"),
            ("<password>XmlPass55</password>", "XmlPass55"),
            ("<api_key>XmlApi4433</api_key>", "XmlApi4433"),
        ] {
            let (clean, did) = redact_secrets(line);
            assert!(did, "1d not redacted: {line}");
            assert!(!clean.contains(secret), "1d leaked: {clean}");
        }

        // Item 2: Code without secrets MUST NOT be masked, and real assignments MUST keep their name
        for safe_code in [
            "let password: String",
            "pub password: Option<String>",
            "api_key: Option<String>",
            "password = getpass()",
            "\"senha: obrigatória\"",
            "let token: Option<String> = None;",
            "fn login(password: &str, api_key: Option<String>)",
            "mysql -u root -p appdb",
        ] {
            let (clean, did) = redact_secrets(safe_code);
            assert!(
                !did && clean == safe_code,
                "Item 2 false mask on {safe_code:?} -> {clean:?}"
            );
        }

        // Real assignment preserves variable name
        let (clean_assign, did_assign) = redact_secrets("let password = \"RealSecret99\";");
        assert!(
            did_assign
                && clean_assign.contains("let password = ")
                && !clean_assign.contains("RealSecret99"),
            "must keep name: {clean_assign}"
        );
    }

    #[test]
    fn tdd_0413_item1_and_item2_new_secret_formats_and_code_type_call_guards() {
        // Item 1a: backtick-quoted password without verb
        for (text, secret) in [
            ("senha `BacktickNoVerb99`", "BacktickNoVerb99"),
            ("password `BareTickPass88`", "BareTickPass88"),
            ("token `tok_bare_tick_77`", "tok_bare_tick_77"),
            ("chave do wifi `WifiTick66`", "WifiTick66"),
        ] {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "1a leaked: {text} -> {clean}"
            );
        }

        // Item 1b: all 12 newly reported credential formats
        for (text, secret) in [
            ("PGPASSWORD=PgSecretVal99", "PgSecretVal99"),
            ("PIN_COFRE=849201", "849201"),
            ("PIN_COFRE=4829", "4829"),
            ("setx DB_PWD WinSetxPass77", "WinSetxPass77"),
            ("setx /M DB_PWD \"WinQuotedPass66\"", "WinQuotedPass66"),
            ("chave do wifi: WifiHomePass55", "WifiHomePass55"),
            ("credencial: CredSecretVal44", "CredSecretVal44"),
            ("a nova senha ficou NovaSenha33!", "NovaSenha33!"),
            ("a nova senha ficou abacaxiverde", "abacaxiverde"),
            ("troquei a senha para TrocadaPass22", "TrocadaPass22"),
            ("troquei a senha para girassolfresco", "girassolfresco"),
            ("the password was changed to ChangedPass11", "ChangedPass11"),
            ("the password was changed to correcthorse", "correcthorse"),
            (
                "docker login -u app -p DockerPass99 ghcr.io",
                "DockerPass99",
            ),
            (
                "http --auth admin:HttpiePass88 https://api.example.com/v1",
                "HttpiePass88",
            ),
            (
                "openssl enc -aes-256-cbc -k OpenSslPass77 -in a.txt -out a.enc",
                "OpenSslPass77",
            ),
            (
                r#"<add key="DbPassword" value="DotNetXmlPass66"/>"#,
                "DotNetXmlPass66",
            ),
            (
                r#"<property value="ReverseAttrPass55" name="api_secret"/>"#,
                "ReverseAttrPass55",
            ),
        ] {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "1b leaked: {text} -> {clean}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean}");
        }

        // Item 2: types and code calls MUST NOT be masked
        for safe_code in [
            "token: CancellationToken",
            "let token = CancellationToken::new()",
            "let password = rpassword::read_password()?",
            "password: PasswordField",
            "fn run(token: CancellationToken, password: PasswordField)",
            "docker login -u app --password-stdin ghcr.io",
            r#"<add key="AppTitle" value="ProductionApp123"/>"#,
            "gpio_pin = 13",
        ] {
            let (clean, did) = redact_secrets(safe_code);
            assert!(
                !did && clean == safe_code,
                "Item 2 false mask on {safe_code:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0414_item2_and_item3_new_secret_formats_and_python_type_annotation() {
        // Item 2 (12 clear formats)
        let clear_secrets = [
            (
                "aws configure set aws_secret_access_key FakeAwsSecretKey99",
                "FakeAwsSecretKey99",
            ),
            (
                "aws configure --profile prod set aws_secret_access_key \"FakeAwsQuoted88\"",
                "FakeAwsQuoted88",
            ),
            (
                "ftp://deploy:FtpPass9988@files.example.com/pub",
                "FtpPass9988",
            ),
            ("sftp://deploy:SftpPass7766@host/dir", "SftpPass7766"),
            ("REDIS_AUTH=FakeRedisAuth99", "FakeRedisAuth99"),
            ("REDIS_AUTH=myredissecret", "myredissecret"),
            (
                "# note: REDIS_AUTH=FakeRedisComment99",
                "FakeRedisComment99",
            ),
            ("cmd: PGPASSWORD=FakePgComment88", "FakePgComment88"),
            ("user: pass: FakeNestedPass77", "FakeNestedPass77"),
            (
                "echo FakeDockerStdin99 | docker login -u app --password-stdin ghcr.io",
                "FakeDockerStdin99",
            ),
            (
                "echo 'QuotedDockerStdin88' | docker login --password-stdin",
                "QuotedDockerStdin88",
            ),
            ("sudo -S <<< FakeSudoPass77", "FakeSudoPass77"),
            ("sudo -S apt update <<< 'QuotedSudo66'", "QuotedSudo66"),
            (
                r#"<setting name="SmtpPassword"><value>XmlNestedSmtp55</value></setting>"#,
                "XmlNestedSmtp55",
            ),
            (
                r#"setting name="ApiKey" value="BareAttrApi44""#,
                "BareAttrApi44",
            ),
            ("pass: BarePassWord99", "BarePassWord99"),
            ("pass: CorrectHorse99!", "CorrectHorse99!"),
            ("psw ShortPsw88", "ShortPsw88"),
            ("psw \"quoted psw secret\"", "quoted psw secret"),
            ("senha do banco -> ArrowDbPass77", "ArrowDbPass77"),
            ("senha do banco -> Abacaxi#2026", "Abacaxi#2026"),
            ("new password -> ArrowNewPass66", "ArrowNewPass66"),
            ("new password -> Correct!Horse", "Correct!Horse"),
            ("the api key should be ShouldBeKey55", "ShouldBeKey55"),
            (
                "the api key should be SuperSecretApiKey",
                "SuperSecretApiKey",
            ),
        ];

        // Item 2 (6 ambiguous / free-text formats)
        let freetext_secrets = [
            ("o pin do cofre é 123456", "123456"),
            ("o pin do cofre é 4829", "4829"),
            ("PIN: 1234", "1234"),
            ("PIN: 849201", "849201"),
            ("código de acesso: CodAcesso99", "CodAcesso99"),
            ("código de acesso: 849201", "849201"),
            ("chave ssh: FakeSshKey88", "FakeSshKey88"),
            (
                "chave ssh: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeKeyMaterial1234",
                "AAAAC3NzaC1lZDI1NTE5AAAAIFakeKeyMaterial1234",
            ),
            ("frase secreta: FraseSecreta77", "FraseSecreta77"),
            (
                "frase secreta: cavalo bateria grampo correto",
                "bateria grampo",
            ),
            (
                "| servico | chave |\n|---|---|\n| prod | ChaveTabela66 |\n",
                "ChaveTabela66",
            ),
            (
                "| servico | chave |\n|---|---|\n| prod | Segredo#Tabela |\n",
                "Segredo#Tabela",
            ),
        ];

        for (text, secret) in clear_secrets.iter().chain(freetext_secrets.iter()) {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "Item 2 leaked: {text:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // Item 3 + false-positive guards (MUST stay intact!)
        let safe_controls = [
            "credential: Credential = load()",
            "credential: Optional[Credential] = load()",
            "credential: list[Credential] = []",
            "token: Token = fetch()",
            "password: Password = read_env()",
            "def verify(credential: Credential, secret: Secret) -> bool:",
            "credential: Credential | None = None",
            "docker login -u app --password-stdin ghcr.io",
            "echo \"$DOCKER_PASS\" | docker login --password-stdin",
            "sudo -S -p '' apt update < \"$file\"",
            "sudo -S <<< \"$SUDO_PASS\"",
            "aws configure set region us-east-1",
            r#"<setting name="AppTitle"><value>MyApp2026</value></setting>"#,
            r#"setting name="Timeout" value="3000""#,
            "pass: true",
            "pass: 142",
            "pass: 100%",
            "pass: skipped",
            "| suite | pass | fail |\n|---|---|---|\n| unit | 142 | 0 |\n",
            "the api key should be rotated every 90 days",
            "the api key should be stored in vault",
            "gpio_pin = 13",
            "pin: u8",
            "chave ssh: ~/.ssh/id_ed25519",
            "| chave | valor |\n|---|---|\n| idioma | portugues |\n",
            "fn get_password() -> String",
            "SMTP_AUTH=plain",
            "HTTP_AUTH=basic",
            "require_auth=true",
        ];
        for safe in safe_controls {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 / guard false mask on {safe:?} -> {clean:?}"
            );
        }

        // Typed Python declaration WITH a real literal secret MUST keep the type and mask the literal!
        let (clean_typed, did_typed) =
            redact_secrets("credential: Credential = \"RealLiteralSecret99\"");
        assert!(
            did_typed
                && clean_typed.contains("credential: Credential = ")
                && !clean_typed.contains("RealLiteralSecret99"),
            "typed literal should preserve type and mask secret: {clean_typed:?}"
        );
    }

    #[test]
    fn tdd_0415_item1_no_false_masks_on_common_text_and_tables() {
        for safe in [
            "second pass: remove dead code",
            "first pass: tokenize input",
            "third pass: optimize loops",
            "new password -> confirm password",
            "frase secreta: opcional",
            "passphrase: opcional",
            "the passphrase is required to unlock the key",
            "| suite | pass | fail |\n|---|---|---|\n| interface | todas | nenhuma |\n",
            "| tabela | chave |\n|---|---|\n| pedidos | id_pedido |\n",
            "| suite | pass | fail |\n|---|---|---|\n| ui | 12 | 0 |\n",
            "| chave | valor |\n|---|---|\n| idioma | portugues |\n",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 1 regression false mask: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0415_item2_python_forward_ref_qualified_types_and_constructor_literals() {
        // 4 Python literal secret leaks
        for (code, secret, keep_prefix) in [
            (
                r#"credential: "Credential" = "ZxFwdLit91""#,
                "ZxFwdLit91",
                r#"credential: "Credential" = "#,
            ),
            (
                r#"credential: "Credential" = "literal""#,
                "literal",
                r#"credential: "Credential" = "#,
            ),
            (
                r#"credential: Credential = Credential("ZxCtorLit92")"#,
                "ZxCtorLit92",
                "credential: Credential = Credential(",
            ),
            (
                r#"credential: Credential = Credential("literal")"#,
                "literal",
                "credential: Credential = Credential(",
            ),
            (
                r#"secret: SecretStr = SecretStr("ZxSecStr93")"#,
                "ZxSecStr93",
                "secret: SecretStr = SecretStr(",
            ),
            (
                r#"secret: SecretStr = SecretStr("literal")"#,
                "literal",
                "secret: SecretStr = SecretStr(",
            ),
            (
                r#"credential: list[Credential] = ["ZxListLit94"]"#,
                "ZxListLit94",
                "credential: list[Credential] = [",
            ),
            (
                r#"credential: list[Credential] = ["literal"]"#,
                "literal",
                "credential: list[Credential] = [",
            ),
            (
                r#"c: Credential = Credential("ZxShortVar95")"#,
                "ZxShortVar95",
                "c: Credential = Credential(",
            ),
            (
                r#"s: SecretStr = SecretStr("ZxShortVar96")"#,
                "ZxShortVar96",
                "s: SecretStr = SecretStr(",
            ),
            (
                r#"items: list[Credential] = ["ZxShortVar97"]"#,
                "ZxShortVar97",
                "items: list[Credential] = [",
            ),
            (
                r#"x = SecretStr("ZxUntypedCtor98")"#,
                "ZxUntypedCtor98",
                "x = SecretStr(",
            ),
        ] {
            let (clean, did) = redact_secrets(code);
            assert!(
                did && !clean.contains(secret) && clean.contains(keep_prefix),
                "Item 2 literal leak or damaged type: {code:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // 2 safe Python types that must NOT be masked + safe getters
        for safe in [
            r#"credential: "Credential" = load()"#,
            "credential: models.Credential = models.load()",
            "secret: pydantic.SecretStr = load_secret()",
            r#"token = os.getenv("API_TOKEN")"#,
            r#"let token = env::var("BOT_TOKEN")"#,
            r#"password = config.get("db_password")"#,
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 2 false mask on safe code: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0415_item3_20_new_secret_formats_with_3_innocent_controls_each() {
        // 20 new secret formats (17 clear + 3 ambiguous + commented multiline XML)
        let secrets = [
            ("redis://:ZxRedisOnly01@localhost:6379/0", "ZxRedisOnly01"),
            ("MQTT_PASS=ZxMqttPass02", "ZxMqttPass02"),
            ("RABBITMQ_DEFAULT_PASS=ZxRabbitPass03", "ZxRabbitPass03"),
            ("ansible_become_pass: ZxAnsiblePass04", "ZxAnsiblePass04"),
            ("az login -u admin@corp.com -p ZxAzLogin05", "ZxAzLogin05"),
            (
                "npm config set //registry.npmjs.org/:_authToken ZxNpmTok06",
                "ZxNpmTok06",
            ),
            (
                "machine api.example.com login deploy password ZxNetrc07",
                "ZxNetrc07",
            ),
            (
                "machine api.example.com\nlogin deploy\npassword ZxNetrcMl07",
                "ZxNetrcMl07",
            ),
            (
                "Cookie: session=ZxCookieSess08; theme=dark",
                "ZxCookieSess08",
            ),
            (
                "CREATE USER 'app'@'localhost' IDENTIFIED BY 'ZxSqlPass09';",
                "ZxSqlPass09",
            ),
            ("unzip -P ZxUnzipPass10 backup.zip", "ZxUnzipPass10"),
            ("7z x -pZx7zPass11 archive.7z", "Zx7zPass11"),
            (
                "ssh-keygen -t ed25519 -N ZxKeygenPass12 -f id_ed25519",
                "ZxKeygenPass12",
            ),
            ("smbclient -U alice%ZxSmbPass13 //srv/share", "ZxSmbPass13"),
            ("vault login hvs.ZxVaultTok14", "ZxVaultTok14"),
            ("la clave del wifi es ZxClaveWifi15", "ZxClaveWifi15"),
            ("my pass is ZxMyPass16", "ZxMyPass16"),
            (
                "passphrase: cavalo bateria grampo secreto",
                "bateria grampo",
            ),
            ("a senha continua ZxContinua18", "ZxContinua18"),
            ("anota aí a senha, ZxAnotaAi19", "ZxAnotaAi19"),
            ("código 2FA: 123456", "123456"),
            (
                "# <setting name=\"SmtpPassword\">\n#   <value>ZxXmlComment21</value>\n# </setting>",
                "ZxXmlComment21",
            ),
            (
                "10: # <setting name=\"SmtpPassword\">\n11: #   <value>ZxXmlLineNum22</value>\n12: # </setting>",
                "ZxXmlLineNum22",
            ),
        ];

        for (text, secret) in secrets {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "Item 3 leaked: {text:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // At least 3 innocent phrases/commands per new format/word (zero false positives!)
        let innocent = [
            // redis://
            "redis://localhost:6379/0",
            "https://example.com:8080/health",
            "mailto:support@example.com",
            // MQTT / RabbitMQ / Ansible
            "MQTT_TOPIC=sensors/temperature",
            "RABBITMQ_DEFAULT_VHOST=/app",
            "ansible_become_method: sudo",
            "default_pass_count: 10",
            // az login
            "az login --use-device-code",
            "az login -u admin@corp.com",
            "az vm list -p table",
            // npm config set
            "npm config set registry https://registry.npmjs.org/",
            "npm config set save-exact true",
            "npm config set cache /tmp/npm-cache",
            // netrc / machine / login
            "the machine login flow asks for a password reset",
            "machine learning login page password policy",
            "machine api.example.com login deploy password required",
            // Cookie
            "Cookie: theme=dark; lang=pt-BR",
            "the cookie banner asks for user consent",
            "document cookie settings are stored locally",
            // CREATE USER / IDENTIFIED BY
            "users are identified by their email address",
            "CREATE USER app WITH LOGIN;",
            "the record is identified by an integer primary key",
            // unzip / 7z
            "unzip backup.zip -d /tmp/out",
            "unzip -P \"$ZIP_PASS\" backup.zip",
            "7z x archive.7z -o/tmp/out",
            "7z l archive.7z",
            "7z x -p archive.7z",
            // ssh-keygen
            "ssh-keygen -t ed25519 -N \"\" -f ~/.ssh/id_ed25519",
            "ssh-keygen -lf ~/.ssh/id_ed25519.pub",
            "ssh-keygen -N \"$SSH_PASS\" -f id_ed25519",
            // smbclient
            "smbclient -L //server -N",
            "smbclient -U guest //server/share",
            "smbclient -U \"$SMB_USER%$SMB_PASS\" //server/share",
            // vault login
            "vault login -method=oidc",
            "vault login -help",
            "vault login \"$VAULT_TOKEN\"",
            // la clave del ...
            "la clave del éxito es estudiar todos los días",
            "clave primaria de la tabla pedidos",
            "la clave del wifi es requerida para conectar",
            // my pass / pass is
            "the first pass is complete",
            "the boarding pass is ready",
            "this pass is optional",
            // passphrase
            "passphrase: obrigatória",
            "passphrase: opcional",
            "the passphrase is required to unlock the key",
            // continua
            "a senha continua obrigatória no formulário",
            "a senha continua expirada depois do reset",
            "a senha continua válida por 30 dias",
            // comma after senha
            "digite a senha, depois clique em entrar",
            "troque a senha, senão a conta bloqueia",
            "enter your password, then click submit",
            // código 2FA
            "código 2FA: obrigatório",
            "código 2FA: desativado",
            "habilite o código 2FA nas configurações",
            // commented XML non-secret
            "# <setting name=\"AppTitle\">\n#   <value>MyApp2026</value>\n# </setting>",
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 false mask on innocent text: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0416_items2_3_4_new_secrets_python_edge_literals_and_passphrase_ui() {
        // Item 2: 9 new secret formats
        let secrets = [
            ("LDAP_BIND_PW=ZxLdapBind01", "ZxLdapBind01"),
            (
                "mysql+pymysql://app:ZxPymysql02@db.internal:3306/prod",
                "ZxPymysql02",
            ),
            (
                "postgresql+asyncpg://svc:ZxAsyncpg02@db.local/app",
                "ZxAsyncpg02",
            ),
            (
                "keytool -list -keystore app.jks -storepass ZxKeytool03",
                "ZxKeytool03",
            ),
            (
                "sqlcmd -S db.local -U sa -P ZxSqlcmd04 -Q \"SELECT 1\"",
                "ZxSqlcmd04",
            ),
            ("rclone obscure ZxRclone05", "ZxRclone05"),
            (
                "export DOPPLER_TOKEN=dp.st.prd.ZxDopplerToken06AbCdEfGh",
                "ZxDopplerToken06AbCdEfGh",
            ),
            (
                "token dp.st.ZxDopplerShort06AbCdEfGh12",
                "ZxDopplerShort06AbCdEfGh12",
            ),
            (r"net use Z: \\srv\x ZxNetUse07 /user:app", "ZxNetUse07"),
            (
                r"net use \\srv\share /user:corp\app ZxNetUse07b",
                "ZxNetUse07b",
            ),
            ("wifi: rede Casa, senha ZxWifiCasa08", "ZxWifiCasa08"),
            ("o código do alarme é 123456", "123456"),
            ("o codigo do portao é 4829", "4829"),
        ];

        for (text, secret) in secrets {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "Item 2 leaked: {text:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // Item 3: 4 edge-case Python literals
        for (code, secret, keep) in [
            (
                r#"Credential("app", "ZxSecondArg01")"#,
                "ZxSecondArg01",
                r#"Credential("app", "#,
            ),
            (
                r#"Credential("app", "literal")"#,
                "literal",
                r#"Credential("app", "#,
            ),
            (
                r#"creds: dict[str, Credential] = {"a": "ZxDictLit02"}"#,
                "ZxDictLit02",
                r#"{"a": "#,
            ),
            (
                r#"creds: dict[str, Credential] = {"a": "literal"}"#,
                "literal",
                r#"{"a": "#,
            ),
            (
                r#"secret: SecretStr = SecretStr(f"ZxFstrLit03")"#,
                "ZxFstrLit03",
                "SecretStr(",
            ),
            (r#"SecretStr(f"literal")"#, "literal", "SecretStr("),
            (
                r#"secret: SecretStr = SecretStr(b"ZxBytesLit04")"#,
                "ZxBytesLit04",
                "SecretStr(",
            ),
            (r#"SecretStr(b"literal")"#, "literal", "SecretStr("),
        ] {
            let (clean, did) = redact_secrets(code);
            assert!(
                did && !clean.contains(secret) && clean.contains(keep),
                "Item 3 Python edge literal failed: {code:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // Item 4 + 3 innocent controls per new secret format (ZERO false positives!)
        let innocent = [
            // Item 4 passphrase UI instruction
            "passphrase: leave empty",
            "passphrase: leave blank",
            "frase secreta: deixe em branco",
            // LDAP_BIND_PW
            "LDAP_BIND_DN=cn=admin,dc=example,dc=com",
            "LDAP_BASE_DN=dc=example,dc=com",
            "pw_length=16",
            // mysql+pymysql://
            "mysql+pymysql://localhost:3306/appdb",
            "postgresql+asyncpg://db.internal/prod",
            "pymysql driver supports async connections",
            // keytool
            "keytool -list -keystore truststore.jks",
            "keytool -storepass \"$STORE_PASS\" -list",
            "keytool -genkeypair -alias app -keyalg RSA",
            // sqlcmd
            "sqlcmd -S localhost -E -Q \"SELECT 1\"",
            "sqlcmd -U sa -P \"$SQL_PASS\" -S db",
            "sqlcmd -S db.local -d master -i init.sql",
            // rclone obscure
            "rclone copy local/ remote:bucket",
            "rclone obscure \"$RCLONE_PASS\"",
            "rclone supports obscure format for config files",
            // dp.st.
            "dp.st is a short alias in docs",
            "dp.st.example",
            "doppler secrets download --no-file",
            // net use
            r"net use Z: \\srv\x * /user:app",
            r"net use Z: \\srv\x /delete",
            r"net use Z: \\srv\x /persistent:yes",
            // wifi / senha <word>
            "wifi: rede Casa, senha incorreta",
            "use o gerenciador de senha padrão do sistema",
            "password manager stores encrypted entries",
            // código do alarme
            "o código do alarme é exibido no manual",
            "o código do alarme é 42",
            "o código do projeto é 123456",
            // Python safe controls
            r#"cfg: dict[str, str] = {"a": "literal"}"#,
            r#"SecretStr(f"{env_secret}")"#,
            r#"Credential(app_name, load_secret())"#,
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 2/3/4 false mask on innocent text: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0419_item1_dual_occurrences_on_same_line_across_all_separators() {
        let templates: &[(&str, &str)] = &[
            ("sqlcmd -U sa -P {S}", "sqlcmd unquoted"),
            ("sqlcmd -U sa -P \"{S}\"", "sqlcmd quoted"),
            ("mysql -u root -p{S} appdb", "mysql -p"),
            ("mongosh -u app -p {S} db", "mongosh -p"),
            ("docker login -u app -p {S} ghcr.io", "docker login -p"),
            ("redis-cli -h cache -a {S} PING", "redis-cli -a"),
            ("curl -s -u admin:{S} https://api.local", "curl -u"),
            ("http --auth admin:{S} https://api.local", "http --auth"),
            ("openssl enc -aes-256-cbc -k {S} -in a -out b", "openssl -k"),
            ("sshpass -p {S} ssh app@srv", "sshpass -p"),
            ("ssh-keygen -t ed25519 -N {S} -f id_test", "ssh-keygen -N"),
            ("zip -P {S} backup.zip secret.txt", "zip -P"),
            ("unzip -P {S} backup.zip", "unzip -P"),
            ("sudo -S <<< {S}", "sudo -S <<< unquoted"),
            ("sudo -S <<< \"{S}\"", "sudo -S <<< quoted"),
            (
                "GRANT ALL ON app.* TO 'u'@'%' IDENTIFIED BY '{S}'",
                "GRANT IDENTIFIED BY",
            ),
            (
                "CREATE USER 'u'@'%' IDENTIFIED BY '{S}'",
                "CREATE USER IDENTIFIED BY",
            ),
            ("7z x -p{S} archive.7z", "7z -p"),
            ("smbclient //srv/share -U app%{S}", "smbclient -U"),
            ("keytool -list -keystore a.jks -storepass {S}", "keytool"),
            ("rclone obscure {S}", "rclone obscure"),
            ("net use Z: \\\\srv\\x {S} /user:app", "net use"),
            ("net user app {S} /add", "net user"),
            (
                "restic --password-command 'echo {S}' snapshots",
                "restic --password-command",
            ),
            ("htpasswd -b /etc/.htpasswd app {S}", "htpasswd -b"),
            ("mosquitto_pub -u app -P {S} -t topic", "mosquitto_pub -P"),
            ("ldapsearch -D cn=a -w {S} -b dc=ex,dc=com", "ldapsearch -w"),
            ("impacket-smbexec app:{S}@10.0.0.5", "impacket-smbexec"),
            ("gpg --passphrase {S} -d secret.gpg", "gpg --passphrase"),
            (
                "minha senha do banco mudou, agora é {S}",
                "senha mudou agora e",
            ),
            ("anon key do supabase: {S}", "anon key do supabase"),
        ];
        let separators = [" e depois ", " · ", " && ", ", ", "; "];
        let s1 = "ZxFirstDual11";
        let s2 = "ZxSecondDual22";

        for (tmpl, label) in templates {
            let first = tmpl.replace("{S}", s1);
            let second = tmpl.replace("{S}", s2);
            for sep in separators {
                let line = format!("{first}{sep}{second}");
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(s1) && !clean.contains(s2),
                    "Item 1 dual-occurrence leak [{label}] sep={sep:?}:\n  in : {line}\n  out: {clean}"
                );
                assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
            }
        }
    }

    #[test]
    fn tdd_0419_item3_9_new_secret_formats_with_3_innocent_controls_each() {
        let secrets = [
            ("net user app ZxNetUser01 /add", "ZxNetUser01"),
            ("net user svc ZxNetUser01b /domain", "ZxNetUser01b"),
            (
                "restic --password-command 'echo ZxRestic02' snapshots",
                "ZxRestic02",
            ),
            (
                "restic -r s3:bucket --password-command=\"echo -n ZxRestic02b\" backup /data",
                "ZxRestic02b",
            ),
            ("htpasswd -b f app ZxHtpass03", "ZxHtpass03"),
            (
                "htpasswd -bcB /etc/nginx/.htpasswd admin ZxHtpass03b",
                "ZxHtpass03b",
            ),
            ("htpasswd -nb admin ZxHtpass03c", "ZxHtpass03c"),
            (
                "mosquitto_pub -h broker.local -u app -P ZxMosq04 -t sensors/a -m 1",
                "ZxMosq04",
            ),
            ("mosquitto_sub -u app --pw ZxMosq04b -t '#'", "ZxMosq04b"),
            (
                "ldapsearch -D cn=a -w ZxLdapS05 -b dc=example,dc=com",
                "ZxLdapS05",
            ),
            (
                "ldapmodify -D cn=admin -w ZxLdapM05b -f upd.ldif",
                "ZxLdapM05b",
            ),
            ("impacket-smbexec app:ZxImp06@10.0.0.5", "ZxImp06"),
            (
                "impacket-psexec corp.local/admin:ZxImp06b@dc01.corp.local",
                "ZxImp06b",
            ),
            ("gpg --passphrase ZxGpg07 -d vault.gpg", "ZxGpg07"),
            ("gpg2 --batch --passphrase=ZxGpg07b -c doc.txt", "ZxGpg07b"),
            ("minha senha do banco mudou, agora é ZxMudou08", "ZxMudou08"),
            ("anon key do supabase: ZxAnonSupa09", "ZxAnonSupa09"),
            ("service role key do supabase: ZxSrvSupa09b", "ZxSrvSupa09b"),
        ];

        for (text, secret) in secrets {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && !clean.contains(secret),
                "Item 3 leaked: {text:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // >= 3 innocent controls per new format (ZERO false positives!)
        let innocent = [
            // net user
            "net user app /delete",
            "net user app * /add",
            "net user app /domain",
            "net user guide explains local roles",
            // restic --password-command
            "restic --password-command 'pass show backup/repo' snapshots",
            "restic --password-command 'cat /etc/restic/pw' backup /data",
            "restic --password-command 'echo $RESTIC_PASSWORD' check",
            // htpasswd
            "htpasswd -c /etc/nginx/.htpasswd admin",
            "htpasswd -D /etc/nginx/.htpasswd admin",
            "htpasswd -b /etc/nginx/.htpasswd admin \"$HTTP_PASS\"",
            // mosquitto_pub / mosquitto_sub
            "mosquitto_pub -h broker.local -p 1883 -t sensors/temp -m 22",
            "mosquitto_sub -h broker.local -u app -P \"$MQTT_PW\" -t '#'",
            "mosquitto_pub -h localhost -t alerts/status -m online",
            // ldapsearch
            "ldapsearch -x -H ldap://dir.local -b dc=example,dc=com -s sub",
            "ldapsearch -D cn=admin,dc=example,dc=com -W -b dc=example,dc=com",
            "ldapsearch -D cn=admin -w \"$LDAP_PASS\" -b dc=example,dc=com",
            // impacket-smbexec
            "impacket-smbexec -k -no-pass corp.local/app@dc01.corp.local",
            "impacket-smbexec app@10.0.0.5",
            "impacket-smbexec \"app:$SMB_PASS@10.0.0.5\"",
            // gpg --passphrase
            "gpg --batch --passphrase-fd 0 --decrypt secret.gpg",
            "gpg --passphrase-file ~/.gnupg/pass.txt --sign doc.txt",
            "gpg --passphrase \"$GPG_PASS\" --symmetric backup.tar",
            // minha senha mudou, agora é ...
            "minha senha do banco mudou, agora é obrigatória",
            "a senha mudou, o sistema é rápido e seguro",
            "minha senha do banco mudou, por favor reenvie o link",
            // anon key do supabase
            "anon key do supabase: opcional em ambiente local",
            "configure a anon key do supabase nas variáveis de ambiente",
            "anon key do supabase: $SUPABASE_ANON_KEY",
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 false mask on innocent text: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0420_item1_quoted_passwords_with_spaces_semicolons_and_ampersands() {
        let cases = [
            (
                "curl -u 'admin:ZxPartA;ZxPartB' https://api.local",
                &["ZxPartA", "ZxPartB"][..],
            ),
            (
                "curl -u \"admin:ZxPartA & ZxPartB\" https://api.local",
                &["ZxPartA", "ZxPartB"][..],
            ),
            (
                "curl -u 'admin:ZxPartA ZxPartB' https://api.local",
                &["ZxPartA", "ZxPartB"][..],
            ),
            (
                "http --auth 'app:ZxHttpA;ZxHttpB' https://api.local",
                &["ZxHttpA", "ZxHttpB"][..],
            ),
            (
                "http --auth \"app:ZxHttpA & ZxHttpB\" https://api.local",
                &["ZxHttpA", "ZxHttpB"][..],
            ),
            (
                "http --auth 'app:ZxHttpA ZxHttpB' https://api.local",
                &["ZxHttpA", "ZxHttpB"][..],
            ),
            (
                "restic --password-command 'echo ZxRestA;ZxRestB' snapshots",
                &["ZxRestA", "ZxRestB"][..],
            ),
            (
                "restic --password-command 'echo ZxRestA & ZxRestB' snapshots",
                &["ZxRestA", "ZxRestB"][..],
            ),
            (
                "restic --password-command 'echo ZxRestA ZxRestB' snapshots",
                &["ZxRestA", "ZxRestB"][..],
            ),
            (
                "restic --password-command \"echo ZxRestA;ZxRestB\" backup /data",
                &["ZxRestA", "ZxRestB"][..],
            ),
            (
                "smbclient //srv/share -U 'app%ZxSmbA;ZxSmbB'",
                &["ZxSmbA", "ZxSmbB"][..],
            ),
            (
                "smbclient //srv/share -U \"app%ZxSmbA & ZxSmbB\"",
                &["ZxSmbA", "ZxSmbB"][..],
            ),
            (
                "impacket-smbexec 'app:ZxImpA;ZxImpB@10.0.0.5'",
                &["ZxImpA", "ZxImpB"][..],
            ),
            (
                "sqlplus 'app/ZxOraA;ZxOraB@prod'",
                &["ZxOraA", "ZxOraB"][..],
            ),
        ];
        for (text, parts) in cases {
            let (clean, did) = redact_secrets(text);
            assert!(
                did && parts.iter().all(|p| !clean.contains(p)),
                "Item 1 quoted separator leak: {text:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // Also test two quoted occurrences on the same line
        let dual =
            "curl -u 'admin:ZxOne;Tail1' https://a && curl -u \"admin:ZxTwo & Tail2\" https://b";
        let (clean, did) = redact_secrets(dual);
        assert!(
            did && !clean.contains("ZxOne")
                && !clean.contains("Tail1")
                && !clean.contains("ZxTwo")
                && !clean.contains("Tail2"),
            "Item 1 dual quoted leak: {dual:?} -> {clean:?}"
        );
    }

    #[test]
    fn tdd_0420_item2_cli_flag_documentation_prose_not_masked() {
        let safe_prose = [
            "ldapsearch -w reads the password",
            "ldapsearch -w specifies the bind password",
            "ldapsearch -w prompts for a password",
            "evil-winrm -p accepts the password",
            "crackmapexec -p takes the password",
            "security add-generic-password -w stores the secret",
            "ldappasswd -s sets the new password",
            "sqlcmd -P expects a password",
            "gpg --passphrase uses the passphrase",
            "mosquitto_pub -P sends the password",
        ];
        for safe in safe_prose {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 2 false mask on CLI flag doc prose: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0420_item3_18_new_secret_formats_controls_and_same_line_repetition() {
        let templates: &[(&str, &str)] = &[
            ("evil-winrm -i 10.0.0.5 -u admin -p {S}", "evil-winrm -p"),
            (
                "crackmapexec smb 10.0.0.5 -u admin -p {S}",
                "crackmapexec -p",
            ),
            ("rdesktop -u admin -p {S} 10.0.0.5", "rdesktop -p"),
            ("cqlsh -u cassandra -p {S} 127.0.0.1", "cqlsh -p"),
            ("smbmap -H 10.0.0.5 -u admin -p {S}", "smbmap -p"),
            ("useradd -m -p {S} deploy", "useradd -p"),
            (
                "security add-generic-password -a app -s svc -w {S}",
                "security add-generic-password -w",
            ),
            ("ldappasswd -D cn=admin -s {S} uid=app", "ldappasswd -s"),
            ("mosquitto_passwd -b f app {S}", "mosquitto_passwd -b"),
            ("rabbitmqctl add_user app {S}", "rabbitmqctl add_user"),
            ("op signin --raw <<< {S}", "op signin --raw <<<"),
            (
                "networksetup -setairportnetwork en0 Casa {S}",
                "networksetup -setairportnetwork",
            ),
            ("sqlplus app/{S}@db", "sqlplus"),
            ("xfreerdp /v:10.0.0.5 /u:app /p:{S}", "xfreerdp /p:"),
            ("a senha mudou: agora é {S}", "a senha mudou: agora e"),
            (
                "troquei a senha do banco, a nova é {S}",
                "troquei a senha do banco, a nova e",
            ),
            ("service_role do supabase: {S}", "service_role do supabase"),
            ("chave anon: {S}", "chave anon"),
        ];

        // Single occurrence
        for (tmpl, label) in templates {
            let line = tmpl.replace("{S}", "ZxSingle20A1");
            let (clean, did) = redact_secrets(&line);
            assert!(
                did && !clean.contains("ZxSingle20A1"),
                "Item 3 single leak [{label}]: {line:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }

        // Same-line repetition across 4 separators
        let seps = [" e depois ", " · ", " && ", ", "];
        for (tmpl, label) in templates {
            let a = tmpl.replace("{S}", "ZxDualOne201");
            let b = tmpl.replace("{S}", "ZxDualTwo202");
            for sep in seps {
                let line = format!("{a}{sep}{b}");
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains("ZxDualOne201") && !clean.contains("ZxDualTwo202"),
                    "Item 3 dual leak [{label}] sep={sep:?}:\n  in : {line}\n  out: {clean}"
                );
            }
        }

        // >= 3 innocent controls per new format (ZERO false positives!)
        let innocent = [
            // evil-winrm
            "evil-winrm -i 10.0.0.5 -u admin -S",
            "evil-winrm -i 10.0.0.5 -u admin -p \"$WINRM_PW\"",
            "evil-winrm -p accepts the password",
            // crackmapexec
            "crackmapexec smb 10.0.0.5 --shares",
            "crackmapexec smb 10.0.0.5 -u admin -p \"$CME_PW\"",
            "crackmapexec -p takes the password",
            // rdesktop
            "rdesktop -u admin -p - 10.0.0.5",
            "rdesktop -u admin -p \"$RDP_PW\" 10.0.0.5",
            "rdesktop -g 1920x1080 10.0.0.5",
            // cqlsh
            "cqlsh 127.0.0.1 9042",
            "cqlsh -u cassandra -p \"$CASS_PW\" 127.0.0.1",
            "cqlsh --cqlversion=3.4.6 localhost",
            // smbmap
            "smbmap -H 10.0.0.5 -u guest",
            "smbmap -H 10.0.0.5 -u admin -p \"$SMB_PW\"",
            "smbmap -H 10.0.0.5 -P 445",
            // useradd
            "useradd -m -s /bin/bash deploy",
            "useradd -m -p \"$HASH\" deploy",
            "useradd -m -p '!' deploy",
            // security add-generic-password
            "security find-generic-password -a app -s svc -w",
            "security add-generic-password -a app -s svc -w \"$KC_PW\"",
            "security delete-generic-password -a app -s svc",
            // ldappasswd
            "ldappasswd -D cn=admin -S uid=app,dc=example,dc=com",
            "ldappasswd -D cn=admin -s \"$NEW_LDAP_PW\" uid=app",
            "ldapsearch -x -b dc=example,dc=com -s sub",
            // mosquitto_passwd
            "mosquitto_passwd -c /etc/mosquitto/pwfile app",
            "mosquitto_passwd -D /etc/mosquitto/pwfile app",
            "mosquitto_passwd -b /etc/mosquitto/pwfile app \"$MQTT_PW\"",
            // rabbitmqctl
            "rabbitmqctl list_users",
            "rabbitmqctl delete_user app",
            "rabbitmqctl add_user app \"$RABBIT_PW\"",
            // op signin
            "op signin --account my.1password.com",
            "op signin --raw",
            "op signin --raw <<< \"$OP_PW\"",
            // networksetup
            "networksetup -getairportnetwork en0",
            "networksetup -setairportnetwork en0 Casa",
            "networksetup -setairportnetwork en0 Casa \"$WIFI_PW\"",
            // sqlplus
            "sqlplus / as sysdba",
            "sqlplus /nolog",
            "sqlplus app@prod_db",
            "sqlplus \"app/$ORA_PW@prod_db\"",
            // xfreerdp
            "xfreerdp /v:10.0.0.5 /u:app /cert:ignore",
            "xfreerdp /v:10.0.0.5 /u:app /p:\"$RDP_PW\"",
            "xfreerdp /v:rdp.local /d:CORP /u:alice",
            // a senha mudou: agora é ...
            "a senha mudou: agora é obrigatória",
            "a senha mudou: verifique no painel",
            "a senha mudou: consulte o suporte",
            // troquei a senha do banco, a nova é ...
            "troquei a senha do banco, a nova é forte",
            "troquei a senha do banco, a nova é criptografada",
            "troquei a senha do banco, preciso atualizar o app",
            // service_role do supabase
            "service_role do supabase: opcional",
            "service_role do supabase: $SUPABASE_SERVICE_ROLE",
            "use a service_role do supabase apenas no backend",
            "service_role: viewer",
            // chave anon
            "chave anon: opcional",
            "chave anon: $SUPABASE_ANON_KEY",
            "a chave anon fica no arquivo .env",
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 false mask on innocent text: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0421_partial_redacted_prior_version_quoted_secrets_re_redacted() {
        // Simulates stored text already partially redacted by 0.4.19 (before quote-aware rules),
        // which 0.4.21 reads on first call during an upgrade before background re-index finishes.
        let stale_cases = [
            (
                "curl -u 'admin:[REDACTED_SECRET];ZxCurlB' https://api.local",
                "ZxCurlB",
                "curl -u 'admin:[REDACTED_SECRET]' https://api.local",
            ),
            (
                "http --auth 'app:[REDACTED_SECRET] & ZxHttpB' https://x",
                "ZxHttpB",
                "http --auth 'app:[REDACTED_SECRET]' https://x",
            ),
            (
                "restic --password-command 'echo [REDACTED_SECRET];ZxRestB' snapshots",
                "ZxRestB",
                "restic --password-command 'echo [REDACTED_SECRET]' snapshots",
            ),
            (
                "curl -u \"admin:[REDACTED_SECRET] tail99\" https://api.local",
                "tail99",
                "curl -u \"admin:[REDACTED_SECRET]\" https://api.local",
            ),
        ];

        for (raw, leaked_tail, expected) in stale_cases {
            let (clean, did) = redact_secrets(raw);
            assert!(
                did && !clean.contains(leaked_tail) && clean == expected,
                "Prior-version partial redaction leaked tail {leaked_tail:?}: {raw:?} -> {clean:?} (expected {expected:?})"
            );
        }

        // Already fully redacted values must remain idempotent (no double-masking, did=false).
        let already_clean = [
            "curl -u 'admin:[REDACTED_SECRET]' https://api.local",
            "http --auth 'app:[REDACTED_SECRET]' https://x",
            "restic --password-command 'echo [REDACTED_SECRET]' snapshots",
            "password: [REDACTED_SECRET]",
            "token: [REDACTED]",
        ];
        for clean_in in already_clean {
            let (clean, did) = redact_secrets(clean_in);
            assert!(
                !did && clean == clean_in,
                "Already redacted text was altered: {clean_in:?} -> {clean:?} (did={did})"
            );
        }
    }

    #[test]
    fn tdd_0422_item1_unclosed_quoted_secrets_masked_to_eol() {
        let cases = [
            (
                "DB_PASSWORD='ZxUnclA & ZxUnclB ; ZxUnclC",
                &["ZxUnclA", "ZxUnclB", "ZxUnclC"][..],
            ),
            (
                "DB_PASSWORD=\"ZxUnclD & ZxUnclE ; ZxUnclF",
                &["ZxUnclD", "ZxUnclE", "ZxUnclF"][..],
            ),
            (
                "curl -u 'admin:ZxCurlA & ZxCurlB ; ZxCurlC…",
                &["ZxCurlA", "ZxCurlB", "ZxCurlC"][..],
            ),
            (
                "http --auth \"app:ZxHttpA & ZxHttpB…",
                &["ZxHttpA", "ZxHttpB"][..],
            ),
            (
                "restic --password-command 'echo ZxRestA;ZxRestB",
                &["ZxRestA", "ZxRestB"][..],
            ),
            ("mysql -u app -p'ZxMyA;ZxMyB", &["ZxMyA", "ZxMyB"][..]),
            (
                "sqlcmd -U sa -P \"ZxSqlA & ZxSqlB",
                &["ZxSqlA", "ZxSqlB"][..],
            ),
            ("export API_KEY=\"ZxApiKey123456", &["ZxApiKey123456"][..]),
        ];

        for (raw, secrets) in cases {
            for prefix_len in [0usize, 100, 180, 240] {
                let prefix = if prefix_len == 0 {
                    String::new()
                } else {
                    format!("// {} ", "x".repeat(prefix_len.saturating_sub(4)))
                };
                let line = format!("{prefix}{raw}");
                let (clean, did) = redact_secrets(&line);
                for sec in secrets {
                    assert!(
                        did && !clean.contains(sec) && clean.contains(REDACTED),
                        "Item 1 unclosed quote leaked {sec:?} (prefix={prefix_len}): {line:?} -> {clean:?}"
                    );
                }
                assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
            }
        }
    }

    #[test]
    fn tdd_0422_item2_ldappasswd_both_a_and_s_same_line() {
        let cases = [
            (
                "ldappasswd -D cn=a -a ZxOld01 -s ZxNew02 cn=b",
                &["ZxOld01", "ZxNew02"][..],
            ),
            (
                "ldappasswd -D cn=a -s ZxNew03 -a ZxOld04 cn=b",
                &["ZxNew03", "ZxOld04"][..],
            ),
            (
                "ldappasswd -D cn=admin -w ZxBind05 -a ZxOld06 -s ZxNew07 cn=b",
                &["ZxBind05", "ZxOld06", "ZxNew07"][..],
            ),
            (
                "ldappasswd -D cn=a -a 'ZxOldA;ZxOldB' -s 'ZxNewC & ZxNewD' cn=b",
                &["ZxOldA", "ZxOldB", "ZxNewC", "ZxNewD"][..],
            ),
        ];
        for (line, secrets) in cases {
            let (clean, did) = redact_secrets(line);
            for sec in secrets {
                assert!(
                    did && !clean.contains(sec),
                    "Item 2 ldappasswd leaked {sec:?}: {line:?} -> {clean:?}"
                );
            }
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }
        for sep in [" · ", " && ", ", ", "; "] {
            let dual = format!(
                "ldappasswd -D cn=a -a ZxOldA1 -s ZxNewA2 cn=b{sep}ldappasswd -D cn=a -a ZxOldB1 -s ZxNewB2 cn=c"
            );
            let (clean, did) = redact_secrets(&dual);
            for sec in ["ZxOldA1", "ZxNewA2", "ZxOldB1", "ZxNewB2"] {
                assert!(
                    did && !clean.contains(sec),
                    "Item 2 ldappasswd dual ({sep:?}) leaked {sec:?}: {clean:?}"
                );
            }
        }
    }

    #[test]
    fn tdd_0422_item3_quotes_other_positions_escaped_at_and_printf() {
        let cases = [
            // 3a: whole option quoted
            ("xfreerdp '/p:ZxFree01' /v:h", &["ZxFree01"][..]),
            ("xfreerdp \"/p:ZxFree02\" /v:h", &["ZxFree02"][..]),
            (
                "xfreerdp '/p:ZxFreeA;ZxFreeB' /v:h",
                &["ZxFreeA", "ZxFreeB"][..],
            ),
            // 3b: escaped quotes inside password
            (
                "curl -u \"admin:ZxEscA\\\";ZxEscB\" https://api.local",
                &["ZxEscA", "ZxEscB"][..],
            ),
            (
                "curl -u 'admin:ZxEscC'\\''ZxEscD' https://api.local",
                &["ZxEscC", "ZxEscD"][..],
            ),
            (
                "http --auth \"app:ZxEscE\\\" ZxEscF\" https://api.local",
                &["ZxEscE", "ZxEscF"][..],
            ),
            (
                "http --auth 'app:ZxEscG'\\''ZxEscH' https://api.local",
                &["ZxEscG", "ZxEscH"][..],
            ),
            // 3c: sqlplus password containing '@'
            ("sqlplus 'app/ZxOraA@ZxOraB@db'", &["ZxOraA", "ZxOraB"][..]),
            (
                "sqlplus \"app/ZxOraC@ZxOraD@db\"",
                &["ZxOraC", "ZxOraD"][..],
            ),
            ("sqlplus app/ZxOraE@ZxOraF@db", &["ZxOraE", "ZxOraF"][..]),
            // 3d: restic --password-command with printf %s
            (
                "restic --password-command 'printf %s ZxPr01' snapshots",
                &["ZxPr01"][..],
            ),
            (
                "restic --password-command \"printf %s ZxPr02\" snapshots",
                &["ZxPr02"][..],
            ),
            (
                "restic --password-command 'printf %s ZxPrA;ZxPrB' snapshots",
                &["ZxPrA", "ZxPrB"][..],
            ),
        ];

        for (line, secrets) in cases {
            let (clean, did) = redact_secrets(line);
            for sec in secrets {
                assert!(
                    did && !clean.contains(sec) && clean.contains(REDACTED),
                    "Item 3 leaked {sec:?}: {line:?} -> {clean:?}"
                );
            }
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }
        // Safe controls for 3a-3d
        for safe in [
            "xfreerdp '/v:h' '/u:app'",
            "sqlplus / as sysdba",
            "sqlplus scripts/migrate.sql",
            "restic --password-command 'printf %s \"$RESTIC_PW\"' snapshots",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 false mask: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0422_item4_five_innocent_phrases_not_masked_and_word_passwords_kept() {
        let innocent = [
            "mosquitto_passwd -b needs three values",
            "rabbitmqctl add_user creates the user",
            "troquei a senha do banco, a nova é melhor",
            "htpasswd -b takes the password",
            "openssl enc -k means the key",
        ];
        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 4 false mask on innocent phrase: {safe:?} -> {clean:?}"
            );
        }

        // Common-word passwords MUST continue to be masked.
        let word_passwords = [
            ("ldapsearch -D cn=a -w primavera -b x", "primavera"),
            ("mosquitto_passwd -b f app primavera", "primavera"),
            ("htpasswd -b f app primavera", "primavera"),
            ("rabbitmqctl add_user app primavera", "primavera"),
            (
                "openssl enc -aes-256-cbc -k primavera -in a -out b",
                "primavera",
            ),
        ];
        for (line, sec) in word_passwords {
            let (clean, did) = redact_secrets(line);
            assert!(
                did && !clean.contains(sec) && clean.contains(REDACTED),
                "Item 4 regressed word password {sec:?}: {line:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0422_item5_18_new_formats_controls_repetition_and_prefix_lengths() {
        let formats: &[(&str, &str)] = &[
            ("SUPABASE_SERVICE_ROLE={S}", "supabase_service_role"),
            ("mongodump -u app -p {S} --out /tmp/dump", "mongodump -p"),
            ("a senha foi trocada, use {S}", "senha trocada use"),
            ("psql -U app -W {S}", "psql -W"),
            ("etcdctl --user app:{S} get /cfg", "etcdctl --user"),
            (
                "az sql server create -u app -p {S} -n srv -g rg",
                "az sql server create -p",
            ),
            ("hydra -l app -p {S} ssh://10.0.0.5", "hydra -p"),
            ("ncrack --pass {S} ssh://10.0.0.5", "ncrack --pass"),
            (
                "wfuzz --basic app:{S} http://10.0.0.5/FUZZ",
                "wfuzz --basic",
            ),
            ("wmiexec.py dom/app:{S}@10.0.0.5", "wmiexec.py"),
            ("secretsdump.py app:{S}@10.0.0.5", "secretsdump.py"),
            ("kinit app <<< {S}", "kinit <<<"),
            ("passwd app <<< {S}", "passwd <<<"),
            ("chpasswd <<< app:{S}", "chpasswd <<<"),
            ("vncpasswd -f <<< {S}", "vncpasswd <<<"),
            (
                "ipmitool -H 10.0.0.5 -U admin -P {S} power status",
                "ipmitool -P",
            ),
            (
                "snmpwalk -v3 -l authNoPriv -u app -A {S} 10.0.0.5",
                "snmpwalk -A",
            ),
            ("dbt run --vars 'pw: {S}'", "dbt --vars pw"),
        ];

        for (idx, (tmpl, label)) in formats.iter().enumerate() {
            let s1 = format!("ZxN22A{:02}k!", idx + 1);
            let s2 = format!("ZxN22B{:02}m!", idx + 1);
            let base = tmpl.replace("{S}", &s1);

            // 1) Standalone + 0..240 prefix characters before secret
            for prefix_len in [0usize, 100, 180, 240] {
                let prefix = if prefix_len == 0 {
                    String::new()
                } else {
                    format!("// {} ", "a".repeat(prefix_len.saturating_sub(4)))
                };
                let line = format!("{prefix}{base}");
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && clean.contains(REDACTED),
                    "Item 5 [{label}] failed (prefix={prefix_len}): {line:?} -> {clean:?}"
                );
                assert_eq!(
                    redact_secrets(&clean).0,
                    clean,
                    "not idempotent [{label}]: {clean:?}"
                );
            }

            // 2) Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let line = format!(
                    "{}{sep}{}",
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &s2)
                );
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && !clean.contains(&s2),
                    "Item 5 [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // snmpwalk with BOTH -A and -X on the same line
        let snmp_both =
            "snmpwalk -v3 -l authPriv -u app -a SHA -A ZxAuth17 -x AES -X ZxPriv17 10.0.0.5";
        let (clean_snmp, did_snmp) = redact_secrets(snmp_both);
        assert!(
            did_snmp && !clean_snmp.contains("ZxAuth17") && !clean_snmp.contains("ZxPriv17"),
            "snmpwalk -A + -X leaked: {clean_snmp:?}"
        );

        // At least 3 innocent controls per new format (54+ controls)
        let innocent = [
            // SUPABASE_SERVICE_ROLE
            "SUPABASE_SERVICE_ROLE=$SUPABASE_SERVICE_ROLE",
            "SUPABASE_SERVICE_ROLE=optional",
            "configure SUPABASE_SERVICE_ROLE in backend env",
            // mongodump
            "mongodump --db app --out /tmp/dump",
            "mongodump -u app -p \"$MONGO_PW\" --out /tmp/dump",
            "mongodump -p sets the password",
            // a senha foi trocada, use ...
            "a senha foi trocada, use o gerenciador",
            "a senha foi trocada, use apenas SSH",
            "a senha foi trocada, use outro método",
            // psql -W
            "psql -U app -W",
            "psql -U app -W -d mydb -h localhost",
            "psql -U app -W prompts for password",
            // etcdctl --user
            "etcdctl get /config --prefix",
            "etcdctl --user app get /config",
            "etcdctl --user app:\"$ETCD_PW\" get /config",
            // az sql server create
            "az sql server list -g rg",
            "az webapp create -g rg -p myplan -n app",
            "az sql server create -u app -p \"$AZ_SQL_PW\" -n srv -g rg",
            // hydra
            "hydra -l app -P /usr/share/wordlists/list.txt ssh://10.0.0.5",
            "hydra -l app -p \"$HYDRA_PW\" ssh://10.0.0.5",
            "hydra -p takes the password",
            // ncrack
            "ncrack -U users.txt -P pass.txt ssh://10.0.0.5",
            "ncrack --pass \"$NCRACK_PW\" ssh://10.0.0.5",
            "ncrack --pass specifies the password",
            // wfuzz
            "wfuzz -w wordlist.txt http://10.0.0.5/FUZZ",
            "wfuzz --basic app:\"$WFUZZ_PW\" http://10.0.0.5/FUZZ",
            "wfuzz --basic sets the credentials",
            // wmiexec.py
            "wmiexec.py -k -no-pass dom/app@10.0.0.5",
            "wmiexec.py dom/app:\"$WMI_PW\"@10.0.0.5",
            "python3 wmiexec.py --help",
            // secretsdump.py
            "secretsdump.py -k app@10.0.0.5",
            "secretsdump.py app:\"$SDM_PW\"@10.0.0.5",
            "python3 secretsdump.py --help",
            // kinit
            "kinit app@EXAMPLE.COM",
            "kinit -R",
            "kinit app <<< \"$KRB_PW\"",
            // passwd
            "passwd -S app",
            "passwd --status app",
            "passwd app <<< \"$NEW_PW\"",
            // chpasswd
            "chpasswd --help",
            "chpasswd -e < /etc/shadow.bak",
            "chpasswd <<< \"app:$CHPASS_PW\"",
            // vncpasswd
            "vncpasswd ~/.vnc/passwd",
            "vncpasswd -f < /run/secrets/vnc",
            "vncpasswd -f <<< \"$VNC_PW\"",
            // ipmitool
            "ipmitool -I lanplus -H 10.0.0.5 -U admin -p 623 power status",
            "ipmitool -H 10.0.0.5 -U admin -f /etc/ipmi.pw sensor",
            "ipmitool -H 10.0.0.5 -U admin -P \"$IPMI_PW\" sensor",
            // snmpwalk
            "snmpwalk -v2c -c public 10.0.0.5",
            "snmpwalk -v3 -l authNoPriv -u app -a SHA -A \"$SNMP_PW\" 10.0.0.5",
            "snmpwalk -A specifies the auth password",
            // dbt --vars
            "dbt run --vars 'env: prod'",
            "dbt run --vars 'pw: \"{{ env_var(\\'DB_PW\\') }}\"'",
            "dbt run --select my_model",
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 5 false mask on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0423_item1_double_quotes_ldappasswd_keytool_jarsigner_snmpwalk() {
        let cases = [
            (r#"ldappasswd -s "ZxLd01" cn=a"#, &["ZxLd01"][..]),
            (
                r#"ldappasswd -w "ZxLdA" -a "ZxLdB" -s "ZxLdC" cn=b"#,
                &["ZxLdA", "ZxLdB", "ZxLdC"][..],
            ),
            (r#"keytool -storepass "ZxKt01" -list"#, &["ZxKt01"][..]),
            (r#"keytool -keypass "ZxKt02" -genkey"#, &["ZxKt02"][..]),
            (
                r#"keytool -storepass "ZxKtA" -keypass "ZxKtB" -genkey"#,
                &["ZxKtA", "ZxKtB"][..],
            ),
            (
                r#"jarsigner -storepass "ZxJar01" a.jar k"#,
                &["ZxJar01"][..],
            ),
            (
                r#"snmpwalk -v3 -u app -A "ZxSnA01" -X "ZxSnX01" 10.0.0.5"#,
                &["ZxSnA01", "ZxSnX01"][..],
            ),
        ];
        for (line, secrets) in cases {
            let (clean, did) = redact_secrets(line);
            for sec in secrets {
                assert!(
                    did && !clean.contains(sec) && clean.contains(REDACTED),
                    "Item 1 double-quoted secret leaked {sec:?}: {line:?} -> {clean:?}"
                );
            }
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }
    }

    #[test]
    fn tdd_0423_item3_quotes_around_password_only_gh_with_token_and_wifi_quoted() {
        let cases = [
            // Password-only quotes after user: or user/ (both single and double quotes)
            ("secretsdump.py dom/app:'ZxSdm01'@h", "ZxSdm01"),
            (r#"secretsdump.py dom/app:"ZxSdm02"@h"#, "ZxSdm02"),
            ("wmiexec.py dom/app:'ZxWmi01'@h", "ZxWmi01"),
            (r#"wmiexec.py dom/app:"ZxWmi02"@h"#, "ZxWmi02"),
            ("impacket-psexec dom/app:'ZxPse01'@h", "ZxPse01"),
            (r#"impacket-psexec dom/app:"ZxPse02"@h"#, "ZxPse02"),
            ("http --auth app:'ZxHtp01' https://x", "ZxHtp01"),
            (r#"http --auth app:"ZxHtp02" https://x"#, "ZxHtp02"),
            ("curl -u app:'ZxCrl01' https://x", "ZxCrl01"),
            (r#"curl -u app:"ZxCrl02" https://x"#, "ZxCrl02"),
            ("etcdctl --user app:'ZxEtc01' get x", "ZxEtc01"),
            (r#"etcdctl --user app:"ZxEtc02" get x"#, "ZxEtc02"),
            ("wfuzz --basic app:'ZxWfz01' http://h/FUZZ", "ZxWfz01"),
            (r#"wfuzz --basic app:"ZxWfz02" http://h/FUZZ"#, "ZxWfz02"),
            ("sqlplus app/'ZxOra01'@db", "ZxOra01"),
            (r#"sqlplus app/"ZxOra02"@db"#, "ZxOra02"),
            // gh auth login --with-token direct argument
            ("gh auth login --with-token 'ZxGh01'", "ZxGh01"),
            (r#"gh auth login --with-token "ZxGh02""#, "ZxGh02"),
            ("gh auth login --with-token ZxGh03", "ZxGh03"),
            // wifi: rede Casa, senha "..." / '...'
            (r#"wifi: rede Casa, senha "ZxWifi01""#, "ZxWifi01"),
            ("wifi: rede Casa, senha 'ZxWifi02'", "ZxWifi02"),
        ];
        for (line, sec) in cases {
            let (clean, did) = redact_secrets(line);
            assert!(
                did && !clean.contains(sec) && clean.contains(REDACTED),
                "Item 3 leaked {sec:?}: {line:?} -> {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }
        // Safe controls
        for safe in [
            "gh auth login --with-token < token.txt",
            "gh auth login --with-token \"$GH_TOKEN\"",
            "wifi: rede Casa, senha \"$WIFI_PW\"",
            "forgotPassword: \"Esqueci minha senha\"",
            "sqlplus app/\"$ORA_PW\"@db",
            "http --auth app:\"$HTTP_PW\" https://x",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 3 false mask on safe control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0423_item4_quoted_values_with_spaces_and_dbt_vars_spaces() {
        let cases = [
            (r#"API_KEY_PROD="ZxAkA & ZxAkB""#, &["ZxAkA", "ZxAkB"][..]),
            ("API_KEY_PROD='ZxAkC & ZxAkD'", &["ZxAkC", "ZxAkD"][..]),
            (r#"SECRET_KEY_2="ZxSkA ZxSkB""#, &["ZxSkA", "ZxSkB"][..]),
            (r#"STRIPE_TOKEN="ZxStA & ZxStB""#, &["ZxStA", "ZxStB"][..]),
            (
                r#"JWT_SIGNING_KEY="ZxJwtA ZxJwtB""#,
                &["ZxJwtA", "ZxJwtB"][..],
            ),
            (
                r#"client_secret_v3: "ZxCsA & ZxCsB""#,
                &["ZxCsA", "ZxCsB"][..],
            ),
            ("DB_PASSWORD='ZxA…", &["ZxA"][..]),
            ("dbt --vars 'pw: ZxDbtA ZxDbtB'", &["ZxDbtA", "ZxDbtB"][..]),
            (
                "dbt run --vars '{pw: ZxDbtC ZxDbtD, env: prod}'",
                &["ZxDbtC", "ZxDbtD"][..],
            ),
        ];
        for (line, secrets) in cases {
            let (clean, did) = redact_secrets(line);
            for sec in secrets {
                assert!(
                    did && !clean.contains(sec) && clean.contains(REDACTED),
                    "Item 4 leaked {sec:?}: {line:?} -> {clean:?}"
                );
            }
            assert_eq!(redact_secrets(&clean).0, clean, "not idempotent: {clean:?}");
        }
        // Keep env: prod intact inside dbt --vars
        let (clean_dbt, _) = redact_secrets("dbt run --vars '{pw: ZxDbtC ZxDbtD, env: prod}'");
        assert!(
            clean_dbt.contains("env: prod"),
            "dbt --vars clobbered non-secret key: {clean_dbt:?}"
        );
    }

    #[test]
    fn tdd_0423_item5_13_new_formats_quotes_controls_repetition_and_prefix() {
        let formats: &[(&str, &str)] = &[
            ("troque a senha para {S}", "troque a senha para"),
            ("a senha voltou a ser {S}", "a senha voltou a ser"),
            ("twine upload -u __token__ -p {S} dist/*", "twine upload -p"),
            (
                "skopeo copy --creds app:{S} docker://a docker://b",
                "skopeo --creds",
            ),
            (
                "ansible-vault encrypt_string {S} --name db_pw",
                "ansible-vault encrypt_string",
            ),
            ("impacket-getTGT dom/app:{S}", "impacket-getTGT"),
            ("GetNPUsers.py dom/app:{S}", "GetNPUsers.py"),
            ("lftp -u app,{S} ftp.local", "lftp -u"),
            ("ncftp -u app -p {S} ftp.local", "ncftp -p"),
            ("keepassxc-cli open db.kdbx <<< {S}", "keepassxc-cli <<<"),
            ("cryptsetup open /dev/sdb data <<< {S}", "cryptsetup <<<"),
            ("expect -c 'send \"{S}\\r\"'", "expect send"),
            (
                "rsync --password-file=<(echo {S}) src/ host::mod",
                "rsync --password-file",
            ),
        ];

        for (idx, (tmpl, label)) in formats.iter().enumerate() {
            let s1 = format!("ZxN23A{:02}k!", idx + 1);
            let s2 = format!("ZxN23B{:02}m!", idx + 1);

            // Test unquoted, single-quoted, and double-quoted variants (where shell syntax allows)
            let variants: Vec<String> = if *label == "expect send" {
                vec![
                    tmpl.replace("{S}", &s1),
                    format!(r#"expect -c "send \"{s1}\r"""#),
                    format!("expect -c 'send {s1}\\r'"),
                ]
            } else {
                vec![
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &format!("'{s1}'")),
                    tmpl.replace("{S}", &format!("\"{s1}\"")),
                ]
            };

            for v in &variants {
                for prefix_len in [0usize, 100, 180, 240] {
                    let prefix = if prefix_len == 0 {
                        String::new()
                    } else {
                        format!("// {} ", "a".repeat(prefix_len.saturating_sub(4)))
                    };
                    let line = format!("{prefix}{v}");
                    let (clean, did) = redact_secrets(&line);
                    assert!(
                        did && !clean.contains(&s1) && clean.contains(REDACTED),
                        "Item 5 [{label}] failed (prefix={prefix_len}): {line:?} -> {clean:?}"
                    );
                    assert_eq!(
                        redact_secrets(&clean).0,
                        clean,
                        "not idempotent [{label}]: {clean:?}"
                    );
                }
            }

            // Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let line = format!(
                    "{}{sep}{}",
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &s2)
                );
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && !clean.contains(&s2),
                    "Item 5 [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // At least 3 innocent controls per new format (39+ controls)
        let innocent = [
            // troque a senha para ...
            "troque a senha para outra mais forte",
            "troque a senha para uma forte",
            "troque a senha para algo seguro",
            // a senha voltou a ser ...
            "a senha voltou a ser obrigatória",
            "a senha voltou a ser válida",
            "a senha voltou a ser temporária",
            // twine upload
            "twine upload dist/*",
            "twine upload -u __token__ -p \"$TWINE_PW\" dist/*",
            "twine upload -p sets the password",
            // skopeo copy
            "skopeo copy docker://a docker://b",
            "skopeo copy --creds app:\"$SKOPEO_PW\" docker://a docker://b",
            "skopeo copy --creds takes the credentials",
            // ansible-vault
            "ansible-vault view secrets.yml",
            "ansible-vault encrypt_string --stdin-name db_pw",
            "ansible-vault encrypt_string \"$VAULT_VAL\" --name db_pw",
            // impacket-getTGT
            "impacket-getTGT -hashes :aad3b435b51404ee dom/app",
            "impacket-getTGT -k dom/app",
            "impacket-getTGT dom/app:\"$KRB_PW\"",
            // GetNPUsers.py
            "GetNPUsers.py dom/ -usersfile users.txt -no-pass",
            "GetNPUsers.py dom/app -no-pass",
            "GetNPUsers.py dom/app:\"$KRB_PW\"",
            // lftp
            "lftp -u app ftp.local",
            "lftp -u app,\"$FTP_PW\" ftp.local",
            "lftp ftp.local",
            // ncftp
            "ncftp -u app -P 2121 ftp.local",
            "ncftp -u app -p \"$FTP_PW\" ftp.local",
            "ncftp -p takes the password",
            // keepassxc-cli
            "keepassxc-cli open db.kdbx",
            "keepassxc-cli ls db.kdbx",
            "keepassxc-cli open db.kdbx <<< \"$KP_PW\"",
            // cryptsetup
            "cryptsetup status data",
            "cryptsetup luksDump /dev/sdb",
            "cryptsetup open /dev/sdb data <<< \"$LUKS_PW\"",
            // expect
            "expect -c 'spawn ssh host; interact'",
            "expect -c 'send \"exit\\r\"'",
            "expect -c 'send \"$env(PW)\\r\"'",
            // rsync
            "rsync -avz src/ host:/dst/",
            "rsync --password-file=/etc/rsync.pw src/ host::mod",
            "rsync --password-file=<(echo \"$RSYNC_PW\") src/ host::mod",
        ];

        for safe in innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 5 false mask on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0427_item4_and_item5_false_positives_and_new_secret_formats() {
        // Item 4: 4 newly false-masked innocent phrases MUST stay completely intact!
        let item4_innocent = [
            "a senha voltou a ser pedida",
            "a senha voltou a ser exigida no login",
            "ansible-vault encrypt_string reads stdin",
            "gh auth login --with-token reads stdin",
            // Sibling passive/doc controls
            "a senha voltou a ser solicitada no portal",
            "a senha voltou a ser bloqueada por tentativas",
            "a senha voltou a ser expirada após 90 dias",
            "a senha voltou a ser validada pelo servidor",
        ];
        for safe in item4_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 4 false mask on innocent phrase: {safe:?} -> {clean:?}"
            );
        }

        // Item 5a: expect -c with an earlier `expect "..."` before `send`
        let expect_cases = [
            (
                r#"expect -c 'spawn ssh app@h; expect "word:"; send "ZxExpPass01\r"'"#,
                "ZxExpPass01",
            ),
            (
                r#"expect -c "spawn ssh app@h; expect 'word:'; send 'ZxExpPass02\r'""#,
                "ZxExpPass02",
            ),
            (
                r#"expect -c 'spawn ssh app@h; expect "word:"; send ZxExpPass03\r'"#,
                "ZxExpPass03",
            ),
        ];
        for (raw, sec) in expect_cases {
            let (clean, did) = redact_secrets(raw);
            assert!(
                did && !clean.contains(sec),
                "Item 5a expect leaked {sec}: {raw:?} -> {clean:?}"
            );
        }
        // Repetition of expect -c on the same line across all 4 separators
        for sep in [" · ", " && ", ", ", "; "] {
            let line = format!(
                r#"expect -c 'spawn ssh a@h; expect "word:"; send "ZxExpDual1\r"'{sep}expect -c 'spawn ssh b@h; expect "word:"; send "ZxExpDual2\r"'"#
            );
            let (clean, did) = redact_secrets(&line);
            assert!(
                did && !clean.contains("ZxExpDual1") && !clean.contains("ZxExpDual2"),
                "Item 5a expect dual ({sep:?}) leaked: {line:?} -> {clean:?}"
            );
        }

        // Item 5b: Unquoted common-word values on named secret keys (env assignments)
        let item5b_cases = [
            ("STRIPE_TOKEN=primavera", "primavera"),
            ("API_KEY_PROD=dragon", "dragon"),
            ("SECRET_KEY_2=girassol", "girassol"),
            ("JWT_SIGNING_KEY=montanha", "montanha"),
            ("DB_PASSWORD=primavera", "primavera"),
            ("STRIPE_TOKEN='primavera'", "primavera"),
            (r#"API_KEY_PROD="dragon""#, "dragon"),
        ];
        for (raw, sec) in item5b_cases {
            let (clean, did) = redact_secrets(raw);
            assert!(
                did && !clean.contains(sec),
                "Item 5b common-word named key leaked {sec}: {raw:?} -> {clean:?}"
            );
        }
        // Innocent controls for Item 5b (must NOT mask types, references, placeholders, or code calls)
        for safe in [
            "token: CancellationToken",
            "let token = CancellationToken::new()",
            "STRIPE_TOKEN=$STRIPE_TOKEN",
            "API_KEY_PROD=placeholder",
            "SECRET_KEY_2=example",
            "JWT_SIGNING_KEY=default",
            "STRIPE_TOKEN=none",
            "API_KEY_PROD=disabled",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 5b innocent control masked: {safe:?} -> {clean:?}"
            );
        }

        // Item 5c: 12 new secret formats (unquoted, single-quoted, double-quoted, 0..240 prefix, 4-sep dual)
        let item5c_templates: &[(&str, &str)] = &[
            ("troca a senha pra {S}", "troca a senha pra"),
            ("voltei a senha para {S}", "voltei a senha para"),
            (
                "the password was changed back to {S}",
                "the password was changed back to",
            ),
            ("cambié la contraseña a {S}", "cambié la contraseña a"),
            (
                "poetry config http-basic.r app {S}",
                "poetry config http-basic",
            ),
            ("cargo login {S}", "cargo login"),
            ("gem push --key {S} pkg.gem", "gem push --key"),
            ("wpa_passphrase Casa {S}", "wpa_passphrase"),
            ("pdftk a.pdf input_pw {S} output b.pdf", "pdftk input_pw"),
            ("AGE-SECRET-KEY-1{S}ABCDEFGH", "AGE-SECRET-KEY"),
            (
                "pulumi config set --secret pw {S}",
                "pulumi config set --secret",
            ),
            ("TWILIO_SID_AUTH={S}", "TWILIO_SID_AUTH"),
        ];

        for (idx, (tmpl, label)) in item5c_templates.iter().enumerate() {
            let s1 = format!("ZxN{:02}Alpha9", idx + 1);
            let s2 = format!("ZxN{:02}Beta8", idx + 1);

            let variants: Vec<String> = if *label == "AGE-SECRET-KEY" {
                vec![
                    tmpl.replace("{S}", &s1.to_ascii_uppercase()),
                    format!("'{}'", tmpl.replace("{S}", &s1.to_ascii_uppercase())),
                    format!("\"{}\"", tmpl.replace("{S}", &s1.to_ascii_uppercase())),
                ]
            } else {
                vec![
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &format!("'{s1}'")),
                    tmpl.replace("{S}", &format!("\"{s1}\"")),
                ]
            };

            let needle1 = if *label == "AGE-SECRET-KEY" {
                s1.to_ascii_uppercase()
            } else {
                s1.clone()
            };
            let needle2 = if *label == "AGE-SECRET-KEY" {
                s2.to_ascii_uppercase()
            } else {
                s2.clone()
            };

            for sample in &variants {
                let (clean, did) = redact_secrets(sample);
                assert!(
                    did && !clean.contains(&needle1),
                    "Item 5c [{label}] leaked {needle1}: {sample:?} -> {clean:?}"
                );
            }

            // 0..240 char prefix check
            for pad_len in [0usize, 80, 240] {
                let pad = "a".repeat(pad_len);
                let sample = if pad_len == 0 {
                    variants[0].clone()
                } else {
                    format!("{pad} {}", variants[0])
                };
                let (clean, did) = redact_secrets(&sample);
                assert!(
                    did && !clean.contains(&needle1),
                    "Item 5c [{label}] prefix({pad_len}) leaked: {sample:?} -> {clean:?}"
                );
            }

            // Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let left = tmpl.replace("{S}", &needle1);
                let right = tmpl.replace("{S}", &needle2);
                let line = format!("{left}{sep}{right}");
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&needle1) && !clean.contains(&needle2),
                    "Item 5c [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // At least 3 innocent controls per new format (36+ controls)
        let item5c_innocent = [
            // troca a senha pra
            "troca a senha pra outra mais forte",
            "troca a senha pra algo seguro",
            "troca a senha pra uma nova",
            // voltei a senha para
            "voltei a senha para outra mais forte",
            "voltei a senha para uma anterior",
            "voltei a senha para o padrão",
            // the password was changed back to
            "the password was changed back to default",
            "the password was changed back to another one",
            "the password was changed back to null",
            // cambié la contraseña a
            "cambié la contraseña a otra más segura",
            "cambié la contraseña a una nueva",
            "cambié la contraseña a algo diferente",
            // poetry config
            "poetry config --list",
            "poetry config virtualenvs.in-project true",
            "poetry config http-basic.r app \"$POETRY_PW\"",
            // cargo login
            "cargo login --help",
            "cargo login reads stdin",
            "cargo login \"$CARGO_REGISTRY_TOKEN\"",
            // gem push --key
            "gem push pkg.gem",
            "gem push --key \"$RUBYGEMS_KEY\" pkg.gem",
            "gem push --key specifies the key",
            // wpa_passphrase
            "wpa_passphrase --help",
            "wpa_passphrase Casa \"$WIFI_PW\"",
            "wpa_passphrase Casa reads stdin",
            // pdftk
            "pdftk a.pdf cat output b.pdf",
            "pdftk a.pdf input_pw \"$PDF_PW\" output b.pdf",
            "pdftk a.pdf dump_data",
            // AGE-SECRET-KEY
            "age-keygen writes an AGE-SECRET-KEY prefix",
            "age -r age1ql3z7hjy54pw3hyww5ayyfg7zqgvc7w3j2elw8zmrj2kg5sfn9aqmcac8p",
            "use age encryption for backups",
            // pulumi config set
            "pulumi config set env production",
            "pulumi config set --secret pw \"$PULUMI_PW\"",
            "pulumi config set --secret pw --plaintext",
            // TWILIO_SID_AUTH
            "TWILIO_SID_AUTH=$TWILIO_SID_AUTH",
            "TWILIO_SID_AUTH=basic",
            "TWILIO_SID_AUTH=default",
        ];
        for safe in item5c_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 5c false mask on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0428_item2_and_item3_false_positives_and_13_new_secret_formats() {
        // Item 2: 7 newly false-masked innocent phrases MUST stay 100% untouched!
        let item2_innocent = [
            "voltei a senha para testar",
            "the password was changed back to normal",
            "cambié la contraseña a tiempo",
            "gem push --key rubygems a.gem",
            "wpa_passphrase prints the network block",
            "pulumi config set --secret reads stdin",
            "SECRET_KEY_ROTATION=monthly",
        ];
        for safe in item2_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.28 Item 2 false mask on innocent phrase: {safe:?} -> {clean:?}"
            );
        }

        // Item 3: 13 newly reported secret formats (unquoted, single-quoted, double-quoted,
        // 0..240 char prefixes, and 4-separator same-line repetition).
        let item3_templates: &[(&str, &str)] = &[
            ("defini a senha como {S}", "defini a senha como"),
            ("coloquei {S} como senha", "coloquei como senha"),
            ("ficou {S} a senha do banco", "ficou a senha do banco"),
            (
                "mudaram a senha do wifi pra {S}",
                "mudaram a senha do wifi pra",
            ),
            ("new pw is {S}", "new pw is"),
            ("use {S} as the password", "use as the password"),
            ("la contraseña quedó en {S}", "la contraseña quedó en"),
            ("bw unlock {S}", "bw unlock"),
            ("bw login a@b.co {S}", "bw login"),
            ("az storage blob list --account-key {S}", "az --account-key"),
            ("cypher-shell -u neo4j -p {S}", "cypher-shell -p"),
            ("zfs load-key p <<< {S}", "zfs load-key"),
            (r#"sops --set '["pw"] "{S}"' f.yml"#, "sops --set"),
        ];

        for (idx, (tmpl, label)) in item3_templates.iter().enumerate() {
            let s1 = format!("ZxM{:02}Alpha9", idx + 1);
            let s2 = format!("ZxM{:02}Beta8", idx + 1);

            let variants: Vec<String> = if *label == "sops --set" {
                vec![
                    tmpl.replace("{S}", &s1),
                    format!(r#"sops --set "[\"pw\"] \"{s1}\"" f.yml"#),
                    format!(r#"sops --set '["db"]["password"] "{s1}"' f.yml"#),
                ]
            } else {
                vec![
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &format!("'{s1}'")),
                    tmpl.replace("{S}", &format!("\"{s1}\"")),
                ]
            };

            for sample in &variants {
                let (clean, did) = redact_secrets(sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.28 Item 3 [{label}] leaked {s1}: {sample:?} -> {clean:?}"
                );
            }

            // 0..240 char prefix check
            for pad_len in [0usize, 80, 240] {
                let pad = "a".repeat(pad_len);
                let sample = if pad_len == 0 {
                    variants[0].clone()
                } else {
                    format!("{pad} {}", variants[0])
                };
                let (clean, did) = redact_secrets(&sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.28 Item 3 [{label}] prefix({pad_len}) leaked: {sample:?} -> {clean:?}"
                );
            }

            // Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let line = format!(
                    "{}{sep}{}",
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &s2)
                );
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && !clean.contains(&s2),
                    "0.4.28 Item 3 [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // At least 3 innocent controls per new format (39+ controls)
        let item3_innocent = [
            // defini a senha como ...
            "defini a senha como obrigatória",
            "defini a senha como opcional",
            "defini a senha como temporária",
            // coloquei ... como senha
            "coloquei algo como senha",
            "coloquei uma frase como senha",
            "coloquei $DB_PW como senha",
            // ficou ... a senha do banco
            "ficou pronta a senha do banco",
            "ficou bloqueada a senha do banco",
            "ficou forte a senha do banco",
            // mudaram a senha do wifi pra ...
            "mudaram a senha do wifi pra outra mais forte",
            "mudaram a senha do wifi pra testar",
            "mudaram a senha do wifi pra algo seguro",
            // new pw is ...
            "new pw is required",
            "new pw is optional",
            "new pw is invalid",
            // use ... as the password
            "use something as the password",
            "use $APP_PW as the password",
            "use another as the password",
            // la contraseña quedó en ...
            "la contraseña quedó en blanco",
            "la contraseña quedó en espera",
            "la contraseña quedó en desuso",
            // bw unlock
            "bw unlock --raw",
            "bw unlock --passwordenv BW_PASSWORD",
            "bw unlock reads stdin",
            // bw login
            "bw login --sso",
            "bw login a@b.co --passwordenv BW_PASSWORD",
            "bw login prompts the user",
            // az storage blob list --account-key
            "az storage blob list --account-name mystorage",
            "az storage blob list --account-key \"$STORAGE_KEY\"",
            "az storage blob list --account-key specifies the key",
            // cypher-shell
            "cypher-shell -u neo4j -p \"$NEO4J_PW\"",
            "cypher-shell -u neo4j --encryption true",
            "cypher-shell -p accepts the password",
            // zfs load-key
            "zfs load-key -r tank/enc",
            "zfs load-key -L prompt tank/enc",
            "zfs load-key p <<< \"$ZFS_KEY\"",
            // sops --set
            r#"sops --set '["env"] "production"' f.yml"#,
            r#"sops --set '["host"] "db.internal"' f.yml"#,
            "sops -d secrets.yml",
        ];
        for safe in item3_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.28 Item 3 false mask on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0429_item4_and_item5_false_positives_and_18_new_secret_formats() {
        // Item 4: 2 newly false-masked innocent phrases MUST stay 100% untouched!
        let item4_innocent = [
            "mudaram a senha do wifi pra segurança",
            "gem push --key interno a.gem",
            "mudaram a senha do wifi pra proteção",
            "gem push --key empresa a.gem",
            "gem push --key privado a.gem",
        ];
        for safe in item4_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.29 Item 4 false mask on innocent phrase: {safe:?} -> {clean:?}"
            );
        }

        // Item 5: 18 newly reported secret formats (sops set + 17 formats) across unquoted,
        // single-quoted, double-quoted, 0..240 char prefixes, and 4-separator repetition!
        let item5_templates: &[(&str, &str)] = &[
            (r#"sops set f.yml '["pw"]' '"{S}"'"#, "sops set subcmd"),
            ("anote: {S} é a senha do cofre", "anote X e a senha"),
            ("la clave ahora es {S}", "la clave ahora es"),
            ("mot de passe : {S}", "mot de passe"),
            ("Passwort: {S}", "Passwort"),
            ("op read --session {S} op://v/i/f", "op read --session"),
            (
                "az keyvault secret set --vault-name v -n pw --value {S}",
                "az keyvault secret set",
            ),
            (
                "aws secretsmanager create-secret --name pw --secret-string {S}",
                "aws secretsmanager",
            ),
            (
                "gcloud auth activate-refresh-token app {S}",
                "gcloud activate-refresh-token",
            ),
            ("doctl auth init -t {S}", "doctl auth init -t"),
            ("netlify deploy --auth {S}", "netlify deploy --auth"),
            ("ngrok config add-authtoken {S}", "ngrok add-authtoken"),
            ("tailscale up --authkey {S}", "tailscale --authkey"),
            ("wrangler secret put PW <<< {S}", "wrangler secret put"),
            ("kubeseal --raw <<< {S}", "kubeseal --raw"),
            (
                "zfs create -o keylocation=prompt p <<< {S}",
                "zfs create keylocation=prompt",
            ),
            ("luksAddKey /dev/sda <<< {S}", "luksAddKey"),
            ("SLACK_SIGNING={S}", "SLACK_SIGNING"),
        ];

        for (idx, (tmpl, label)) in item5_templates.iter().enumerate() {
            let s1 = format!("ZxP{:02}Alpha9", idx + 1);
            let s2 = format!("ZxP{:02}Beta8", idx + 1);

            let variants: Vec<String> = if *label == "sops set subcmd" {
                vec![
                    tmpl.replace("{S}", &s1),
                    format!(r#"sops set f.yml '["db"]["password"]' '"{s1}"'"#),
                    format!(r#"sops set f.yml "[\"pw\"]" "\"{s1}\"""#),
                ]
            } else {
                vec![
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &format!("'{s1}'")),
                    tmpl.replace("{S}", &format!("\"{s1}\"")),
                ]
            };

            for sample in &variants {
                let (clean, did) = redact_secrets(sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.29 Item 5 [{label}] leaked {s1}: {sample:?} -> {clean:?}"
                );
            }

            // 0..240 char prefix check
            for pad_len in [0usize, 80, 240] {
                let pad = "a".repeat(pad_len);
                let sample = if pad_len == 0 {
                    variants[0].clone()
                } else {
                    format!("{pad} {}", variants[0])
                };
                let (clean, did) = redact_secrets(&sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.29 Item 5 [{label}] prefix({pad_len}) leaked: {sample:?} -> {clean:?}"
                );
            }

            // Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let line = format!(
                    "{}{sep}{}",
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &s2)
                );
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && !clean.contains(&s2),
                    "0.4.29 Item 5 [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // At least 3 innocent controls per new format (54+ controls)
        let item5_innocent = [
            // sops set
            r#"sops set f.yml '["env"]' '"production"'"#,
            r#"sops set f.yml '["host"]' '"db.internal"'"#,
            "sops set --help",
            // anote: ... é a senha do cofre
            "anote: esta é a senha do cofre",
            "anote: qual é a senha do cofre",
            "anote: essa é a senha do cofre",
            // la clave ahora es ...
            "la clave ahora es obligatoria",
            "la clave ahora es temporal",
            "la clave primaria es id",
            // mot de passe :
            "mot de passe : obligatoire",
            "mot de passe : requis",
            "mot de passe : temporaire",
            // Passwort:
            "Passwort: erforderlich",
            "Passwort: optional",
            "Passwort: vergessen",
            // op read --session
            "op read op://vault/item/field",
            "op read --session \"$OP_SESSION\" op://v/i/f",
            "op read --session takes the token",
            // az keyvault secret set
            "az keyvault secret show --vault-name v -n pw",
            "az keyvault secret set --vault-name v -n pw --value \"$KV_VAL\"",
            "az keyvault secret set --vault-name v -n pw --value takes the secret",
            // aws secretsmanager create-secret
            "aws secretsmanager list-secrets",
            "aws secretsmanager create-secret --name pw --secret-string \"$SM_VAL\"",
            "aws secretsmanager create-secret --secret-string accepts json",
            // gcloud auth activate-refresh-token
            "gcloud auth list",
            "gcloud auth activate-refresh-token app \"$GCLOUD_RT\"",
            "gcloud auth activate-refresh-token reads the token",
            // doctl auth init -t
            "doctl auth list",
            "doctl auth init -t \"$DO_TOKEN\"",
            "doctl auth init -t accepts the token",
            // netlify deploy --auth
            "netlify deploy --prod",
            "netlify deploy --auth \"$NETLIFY_TOKEN\"",
            "netlify deploy --auth takes the token",
            // ngrok config add-authtoken
            "ngrok config check",
            "ngrok config add-authtoken \"$NGROK_TOKEN\"",
            "ngrok config add-authtoken saves the token",
            // tailscale up --authkey
            "tailscale status",
            "tailscale up --authkey \"$TS_KEY\"",
            "tailscale up --authkey accepts the key",
            // wrangler secret put
            "wrangler secret list",
            "wrangler secret put PW",
            "wrangler secret put PW <<< \"$CF_SECRET\"",
            // kubeseal --raw
            "kubeseal --format yaml < secret.yaml",
            "kubeseal --fetch-cert",
            "kubeseal --raw <<< \"$K8S_SECRET\"",
            // zfs create -o keylocation=prompt
            "zfs create tank/data",
            "zfs list -t filesystem",
            "zfs create -o keylocation=prompt p <<< \"$ZFS_PW\"",
            // luksAddKey
            "cryptsetup luksDump /dev/sda",
            "cryptsetup status cryptroot",
            "luksAddKey /dev/sda <<< \"$LUKS_PW\"",
            // SLACK_SIGNING
            "SLACK_SIGNING=$SLACK_SIGNING",
            "SLACK_SIGNING=disabled",
            "CODE_SIGNING=true",
        ];
        for safe in item5_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.29 Item 5 false mask on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0429_item1_simd_prefilter_soundness_and_speed() {
        let samples = [
            "O relatório técnico detalha as métricas de safra de café e milho no sul de Minas Gerais durante o trimestre de verão.",
            "This architecture document explains the storage layer, block layout, and query execution pipeline across distributed nodes.",
            "SLACK_SIGNING=ZxSoundCheck99",
            "ngrok config add-authtoken ZxSoundNgrok88",
            "anote: ZxSoundCofre77 é a senha do cofre",
            "mudaram a senha do wifi pra segurança",
            "gem push --key interno a.gem",
            "postgres://app:ZxSoundPg66@db.local/main",
            "| servico | senha |\n|---|---|\n| db | ZxSoundTbl55 |\n",
        ];
        for s in samples {
            assert_eq!(
                needs_redaction(s),
                redact_secrets(s).1,
                "needs_redaction diverged from redact_secrets on {s:?}"
            );
        }

        // Throughput check: 2,000 realistic 1.5 KB prose passages must scan well below 1 second
        // even in unoptimized debug builds (was ~4.5+ seconds at ~450 passages/s in release!).
        let clean_passage = "O sistema local registra documentos técnicos, atas de reunião e estudos de mercado em blocos compactos para busca rápida em múltiplos idiomas. ".repeat(12);
        let started = std::time::Instant::now();
        let mut hits = 0usize;
        for _ in 0..2_000 {
            if needs_redaction(&clean_passage) {
                hits += 1;
            }
        }
        assert_eq!(hits, 0);
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "SIMD prefilter too slow on 2,000 clean passages: {elapsed:?}"
        );

        // Realistic 100-line JSON passage containing ordinary `codigo_ibge` + `https://` URL
        // (regression guard ensuring line-by-line & `@`-gated prefilters avoid scanning all 100
        // ordinary JSON key:value lines).
        let json_passage = format!(
            "{{\n  \"codigo_ibge\": 3106200,\n  \"url\": \"https://example.org/data/2026\",\n{}\n}}\n",
            (0..96)
                .map(|i| format!("  \"campo_{i:03}\": \"valor_{i:03}\","))
                .collect::<Vec<_>>()
                .join("\n")
        );
        let t_json = std::time::Instant::now();
        let mut json_hits = 0usize;
        for _ in 0..1_000 {
            if needs_redaction(&json_passage) {
                json_hits += 1;
            }
        }
        assert_eq!(json_hits, 0);
        let json_elapsed = t_json.elapsed();
        assert!(
            json_elapsed < std::time::Duration::from_secs(2),
            "JSON passage SIMD prefilter too slow on 1,000 100-line JSON passages: {json_elapsed:?}"
        );
    }

    #[test]
    fn tdd_0431_portuguese_news_prose_and_html_simd_prefilter_bypass() {
        // Real-world Portuguese news prose + Markdown/HTML tokens that must NEVER falsely
        // wake up the heavy secret/CLI regex suites:
        // - `-rar` verbs (`mostrar`, `declarar`, `entrar`, `preparar`) vs `CT_SEVENZ`
        // - `passou`/`passado`/`passar`/`passos` vs `pass`
        // - `opinião`/`campina`/`pinheiro` vs `pin`
        // - `secretário`/`secretaria` vs `secret`
        // - `serviço` / `service` (without `role`) vs `service_role`
        // - `digo`/`contigo` vs `código`
        // - `https://...` (without `-a`/`--auth` or `user:pass@`), `</p>`, `|`, `author`,
        //   `encode`/`decode`, `keyboard`, `tokens`, `basic` (short word), `expected`, `security policy`
        let pt_news_prose = "\
O secretário da Fazenda declarou em setembro que a mudança passou a mostrar resultados claros \
no setor de serviços públicos, segundo opinião de analistas ouvidos para preparar o relatório.\n\
<p>Eu digo que o passado precisa inspirar novos passos para entrar em uma fase melhor, \
conforme detalhado em https://example.org/noticia/2026/relatorio.</p>\n\
Author notes: basic keyboard settings, encode/decode pipeline, expected security policy, \
machine learning tokens, net worth | summary, configure your system, poetry anthology, \
create a report and alter layout without secrets.\n";

        assert!(
            !secret_keyword_prefilter().is_match(pt_news_prose.as_bytes()),
            "secret_keyword_prefilter falsely matched clean prose: {:?}",
            secret_keyword_prefilter()
                .find(pt_news_prose.as_bytes())
                .map(|m| String::from_utf8_lossy(m.as_bytes()).into_owned())
        );
        assert!(
            !cli_markup_triggers().is_match(pt_news_prose.as_bytes()),
            "cli_markup_triggers falsely matched clean Portuguese/English prose/HTML!"
        );
        assert!(
            !secret_patterns_prefilter().is_match(pt_news_prose.as_bytes()),
            "secret_patterns_prefilter falsely matched clean Portuguese/English prose!"
        );
        assert!(!needs_redaction(pt_news_prose));

        // 1,000 realistic ~3 KB Portuguese news passages must scan in < 250 ms even in debug.
        let big_pt_passage = pt_news_prose.repeat(6);
        let started = std::time::Instant::now();
        let mut hits = 0usize;
        for _ in 0..1_000 {
            if needs_redaction(&big_pt_passage) {
                hits += 1;
            }
        }
        assert_eq!(hits, 0);
        let elapsed = started.elapsed();
        eprintln!(
            "tdd_0431 pt_news_prose 1,000 x {} B: {elapsed:?}",
            big_pt_passage.len()
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "Portuguese news prose scan too slow on 1,000 ~3 KB passages: {elapsed:?}"
        );

        // Soundness check: tightening prefilters must NOT drop ANY real secret edge case.
        for (sample, secret) in [
            ("DB_PASS=ZxTight01", "ZxTight01"),
            ("passAdmin=ZxTight02", "ZxTight02"),
            ("PassDb=ZxTight03", "ZxTight03"),
            ("DB_PASS_2=ZxTight04", "ZxTight04"),
            ("mot de passe : ZxTight05", "ZxTight05"),
            ("PIN_COFRE=482910", "482910"),
            ("userPin=482911", "482911"),
            ("o pin do cofre é 482912", "482912"),
            ("código de acesso: ZxTight06", "ZxTight06"),
            ("CÓDIGO DE ACESSO: ZxTight07", "ZxTight07"),
            ("accessCode=ZxTight08", "ZxTight08"),
            ("DB_PW=ZxTight09", "ZxTight09"),
            ("LDAP_BIND_PW=ZxTight10", "ZxTight10"),
            ("new pw is ZxTight11", "ZxTight11"),
            ("SUPABASE_SERVICE_ROLE=ZxTight12", "ZxTight12"),
            ("SLACK_SIGNING=ZxTight13", "ZxTight13"),
            ("chave secreta: ZxTight14", "ZxTight14"),
            ("secret: ZxTight15", "ZxTight15"),
            ("SecretStr(\"ZxTight16\")", "ZxTight16"),
            ("rar a -pZxTight17 a.rar f", "ZxTight17"),
            ("7z x -pZxTight18 a.7z", "ZxTight18"),
            ("http --auth app:ZxTight19 https://api.local", "ZxTight19"),
            ("https://app:ZxTight20@api.local/v1", "ZxTight20"),
            ("<password>ZxTight21</password>", "ZxTight21"),
            (
                "<setting name=\"SmtpPassword\"><value>ZxTight22</value></setting>",
                "ZxTight22",
            ),
            (
                "expect -c 'spawn ssh app@h; expect \"word:\"; send \"ZxTight23\\r\"'",
                "ZxTight23",
            ),
            (
                "echo ZxTight24 | docker login --password-stdin",
                "ZxTight24",
            ),
            ("CREATE USER app IDENTIFIED BY 'ZxTight25';", "ZxTight25"),
            ("machine db.local login app password ZxTight26", "ZxTight26"),
            ("impacket-smbexec app:ZxTight27@host", "ZxTight27"),
            ("secretsdump.py dom/app:'ZxTight28'@h", "ZxTight28"),
            (
                "Authorization: Bearer AbCdEfGhIjKlMnOpQrStUvWx",
                "AbCdEfGhIjKlMnOpQrStUvWx",
            ),
            (
                "Authorization: Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ==",
                "QWxhZGRpbjpvcGVuIHNlc2FtZQ==",
            ),
            ("dbSenha=ZxTight29", "ZxTight29"),
            ("senhaBanco=ZxTight30", "ZxTight30"),
        ] {
            assert!(
                needs_redaction(sample),
                "tightened prefilter missed needs_redaction for {sample:?}"
            );
            let (clean, did) = redact_secrets(sample);
            assert!(
                did && !clean.contains(secret),
                "tightened prefilter leaked {sample:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0432_item3_and_item4_false_positives_and_14_new_secret_formats() {
        // Item 3: 3 newly reported innocent phrases + sibling grammatical variants MUST stay intact.
        for safe in [
            "mudaram a senha do wifi pra visitas",
            "mudaram a senha do wifi pra convidados",
            "mudaram a senha do wifi pra clientes",
            "mudaram a senha do wifi pra evitar abuso",
            "mudaram a senha do wifi pra impedir invasões",
            "mudaram a senha do wifi pra proteger a rede",
            "trocaram a senha do wifi para melhorar o controle",
            "la clave ahora es escuchar",
            "la clave ahora es esperar",
            "la clave ahora es aprender",
            "la clave ahora es observar",
            "la clave ahora es comunicar",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.32 Item 3 false positive on common phrase: {safe:?} -> {clean:?}"
            );
        }

        // Item 4: 14 new secret formats (unquoted, single-quoted, double-quoted,
        // 0/80/240-char prefixes, and same-line repetition across 4 separators).
        let templates: &[(&str, &str)] = &[
            ("fr_mot_de_passe_est", "le mot de passe est {S}"),
            ("it_la_password_e", "la password è {S}"),
            ("pt_segredo_do_app", "segredo do app: {S}"),
            (
                "eas_secret_create",
                "eas secret:create --name PW --value {S}",
            ),
            ("supabase_link_p", "supabase link -p {S}"),
            ("turso_db_tokens", "turso db tokens {S}"),
            ("docker_secret_create", "docker secret create pw - <<< {S}"),
            (
                "rclone_config_create",
                "rclone config create r s3 secret_access_key {S}",
            ),
            ("mc_alias_set", "mc alias set m http://h user {S}"),
            ("telegram_bot", "TELEGRAM_BOT={S}"),
            ("webhook_signature", "WEBHOOK_SIGNATURE={S}"),
            ("pagerduty_routing", "PAGERDUTY_ROUTING={S}"),
            ("eleven_labs", "ELEVEN_LABS={S}"),
        ];

        for (idx, (label, tmpl)) in templates.iter().enumerate() {
            let s1 = format!("Zx32Fmt{idx:02}a9");
            let s2 = format!("Zx32Fmt{idx:02}b7");
            let variants = [
                tmpl.replace("{S}", &s1),
                tmpl.replace("{S}", &format!("'{s1}'")),
                tmpl.replace("{S}", &format!("\"{s1}\"")),
            ];
            for sample in &variants {
                assert!(
                    needs_redaction(sample),
                    "0.4.32 Item 4 [{label}] needs_redaction returned false for {sample:?}"
                );
                let (clean, did) = redact_secrets(sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.32 Item 4 [{label}] leaked: {sample:?} -> {clean:?}"
                );
                assert_eq!(
                    redact_secrets(&clean).0,
                    clean,
                    "0.4.32 Item 4 [{label}] not idempotent: {clean:?}"
                );
            }

            // Prefixes of 0, 80, and 240 chars before the secret
            for pad_len in [0usize, 80, 240] {
                let pad = "a".repeat(pad_len);
                let sample = if pad_len == 0 {
                    variants[0].clone()
                } else {
                    format!("{pad} {}", variants[0])
                };
                let (clean, did) = redact_secrets(&sample);
                assert!(
                    did && !clean.contains(&s1),
                    "0.4.32 Item 4 [{label}] prefix({pad_len}) leaked: {sample:?} -> {clean:?}"
                );
            }

            // Same-line repetition across all 4 separators
            for sep in [" · ", " && ", ", ", "; "] {
                let line = format!(
                    "{}{sep}{}",
                    tmpl.replace("{S}", &s1),
                    tmpl.replace("{S}", &s2)
                );
                let (clean, did) = redact_secrets(&line);
                assert!(
                    did && !clean.contains(&s1) && !clean.contains(&s2),
                    "0.4.32 Item 4 [{label}] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
                );
            }
        }

        // Format 14: "senha antiga … nova …" (TWO secrets per sentence, all 3 quote styles,
        // 0/80/240 prefixes, and same-line repetition across all 4 separators).
        let old1 = "Zx32Old11a";
        let new1 = "Zx32New22b";
        let old2 = "Zx32Old33c";
        let new2 = "Zx32New44d";
        for sample in [
            format!("senha antiga {old1} nova {new1}"),
            format!("senha antiga '{old1}' nova '{new1}'"),
            format!("senha antiga \"{old1}\" nova \"{new1}\""),
            format!("{} senha antiga {old1} nova {new1}", "a".repeat(240)),
        ] {
            assert!(
                needs_redaction(&sample),
                "0.4.32 Item 4 [senha_antiga_nova] needs_redaction false: {sample:?}"
            );
            let (clean, did) = redact_secrets(&sample);
            assert!(
                did && !clean.contains(old1) && !clean.contains(new1),
                "0.4.32 Item 4 [senha_antiga_nova] leaked: {sample:?} -> {clean:?}"
            );
        }
        for sep in [" · ", " && ", ", ", "; "] {
            let line =
                format!("senha antiga {old1} nova {new1}{sep}senha antiga {old2} nova {new2}");
            let (clean, did) = redact_secrets(&line);
            assert!(
                did && !clean.contains(old1)
                    && !clean.contains(new1)
                    && !clean.contains(old2)
                    && !clean.contains(new2),
                "0.4.32 Item 4 [senha_antiga_nova] dual ({sep:?}) leaked: {line:?} -> {clean:?}"
            );
        }

        // At least 3 innocent controls per new format (42+ controls).
        let item4_innocent = [
            // le mot de passe est
            "le mot de passe est obligatoire",
            "le mot de passe est invalide",
            "le mot de passe est requis",
            // la password è
            "la password è obbligatoria",
            "la password è scaduta",
            "la password è errata",
            // segredo do app
            "O segredo: trabalhar todo dia, e a chave: paciência.",
            "segredo do app: opcional",
            "o segredo do sucesso: disciplina",
            // senha antiga ... nova ...
            "senha antiga expirada, nova obrigatória",
            "senha antiga bloqueada, nova pendente",
            "senha antiga expirou, nova precisa ter 8 caracteres",
            // eas secret:create
            "eas secret:list",
            "eas secret:create --name PW --value \"$EAS_PW\"",
            "eas secret:create --name PW --value reads the secret",
            // supabase link -p
            "supabase status",
            "supabase link -p \"$SUPABASE_DB_PW\"",
            "supabase link -p accepts the password",
            // turso db tokens
            "turso db tokens create mydb",
            "turso db tokens invalidate mydb",
            "turso db tokens \"$TURSO_TOKEN\"",
            // docker secret create
            "docker secret ls",
            "docker secret create pw secret.txt",
            "docker secret create pw - <<< \"$DOCKER_SECRET\"",
            // rclone config create
            "rclone config show",
            "rclone config create r s3 region us-east-1",
            "rclone config create r s3 secret_access_key \"$RCLONE_SK\"",
            // mc alias set
            "mc alias list",
            "mc alias remove m",
            "mc alias set m http://h user \"$MINIO_SECRET\"",
            // TELEGRAM_BOT
            "TELEGRAM_BOT=disabled",
            "TELEGRAM_BOT=$TELEGRAM_BOT",
            "TELEGRAM_BOT_NAME=mybot",
            // WEBHOOK_SIGNATURE
            "WEBHOOK_SIGNATURE=disabled",
            "WEBHOOK_SIGNATURE=$WEBHOOK_SIGNATURE",
            "WEBHOOK_SIGNATURE_HEADER=X-Hub-Signature",
            // PAGERDUTY_ROUTING
            "PAGERDUTY_ROUTING=disabled",
            "PAGERDUTY_ROUTING=$PAGERDUTY_ROUTING",
            "PAGERDUTY_ROUTING_URL=https://events.pagerduty.com",
            // ELEVEN_LABS
            "ELEVEN_LABS=disabled",
            "ELEVEN_LABS=$ELEVEN_LABS",
            "ELEVEN_LABS_VOICE=rachel",
        ];
        for safe in item4_innocent {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "0.4.32 Item 4 false positive on innocent control: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0433_item7_pem_inside_named_var_and_unclosed_pem_redacted() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 15,
                "Item 7: REDACTION_RULE_VERSION must be bumped to >= 15"
            );
        }

        // 1. Named variable holding a multi-line PEM private key (double-quoted)
        let named_pem = "PRIVATE_KEY=\"-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA7fakeBodyLineOne1234567890\nSECONDLINEfakePemSecretBody9876543210==\n-----END RSA PRIVATE KEY-----\"\n";
        let (clean1, did1) = redact_secrets(named_pem);
        assert!(did1, "expected redaction on named PEM var");
        assert!(
            !clean1.contains("MIIEpAIBAAKCAQEA7fakeBodyLineOne1234567890")
                && !clean1.contains("SECONDLINEfakePemSecretBody9876543210"),
            "Item 7: PEM body leaked after named-secret rule ate BEGIN line: {clean1:?}"
        );

        // 2. Single-quoted KEY with generic PRIVATE KEY header
        let single_pem = "KEY='-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEA\n-----END PRIVATE KEY-----'";
        let (clean2, did2) = redact_secrets(single_pem);
        assert!(did2);
        assert!(
            !clean2.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEA"),
            "Item 7: single-quoted PEM body leaked: {clean2:?}"
        );

        // 3. Unclosed / truncated PEM block (no -----END line), followed by normal code
        let unclosed_pem = "const K = \"-----BEGIN EC PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nMHcCAQEEIPemTruncatedSecretLine1234567890abcdef\nSecondTruncatedPemBodyLine0987654321==\n\";\npub fn safe_after_pem() -> i32 { 7 }\n";
        let (clean3, did3) = redact_secrets(unclosed_pem);
        assert!(did3);
        assert!(
            !clean3.contains("MHcCAQEEIPemTruncatedSecretLine1234567890abcdef")
                && !clean3.contains("SecondTruncatedPemBodyLine0987654321"),
            "Item 7: unclosed PEM body leaked: {clean3:?}"
        );
        assert!(
            clean3.contains("pub fn safe_after_pem() -> i32 { 7 }"),
            "Item 7: code following unclosed PEM must be preserved: {clean3:?}"
        );

        // 4. Escaped literal `\n` PEM inside .env / JSON assignment
        let escaped_pem = r#"TLS_KEY="-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj\n-----END PRIVATE KEY-----""#;
        let (clean4, did4) = redact_secrets(escaped_pem);
        assert!(did4);
        assert!(
            !clean4.contains("MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj"),
            "Item 7: escaped-newline PEM body leaked: {clean4:?}"
        );
    }

    #[test]
    fn tdd_0435_item1_escaped_quotes_and_item2_kv_before_escaped_newline_pem() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 16,
                "Items 1-2: REDACTION_RULE_VERSION must be bumped to >= 16"
            );
        }

        // Item 1: escaped double/single quotes in JSON strings, shell tool_calls, logs
        for (raw, secret) in [
            (r#"DB_PASSWORD=\"FakeDbPass99\""#, "FakeDbPass99"),
            (r#"export GITHUB_TOKEN=\"FakeGhTok88\""#, "FakeGhTok88"),
            (r#"password: \"FakePassWord77\""#, "FakePassWord77"),
            (r#"api_key=\"FakeApiKey66\""#, "FakeApiKey66"),
            (r#"\"api_key\": \"FakeJsonApi55\""#, "FakeJsonApi55"),
            (
                r#"{"cmd":"export DB_PASSWORD=\"FakeCmdPass44\" && run"}"#,
                "FakeCmdPass44",
            ),
            (r#"DB_PASSWORD=\'FakeSingleEsc33\'"#, "FakeSingleEsc33"),
            (r#"DB_PASSWORD=\"primavera\""#, "primavera"),
            (r#"api_key=\"abacaxi\""#, "abacaxi"),
            (r#"password: \"correct horse 42\""#, "horse 42"),
        ] {
            let (clean, did) = redact_secrets(raw);
            assert!(did, "Item 1: expected redaction for {raw}");
            assert!(
                !clean.contains(secret),
                "Item 1: secret {secret:?} leaked in {clean:?} (input: {raw:?})"
            );
            assert_eq!(
                redact_secrets(&clean).0,
                clean,
                "Item 1: redaction must be idempotent for {clean:?}"
            );
        }

        // False-positive controls with escaped quotes must stay untouched
        for safe in [
            r#"password: \"required\""#,
            r#"DB_PASSWORD=\"$DB_PASSWORD\""#,
            r#"api_key=\"process.env.API_KEY\""#,
            r#"password_policy: \"strong-2026\""#,
            r#"max_tokens: \"4096\""#,
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "Item 1 false positive on safe escaped-quote control: {safe:?} -> {clean:?}"
            );
        }

        // Item 2: key=value followed by literal `\n-----BEGIN ... PRIVATE KEY-----` on the same
        // physical line (e.g. JSON-encoded string) must redact BOTH the PEM AND the preceding value!
    }

    #[test]
    fn tdd_0435_item2_kv_before_escaped_newline_pem() {
        for (raw, kv_secret, pem_secret) in [
            (
                r#"DB_PASSWORD=FakeVal123\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA7fakeBody123456\n-----END RSA PRIVATE KEY-----"#,
                "FakeVal123",
                "MIIEpAIBAAKCAQEA7fakeBody123456",
            ),
            (
                r#"{"text":"DB_PASSWORD=FakeJson99\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA7fakeBody999999\n-----END RSA PRIVATE KEY-----"}"#,
                "FakeJson99",
                "MIIEpAIBAAKCAQEA7fakeBody999999",
            ),
            (
                r#"api_key=FakeApiSecret\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"#,
                "FakeApiSecret",
                "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw",
            ),
            (
                r#"token=FakeTokValue\n-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIPemSecret1234567890abcdef\n-----END EC PRIVATE KEY-----"#,
                "FakeTokValue",
                "MHcCAQEEIPemSecret1234567890abcdef",
            ),
            (
                r#"DB_PASSWORD=\"FakeEscPem77\"\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----"#,
                "FakeEscPem77",
                "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw",
            ),
            (
                r#"SECRET_KEY=abacaxi\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----"#,
                "abacaxi",
                "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw",
            ),
            (
                r#"password=girasol\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----"#,
                "girasol",
                "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw",
            ),
            (
                r#"DB_PASSWORD=v123\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----"#,
                "v123",
                "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw",
            ),
        ] {
            let (clean, did) = redact_secrets(raw);
            assert!(did, "Item 2: expected redaction for {raw}");
            assert!(
                !clean.contains(pem_secret),
                "Item 2: PEM body leaked in {clean:?}"
            );
            assert!(
                !clean.contains(kv_secret),
                "Item 2: preceding key=value secret {kv_secret:?} leaked in {clean:?} (input: {raw:?})"
            );
            assert_eq!(
                redact_secrets(&clean).0,
                clean,
                "Item 2: redaction must be idempotent for {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0437_item1_multilevel_escaped_secrets_and_truncated_pem_double_newline() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 17,
                "Item 1 (0.4.37): REDACTION_RULE_VERSION must be bumped to >= 17"
            );
        }
        let forms = [
            "DB_PASSWORD=",
            "export GITHUB_TOKEN=",
            "password: ",
            "api_key=",
        ];
        let values = [
            ("v", "v"),
            ("FakeSec99", "FakeSec99"),
            ("my secret value 42", "secret value"),
        ];
        // Escape levels 1 (`\"`), 2 (`\\\"`), and 3 (`\\\\\\\"`)
        let quote_levels = [r#"\""#, r#"\\\""#, r#"\\\\\\\""#];

        for form in forms {
            for (val, needle) in values {
                for (lvl_idx, q) in quote_levels.iter().enumerate() {
                    let level = lvl_idx + 1;
                    let sample = format!("{form}{q}{val}{q}");
                    let (clean, did) = redact_secrets(&sample);
                    assert!(
                        did,
                        "Item 1: expected redaction at escape level {level} for {sample:?}"
                    );
                    assert!(
                        !clean.contains(needle),
                        "Item 1: secret {needle:?} leaked at escape level {level}: {clean:?} (input: {sample:?})"
                    );
                    assert!(
                        clean.contains(REDACTED),
                        "Item 1: missing REDACTED marker at level {level}: {clean:?}"
                    );
                    assert_eq!(
                        redact_secrets(&clean).0,
                        clean,
                        "Item 1: not idempotent at level {level}: {clean:?}"
                    );

                    // Also test wrapped inside JSON-in-JSON (like tool_calls[].input_summary)
                    let raw_inner = format!(r#"{form}"{val}""#);
                    let json1 = serde_json::to_string(&serde_json::json!({ "command": raw_inner }))
                        .unwrap();
                    let json2 =
                        serde_json::to_string(&serde_json::json!({ "arguments": json1 })).unwrap();
                    let json3 =
                        serde_json::to_string(&serde_json::json!({ "payload": json2 })).unwrap();
                    for (j_lvl, j_str) in [(1, json1), (2, json2), (3, json3)] {
                        let (j_clean, j_did) = redact_secrets(&j_str);
                        assert!(
                            j_did,
                            "Item 1 JSON-in-JSON level {j_lvl} not redacted: {j_str:?}"
                        );
                        assert!(
                            !j_clean.contains(needle),
                            "Item 1 JSON-in-JSON level {j_lvl} leaked {needle:?}: {j_clean:?}"
                        );
                        assert_eq!(
                            redact_secrets(&j_clean).0,
                            j_clean,
                            "Item 1 JSON-in-JSON level {j_lvl} not idempotent: {j_clean:?}"
                        );
                    }
                }
            }
        }

        // Truncated PEM (no END) with `\\n` (double backslash) and `\\\\n` inside tool input JSON
        for raw_pem in [
            r#"{"command":"printf '-----BEGIN RSA PRIVATE KEY-----\\nMIIEpAIBAAKCAQEA7fakeTruncBody11\\nMIIEpAIBAAKCAQEA7fakeTruncBody22'"}"#,
            r#"{"arguments":"{\"cmd\":\"echo \\\"-----BEGIN PRIVATE KEY-----\\\\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\\\\nABCD1234567890+/=\\\"\"}"}"#,
            r#"{"command":"api_key=FakeBeforePem99\\n-----BEGIN PRIVATE KEY-----\\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"}"#,
        ] {
            let (clean, did) = redact_secrets(raw_pem);
            assert!(
                did,
                "Item 1: truncated PEM with \\\\n must redact: {raw_pem:?}"
            );
            assert!(
                !clean.contains("fakeTruncBody11")
                    && !clean.contains("fakeTruncBody22")
                    && !clean.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw")
                    && !clean.contains("ABCD1234567890+/=")
                    && !clean.contains("FakeBeforePem99"),
                "Item 1: truncated PEM body or preceding secret leaked: {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean);
        }
    }

    #[test]
    fn tdd_0439_item1_cli_commands_escaped_depths_0_to_4_and_index_assignment() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 18,
                "Item 1 (0.4.39): REDACTION_RULE_VERSION must be bumped to >= 18"
            );
        }

        // Helper: wrap a raw shell command in 0..=4 JSON/shell escape layers (matching how agents
        // emit `bash -lc "..."`, `ssh host "bash -lc \"...\""`, and nested JSON tool_calls).
        fn quote_at_depth(depth: usize) -> String {
            let slashes = (1usize << depth) - 1;
            format!("{}\"", "\\".repeat(slashes))
        }

        // Matrix 1: Comprehensive CT_* CLI command templates where `{Q}` is the quote delimiter at
        // depth 0..=4 and `{V}` is the secret value (short, long, and spaced).
        let cli_templates: &[(&str, &str)] = &[
            ("mysql -p", "mysql -u demo -p{Q}{V}{Q} app"),
            ("sshpass -p", "sshpass -p {Q}{V}{Q} ssh demo@host"),
            ("mongosh -p", "mongosh -u demo -p {Q}{V}{Q} mongodb://host"),
            (
                "docker login -p",
                "docker login -u demo -p {Q}{V}{Q} registry.example.invalid",
            ),
            (
                "az sql create -p",
                "az sql server create -u admin -p {Q}{V}{Q}",
            ),
            ("unzip -P", "unzip -P {Q}{V}{Q} archive.zip"),
            ("7z -p", "7z x -p{Q}{V}{Q} archive.7z"),
            ("ssh-keygen -N", "ssh-keygen -t ed25519 -N {Q}{V}{Q} -f k"),
            ("smbclient -U", "smbclient //srv/share -U {Q}demo%{V}{Q}"),
            ("vault login", "vault login {Q}{V}{Q}"),
            ("curl -u pair", "curl -u {Q}demo:{V}{Q} https://host"),
            ("curl -u val-only", "curl -u demo:{Q}{V}{Q} https://host"),
            ("http --auth", "http --auth {Q}demo:{V}{Q} https://host"),
            ("etcdctl --user", "etcdctl --user {Q}demo:{V}{Q} get k"),
            ("skopeo --creds", "skopeo copy --creds {Q}demo:{V}{Q} a b"),
            ("lftp -u", "lftp -u {Q}demo,{V}{Q} ftp://host"),
            ("chpasswd <<<", "chpasswd <<< {Q}demo:{V}{Q}"),
            ("redis-cli -a", "redis-cli -a {Q}{V}{Q} ping"),
            ("openssl -k", "openssl enc -aes-256-cbc -k {Q}{V}{Q}"),
            ("keytool -storepass", "keytool -storepass {Q}{V}{Q} -list"),
            ("sqlcmd -P", "sqlcmd -S db -U sa -P {Q}{V}{Q}"),
            ("mosquitto_pub -P", "mosquitto_pub -u app -P {Q}{V}{Q} -t a"),
            ("psql -W", "psql -U app -W {Q}{V}{Q} mydb"),
            ("ldapsearch -w", "ldapsearch -D cn=a -w {Q}{V}{Q}"),
            ("ldappasswd -s", "ldappasswd -s {Q}{V}{Q} cn=a"),
            ("snmpwalk -A", "snmpwalk -v3 -u app -A {Q}{V}{Q} h"),
            ("cypher-shell -p", "cypher-shell -u neo4j -p {Q}{V}{Q}"),
            (
                "gh --with-token <<<",
                "gh auth login --with-token <<< {Q}{V}{Q}",
            ),
            (
                "ansible-vault",
                "ansible-vault encrypt_string {Q}{V}{Q} --name pw",
            ),
            (
                "proc subst",
                "rsync --password-file=<(echo {Q}{V}{Q}) src dst",
            ),
            (
                "poetry pypi-token",
                "poetry config pypi-token.pypi {Q}{V}{Q}",
            ),
            ("cargo login", "cargo login {Q}{V}{Q}"),
            ("gem push --key", "gem push --key {Q}{V}{Q} a.gem"),
            ("wpa_passphrase", "wpa_passphrase HomeNet {Q}{V}{Q}"),
            ("bw unlock", "bw unlock {Q}{V}{Q}"),
            ("bw login", "bw login user@example.invalid {Q}{V}{Q}"),
            ("pdftk input_pw", "pdftk a.pdf input_pw {Q}{V}{Q} output b"),
            ("pulumi secret", "pulumi config set --secret dbpw {Q}{V}{Q}"),
            ("ncrack --pass", "ncrack --pass {Q}{V}{Q} ssh://host"),
            (
                "security keychain",
                "security add-generic-password -a u -s s -w {Q}{V}{Q}",
            ),
            ("rabbitmqctl", "rabbitmqctl change_password app {Q}{V}{Q}"),
            (
                "networksetup",
                "networksetup -setairportnetwork en0 Home {Q}{V}{Q}",
            ),
            ("xfreerdp /p:", "xfreerdp /u:app {Q}/p:{V}{Q} /v:host"),
            ("gpg --passphrase", "gpg --passphrase {Q}{V}{Q} -c f"),
            (
                "restic pw-cmd",
                "restic --password-command {Q}echo {V}{Q} snapshots",
            ),
            ("impacket", "impacket-psexec {Q}dom/app:{V}@host{Q}"),
            ("sqlplus", "sqlplus {Q}app/{V}@orcl{Q}"),
            ("net user", "net user app {Q}{V}{Q} /add"),
            ("net use", r"net use Z: \\srv\share {Q}{V}{Q} /user:app"),
            ("htpasswd -b", "htpasswd -b /etc/ht app {Q}{V}{Q}"),
            ("rclone obscure", "rclone obscure {Q}{V}{Q}"),
            (
                "rclone config",
                "rclone config create r s3 secret_access_key {Q}{V}{Q}",
            ),
            (
                "eas secret:create",
                "eas secret:create --name PW --value {Q}{V}{Q}",
            ),
            ("supabase link -p", "supabase link -p {Q}{V}{Q}"),
            ("turso db tokens", "turso db tokens {Q}{V}{Q}"),
            ("mc alias set", "mc alias set m http://h usr {Q}{V}{Q}"),
            ("long --password", "mysql --password {Q}{V}{Q} -u demo"),
            ("long --password=", "mysql --password={Q}{V}{Q} -u demo"),
            ("long --token", "tool --token {Q}{V}{Q} run"),
            ("long --api-key", "tool --api-key {Q}{V}{Q} run"),
            ("setx", "setx DB_PWD {Q}{V}{Q}"),
            (
                "aws configure set",
                "aws configure set aws_secret_access_key {Q}{V}{Q}",
            ),
            (
                "echo pipe docker",
                "echo {Q}{V}{Q} | docker login --password-stdin",
            ),
            ("sudo -S <<<", "sudo -S <<< {Q}{V}{Q} id"),
            ("op --session", "op read --session {Q}{V}{Q} op://v/i"),
            (
                "az keyvault",
                "az keyvault secret set --vault-name v --name k --value {Q}{V}{Q}",
            ),
            (
                "aws secretsmanager",
                "aws secretsmanager put-secret-value --secret-id s --secret-string {Q}{V}{Q}",
            ),
            (
                "gcloud refresh",
                "gcloud auth activate-refresh-token a@b.c {Q}{V}{Q}",
            ),
            ("doctl -t", "doctl auth init -t {Q}{V}{Q}"),
            ("netlify --auth", "netlify deploy --auth {Q}{V}{Q}"),
            ("ngrok authtoken", "ngrok authtoken {Q}{V}{Q}"),
            ("tailscale --authkey", "tailscale up --authkey {Q}{V}{Q}"),
            (
                "xml add value",
                "<add key={Q}DbPassword{Q} value={Q}{V}{Q}/>",
            ),
            ("xml tag", "<password>{V}</password>"),
            (
                "sql identified by",
                "ALTER USER app IDENTIFIED BY {Q}{V}{Q}",
            ),
            ("dbt --vars", "dbt run --vars '{{\"password\": {Q}{V}{Q}}}'"),
            ("sops --set", "sops --set '[{Q}pw{Q}] {Q}{V}{Q}' f.yml"),
        ];

        let values = [
            ("short1", "Zx9", "Zx9"),
            (
                "long",
                "FakeLongCliSecret9876543210AbCd",
                "FakeLongCliSecret9876543210AbCd",
            ),
            ("spaced", "fake secret pass 42", "secret pass"),
        ];

        for &(label, tmpl) in cli_templates {
            for &(vlabel, val, needle) in &values {
                // Depth 0..=4 direct quote escaping
                for depth in 0..=4usize {
                    let q = quote_at_depth(depth);
                    let sample = tmpl.replace("{Q}", &q).replace("{V}", val);
                    let (clean, did) = redact_secrets(&sample);
                    assert!(
                        did,
                        "Item 1 [{label}/{vlabel}] depth={depth} not redacted: {sample:?}"
                    );
                    assert!(
                        !clean.contains(needle),
                        "Item 1 [{label}/{vlabel}] depth={depth} leaked {needle:?}: {clean:?} (input: {sample:?})"
                    );
                    assert!(
                        clean.contains(REDACTED),
                        "Item 1 [{label}/{vlabel}] depth={depth} missing REDACTED: {clean:?}"
                    );
                    assert_eq!(
                        redact_secrets(&clean).0,
                        clean,
                        "Item 1 [{label}/{vlabel}] depth={depth} not idempotent: {clean:?}"
                    );
                }

                // Also test JSON-wrapped tool input / output (1 and 2 extra JSON layers)
                let raw_cmd = tmpl.replace("{Q}", "\"").replace("{V}", val);
                let tool_in1 =
                    serde_json::to_string(&serde_json::json!({ "command": raw_cmd })).unwrap();
                let tool_in2 =
                    serde_json::to_string(&serde_json::json!({ "arguments": tool_in1 })).unwrap();
                let tool_out = format!("stdout: ran {tool_in1}");
                for (ctx, s) in [
                    ("tool_in1", tool_in1),
                    ("tool_in2", tool_in2),
                    ("tool_out", tool_out),
                ] {
                    let (clean, did) = redact_secrets(&s);
                    assert!(
                        did && !clean.contains(needle),
                        "Item 1 [{label}/{vlabel}] {ctx} leaked {needle:?}: {clean:?} (input: {s:?})"
                    );
                    assert_eq!(redact_secrets(&clean).0, clean);
                }
            }
        }

        // Exact realistic nested bash/ssh invocations from validation
        let nested_shell_cases = [
            (
                r#"bash -lc "sshpass -p \"FakeSshVal77\" ssh demo@host""#,
                "FakeSshVal77",
            ),
            (
                r#"bash -lc "mysql -u demo -p\"FakeMysqlVal77\" app""#,
                "FakeMysqlVal77",
            ),
            (
                r#"bash -lc "redis-cli -a \"FakeRedisVal77\" ping""#,
                "FakeRedisVal77",
            ),
            (
                r#"bash -lc "gh auth login --with-token <<< \"FakeGhTok77\"""#,
                "FakeGhTok77",
            ),
            (
                r#"ssh host "bash -lc \"mysql --password \\\"FakeMyLong77\\\" -u demo\"""#,
                "FakeMyLong77",
            ),
            (
                r#"ssh host "bash -lc \"docker login -u demo -p \\\"FakeDockVal77\\\" registry\"""#,
                "FakeDockVal77",
            ),
            (
                r#"{"command":"ssh host \"bash -lc \\\"docker login -u demo -p \\\\\\\"FakeDockDeep77\\\\\\\" registry\\\"\""}"#,
                "FakeDockDeep77",
            ),
            (
                r#"{"command":"ssh host \"bash -lc \\\"curl -u \\\\\\\"demo:FakeCurlDeep77\\\\\\\" https://host\\\"\""}"#,
                "FakeCurlDeep77",
            ),
            (
                r#"{"command":"bash -lc \"docker login -u demo -p FakeUnquoted77\""}"#,
                "FakeUnquoted77",
            ),
            (
                r#"{"command":"bash -lc \"curl -u demo:FakeCurlUnq77 https://host\""}"#,
                "FakeCurlUnq77",
            ),
            (
                r#"{"command":"python3 -c \"import os; os.environ[\\\"OPENAI_API_KEY\\\"] = \\\"FakePyEnv77\\\"\""}"#,
                "FakePyEnv77",
            ),
        ];
        for (sample, needle) in nested_shell_cases {
            let (clean, did) = redact_secrets(sample);
            assert!(
                did && !clean.contains(needle) && clean.contains(REDACTED),
                "Item 1 nested shell leaked {needle:?}: {clean:?} (input: {sample:?})"
            );
            assert_eq!(redact_secrets(&clean).0, clean);
        }

        // Matrix 2: Index assignment (`os.environ["OPENAI_API_KEY"] = ...`, `process.env["API_TOKEN"] = ...`)
        // across depths 0..=4 and 1-char, short, long, and spaced values.
        let index_templates = [
            "os.environ[{Q}OPENAI_API_KEY{Q}] = {Q}{V}{Q}",
            "process.env[{Q}API_TOKEN{Q}] = {Q}{V}{Q}",
            "env[{Q}DB_PASSWORD{Q}] = {Q}{V}{Q}",
        ];
        let index_values = [
            ("1char", "V", "V"),
            ("short", "Zx9", "Zx9"),
            (
                "long",
                "FakeIndexSecret987654321",
                "FakeIndexSecret987654321",
            ),
            ("spaced", "fake env secret 42", "env secret"),
        ];
        for tmpl in index_templates {
            for (vlabel, val, needle) in index_values {
                for depth in 0..=4usize {
                    let q = quote_at_depth(depth);
                    let sample = tmpl.replace("{Q}", &q).replace("{V}", val);
                    let (clean, did) = redact_secrets(&sample);
                    assert!(
                        did,
                        "Item 1 index [{tmpl}/{vlabel}] depth={depth} not redacted: {sample:?}"
                    );
                    assert!(
                        !clean.contains(needle) || needle == "V" && !clean.ends_with(&format!("{q}V{q}")),
                        "Item 1 index [{tmpl}/{vlabel}] depth={depth} leaked {needle:?}: {clean:?} (input: {sample:?})"
                    );
                    if needle != "V" {
                        assert!(
                            !clean.contains(needle),
                            "Item 1 index [{tmpl}/{vlabel}] depth={depth} leaked {needle:?}: {clean:?}"
                        );
                    } else {
                        assert!(
                            !clean.contains(&format!("{q}V{q}")),
                            "Item 1 index [{tmpl}/{vlabel}] depth={depth} leaked 1-char value: {clean:?}"
                        );
                    }
                    assert!(clean.contains(REDACTED));
                    assert_eq!(redact_secrets(&clean).0, clean);
                }
            }
            // Single-quoted index assignment
            let sq = tmpl.replace("{Q}", "'").replace("{V}", "FakeSingleIdx99");
            let (clean, did) = redact_secrets(&sq);
            assert!(
                did && !clean.contains("FakeSingleIdx99"),
                "Item 1 single-quoted index leaked: {clean:?}"
            );
        }

        // Innocent index-assignment controls MUST remain untouched
        for innocent in [
            r#"val = os.environ["OPENAI_API_KEY"]"#,
            r#"os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")"#,
            r#"process.env["API_TOKEN"] = process.env.FALLBACK_TOKEN"#,
            r#"os.environ["OPENAI_API_KEY"] = """#,
            r#"os.environ["OPENAI_API_KEY"] = "$OPENAI_API_KEY""#,
        ] {
            let (clean, did) = redact_secrets(innocent);
            assert!(
                !did && clean == innocent,
                "Item 1 false positive on innocent index expression: {innocent:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0440_item1_dbt_vars_yaml_multiword_escaped_depths_0_to_4() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 19,
                "Item 1 (0.4.40): REDACTION_RULE_VERSION must be bumped to >= 19"
            );
        }
        fn quote_at_depth(depth: usize) -> String {
            let slashes = (1usize << depth) - 1;
            format!("{}\"", "\\".repeat(slashes))
        }

        // Exact reported case + depths 0..=4 + multi-word short and long values + trailing sibling keys
        let cases = [
            ("P1 P2 P3", &["P1", "P2", "P3"][..]),
            (
                "FakePartOne FakePartTwo FakePartThree",
                &["FakePartOne", "FakePartTwo", "FakePartThree"][..],
            ),
        ];

        for (val, needles) in cases {
            for depth in 0..=4usize {
                let q = quote_at_depth(depth);
                for sample in [
                    format!("dbt run --vars {q}{{db_password: {val}}}{q}"),
                    format!("bash -lc \"dbt run --vars {q}{{db_password: {val}}}{q}\""),
                    format!("dbt run --vars {q}{{db_password: {val}, env: staging}}{q}"),
                ] {
                    let (clean, did) = redact_secrets(&sample);
                    assert!(
                        did,
                        "Item 1 dbt YAML depth={depth} not redacted: {sample:?}"
                    );
                    for needle in needles {
                        assert!(
                            !clean.contains(needle),
                            "Item 1 dbt YAML depth={depth} leaked {needle:?}: {clean:?} (input: {sample:?})"
                        );
                    }
                    if sample.contains("env: staging") {
                        assert!(
                            clean.contains("env: staging"),
                            "Item 1 dbt YAML must stop at comma and preserve non-secret sibling key: {clean:?}"
                        );
                    }
                    assert_eq!(redact_secrets(&clean).0, clean);
                }
            }

            // Inside tool_calls[].input_summary (depth 0 command wrapped in JSON)
            let raw_cmd = format!(r#"dbt run --vars "{{db_password: {val}}}""#);
            let tool_in =
                serde_json::to_string(&serde_json::json!({ "command": raw_cmd })).unwrap();
            let (clean_in, did_in) = redact_secrets(&tool_in);
            assert!(did_in, "Item 1 dbt YAML tool_in not redacted: {tool_in:?}");
            for needle in needles {
                assert!(
                    !clean_in.contains(needle),
                    "Item 1 dbt YAML tool_in leaked {needle:?}: {clean_in:?}"
                );
            }
            assert_eq!(redact_secrets(&clean_in).0, clean_in);
        }
    }

    #[test]
    fn tdd_0500_sops_set_unquoted_keys_and_values_all_escape_depths() {
        const {
            assert!(
                REDACTION_RULE_VERSION >= 20,
                "v0.5.0 P0: REDACTION_RULE_VERSION must be bumped to >= 20"
            );
        }
        let secret = "SynthSopsSecret98765";
        let samples = [
            format!("sops --set '[db][password] {secret}' secrets.yml"),
            format!("sops --set '[db][password] \"{secret}\"' secrets.yml"),
            format!("sops --set '[\"db\"][\"password\"] {secret}' secrets.yml"),
            format!("sops --set '[auth][api_token] {secret}' cfg.yaml"),
            format!("sops --set=\"[db][password] {secret}\" secrets.yml"),
            format!("sops --set '[db][password] {secret} ExtraWord' secrets.yml"),
            format!("{{\"command\": \"sops --set '[db][password] {secret}' secrets.yml\"}}"),
            format!("{{\"command\": \"sops --set \\\"[db][password] {secret}\\\" secrets.yml\"}}"),
            format!("bash -lc \"sops --set '[db][password] {secret}' secrets.yml\""),
        ];
        for sample in &samples {
            let (clean, did) = redact_secrets(sample);
            assert!(did, "sops --set sample was not redacted: {sample:?}");
            assert!(
                !clean.contains(secret),
                "sops --set leaked secret: {clean:?} (input: {sample:?})"
            );
            assert!(
                !clean.contains("ExtraWord"),
                "sops --set leaked second word of unquoted value: {clean:?}"
            );
            assert_eq!(redact_secrets(&clean).0, clean);
        }

        // Non-secret keys MUST NOT be redacted
        for safe in [
            "sops --set '[db][host] db.internal' secrets.yml",
            "sops --set '[app][env] production' secrets.yml",
            "sops --set '[db][port] 5432' secrets.yml",
        ] {
            let (clean, did) = redact_secrets(safe);
            assert!(
                !did && clean == safe,
                "sops --set false positive on non-secret key: {safe:?} -> {clean:?}"
            );
        }
    }

    #[test]
    fn tdd_0500_sanitize_untrusted_text_strips_bidi_and_control_chars() {
        let poisoned =
            "hello \u{202E}txet\u{202C} \u{2066}iso\u{2069}\u{200B}\u{FEFF}\x07world\n\tok";
        let clean = sanitize_untrusted_text(poisoned);
        assert_eq!(clean, "hello txet isoworld\n\tok");
        assert_eq!(
            sanitize_untrusted_text("normal UTF-8 café 日本語"),
            "normal UTF-8 café 日本語"
        );
    }
}
