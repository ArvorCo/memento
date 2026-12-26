//! Automatic secret redaction applied before any operational memory, command,
//! error trace, or cached tool output is stored or indexed.

use regex::{Captures, Regex};
use std::sync::OnceLock;

const REDACTED: &str = "[REDACTED_SECRET]";

fn secret_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        [
            // PEM private key blocks
            r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
            // Known API key prefixes (OpenAI, Anthropic, HuggingFace, GitHub, AWS, Google, Slack)
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{25,}|xox[baprs]-[0-9A-Za-z-]{16,})\b",
            // Stripe, Supabase, GitLab, npm, SendGrid, and Telegram keys, and JSON Web Tokens
            r"\b(?:[sr]k_(?:live|test)_[A-Za-z0-9]{10,}|whsec_[A-Za-z0-9+/=]{16,}|sb_secret_[A-Za-z0-9_-]{16,}|glpat-[A-Za-z0-9_-]{16,}|npm_[A-Za-z0-9]{30,}|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|[0-9]{8,10}:AA[A-Za-z0-9_-]{32,34}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})",
            // Bearer / Basic / Token / ApiKey authorization headers
            r"(?i)\b(?:Bearer|Basic|Token|ApiKey)\s+[A-Za-z0-9._~+/=-]{16,}",
            // URLs with embedded user:password@
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|https?|ftps?|sftp|ssh|smtps?|imaps?|pop3s?|ldaps?|socks[45]h?|wss?|nats|mssql|cockroachdb)://[^:\s/@]+:[^@\s]{3,}@",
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
        "recovery",
        "backup",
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
    }) || (words.len() == 1 && words[0] == "pass")
        || (words.iter().any(|w| w == "pass")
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
            && words[..words.len() - 1]
                .iter()
                .any(|w| PASS_CONTEXT.contains(&w.as_str())))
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

    let has_chave = words.iter().any(|w| w == "chave")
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

    None
}

fn is_bare_pin_key(name: &str) -> bool {
    let words = split_key_words(name);
    words.len() == 1 && words[0] == "pin"
}

fn is_bare_pass_key(name: &str) -> bool {
    let words = split_key_words(name);
    words.len() == 1 && words[0] == "pass"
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
            r#"(?i)(?P<key>[A-Za-zÀ-ÿ_][A-Za-zÀ-ÿ0-9_.-]{1,63}(?:[ \t]+(?:key|api|ssh|gpg|pgp|code|phrase|secreta|privada|acesso|mestra|master|(?:de|do|da)[ \t]+(?:acesso|api|wifi|cofre|banco|segredo|ssh|gpg|pgp|recupera[cç][aã]o)))?)(?P<sep>["'`*]{0,3}[ \t]{0,20}(?:=>|->|→|:=|=|:)[*]{0,2}[ \t]{0,20})(?P<value>"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|`[^`\n]{4,}`|ssh-(?:ed25519|rsa|dss)[ \t]+[A-Za-z0-9+/=]{16,}|[^\s'",;}{)(\]\[`]{4,})"#,
        )
        .expect("valid named secret regex")
    })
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
    if is_bare_pass_key(trimmed_name) && is_non_secret_pass_value(value) {
        return value;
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
/// without falsely masking key-value lookup tables like `| chave | valor |`.
pub(crate) fn redact_table_field<'a>(
    name: &str,
    col_idx: usize,
    headers: &[&str],
    value: &'a str,
) -> &'a str {
    let direct = redact_field(name, value);
    if direct != value {
        return direct;
    }
    let words = split_key_words(name.trim());
    if words.len() == 1 && matches!(words[0].as_str(), "chave" | "chaves") {
        let v = value.trim();
        if v.len() < 6
            || v.contains(char::is_whitespace)
            || is_reference(v)
            || is_non_secret_word(v)
            || v.to_ascii_lowercase().contains("_id")
            || v.bytes().all(|b| b.is_ascii_digit())
        {
            return value;
        }
        let is_kv_schema_key_col = col_idx == 0
            && headers.iter().skip(1).any(|h| {
                let hw = split_key_words(h.trim());
                hw.iter().any(|w| {
                    matches!(
                        w.as_str(),
                        "valor" | "value" | "descricao" | "description" | "tipo" | "type"
                    )
                })
            });
        let strong_shape = has_letters_and_digits(v)
            || (v.len() >= 8
                && ((v.contains(char::is_uppercase) && v.contains(char::is_lowercase))
                    || v.contains(|c: char| {
                        matches!(c, '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
                    })));
        if strong_shape || (!is_kv_schema_key_col && col_idx > 0) {
            return REDACTED;
        }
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
/// such as Python `credential: Credential = load()`, `token: Token = fetch()`, or
/// `def verify(credential: Credential, secret: Secret) -> bool:`.
fn is_type_annotation_in_context(key: &str, value: &str, trailing_after_match: &str) -> bool {
    if is_type_annotation(value) {
        return true;
    }
    let trimmed = value.trim().trim_end_matches([',', ';', '?', '!']);
    if trimmed.len() < 2 || trimmed.contains(|ch: char| ch.is_ascii_digit()) {
        return false;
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
    let followed_by_call = trailing_after_match.starts_with(['(', '[']);
    followed_by_call && !(is_password && has_letters_and_digits(value))
}

/// Whether a setting holds a type, a path, or the place where its credential is kept.
fn is_reference(value: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "[redacted",
        "<",
        "%",
        "{{",
        "./",
        "../",
        "~/",
        "http://",
        "https://",
        "file:",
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
    if let Some(variable) = value.strip_prefix('$') {
        // `$DB_PASSWORD` and `${DB_PASSWORD}`, but not the hash `$2b$12$...`.
        let named = variable.chars().all(|ch| ch.is_alphanumeric() || ch == '_');
        let digits = variable.contains(|ch: char| ch.is_ascii_digit());
        return variable.starts_with(['{', '('])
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

fn redact_named_secrets(input: &str) -> Option<String> {
    let re = named_secret();
    let mut redacted = false;
    let mut step1 = String::with_capacity(input.len());
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(found) = re.captures_at(input, pos) else {
            step1.push_str(&input[pos..]);
            break;
        };
        let whole = found.get(0).map_or(pos..pos, |all| all.range());
        let key_m = found.name("key").expect("key capture");
        let sep_m = found.name("sep").expect("sep capture");
        let key = key_m.as_str();
        let sep = sep_m.as_str();
        let raw_val = &found["value"];
        let bare_pin = is_bare_pin_key(key);
        let classify = match classify_secret_key(key) {
            Some(pw) => Some(pw),
            None if bare_pin => Some(true),
            None => None,
        };

        let mut masked_here = false;
        if let Some(password) = classify {
            let was_quoted =
                raw_val.starts_with(['"', '\'', '`']) && raw_val.ends_with(['"', '\'', '`']);
            let value = raw_val.trim_matches(['"', '\'', '`', '*']);
            let sep_is_type_like = (sep.contains(':') && !sep.contains('='))
                || sep.contains("->")
                || sep.contains('→');
            let trailing = &input[whole.end..];

            let skip = (!was_quoted
                && sep_is_type_like
                && is_type_annotation_in_context(key, value, trailing))
                || (!was_quoted && looks_like_code_call_or_path(value, trailing, password))
                || (is_bare_pass_key(key) && is_non_secret_pass_value(value))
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
                let should_mask = if bare_pin {
                    numeric_pin || is_credential(value, false)
                } else {
                    is_credential(value, password) || backtick_pw || numeric_pin || ssh_key_material
                };
                if should_mask {
                    step1.push_str(&input[pos..whole.start]);
                    step1.push_str(key);
                    step1.push_str(sep);
                    step1.push_str(REDACTED);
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
            step1.push_str(&input[pos..advance_to]);
            pos = advance_to;
        }
    }
    // Catch typed declarations initialized with a literal secret (`credential: Credential = "RealSecret99"`,
    // `let password: String = "RealSecret99"`, `let token: Option<String> = Some("FakeTok9988")`),
    // where `named_secret()` intentionally preserved the type annotation after `:`.
    static TYPED_ASSIGN: OnceLock<Regex> = OnceLock::new();
    let typed_assign = TYPED_ASSIGN.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?P<key>[A-Za-z_][A-Za-z0-9_]{1,63})[ \t]*:[ \t]*[A-Za-z_&][A-Za-z0-9_<>:?\[\]|&', \t]{0,60}[ \t]*=[ \t]*(?:Some\([ \t]*)?)(?P<value>"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|`[^`\n]{4,}`)"#,
        )
        .expect("valid typed assign secret regex")
    });
    let step2 = typed_assign.replace_all(&step1, |found: &Captures<'_>| {
        let key = &found["key"];
        let bare_pin = is_bare_pin_key(key);
        let password = match classify_secret_key(key) {
            Some(pw) => pw,
            None if bare_pin => true,
            None => return found[0].to_owned(),
        };
        let raw_val = &found["value"];
        let value = raw_val.trim_matches(['"', '\'', '`']);
        if is_bare_pass_key(key) && is_non_secret_pass_value(value) {
            return found[0].to_owned();
        }
        if is_auth_value_key(key) && is_non_secret_auth_scheme(value) {
            return found[0].to_owned();
        }
        let numeric_pin = is_numeric_code_secret_key(key)
            && (4..=12).contains(&value.len())
            && value.bytes().all(|b| b.is_ascii_digit());
        if (bare_pin && (numeric_pin || is_credential(value, false)))
            || (!bare_pin && (is_credential(value, password) || numeric_pin))
        {
            redacted = true;
            format!("{}{REDACTED}", &found["prefix"])
        } else {
            found[0].to_owned()
        }
    });
    redacted.then(|| step2.into_owned())
}

/// Mask multi-word secret phrases (`frase secreta: ...`, `secret phrase: ...`, `seed phrase: ...`)
/// before single-token `redact_named_secrets` runs so all words of the phrase are redacted together.
fn redact_secret_phrases(input: &str) -> Option<String> {
    static SECRET_PHRASE_LINE: OnceLock<Regex> = OnceLock::new();
    let secret_phrase_line = SECRET_PHRASE_LINE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:frase[ \t]+(?:(?:de|do|da)[ \t]+)?(?:secreta|segredo|recupera[cç][aã]o|acesso|cofre)|(?:secret|seed|recovery|backup)[ \t_-]?phrase)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,3}?(?:[ \t]+(?:should[ \t]+be|must[ \t]+be|will[ \t]+be|deve[ \t]+ser|vai[ \t]+ser|agora[ \t]+é|is[ \t]+now|ficou|é|eh|is|es|era|was)[ \t]+|[ \t]*(?:->|→|=>|[:=])[ \t]*))(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[^\n.;}{)(\]\[|]{4,160})"#,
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
        if !was_quoted {
            let sep_is_type_like =
                prefix.trim_end().ends_with(':') || prefix.contains("->") || prefix.contains('→');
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
    static PHRASE_SEP: OnceLock<Regex> = OnceLock::new();
    let phrase_sep = PHRASE_SEP.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:(?P<pw>password|passphrase|senha|contrase[nñ]a|credencial|credential|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:wifi|cofre|banco|ssh|gpg|pgp)|(?:ssh|gpg|pgp)[ \t_-]?key)|(?P<pin>pin(?:[ \t]+(?:(?:de|do|da|dos|das|of|for)[ \t]+)?(?:cofre|acesso|banco|vault|safe|cart[aã]o|card|conta|app|seguran[cç]a|mestre|master|desbloqueio|unlock|sim|puk))?)|(?P<code>c[oó]digo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:acesso|secreto|seguran[cç]a|recupera[cç][aã]o|cofre)|(?:access|secret|security|recovery|backup)[ \t_-]?code)|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:api|secreta|privada|acesso|segredo|mestra|master)|(?:api|access|secret|private)[ \t_-]?key|token)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,5}?(?:[ \t]+(?:(?:(?:foi|fue)[ \t]+)?(?:trocad[ao]|alterad[ao]|mudad[ao]|atualizad[ao]|definid[ao]|redefinid[ao]|configurad[ao]|cambiad[ao])[ \t]+(?:para|por|pra|a)|(?:(?:was|got|has[ \t]+been)[ \t]+)?(?:changed|updated|reset|set|switched|rotated)[ \t]+to|(?:was[ \t]+)?replaced[ \t]+with|should[ \t]+be|must[ \t]+be|will[ \t]+be|needs[ \t]+to[ \t]+be|has[ \t]+to[ \t]+be|(?:is|was)[ \t]+set[ \t]+to|deve[ \t]+ser|vai[ \t]+ser|precisa[ \t]+ser|tem[ \t]+que[ \t]+ser|passa[ \t]+a[ \t]+ser|passou[ \t]+a[ \t]+ser|debe[ \t]+ser|va[ \t]+a[ \t]+ser|agora[ \t]+é|is[ \t]+now|ficou|virou|ser[aá]|became|é|eh|is|es|era|was)[ \t]+|[ \t]*(?:->|→|=>|[:=])[ \t]*))(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|ssh-(?:ed25519|rsa|dss)[ \t]+[A-Za-z0-9+/=]{16,}|[0-9]{4,12}\b|[*]{0,2}[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid told secret regex")
    });
    static CHANGE_VERB_PW: OnceLock<Regex> = OnceLock::new();
    let change_verb_pw = CHANGE_VERB_PW.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:troquei|mudei|alterei|atualizei|defini|redefini|configurei|changed|updated|reset|set|switched|rotated|cambi[eé]|actualic[eé])[ \t]+(?:(?:a|o|the|my|minha|meu|nova|novo|new)[ \t]+){0,2}(?:(?P<pw>password|passphrase|senha|contrase[nñ]a|credencial|credential|pin|c[oó]digo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:acesso|secreto)|frase[ \t]+secreta)|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:api|secreta|privada|acesso|wifi|cofre|banco|ssh|gpg|pgp)|(?:api|access|secret|private|ssh)[ \t_-]?key|token)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,3}?[ \t]+(?:para|pra|por|to|as|with)[ \t]+)(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[*]{0,2}[^\s'"`,;}{)(\]\[|]{4,})"#,
        )
        .expect("valid change verb secret regex")
    });
    static VERB_PW: OnceLock<Regex> = OnceLock::new();
    let verb_pw = VERB_PW.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:use|usar|com|digite|informe|coloque|entre[ \t]+com|with|using|enter|type)[ \t]+(?:(?:a|o|the|my|minha|meu)[ \t]+)?(?:password|passphrase|senha|contrase[nñ]a)(?:[ \t]+(?:de|do|da|of|for)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20})?[ \t]+)(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid verb password regex")
    });
    static BARE_PSW: OnceLock<Regex> = OnceLock::new();
    let bare_psw = BARE_PSW.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:psw|pswd)[ \t]+)(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[^\s'"`,;}{)(\]\[|]{4,})"#,
        )
        .expect("valid bare psw regex")
    });
    static BARE_BACKTICK: OnceLock<Regex> = OnceLock::new();
    let bare_backtick = BARE_BACKTICK.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:password|passphrase|senha|contrase[nñ]a|credencial|credential|chave[ \t]+(?:(?:de|do|da)[ \t]+)?(?:api|secreta|privada|acesso|wifi|cofre|banco|segredo|ssh|gpg|pgp)|(?:api|access|secret|private|ssh)[ \t_-]?key|token|pin[ \t]+(?:(?:de|do|da)[ \t]+)?(?:cofre|acesso|banco|vault|safe)|c[oó]digo[ \t]+(?:(?:de|do|da)[ \t]+)?(?:acesso|secreto)|frase[ \t]+secreta)(?:[ \t]+(?:de|do|da|dos|das|of|for)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,2}[ \t]+)(?P<raw>`[^`\n]{4,}`)"#,
        )
        .expect("valid bare backtick secret regex")
    });

    let mut redacted = false;
    let step1 = phrase_sep.replace_all(input, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let prefix = &found["prefix"];
        let raw = &found["raw"];
        let was_backticked = raw.starts_with('`') && raw.ends_with('`');
        let was_quoted = raw.starts_with(['"', '\'', '`']) && raw.ends_with(['"', '\'', '`']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
        let is_pin = found.name("pin").is_some();
        let is_code = found.name("code").is_some();
        let is_pw = found.name("pw").is_some() || is_code;
        let prefix_trimmed = prefix.trim_end();
        let sep_is_type_like = prefix_trimmed.ends_with(':')
            || prefix_trimmed.ends_with("->")
            || prefix_trimmed.ends_with('→');
        let trailing = &input[whole.end..];

        // Never mask code type annotations (`token: CancellationToken`, `password: PasswordField`,
        // `credential: Credential = load()`) or code calls/paths (`CancellationToken::new()`).
        if !was_quoted {
            if sep_is_type_like && is_type_annotation_in_context(prefix, value, trailing) {
                return found[0].to_owned();
            }
            if looks_like_code_call_or_path(value, trailing, is_pw) {
                return found[0].to_owned();
            }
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
        let is_arrow = prefix_trimmed.ends_with("->") || prefix_trimmed.ends_with('→');
        let is_change_phrase = is_arrow
            || prefix_lower.contains("ficou")
            || prefix_lower.contains("virou")
            || prefix_lower.contains("became")
            || prefix_lower.contains("changed")
            || prefix_lower.contains("updated")
            || prefix_lower.contains("reset")
            || prefix_lower.contains("replaced")
            || prefix_lower.contains("trocad")
            || prefix_lower.contains("alterad")
            || prefix_lower.contains("mudad")
            || prefix_lower.contains("atualizad")
            || prefix_lower.contains("definid")
            || prefix_lower.contains("cambiad");
        let ok = !is_reference(value)
            && !is_non_secret_word(value)
            && (ssh_key_material
                || (is_numeric_4_12 && (is_pin || is_code))
                || has_digit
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

    let step2 = change_verb_pw.replace_all(&step1, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let raw = &found["raw"];
        let was_backticked = raw.starts_with('`') && raw.ends_with('`');
        let was_quoted = raw.starts_with(['`', '"', '\'']) && raw.ends_with(['`', '"', '\'']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
        let is_pw = found.name("pw").is_some();
        if !was_quoted && looks_like_code_call_or_path(value, &step1[whole.end..], is_pw) {
            return found[0].to_owned();
        }
        let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
        let has_mixed_or_sym = (value.contains(char::is_uppercase)
            && value.contains(char::is_lowercase))
            || value.contains(|c: char| {
                matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
            });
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
    });

    let step3 = verb_pw.replace_all(&step2, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let raw = &found["raw"];
        let was_quoted = raw.starts_with(['`', '"', '\'']) && raw.ends_with(['`', '"', '\'']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
        if !was_quoted && looks_like_code_call_or_path(value, &step2[whole.end..], true) {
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
    });

    let step3b = bare_psw.replace_all(&step3, |found: &Captures<'_>| {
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
    });

    let step4 = bare_backtick.replace_all(&step3b, |found: &Captures<'_>| {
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
    });

    redacted.then(|| step4.into_owned())
}

/// Mask credentials passed via common CLI flags (`mysql -p...`, `sshpass -p ...`,
/// `docker login -u ... -p ...`, `curl -u user:pass`, `http --auth user:pass`,
/// `redis-cli -a ...`, `openssl enc -k ...`, `setx DB_PWD ...`, `--api-key ...`)
/// and XML/HTML tags or attributes (`<password>...</password>`, `<add key="DbPassword" value="..."/>`).
fn redact_cli_and_markup(input: &str) -> Option<String> {
    static MYSQL_P: OnceLock<Regex> = OnceLock::new();
    let mysql_p = MYSQL_P.get_or_init(|| {
        // In mysql/mariadb/mysqldump, `-pSECRET` has NO space between `-p` and the password.
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:mysql|mariadb|mysqldump)\b[^\n|;&]{0,120}\s-p)(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid mysql -p regex")
    });
    static SSHPASS_P: OnceLock<Regex> = OnceLock::new();
    let sshpass_p = SSHPASS_P.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:sshpass|mongo|mongosh)\b[^\n|;&]{0,80}\s-p(?:=|\s*))(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid sshpass/mongo -p regex")
    });
    static DOCKER_LOGIN_P: OnceLock<Regex> = OnceLock::new();
    let docker_login_p = DOCKER_LOGIN_P.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:docker|podman|nerdctl|skopeo|crane|helm)\b[^\n|;&]{0,120}\blogin\b[^\n|;&]{0,120}\s(?:-p|--password)(?:=|\s+))(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid docker login -p regex")
    });
    static CURL_U: OnceLock<Regex> = OnceLock::new();
    let curl_u = CURL_U.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bcurl\b[^\n|;&]{0,160}\s(?:-u|--user)(?:=|\s+)['"]?[^:\s'"`]+:)(?P<val>[^\s'"`;|&]{3,})"#,
        )
        .expect("valid curl -u regex")
    });
    static HTTP_AUTH: OnceLock<Regex> = OnceLock::new();
    let http_auth = HTTP_AUTH.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:https?|xh|curlie)\b[^\n|;&]{0,160}\s(?:-a|--auth)(?:=|\s+)['"]?[^:\s'"`]+:)(?P<val>[^\s'"`;|&]{3,})"#,
        )
        .expect("valid http --auth regex")
    });
    static REDIS_A: OnceLock<Regex> = OnceLock::new();
    let redis_a = REDIS_A.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bredis-cli\b[^\n|;&]{0,120}\s(?:-a|--pass)(?:=|\s+))(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid redis-cli -a regex")
    });
    static OPENSSL_K: OnceLock<Regex> = OnceLock::new();
    let openssl_k = OPENSSL_K.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bopenssl\b[^\n|;&]{0,160}\s(?:-k(?:=|\s+)|-(?:pass|passin|passout)(?:=|\s+)pass:))(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid openssl -k regex")
    });
    static CLI_LONG_FLAG: OnceLock<Regex> = OnceLock::new();
    let cli_long_flag = CLI_LONG_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>--(?:master-key|api-key|access-token|auth-token|token|password|passwd|secret)(?:=|\s+))(?P<val>'[^'\n]{4,}'|"[^"\n]{4,}"|[^\s'",;]{6,})"#,
        )
        .expect("valid cli flag regex")
    });
    static SETX_SECRET: OnceLock<Regex> = OnceLock::new();
    let setx_secret = SETX_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bsetx(?:\.exe)?\s+(?:/[Mm]\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]{1,63})\s+)(?P<val>"[^"\n]{3,}"|'[^'\n]{3,}'|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid setx secret regex")
    });
    static CLI_CONFIG_SET: OnceLock<Regex> = OnceLock::new();
    let cli_config_set = CLI_CONFIG_SET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>(?:\baws\s+configure\s+(?:--profile(?:=|\s+)\S+\s+)?set|\b(?:npm|yarn|pnpm|poetry|pip|uv|composer|az|gcloud)\s+config\s+set)\s+(?P<key>[A-Za-z_][A-Za-z0-9_.-]{1,63})\s+)(?P<val>"[^"\n]{3,}"|'[^'\n]{3,}'|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid cli config set secret regex")
    });
    static PIPE_STDIN_SECRET: OnceLock<Regex> = OnceLock::new();
    let pipe_stdin_secret = PIPE_STDIN_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:echo(?:\s+-[neE]+)*|printf\s+(?:'[^'\n]*'|"[^"\n]*"))\s+)(?P<val>"[^"\n]{3,}"|'[^'\n]{3,}'|[^\s'"`;|&]{3,})(?P<suffix>\s*\|\s*(?:(?:docker|podman|nerdctl|skopeo|crane|helm)\b[^\n|;&]{0,160}--password-stdin|sudo\b[^\n|;&]{0,80}\s-S\b|gh\s+auth\s+login\b[^\n|;&]{0,120}--with-token|(?:openssl|gpg|chpasswd|passwd)\b[^\n|;&]{0,120}))"#,
        )
        .expect("valid pipe stdin secret regex")
    });
    static HERESTRING_SECRET: OnceLock<Regex> = OnceLock::new();
    let herestring_secret = HERESTRING_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:sudo\b[^\n|;&]{0,120}\s-S\b[^\n<|;&]{0,120}|(?:docker|podman|nerdctl|skopeo|crane|helm)\b[^\n<|;&]{0,160}--password-stdin[^\n<|;&]{0,80}|gh\s+auth\s+login\b[^\n<|;&]{0,120}--with-token[^\n<|;&]{0,80})<<<\s*)(?P<val>"[^"\n]{3,}"|'[^'\n]{3,}'|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid herestring secret regex")
    });
    static XML_SECRET: OnceLock<Regex> = OnceLock::new();
    let xml_secret = XML_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<open><(?P<tag>password|passwd|passphrase|senha|secret|api[_-]?key|apikey|access[_-]?token|accesstoken|auth[_-]?token|authtoken|client[_-]?secret|clientsecret|private[_-]?key|privatekey|token)(?:\s+[^>]*)?>)(?P<val>[^<\n]{3,200})(?P<close></[A-Za-z_-]+>)"#,
        )
        .expect("valid xml secret tag regex")
    });
    static XML_NESTED_VALUE: OnceLock<Regex> = OnceLock::new();
    let xml_nested_value = XML_NESTED_VALUE.get_or_init(|| {
        Regex::new(
            r#"(?is)(?P<prefix><[A-Za-z_][A-Za-z0-9_:-]*\b[^>]*\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'][^>]*>(?:\s+(?:\d+:\s*)?)?<value(?:\s+[^>]*)?>)(?P<val>[^<\n]{3,200})(?P<close></value>)"#,
        )
        .expect("valid xml nested value secret regex")
    });
    static XML_KV_FWD: OnceLock<Regex> = OnceLock::new();
    let xml_kv_fwd = XML_KV_FWD.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'][^>\n]{0,80}\bvalue\s*=\s*["'])(?P<val>[^"'\n]{3,200})(?P<quote>["'])"#,
        )
        .expect("valid xml kv forward regex")
    });
    static XML_KV_REV: OnceLock<Regex> = OnceLock::new();
    let xml_kv_rev = XML_KV_REV.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bvalue\s*=\s*["'])(?P<val>[^"'\n]{3,200})(?P<mid>["'][^>\n]{0,80}\b(?:key|name)\s*=\s*["'](?P<key>[^"'\n]{2,80})["'])"#,
        )
        .expect("valid xml kv reverse regex")
    });

    let mut redacted = false;
    let mut cur = input.to_owned();

    for re in [
        mysql_p,
        sshpass_p,
        docker_login_p,
        curl_u,
        http_auth,
        redis_a,
        openssl_k,
        cli_long_flag,
        herestring_secret,
    ] {
        let next = re.replace_all(&cur, |found: &Captures<'_>| {
            let val = found["val"].trim_matches(['\'', '"']);
            if !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let std::borrow::Cow::Owned(s) = next {
            cur = s;
        }
    }

    let pipe_next = pipe_stdin_secret.replace_all(&cur, |found: &Captures<'_>| {
        let val = found["val"].trim_matches(['\'', '"']);
        if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
            redacted = true;
            format!("{}{REDACTED}{}", &found["prefix"], &found["suffix"])
        } else {
            found[0].to_owned()
        }
    });
    if let std::borrow::Cow::Owned(s) = pipe_next {
        cur = s;
    }

    for re in [setx_secret, cli_config_set] {
        let next = re.replace_all(&cur, |found: &Captures<'_>| {
            if classify_secret_key(&found["key"]).is_none() {
                return found[0].to_owned();
            }
            let val = found["val"].trim_matches(['\'', '"']);
            if !val.is_empty() && !is_reference(val) && !is_non_secret_word(val) {
                redacted = true;
                format!("{}{REDACTED}", &found["prefix"])
            } else {
                found[0].to_owned()
            }
        });
        if let std::borrow::Cow::Owned(s) = next {
            cur = s;
        }
    }

    let xml_next = xml_secret.replace_all(&cur, |found: &Captures<'_>| {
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
    if let std::borrow::Cow::Owned(s) = xml_next {
        cur = s;
    }

    let xml_nested_next = xml_nested_value.replace_all(&cur, |found: &Captures<'_>| {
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
    if let std::borrow::Cow::Owned(s) = xml_nested_next {
        cur = s;
    }

    let xml_fwd_next = xml_kv_fwd.replace_all(&cur, |found: &Captures<'_>| {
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
    if let std::borrow::Cow::Owned(s) = xml_fwd_next {
        cur = s;
    }

    let xml_rev_next = xml_kv_rev.replace_all(&cur, |found: &Captures<'_>| {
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
    if let std::borrow::Cow::Owned(s) = xml_rev_next {
        cur = s;
    }

    redacted.then_some(cur)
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

/// Mask all detected secrets in `input`. Returns `(sanitized_text, did_redact)`.
pub fn redact_secrets(input: &str) -> (String, bool) {
    // Tables and structured names come first: raw patterns below match fixed-prefix keys/URLs.
    let mut redacted = false;
    let mut current = input.to_owned();
    for mask in [
        redact_tables,
        redact_cli_and_markup,
        redact_secret_phrases,
        redact_named_secrets,
        redact_told_passwords,
    ] {
        if let Some(clean) = mask(&current) {
            current = clean;
            redacted = true;
        }
    }
    for re in secret_patterns() {
        if re.is_match(&current) {
            current = re.replace_all(&current, REDACTED).into_owned();
            redacted = true;
        }
    }
    (current, redacted)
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
            ("pass: correcthorse", "correcthorse"),
            ("psw ShortPsw88", "ShortPsw88"),
            ("psw \"quoted psw secret\"", "quoted psw secret"),
            ("senha do banco -> ArrowDbPass77", "ArrowDbPass77"),
            ("senha do banco -> abacaxiverde", "abacaxiverde"),
            ("new password -> ArrowNewPass66", "ArrowNewPass66"),
            ("new password -> correcthorse", "correcthorse"),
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
                "| servico | chave |\n|---|---|\n| prod | segredotabela |\n",
                "segredotabela",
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
}
