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
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp|https?)://[^:\s/@]+:[^@\s]{3,}@",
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
            "password" | "passwd" | "passphrase" | "pwd" | "senha" | "contrasena"
        )
    }) || (words.iter().any(|w| w == "pass")
        && words.iter().any(|w| PASS_CONTEXT.contains(&w.as_str())));
    if has_pw {
        return Some(true);
    }

    let has_secret_or_token = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "secret" | "token" | "apikey" | "apitoken" | "accesskey" | "privatekey" | "secretkey"
        )
    });
    if has_secret_or_token {
        return Some(false);
    }

    let has_key = words.iter().any(|w| w == "key")
        && words.iter().any(|w| KEY_MODIFIERS.contains(&w.as_str()));
    if has_key {
        return Some(false);
    }

    let has_chave = words.iter().any(|w| w == "chave")
        && words.iter().any(|w| CHAVE_MODIFIERS.contains(&w.as_str()));
    if has_chave {
        return Some(false);
    }

    None
}

/// A setting/variable name, its separator (`=`, `:`, `:=`, `=>`), and its value.
fn named_secret() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<key>[A-Za-zÀ-ÿ_][A-Za-zÀ-ÿ0-9_.-]{1,63}(?:[ \t]+(?:key|api|secreta|privada|acesso|de[ \t]+acesso|de[ \t]+api))?)(?P<sep>["'`*]{0,3}[ \t]{0,20}(?:=>|:=|=|:)[*]{0,2}[ \t]{0,20})(?P<value>"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|`[^`\n]{4,}`|[^\s'",;}{)(\]\[`]{4,})"#,
        )
        .expect("valid named secret regex")
    })
}

/// The value of a table cell or JSON field, masked as a whole when its name says it is a secret.
/// Unlike in free text, a password may be short or have several words here.
pub(crate) fn redact_field<'a>(name: &str, value: &'a str) -> &'a str {
    let Some(is_password) = classify_secret_key(name.trim()) else {
        return value;
    };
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
    ];
    if TYPE_PREFIXES.iter().any(|p| lower.starts_with(p)) || EXACT_TYPES.contains(&lower.as_str()) {
        return true;
    }
    // PascalCase single identifier type name with zero digits (e.g. `SecretString`, `PasswordHash`)
    let first_upper = trimmed.chars().next().is_some_and(char::is_uppercase);
    let simple_type_chars = trimmed
        .chars()
        .all(|c| c.is_ascii_alphabetic() || matches!(c, ':' | '<' | '>' | '?' | '!' | '[' | ']'));
    first_upper
        && simple_type_chars
        && (trimmed.contains('<')
            || trimmed.contains("::")
            || lower.ends_with("string")
            || lower.ends_with("str")
            || lower.ends_with("bytes")
            || lower.ends_with("option")
            || lower.ends_with("result")
            || lower.ends_with("error")
            || lower.ends_with("type")
            || lower.ends_with("config")
            || lower.ends_with("ref")
            || lower.ends_with("box")
            || lower.ends_with("hash")
            || lower.ends_with("key")
            || lower.ends_with("token")
            || lower.ends_with("secret"))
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
    let mut redacted = false;
    let clean = named_secret().replace_all(input, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let Some(password) = classify_secret_key(&found["key"]) else {
            return input[whole].to_owned();
        };
        let raw_val = &found["value"];
        let was_quoted =
            raw_val.starts_with(['"', '\'', '`']) && raw_val.ends_with(['"', '\'', '`']);
        let value = raw_val.trim_matches(['"', '\'', '`', '*']);
        let sep_is_colon = found["sep"].contains(':') && !found["sep"].contains('=');

        // Skip type annotations (`let password: String`, `pub api_key: Option<String>`).
        if !was_quoted && sep_is_colon && is_type_annotation(value) {
            return input[whole].to_owned();
        }
        // `authToken = readToken(request)` or `password = getpass()` names a call, not a literal.
        let called = !was_quoted
            && input[whole.end..].starts_with(['(', '['])
            && !(password && has_letters_and_digits(value));
        let backtick_pw = password
            && raw_val.starts_with('`')
            && !is_reference(value)
            && !is_non_secret_word(value);
        if !called && (is_credential(value, password) || backtick_pw) {
            redacted = true;
            format!("{}{}{REDACTED}", &found["key"], &found["sep"])
        } else {
            input[whole].to_owned()
        }
    });
    redacted.then(|| clean.into_owned())
}

/// A password, API key, or token told in a natural sentence or with complements between
/// its name and value:
/// - "a senha do wifi é X", "minha chave de api: X", "minha api key é X"
/// - "token de acesso: X", "o token do bot é X", "use a senha X para entrar"
/// - backtick-quoted values: ``a senha é `Segredo99!` ``, ``use a senha `Abc12345` ``
fn redact_told_passwords(input: &str) -> Option<String> {
    static PHRASE_SEP: OnceLock<Regex> = OnceLock::new();
    let phrase_sep = PHRASE_SEP.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:(?P<pw>password|passphrase|senha|contrase[nñ]a)|chave[ \t]+(?:de[ \t]+)?(?:api|secreta|privada|acesso)|(?:api|access|secret|private)[ \t_-]?key|token)(?:[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20}){0,5}?(?:[ \t]+(?:é|eh|is|es|era|was)[ \t]+|[ \t]*[:=][ \t]*))(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[*]{0,2}[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid told secret regex")
    });
    static VERB_PW: OnceLock<Regex> = OnceLock::new();
    let verb_pw = VERB_PW.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\b(?:use|usar|com|digite|informe|coloque|entre[ \t]+com|with|using|enter|type)[ \t]+(?:(?:a|o|the|my|minha|meu)[ \t]+)?(?:password|passphrase|senha|contrase[nñ]a)(?:[ \t]+(?:de|do|da|of|for)[ \t]+[A-Za-zÀ-ÿ0-9_-]{1,20})?[ \t]+)(?P<raw>`[^`\n]{4,}`|"(?:[^"\\\n]|\\.){4,}"|'(?:[^'\\\n]|\\.){4,}'|[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid verb password regex")
    });

    let mut redacted = false;
    let step1 = phrase_sep.replace_all(input, |found: &Captures<'_>| {
        let raw = &found["raw"];
        let was_backticked = raw.starts_with('`') && raw.ends_with('`');
        let was_quoted = raw.starts_with(['"', '\'', '`']) && raw.ends_with(['"', '\'', '`']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
        let is_pw = found.name("pw").is_some();
        let has_digit = value.contains(|ch: char| ch.is_ascii_digit());
        let has_mixed_or_sym = (value.contains(char::is_uppercase)
            && value.contains(char::is_lowercase))
            || value.contains(|c: char| {
                matches!(c, '_' | '-' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*')
            });
        let ok = !is_reference(value)
            && !is_non_secret_word(value)
            && (has_digit
                || (is_pw && (was_quoted || (value.len() >= 6 && has_mixed_or_sym)))
                || (was_backticked && value.len() >= 8)
                || (value.len() >= 10 && has_mixed_or_sym));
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

    let step2 = verb_pw.replace_all(&step1, |found: &Captures<'_>| {
        let raw = &found["raw"];
        let was_quoted = raw.starts_with(['`', '"', '\'']) && raw.ends_with(['`', '"', '\'']);
        let value = raw
            .trim_matches(['"', '\'', '`', '*'])
            .trim_end_matches(['.', ',', ';']);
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

    redacted.then(|| step2.into_owned())
}

/// Mask credentials passed via common CLI flags (`mysql -p...`, `sshpass -p ...`,
/// `curl -u user:pass`, `redis-cli -a ...`, `--api-key ...`) and XML/HTML tags
/// (`<password>...</password>`, `<api_key>...</api_key>`).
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
    static CURL_U: OnceLock<Regex> = OnceLock::new();
    let curl_u = CURL_U.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bcurl\b[^\n|;&]{0,160}\s(?:-u|--user)(?:=|\s+)['"]?[^:\s'"`]+:)(?P<val>[^\s'"`;|&]{3,})"#,
        )
        .expect("valid curl -u regex")
    });
    static REDIS_A: OnceLock<Regex> = OnceLock::new();
    let redis_a = REDIS_A.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>\bredis-cli\b[^\n|;&]{0,120}\s(?:-a|--pass)(?:=|\s+))(?P<val>'[^'\n]{3,}'|"[^"\n]{3,}"|[^\s'"`;|&]{3,})"#,
        )
        .expect("valid redis-cli -a regex")
    });
    static CLI_LONG_FLAG: OnceLock<Regex> = OnceLock::new();
    let cli_long_flag = CLI_LONG_FLAG.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<prefix>--(?:master-key|api-key|access-token|auth-token|token|password|passwd|secret)(?:=|\s+))(?P<val>'[^'\n]{4,}'|"[^"\n]{4,}"|[^\s'",;]{6,})"#,
        )
        .expect("valid cli flag regex")
    });
    static XML_SECRET: OnceLock<Regex> = OnceLock::new();
    let xml_secret = XML_SECRET.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<open><(?P<tag>password|passwd|passphrase|senha|secret|api[_-]?key|apikey|access[_-]?token|accesstoken|auth[_-]?token|authtoken|client[_-]?secret|clientsecret|private[_-]?key|privatekey|token)(?:\s+[^>]*)?>)(?P<val>[^<\n]{3,200})(?P<close></[A-Za-z_-]+>)"#,
        )
        .expect("valid xml secret tag regex")
    });

    let mut redacted = false;
    let mut cur = input.to_owned();

    for re in [mysql_p, sshpass_p, curl_u, redis_a, cli_long_flag] {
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
                        .is_some_and(|name| redact_field(name, value) != value);
                    let by_row = at > 0
                        && value.len() >= 6
                        && is_credential(value, false)
                        && redact_field(bare(cells[at - 1]), value) != value;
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
            for (at, cell) in cells.iter().enumerate() {
                if at > 0 {
                    clean.push('|');
                }
                let value = bare(cell);
                let by_column = header
                    .get(at)
                    .is_some_and(|name| redact_field(name, value) != value);
                let by_row = at > 0
                    && value.len() >= 6
                    && is_credential(value, false)
                    && redact_field(bare(cells[at - 1]), value) != value;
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
}
