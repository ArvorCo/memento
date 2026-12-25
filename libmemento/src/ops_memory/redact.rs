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
            // Bearer / Basic authorization headers
            r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{16,}",
            // URLs with embedded user:password@
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp|https?)://[^:\s/@]+:[^@\s]{3,}@",
            // Explicit secret/token/password assignments in shell or config
            r#"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|secret[_-]?key|client[_-]?secret|master[_-]?key|private[_-]?key|password|passwd|pwd|hf_token|openai_api_key|anthropic_api_key|memento_http_token)\s*(?:=|:)\s*['"]?[^\s'",;}{]{6,}['"]?"#,
            // CLI flags carrying master keys or tokens (--master-key=..., --api-key ...)
            r#"(?i)--(?:master-key|api-key|token|password|secret)(?:=|\s+)['"]?[^\s'",;]{6,}['"]?"#,
        ]
        .iter()
        .map(|pattern| Regex::new(pattern).expect("valid secret redaction regex"))
        .collect()
    })
}

/// Words that make a setting a secret, wherever they are in its name: `STRIPE_SECRET_KEY`,
/// `dbPassword`, `SUPABASE_SERVICE_ROLE_KEY`, `senha`.
const SECRET_WORDS: &str = r"(?:(?P<password>password|passwd|passphrase|pwd|senha|contrase[nñ]a)|secret|token|(?:api|access|secret|private|service|role|deploy|encryption|signing|master|admin|webhook|anon|account|shared|storage|license|auth)[ _-]?key|chave[ _-]?(?:api|secreta|privada|(?:de[ _-]?)?acesso))(?:[ _-]?(?:key|id|value|hash|base64|b64|production|prod|staging|dev|live|test|[0-9]{1,3}))?";

/// A secret name, what separates it from its value in code, settings, or Markdown, and the value.
fn named_secret() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(&format!(
            r#"(?i)(?P<name>{SECRET_WORDS}["'`*]{{0,3}}[ \t]{{0,20}}(?:=>|:=|=|:)[*]{{0,2}}[ \t]{{0,20}})(?P<value>"(?:[^"\\\n]|\\.){{6,}}"|'(?:[^'\\\n]|\\.){{6,}}'|[^\s'",;}}{{)(\]\[]{{6,}})"#
        ))
        .expect("valid named secret regex")
    })
}

/// The value of a table cell or JSON field, masked as a whole when its name says it is a secret.
/// Unlike in free text, a password may be short or have several words here.
pub(crate) fn redact_field<'a>(name: &str, value: &'a str) -> &'a str {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    let secret = PATTERN
        .get_or_init(|| {
            Regex::new(&format!("(?i){SECRET_WORDS}$")).expect("valid secret name regex")
        })
        .captures(name.trim());
    let Some(secret) = secret else {
        return value;
    };
    let hidden = if secret.name("password").is_some() {
        !value.is_empty() && !is_reference(value)
    } else {
        is_credential(value, false)
    };
    if hidden {
        REDACTED
    } else {
        value
    }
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
        "process.env",
        "import.meta",
        "os.environ",
        "os.getenv",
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
        "varchar",
        "nullable",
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
        || TYPES.contains(&lower.trim_end_matches(['?', '!']))
}

fn has_letters_and_digits(value: &str) -> bool {
    value.contains(char::is_alphabetic) && value.contains(|ch: char| ch.is_ascii_digit())
}

/// Tell a credential in free text from the words that may follow the same name.
fn is_credential(value: &str, password: bool) -> bool {
    let words = value.contains(char::is_whitespace);
    if is_reference(value) {
        false
    } else if password {
        // A sentence under a password field is a label, unless it has digits too.
        !words || has_letters_and_digits(value)
    } else {
        value.len() >= 8 && !words && has_letters_and_digits(value)
    }
}

fn redact_named_secrets(input: &str) -> Option<String> {
    let mut redacted = false;
    let clean = named_secret().replace_all(input, |found: &Captures<'_>| {
        let whole = found.get(0).map_or(0..0, |all| all.range());
        let value = found["value"].trim_matches(['"', '\'', '`', '*']);
        let password = found.name("password").is_some();
        // `authToken = readToken(request)` names a function, but a password may have a parenthesis.
        let called = input[whole.end..].starts_with(['(', '['])
            && !(password && has_letters_and_digits(value));
        if !called && is_credential(value, password) {
            redacted = true;
            format!("{}{REDACTED}", &found["name"])
        } else {
            input[whole].to_owned()
        }
    });
    redacted.then(|| clean.into_owned())
}

/// A password told in a sentence or with words between its name and value: "a senha do wifi é X".
fn redact_told_passwords(input: &str) -> Option<String> {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    let pattern = PATTERN.get_or_init(|| {
        Regex::new(
            r#"(?i)(?P<name>\b(?:password|passphrase|senha|contrase[nñ]a)(?:[ \t]+[\w-]{1,20}){0,4}?(?:[ \t]+(?:é|eh|is|es|era|was)[ \t]+|[ \t]*[:=][ \t]*)["'`*]{0,3})(?P<value>[^\s'"`,;}{)(\]\[|]{6,})"#,
        )
        .expect("valid told password regex")
    });
    let mut redacted = false;
    let clean = pattern.replace_all(input, |found: &Captures<'_>| {
        let value = &found["value"];
        if value.contains(|ch: char| ch.is_ascii_digit()) && !is_reference(value) {
            redacted = true;
            format!("{}{REDACTED}", &found["name"])
        } else {
            found[0].to_owned()
        }
    });
    redacted.then(|| clean.into_owned())
}

/// Mask Markdown tables, where the name is at the top of the column or in the cell before.
fn redact_tables(input: &str) -> Option<String> {
    fn split(line: &str) -> (&str, Vec<&str>, &str) {
        let body = line.trim_end();
        let row = body.trim_start();
        let start = body.len() - row.strip_prefix('|').unwrap_or(row).len();
        (
            &line[..start],
            body[start..].split('|').collect(),
            &line[body.len()..],
        )
    }
    fn bare(cell: &str) -> &str {
        cell.trim().trim_matches(['`', '*', '"', '\''])
    }
    if !input.contains('|') {
        return None;
    }
    let mut redacted = false;
    let mut clean = String::with_capacity(input.len());
    let mut header: Vec<&str> = Vec::new();
    let mut above = "";
    for line in input.split_inclusive('\n') {
        let rule = line.contains('-')
            && line
                .chars()
                .all(|ch| matches!(ch, '|' | '-' | ':') || ch.is_whitespace());
        if !line.contains('|') {
            header.clear();
        } else if rule {
            header = split(above).1.into_iter().map(bare).collect();
        }
        if rule || (header.is_empty() && !line.trim_start().starts_with('|')) {
            clean.push_str(line);
        } else {
            let (start, cells, end) = split(line);
            clean.push_str(start);
            for (at, cell) in cells.iter().enumerate() {
                if at > 0 {
                    clean.push('|');
                }
                let value = bare(cell);
                let by_column = header
                    .get(at)
                    .is_some_and(|name| redact_field(name, value) != value);
                // Beside a name there may be its description, so only an evident value counts.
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
            clean.push_str(end);
        }
        above = line;
    }
    redacted.then_some(clean)
}

/// Mask all detected secrets in `input`. Returns `(sanitized_text, did_redact)`.
pub fn redact_secrets(input: &str) -> (String, bool) {
    // Names come first: the patterns below stop at the first space of a quoted value.
    let mut redacted = false;
    let mut current = input.to_owned();
    for mask in [redact_tables, redact_named_secrets, redact_told_passwords] {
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
}
