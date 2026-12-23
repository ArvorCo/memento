//! Automatic secret redaction applied before any operational memory, command,
//! error trace, or cached tool output is stored or indexed.

use regex::Regex;
use std::sync::OnceLock;

const REDACTED: &str = "[REDACTED_SECRET]";

fn secret_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        [
            // PEM private key blocks
            r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            // Known API key prefixes (OpenAI, Anthropic, HuggingFace, GitHub, AWS, Google, Slack)
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{25,}|xox[baprs]-[0-9A-Za-z-]{16,})\b",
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

/// Mask all detected secrets in `input`. Returns `(sanitized_text, did_redact)`.
pub fn redact_secrets(input: &str) -> (String, bool) {
    let mut current = input.to_owned();
    let mut redacted = false;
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
}
