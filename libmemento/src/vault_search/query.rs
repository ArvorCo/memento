use std::collections::BTreeSet;

use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

const STOPWORDS: &[&str] = &[
    // English
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "should", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your", // Portuguese
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e", "ela", "ele",
    "eles", "em", "entre", "era", "essa", "esse", "esta", "este", "eu", "foi", "foram", "funciona",
    "isso", "isto", "mais", "mas", "me", "meu", "minha", "na", "nas", "no", "nos", "nossa",
    "nosso", "o", "os", "ou", "para", "pela", "pelo", "por", "pra", "qual", "quais", "quando",
    "quanto", "que", "quem", "sao", "se", "sem", "ser", "seu", "sua", "sobre", "tambem", "tem",
    "um", "uma", "umas", "uns", "voce",
];

#[derive(Clone, Debug)]
pub(super) struct TermItem {
    pub(super) raw: String,
    pub(super) folded: String,
    pub(super) phrase: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Terms(pub(super) Vec<TermItem>);

#[derive(Debug, Clone)]
pub(super) struct QuestionPlan {
    pub(super) content_terms: Vec<String>,
    pub(super) phrases: Vec<Vec<String>>,
    pub(super) term_groups: Vec<Vec<String>>,
}

pub(super) fn fold_lowercase(text: &str) -> String {
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

pub(super) fn is_stopword(word: &str) -> bool {
    let folded = fold_lowercase(word);
    STOPWORDS.contains(&folded.as_str())
}

/// Conservative PT/EN inflectional variants for high-recall question matching.
pub(super) fn inflectional_variants(word: &str) -> Vec<String> {
    let folded = fold_lowercase(word);
    let mut variants = BTreeSet::new();
    variants.insert(folded.clone());
    let chars = folded.chars().count();
    if chars < 4 || folded.chars().all(char::is_numeric) {
        return variants.into_iter().collect();
    }
    if let Some(stem) = folded.strip_suffix("coes") {
        if stem.len() >= 2 {
            variants.insert(format!("{stem}cao"));
        }
    } else if let Some(stem) = folded.strip_suffix("cao") {
        if stem.len() >= 2 {
            variants.insert(format!("{stem}coes"));
        }
    } else if let Some(stem) = folded.strip_suffix("oes") {
        if stem.len() >= 3 {
            variants.insert(format!("{stem}ao"));
        }
    } else if let Some(stem) = folded.strip_suffix("ao") {
        if stem.len() >= 3 {
            variants.insert(format!("{stem}oes"));
        }
    }
    if let Some(stem) = folded.strip_suffix("ies") {
        if stem.len() >= 3 {
            variants.insert(format!("{stem}y"));
        }
    } else if let Some(stem) = folded.strip_suffix('y') {
        if stem.len() >= 3 && !matches!(stem.chars().last(), Some('a' | 'e' | 'i' | 'o' | 'u')) {
            variants.insert(format!("{stem}ies"));
        }
    }
    if let Some(stem) = folded.strip_suffix('s') {
        if stem.len() >= 3 && !stem.ends_with('s') {
            variants.insert(stem.to_owned());
        }
    } else if !folded.ends_with('s') && chars >= 4 {
        variants.insert(format!("{folded}s"));
    }
    variants.into_iter().collect()
}

pub(super) fn question_plan(question: &str) -> QuestionPlan {
    let parsed = Terms::parse(question);
    let mut seen = BTreeSet::new();
    let mut content_terms = Vec::new();
    let mut phrases = Vec::new();
    let mut term_groups = Vec::new();

    for item in parsed.0 {
        if item.folded.is_empty() {
            continue;
        }
        if item.phrase {
            let words: Vec<String> = item.folded.split_whitespace().map(str::to_owned).collect();
            if !words.is_empty() && seen.insert(item.folded.clone()) {
                content_terms.push(item.folded.clone());
                phrases.push(words);
            }
            continue;
        }
        if item.folded.chars().count() <= 1 || is_stopword(&item.folded) {
            continue;
        }
        if seen.insert(item.folded.clone()) {
            content_terms.push(item.folded.clone());
            term_groups.push(inflectional_variants(&item.folded));
        }
        if term_groups.len() >= 16 {
            break;
        }
    }

    if term_groups.is_empty() && phrases.is_empty() {
        for item in Terms::parse(question).0 {
            if item.folded.chars().count() > 1 && seen.insert(item.folded.clone()) {
                content_terms.push(item.folded.clone());
                term_groups.push(vec![item.folded]);
            }
            if term_groups.len() >= 12 {
                break;
            }
        }
    }

    QuestionPlan {
        content_terms,
        phrases,
        term_groups,
    }
}

/// First UTF-8 string strictly greater than all strings starting with `prefix`.
pub(super) fn next_prefix(prefix: &str) -> Option<String> {
    let mut next = prefix.to_owned();
    while let Some(last) = next.pop() {
        let code = u32::from(last) + 1;
        if let Some(successor) = char::from_u32(if code == 0xd800 { 0xe000 } else { code }) {
            next.push(successor);
            return Some(next);
        }
    }
    None
}

pub(super) fn edit_budget(term: &TermItem) -> u8 {
    if term.phrase || term.folded.chars().all(char::is_numeric) {
        return 0;
    }
    match term.folded.chars().count() {
        0..=4 => 0,
        5..=8 => 1,
        9..=64 => 2,
        _ => 0,
    }
}

impl Terms {
    pub fn parse(query: &str) -> Self {
        let mut terms = Vec::new();
        for (index, piece) in query.split('"').enumerate() {
            let words = piece
                .split(|ch: char| !ch.is_alphanumeric() && !is_combining_mark(ch))
                .filter(|word| !word.is_empty());
            let phrase = index % 2 == 1;
            let words = if phrase {
                let text = words.collect::<Vec<_>>().join(" ");
                if text.is_empty() {
                    continue;
                }
                vec![text]
            } else {
                words.map(str::to_owned).collect()
            };
            terms.extend(words.into_iter().map(|text| {
                let folded = fold_lowercase(&text);
                TermItem {
                    raw: text,
                    folded,
                    phrase,
                }
            }));
        }
        Self(terms)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns a stopword-stripped version for multi-word natural language queries
    /// while preserving every quoted phrase.
    pub fn without_stopwords(&self) -> Option<Self> {
        if self.0.len() < 3 {
            return None;
        }
        let kept: Vec<TermItem> = self
            .0
            .iter()
            .filter(|term| term.phrase || !is_stopword(&term.folded))
            .cloned()
            .collect();
        if kept.is_empty() || kept.len() == self.0.len() {
            None
        } else {
            Some(Self(kept))
        }
    }

    /// Preserve quoted requirements when dropping unquoted words from the right.
    pub fn relaxations(&self) -> impl Iterator<Item = Self> {
        std::iter::successors(Some(self.clone()), |current| {
            let index = current.0.iter().rposition(|term| !term.phrase)?;
            if current.0.len() == 1 {
                return None;
            }
            let mut next = current.clone();
            next.0.remove(index);
            Some(next)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn question_plan_strips_stopwords_and_builds_variants() {
        let plan = question_plan("como funciona o daemon do memento");
        assert_eq!(plan.content_terms, vec!["daemon", "memento"]);
        assert_eq!(plan.term_groups.len(), 2);
    }

    #[test]
    fn next_prefix_increments_last_codepoint() {
        assert_eq!(next_prefix("provisio").as_deref(), Some("provisip"));
    }
}
