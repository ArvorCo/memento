use crate::morphology::english_semantic_forms;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryMode {
    DocumentLookup,
    EpisodicRecall,
    ConceptSearch,
}

pub fn tokenize_text(text: &str) -> Vec<String> {
    text.split_whitespace()
        .flat_map(|segment| segment.split(|c: char| !c.is_alphanumeric()))
        .filter(|token| !token.is_empty())
        .map(|token| token.to_lowercase())
        .collect()
}

pub fn ascii_fold(text: &str) -> String {
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .collect::<String>()
        .to_lowercase()
}

pub fn tokenize_folded_text(text: &str) -> Vec<String> {
    tokenize_text(&ascii_fold(text))
}

pub fn is_low_signal_query_term(term: &str) -> bool {
    matches!(
        term,
        "what"
            | "my"
            | "me"
            | "you"
            | "your"
            | "yours"
            | "he"
            | "she"
            | "they"
            | "them"
            | "their"
            | "it"
            | "be"
            | "been"
            | "being"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "just"
            | "some"
            | "any"
            | "something"
            | "anything"
            | "think"
            | "thinking"
            | "thought"
            | "looking"
            | "trying"
            | "want"
            | "need"
            | "please"
            | "suggest"
            | "suggestion"
            | "suggestions"
            | "recommend"
            | "recommendation"
            | "recommendations"
            | "advice"
            | "tip"
            | "tips"
            | "idea"
            | "ideas"
            | "lately"
            | "recently"
            | "ve"
            | "re"
            | "to"
            | "of"
            | "in"
            | "at"
            | "by"
            | "or"
            | "but"
            | "not"
            | "so"
            | "if"
            | "than"
            | "then"
            | "up"
            | "which"
            | "who"
            | "when"
            | "where"
            | "how"
            | "why"
            | "many"
            | "on"
            | "during"
            | "after"
            | "according"
            | "did"
            | "does"
            | "was"
            | "were"
            | "are"
            | "is"
            | "we"
            | "record"
            | "about"
            | "say"
            | "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "have"
            | "has"
            | "our"
            | "its"
            | "para"
            | "com"
            | "sem"
            | "uma"
            | "um"
            | "que"
            | "dos"
            | "das"
            | "por"
            | "qual"
            | "quais"
            | "quem"
            | "quando"
            | "onde"
            | "como"
            | "era"
            | "eram"
            | "foi"
            | "foram"
            | "esta"
            | "estao"
            | "aconteceu"
            | "do"
            | "da"
            | "no"
            | "na"
            | "nos"
            | "nas"
            | "ao"
            | "aos"
            | "em"
            | "de"
            | "se"
            | "os"
            | "as"
            | "o"
            | "a"
            | "e"
    )
}

/// Detects a request for suggestions rather than a lookup of an exact artifact.
///
/// Recommendation questions contain unusually large amounts of conversational
/// scaffolding ("can you suggest", "I'm not sure which one"). Feeding those
/// words into a corpus-local projection can overwhelm the actual subject.
pub fn has_recommendation_intent(query: &str) -> bool {
    let folded = ascii_fold(query);
    let tokens = tokenize_text(&folded);
    tokens.iter().any(|term| {
        matches!(
            term.as_str(),
            "recommend"
                | "recommends"
                | "recommended"
                | "recommendation"
                | "recommendations"
                | "suggest"
                | "suggests"
                | "suggested"
                | "suggestion"
                | "suggestions"
                | "advice"
                | "recomenda"
                | "recomende"
                | "recomendar"
                | "recomendacao"
                | "recomendacoes"
                | "sugere"
                | "sugira"
                | "sugerir"
                | "sugestao"
                | "sugestoes"
                | "conselho"
                | "conselhos"
                | "dica"
                | "dicas"
        )
    }) || folded.contains("what should i ")
        || folded.contains("what could i ")
        || folded.contains("any tips")
        || folded.contains("o que devo ")
        || folded.contains("o que poderia ")
}

fn is_recommendation_scaffold_term(term: &str) -> bool {
    matches!(
        term,
        "make"
            | "an"
            | "making"
            | "made"
            | "feel"
            | "feeling"
            | "like"
            | "extra"
            | "upcoming"
            | "get"
            | "getting"
            | "got"
            | "together"
            | "current"
            | "complement"
            | "complements"
            | "complementing"
            | "find"
            | "finding"
            | "interesting"
            | "might"
            | "maybe"
            | "one"
            | "choose"
            | "choosing"
            | "unsure"
            | "sure"
            | "pode"
            | "poderia"
            | "recomenda"
            | "recomende"
            | "recomendar"
            | "recomendacao"
            | "recomendacoes"
            | "sugere"
            | "sugira"
            | "sugerir"
            | "sugestao"
            | "sugestoes"
            | "conselho"
            | "conselhos"
            | "dica"
            | "dicas"
            | "fazer"
            | "fazendo"
            | "feito"
            | "atual"
            | "complementar"
            | "encontrar"
            | "interessante"
            | "talvez"
            | "escolher"
            | "escolhendo"
            | "certeza"
    )
}

/// Returns the content-bearing terms that are allowed to drive retrieval.
///
/// General stop terms are always removed. Recommendation-only scaffolding is
/// removed only when the whole query clearly asks for suggestions, preserving
/// verbs such as "choose" in direct episodic questions.
pub fn query_signal_terms(query: &str) -> Vec<String> {
    let recommendation = has_recommendation_intent(query);
    tokenize_folded_text(query)
        .into_iter()
        .filter(|term| term.len() >= 2 && !is_low_signal_query_term(term))
        .filter(|term| !recommendation || !is_recommendation_scaffold_term(term))
        .collect()
}

pub fn has_recall_intent(query: &str) -> bool {
    let query = ascii_fold(query);
    [
        "what did we record",
        "what did we",
        "o que decidimos",
        "relembre",
        "lembramos",
    ]
    .iter()
    .any(|marker| query.contains(marker))
}

/// Whether answering the query requires collecting multiple category members
/// or numeric facts before an aggregate can be computed.
///
/// The arithmetic itself remains outside semantic retrieval. This distinction
/// exists so a bounded association graph may recover lexicalized instances
/// (for example `guitar` for `instruments`) without enabling semantic drift on
/// ordering or relative-time-only questions.
pub fn has_aggregation_reasoning_intent(query: &str) -> bool {
    let folded = format!(" {} ", ascii_fold(query));
    let elapsed_time_question = [
        " how many days ago ",
        " how many weeks ago ",
        " how many months ago ",
        " how many years ago ",
        " how long ago ",
        " quantos dias atras ",
        " quantas semanas atras ",
        " quantos meses atras ",
        " quantos anos atras ",
        " ha quanto tempo ",
    ]
    .iter()
    .any(|marker| folded.contains(marker));
    if elapsed_time_question {
        return false;
    }
    [
        " how many ",
        " how much ",
        " how old ",
        " total ",
        " average ",
        " combined ",
        " difference ",
        " quantos ",
        " quantas ",
        " quanto ",
        " quanta ",
        " total ",
        " media ",
        " combinado ",
        " combinada ",
        " diferenca ",
    ]
    .iter()
    .any(|marker| folded.contains(marker))
}

/// Whether retrieval should collect several memories that jointly answer a
/// list-like personal question.
///
/// This is deliberately separate from arithmetic aggregation. Questions such
/// as "what has Ana painted?" or "which events did we attend?" need broad
/// evidence recall even though the final answer contains no computed number.
pub fn has_collection_retrieval_intent(query: &str) -> bool {
    if has_structured_reasoning_intent(query) {
        return false;
    }
    let folded = ascii_fold(query);
    let tokens = tokenize_text(&folded);
    if tokens.is_empty() {
        return false;
    }
    let joined = format!(" {} ", tokens.join(" "));
    let collection_noun = tokens.iter().any(|term| {
        matches!(
            term.as_str(),
            "activities"
                | "artists"
                | "bands"
                | "books"
                | "changes"
                | "events"
                | "instruments"
                | "kinds"
                | "places"
                | "symbols"
                | "things"
                | "types"
                | "ways"
                | "atividades"
                | "artistas"
                | "bandas"
                | "livros"
                | "mudancas"
                | "eventos"
                | "instrumentos"
                | "lugares"
                | "simbolos"
                | "tipos"
                | "formas"
        )
    });
    let collection_verb = [
        " what has ",
        " what have ",
        " what did ",
        " where has ",
        " where have ",
        " where did ",
        " which ",
        " o que fez ",
        " o que tem ",
        " onde foi ",
        " onde esteve ",
        " quais ",
    ]
    .iter()
    .any(|marker| joined.contains(marker));

    let list_directive = [
        " list ",
        " list all ",
        " name all ",
        " enumerate ",
        " liste ",
        " liste todas ",
        " liste todos ",
        " enumere ",
    ]
    .iter()
    .any(|marker| joined.contains(marker));

    let category_question = collection_noun
        && [" what ", " which ", " quais "]
            .iter()
            .any(|marker| joined.contains(marker))
        && [
            " has ", " have ", " did ", " does ", " fez ", " tem ", " leu ",
        ]
        .iter()
        .any(|marker| joined.contains(marker));

    collection_verb || category_question || (collection_noun && list_directive)
}

/// Whether the query depends on arithmetic, ordering, or relative time.
///
/// The current spectral expansion models token association, not operators.
/// Using it to generate candidates for structured questions can therefore
/// inject topically related but logically irrelevant memories.
pub fn has_structured_reasoning_intent(query: &str) -> bool {
    let query = ascii_fold(query);
    let english_markers = [
        "how many",
        "how much",
        "how long",
        "how old",
        "what time",
        " total ",
        "average ",
        " average",
        "percentage",
        "difference",
        " compared ",
        "combined",
        " ago",
        " before",
        " after",
        " first",
        " second",
        " third",
        "earliest",
        "latest",
        "most recently",
        "order of",
        "last monday",
        "last tuesday",
        "last wednesday",
        "last thursday",
        "last friday",
        "last saturday",
        "last sunday",
        "last week",
        "last month",
        "last year",
        "last weekend",
        "past week",
        "past month",
        "past year",
    ];
    let portuguese_markers = [
        "quantos",
        "quantas",
        "quanto ",
        "quanta ",
        "ha quanto",
        " total ",
        "media ",
        " media",
        "porcentagem",
        "percentual",
        "diferenca",
        "comparado",
        "combinado",
        " atras",
        " antes",
        " depois",
        " primeiro",
        " primeira",
        " segundo",
        " segunda",
        " terceiro",
        " terceira",
        "mais recente",
        "ordem de",
        "semana passada",
        "mes passado",
        "ano passado",
    ];

    english_markers
        .iter()
        .chain(portuguese_markers.iter())
        .any(|marker| query.contains(marker))
}

pub fn detect_query_mode(query: &str) -> QueryMode {
    let folded = ascii_fold(query);
    if folded.contains("what does")
        || folded.contains(" say")
        || folded.contains(" say?")
        || folded.contains(" file")
        || folded.contains(" files")
        || folded.contains(" path")
        || folded.contains(" paths")
        || folded.contains("where is")
        || folded.contains("where are")
        || folded.contains("which file")
        || folded.contains("which files")
        || folded.contains("which doc")
        || folded.contains("profile")
        || folded.contains("catalog")
        || folded.contains("catalogo")
        || folded.contains(" guide")
        || folded.contains("guia")
        || folded.contains("protocol")
        || folded.contains("protocolo")
    {
        QueryMode::DocumentLookup
    } else if has_recall_intent(query) {
        QueryMode::EpisodicRecall
    } else {
        QueryMode::ConceptSearch
    }
}

pub fn query_has_any_term(query_terms: &[String], candidates: &[&str]) -> bool {
    query_terms
        .iter()
        .any(|term| candidates.iter().any(|candidate| term == candidate))
}

pub fn query_exactness_terms(query: &str) -> Vec<String> {
    tokenize_folded_text(query)
        .into_iter()
        .filter(|term| term.len() >= 2 && !is_low_signal_query_term(term))
        .collect()
}

/// Small, deterministic cross-language bridges for high-value retrieval terms.
///
/// These are query-time alternatives, not replacements: the lexical ranker treats
/// every returned term as one disjunction, so translations and inflections cannot
/// inflate a document merely by repeating the same concept in several forms.
pub fn lexical_query_alternatives(term: &str) -> Vec<String> {
    let alternatives: &[&str] = match term {
        "plano" | "plan" | "planejamento" | "planning" => {
            &["plano", "plan", "planejamento", "planning"]
        }
        "converter" | "conversao" | "convert" | "conversion" | "converting" => &[
            "converter",
            "conversao",
            "convert",
            "conversion",
            "converting",
        ],
        "cliente" | "clientes" | "client" | "clients" | "customer" | "customers" => &[
            "cliente",
            "clientes",
            "client",
            "clients",
            "customer",
            "customers",
        ],
        "pagante" | "pagantes" | "paying" | "paid" | "payer" | "payers" => {
            &["pagante", "pagantes", "paying", "paid", "payer", "payers"]
        }
        "venda" | "vendas" | "sale" | "sales" => &["venda", "vendas", "sale", "sales"],
        "decisao" | "decisoes" | "decision" | "decisions" => {
            &["decisao", "decisoes", "decision", "decisions"]
        }
        "lancamento" | "launch" | "launching" => &["lancamento", "launch", "launching"],
        "juridico" | "juridica" | "legal" => &["juridico", "juridica", "legal"],
        "advogado" | "advogados" | "lawyer" | "lawyers" | "attorney" | "attorneys" => &[
            "advogado",
            "advogados",
            "lawyer",
            "lawyers",
            "attorney",
            "attorneys",
        ],
        "prioridade" | "prioridades" | "priority" | "priorities" => {
            &["prioridade", "prioridades", "priority", "priorities"]
        }
        "rank" | "ranks" | "ranked" | "ranking" | "ranquear" | "ranqueou" | "ranqueado" => &[
            "rank",
            "ranks",
            "ranked",
            "ranking",
            "ranquear",
            "ranqueou",
            "ranqueado",
        ],
        "promote" | "promotes" | "promoted" | "promotion" | "promover" | "promoveu"
        | "promocao" => &[
            "promote",
            "promotes",
            "promoted",
            "promotion",
            "promover",
            "promoveu",
            "promocao",
        ],
        "candidate" | "candidates" | "candidato" | "candidatos" => {
            &["candidate", "candidates", "candidato", "candidatos"]
        }
        "opportunity" | "opportunities" | "oportunidade" | "oportunidades" => &[
            "opportunity",
            "opportunities",
            "oportunidade",
            "oportunidades",
        ],
        "revenue" | "receita" | "receitas" => &["revenue", "receita", "receitas"],
        "review" | "reviews" | "revisao" | "revisoes" => {
            &["review", "reviews", "revisao", "revisoes"]
        }
        "finance" | "financial" | "financials" | "financeiro" | "financeira" => &[
            "finance",
            "financial",
            "financials",
            "financeiro",
            "financeira",
        ],
        "ingest" | "ingestion" | "ingestao" => &["ingest", "ingestion", "ingestao"],
        "deadline" | "prazo" => &["deadline", "prazo"],
        _ => &[term],
    };
    let mut expanded = alternatives
        .iter()
        .map(|value| (*value).to_string())
        .collect::<Vec<_>>();
    for alternative in alternatives {
        expanded.extend(english_inflectional_forms(alternative));
    }
    expanded.sort_unstable();
    expanded.dedup();
    expanded
}

/// Broader morphology for association/projection seeds.
///
/// Direct BM25 keeps the conservative alternatives above because a rare but
/// wrong generated spelling can distort IDF. Semantic components only retain
/// forms present in the local vocabulary, so they can safely use the complete
/// family (`painted` -> `paint`, `painting`, `paints`).
pub fn semantic_query_alternatives(term: &str) -> Vec<String> {
    let mut expanded = lexical_query_alternatives(term);
    let seeds = expanded.clone();
    for seed in seeds {
        expanded.extend(english_semantic_forms(&seed));
    }
    expanded.sort_unstable();
    expanded.dedup();
    expanded
}

/// Generates bounded English inflection variants without a model or dictionary.
///
/// Variants remain in the same disjunctive query group and only matter when the
/// spelling exists in the local vocabulary. This gives lexical and spectral
/// retrieval a shared seed across common singular/plural and verb forms.
fn english_inflectional_forms(term: &str) -> Vec<String> {
    if term.len() < 4 || !term.is_ascii() || !term.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Vec::new();
    }

    let mut forms = Vec::new();
    if let Some(stem) = term.strip_suffix("ies").filter(|stem| stem.len() >= 2) {
        forms.push(format!("{stem}y"));
        forms.push(term[..term.len() - 1].to_string());
    } else if ["sses", "shes", "ches", "xes", "zes"]
        .iter()
        .any(|suffix| term.ends_with(suffix))
    {
        forms.push(term[..term.len() - 2].to_string());
    } else if let Some(stem) = term.strip_suffix('s').filter(|stem| {
        !term.ends_with("ss") && !term.ends_with("us") && !term.ends_with("is") && stem.len() >= 3
    }) {
        forms.push(stem.to_string());
    } else if term.ends_with('y')
        && term
            .as_bytes()
            .get(term.len() - 2)
            .is_some_and(|byte| !matches!(*byte, b'a' | b'e' | b'i' | b'o' | b'u'))
    {
        forms.push(format!("{}ies", &term[..term.len() - 1]));
    } else if term.ends_with('s')
        || term.ends_with('x')
        || term.ends_with('z')
        || term.ends_with("ch")
        || term.ends_with("sh")
    {
        forms.push(format!("{term}es"));
    } else {
        forms.push(format!("{term}s"));
    }

    if let Some(stem) = term.strip_suffix("ing").filter(|stem| stem.len() >= 3) {
        forms.push(stem.to_string());
        forms.push(format!("{stem}e"));
        if stem
            .as_bytes()
            .windows(2)
            .last()
            .is_some_and(|pair| pair[0] == pair[1])
        {
            forms.push(stem[..stem.len() - 1].to_string());
        }
    } else if let Some(stem) = term.strip_suffix("ed").filter(|stem| stem.len() >= 3) {
        forms.push(stem.to_string());
        forms.push(format!("{stem}e"));
    } else if let Some(stem) = term.strip_suffix('e') {
        forms.push(format!("{term}d"));
        forms.push(format!("{stem}ing"));
    } else {
        forms.push(format!("{term}ed"));
        forms.push(format!("{term}ing"));
    }

    forms
}

pub fn strip_date_prefix(text: &str) -> String {
    let parts = text.split('-').collect::<Vec<_>>();
    if parts.len() >= 4
        && parts[0].len() == 4
        && parts[1].len() <= 2
        && parts[2].len() <= 2
        && parts[0].chars().all(|ch| ch.is_ascii_digit())
        && parts[1].chars().all(|ch| ch.is_ascii_digit())
        && parts[2].chars().all(|ch| ch.is_ascii_digit())
    {
        parts[3..].join(" ")
    } else {
        text.replace(['-', '_'], " ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_intent_requires_explicit_memory_language() {
        assert!(has_recall_intent("relembre o que decidimos no sprint"));
        assert!(!has_recall_intent("o que aconteceu no sprint ontem?"));
        assert!(!has_recall_intent("como era o plano de vendas?"));
    }

    #[test]
    fn structured_reasoning_is_separated_from_associative_recall() {
        assert!(has_structured_reasoning_intent(
            "How many months passed between the two events?"
        ));
        assert!(has_structured_reasoning_intent(
            "Which event happened first?"
        ));
        assert!(has_structured_reasoning_intent(
            "O que aconteceu na semana passada?"
        ));
        assert!(!has_structured_reasoning_intent(
            "Can you recommend a show or movie for tonight?"
        ));
        assert!(!has_structured_reasoning_intent(
            "Any tips for improving my phone battery?"
        ));
    }

    #[test]
    fn aggregation_is_distinguished_from_ordering_and_relative_time() {
        assert!(has_aggregation_reasoning_intent(
            "How many musical instruments do I own?"
        ));
        assert!(has_aggregation_reasoning_intent(
            "Qual é o total de dispositivos que eu uso?"
        ));
        assert!(!has_aggregation_reasoning_intent(
            "Which concert happened first?"
        ));
        assert!(!has_aggregation_reasoning_intent(
            "How many months ago did I attend the photography workshop?"
        ));
        assert!(!has_aggregation_reasoning_intent(
            "What did I attend last Saturday?"
        ));
    }

    #[test]
    fn collection_queries_are_distinct_from_single_fact_lookups() {
        assert!(has_collection_retrieval_intent(
            "What activities has Melanie done with her family?"
        ));
        assert!(has_collection_retrieval_intent(
            "Where has Caroline camped?"
        ));
        assert!(has_collection_retrieval_intent("Quais livros Ana leu?"));
        assert!(!has_collection_retrieval_intent(
            "Can you suggest some activities I can do during my commute?"
        ));
        assert!(!has_collection_retrieval_intent(
            "Which event happened first, the race or the workshop?"
        ));
        assert!(!has_collection_retrieval_intent(
            "What is Caroline's identity?"
        ));
    }

    #[test]
    fn catalog_queries_target_canonical_documents() {
        assert_eq!(
            detect_query_mode("what are Atlas's product priorities and product catalog?"),
            QueryMode::DocumentLookup
        );
        assert_eq!(
            detect_query_mode("what belongs in the operational folder according to the guide?"),
            QueryMode::DocumentLookup
        );
    }

    #[test]
    fn portuguese_question_grammar_is_low_signal() {
        for term in ["como", "era", "quais", "foram", "no", "do", "em"] {
            assert!(is_low_signal_query_term(term), "{term}");
        }
        assert!(!is_low_signal_query_term("memento"));
    }

    #[test]
    fn conversational_request_boilerplate_is_low_signal() {
        let terms = query_exactness_terms(
            "I've been thinking about ways to stay connected with my colleagues. Any suggestions?",
        );

        assert_eq!(terms, ["ways", "stay", "connected", "colleagues"]);
    }

    #[test]
    fn recommendation_scaffolding_does_not_overwhelm_the_subject() {
        let terms = query_signal_terms(
            "I've been thinking about making a cocktail for an upcoming get-together, \
             but I'm not sure which one to choose. Any suggestions?",
        );

        assert_eq!(terms, ["cocktail"]);
        assert_eq!(
            query_signal_terms("Can you suggest accessories for my current photography setup?"),
            ["accessories", "photography", "setup"]
        );
    }

    #[test]
    fn choice_verbs_remain_signal_outside_recommendation_requests() {
        assert_eq!(query_signal_terms("Who did we choose?"), ["choose"]);
    }

    #[test]
    fn portuguese_recommendations_get_a_subject_view() {
        assert!(has_recommendation_intent(
            "Pode recomendar um coquetel para a festa?"
        ));
        assert_eq!(
            query_signal_terms("Pode recomendar um coquetel para a festa?"),
            ["coquetel", "festa"]
        );
    }

    #[test]
    fn lexical_bridges_cover_inflection_and_translation() {
        let alternatives = lexical_query_alternatives("clientes");
        assert!(alternatives.iter().any(|term| term == "clientes"));
        assert!(alternatives.iter().any(|term| term == "customers"));
    }

    #[test]
    fn lexical_bridges_add_bounded_english_inflections() {
        assert!(lexical_query_alternatives("cocktail").contains(&"cocktails".to_string()));
        assert!(lexical_query_alternatives("cookies").contains(&"cookie".to_string()));
        assert!(lexical_query_alternatives("activities").contains(&"activity".to_string()));
        assert!(lexical_query_alternatives("bake").contains(&"baking".to_string()));
        assert!(lexical_query_alternatives("making").contains(&"make".to_string()));
        assert!(semantic_query_alternatives("painted").contains(&"painting".to_string()));
        assert!(semantic_query_alternatives("camped").contains(&"camping".to_string()));
        assert!(semantic_query_alternatives("seen").contains(&"see".to_string()));
    }
}
