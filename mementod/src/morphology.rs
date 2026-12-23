//! Bounded, model-free morphology used only for corpus-local semantic seeds.

/// Produces broader English forms than the direct lexical ranker can safely use.
///
/// Every result is later filtered through the corpus vocabulary, so generated
/// forms that do not exist locally cannot affect retrieval or distort IDF.
pub(crate) fn english_semantic_forms(term: &str) -> Vec<String> {
    if term.len() < 4 || !term.is_ascii() || !term.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Vec::new();
    }

    let irregular_base = match term {
        "bought" => Some("buy"),
        "brought" => Some("bring"),
        "came" => Some("come"),
        "children" => Some("child"),
        "chose" | "chosen" => Some("choose"),
        "did" | "done" => Some("do"),
        "drank" | "drunk" => Some("drink"),
        "drove" | "driven" => Some("drive"),
        "eaten" | "ate" => Some("eat"),
        "got" | "gotten" => Some("get"),
        "gone" | "went" => Some("go"),
        "made" => Some("make"),
        "men" => Some("man"),
        "people" => Some("person"),
        "ran" => Some("run"),
        "saw" | "seen" => Some("see"),
        "swam" | "swum" => Some("swim"),
        "took" | "taken" => Some("take"),
        "thought" => Some("think"),
        "women" => Some("woman"),
        "wrote" | "written" => Some("write"),
        _ => None,
    };
    let is_irregular = irregular_base.is_some();
    let is_progressive = term.ends_with("ing");
    let is_past = term.ends_with("ed");
    let is_plural = !is_progressive
        && !is_past
        && (term.ends_with('s') || term.ends_with("men") || term == "children");
    let mut bases = irregular_base
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    if let Some(stem) = term.strip_suffix("ies").filter(|stem| stem.len() >= 2) {
        bases.push(format!("{stem}y"));
        // Also covers singulars ending in `ie` (cookie/cookies, movie/movies).
        bases.push(term[..term.len() - 1].to_string());
    } else if ["sses", "shes", "ches", "xes", "zes"]
        .iter()
        .any(|suffix| term.ends_with(suffix))
    {
        bases.push(term[..term.len() - 2].to_string());
    } else if let Some(stem) = term.strip_suffix('s').filter(|stem| {
        !term.ends_with("ss") && !term.ends_with("us") && !term.ends_with("is") && stem.len() >= 3
    }) {
        bases.push(stem.to_string());
    }

    if let Some(stem) = term.strip_suffix("ing").filter(|stem| stem.len() >= 3) {
        bases.push(stem.to_string());
        bases.push(format!("{stem}e"));
        if stem
            .as_bytes()
            .windows(2)
            .last()
            .is_some_and(|pair| pair[0] == pair[1])
        {
            bases.push(stem[..stem.len() - 1].to_string());
        }
    } else if let Some(stem) = term.strip_suffix("ied").filter(|stem| stem.len() >= 2) {
        bases.push(format!("{stem}y"));
    } else if let Some(stem) = term.strip_suffix("ed").filter(|stem| stem.len() >= 3) {
        bases.push(stem.to_string());
        bases.push(format!("{stem}e"));
    }

    bases.push(term.to_string());
    bases.sort_unstable();
    bases.dedup();
    let mut forms = bases.clone();
    let generation_bases = if is_irregular || is_progressive || is_past {
        bases
    } else if is_plural {
        Vec::new()
    } else {
        vec![term.to_string()]
    };
    for base in generation_bases {
        if base.len() < 3 {
            continue;
        }
        if base.ends_with('y')
            && base
                .as_bytes()
                .get(base.len() - 2)
                .is_some_and(|byte| !matches!(*byte, b'a' | b'e' | b'i' | b'o' | b'u'))
        {
            forms.push(format!("{}ies", &base[..base.len() - 1]));
            forms.push(format!("{}ied", &base[..base.len() - 1]));
        } else if base.ends_with('s')
            || base.ends_with('x')
            || base.ends_with('z')
            || base.ends_with("ch")
            || base.ends_with("sh")
        {
            forms.push(format!("{base}es"));
        } else {
            forms.push(format!("{base}s"));
        }
        if let Some(stem) = base.strip_suffix('e') {
            forms.push(format!("{base}d"));
            forms.push(format!("{stem}ing"));
        } else {
            forms.push(format!("{base}ed"));
            forms.push(format!("{base}ing"));
        }
    }
    forms.retain(|form| form != term);
    forms.sort_unstable();
    forms.dedup();
    forms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridges_regular_and_irregular_semantic_forms() {
        assert!(english_semantic_forms("painted").contains(&"painting".to_string()));
        assert!(english_semantic_forms("seen").contains(&"see".to_string()));
    }
}
