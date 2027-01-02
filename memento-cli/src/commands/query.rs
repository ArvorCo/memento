use std::collections::{HashMap, HashSet};

use anyhow::Result;
use colored::Colorize;

use crate::client;
use crate::QueryOutput;

pub async fn run(
    question: &str,
    limit: usize,
    output: QueryOutput,
    max_content_chars: usize,
) -> Result<()> {
    if matches!(output, QueryOutput::Json) {
        let v1_body = serde_json::json!({
            "query": question,
            "mode": "hybrid",
            "limit": limit,
        });
        let resp = client::post("/v1/vault/search", &v1_body.to_string()).await?;
        let data: serde_json::Value = serde_json::from_str(&resp)?;
        println!("{}", serde_json::to_string(&data)?);
        return Ok(());
    }

    let body = serde_json::json!({
        "query": question,
        "top_k": limit,
    });

    let resp = client::post("/query", &body.to_string()).await?;
    let data: serde_json::Value = serde_json::from_str(&resp)?;
    match output {
        QueryOutput::Json => unreachable!(),
        QueryOutput::Compact => {
            println!(
                "{}",
                serde_json::to_string(&compact_response(&data, question, max_content_chars))?
            );
            return Ok(());
        }
        QueryOutput::Human => {}
    }

    let answer = data["answer"].as_str().unwrap_or("");
    let confidence = data["confidence"].as_f64().unwrap_or(0.0);
    let key_concepts = data["key_concepts"].as_array();
    let results = data["results"].as_array();

    if results.map(|r| r.is_empty()).unwrap_or(true) {
        println!("{} No results for: \"{}\"", "??".yellow(), question);
        return Ok(());
    }

    let results = results.unwrap();
    if !answer.is_empty() {
        println!("{}", "Answer".bold().cyan());
        println!("{}", "-".repeat(70));
        println!("{}", answer);
        println!();
    }

    if let Some(concepts) = key_concepts {
        let concepts: Vec<&str> = concepts
            .iter()
            .filter_map(|value| value.as_str())
            .take(6)
            .collect();
        if !concepts.is_empty() {
            println!("{} {}", "Concepts:".bold(), concepts.join(", ").dimmed());
            println!();
        }
    }

    println!(
        "{} Results for: {}  [confidence: {:.0}%]",
        ">>".cyan(),
        format!("\"{}\"", question).bold(),
        confidence * 100.0
    );
    println!("{}", "-".repeat(70));

    for (i, r) in results.iter().enumerate() {
        let score = r["score"].as_f64().unwrap_or(0.0);
        let content = r["content"].as_str().unwrap_or("");
        let source = r["source_path"].as_str().unwrap_or("");

        let score_pct = (score * 100.0) as u32;
        let score_str = if score_pct >= 75 {
            format!("{}%", score_pct).green().to_string()
        } else if score_pct >= 50 {
            format!("{}%", score_pct).yellow().to_string()
        } else {
            format!("{}%", score_pct).red().to_string()
        };

        println!(
            "\n  {} {}  {}",
            format!("[{}]", i + 1).bold(),
            score_str,
            source.dimmed()
        );

        for line in content.lines().take(6) {
            println!("  {}", line);
        }
        let total_lines = content.lines().count();
        if total_lines > 6 {
            println!("  {} [{} more lines]", "...".dimmed(), total_lines - 6);
        }
    }

    println!("\n{}", "-".repeat(70));
    println!("  {} results", results.len().to_string().bold());

    Ok(())
}

fn compact_response(
    data: &serde_json::Value,
    question: &str,
    max_content_chars: usize,
) -> serde_json::Value {
    let evidence = data["results"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|result| {
            serde_json::json!({
                "path": result["source_path"],
                "chunk": result["chunk_index"],
                "score": result["score"],
                "excerpt": focused_excerpt(result["content"].as_str().unwrap_or(""), question, max_content_chars),
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "answer": data["answer"],
        "confidence": data["confidence"],
        "concepts": data["key_concepts"],
        "evidence": evidence,
    })
}

fn terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|term| term.chars().count() >= 3)
        .map(str::to_lowercase)
}

fn focused_excerpt(content: &str, question: &str, limit: usize) -> String {
    if content.chars().count() <= limit || limit < 24 {
        return truncate_chars(content, limit);
    }
    let query: HashSet<_> = terms(question).collect();
    let passages: Vec<_> = content
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .flat_map(|line| line.split_inclusive(". "))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let matches: Vec<HashSet<_>> = passages
        .iter()
        .map(|line| terms(line).filter(|term| query.contains(term)).collect())
        .collect();
    let mut frequency = HashMap::new();
    for matched in &matches {
        for term in matched {
            *frequency.entry(term).or_insert(0usize) += 1;
        }
    }
    let mut best = None;
    for (i, (line, matched)) in passages.iter().zip(&matches).enumerate() {
        if matched.is_empty() || line.ends_with('?') {
            continue;
        }
        let score: f64 = matched
            .iter()
            .map(|term| 1.0 / frequency[term] as f64)
            .sum();
        let lower = line.to_lowercase();
        let labeled = [
            "decision:",
            "decisão:",
            "approved:",
            "aprovado:",
            "answer:",
            "resposta:",
        ]
        .iter()
        .any(|label| lower.trim_start_matches(['-', '*', ' ']).starts_with(label));
        let score = score + if labeled { 0.5 } else { 0.0 };
        if best.is_none_or(|(_, current)| score > current) {
            best = Some((i, score));
        }
    }
    let Some((index, _)) = best else {
        return truncate_chars(content, limit);
    };
    let focus = passages[index];
    // Keep a neighboring passage only if it fits without pushing out the selected evidence.
    let mut excerpt = truncate_chars(focus, limit);
    for neighbor in passages.iter().skip(index + 1) {
        if excerpt.chars().count() + 1 + neighbor.chars().count() > limit {
            break;
        }
        excerpt.push(' ');
        excerpt.push_str(neighbor);
    }
    excerpt
}

fn truncate_chars(value: &str, limit: usize) -> String {
    if value.chars().count() <= limit {
        return value.to_string();
    }
    let mut truncated = value.chars().take(limit).collect::<String>();
    truncated.push('…');
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_excerpt_prefers_answer_over_unrelated_lead_and_question() {
        let content = format!(
            "# Archive\n{}\nWhen is rollout approved?\nDecision: rollout approved for May 14.",
            "Background. ".repeat(20)
        );
        assert_eq!(
            focused_excerpt(&content, "When is rollout approved?", 75),
            "Decision: rollout approved for May 14."
        );
    }

    #[test]
    fn compact_output_bounds_unicode_evidence_and_preserves_provenance() {
        let data = serde_json::json!({
            "answer": "grounded",
            "confidence": 0.8,
            "key_concepts": ["wiki"],
            "results": [{
                "source_path": "notes/ação.md",
                "chunk_index": 2,
                "score": 0.9,
                "content": "áβcdef"
            }]
        });

        let compact = compact_response(&data, "wiki", 3);

        assert_eq!(compact["evidence"][0]["path"], "notes/ação.md");
        assert_eq!(compact["evidence"][0]["excerpt"], "áβc…");
    }
}
