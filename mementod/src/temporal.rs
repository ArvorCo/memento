//! Absolute and relative calendar constraints for memory retrieval.

use crate::text_utils::{ascii_fold, tokenize_text};
use chrono::{Datelike, Duration, Local, Months, NaiveDate, Weekday};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DateConstraint {
    pub year: Option<u32>,
    pub month: u32,
    pub day: u32,
}

fn constraint_from_date(date: NaiveDate) -> DateConstraint {
    DateConstraint {
        year: Some(date.year() as u32),
        month: date.month(),
        day: date.day(),
    }
}

fn constraint_date(constraint: DateConstraint) -> Option<NaiveDate> {
    NaiveDate::from_ymd_opt(constraint.year? as i32, constraint.month, constraint.day)
}

pub fn current_date_constraint() -> DateConstraint {
    constraint_from_date(Local::now().date_naive())
}

pub fn parse_reference_date(text: &str) -> Option<DateConstraint> {
    let constraint = parse_date_constraint(text)?;
    constraint.year?;
    constraint_date(constraint)?;
    Some(constraint)
}

/// Resolves one absolute or relative calendar day against a reference date.
pub fn parse_date_constraint_at(text: &str, reference: DateConstraint) -> Option<DateConstraint> {
    if let Some(absolute) = parse_date_constraint(text) {
        if absolute.year.is_none() || constraint_date(absolute).is_some() {
            return Some(absolute);
        }
    }
    let reference = constraint_date(reference)?;
    let tokens = tokenize_text(&ascii_fold(text));

    if tokens
        .iter()
        .any(|token| token == "today" || token == "hoje")
    {
        return Some(constraint_from_date(reference));
    }
    if tokens
        .iter()
        .any(|token| token == "yesterday" || token == "ontem")
    {
        return Some(constraint_from_date(reference - Duration::days(1)));
    }

    for (index, token) in tokens.iter().enumerate() {
        if token != "ago" && token != "atras" {
            continue;
        }
        let Some(unit_index) = index.checked_sub(1) else {
            continue;
        };
        let Some(unit) = tokens.get(unit_index).map(String::as_str) else {
            continue;
        };
        let Some(quantity) = relative_quantity(&tokens, unit_index) else {
            continue;
        };
        let Some(date) = (match unit {
            "day" | "days" | "dia" | "dias" => {
                reference.checked_sub_signed(Duration::days(quantity as i64))
            }
            "week" | "weeks" | "semana" | "semanas" => {
                reference.checked_sub_signed(Duration::weeks(quantity as i64))
            }
            "month" | "months" | "mes" | "meses" => {
                reference.checked_sub_months(Months::new(quantity))
            }
            "year" | "years" | "ano" | "anos" => {
                reference.checked_sub_months(Months::new(quantity.saturating_mul(12)))
            }
            _ => None,
        }) else {
            continue;
        };
        return Some(constraint_from_date(date));
    }

    for window in tokens.windows(2) {
        if window[0] != "last" && window[0] != "ultimo" && window[0] != "ultima" {
            continue;
        }
        let Some(weekday) = parse_weekday(&window[1]) else {
            continue;
        };
        let reference_weekday = reference.weekday().num_days_from_monday() as i64;
        let target_weekday = weekday.num_days_from_monday() as i64;
        let mut days_back = (reference_weekday - target_weekday).rem_euclid(7);
        if days_back == 0 {
            days_back = 7;
        }
        return Some(constraint_from_date(reference - Duration::days(days_back)));
    }

    None
}

fn relative_quantity(tokens: &[String], unit_index: usize) -> Option<u32> {
    let mut quantity_index = unit_index.checked_sub(1)?;
    if tokens
        .get(quantity_index)
        .is_some_and(|token| token == "of")
    {
        quantity_index = quantity_index.checked_sub(1)?;
    }
    let quantity = tokens.get(quantity_index)?;
    quantity.parse::<u32>().ok().or(match quantity.as_str() {
        "a" | "an" | "one" | "uma" | "um" => Some(1),
        "couple" | "two" | "duas" | "dois" => Some(2),
        "three" | "tres" => Some(3),
        "four" | "quatro" => Some(4),
        "five" | "cinco" => Some(5),
        "six" | "seis" => Some(6),
        "seven" | "sete" => Some(7),
        "eight" | "oito" => Some(8),
        "nine" | "nove" => Some(9),
        "ten" | "dez" => Some(10),
        "eleven" | "onze" => Some(11),
        "twelve" | "doze" => Some(12),
        _ => None,
    })
}

fn parse_weekday(token: &str) -> Option<Weekday> {
    match token {
        "monday" | "segunda" => Some(Weekday::Mon),
        "tuesday" | "terca" => Some(Weekday::Tue),
        "wednesday" | "quarta" => Some(Weekday::Wed),
        "thursday" | "quinta" => Some(Weekday::Thu),
        "friday" | "sexta" => Some(Weekday::Fri),
        "saturday" | "sabado" => Some(Weekday::Sat),
        "sunday" | "domingo" => Some(Weekday::Sun),
        _ => None,
    }
}

pub fn parse_date_constraint(text: &str) -> Option<DateConstraint> {
    let tokens = tokenize_text(&ascii_fold(text));
    let numbers = tokens
        .iter()
        .filter_map(|term| term.parse::<u32>().ok())
        .collect::<Vec<_>>();

    for window in numbers.windows(3) {
        let [year, month, day] = match window {
            [year, month, day] => [*year, *month, *day],
            _ => continue,
        };
        if (1900..=2100).contains(&year) && (1..=12).contains(&month) && (1..=31).contains(&day) {
            return Some(DateConstraint {
                year: Some(year),
                month,
                day,
            });
        }
    }

    for (month_index, token) in tokens.iter().enumerate() {
        let Some(month) = month_number(token) else {
            continue;
        };
        let day = tokens[..month_index]
            .iter()
            .rev()
            .take(3)
            .find_map(|term| valid_day(term))
            .or_else(|| {
                tokens[month_index + 1..]
                    .iter()
                    .take(3)
                    .find_map(|term| valid_day(term))
            });
        let Some(day) = day else {
            continue;
        };
        let year = numbers
            .iter()
            .copied()
            .find(|number| (1900..=2100).contains(number));
        return Some(DateConstraint { year, month, day });
    }
    None
}

pub fn parse_date_tokens(text: &str) -> Option<(u32, u32, u32)> {
    let constraint = parse_date_constraint(text)?;
    Some((constraint.year?, constraint.month, constraint.day))
}

fn valid_day(token: &str) -> Option<u32> {
    token
        .parse::<u32>()
        .ok()
        .filter(|day| (1..=31).contains(day))
}

fn month_number(token: &str) -> Option<u32> {
    match token {
        "jan" | "january" | "janeiro" => Some(1),
        "feb" | "february" | "fevereiro" => Some(2),
        "mar" | "march" | "marco" => Some(3),
        "apr" | "april" | "abril" => Some(4),
        "may" | "maio" => Some(5),
        "jun" | "june" | "junho" => Some(6),
        "jul" | "july" | "julho" => Some(7),
        "aug" | "august" | "agosto" => Some(8),
        "sep" | "sept" | "september" | "setembro" => Some(9),
        "oct" | "october" | "outubro" => Some(10),
        "nov" | "november" | "novembro" => Some(11),
        "dec" | "december" | "dezembro" => Some(12),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_language_dates_support_english_and_portuguese() {
        assert_eq!(
            parse_date_constraint("on August 3, what changed?"),
            Some(DateConstraint {
                year: None,
                month: 8,
                day: 3,
            })
        );
        assert_eq!(
            parse_date_constraint("24 de março de 2026"),
            Some(DateConstraint {
                year: Some(2026),
                month: 3,
                day: 24,
            })
        );
    }

    #[test]
    fn relative_dates_use_an_explicit_reference_day() {
        let reference = DateConstraint {
            year: Some(2023),
            month: 5,
            day: 30,
        };
        assert_eq!(
            parse_date_constraint_at("the event two weeks ago", reference),
            Some(DateConstraint {
                year: Some(2023),
                month: 5,
                day: 16,
            })
        );
        assert_eq!(
            parse_date_constraint_at("what did I buy 10 days ago?", reference),
            Some(DateConstraint {
                year: Some(2023),
                month: 5,
                day: 20,
            })
        );
        assert_eq!(
            parse_date_constraint_at("what happened last Saturday?", reference),
            Some(DateConstraint {
                year: Some(2023),
                month: 5,
                day: 27,
            })
        );
        assert_eq!(
            parse_date_constraint_at("o que ocorreu duas semanas atras?", reference),
            Some(DateConstraint {
                year: Some(2023),
                month: 5,
                day: 16,
            })
        );
    }

    #[test]
    fn reference_dates_must_be_complete_and_valid() {
        assert_eq!(
            parse_reference_date("2023-05-30"),
            Some(DateConstraint {
                year: Some(2023),
                month: 5,
                day: 30,
            })
        );
        assert_eq!(parse_reference_date("May 30"), None);
        assert_eq!(parse_reference_date("2023-02-31"), None);
    }

    #[test]
    fn numeric_dates_skip_unrelated_leading_numbers() {
        assert_eq!(
            parse_date_tokens("sprint 9 on 2026-04-05"),
            Some((2026, 4, 5))
        );
    }
}
