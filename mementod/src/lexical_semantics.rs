//! Small, deterministic semantic families for personal-memory retrieval.
//!
//! These relations are directional query expansions, not document rewriting.
//! Broad words expand only when nearby query terms establish a domain, which
//! avoids turning every mention of `bag`, `activity`, or `device` into a large
//! disjunction. Alternatives are still filtered through the local vocabulary.

use std::collections::HashSet;

const SIBLING_INSTANCES: &[&str] = &[
    "sibling", "siblings", "brother", "brothers", "sister", "sisters", "sib", "sibs",
];
const DOCTOR_INSTANCES: &[&str] = &[
    "doctor",
    "doctors",
    "physician",
    "physicians",
    "specialist",
    "specialists",
    "cardiologist",
    "cardiologists",
    "dentist",
    "dentists",
    "dermatologist",
    "dermatologists",
    "optometrist",
    "optometrists",
    "ophthalmologist",
    "ophthalmologists",
    "therapist",
    "therapists",
    "psychiatrist",
    "psychiatrists",
];
const MUSICAL_INSTRUMENTS: &[&str] = &[
    "instrument",
    "instruments",
    "guitar",
    "guitars",
    "piano",
    "pianos",
    "keyboard",
    "keyboards",
    "violin",
    "violins",
    "drum",
    "drums",
    "flute",
    "flutes",
    "saxophone",
    "saxophones",
    "trumpet",
    "trumpets",
    "cello",
    "cellos",
    "ukulele",
    "ukuleles",
];
const FURNITURE_INSTANCES: &[&str] = &[
    "furniture",
    "chair",
    "chairs",
    "table",
    "tables",
    "desk",
    "desks",
    "couch",
    "couches",
    "sofa",
    "sofas",
    "bed",
    "beds",
    "shelf",
    "shelves",
    "cabinet",
    "cabinets",
    "dresser",
    "dressers",
    "wardrobe",
    "wardrobes",
    "stool",
    "stools",
];
const PHOTOGRAPHY_GEAR: &[&str] = &[
    "photography",
    "photograph",
    "photographs",
    "photo",
    "photos",
    "camera",
    "cameras",
    "lens",
    "lenses",
    "flash",
    "flashes",
    "tripod",
    "tripods",
    "battery",
    "batteries",
    "bag",
    "bags",
    "case",
    "cases",
    "pouch",
    "pouches",
    "gear",
    "equipment",
];
const BAKING_INSTANCES: &[&str] = &[
    "cookie", "cookies", "biscuit", "biscuits", "cake", "cakes", "bake", "baking", "baked",
    "dessert", "desserts", "sugar", "frosting", "flavor", "flavour",
];
const MEAL_INSTANCES: &[&str] = &[
    "dinner", "meal", "meals", "recipe", "recipes", "cook", "cooking", "dish", "dishes",
];
const HOMEGROWN_INSTANCES: &[&str] = &[
    "homegrown",
    "garden",
    "gardening",
    "grown",
    "harvest",
    "harvested",
    "produce",
    "herb",
    "herbs",
    "basil",
    "mint",
    "tomato",
    "tomatoes",
];
const EVENING_ACTIVITIES: &[&str] = &[
    "evening",
    "night",
    "bedtime",
    "sleep",
    "relax",
    "relaxing",
    "relaxation",
    "unwind",
    "meditate",
    "meditation",
    "reading",
    "journal",
    "journaling",
    "walk",
    "music",
    "hobby",
];
const HEALTH_DEVICES: &[&str] = &[
    "device",
    "devices",
    "tracker",
    "trackers",
    "smartwatch",
    "smartwatches",
    "monitor",
    "monitors",
    "thermometer",
    "thermometers",
    "pedometer",
    "pedometers",
    "scale",
    "scales",
    "wearable",
    "wearables",
];
const FOOD_DELIVERY_INSTANCES: &[&str] = &[
    "delivery",
    "deliveries",
    "takeout",
    "takeaway",
    "courier",
    "couriers",
    "restaurant",
    "restaurants",
    "doordash",
    "grubhub",
    "ubereats",
    "uber",
    "eats",
];
const PERSONAL_ACTIVITIES: &[&str] = &[
    "activity",
    "activities",
    "art",
    "bake",
    "baking",
    "basketball",
    "bike",
    "biking",
    "camp",
    "camping",
    "climb",
    "climbing",
    "cook",
    "cooking",
    "craft",
    "crafting",
    "draw",
    "drawing",
    "exercise",
    "exercises",
    "fish",
    "fishing",
    "game",
    "games",
    "garden",
    "gardening",
    "hike",
    "hiking",
    "hobby",
    "hobbies",
    "kayak",
    "kayaking",
    "meditate",
    "meditation",
    "museum",
    "music",
    "paint",
    "painted",
    "painting",
    "picnic",
    "play",
    "playing",
    "pottery",
    "read",
    "reading",
    "run",
    "running",
    "ski",
    "skiing",
    "snowboarding",
    "surf",
    "surfing",
    "swim",
    "swimming",
    "travel",
    "traveling",
    "volunteer",
    "volunteering",
    "walk",
    "walking",
    "write",
    "writing",
    "yoga",
];
const PERSONAL_EVENTS: &[&str] = &[
    "event",
    "events",
    "class",
    "classes",
    "competition",
    "concert",
    "conference",
    "convention",
    "fair",
    "festival",
    "fundraiser",
    "group",
    "march",
    "meeting",
    "mentorship",
    "parade",
    "petition",
    "program",
    "race",
    "reading",
    "seminar",
    "show",
    "speech",
    "tournament",
    "workshop",
];
const CAREER_PATHS: &[&str] = &[
    "career",
    "careers",
    "counseling",
    "counselor",
    "education",
    "engineering",
    "intern",
    "interning",
    "internship",
    "job",
    "profession",
    "professional",
    "study",
    "studying",
    "teach",
    "teaching",
    "therapist",
    "work",
    "working",
];
const RELATIONSHIP_STATES: &[&str] = &[
    "relationship",
    "relationships",
    "boyfriend",
    "breakup",
    "dating",
    "divorced",
    "girlfriend",
    "husband",
    "married",
    "marriage",
    "partner",
    "single",
    "wife",
];
const SUPPORT_CIRCLE: &[&str] = &[
    "support",
    "supported",
    "supporting",
    "family",
    "friend",
    "friends",
    "mentor",
    "mentors",
    "partner",
    "team",
];
const IDENTITY_TERMS: &[&str] = &[
    "identity",
    "gender",
    "lgbtq",
    "man",
    "nonbinary",
    "trans",
    "transgender",
    "transition",
    "woman",
];
const PERSONAL_CHANGES: &[&str] = &[
    "change",
    "changed",
    "changes",
    "changing",
    "breakup",
    "career",
    "friends",
    "injury",
    "job",
    "married",
    "moved",
    "pregnant",
    "relationship",
    "transition",
];
const MEANINGFUL_SYMBOLS: &[&str] = &[
    "symbol", "symbols", "eagle", "flag", "gift", "mural", "necklace", "rainbow", "reminder",
    "tattoo",
];

fn has_any(context: &HashSet<&str>, terms: &[&str]) -> bool {
    terms.iter().any(|term| context.contains(term))
}

fn is_open_ended_suggestion(context: &HashSet<&str>) -> bool {
    has_any(
        context,
        &[
            "idea",
            "ideas",
            "recommend",
            "recommendation",
            "recommendations",
            "suggest",
            "suggestion",
            "suggestions",
        ],
    )
}

/// Returns context-gated category and instance alternatives for one query term.
pub fn contextual_semantic_alternatives(
    term: &str,
    context: &HashSet<&str>,
    expand_sparse_record_categories: bool,
) -> &'static [&'static str] {
    match term {
        "sibling" | "siblings" => SIBLING_INSTANCES,
        "doctor" | "doctors" | "physician" | "physicians" => DOCTOR_INSTANCES,
        "furniture" => FURNITURE_INSTANCES,
        "instrument" | "instruments" if has_any(context, &["music", "musical", "own", "owned"]) => {
            MUSICAL_INSTRUMENTS
        }
        "photography" | "photograph" | "photographs" | "photo" | "photos" => PHOTOGRAPHY_GEAR,
        "cookie" | "cookies" | "biscuit" | "biscuits" => BAKING_INSTANCES,
        "dinner" | "meal" | "meals" => MEAL_INSTANCES,
        "homegrown" => HOMEGROWN_INSTANCES,
        "ingredient" | "ingredients"
            if has_any(context, &["dinner", "meal", "cook", "cooking", "homegrown"])
                && !has_any(context, &["homegrown"]) =>
        {
            HOMEGROWN_INSTANCES
        }
        "evening" | "bedtime" => EVENING_ACTIVITIES,
        "activity" | "activities" if has_any(context, &["evening", "night", "bedtime"]) => {
            EVENING_ACTIVITIES
        }
        "device" | "devices" if has_any(context, &["health", "daily", "day"]) => HEALTH_DEVICES,
        "service" | "services" if has_any(context, &["food", "delivery"]) => {
            FOOD_DELIVERY_INSTANCES
        }
        "activity" | "activities" | "hobby" | "hobbies"
            if expand_sparse_record_categories && !is_open_ended_suggestion(context) =>
        {
            PERSONAL_ACTIVITIES
        }
        "event" | "events" if expand_sparse_record_categories => PERSONAL_EVENTS,
        "career" | "careers" | "profession" if expand_sparse_record_categories => CAREER_PATHS,
        "relationship" | "relationships" | "status" if expand_sparse_record_categories => {
            RELATIONSHIP_STATES
        }
        "support" | "supports" | "supporting" if expand_sparse_record_categories => SUPPORT_CIRCLE,
        "identity" if expand_sparse_record_categories => IDENTITY_TERMS,
        "change" | "changes" if expand_sparse_record_categories => PERSONAL_CHANGES,
        "symbol" | "symbols" if expand_sparse_record_categories => MEANINGFUL_SYMBOLS,
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broad_terms_require_domain_context() {
        let generic = HashSet::from(["new", "setup"]);
        assert!(contextual_semantic_alternatives("setup", &generic, true).is_empty());

        let photography = HashSet::from(["photography", "setup"]);
        assert!(
            contextual_semantic_alternatives("photography", &photography, true).contains(&"camera")
        );
    }

    #[test]
    fn personal_categories_expand_to_instances() {
        let family = HashSet::from(["siblings"]);
        assert!(contextual_semantic_alternatives("siblings", &family, true).contains(&"sister"));

        let music = HashSet::from(["musical", "instruments"]);
        assert!(contextual_semantic_alternatives("instruments", &music, true).contains(&"guitar"));

        let activities = HashSet::from(["activities", "family"]);
        assert!(
            contextual_semantic_alternatives("activities", &activities, true).contains(&"hiking")
        );

        let suggestions = HashSet::from(["suggest", "activities", "commute"]);
        assert!(contextual_semantic_alternatives("activities", &suggestions, true).is_empty());

        let events = HashSet::from(["events", "community"]);
        assert!(contextual_semantic_alternatives("events", &events, true).contains(&"workshop"));
        assert!(contextual_semantic_alternatives("events", &events, false).is_empty());
    }
}
