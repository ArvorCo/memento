use assert_cmd::Command;
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use tempfile::tempdir;

#[allow(deprecated)]
fn memento_bin() -> Command {
    Command::cargo_bin("memento").expect("memento binary")
}

#[test]
fn p0_1_cli_max_nodes_truncates_output_but_computes_exact_full_vault_orphans() {
    let dir = tempdir().unwrap();
    // 60 linked notes + 15 orphans = 75 notes total
    for i in 0..60 {
        let next = (i + 1) % 60;
        fs::write(
            dir.path().join(format!("linked-{i:03}.md")),
            format!("# Linked {i}\n\nSee [[linked-{next:03}]].\n"),
        )
        .unwrap();
    }
    for i in 0..15 {
        fs::write(
            dir.path().join(format!("orphan-{i:03}.md")),
            format!("# Orphan {i}\n\nNo links.\n"),
        )
        .unwrap();
    }

    let full_out = memento_bin()
        .args(["graph", "--vault", dir.path().to_str().unwrap(), "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let full: Value = serde_json::from_slice(&full_out).unwrap();
    assert_eq!(full["nodes"].as_array().unwrap().len(), 75);
    assert_eq!(full["orphanNodeIds"].as_array().unwrap().len(), 15);
    assert!(full.get("truncated").is_none());

    let trunc_out = memento_bin()
        .args([
            "graph",
            "--vault",
            dir.path().to_str().unwrap(),
            "--max-nodes",
            "20",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let trunc: Value = serde_json::from_slice(&trunc_out).unwrap();
    assert_eq!(trunc["nodes"].as_array().unwrap().len(), 20);
    assert_eq!(trunc["truncated"], true);
    assert_eq!(trunc["totalNodes"], 75);
    assert_eq!(trunc["totalEdges"], 60);
    assert_eq!(
        trunc["orphanNodeIds"], full["orphanNodeIds"],
        "orphans must match full-vault ground truth even with --max-nodes"
    );
}

#[test]
fn p1_4_cli_no_hygiene_and_cache_equivalence_across_mutations() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("a.md"), "# A\n\n[[b]] #rust\n").unwrap();
    fs::write(dir.path().join("b.md"), "# B\n\n#rust\n").unwrap();
    fs::write(dir.path().join("c.md"), "# C\n\n#rust\n").unwrap();

    let no_hyg_out = memento_bin()
        .args([
            "graph",
            "--vault",
            dir.path().to_str().unwrap(),
            "--no-hygiene",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let no_hyg: Value = serde_json::from_slice(&no_hyg_out).unwrap();
    assert_eq!(no_hyg["hygieneSuggestions"].as_array().unwrap().len(), 0);
    assert_eq!(no_hyg["nodes"].as_array().unwrap().len(), 3);
    assert_eq!(no_hyg["orphanNodeIds"].as_array().unwrap().len(), 1);

    let compare_cached_vs_uncached = |label: &str| {
        let cached_raw = memento_bin()
            .args(["graph", "--vault", dir.path().to_str().unwrap(), "--json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let uncached_raw = memento_bin()
            .args([
                "graph",
                "--vault",
                dir.path().to_str().unwrap(),
                "--no-cache",
                "--json",
            ])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let mut c: Value = serde_json::from_slice(&cached_raw).unwrap();
        let mut u: Value = serde_json::from_slice(&uncached_raw).unwrap();
        c.as_object_mut().unwrap().remove("generatedAt");
        u.as_object_mut().unwrap().remove("generatedAt");
        assert_eq!(c, u, "cached vs uncached mismatch after {label}");
    };

    compare_cached_vs_uncached("initial");

    // Create
    fs::write(dir.path().join("d.md"), "# D\n\n[[c]] #rust\n").unwrap();
    compare_cached_vs_uncached("create");

    // Edit
    fs::write(
        dir.path().join("b.md"),
        "# B Edited\n\n[[a]] #rust #edited\n",
    )
    .unwrap();
    compare_cached_vs_uncached("edit");

    // Rename
    fs::rename(dir.path().join("d.md"), dir.path().join("d-renamed.md")).unwrap();
    compare_cached_vs_uncached("rename");

    // Delete
    fs::remove_file(dir.path().join("c.md")).unwrap();
    compare_cached_vs_uncached("delete");
}

#[test]
fn p3_9_version_bumped_and_capabilities_json_exposed() {
    let ver_out = memento_bin()
        .arg("--version")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let ver_str = String::from_utf8_lossy(&ver_out);
    assert!(
        !ver_str.contains("0.3.0") && !ver_str.contains("0.4.0"),
        "version must be bumped past 0.4.0, got: {ver_str}"
    );
    assert!(
        ver_str.contains('(') && ver_str.contains(')'),
        "version must include git commit hash, got: {ver_str}"
    );

    let cap_out = memento_bin()
        .args(["capabilities", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let caps: Value = serde_json::from_slice(&cap_out).unwrap();
    assert_eq!(caps["schemaVersion"], 2);
    assert_ne!(caps["version"].as_str(), Some("0.3.0"));
    assert_ne!(caps["version"].as_str(), Some("0.4.0"));
    assert!(
        caps["gitCommit"]
            .as_str()
            .is_some_and(|s| s.len() >= 7 && s != "unknown"),
        "capabilities --json must expose gitCommit, got: {}",
        caps["gitCommit"]
    );
    assert!(
        caps["buildVersion"]
            .as_str()
            .is_some_and(|s| s.contains(caps["version"].as_str().unwrap())),
        "capabilities --json must expose buildVersion, got: {}",
        caps["buildVersion"]
    );
    let graph_opts: HashSet<&str> = caps["commands"]["graph"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(graph_opts.contains("--max-nodes"));
    assert!(graph_opts.contains("--no-hygiene"));
    assert!(graph_opts.contains("--no-cache"));
}
