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

#[test]
fn tdd_045_item9_fresh_machine_creates_data_dir_0700_and_starts_daemon() {
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    let memento_path = PathBuf::from(env!("CARGO_BIN_EXE_memento"));
    let mementod_path = memento_path.with_file_name(if cfg!(windows) {
        "mementod.exe"
    } else {
        "mementod"
    });
    if !mementod_path.is_file() {
        return;
    }

    // Use a short /tmp path on Unix so the Unix socket never hits macOS sun_len limits.
    let stamp = std::process::id();
    let root = if cfg!(windows) {
        std::env::temp_dir().join(format!("m9-cli-{stamp}"))
    } else {
        PathBuf::from(format!("/tmp/m9-cli-{stamp}"))
    };
    let _ = fs::remove_dir_all(&root);
    let fake_home = root.join("home");
    let data_dir = root.join("data"); // intentionally NOT created beforehand!
    fs::create_dir_all(&fake_home).unwrap();

    struct Cleanup(PathBuf, PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Ok(pid_raw) = fs::read_to_string(self.1.join("mementod.pid")) {
                if let Ok(pid) = pid_raw.trim().parse::<i32>() {
                    #[cfg(unix)]
                    let _ = std::process::Command::new("kill")
                        .args(["-TERM", &pid.to_string()])
                        .status();
                    #[cfg(windows)]
                    let _ = std::process::Command::new("taskkill")
                        .args(["/PID", &pid.to_string(), "/F"])
                        .status();
                }
            }
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone(), data_dir.clone());

    let started = Instant::now();
    let out = memento_bin()
        .args(["status", "--json"])
        .env("HOME", &fake_home)
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_HTTP_ADDR", "127.0.0.1:0")
        .env("MEMENTO_EMBED_DISABLE", "1")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "fresh startup must respond quickly, took {:?}",
        elapsed
    );
    assert!(data_dir.is_dir(), "data_dir must be created automatically");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&data_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "data_dir must have mode 0700, got {:o}", mode);
    }
    let status_json: Value = serde_json::from_slice(&out).unwrap();
    assert!(
        status_json.is_object(),
        "status --json must return valid JSON object"
    );
}

#[test]
fn tdd_046_item10_cli_models_status_and_dry_run_json_without_download() {
    let tmp = tempdir().unwrap();
    let empty_models = tmp.path().join("models");
    fs::create_dir_all(&empty_models).unwrap();

    // 1) `memento models status --json` reports bm25_only and estimated size with zero downloads
    let st_out = memento_bin()
        .args(["models", "status", "--json"])
        .env("MEMENTO_DATA_DIR", tmp.path())
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let st: Value = serde_json::from_slice(&st_out).unwrap();
    assert_eq!(st["mode"].as_str(), Some("bm25_only"));
    assert!(st["default_estimated_bytes"].as_u64().unwrap_or(0) > 500_000_000);
    assert!(st["models"].as_array().is_some_and(|a| a.len() >= 4));

    // 2) `memento models download --dry-run --json` emits Plan event with exact size and zero files downloaded
    let dl_out = memento_bin()
        .args(["models", "download", "--dry-run", "--json"])
        .env("MEMENTO_DATA_DIR", tmp.path())
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let first_line = String::from_utf8_lossy(&dl_out)
        .lines()
        .next()
        .unwrap_or("")
        .to_owned();
    let ev: Value = serde_json::from_str(&first_line).unwrap();
    assert_eq!(ev["event"].as_str(), Some("plan"));
    assert_eq!(ev["dry_run"].as_bool(), Some(true));
    assert!(ev["remaining_estimated_bytes"].as_u64().unwrap_or(0) > 500_000_000);
    assert_eq!(fs::read_dir(&empty_models).unwrap().count(), 0);

    // 3) `memento capabilities --json` advertises `models` command
    let cap_out = memento_bin()
        .args(["capabilities", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let cap: Value = serde_json::from_slice(&cap_out).unwrap();
    assert!(cap["commands"]["models"]["subcommands"].is_array());
    assert_eq!(
        cap["features"]["consentModelDownloads"].as_bool(),
        Some(true)
    );
}

#[test]
fn tdd_047_item1_models_download_without_yes_non_tty_emits_plan_exits_nonzero_no_network() {
    use std::net::TcpListener;
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    use std::time::Duration;

    let tmp = tempdir().unwrap();
    let empty_models = tmp.path().join("models");
    fs::create_dir_all(&empty_models).unwrap();

    // Unresponsive local proxy listener that counts any attempted TCP connection
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    let conn_count = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let cc_bg = Arc::clone(&conn_count);
    let stop_bg = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    cc_bg.fetch_add(1, Ordering::SeqCst);
                    drop(stream);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let proxy_url = format!("http://{proxy_addr}");
    let bin = env!("CARGO_BIN_EXE_memento");
    let output = StdCommand::new(bin)
        .args(["models", "download", "--json"])
        .env("MEMENTO_DATA_DIR", tmp.path())
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .env("HTTP_PROXY", &proxy_url)
        .env("HTTPS_PROXY", &proxy_url)
        .env("http_proxy", &proxy_url)
        .env("https_proxy", &proxy_url)
        .stdin(Stdio::null())
        .output()
        .expect("run memento models download --json");

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();

    assert!(
        !output.status.success(),
        "Item 1: `memento models download --json` without --yes and without TTY must exit non-zero"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout.lines().next().unwrap_or("");
    let ev: Value = serde_json::from_str(first_line).unwrap_or_else(|e| {
        panic!("Item 1: stdout must emit valid JSON `plan` event: {e}\nstdout={stdout}")
    });
    assert_eq!(
        ev["event"].as_str(),
        Some("plan"),
        "Item 1: first NDJSON event must be `plan`, got {ev}"
    );
    assert!(
        ev["remaining_estimated_bytes"].as_u64().unwrap_or(0) > 500_000_000,
        "Item 1: plan must report remaining estimated bytes, got {ev}"
    );
    assert_eq!(
        conn_count.load(Ordering::SeqCst),
        0,
        "Item 1: must open ZERO network connections without --yes and without TTY"
    );
    assert_eq!(
        fs::read_dir(&empty_models).unwrap().count(),
        0,
        "Item 1: cache directory must stay completely empty"
    );

    // Contrast: WITH `--yes` against an unresponsive proxy, it DOES attempt to connect
    // (proving the proxy test differentiates with vs without `--yes`).
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    listener2.set_nonblocking(true).unwrap();
    let proxy_addr2 = listener2.local_addr().unwrap();
    let conn_count2 = Arc::new(AtomicUsize::new(0));
    let stop2 = Arc::new(AtomicBool::new(false));
    let cc2 = Arc::clone(&conn_count2);
    let stop2_bg = Arc::clone(&stop2);
    let h2 = std::thread::spawn(move || {
        while !stop2_bg.load(Ordering::Relaxed) {
            match listener2.accept() {
                Ok((stream, _)) => {
                    cc2.fetch_add(1, Ordering::SeqCst);
                    drop(stream);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });
    let proxy_url2 = format!("http://{proxy_addr2}");
    let _out_yes = StdCommand::new(bin)
        .args(["models", "download", "--yes", "--json"])
        .env("MEMENTO_DATA_DIR", tmp.path())
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .env("HTTP_PROXY", &proxy_url2)
        .env("HTTPS_PROXY", &proxy_url2)
        .env("http_proxy", &proxy_url2)
        .env("https_proxy", &proxy_url2)
        .stdin(Stdio::null())
        .output()
        .expect("run memento models download --yes --json");
    stop2.store(true, Ordering::Relaxed);
    let _ = h2.join();
    assert!(
        conn_count2.load(Ordering::SeqCst) >= 1,
        "Item 1: with --yes, download must attempt network connection (differing from no --yes)"
    );
}

#[test]
fn tdd_047_item10_cli_code_search_warns_bm25_only_in_all_three_modes() {
    use std::process::{Command as StdCommand, Stdio};
    use std::time::Duration;

    let tmp = tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    let empty_models = tmp.path().join("empty_models");
    let repo_dir = tmp.path().join("sample_repo");
    fs::create_dir_all(data_dir.join("config")).unwrap();
    fs::create_dir_all(&empty_models).unwrap();
    fs::create_dir_all(repo_dir.join("src")).unwrap();
    fs::write(
        data_dir.join("config").join("daemon.toml"),
        format!(
            "[code]\nworkspace_root = \"{}\"\n",
            tmp.path().display().to_string().replace('\\', "\\\\")
        ),
    )
    .unwrap();
    fs::write(
        repo_dir.join("src/cache.rs"),
        "pub fn compute_ttl_seconds(base: u64) -> u64 { base.clamp(60, 3600) }\n",
    )
    .unwrap();

    // Locate sibling `mementod` binary next to `memento` test binary, or skip daemon spawn if absent
    let memento_path = std::path::PathBuf::from(env!("CARGO_BIN_EXE_memento"));
    let mementod_path = memento_path.with_file_name(if cfg!(windows) {
        "mementod.exe"
    } else {
        "mementod"
    });
    if !mementod_path.is_file() {
        // Fallback: `cargo test -p memento-cli` without prior `mementod` build only verifies binary presence.
        return;
    }

    let daemon = StdCommand::new(&mementod_path)
        .arg("--foreground")
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn isolated mementod");

    struct DaemonGuard(std::process::Child);
    impl Drop for DaemonGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let _guard = DaemonGuard(daemon);

    // Wait for daemon socket readiness
    let mut ready = false;
    for _ in 0..40 {
        let st = StdCommand::new(&memento_path)
            .args(["status", "--json"])
            .env("MEMENTO_DATA_DIR", &data_dir)
            .env("MEMENTO_MODELS_DIR", &empty_models)
            .output();
        if let Ok(o) = st {
            if o.status.success() {
                ready = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(ready, "isolated mementod failed to start");

    let idx = StdCommand::new(&memento_path)
        .args([
            "code",
            "index",
            repo_dir.to_str().unwrap(),
            "--repo",
            "sample",
            "--json",
        ])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_MODELS_DIR", &empty_models)
        .output()
        .expect("index sample repo");
    assert!(
        idx.status.success(),
        "code index failed: {}",
        String::from_utf8_lossy(&idx.stderr)
    );

    let run_check = |label: &str, extra_env: Option<(&str, &str)>| {
        let mut cmd = StdCommand::new(&memento_path);
        cmd.args([
            "code",
            "search",
            "compute_ttl_seconds",
            "--repo",
            "sample",
            "--json",
        ])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_MODELS_DIR", &empty_models);
        if let Some((k, v)) = extra_env {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("run code search");
        assert!(
            out.status.success(),
            "Item 10 ({label}): code search failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        let warnings: Vec<&str> = v["warnings"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| {
                        x.as_str()
                            .or_else(|| x.get("message").and_then(Value::as_str))
                    })
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            warnings.iter().any(|w| w.contains("BM25")),
            "Item 10 ({label}): expected BM25-only warning in response JSON, got warnings={warnings:?}"
        );
        assert!(
            v["warnings"].as_array().is_some_and(|a| a
                .iter()
                .any(|x| x.get("code").and_then(Value::as_str) == Some("bm25_only"))),
            "v0.5.0 P0 ({label}): expected structured warning with code=bm25_only, got {:?}",
            v["warnings"]
        );
    };

    // Case 1: Empty cache
    run_check("empty_cache", None);

    // Populate sentinel cache files so `is_locally_cached()` becomes true on the running daemon;
    // Cases 2 and 3 must STILL emit a BM25-only warning via `MEMENTO_NO_DOWNLOAD=1` / `MEMENTO_BM25_ONLY=1`.
    for (repo_id, rel) in [
        (
            "Qwen/Qwen3-Embedding-0.6B-GGUF",
            "Qwen3-Embedding-0.6B-Q8_0.gguf",
        ),
        ("Qwen/Qwen3-Embedding-0.6B", "tokenizer.json"),
        ("intfloat/multilingual-e5-base", "onnx/model.onnx"),
        ("intfloat/multilingual-e5-base", "tokenizer.json"),
    ] {
        let p = empty_models
            .join(format!("models--{}", repo_id.replace('/', "--")))
            .join("snapshots/test")
            .join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, b"sentinel").unwrap();
    }

    // Case 2: MEMENTO_NO_DOWNLOAD=1 (even with cached models)
    run_check("MEMENTO_NO_DOWNLOAD", Some(("MEMENTO_NO_DOWNLOAD", "1")));
    // Case 3: MEMENTO_BM25_ONLY=1 (even with cached models)
    run_check("MEMENTO_BM25_ONLY", Some(("MEMENTO_BM25_ONLY", "1")));
}

#[test]
fn tdd_0500_cli_capabilities_v1_orphans_hygiene_daemon_toml_and_models_prune() {
    let tmp = tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    let vault_dir = tmp.path().join("vault");
    let models_dir = tmp.path().join("models");
    fs::create_dir_all(data_dir.join("config")).unwrap();
    fs::create_dir_all(&vault_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();

    fs::write(
        vault_dir.join("orphan-note.md"),
        "# Orphan Note\n\nNo links.\n",
    )
    .unwrap();
    fs::write(vault_dir.join("SOUL.md"), "# Soul\n\nSystem file.\n").unwrap();
    fs::write(
        data_dir.join("config").join("daemon.toml"),
        format!(
            "[vault]\nroot = \"{}\"\n",
            vault_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .unwrap();

    // 1) capabilities --json advertises apiVersion=1, query, models.prune, and v0.5.0 features
    let cap_out = memento_bin()
        .args(["capabilities", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let caps: Value = serde_json::from_slice(&cap_out).unwrap();
    assert_eq!(caps["apiVersion"], 1);
    assert_eq!(caps["minClientCompat"], "0.5.0");
    assert_eq!(
        caps["schemaId"],
        "https://memento.arvor.co/schemas/v2/vault-graph.schema.json"
    );
    assert!(caps["commands"].get("query").is_some());
    assert!(caps["commands"]["models"]["subcommands"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s.as_str() == Some("prune")));

    // 2) `memento orphans --json` and `memento hygiene --json` work WITHOUT `--vault` using daemon.toml
    let orphans_out = memento_bin()
        .args(["orphans", "--json"])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let orphans: Value = serde_json::from_slice(&orphans_out).unwrap();
    assert!(orphans
        .as_array()
        .unwrap()
        .iter()
        .any(|id| id.as_str() == Some("orphan-note")));

    let hyg_out = memento_bin()
        .args(["hygiene", "--json"])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let hyg: Value = serde_json::from_slice(&hyg_out).unwrap();
    let hyg_arr = hyg.as_array().unwrap();
    assert!(
        !hyg_arr.iter().any(|s| s["nodeId"]
            .as_str()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("soul")),
        "SOUL.md must be excluded from orphan hygiene suggestions: {hyg}"
    );

    // 3) `memento models prune --dry-run --json` and `--yes --json` clean legacy models
    // Use `Xenova/opus-mt-mul-en` which is legacy/non-default across macOS, Linux, and Windows.
    let legacy = models_dir.join("models--Xenova--opus-mt-mul-en");
    fs::create_dir_all(&legacy).unwrap();
    fs::write(legacy.join("encoder.onnx"), vec![1u8; 2048]).unwrap();

    let dry_out = memento_bin()
        .args(["models", "prune", "--dry-run", "--json"])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_MODELS_DIR", &models_dir)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let dry: Value = serde_json::from_slice(&dry_out).unwrap();
    assert_eq!(dry["dry_run"], true);
    assert!(legacy.exists(), "--dry-run must not delete files");

    let pruned_out = memento_bin()
        .args(["models", "prune", "--yes", "--json"])
        .env("MEMENTO_DATA_DIR", &data_dir)
        .env("MEMENTO_MODELS_DIR", &models_dir)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let pruned: Value = serde_json::from_slice(&pruned_out).unwrap();
    assert_eq!(pruned["dry_run"], false);
    assert!(pruned["freed_bytes"].as_u64().unwrap_or(0) >= 2048);
    assert!(!legacy.exists(), "--yes must remove legacy model cache");
}
