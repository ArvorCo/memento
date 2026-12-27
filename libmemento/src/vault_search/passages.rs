//! Passage index for text and document files (`.txt`, `.md`, `.csv`, `.tsv`, `.json`, `.pdf`,
//! `.docx`, `.pptx`, `.xlsx`, `.odt`, `.rtf`, `.html`, `.yaml`, etc.) of code projects.
//!
//! Prose and documents are not code: identifiers do not matter, words are inflected, and one file
//! may mix several languages. Every file is extracted into clean UTF-8 text and split into
//! passages of whole lines, the language of each passage is detected on its own, and the vault
//! schema (accent-preserving, folded, and stemmed fields) is reused, so that a hit always leads
//! back to a file and a line range.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use tantivy::schema::Term;
use tantivy::{IndexWriter, TantivyDocument};

use super::doc_extract::{self, DocFormat};
use super::{create_index, notes, query, Filters, Note, RefreshOptions, VaultIndex};
use crate::lang_stem;
use crate::ops_memory::redact::{redact_secrets, REDACTION_RULE_VERSION};

/// Bump when passages must be rebuilt because their content or fields changed.
const FORMAT_VERSION: u32 = 5;
const META_FILENAME: &str = "texts_meta.json";
/// Larger plain-text files are data dumps (census microdata, training corpora), not texts someone reads.
pub const MAX_TEXT_BYTES: u64 = doc_extract::MAX_TEXT_BYTES;
const MIN_PASSAGE_CHARS: usize = 1_200;
const TARGET_PASSAGE_CHARS: usize = 3_000;
const MAX_PASSAGE_CHARS: usize = 4_500;
const EXCERPT_CHARS: usize = 240;
const MAX_STEM_TOKENS: usize = 1_536;
/// Files are read and committed in batches, so memory stays flat and an interrupted run resumes.
const BATCH_BYTES: u64 = 32 * 1024 * 1024;
const MAX_WORKERS: usize = 4;
const WRITER_HEAP_BYTES: usize = 64 * 1024 * 1024;
const RRF_K: f64 = 60.0;

/// Function words missing from the shared English and Portuguese list.
const MORE_STOPWORDS: &[&str] = &[
    // Spanish
    "al", "como", "con", "cual", "cuando", "cuanto", "del", "donde", "el", "ella", "ellos", "en",
    "entre", "es", "esa", "ese", "eso", "esta", "este", "esto", "fue", "fueron", "ha", "han",
    "hay", "la", "las", "le", "les", "lo", "los", "muy", "ni", "o", "otra", "otro", "para", "pero",
    "por", "porque", "que", "quien", "ser", "sin", "sobre", "son", "su", "sus", "tambien", "un",
    "una", "unas", "unos", "y", "ya", // French
    "au", "aux", "avec", "ce", "ces", "cette", "dans", "des", "du", "elle", "est", "et", "ils",
    "ne", "ou", "par", "pas", "pour", "qui", "sont", "sur", "une", // Italian
    "alla", "che", "ci", "da", "dal", "della", "delle", "di", "gli", "il", "nel", "nella", "non",
    "per", "si", "sono", "uno", // German
    "auf", "das", "dem", "den", "der", "ein", "eine", "einen", "fur", "ist", "mit", "nicht",
    "sich", "sind", "und", "von", "wie", "zu", "zum", "zur",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextStats {
    pub files: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub deleted: usize,
    /// Files above [`MAX_TEXT_BYTES`], reported so that nothing is left out silently.
    pub too_large: usize,
}

impl TextStats {
    fn add(&mut self, other: Self) {
        self.files += other.files;
        self.updated += other.updated;
        self.unchanged += other.unchanged;
        self.deleted += other.deleted;
        self.too_large += other.too_large;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextHit {
    pub repo: String,
    pub file_path: String,
    pub lang: String,
    pub line_start: usize,
    pub line_end: usize,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct TextMeta {
    version: u32,
    #[serde(default)]
    redaction_rule_version: u32,
    repos: BTreeMap<String, RepoTexts>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RepoTexts {
    root: String,
    fingerprints: HashMap<String, String>,
}

struct PendingText {
    repo: String,
    rel: String,
    file: PathBuf,
    stamp: String,
    mtime: i64,
    size: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Passage {
    line_start: usize,
    line_end: usize,
    text: String,
}

/// Texts of every indexed project, kept beside the code index.
pub struct TextIndex {
    dir: PathBuf,
    skip_dirs: &'static [&'static str],
    opened: RwLock<Option<Arc<VaultIndex>>>,
    writing: Mutex<()>,
}

impl TextIndex {
    pub fn new(dir: PathBuf, skip_dirs: &'static [&'static str]) -> Self {
        Self {
            dir,
            skip_dirs,
            opened: RwLock::new(None),
            writing: Mutex::new(()),
        }
    }

    /// Bring the texts of `repos` up to date. With `workspace`, projects that no longer exist
    /// under that directory are dropped as well.
    pub fn refresh(
        &self,
        repos: &[(String, PathBuf)],
        workspace: Option<&Path>,
    ) -> Result<TextStats> {
        let _writing = self
            .writing
            .lock()
            .map_err(|_| anyhow!("text index writer lock poisoned"))?;
        let mut meta = self.load_meta()?;
        let mut stats = TextStats::default();
        let mut pending = Vec::new();
        let mut removed = Vec::new();

        for (repo, root) in repos {
            let previous = meta.repos.entry(repo.clone()).or_default();
            previous.root = root.display().to_string();
            let scan = scan_texts(repo, root, previous, self.skip_dirs)?;
            stats.add(scan.stats);
            pending.extend(scan.pending);
            for rel in scan.deleted {
                previous.fingerprints.remove(&rel);
                removed.push(format!("{repo}/{rel}"));
            }
        }
        if let Some(workspace) = workspace {
            let current: HashSet<&str> = repos.iter().map(|(name, _)| name.as_str()).collect();
            meta.repos.retain(|repo, texts| {
                let gone = !current.contains(repo.as_str())
                    && Path::new(&texts.root).parent() == Some(workspace);
                if gone {
                    stats.deleted += texts.fingerprints.len();
                    removed.extend(texts.fingerprints.keys().map(|rel| format!("{repo}/{rel}")));
                }
                !gone
            });
        }
        meta.repos.retain(|repo, texts| {
            !texts.fingerprints.is_empty() || pending.iter().any(|item| &item.repo == repo)
        });
        if pending.is_empty() && removed.is_empty() {
            if let Ok(index) = VaultIndex::open(&self.dir) {
                let _ = index.garbage_collect_stale_files(std::time::Duration::from_secs(60));
            }
            return Ok(stats);
        }

        let index = self.open_for_writing()?;
        let mut writer: IndexWriter = index.index.writer_with_num_threads(2, WRITER_HEAP_BYTES)?;
        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
        for path in &removed {
            writer.delete_term(Term::from_field_text(index.fields.path_exact, path));
        }
        for batch in batches(pending) {
            for (item, passages) in read_batch(batch)? {
                let path = format!("{}/{}", item.repo, item.rel);
                writer.delete_term(Term::from_field_text(index.fields.path_exact, &path));
                for passage in &passages {
                    writer.add_document(passage_doc(&index, &item, &path, passage))?;
                }
                if let Some(texts) = meta.repos.get_mut(&item.repo) {
                    texts.fingerprints.insert(item.rel, item.stamp);
                }
            }
            writer.commit()?;
            self.save_meta(&meta)?;
            // A first run over a large workspace is searchable from its first batch on.
            index.reload()?;
        }
        writer.commit()?;
        writer.wait_merging_threads()?;
        self.save_meta(&meta)?;
        index.reload()?;
        let _ = index.garbage_collect_stale_files(std::time::Duration::from_secs(60));
        Ok(stats)
    }

    /// Rank passages for one or more wordings of the same question (the original and, for example,
    /// its translation). At most one passage per file is returned, and repeated copies are merged.
    ///
    /// A passage must contain every content word. `relaxed` also accepts passages with half of them
    /// and tolerates typos, for searches that ask for texts and nothing else.
    pub fn search(
        &self,
        wordings: &[&str],
        repo: Option<&str>,
        limit: usize,
        relaxed: bool,
    ) -> Result<Vec<TextHit>> {
        let Some(index) = self.open()? else {
            return Ok(Vec::new());
        };
        let pool = (limit * 8).clamp(24, 200);
        let mut notes: Vec<(f64, Note)> = Vec::new();
        let mut position: HashMap<(String, usize), usize> = HashMap::new();
        for wording in wordings {
            let ranked = index.search_passages(wording, repo, pool, relaxed)?;
            for (rank, note) in ranked.into_iter().enumerate() {
                let gain = 1.0 / (RRF_K + rank as f64);
                let key = (note.path.clone(), note.lines.0);
                if let Some(&at) = position.get(&key) {
                    notes[at].0 += gain;
                } else {
                    position.insert(key, notes.len());
                    notes.push((gain, note));
                }
            }
        }
        notes.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| {
                    b.1.score
                        .unwrap_or(0.0)
                        .total_cmp(&a.1.score.unwrap_or(0.0))
                })
                .then_with(|| a.1.path.cmp(&b.1.path))
        });

        let mut files = HashSet::new();
        let mut copies = HashSet::new();
        let mut page: Vec<Note> = notes
            .into_iter()
            .map(|(_, note)| note)
            .filter(|note| files.insert(note.path.clone()) && copies.insert(note.excerpt.clone()))
            .take(limit)
            .collect();
        index.excerpts(&mut page)?;
        Ok(page.into_iter().map(to_hit).collect())
    }

    /// Number of passages currently searchable.
    pub fn passages(&self) -> Result<usize> {
        self.open()?.map_or(Ok(0), |index| index.total_docs())
    }

    fn open(&self) -> Result<Option<Arc<VaultIndex>>> {
        if let Some(index) = self.cached()? {
            return Ok(Some(index));
        }
        if !self.dir.join("meta.json").is_file() || self.load_meta()?.repos.is_empty() {
            return Ok(None);
        }
        let index = Arc::new(VaultIndex::open(&self.dir)?);
        self.keep(Some(Arc::clone(&index)))?;
        Ok(Some(index))
    }

    fn open_for_writing(&self) -> Result<Arc<VaultIndex>> {
        if let Some(index) = self.cached()? {
            return Ok(index);
        }
        if !self.dir.join("meta.json").is_file() {
            fs::create_dir_all(&self.dir)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700));
            }
            create_index(&self.dir, true)?;
        }
        let index = Arc::new(VaultIndex::open(&self.dir)?);
        self.keep(Some(Arc::clone(&index)))?;
        Ok(index)
    }

    fn cached(&self) -> Result<Option<Arc<VaultIndex>>> {
        Ok(self
            .opened
            .read()
            .map_err(|_| anyhow!("text index lock poisoned"))?
            .clone())
    }

    fn keep(&self, index: Option<Arc<VaultIndex>>) -> Result<()> {
        *self
            .opened
            .write()
            .map_err(|_| anyhow!("text index lock poisoned"))? = index;
        Ok(())
    }

    /// Read what is indexed. An index written by another format version is discarded: it only holds
    /// copies of files that are still on disk.
    fn load_meta(&self) -> Result<TextMeta> {
        let path = self.dir.join(META_FILENAME);
        let stored = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TextMeta>(&bytes).ok())
            .filter(|meta| {
                meta.version == FORMAT_VERSION
                    && meta.redaction_rule_version == REDACTION_RULE_VERSION
            });
        if let Some(meta) = stored {
            return Ok(meta);
        }
        if self.dir.is_dir() {
            self.keep(None)?;
            fs::remove_dir_all(&self.dir).context("discard outdated text index")?;
        }
        Ok(TextMeta {
            version: FORMAT_VERSION,
            redaction_rule_version: REDACTION_RULE_VERSION,
            repos: BTreeMap::new(),
        })
    }

    fn save_meta(&self, meta: &TextMeta) -> Result<()> {
        let tmp = self.dir.join(".texts_meta.json.tmp");
        fs::write(&tmp, serde_json::to_vec(meta)?)?;
        fs::rename(&tmp, self.dir.join(META_FILENAME))?;
        Ok(())
    }
}

impl VaultIndex {
    fn search_passages(
        &self,
        question: &str,
        repo: Option<&str>,
        limit: usize,
        relaxed: bool,
    ) -> Result<Vec<Note>> {
        let parsed = query::Terms::parse(question);
        let mut terms = parsed.without_stopwords().unwrap_or(parsed);
        if terms.0.iter().any(|term| !is_extra_stopword(term)) {
            terms.0.retain(|term| !is_extra_stopword(term));
        }
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let filters = Filters {
            dir: repo,
            ..Filters::default()
        };
        let filter_clauses = self.build_filter_clauses(&searcher, &filters, None)?;
        let mut attempts = vec![(terms.0.len(), false)];
        if relaxed {
            attempts.push((terms.0.len(), true));
            if terms.0.len() > 2 {
                attempts.push((terms.0.len().div_ceil(2), false));
            }
        }
        for (required, fuzzy) in attempts {
            let query = self.build_query_requiring(&searcher, &terms, fuzzy, required);
            let page = self.execute_query_paged(
                &searcher,
                Some(query),
                &filter_clauses,
                None,
                0,
                Some(limit),
                false,
            )?;
            if !page.notes.is_empty() {
                return Ok(page.notes);
            }
        }
        Ok(Vec::new())
    }
}

fn is_extra_stopword(term: &query::TermItem) -> bool {
    !term.phrase && MORE_STOPWORDS.contains(&term.folded.as_str())
}

fn to_hit(note: Note) -> TextHit {
    let (repo, file_path) = note
        .path
        .split_once('/')
        .unwrap_or((note.dir.as_str(), note.path.as_str()));
    let snippet = note.body_match.as_deref().unwrap_or(&note.excerpt);
    TextHit {
        repo: repo.to_owned(),
        file_path: file_path.to_owned(),
        lang: note.lang.clone(),
        line_start: note.lines.0,
        line_end: note.lines.1,
        snippet: snippet.split_whitespace().collect::<Vec<_>>().join(" "),
        score: note.score.unwrap_or(0.0),
    }
}

struct TextScan {
    stats: TextStats,
    pending: Vec<PendingText>,
    deleted: Vec<String>,
}

fn scan_texts(
    repo: &str,
    root: &Path,
    previous: &RepoTexts,
    skip_dirs: &[&str],
) -> Result<TextScan> {
    let filter = notes::VaultFilter::from_root(root, &RefreshOptions::smart_vault())?;
    let mut stats = TextStats::default();
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    let mut complete = true;
    let walk = walkdir::WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            let skipped = entry.depth() > 0
                && entry.file_type().is_dir()
                && (entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| skip_dirs.contains(&name))
                    || entry.path().join("pyvenv.cfg").is_file());
            !skipped && filter.allow_entry(root, entry)
        });
    for entry in walk {
        let Ok(entry) = entry else {
            // A directory that cannot be read now must not look like a deleted one.
            complete = false;
            continue;
        };
        let Some(fmt) = entry
            .file_type()
            .is_file()
            .then(|| DocFormat::from_path(entry.path()))
            .flatten()
        else {
            continue;
        };
        let (Ok(rel), Ok(meta)) = (notes::relative(root, entry.path()), entry.metadata()) else {
            complete = false;
            continue;
        };
        if meta.len() == 0 {
            continue;
        }
        if meta.len() > fmt.max_bytes() {
            stats.too_large += 1;
            continue;
        }
        stats.files += 1;
        let stamp = notes::fingerprint(&meta)?;
        if previous.fingerprints.get(&rel) == Some(&stamp) {
            stats.unchanged += 1;
        } else {
            stats.updated += 1;
            pending.push(PendingText {
                repo: repo.to_owned(),
                rel: rel.clone(),
                file: entry.path().to_path_buf(),
                stamp,
                mtime: notes::mtime(&meta)?,
                size: meta.len(),
            });
        }
        seen.insert(rel);
    }
    let deleted: Vec<String> = if complete {
        previous
            .fingerprints
            .keys()
            .filter(|rel| !seen.contains(*rel))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    stats.deleted = deleted.len();
    Ok(TextScan {
        stats,
        pending,
        deleted,
    })
}

fn batches(pending: Vec<PendingText>) -> Vec<Vec<PendingText>> {
    let mut out: Vec<Vec<PendingText>> = Vec::new();
    let mut size = u64::MAX;
    for item in pending {
        if size.saturating_add(item.size) > BATCH_BYTES {
            out.push(Vec::new());
            size = 0;
        }
        size += item.size;
        if let Some(batch) = out.last_mut() {
            batch.push(item);
        }
    }
    out
}

type ReadText = (PendingText, Vec<Passage>);

fn read_batch(batch: Vec<PendingText>) -> Result<Vec<ReadText>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |cores| cores.get().min(MAX_WORKERS))
        .min(batch.len().max(1));
    let mut shares: Vec<Vec<PendingText>> = (0..workers).map(|_| Vec::new()).collect();
    for (at, item) in batch.into_iter().enumerate() {
        shares[at % workers].push(item);
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = shares
            .into_iter()
            .map(|share| {
                scope.spawn(move || {
                    share
                        .into_iter()
                        .filter_map(|item| {
                            // A file that vanished or cannot be read is tried again next time.
                            let bytes = fs::read(&item.file).ok()?;
                            let extracted = std::panic::catch_unwind(|| {
                                doc_extract::extract_document_text(&item.file, &bytes)
                            })
                            .ok()
                            .flatten();
                            let passages = extracted
                                .map(|text| split_passages(&redact_secrets(&text).0))
                                .unwrap_or_default();
                            Some((item, passages))
                        })
                        .collect::<Vec<ReadText>>()
                })
            })
            .collect();
        let mut out = Vec::new();
        for handle in handles {
            out.extend(
                handle
                    .join()
                    .map_err(|_| anyhow!("text reader thread panicked"))?,
            );
        }
        Ok(out)
    })
}

fn passage_doc(
    index: &VaultIndex,
    item: &PendingText,
    path: &str,
    passage: &Passage,
) -> TantivyDocument {
    let fields = &index.fields;
    let title = Path::new(&item.rel)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(&item.rel);
    let subdir = path
        .match_indices('/')
        .nth(1)
        .map_or(path, |(second, _)| &path[..second]);
    let excerpt: String = passage
        .text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(EXCERPT_CHARS)
        .collect();
    let lang = lang_stem::detect_dominant_language(&passage.text);

    let mut doc = TantivyDocument::new();
    doc.add_text(fields.path_exact, path);
    doc.add_text(fields.path_ci, path.to_lowercase());
    doc.add_text(fields.path_text, path);
    doc.add_text(fields.title, title);
    doc.add_text(fields.title_ci, title.to_lowercase());
    doc.add_text(fields.body, &passage.text);
    doc.add_text(fields.excerpt, excerpt);
    doc.add_text(fields.dir_ci, item.repo.to_lowercase());
    doc.add_text(fields.dir_exact, &item.repo);
    doc.add_text(fields.subdir_ci, subdir.to_lowercase());
    doc.add_text(fields.subdir_exact, subdir);
    let ext = Path::new(&item.rel)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "txt".to_owned());
    doc.add_text(fields.ext_ci, &ext);
    doc.add_i64(fields.mtime, item.mtime);
    doc.add_i64(fields.links_count, 0);
    doc.add_i64(fields.size, item.size as i64);
    if let Some(field) = fields.unfolded_copy {
        doc.add_text(field, lang_stem::normalize_unfolded(&passage.text));
    }
    if let Some(field) = fields.stemmed_copy {
        doc.add_text(
            field,
            lang_stem::build_stemmed_copy_field(&passage.text, Some(lang), false, MAX_STEM_TOKENS),
        );
    }
    if let Some(passage_fields) = fields.passage {
        doc.add_text(passage_fields.lang, lang.label());
        doc.add_i64(passage_fields.line_start, passage.line_start as i64);
        doc.add_i64(passage_fields.line_end, passage.line_end as i64);
    }
    doc
}

/// Split a text into passages of whole lines, preferably at a paragraph, heading, or rule.
fn split_passages(content: &str) -> Vec<Passage> {
    let mut splitter = Splitter::default();
    for (at, line) in content.lines().enumerate() {
        splitter.push(at + 1, line.trim_end());
    }
    splitter.close();
    splitter.passages
}

#[derive(Default)]
struct Splitter {
    passages: Vec<Passage>,
    text: String,
    chars: usize,
    line_start: usize,
    line_end: usize,
}

impl Splitter {
    fn push(&mut self, number: usize, line: &str) {
        if line.trim().is_empty() {
            if self.chars >= TARGET_PASSAGE_CHARS {
                self.close();
            } else if !self.text.is_empty() {
                self.text.push('\n');
            }
            return;
        }
        let length = line.chars().count();
        if (self.chars >= MIN_PASSAGE_CHARS && starts_section(line))
            || (self.chars > 0 && self.chars + length > MAX_PASSAGE_CHARS)
        {
            self.close();
        }
        if length <= MAX_PASSAGE_CHARS {
            self.append(number, line, length);
            return;
        }
        // A file without line breaks is cut between words; the pieces share the line number.
        let mut piece = String::new();
        let mut size = 0;
        for word in line.split_inclusive(char::is_whitespace) {
            let word_size = word.chars().count();
            if size > 0 && size + word_size > TARGET_PASSAGE_CHARS {
                self.append(number, piece.trim_end(), size);
                self.close();
                piece.clear();
                size = 0;
            }
            piece.push_str(word);
            size += word_size;
        }
        self.append(number, piece.trim_end(), size);
    }

    fn append(&mut self, number: usize, line: &str, length: usize) {
        if self.chars == 0 {
            self.line_start = number;
        }
        self.text.push_str(line);
        self.text.push('\n');
        self.chars += length;
        self.line_end = number;
    }

    fn close(&mut self) {
        let text = std::mem::take(&mut self.text);
        self.chars = 0;
        if text.chars().any(char::is_alphanumeric) {
            self.passages.push(Passage {
                line_start: self.line_start,
                line_end: self.line_end,
                text: text.trim_end().to_owned(),
            });
        }
    }
}

fn starts_section(line: &str) -> bool {
    let line = line.trim();
    let is_rule = line.chars().count() >= 3
        && line
            .chars()
            .all(|ch| matches!(ch, '-' | '=' | '*' | '_' | '#' | '~'));
    let after_marks = line.trim_start_matches('#');
    is_rule || (after_marks.len() < line.len() && after_marks.starts_with(' '))
}

#[cfg(test)]
mod tests {
    use super::doc_extract::decode_text;
    use super::*;
    use tempfile::tempdir;

    const PT: &str = "Hoje de manhã, a Polícia Civil prendeu quinze suspeitos em oito estados. \
        As prisões foram decretadas pela Justiça depois das investigações sobre os atentados.";
    const ES: &str = "Los fiscales sitúan el presunto acuerdo criminal en 2005, cuando ocupaba el \
        cargo de ministro del Interior. Las investigaciones siguen abiertas en Francia.";
    const EN: &str =
        "The senators were debating the new sanctions while the markets kept falling. \
        Several lawmakers said the negotiations would resume next week in Geneva.";

    fn project(files: &[(&str, &[u8])]) -> Result<tempfile::TempDir> {
        let dir = tempdir()?;
        for (rel, bytes) in files {
            let path = dir.path().join(rel);
            fs::create_dir_all(path.parent().context("parent")?)?;
            fs::write(path, bytes)?;
        }
        Ok(dir)
    }

    fn indexed(
        files: &[(&str, &[u8])],
    ) -> Result<(TextIndex, tempfile::TempDir, tempfile::TempDir)> {
        let root = project(files)?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &["logs"]);
        index.refresh(&[("radio".to_owned(), root.path().to_path_buf())], None)?;
        Ok((index, root, store))
    }

    fn found(index: &TextIndex, question: &str) -> Result<Vec<String>> {
        let hits = index.search(&[question], None, 5, false)?;
        Ok(hits.into_iter().map(|hit| hit.file_path).collect())
    }

    #[test]
    fn each_passage_is_stemmed_in_its_own_language() -> Result<()> {
        let filler = |text: &str| format!("{text}\n\n").repeat(24);
        let mixed = [filler(PT), filler(ES), filler(EN)].join("----\n");
        let (index, _root, _store) = indexed(&[("originais/mundo.txt", mixed.as_bytes())])?;
        assert!(index.passages()? >= 3);
        for (question, lang) in [
            ("prisão decretada", "pt"),
            ("fiscal francés acuerdos criminales", "es"),
            ("senator debated sanction", "en"),
        ] {
            let hits = index.search(&[question], None, 5, true)?;
            let hit = hits.first().with_context(|| question.to_owned())?;
            assert_eq!(hit.lang, lang, "{question}");
            assert!(hit.line_start >= 1 && hit.line_end >= hit.line_start);
        }
        Ok(())
    }

    #[test]
    fn accents_and_inflection_do_not_matter() -> Result<()> {
        let (index, _root, _store) = indexed(&[("roteiro1.txt", PT.as_bytes())])?;
        for question in [
            "prisões",
            "prisoes",
            "prisão",
            "policia civil",
            "investigação do atentado",
        ] {
            assert_eq!(found(&index, question)?, ["roteiro1.txt"], "{question}");
        }
        assert!(found(&index, "polícia federal")?.is_empty());
        Ok(())
    }

    #[test]
    fn follows_changes_and_deletions() -> Result<()> {
        let (index, root, _store) = indexed(&[
            ("a.txt", PT.as_bytes()),
            ("logs/run.txt", "polícia no log".as_bytes()),
        ])?;
        let repos = [("radio".to_owned(), root.path().to_path_buf())];
        let again = index.refresh(&repos, None)?;
        assert_eq!((again.files, again.unchanged, again.updated), (1, 1, 0));

        fs::write(root.path().join("a.txt"), EN)?;
        fs::write(root.path().join("b.txt"), ES)?;
        let changed = index.refresh(&repos, None)?;
        assert_eq!((changed.updated, changed.deleted), (2, 0));
        assert!(found(&index, "polícia")?.is_empty());
        assert_eq!(found(&index, "sanctions")?, ["a.txt"]);

        fs::remove_file(root.path().join("a.txt"))?;
        assert_eq!(index.refresh(&repos, None)?.deleted, 1);
        assert!(found(&index, "sanctions")?.is_empty());
        assert_eq!(found(&index, "fiscales")?, ["b.txt"]);
        Ok(())
    }

    #[test]
    fn a_project_removed_from_the_workspace_is_dropped() -> Result<()> {
        let workspace = project(&[("um/a.txt", PT.as_bytes()), ("dois/b.txt", PT.as_bytes())])?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        let repo = |name: &str| (name.to_owned(), workspace.path().join(name));
        index.refresh(&[repo("um"), repo("dois")], Some(workspace.path()))?;
        fs::remove_dir_all(workspace.path().join("dois"))?;
        let stats = index.refresh(&[repo("um")], Some(workspace.path()))?;
        assert_eq!(stats.deleted, 1);
        let hits = index.search(&["polícia"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].repo, "um");
        Ok(())
    }

    #[test]
    fn copies_are_merged_and_projects_can_be_filtered() -> Result<()> {
        let (index, root, _store) =
            indexed(&[("a.txt", PT.as_bytes()), ("bak/a.txt", PT.as_bytes())])?;
        assert_eq!(found(&index, "polícia civil")?.len(), 1);
        let other = project(&[("c.txt", EN.as_bytes())])?;
        let repos = [
            ("radio".to_owned(), root.path().to_path_buf()),
            ("Outro".to_owned(), other.path().to_path_buf()),
        ];
        index.refresh(&repos, None)?;
        assert!(index
            .search(&["polícia"], Some("outro"), 5, false)?
            .is_empty());
        assert_eq!(
            index.search(&["senators"], Some("outro"), 5, false)?.len(),
            1
        );
        Ok(())
    }

    #[test]
    fn a_translated_wording_reaches_texts_in_the_other_language() -> Result<()> {
        let (index, _root, _store) =
            indexed(&[("pt.txt", PT.as_bytes()), ("en.txt", EN.as_bytes())])?;
        let hits = index.search(&["novas sanções", "new sanctions"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "en.txt");
        Ok(())
    }

    #[test]
    fn only_searches_for_texts_are_relaxed() -> Result<()> {
        let (index, _root, _store) = indexed(&[("a.txt", PT.as_bytes())])?;
        let question = "polícia prendeu suspeitos ontem";
        assert!(index.search(&[question], None, 5, false)?.is_empty());
        assert_eq!(index.search(&[question], None, 5, true)?.len(), 1);
        assert_eq!(index.search(&["investigassões"], None, 5, true)?.len(), 1);
        Ok(())
    }

    #[test]
    fn secrets_are_masked_and_private_or_binary_files_skipped() -> Result<()> {
        let secret = format!("chave do painel: sk-{}", "a1B2c3D4e5F6g7H8i9J0".repeat(2));
        let (index, _root, _store) = indexed(&[
            ("notas.txt", secret.as_bytes()),
            ("credentials.txt", b"painel confidencial"),
            ("dump.txt", b"painel\0\x01\x02"),
        ])?;
        let hits = index.search(&["painel"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "notas.txt");
        assert!(!hits[0].snippet.contains("a1B2c3D4"), "{}", hits[0].snippet);
        Ok(())
    }

    #[test]
    fn decodes_the_encodings_found_in_old_files() {
        assert_eq!(decode_text("ação".as_bytes()).as_deref(), Some("ação"));
        assert_eq!(decode_text(b"\xEF\xBB\xBFa").as_deref(), Some("a"));
        assert_eq!(
            decode_text(b"a\xE7\xE3o \x93sim\x94").as_deref(),
            Some("ação “sim”")
        );
        assert_eq!(decode_text(b"\xFF\xFEa\0\xE7\0").as_deref(), Some("aç"));
        assert_eq!(decode_text(b"a\0b"), None);
    }

    #[test]
    fn a_damaged_utf8_file_keeps_its_accents() {
        let mut bytes = "ação e reação".as_bytes().to_vec();
        bytes.push(0xC3);
        assert!(decode_text(&bytes).is_some_and(|text| text.starts_with("ação e reação")));
    }

    #[test]
    fn passages_keep_line_numbers_and_break_at_sections() {
        let paragraph = "palavra ".repeat(100);
        let content = format!("{paragraph}\n{paragraph}\n====\n{paragraph}\n");
        let passages = split_passages(&content);
        let lines: Vec<_> = passages
            .iter()
            .map(|p| (p.line_start, p.line_end))
            .collect();
        assert_eq!(lines, [(1, 2), (3, 4)]);
    }

    #[test]
    fn a_file_without_line_breaks_is_still_split() {
        let passages = split_passages(&"palavra ".repeat(2_000));
        assert!(passages.len() >= 5);
        assert!(passages
            .iter()
            .all(|p| p.text.chars().count() <= MAX_PASSAGE_CHARS && p.line_start == 1));
        let words: usize = passages
            .iter()
            .map(|p| p.text.split_whitespace().count())
            .sum();
        assert_eq!(words, 2_000);
    }

    #[test]
    fn data_dumps_are_counted_but_not_indexed() -> Result<()> {
        let root = project(&[("a.txt", PT.as_bytes())])?;
        let dump = "0123456789 ".repeat(MAX_TEXT_BYTES as usize / 11 + 1);
        fs::write(root.path().join("microdados.txt"), dump)?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        let stats = index.refresh(&[("dados".to_owned(), root.path().to_path_buf())], None)?;
        assert_eq!((stats.files, stats.too_large), (1, 1));
        Ok(())
    }

    #[test]
    fn indexes_multiformat_project_documents_csv_json_md_pptx_docx_xlsx_rtf() -> Result<()> {
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;
        use zip::ZipWriter;

        let make_zip = |entries: &[(&str, &str)]| -> Vec<u8> {
            let mut buf = Cursor::new(Vec::new());
            {
                let mut zw = ZipWriter::new(&mut buf);
                let opts = SimpleFileOptions::default();
                for (name, content) in entries {
                    zw.start_file(*name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        let pptx = make_zip(&[(
            "ppt/slides/slide1.xml",
            r#"<p:sld><a:p><a:t>Apresentação sobre inflação energética no Mercosul</a:t></a:p></p:sld>"#,
        )]);
        let docx = make_zip(&[(
            "word/document.xml",
            r#"<w:document><w:body><w:p><w:r><w:t>Parecer jurídico sobre licitação ferroviária</w:t></w:r></w:p></w:body></w:document>"#,
        )]);
        let xlsx = make_zip(&[
            (
                "xl/sharedStrings.xml",
                r#"<sst><si><t>Indicador</t></si><si><t>Superávit primário estadual</t></si></sst>"#,
            ),
            (
                "xl/workbook.xml",
                r#"<workbook><sheets><sheet name="Fiscal" sheetId="1"/></sheets></workbook>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row></sheetData></worksheet>"#,
            ),
        ]);
        let rtf = br#"{\rtf1\ansi Cl\'e1usula de confidencialidade banc\'e1ria}"#;

        let (index, _root, _store) = indexed(&[
            ("edicoes/730/roteiro.txt", PT.as_bytes()),
            (
                "edicoes/730/brief.md",
                "# Pauta\nAnálise tributária da reforma\n".as_bytes(),
            ),
            (
                "merge/mundo.json",
                r#"[{"secao":"Giro LATAM","titulo":"Brigada médica retorna de Guatemala"}]"#
                    .as_bytes(),
            ),
            (
                "dados/votos.csv",
                "Municipio,Candidato,Votos\nCampinas,Albuquerque,48200\n".as_bytes(),
            ),
            ("edicoes/391/economia.pptx", &pptx),
            ("contratos/parecer.docx", &docx),
            ("planilhas/fiscal.xlsx", &xlsx),
            ("notas/clausula.rtf", rtf),
            (
                "package-lock.json",
                br#"{"name":"ignored-lockfile-token-xyz"}"#,
            ),
        ])?;

        assert_eq!(
            found(&index, "reforma tributária")?,
            ["edicoes/730/brief.md"]
        );
        assert_eq!(
            found(&index, "brigada médica Guatemala")?,
            ["merge/mundo.json"]
        );
        assert_eq!(found(&index, "Campinas Albuquerque")?, ["dados/votos.csv"]);
        assert_eq!(
            found(&index, "inflação energética Mercosul")?,
            ["edicoes/391/economia.pptx"]
        );
        assert_eq!(
            found(&index, "licitação ferroviária")?,
            ["contratos/parecer.docx"]
        );
        assert_eq!(
            found(&index, "superávit primário estadual")?,
            ["planilhas/fiscal.xlsx"]
        );
        assert_eq!(
            found(&index, "confidencialidade bancária")?,
            ["notas/clausula.rtf"]
        );
        assert!(found(&index, "ignored-lockfile-token-xyz")?.is_empty());
        Ok(())
    }
}
