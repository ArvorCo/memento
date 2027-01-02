use super::*;

const MAX_DOCUMENT_PAGE_CHARS: usize = 20_000;

impl MementoManager {
    pub async fn get_document(
        &self,
        request: &DocumentRequest,
    ) -> Result<Option<DocumentResponse>> {
        let max_chars = request.max_chars.clamp(1, MAX_DOCUMENT_PAGE_CHARS);
        let state = self.state.read().await;
        let Some(document) = state
            .documents
            .iter()
            .find(|document| document.source_path == request.source_path)
        else {
            return Ok(None);
        };
        // Large (>= 5 MiB) documents store inline chunk content with `span: None` and leave
        // `canonical_text` empty to avoid doubling RAM. Reconstruct full text on demand from
        // the document's ordered chunks so `get_document` never returns empty for them.
        let reconstructed: Option<String> = if document.canonical_text.is_empty() {
            let mut doc_chunks: Vec<&StoredChunk> = state
                .chunks
                .iter()
                .filter(|ch| ch.doc_id == document.doc_id)
                .collect();
            doc_chunks.sort_by_key(|ch| ch.chunk_index);
            if doc_chunks.is_empty() {
                None
            } else {
                let mut buf = String::new();
                for (idx, ch) in doc_chunks.iter().enumerate() {
                    if idx > 0 {
                        buf.push_str("\n\n");
                    }
                    buf.push_str(&ch.content);
                }
                Some(buf)
            }
        } else {
            None
        };
        let raw_text = reconstructed
            .as_deref()
            .unwrap_or(document.canonical_text.as_str());
        // The whole text is masked, so that a page never starts between a name and its value.
        let text = redact_secrets(raw_text).0;
        let total_chars = text.chars().count();
        let offset_chars = request.offset_chars.min(total_chars);
        let content = text
            .chars()
            .skip(offset_chars)
            .take(max_chars)
            .collect::<String>();
        let returned_chars = content.chars().count();
        let next = offset_chars.saturating_add(returned_chars);
        let has_more = next < total_chars;
        Ok(Some(DocumentResponse {
            source_path: document.source_path.clone(),
            title: document.title.as_deref().map(|t| redact_secrets(t).0),
            content,
            offset_chars,
            returned_chars,
            total_chars,
            has_more,
            next_offset_chars: has_more.then_some(next),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn documents_and_answers_hide_credentials() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("acessos.md");
        fs::write(
            &path,
            "# Acessos\n\nServidor da loja.\n\nsenha: abacaxi2026\n",
        )
        .unwrap();
        let manager = MementoManager::new(temp.path()).unwrap();
        manager
            .import(&ImportRequest {
                source: "file".to_string(),
                path: Some(path.to_string_lossy().to_string()),
            })
            .await
            .unwrap();

        let response = manager
            .query(&QueryRequest {
                query: "senha do servidor da loja".to_string(),
                top_k: 3,
                reference_date: None,
            })
            .await
            .unwrap();
        assert!(response.results[0].content.contains("REDACTED"));
        assert!(!serde_json::to_string(&response)
            .unwrap()
            .contains("abacaxi2026"));

        let mut read = String::new();
        let mut offset_chars = 0;
        while let Some(page) = manager
            .get_document(&DocumentRequest {
                source_path: response.results[0].source_path.clone(),
                offset_chars,
                max_chars: 9,
            })
            .await
            .unwrap()
        {
            read.push_str(&page.content);
            let Some(next) = page.next_offset_chars else {
                break;
            };
            offset_chars = next;
        }
        assert!(read.contains("senha: [REDACTED_SECRET]"), "{read}");
    }

    #[tokio::test]
    async fn document_access_pages_unicode_by_character() {
        let temp = tempfile::tempdir().unwrap();
        let manager = MementoManager::new(temp.path()).unwrap();
        manager
            .import(&ImportRequest {
                source: "file".to_string(),
                path: Some({
                    let path = temp.path().join("unicode.md");
                    fs::write(&path, "# Ação\náβcdef").unwrap();
                    path.to_string_lossy().to_string()
                }),
            })
            .await
            .unwrap();
        let source_path = normalize_path(temp.path().join("unicode.md").to_str().unwrap())
            .to_string_lossy()
            .to_string();

        let response = manager
            .get_document(&DocumentRequest {
                source_path,
                offset_chars: 7,
                max_chars: 3,
            })
            .await
            .unwrap()
            .unwrap();

        assert_eq!(response.content, "áβc");
        assert!(response.has_more);
        assert_eq!(response.next_offset_chars, Some(10));
    }

    #[tokio::test]
    async fn tdd_0500_get_document_reconstructs_large_span_none_documents_from_inline_chunks() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("large_doc.md");
        // Exceed 5 MiB (EXTRA_LARGE_FILE_THRESHOLD_BYTES) so chunks use inline content with span: None
        let mut content = String::with_capacity(5_300_000);
        content.push_str("# Large Document Header\n\nSTART_SENTINEL_ALPHA\n\n");
        let block = "Synthetic paragraph body for large document pagination testing.\n\n";
        while content.len() < 5_260_000 {
            content.push_str(block);
        }
        content.push_str("END_SENTINEL_OMEGA\n");
        fs::write(&path, &content).unwrap();

        let manager = MementoManager::new(temp.path()).unwrap();
        manager
            .import(&ImportRequest {
                source: "file".to_string(),
                path: Some(path.to_string_lossy().to_string()),
            })
            .await
            .unwrap();

        let source_path = normalize_path(path.to_str().unwrap())
            .to_string_lossy()
            .to_string();

        let first = manager
            .get_document(&DocumentRequest {
                source_path: source_path.clone(),
                offset_chars: 0,
                max_chars: 4_000,
            })
            .await
            .unwrap()
            .expect("large document must be readable via get_document");

        assert!(
            first.total_chars > 5_000_000,
            "v0.5.0 P0: >=5 MiB document must report full reconstructed total_chars, got {}",
            first.total_chars
        );
        assert!(
            first.content.contains("START_SENTINEL_ALPHA"),
            "v0.5.0 P0: first page must contain start sentinel, got len={}",
            first.content.len()
        );
        assert!(first.has_more);

        // Read final page to verify tail reconstruction too
        let tail_offset = first.total_chars.saturating_sub(2_000);
        let tail = manager
            .get_document(&DocumentRequest {
                source_path,
                offset_chars: tail_offset,
                max_chars: 4_000,
            })
            .await
            .unwrap()
            .expect("tail page");
        assert!(
            tail.content.contains("END_SENTINEL_OMEGA"),
            "v0.5.0 P0: tail page must contain end sentinel"
        );
    }
}
