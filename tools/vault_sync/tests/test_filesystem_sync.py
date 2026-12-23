from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.vault_sync.config import MarkdownSyncRoot, VaultConfig
from tools.vault_sync.filesystem_sync import sync_markdown_root


class FilesystemSyncTests(unittest.TestCase):
    def test_sync_markdown_copies_and_deletes_unprotected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            temp = Path(tempdir)
            source = temp / "source"
            vault = temp / "vault"
            (source / "docs").mkdir(parents=True)
            (source / "docs" / "old.md").write_text("# old\n", encoding="utf-8")

            root = MarkdownSyncRoot(
                name="workspace",
                source=source,
                destination=Path("projects"),
                include_extensions=[".md"],
                exclude_dirs={".git"},
                protected_globs=["**/_*_hub.md"],
            )
            first = sync_markdown_root(VaultConfig(vault, temp / "state"), root)
            (source / "docs" / "old.md").unlink()
            (source / "docs" / "a.md").write_text("# A\n", encoding="utf-8")
            result = sync_markdown_root(VaultConfig(vault, temp / "state"), root)
            self.assertEqual(first.copied, 1)
            self.assertEqual(result.copied, 1)
            self.assertEqual(result.deleted, 1)
            self.assertTrue((vault / "projects" / "docs" / "a.md").exists())

    def test_missing_source_preserves_existing_mirror_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            temp = Path(tempdir)
            source = temp / "source"
            source.mkdir()
            (source / "note.md").write_text("# note", encoding="utf-8")
            vault = VaultConfig(temp / "vault", temp / "state")
            root = MarkdownSyncRoot("test", source, Path("mirror"), [".md"], set(), [])
            sync_markdown_root(vault, root)
            manifest = vault.state_dir / "markdown-test.json"
            previous = manifest.read_bytes()
            source.rename(temp / "unavailable")

            with self.assertRaises(FileNotFoundError):
                sync_markdown_root(vault, root)

            self.assertEqual(manifest.read_bytes(), previous)
            self.assertTrue((vault.root / "mirror" / "note.md").is_file())

    def test_vault_nested_below_source_is_not_recopied(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            source = Path(tempdir)
            (source / "note.md").write_text("# note", encoding="utf-8")
            vault = VaultConfig(source / "vault", source / "state")
            root = MarkdownSyncRoot("test", source, Path("mirror"), [".md"], set(), [])
            self.assertEqual(sync_markdown_root(vault, root).copied, 1)
            self.assertEqual(sync_markdown_root(vault, root).copied, 0)
            self.assertEqual(list(vault.root.rglob("*.md")), [vault.root / "mirror" / "note.md"])

    def test_sync_markdown_preserves_protected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            temp = Path(tempdir)
            source = temp / "source"
            vault = temp / "vault"
            source.mkdir(parents=True)
            (vault / "projects").mkdir(parents=True)
            (vault / "projects" / "_main_hub.md").write_text("# hub\n", encoding="utf-8")

            root = MarkdownSyncRoot(
                name="workspace",
                source=source,
                destination=Path("projects"),
                include_extensions=[".md"],
                exclude_dirs=set(),
                protected_globs=["**/_*_hub.md"],
            )
            sync_markdown_root(VaultConfig(vault, temp / "state"), root)
            self.assertTrue((vault / "projects" / "_main_hub.md").exists())

    def test_sync_markdown_skips_files_that_disappear_mid_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            temp = Path(tempdir)
            source = temp / "source"
            vault = temp / "vault"
            source.mkdir(parents=True)
            (source / "note.md").write_text("# Note\n", encoding="utf-8")

            root = MarkdownSyncRoot(
                name="workspace",
                source=source,
                destination=Path("projects"),
                include_extensions=[".md"],
                exclude_dirs=set(),
                protected_globs=[],
            )

            with mock.patch(
                "tools.vault_sync.filesystem_sync.atomic_copy",
                side_effect=FileNotFoundError,
            ):
                result = sync_markdown_root(VaultConfig(vault, temp / "state"), root)

            self.assertEqual(result.copied, 0)
            self.assertEqual(result.skipped, 1)


if __name__ == "__main__":
    unittest.main()
