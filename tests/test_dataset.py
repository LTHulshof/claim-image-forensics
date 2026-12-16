import pytest

from evaluation import dataset


def test_scan_categories_masks_and_labels(dataset_tree):
    result = dataset.scan(dataset_tree)
    by_name = {e.path.name: e for e in result.entries}
    assert len(result.entries) == 8 and result.missing == []
    assert by_name["e1.png"].mask_path.name == "e1.png"
    assert by_name["e3.png"].mask_path is None
    assert by_name["e1.png"].manipulation_type == "inpaint-added-dent"   # relative path key
    assert by_name["e2.png"].manipulation_type == "exaggerated-scratch"  # basename key
    assert by_name["o1.png"].manipulation_type == "original"            # default = category
    assert by_name["s1.png"].label == 1 and by_name["b1.png"].label == 0
    assert result.notes == ["1 of 3 edited images have no mask"]


def test_missing_folders_are_reported_not_errors(tmp_path):
    (tmp_path / "synthetic").mkdir()
    result = dataset.scan(tmp_path)
    assert set(result.missing) == {"original", "edited", "benign", "masks"}
    assert result.entries == []


def test_hidden_and_unsupported_files_ignored(tmp_path):
    folder = tmp_path / "original"
    folder.mkdir()
    (folder / ".DS_Store").write_bytes(b"")
    (folder / "notes.txt").write_text("x")
    assert dataset.scan(tmp_path).entries == []


def test_masks_only_attached_to_edited(dataset_tree):
    (dataset_tree / "masks" / "o1.png").write_bytes((dataset_tree / "masks" / "e1.png").read_bytes())
    entries = {e.path.name: e for e in dataset.scan(dataset_tree).entries}
    assert entries["o1.png"].mask_path is None


def test_bad_labels_file(dataset_tree):
    (dataset_tree / "labels.csv").write_text("name,type\nx,y\n")
    with pytest.raises(ValueError, match="filename, manipulation_type"):
        dataset.scan(dataset_tree)


def test_missing_root():
    with pytest.raises(FileNotFoundError):
        dataset.scan("/nonexistent/dataset")
