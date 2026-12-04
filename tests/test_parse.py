def test_counts(synth):
    assert synth["meta"]["n_failed"] == 0
    assert len(synth["slides"]) == 32
    assert len({s.deck_id for s in synth["slides"]}) == 4


def test_notes_included(synth):
    s = synth["by_id"]["acmebox-mini#s005"]
    assert "14 份" in s.notes


def test_group_shape_text(synth):
    assert "每日 02:00" in synth["by_id"]["acmebox-mini#s005"].body


def test_hidden_flag(synth):
    assert synth["by_id"]["acmebox-mini#s004"].hidden
    assert synth["by_id"]["acmebox-pro#s005"].hidden
    assert not synth["by_id"]["acmebox-mini#s003"].hidden


def test_merged_table_markdown(synth):
    t = synth["by_id"]["acmebox-mini#s002"].tables[0]
    lines = t.splitlines()
    assert lines[0].startswith("| AcmeBox Mini 規格 |")
    assert lines[0].count("|") == 3  # merged header still has 2 columns
    assert "| 保固 | 2 年 |" in t


def test_image_only(synth):
    s = synth["by_id"]["acmebox-mini#s006"]
    assert s.has_image_only and s.n_chars == 0
    assert not synth["by_id"]["acmebox-mini#s003"].has_image_only


def test_chart_text(synth):
    assert "112" in synth["by_id"]["acmebox-mini#s008"].body


def test_smartart_unprocessed(synth):
    assert synth["by_id"]["acmebox-pro#s008"].unprocessed == ["smartart"]


def test_sections_and_deck_title(synth):
    assert synth["by_id"]["acmebox-mini#s002"].section == "基本"
    assert synth["by_id"]["acmebox-mini#s005"].section == "進階"
    assert synth["by_id"]["acmebox-pro#s002"].section == ""
    assert synth["by_id"]["acmebox-pro#s002"].deck_title == "AcmeBox Pro 企業級儲存"


def test_bullet_indent_and_lang(synth):
    s = synth["by_id"]["acmebox-mini#s007"]
    assert "  A: 熱抽換" in s.body
    assert 0 < s.lang_ratio < 1
