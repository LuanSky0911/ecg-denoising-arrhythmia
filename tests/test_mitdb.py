import pytest

from src.data.mitdb import lead_names, read_lead


@pytest.mark.data
def test_lead_selected_by_name(raw_dirs):
    # 102 và 104 không có MLII ở kênh 1 -> phải chọn theo tên, không theo chỉ số
    assert "MLII" not in lead_names(raw_dirs["mitdb"], 102)[:1]
    sig, fs = read_lead(raw_dirs["mitdb"], 100, "MLII")
    assert fs == 360 and len(sig) == 650000
