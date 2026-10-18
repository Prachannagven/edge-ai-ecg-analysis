from ecgtrain.data import to_canonical_name, to_wfdb_name

def test_augmented_lead_name_mapping():
    assert to_wfdb_name("aVR") == "AVR"
    assert to_wfdb_name("II") == "II"
    assert to_canonical_name("AVL") == "aVL"
    assert to_canonical_name("V1") == "V1"
