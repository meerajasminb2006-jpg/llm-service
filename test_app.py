import json

def test_golden_set():
    assert len(json.load(open("golden.json"))) == 30
