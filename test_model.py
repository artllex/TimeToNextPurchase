from model import run

def test_synthetic_run():
    r = run()
    print(r)
    assert 0 < r["mae"] < r["baseline_mae"] and 0 < r["within_30"] < 1
