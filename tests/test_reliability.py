"""
tests/test_reliability.py — 可靠性指标单元测试

按《ReViT 代码修改与验收指南》第 4 节末尾的测试:
  - 完美排序 (risk=error): recall=1, ause≈0
  - 常量风险: rho=None, recall≈0.2
  - 反向排序 (risk=-error): recall=0, ause > flat > 0
  - 零误差: ause=None
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.reliability import reliability_metrics


def test_rank_metrics():
    e = np.arange(1., 101.)
    good = reliability_metrics(e, e)
    flat = reliability_metrics(np.ones_like(e), e)
    bad = reliability_metrics(-e, e)
    assert good["recall"] == 1 and good["ause"] < 1e-10
    assert flat["rho"] is None and np.isclose(flat["recall"], 0.2)
    assert bad["recall"] == 0 and bad["ause"] > flat["ause"] > 0
    assert reliability_metrics(e, e * 0)["ause"] is None


if __name__ == "__main__":
    test_rank_metrics()
    print("tests/test_reliability.py 全部通过")
