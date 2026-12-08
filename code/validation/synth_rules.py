"""Re-implementation (read-only import of tima_common) of fase6c_job.rules6c / viol, to flag rule violations in saved
synthetic files without importing fase6c_job (which imports torch/SDV and defines project output paths)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/researcher_home/TIMA_NEJMAI/scripts")
from tima_common import giroc_rules, giroc_allowed_cats  # noqa: E402

ENF = ["A"] + [f"G{i}" for i in range(1, 15)]


def viol(d, dev):
    """Identical logic to fase6c_job.viol: ACCESSO domain = categories observed in real development."""
    d2 = d.copy()
    d2["ACCESSO"] = np.where(d.ACCESSO.astype(str).isin(set(dev.ACCESSO.astype(str))), 0, -1)
    rr = giroc_rules(d2, giroc_allowed_cats(dev))
    return pd.concat([rr[k].rename(k) for k in ENF], axis=1).fillna(False).astype(bool)
