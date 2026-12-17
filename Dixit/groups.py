"""Display categories shared by the standalone and multi-case figures."""
import numpy as np

STYLES = [('ZPG','#1664a4','o'),('APG','#c64832','^'),('FPG','#098465','s')]


def pressure_groups(dataset, beta):
    """Use local pressure gradient for boundary layers and the NC convention for internal flows."""
    ds, b = np.asarray(dataset), np.asarray(beta)
    # Cases 43 and 44 use Van Driest transformed profiles and have zero beta.
    np.testing.assert_equal(b[ds >= 43], 0)
    internal = ds <= 6
    masks = (internal | (b == 0), ~internal & (b > 0), ~internal & (b < 0))
    items = [(np.flatnonzero(mask), *style) for mask, style in zip(masks, STYLES)]
    np.testing.assert_array_equal(np.sort(np.concatenate([g[0] for g in items])), np.arange(len(ds)))
    return items
