"""Post-hoc pass/fail gates (G4, G6, G7) that need calibration or an audit."""


def evaluate_posthoc_gates(cfg, metrics, ece_after_scaling, periphery_bal_acc=None, histo_bal_acc=None):
    """Check the calibration gate and the audit gates; audits not run are left out.

    Returns:
        List of dicts (gate, value, threshold, passed).
    """
    gates = cfg.gates
    rows = []

    def add(name, value, threshold, passed):
        rows.append({"gate": name, "value": float(value), "threshold": float(threshold), "passed": bool(passed)})

    add("G4 ECE after scaling", ece_after_scaling, gates.ece_after_scaling,
        ece_after_scaling <= gates.ece_after_scaling)
    if periphery_bal_acc is not None:
        add("G6 periphery-only balanced accuracy", periphery_bal_acc, gates.periphery_bal_acc,
            periphery_bal_acc <= gates.periphery_bal_acc)
    if histo_bal_acc is not None:
        gap = abs(metrics["bal_acc"] - histo_bal_acc)
        add("G7 histo-only gap", gap, gates.histo_gap, gap <= gates.histo_gap)
    return rows
