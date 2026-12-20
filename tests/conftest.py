"""Pytest collection rules for the cleaned IG-DYNOTEARS repository.

The files below are preserved for historical context because tests are protected
by the cleanup request, but they target the removed IG-SMAP-CD scaffold and import
the retired ``ig_smap_cd`` package. Active tests for the current package live in
the remaining ``test_*.py`` modules and exercise ``ig_dynotears`` directly.
"""

collect_ignore = [
    "test_baselines.py",
    "test_bci_setup.py",
    "test_causaldynamics_adapter.py",
    "test_experiments.py",
    "test_graph_metrics.py",
    "test_ig_smap_smoke.py",
    "test_spd_geometry.py",
    "test_synthetic.py",
    "test_timegraph_adapter.py",
    "test_timegraph_metrics.py",
]
