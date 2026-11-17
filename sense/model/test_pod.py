"""The pod's script trains on the snapshots where the package puts them."""
import re

from sense.model.pod import RUN_SH


def test_each_run_reads_a_snapshot_folder_the_package_writes():
    used = set(re.findall(r"sense\.model\.train (?:state|ask) (\S+)", RUN_SH))
    assert used == {"snapshots/state", "snapshots/ask"}
