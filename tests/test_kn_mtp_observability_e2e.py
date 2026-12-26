#!/usr/bin/env python3
"""KN-06/07/21: end-to-end C server_log() -> Python parse_mtp_telemetry() integration test."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_mtp_research as mtp


def main():
    ds4_test_bin = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ds4_test").resolve()
    proc = subprocess.run(
        [str(ds4_test_bin), "--server"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.stdout.write(proc.stdout)
        raise AssertionError(f"ds4_test --server exited with {proc.returncode}")

    parsed = mtp.parse_mtp_telemetry(proc.stderr)
    assert parsed["malformed_lines"] == [], f"malformed lines: {parsed['malformed_lines']}"
    assert len(parsed["request_metrics"]) == 1, (
        f"expected exactly 1 request_metrics record from real server_log stderr, "
        f"got {len(parsed['request_metrics'])}; stderr={proc.stderr!r}"
    )

    rm = parsed["request_metrics"][0]
    assert rm["req_id"] == "chatcmpl-test", f"unexpected req_id: {rm['req_id']}"
    assert rm["mtp"]["verify_cycles"] == 15
    assert rm["mtp"]["plain_cycles"] == 1
    assert rm["mtp"]["emitted_tokens"] == 29
    assert rm["mtp"]["snapshot_save_ms"] > 0.0
    assert rm["mtp"]["rollback_ms"] > 0.0
    assert rm["mtp"]["replay_ms"] > 0.0
    assert abs(rm["tokens_per_cycle"] - (29 / 16)) < 1e-9
    assert abs(rm["tokens_per_verify_cycle"] - (28 / 15)) < 1e-9
    assert abs(rm["client_tokens_per_cycle"] - (64 / 16)) < 1e-9
    assert rm["pread_wall_ms_per_token"] is not None
    assert rm["read_amplification_bytes_per_token"] is not None
    assert rm["true_resident_hit_rate"] < rm["selection_hit_rate"]

    print("KN_MTP_OBSERVABILITY_E2E=PASS")


if __name__ == "__main__":
    main()
