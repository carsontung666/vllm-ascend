# SPDX-License-Identifier: Apache-2.0
"""Load the verification instrumentation in every interpreter, workers included."""

import os

if os.environ.get("LW_TRACE_FILE"):
    try:
        import lw_hook_trace  # noqa: F401
    except Exception as error:  # pragma: no cover - never break the run under test
        print(f"[lw_hook_trace] disabled: {error}")

if os.environ.get("LW_PROBE_FILE"):
    try:
        import lw_reject_probe  # noqa: F401
    except Exception as error:  # pragma: no cover - never break the run under test
        print(f"[lw_reject_probe] disabled: {error}")

if os.environ.get("LW_NS_PROBE"):
    try:
        import lw_ns_probe  # noqa: F401
    except Exception as error:  # pragma: no cover - never break the run under test
        print(f"[lw_ns_probe] disabled: {error}")
