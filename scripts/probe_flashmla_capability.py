#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Why the dsa_v41_flashmla matrix row carries no run on this host.

The flashmla KV layout is only selected when the detected hardware profile
grants DSV41_PACKED_CACHE:

    vllm_ascend/models/deepseek_v41/cache_config.py:108  if uses_a5_packed_cache():
    vllm_ascend/models/deepseek_v41/cache_config.py:115      if use_flashmla:
    vllm_ascend/models/deepseek_v41/cache_config.py:117          cache_dtype = "dsv41_flashmla_swa_fp8_e8m0"
    vllm_ascend/models/deepseek_v41/cache_config.py:60   return get_current_hardware_profile().supports(
                                                             HardwareCapability.DSV41_PACKED_CACHE)

and that capability appears in exactly one profile, AscendDeviceType.A5
(vllm_ascend/device/hardware_profile.py:553 opens it, :588 lists the flag).
This host is A2, so no configuration reaches the row. That is a hardware
limit, not an untried combination.
"""
import json
import sys

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

PROFILES = "vllm_ascend/device/hardware_profile.py"


def main() -> int:
    profile = get_current_hardware_profile()
    cap = HardwareCapability.DSV41_PACKED_CACHE
    out = {
        "device_type": str(getattr(profile, "_device_type", "unknown")),
        "dsv41_packed_cache": bool(profile.supports(cap)),
        "flashmla_reachable": bool(profile.supports(cap)),
        "gate": "vllm_ascend/models/deepseek_v41/cache_config.py:108,115,117 via uses_a5_packed_cache() at :60",
        "capability_granted_by": f"{PROFILES}:588, inside the AscendDeviceType.A5 profile opened at :553",
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    # Exit 0 whatever the answer: this probe records a fact, it does not judge.
    return 0


if __name__ == "__main__":
    sys.exit(main())
