#!/usr/bin/env python3
"""Non-invasive hardware inventory and ideal dense/GQA KV memory estimate."""
import argparse
import json
import os
import platform
import shutil
import subprocess
from typing import Any


def kv_bytes(layers: int, kv_heads: int, head_dim: int, tokens: int,
             bytes_per_element: int, block_size: int = 1) -> int:
    """Ideal storage with block rounding, excluding weights and workspace."""
    if min(layers, kv_heads, head_dim, bytes_per_element, block_size) <= 0 or tokens < 0:
        raise ValueError("dimensions, element size and block size must be positive; tokens nonnegative")
    rounded = ((tokens + block_size - 1) // block_size) * block_size
    return 2 * layers * kv_heads * head_dim * rounded * bytes_per_element


def ram_mib() -> int | None:
    try:
        with open('/proc/meminfo', encoding='utf-8') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def gpu_inventory() -> dict[str, Any]:
    executable = shutil.which('nvidia-smi')
    if not executable:
        return {'status': 'nvidia-smi unavailable; NVIDIA GPU not verified', 'devices': []}
    try:
        result = subprocess.run(
            [executable, '--query-gpu=name,memory.total,memory.free,driver_version',
             '--format=csv,noheader,nounits'], capture_output=True, text=True,
            timeout=8, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {'status': 'GPU query failed or timed out', 'devices': []}
    if result.returncode:
        return {'status': f'GPU query exit code {result.returncode}', 'devices': []}
    devices = []
    for row in result.stdout.splitlines():
        fields = [part.strip() for part in row.split(',')]
        if len(fields) == 4:
            devices.append(dict(zip(('name', 'total_mib_reported', 'free_mib_reported', 'driver'), fields)))
    return {'status': 'query succeeded' if devices else 'no devices parsed', 'devices': devices}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in [('layers', 32), ('kv-heads', 8), ('head-dim', 128),
                         ('tokens', 4096), ('bytes-per-element', 2), ('block-size', 16)]:
        parser.add_argument('--' + key, type=int, default=default)
    args = parser.parse_args()
    try:
        ideal = kv_bytes(args.layers, args.kv_heads, args.head_dim, args.tokens, args.bytes_per_element)
        rounded = kv_bytes(args.layers, args.kv_heads, args.head_dim, args.tokens, args.bytes_per_element, args.block_size)
    except ValueError as exc:
        parser.error(str(exc))
    result = {
        'python': platform.python_version(), 'system': platform.system(),
        'machine': platform.machine(), 'logical_cpu_count': os.cpu_count(),
        'system_ram_mib': ram_mib(), 'nvidia': gpu_inventory(),
        'hypothetical_kv_inputs': vars(args), 'ideal_kv_mib': ideal / 2**20,
        'block_rounded_kv_mib': rounded / 2**20,
        'limitations': 'Estimate for dense/GQA KV only, excludes weights, activations, metadata and workspace. GPU query is not a benchmark or compatibility certification.'
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
