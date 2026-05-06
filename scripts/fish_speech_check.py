from __future__ import annotations

import torch


def main() -> None:
    if not torch.cuda.is_available():
        print("SKIP: Fish Speech S2 is not practical on CPU for this machine.")
        return

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 24:
        print(f"SKIP: Fish Speech S2 recommends >= 24GB VRAM; detected {vram_gb:.1f}GB.")
        return

    print("Fish Speech S2 looks feasible on this machine; install the repo and weights before running inference.")


if __name__ == "__main__":
    main()

