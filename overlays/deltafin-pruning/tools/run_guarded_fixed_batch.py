#!/usr/bin/env python3
"""Apply the production model guard, then exec fixed_batch_decode.py."""
from pathlib import Path

import run_guarded_model


if __name__ == "__main__":
    raise SystemExit(
        run_guarded_model.main(
            target=Path(__file__).with_name("fixed_batch_decode.py")
        )
    )
