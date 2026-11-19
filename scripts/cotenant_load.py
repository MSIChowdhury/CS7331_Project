"""GPU co-tenant for the C2 contention test: a separate process looping FP16 GEMMs on the same GPU until stopped.
  python -m scripts.cotenant_load --size 4096 --log FILE
Logs GEMMs/s every 30 s, so the load's intensity during each trace run is on record."""
import argparse
import time
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--size", type=int, default=4096)
parser.add_argument("--log", required=True)
args = parser.parse_args()
a = torch.randn(args.size, args.size, device="cuda", dtype=torch.float16)
b = torch.randn_like(a)
count, tick = 0, time.monotonic()
with open(args.log, "a", buffering=1) as log:
    log.write(f"{time.strftime('%FT%TZ', time.gmtime())} start size={args.size}\n")
    while True:
        for _ in range(50):
            torch.mm(a, b)
        torch.cuda.synchronize()
        count += 50
        if time.monotonic() - tick >= 30:
            log.write(f"{time.strftime('%FT%TZ', time.gmtime())} gemm_per_s={count / (time.monotonic() - tick):.1f}\n")
            count, tick = 0, time.monotonic()
