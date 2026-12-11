#!/usr/bin/env python3
"""Neuroevolution Game Training Platform - launcher.
Example:  python run.py --game flappy --pop 200 --hidden 16,16"""
import argparse
from neuroevo.server import serve

p = argparse.ArgumentParser()
p.add_argument("--game", default="flappy", help="folder name under games/")
p.add_argument("--pop", type=int, default=200)
p.add_argument("--hidden", type=lambda s: [int(x) for x in s.split(",") if x], default=[16, 16])
p.add_argument("--episodes", type=int, default=3, help="episodes (seeds) averaged per genome")
p.add_argument("--max-steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=10, help="genomes handed to a worker at once")
p.add_argument("--elite", type=int, default=5)
p.add_argument("--tournament", type=int, default=4)
p.add_argument("--crossover", type=float, default=0.7)
p.add_argument("--mut-rate", type=float, default=0.1)
p.add_argument("--mut-sigma", type=float, default=0.3)
p.add_argument("--immigrants", type=float, default=0.05, help="fraction of fresh random genomes per gen")
p.add_argument("--gens", type=int, default=0, help="0 = run forever")
p.add_argument("--save-every", type=int, default=5)
p.add_argument("--resume", action="store_true")
p.add_argument("--timeout", type=float, default=60, help="seconds before a lost job is re-issued")
p.add_argument("--seed", type=int, default=None)
p.add_argument("--host", default="0.0.0.0")
p.add_argument("--port", type=int, default=8000)
serve(p.parse_args())
